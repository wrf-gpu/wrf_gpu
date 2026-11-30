"""GPUWRF_LAYOUT_PIN (dynamics-core P1, default off): row-major layout constraints at dycore<->physics seams.

XLA layout assignment turns a logical transpose into a bitcast whenever it can -- the physics
column views ``moveaxis(f, 0, -1)``, the z-minor transpose its ReduceWindowRewriter inserts for a
vertical cumsum -- by giving the transpose's operand the permuted layout, and propagates that layout
back into dycore fields and loop carries until it meets a row-major Pallas operand, where it copies
per use (inside the acoustic/RK loops). Which seam wins is a multistable whole-module choice (RC1
d02 248 -> 441 transposes from top_lid + #14, dynamics-core L1). Constraining both sides of a seam to
row-major makes it one isolated physical transpose at the seam. Values are unchanged (layout only).

Parts ("_"-separated): cols (physics column views), cum (vertical cumsums), ac (acoustic scan payload),
carry (the step-loop carry: every >= 2-D leaf row-major at body entry and exit);
scope part ``nested``: pin only while tracing a nested-child step (``ring_select.nested_step``), so the
root keeps its layout (the same pins push the d01 root to a heavier state: GPU HLO d01 1055 -> 1384
transposes, +0.64 ms/root, dynamics-core P1G). "1" = cols_cum_ac_carry_nested.
"""
import os

ALL_PARTS = ("ac", "carry", "cols", "cum", "nested")


def parse_parts(value):
    """Flag value -> enabled parts as a SORTED tuple ("" / "0" none, "1" all, else "_"-separated names).

    A tuple, not a set: PARTS is hashed into the AOT cheap key (IMPORT_TIME_ENV_CONSTANTS) and a set's
    repr order follows the per-process string-hash seed -> a different key in every process (AOT miss)."""
    if value in ("", "0"):
        return ()
    if value == "1":
        return ALL_PARTS
    return tuple(sorted(set(value.split("_"))))


PARTS = parse_parts(os.environ.get("GPUWRF_LAYOUT_PIN", "0"))
PIN_ROOT_INVARIANTS = os.environ.get("GPUWRF_E41_ROOT_INVARIANTS", "0") == "1"


def row_major(x):
    """Layout constraint only: the default row-major order for every >= 2-D jax array."""
    import jax
    from jax.experimental.layout import Layout, with_layout_constraint
    if not isinstance(x, jax.Array) or x.ndim < 2:
        return x
    return with_layout_constraint(x, Layout(major_to_minor=tuple(range(x.ndim))))


def pin(part, value):
    """``value`` (any pytree) row-major-constrained when ``part`` is enabled, else unchanged."""
    if part not in PARTS:
        return value
    if "nested" in PARTS:
        from gpuwrf.kernels.ring_select import _NESTED_STEP
        if not _NESTED_STEP.get():
            return value
    import jax
    return jax.tree.map(row_major, value)


# evidence-68d1209290 (Swiss E41): on SMALL grids XLA's GPU fusion cost model (launch cost >> traffic) merges independent work
# of different phases into one multi-output kInput fusion (Swiss 42x42: surface-layer psi lookups + Noah internals +
# dycore curvature = HLO 755; RK stage k small_step_finish + stage k+1 PGF/Coriolis + advection = HLO 590; the
# b6 tree already had five > 500 before any layout pin). An optimization barrier at the phase seams bounds every
# fusion to one phase there. Grids above SMALL_GRID_COLUMNS (every WN/PROD/Monica domain: >= 8400 columns) trace
# NOTHING new: the value is returned as is, so their programs stay byte-identical.
SMALL_GRID_COLUMNS = 4096
ROOT_NOAH_SEAM = os.environ.get("GPUWRF_ROOT_NOAH_SEAM", "1") == "1"


def small_grid_firewall(value, horizontal_shape):
    """``value`` (any pytree) with all its jax.Array leaves behind ONE ``lax.optimization_barrier`` when
    ``prod(horizontal_shape)`` (the domain's (ny, nx) or (ncol,)) is <= SMALL_GRID_COLUMNS, else ``value`` itself (same
    object, no op traced). Non-array leaves (Python/NumPy static sentinels) pass through unchanged."""
    columns = 1
    for size in tuple(horizontal_shape):
        columns *= int(size)
    if columns > SMALL_GRID_COLUMNS:
        return value
    return array_firewall(value)


def array_firewall(value):
    """Materialize the array leaves together, preserving the static leaves."""
    import jax
    leaves, treedef = jax.tree_util.tree_flatten(value)
    arrays = [i for i, leaf in enumerate(leaves) if isinstance(leaf, jax.Array)]
    if not arrays:
        return value
    fenced = jax.lax.optimization_barrier(tuple(leaves[i] for i in arrays))
    for i, leaf in zip(arrays, fenced):
        leaves[i] = leaf
    return jax.tree_util.tree_unflatten(treedef, leaves)


SMALL_GRID_SURFACE_LAYOUT = os.environ.get("GPUWRF_SMALL_GRID_SURFACE_LAYOUT", "0") == "1"


def surface_plane_layout(shape):
    """Use the lowest model level directly at the small-grid Noah/sfclay seam."""
    return SMALL_GRID_SURFACE_LAYOUT and len(shape) >= 2 and shape[-2] * shape[-1] <= SMALL_GRID_COLUMNS


def _noah_surface_outputs(values, shape):
    if not surface_plane_layout(shape):
        return small_grid_firewall(values, shape)
    land_state, forcing, diag, fluxes = values
    diag, fluxes = small_grid_firewall((diag, fluxes), shape)
    return land_state, forcing, diag, fluxes


noah_surface_firewall = _noah_surface_outputs if SMALL_GRID_SURFACE_LAYOUT else small_grid_firewall


def mynn_length_firewall(column, horizontal_shape):
    """Materialize the mixing-length column before MYNN turbulence on small grids.

    The R4 d06 transpose of EL_PBL otherwise merges with five other outputs of
    the mixing-length and turbulence schemes into a 520-instruction kInput body.
    """
    if SMALL_GRID_SURFACE_LAYOUT:
        return small_grid_firewall(column, horizontal_shape)
    return column


def step_diffusion_firewall(reference, namelist, base_state):
    """Give the step-origin diffusion bundle its own operands on small grids.

    With the surface plane the Exner transposes are gone on the small nests, and XLA then merges
    the RK1-frozen explicit diffusion (face averages, 2-D deformation, Smagorinsky coefficients)
    with the first RK stage's omega and velocity coupling, which read the same fenced step state:
    one 9-output body per nest with 472 B / 432 B of stack on the nine-nest d05/d06. Fencing the
    bundle's inputs removes the shared operands. Values are unchanged.
    """
    if not SMALL_GRID_SURFACE_LAYOUT:
        return reference, namelist, base_state
    return small_grid_firewall((reference, namelist, base_state), reference.theta.shape[-2:])


def pin_root_invariants(namelist, clock):
    """Keep nine root-loop inputs in their incoming WRF layout at body entry."""
    children, aux = namelist.tree_flatten()
    tendencies, metrics, radiation, gwdo, assimilation, noah_case, *extra = children
    if tendencies is not None:
        tendencies = tendencies.replace(**{key: row_major(getattr(tendencies, key))
                                           for key in ("u", "v", "w", "theta")})
    if metrics is not None:
        arrays, static = metrics.tree_flatten()
        pinned = tuple(row_major(value) if key in ("msftx", "msfty", "sina") else value
                       for key, value in zip(metrics._array_names(), arrays, strict=True))
        metrics = type(metrics).tree_unflatten(static, pinned)
    if noah_case is not None:
        tbot, shdfac = noah_case
        noah_case = (row_major(tbot), shdfac)
    namelist = type(namelist).tree_unflatten(
        aux, (tendencies, metrics, radiation, gwdo, assimilation, noah_case, *extra))
    lower = getattr(clock, "lower_boundary", None)
    if lower is not None:
        clock = clock._replace(lower_boundary=lower._replace(sst=row_major(lower.sst)))
    return namelist, clock
