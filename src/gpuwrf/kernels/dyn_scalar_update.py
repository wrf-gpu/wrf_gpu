"""One native REAL scalar update per stage for the specified Thompson nest."""
from functools import partial

import jax
import jax.numpy as jnp
from jax.experimental.pallas import triton as pt

from gpuwrf.backends import pallas as pl
from gpuwrf.kernels.dyn_diff_fp32 import _horizontal, _sixth
from gpuwrf.kernels.dyn_flux_fp32 import _scalar_kernel
from gpuwrf.kernels.dyn_ring_relax_fp32 import _rn


def _relax_target_index(species, side, depth, y, x, *, ny, nx, width):
    """Resolve QV's last strip write at this sample; other species read their owning strip."""
    # The QV full-target scatter visits W,E,S,N at each successive depth.
    # The largest (depth, side) pair is therefore the last writer.
    def writer(distance, direction):
        return jnp.where(distance < width, 4 * distance + direction, -1)

    west_east = jnp.maximum(writer(x, 0), writer(nx - 1 - x, 1))
    south_north = jnp.maximum(writer(y, 2), writer(ny - 1 - y, 3))
    last = jnp.maximum(west_east, south_north)
    address = jnp.where(species == 0, last, 4 * depth + side)
    source_side = address % 4
    return source_side, address // 4, jnp.where(source_side < 2, y, x)


def _boundary_term(old, value, rate, weights, mu, c1, c2, s, k, y, x, valid, initial, *,
                   ny, nx, spec, relax, interpret):
    """Read the five relax_bdytend operands using the nesting caller's record convention."""
    zero = jnp.float32(0)
    dx, dy = jnp.minimum(x, nx - 1 - x), jnp.minimum(y, ny - 1 - y)
    b = jnp.minimum(dx, dy)
    y_side = dy <= dx  # Both Y sides own their diagonal corners.
    side = jnp.where(y_side, jnp.where(y < ny // 2, 2, 3), jnp.where(x < nx // 2, 0, 1))
    tangential = jnp.where(y_side, x, y)
    rn = partial(_rn, interpret=interpret)
    lane = valid & (b >= spec) & (b < relax)
    specified = valid & (b < spec)

    def ring():
        def residual(yy, xx, depth):
            source_side, source_depth, along = _relax_target_index(
                s, side, depth, yy, xx, ny=ny, nx=nx, width=value.shape[2])
            target = pt.load(value.at[s, source_side, source_depth, k, along], mask=lane, other=zero)
            scalar = pt.load(old.at[s, k, yy, xx], mask=lane, other=zero)
            column = pt.load(mu.at[yy, xx], mask=lane, other=zero)
            mass = rn('add', rn('mul', c1, column), c2)
            return rn('sub', target, rn('mul', scalar, mass))

        toward = jnp.where((side == 0) | (side == 2), -1, 1)
        centre = residual(y, x, b)
        plus = residual(jnp.where(y_side, y, jnp.minimum(y+1, ny-1)),
                        jnp.where(y_side, jnp.minimum(x+1, nx-1), x), b)
        minus = residual(jnp.where(y_side, y, jnp.maximum(y-1, 0)),
                         jnp.where(y_side, jnp.maximum(x-1, 0), x), b)
        edge = residual(jnp.where(y_side, y+toward, y), jnp.where(y_side, x, x+toward), b-1)
        inner = residual(jnp.where(y_side, y-toward, y), jnp.where(y_side, x, x-toward), b+1)
        lap = rn('sub', rn('add', rn('add', rn('add', plus, minus), edge), inner),
                 rn('mul', jnp.float32(4), centre))
        f = pt.load(weights.at[0, b], mask=lane, other=zero)
        g = pt.load(weights.at[1, b], mask=lane, other=zero)
        tend = rn('sub', rn('add', initial, rn('mul', f, centre)), rn('mul', g, lap))
        prescribed = pt.load(rate.at[s, side, b, k, tangential], mask=specified, other=zero)
        return jnp.where(specified, prescribed, jnp.where(lane, tend, initial))

    has_boundary = jnp.max((specified | lane).astype(jnp.int32)) > 0
    return jax.lax.cond(has_boundary, ring, lambda: initial)


def _update(stage, origin, metrics, forcing, updated, *preload_out, nz, ny, nx, block,
            rdx, rdy, spec, relax, dt, full_dt, monotonic, limited, preloaded, interpret):
    idx = pl.program_id(0) * block + jnp.arange(block, dtype=jnp.int32)
    x, y, k = idx % nx, idx // nx % ny, idx // (nx * ny)
    valid = idx < nz * ny * nx
    species = pl.program_id(1)
    cell = (species, k, y, x)
    zero = jnp.float32(0)
    load = lambda ref, index: pt.load(ref.at[index], mask=valid, other=zero)
    rn = partial(_rn, interpret=interpret)
    c1, c2 = metrics['c1'], metrics['c2']
    a, b = load(c1, k), load(c2, k)
    mapy = load(metrics['ty'], (y, x))
    old_mass = rn('add', rn('mul', a, load(origin['mu'], (y, x))), b)
    new_mass = rn('add', rn('mul', a, load(stage['mu'], (y, x))), b)
    q_old = load(origin['q'], cell)
    shape = dict(nz=nz, ny=ny, nx=nx, block=block, species=(species,))

    if limited:
        adv = load(stage['adv'], cell)
    else:
        adv = _scalar_kernel(stage['q'], stage['ru'], stage['rv'], stage['rom'],
                             metrics['tx'], metrics['rdzw'], metrics['fzm'], metrics['fzp'],
                             None, rdx=rdx, rdy=rdy, **shape)
    interior = (x >= spec) & (x < nx-spec) & (y >= spec) & (y < ny-spec)
    tend = jnp.where(interior, rn('mul', adv, mapy), zero)

    if not preloaded:
        # All three stages read the step-start q and post-acoustic RK1 diffusion mass.
        hdiff = _horizontal(origin['q'], forcing['kh'], forcing['mass'], metrics['tx'],
                            metrics['ty'], metrics['ux'], metrics['uy'], metrics['vx'],
                            metrics['vy'], forcing['spacing'], None, name='m', **shape)
        physics = load(forcing['phys'], cell) if 'phys' in forcing else zero
        mixed = _sixth(origin['q'], forcing['mu'], c1, c2, metrics['tx'], metrics['ty'],
                       forcing['coef'], None, name='m', mass_nx=nx, mass_ny=ny,
                       monotonic=monotonic, initial=rn('add', physics, hdiff), **shape)
        frozen = _boundary_term(origin['q'], forcing['value'], forcing['rate'], forcing['weights'],
                              origin['mu'], a, b, species, k, y, x, valid, mixed, ny=ny, nx=nx,
                              spec=spec, relax=relax, interpret=interpret)
        # module_em.F::rk_scalar_tend adds mixing to the physics tendency.
        # solve_em.F then adds relax_bdy_scalar and overwrites the spec zone.
        if preload_out:
            # rk_update_scalar_pd uses the original mass for BOTH arguments.
            numer = rn('add', rn('mul', old_mass, q_old), rn('mul', jnp.float32(full_dt), frozen))
            pt.store(preload_out[0].at[cell], rn('div', numer, old_mass), mask=valid)
        tend = rn('add', tend, frozen)
    numer = rn('add', rn('mul', old_mass, q_old), rn('mul', jnp.float32(dt), tend))
    pt.store(updated.at[cell], rn('div', numer, new_mass), mask=valid)


def stage_update(stage, origin, metrics, forcing, *, dx, dy, spec, relax, dt, full_dt,
                 monotonic, limited, preloaded, make_preload):
    ns, nz, ny, nx = origin['q'].shape
    out = jax.ShapeDtypeStruct(origin['q'].shape, jnp.float32)
    block = 128
    interpret = jax.default_backend() == 'cpu'
    kernel = partial(_update, nz=nz, ny=ny, nx=nx, block=block, rdx=1./dx, rdy=1./dy,
                     spec=spec, relax=relax, dt=dt, full_dt=full_dt, monotonic=monotonic,
                     limited=limited, preloaded=preloaded, interpret=interpret)
    return pl.pallas_call(kernel, out_shape=(out, out) if make_preload else (out,),
                          grid=((nz*ny*nx+block-1)//block, ns), name='nested_scalar_rk_update',
                          interpret=interpret, compiler_params=pt.CompilerParams(num_warps=4))(
                              stage, origin, metrics, forcing)
