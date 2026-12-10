"""Exact WRF ``spec_bdyupdate`` walk rates for a specified root (evidence-816023abb4, GPUWRF_ROOT_SPEC_STAGE_CLOCK=walk).

Kept out of ``boundary_apply`` on purpose: Pallas/Triton custom calls embed SOURCE LINE locations, so code
inserted above ``boundary_apply._scalar_couple_kernel`` changed the raw HLO of the nest force-down program
even with the walk OFF (FINDINGS E109, evidence-bd655ec3a1 2026-10-24).  Mode selection (``ROOT_SPEC_WALK``,
``root_spec_stage_clock_mode``, ``root_spec_stage_lead``) stays in ``boundary_apply`` below that kernel.
"""

from __future__ import annotations

import os
from typing import NamedTuple

import jax
import jax.numpy as jnp

from gpuwrf.contracts.grid import DycoreMetrics
from gpuwrf.contracts.state import State
from gpuwrf.coupling.boundary_apply import (
    BoundaryConfig,
    _full_ring_target_from_leaf,
    interpolate_boundary_leaf,
    specified_boundary_tendency,
    specified_relax_dry_tendencies,
)

THETA_T0 = 300.0  # WRF perturbation-theta reference t0 (boundary_apply._THETA_BASE_OFFSET)

# GPUWRF_ROOT_SPEC_COUPLED_E3 (v0.6.2 E3, coupled d01 boundary, FA-C2-E3;
# default ON; =0 restores E1 walk alone; resolved at import): active ONLY when
# E1 (GPUWRF_ROOT_SPEC_STAGE_CLOCK=walk) is also active. When E1=0, E3 is a
# no-op regardless of this switch.
_ROOT_SPEC_COUPLED_E3 = os.environ.get("GPUWRF_ROOT_SPEC_COUPLED_E3", "1") != "0"


class RootWalkRates(NamedTuple):
    """WRF ``spec_bdy_dry`` ring tendencies of a specified root (coupled, per second)."""

    mu: jax.Array      # (ny, nx)        MU_BT (uncoupled)
    theta: jax.Array   # (nz, ny, nx)    T_BT  = d/dt[(c1h*MT+c2h)*(theta_m-T0)]
    ph: jax.Array      # (nz+1, ny, nx)  PH_BT = d/dt[(c1f*MT+c2f)*ph']
    u: jax.Array       # (nz, ny, nx+1)  U_BT  = d/dt[(c1h*MTu+c2h)*u/msfuy]
    v: jax.Array       # (nz, ny+1, nx)  V_BT  = d/dt[(c1h*MTv+c2h)*v/msfvx]


def _root_side_strips_2d(field, width: int, length: int, fill: float):
    """``(4, width, 1, length)`` W/E/S/N strips of a 2-D field, b=0 outermost (d02_replay._field_sides_3d)."""

    def pad(a):
        return jnp.pad(a, ((0, 0), (0, int(length) - int(a.shape[1]))), constant_values=fill)

    sides = (
        field[:, :width].T,
        jnp.flip(field[:, -width:], axis=1).T,
        field[:width, :],
        jnp.flip(field[-width:, :], axis=0),
    )
    return jnp.stack([pad(s) for s in sides])[:, :, None, :]


def _root_face_mass(total, kind: str, ny: int, nx: int):
    """calc_mu_staggered on the record mass strips ``(time, 4, width, 1, len)`` for u or v faces.

    Faces normal to a side (W/E u, S/N v): face b averages cells b and b-1, the outermost face takes the
    edge cell.  Faces along a side (S/N u, W/E v): n cells give n+1 faces with one-sided ends.  Same algebra
    as the wrfbdy decoupling (d02_replay mass_u_2d/mass_v_2d) and module_big_step_utilities_em.F:403.
    """

    length = int(total.shape[-1])

    def across(s):
        prev = jnp.concatenate([s[:, :1], s[:, :-1]], axis=1)
        return 0.5 * (s + prev)

    def along(s, n):
        cells = s[..., :n]
        ext = jnp.concatenate([cells[..., :1], cells, cells[..., n - 1:n]], axis=-1)
        faces = 0.5 * (ext[..., 1:] + ext[..., :-1])
        pad = [(0, 0)] * (faces.ndim - 1) + [(0, length - (n + 1))]
        return jnp.pad(faces, pad, constant_values=1.0)

    w, e, s, n = (total[:, i] for i in range(4))
    if kind == "u":
        sides = (across(w), across(e), along(s, nx), along(n, nx))
    else:
        sides = (along(w, ny), along(e, ny), across(s), across(n))
    return jnp.stack(sides, axis=1)


def root_coupled_dry_records(state: State, metrics: DycoreMetrics, *, theta_offset: float, ny: int, nx: int):
    """real.exe-coupled dry wrfbdy records ``(theta, ph, u, v)``, each ``(time, 4, width, z, len)``.

    The root leaves hold record k DECOUPLED by that record's own mass ``MT_k = MUB + MU_B(k)``
    (d02_replay.load_wrfbdy_boundary_leaves).  Re-coupling every record with the same mass restores the
    real.exe ``couple`` records (module_big_step_utilities_em.F:524) up to the leaf's storage rounding:
    t: (theta - T0)*(c1h*MT+c2h), ph: ph'*(c1f*MT+c2f), u/v: u*(c1h*MTu+c2h)/msfuy (calc_mu_staggered faces).
    mu is not coupled in WRF and stays the leaf.
    """

    if state.mu_bdy is None or state.mub_bdy is None:
        raise ValueError("root spec walk needs the root mu_bdy/mub_bdy record leaves")
    leaf_dtype = state.theta_bdy.dtype
    mt = state.mu_bdy.astype(leaf_dtype) + state.mub_bdy.astype(leaf_dtype)   # (time, 4, width, 1, len)
    width, length = int(mt.shape[2]), int(mt.shape[-1])
    col = lambda a: a.astype(leaf_dtype)[None, None, None, :, None]
    c1h, c2h, c1f, c2f = (col(getattr(metrics, n)) for n in ("c1h", "c2h", "c1f", "c2f"))
    nzt, nzw = int(state.theta_bdy.shape[3]), int(state.ph_bdy.shape[3])
    theta_c = (state.theta_bdy - jnp.asarray(theta_offset, leaf_dtype)) * (c1h[..., :nzt, :] * mt + c2h[..., :nzt, :])
    ph_c = state.ph_bdy * (c1f[..., :nzw, :] * mt + c2f[..., :nzw, :])
    msfu = _root_side_strips_2d(metrics.msfuy.astype(leaf_dtype), width, length, 1.0)[None]
    msfv = _root_side_strips_2d(metrics.msfvx.astype(leaf_dtype), width, length, 1.0)[None]
    nzu = int(state.u_bdy.shape[3])
    u_c = state.u_bdy * (c1h[..., :nzu, :] * _root_face_mass(mt, "u", ny, nx) + c2h[..., :nzu, :]) / msfu
    v_c = state.v_bdy * (c1h[..., :nzu, :] * _root_face_mass(mt, "v", ny, nx) + c2h[..., :nzu, :]) / msfv
    return theta_c, ph_c, u_c, v_c


def root_walk_rates(state: State, lead_seconds, metrics: DycoreMetrics, config: BoundaryConfig, *,
                    theta_offset: float, nz: int, ny: int, nx: int, dtype) -> RootWalkRates:
    """Coupled wrfbdy record tendencies for the exact WRF spec-zone walk of a specified root (evidence-816023abb4).

    ``specified_boundary_tendency`` of the re-coupled records (:func:`root_coupled_dry_records`) returns
    ``(rec[l+1]-rec[l])/interval`` scattered to the spec ring with WRF's bracket and corner ownership --
    the arrays ``spec_bdy_dry`` hands to ``spec_bdyupdate``.
    """

    cadence = float(config.update_cadence_s)
    theta_c, ph_c, u_c, v_c = root_coupled_dry_records(state, metrics, theta_offset=theta_offset, ny=ny, nx=nx)

    def rate(records, z_len, y_len, x_len):
        return specified_boundary_tendency(records, lead_seconds, cadence, z_len=z_len, y_len=y_len,
                                           x_len=x_len, dtype=dtype, config=config)

    return RootWalkRates(
        mu=rate(state.mu_bdy, 1, ny, nx)[0],
        theta=rate(theta_c, nz, ny, nx),
        ph=rate(ph_c, nz + 1, ny, nx),
        u=rate(u_c, nz, ny, nx + 1),
        v=rate(v_c, nz, ny + 1, nx),
    )


class _CoupledLeaves:
    """Read-through view of a state whose dry boundary leaves are the coupled records (trace-time only)."""

    def __init__(self, base, **leaves):
        self._base, self._leaves = base, leaves

    def __getattr__(self, name):
        leaves = self.__dict__["_leaves"]
        return leaves[name] if name in leaves else getattr(self.__dict__["_base"], name)


def root_walk_relax(reference: State, lead_seconds, metrics: DycoreMetrics, dt_full: float, config: BoundaryConfig):
    """WRF ``relax_bdy_dry`` of a specified root against the COUPLED records (rootclk, FA-C2-E3).

    WRF (dyn_em/module_bc_em.F relax_bdy_dry -> relax_bdytend) relaxes the coupled model field
    ``(c1*mut+c2)*t_2`` (ru/rv, mass_weight t/ph) toward the coupled record trajectory ``bxs + dtbc*btxs``.
    The released root forms the target as ``model mass * decoupled leaf``, which misses WRF by
    ``(M_bdy - M_model)*field_bdy`` plus the interpolation-form term (PROD d01 rings 1-4: up to 0.024 K
    theta-equivalent).  This reuses the live-nest coupled stencil on the re-coupled root records.
    """

    ny, nx = int(reference.theta.shape[1]), int(reference.theta.shape[2])
    theta_c, ph_c, u_c, v_c = root_coupled_dry_records(reference, metrics, theta_offset=THETA_T0, ny=ny, nx=nx)
    view = _CoupledLeaves(reference, theta_bdy=theta_c, ph_bdy=ph_c, u_bdy=u_c, v_bdy=v_c)
    return specified_relax_dry_tendencies(view, lead_seconds, metrics, dt_full, config,
                                          coupled_boundary_leaves=True)


def _spec_rows(shape, width: int):
    ny, nx = int(shape[-2]), int(shape[-1])
    y = jnp.arange(ny)[:, None]
    x = jnp.arange(nx)[None, :]
    return (y < width) | (y >= ny - width) | (x < width) | (x >= nx - width)


def root_walk_spec_final(bounded: State, before: State, lead_seconds, metrics: DycoreMetrics,
                         config: BoundaryConfig) -> State:
    """WRF ``spec_bdy_final`` of the dry spec zone of a specified root (rootclk, FA-C2-E3).

    solve_em.F:4626-4705 / module_bc.F:2066: after the step every spec-zone value of u, v, t, ph is reset to
    ``msf * (bxs + dtbc*btxs) / (c1*M + c2)`` -- the coupled record trajectory decoupled by the model's final
    mass (muts for t/ph, muus/muvs = calc_mu_uv_1(muts) for u/v; msf only for u/v); mu is uncoupled and keeps
    the released pin.  The released root end pin interpolates the DECOUPLED leaves instead, which differs by
    tau*(1-tau)*dM*dtheta/M inside the record interval.  ``before`` is the pre-pin state (WRF's muts);
    ``bounded`` the released end-pin result, whose other fields and cells are kept.
    """

    cadence = float(config.update_cadence_s)
    width = int(config.spec_zone)
    nz, ny, nx = (int(n) for n in before.theta.shape)
    theta_c, ph_c, u_c, v_c = root_coupled_dry_records(before, metrics, theta_offset=THETA_T0, ny=ny, nx=nx)
    real = bounded.theta.dtype
    mut = before.mu_total.astype(real)
    muu = 0.5 * (jnp.concatenate([mut[:, :1], mut], axis=1) + jnp.concatenate([mut, mut[:, -1:]], axis=1))
    muv = 0.5 * (jnp.concatenate([mut[:1, :], mut], axis=0) + jnp.concatenate([mut, mut[-1:, :]], axis=0))
    lev = lambda a: a.astype(real)[:, None, None]

    def final(records, field, mass, msf, offset=0.0):
        strip = interpolate_boundary_leaf(records, lead_seconds, cadence)
        target = _full_ring_target_from_leaf(strip, *field.shape, real)
        value = target / mass if msf is None else msf.astype(real)[None] * target / mass
        value = value + jnp.asarray(offset, real) if offset else value
        return jnp.where(_spec_rows(field.shape, width)[None], value.astype(field.dtype), field)

    u = final(u_c, bounded.u, lev(metrics.c1h) * muu[None] + lev(metrics.c2h), metrics.msfuy)
    v = final(v_c, bounded.v, lev(metrics.c1h) * muv[None] + lev(metrics.c2h), metrics.msfvx)
    theta = final(theta_c, bounded.theta, lev(metrics.c1h) * mut[None] + lev(metrics.c2h), None, THETA_T0)
    ph = final(ph_c, bounded.ph_perturbation, lev(metrics.c1f) * mut[None] + lev(metrics.c2f), None)
    phb_ring = _full_ring_target_from_leaf(interpolate_boundary_leaf(before.phb_bdy, lead_seconds, cadence),
                                           *ph.shape, ph.dtype)
    ph_total = jnp.where(_spec_rows(ph.shape, width)[None], phb_ring + ph, bounded.ph_total)
    return bounded.replace(u=u, v=v, theta=theta, ph_perturbation=ph, ph_total=ph_total)
