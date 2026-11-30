"""Staging of the immutable RK1 operands for the native nested scalar update."""
import jax.numpy as jnp

from gpuwrf.coupling import boundary_apply as bdy
from gpuwrf.kernels.dyn_scalar_update import stage_update


def stage_inputs(reference, namelist, names, lead, xkhh, rk1_mu, physics, factor):
    m, cfg = namelist.metrics, namelist.boundary_config
    full_dt = float(namelist.dt_s)
    values, rates = [], []
    for name in names:
        records = getattr(reference, f'{name}_bdy')
        if name == 'qv':
            value = bdy.interpolate_boundary_leaf(records, lead, float(cfg.update_cadence_s))
            rate = bdy.boundary_tendency_leaf(records, lead, float(cfg.update_cadence_s))
        else:
            value, rate = bdy._scalar_record_value_rate_real4(records, lead, float(cfg.update_cadence_s))
        values.append(value)
        rates.append(rate)
    weights = [bdy._wrf_relax_weights(i, full_dt, cfg) for i in range(cfg.spec_bdy_width)]
    rk1_dt = full_dt / int(namelist.rk_order)
    proj = namelist.grid.projection
    origin = dict(q=jnp.stack([getattr(reference, n) for n in names]), mu=reference.mu_total)
    metrics = dict(tx=m.msftx, ty=m.msfty, ux=m.msfux, uy=m.msfuy, vx=m.msfvx, vy=m.msfvy,
                   c1=m.c1h, c2=m.c2h, rdzw=m.rdnw, fzm=m.fnm, fzp=m.fnp)
    forcing = dict(value=jnp.stack(values), rate=jnp.stack(rates),
                   weights=jnp.asarray(weights, jnp.float32).T / full_dt,
                   kh=xkhh, mu=rk1_mu, mass=m.c1h[:, None, None]*rk1_mu + m.c2h[:, None, None],
                   spacing=jnp.asarray([1./proj.dx_m, 1./proj.dy_m], jnp.float32),
                   coef=jnp.asarray(factor, jnp.float32)*jnp.float32(.015625) / jnp.float32(2*rk1_dt))
    if physics:
        missing = set(physics) - set(names)
        if missing:
            raise NotImplementedError(f'physics tendencies for untransported scalars: {sorted(missing)}')
        zero = jnp.zeros_like(reference.qv)
        forcing['phys'] = jnp.stack([physics.get(n, zero) for n in names])
    return origin, metrics, forcing


def apply_stage(state, reference, names, namelist, step, inputs, vel, limited_adv, pd_origin, make_preload):
    origin, metrics, forcing = inputs
    limited = limited_adv is not None
    current = dict(mu=state.mu_total)
    if limited:
        current['adv'] = jnp.stack(limited_adv)
    else:
        current.update(q=jnp.stack([getattr(state, n) for n in names]),
                       ru=vel.ru, rv=vel.rv, rom=vel.rom)
    if pd_origin is not None:
        origin = dict(mu=reference.mu_total, q=pd_origin)
        forcing = {}
    cfg = namelist.boundary_config
    result = stage_update(current, origin, metrics, forcing, dx=float(namelist.grid.projection.dx_m),
                          dy=float(namelist.grid.projection.dy_m), dt=float(step.dt_rk),
                          full_dt=float(namelist.dt_s), spec=int(cfg.spec_zone), relax=int(cfg.relax_zone),
                          monotonic=int(namelist.diff_6th_opt) == 2, limited=limited,
                          preloaded=pd_origin is not None, make_preload=make_preload)
    return state.replace(**{n: result[0][i] for i, n in enumerate(names)}), result[1:]
