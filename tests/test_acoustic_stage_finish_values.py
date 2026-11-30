"""The B4 finish kernel must give the values of the routines it replaces.

Those are small_step_finish_wrf and the WRF sumflux finalizer, on the staggered grids, with and without
the final-stage heating term. Sign-definite inputs keep the comparison free of cancellation, so a
few-ULP bound holds on any CPU (the two CPU graphs contract differently).
"""
import dataclasses
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from gpuwrf.dynamics.core import small_step_finish
from gpuwrf.dynamics.core.small_step_prep import SmallStepPrepState
from gpuwrf.kernels import acoustic_stage

NZ, NY, NX = 5, 6, 7
NAMES = ("u", "v", "w", "theta", "ru", "rv", "ww")


def _inputs(seed=0):
    rng = np.random.default_rng(seed)

    def field(*shape, lo=0.0, hi=1.0):
        return jnp.asarray(rng.uniform(lo, hi, shape), jnp.float32)

    mass, u, v, w = (NZ, NY, NX), (NZ, NY, NX + 1), (NZ, NY + 1, NX), (NZ + 1, NY, NX)
    used = dict(
        c1h=field(NZ, lo=.2), c2h=field(NZ, hi=500.), c1f=field(NZ + 1, lo=.2), c2f=field(NZ + 1, hi=500.),
        mut=field(NY, NX, lo=8e4, hi=9.5e4), muu=field(NY, NX + 1, lo=8e4, hi=9.5e4),
        muv=field(NY + 1, NX, lo=8e4, hi=9.5e4),
        msfuy=field(NY, NX + 1, lo=.9, hi=1.1), msfvx=field(NY + 1, NX, lo=.9, hi=1.1),
        msfty=field(NY, NX, lo=.9, hi=1.1),
        u_save=field(*u, lo=5, hi=30), v_save=field(*v, lo=5, hi=30), w_save=field(*w, lo=.5, hi=2),
        t_save=field(*mass, lo=5, hi=40), ww_save=field(*w, lo=1, hi=5), theta_offset=jnp.float32(300.0))
    scalars = {"rk_step": 3, "dt_rk": 18.0, "entry_state": None}
    prep = SmallStepPrepState(**{f.name: used.get(f.name, scalars.get(f.name, jnp.float32(0)))
                                 for f in dataclasses.fields(SmallStepPrepState)})
    acoustic = SimpleNamespace(
        u=field(*u, hi=3e3), v=field(*v, hi=3e3), w=field(*w, hi=3e2),
        theta=field(*mass), theta_coupled_work=field(*mass, hi=3e3), muts=field(NY, NX, lo=8e4, hi=9.5e4),
        ru_m=field(*u, hi=1e6), rv_m=field(*v, hi=1e6), ww_m=field(*w, hi=10),
        ph=field(*w), p=field(*mass), mu=field(NY, NX), ww=field(*w))
    return prep, acoustic, field(*mass, lo=-1e-3, hi=0.)  # heating with the sign of the other terms


@pytest.mark.parametrize("with_heat", [False, True])
def test_finish_kernel_matches_small_step_finish_and_sumflux(monkeypatch, with_heat):
    from gpuwrf.runtime.operational_mode import _finalize_time_averaged_scalar_mass_fluxes

    # The kernel implements the native REAL finish; the CPU test session runs with the legacy defaults.
    monkeypatch.setattr(small_step_finish, "_NATIVE_RK_FP32", True)
    prep, acoustic, heat = _inputs()
    trips, seconds = 4, 4 * 4.5
    seen = {}
    monkeypatch.setattr(small_step_finish, "_restore_prognostics",
                        lambda prep, u, v, w, theta, *rest: seen.update(u=u, v=v, w=w, theta=theta))
    heating = dict(h_diabatic=heat, h_diabatic_seconds=seconds) if with_heat else {}
    small_step_finish.small_step_finish_wrf(prep, acoustic, **heating)
    flux = _finalize_time_averaged_scalar_mass_fluxes(acoustic, prep, number_of_small_timesteps=trips)
    want = dict(seen, ru=flux.ru_full, rv=flux.rv_full, ww=flux.ww)
    got = dict(zip(NAMES, acoustic_stage.finish(prep, acoustic, heat if with_heat else None, seconds, trips, True)))
    for name in NAMES:
        assert got[name].shape == want[name].shape and got[name].dtype == jnp.float32, name
        np.testing.assert_allclose(np.asarray(got[name]), np.asarray(want[name], np.float32),
                                   rtol=1e-6, atol=0, err_msg=name)
    # The heating term and the live face masses are really exercised.
    if with_heat:
        plain = acoustic_stage.finish(prep, acoustic, None, seconds, trips, False)[3]
        assert float(jnp.max(jnp.abs(plain - got["theta"]))) > 1e-4
    same_mass = SimpleNamespace(**{**vars(acoustic), "muts": prep.mut})
    other = acoustic_stage.finish(prep, same_mass, None, seconds, trips, False)[0]
    assert float(jnp.max(jnp.abs(other - got["u"]))) > 1e-3
