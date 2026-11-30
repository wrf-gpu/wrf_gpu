"""Regression checks for B4 executable selection and the staggered finish ABI."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from gpuwrf.kernels import acoustic_stage
from gpuwrf.runtime import aot_cheap_key


def test_resolved_acoustic_stage_opt_in_changes_cache_key(monkeypatch):
    monkeypatch.setattr(acoustic_stage, "ENABLED", False)
    off = aot_cheap_key.module_const_env_hash()
    monkeypatch.setattr(acoustic_stage, "ENABLED", True)
    assert aot_cheap_key.module_const_env_hash() != off


@pytest.mark.parametrize("with_flux", [False, True])
def test_native_finish_keeps_staggered_outputs_in_one_call(with_flux):
    # Trace the PROD d02 ABI without allocating the arrays. Numerical correctness
    # is measured separately against the original WRF operators.
    nz, ny, nx = 44, 117, 267
    def arg(*shape):
        return jax.ShapeDtypeStruct(shape, jnp.float32)
    mass, u, v, w = arg(nz, ny, nx), arg(nz, ny, nx+1), arg(nz, ny+1, nx), arg(nz+1, ny, nx)
    prep = dict(c1h=arg(nz), c2h=arg(nz), c1f=arg(nz+1), c2f=arg(nz+1),
                mut=arg(ny, nx), muu=arg(ny, nx+1), muv=arg(ny+1, nx),
                msfuy=arg(ny, nx+1), msfvx=arg(ny+1, nx), msfty=arg(ny, nx),
                u_save=u, v_save=v, w_save=w, t_save=mass, ww_save=w, theta_offset=arg())
    work = dict(u=u, v=v, w=w, theta=mass, theta_coupled_work=mass, muts=arg(ny, nx),
                ru_m=u, rv_m=v, ww_m=w)

    def finish(p, a, heat):
        return acoustic_stage.finish(SimpleNamespace(**p), SimpleNamespace(**a), heat, 18., 4, with_flux)

    traced = jax.make_jaxpr(finish)(prep, work, mass).jaxpr
    calls = [e for e in traced.eqns if e.primitive.name == "pallas_call"]
    assert len(calls) == 1
    expected = [u, v, w, mass] + ([u, v, w] if with_flux else [])
    assert [(v.aval.shape, v.aval.dtype) for v in calls[0].outvars] == [(x.shape, x.dtype) for x in expected]
    assert list(traced.outvars) == list(calls[0].outvars)
