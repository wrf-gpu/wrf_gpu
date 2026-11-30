"""First-own-step radiation caller against WRF 4.7.1 on RE01's 186 columns."""
import ctypes
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gpuwrf.config.paths import wrf_root
from gpuwrf.contracts.state import State, _state_field_shapes
from gpuwrf.coupling import physics_couplers as pc
from gpuwrf.runtime import operational_mode as op


@pytest.fixture(scope="module")
def pristine(tmp_path_factory):
    root = wrf_root()
    source = (root / "phys/module_radiation_driver.F").read_text()
    body = re.search(r"(?ims)^   SUBROUTINE cal_cldfra1\(.*?^   END SUBROUTINE cal_cldfra1$", source)[0]
    assert hashlib.sha256(body.encode()).hexdigest() == "cc7cfe27291445a099f43d3476e86e6a0f75124610d61d514650698da8643c60"
    wrapper = """
subroutine cloud(n,qv,qc,qi,qs,t,p,cf) bind(C)
use iso_c_binding
integer(c_int),value::n
real(c_float)::qv(n,1,1),qc(n,1,1),qi(n,1,1),qs(n,1,1),t(n,1,1),p(n,1,1),cf(n,1,1)
integer::flags(n,1,1)
call cal_cldfra1(cf,qv,qc,qi,qs,.true.,.true.,.true.,.true.,t,p,mp_physics=8,cldfra1_flag=flags, &
  ids=1,ide=n+1,jds=1,jde=2,kds=1,kde=2,ims=1,ime=n,jms=1,jme=1,kms=1,kme=1,its=1,ite=n,jts=1,jte=1,kts=1,kte=1)
end subroutine
"""
    directory = tmp_path_factory.mktemp("cal_cldfra1")
    (directory / "oracle.f90").write_text("module oracle\ncontains\n" + body + "\n" + wrapper + "end module\n")
    compiler = os.environ.get("FC") or shutil.which("gfortran") or "<USER_HOME>/miniconda3/envs/wrfbuild/bin/gfortran"
    subprocess.run([compiler, "-O2", "-ffp-contract=off", "-fPIC", "-shared", "-ffree-line-length-none",
                    "-I" + str(root / "frame"), "oracle.f90", "-o", "oracle.so"], cwd=directory, check=True)
    fn = ctypes.CDLL(str(directory / "oracle.so")).cloud
    fn.argtypes = [ctypes.c_int] + [np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")] * 7
    fn.restype = None
    return fn


def configuration(**updates):
    return SimpleNamespace(**(dict(icloud=1, icloud_bl=1, bl_pbl_physics=5, mp_physics=8,
                                   ra_sw_physics=4, ra_lw_physics=4, cu_physics=0) | updates))


def test_real_columns_and_graupel_only(pristine, monkeypatch):
    path = Path(__file__).parents[1] / "evidence_44968f439a/fixtures/rrtmg_mp_re_0227_v1.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "bba1a3e080010dbadbe39c48d07113858220d104faf18bb72f0735a5ee541ac0"
    with np.load(path) as f:
        qv, qc, qi, qs, qg, t, p = [np.concatenate((f["in_" + name], f["in_" + name][:1]))
                                    for name in ("qv", "qc", "qi", "qs", "qg", "t", "p_hyd")]
    qc[-1] = qi[-1] = qs[-1] = qg[-1] = 0
    qg[-1, 7] = 2e-5
    ncol, nz = qv.shape
    assert (ncol, nz) == (187, 44)
    def mass(a):
        return jnp.asarray(a.T[:, None, :], jnp.float32)
    grid = SimpleNamespace(nx=ncol, ny=1, nz=nz)
    state = State(**{k: jnp.zeros(v, jnp.float32) for k, v in _state_field_shapes(grid).items()})
    held = np.full_like(qv, .375)
    state = state.replace(_cast=False, qv=mass(qv), qc=mass(qc), qi=mass(qi), qs=mass(qs), qg=mass(qg),
                          p_total=mass(p), theta=mass(t / (p / np.float32(1e5)) ** np.float32(2 / 7)),
                          cldfra_bl=mass(held), qc_bl=mass(np.full_like(qc, 2e-5)),
                          qi_bl=mass(np.full_like(qi, 4e-7)), t_skin=jnp.full_like(state.t_skin, 290.))
    monkeypatch.setenv("GPUWRF_MYNN_SGS_CLOUD", "1")
    for enabled in (False, True):
        monkeypatch.setattr(op, "_RRTMG_FIRST_CLDFRA_WRF", enabled)
        @jax.jit
        def solve(state, first, lead):
            # Put the decision in the compiled caller, with a dynamic per-domain step.
            sw, lw, *_ = pc._rrtmg_column_inputs(
                state, None, time_utc="2026-02-28_00:00:00", lead_seconds=lead, use_mp_re=0,
                **op._rrtmg_pbl_cloud_kwargs(configuration(), first_timestep=first))
            return tuple(a[0] for a in (sw.cloud_fraction, lw.cloud_fraction, sw.qc, lw.qi, sw.T, sw.p))
        for first in (True, False):
            # For the enabled arm deliberately disagree with the clock proxy.
            lead = (1800. if first else 0.) if enabled else (0. if first else 1800.)
            sw, lw, co, io, t_in, p_in = map(np.asarray, solve(state, first, lead))
            expected = np.full(qv.shape, np.nan, dtype=np.float32, order="C")
            args = [np.ascontiguousarray(a, np.float32) for a in (qv,qc,qi,qs,t_in,p_in)]
            pristine(qv.size, *args, expected)
            assert all(np.isfinite(a).all() for a in (*args, expected, sw, lw, co, io))
            np.testing.assert_array_equal(sw, lw)
            np.testing.assert_array_equal(co, qc + np.where(qc < np.float32(1e-6), np.float32(2e-5), 0))
            np.testing.assert_array_equal(io, qi + np.where(qi < np.float32(1e-8), np.float32(4e-7), 0))
            if not first:
                np.testing.assert_array_equal(sw, held)
            elif enabled:
                np.testing.assert_allclose(sw, expected, atol=2e-5, rtol=0)
                assert sw[-1, 7] == expected[-1, 7] == 0
            else:
                np.testing.assert_allclose(sw, np.clip(1e5 * (qc+qi+qs+qg), 0, 1), atol=2e-7, rtol=0)
                assert sw[-1, 7] == 1 and expected[-1, 7] == 0
                assert (np.abs(sw[:-1]-expected[:-1]) > 2e-5).any(axis=1).sum() >= 100


@pytest.mark.parametrize("change", [{"mp_physics": 28}, {"ra_lw_physics": 1}, {"ra_sw_physics": 1},
                                    {"bl_pbl_physics": 1}, {"icloud_bl": 0}, {"cu_physics": 10}])
def test_selection_is_scoped(monkeypatch, change):
    monkeypatch.setattr(op, "_RRTMG_FIRST_CLDFRA_WRF", True)
    assert "first_mynn_cloud_step" not in op._rrtmg_pbl_cloud_kwargs(configuration(**change), first_timestep=True)


@pytest.mark.parametrize("setting,expected", [(None, True), ("0", False)])
def test_release_default_and_explicit_rollback(setting, expected):
    env = os.environ.copy()
    env.pop("GPUWRF_RRTMG_FIRST_CLDFRA_WRF", None)
    if setting is not None:
        env["GPUWRF_RRTMG_FIRST_CLDFRA_WRF"] = setting
    code = "from gpuwrf.runtime.operational_mode import _RRTMG_FIRST_CLDFRA_WRF as flag; print(int(flag))"
    value = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
    assert value.strip() == str(int(expected))
