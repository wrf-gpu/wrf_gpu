"""GPUWRF_SMALL_STEP_HYPSOMETRIC_FIX (default ON since v0.5.3, =0 opts out): wiring, key registration and the
pinned pristine-WRF oracle (CPU).

Oracle: the UNCHANGED pristine routines in WRF caller order, calc_p_rho_phi(config hypsometric_opt) -> calc_alt ->
small_step_prep (solve_em.F:3049/:4279, module_em.F:176, module_small_step_em.F:233), built by
tests/v025/diffusion_kernels/pristine_rk.py, on two real column patches (PROD d02 and WN3 nine-nest d03, highest terrain of each
domain; tests/fixtures/hypsometric, made by proofs/evidence_ddfc4e317d_hypso/tools/make_fixture.py). Unlike the diffusion-kernels "prep"
family, p and alt handed to pristine small_step_prep come from the pristine chain, not from the port. The port runs
its product REAL path (GPUWRF_FAST_DEFAULTS=1) in a subprocess because the flag and the REAL path resolve at import.
Deletion-sensitive: with the opt-out the released option-1 form misses the frozen diffusion-kernels rms bound by a factor > 10.
Full-domain numbers (6 domains) are in proofs/evidence_ddfc4e317d_hypso/RESULT.md.
"""
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/hypsometric"
WRF = Path("<USER_HOME>/src/wrf_pristine/WRF")
FC = os.environ.get("FC", "<USER_HOME>/miniconda3/envs/wrfbuild/bin/gfortran")


def test_flag_is_registered_and_on_by_default():
    from gpuwrf.dynamics.core import small_step_prep as prep
    from gpuwrf.runtime import aot_cheap_key
    assert ("gpuwrf.dynamics.core.small_step_prep", "_HYPSOMETRIC_FIX") in aot_cheap_key.IMPORT_TIME_ENV_CONSTANTS
    value = os.environ.get("GPUWRF_SMALL_STEP_HYPSOMETRIC_FIX")
    assert prep._HYPSOMETRIC_FIX is (value != "0")          # unset -> on; only "0" opts out
    assert '"GPUWRF_SMALL_STEP_HYPSOMETRIC_FIX", "1") != "0"' in inspect.getsource(prep)


def test_prep_uses_the_namelist_option_and_keeps_the_released_call_as_opt_out():
    from gpuwrf.dynamics.core import small_step_prep as prep
    from gpuwrf.runtime import operational_mode as op
    source = inspect.getsource(prep.small_step_prep_wrf)
    assert "if _HYPSOMETRIC_FIX and hypsometric_opt is not None:" in source
    assert "diagnose_pressure_al_alt(state, base_state, metrics, hypsometric_opt=int(hypsometric_opt))" in source
    assert source.count("diagnose_pressure_al_alt(state, base_state, metrics)") == 1   # the released call = opt-out
    assert "hypsometric_opt=int(namelist.hypsometric_opt)," in inspect.getsource(op._rk_scan_step)


def _oracle(fixture, tmp_path, opt_out):
    src = Path(__file__).resolve().parents[2]
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPUWRF_")}
    env.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", JAX_ENABLE_X64="true", GPUWRF_FAST_DEFAULTS="1", GPUWRF_JAX_CACHE="0",
               GPUWRF_XLA_AUTOTUNE_CACHE="0", JAX_ENABLE_COMPILATION_CACHE="false", PYTHONDONTWRITEBYTECODE="1",
               XLA_FLAGS="--xla_cpu_enable_fast_math=false --xla_cpu_max_isa=AVX", FC=FC,
               PYTHONPATH=os.pathsep.join(str(p) for p in (src / "src", src / "tests/v025/diffusion_kernels")))
    if opt_out:
        env["GPUWRF_SMALL_STEP_HYPSOMETRIC_FIX"] = "0"
    done = subprocess.run([sys.executable, "-B", __file__, str(fixture), str(tmp_path / "pristine")], env=env,
                          capture_output=True, text=True, timeout=1200)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("name", ["prod_d02_patch", "wn3_d03_patch"])
def test_prep_matches_the_pristine_chain_and_the_opt_out_does_not(name, tmp_path):
    if not Path(FC).exists() or not (WRF / "dyn_em/module_small_step_em.F").exists():
        pytest.skip("pristine WRF source or gfortran unavailable")
    on = _oracle(FIXTURES / f"{name}.npz", tmp_path, opt_out=False)
    off = _oracle(FIXTURES / f"{name}.npz", tmp_path, opt_out=True)
    assert on["fix"] is True and off["fix"] is False and on["hypsometric_opt"] == off["hypsometric_opt"] == 2
    assert on["finite"] and off["finite"]
    for field in ("c2a", "alt", "al"):                         # frozen diffusion-kernels operator bound
        assert on[field]["frozen_pass"], (field, on[field])
    assert on["c2a"]["max_rel"] <= 2e-6 and on["alt"]["max_rel"] <= 1e-6, on      # measured 9.5e-7 / 2.9e-7 on full domains
    assert on["c2a"]["max_ulp"] <= 32, on                                             # measured <= 14 (patches: 10, 11)
    # the released form: one-signed, rms a factor > 10 outside the frozen bound (measured 17-19 on these patches)
    assert not off["c2a"]["frozen_pass"] and not off["alt"]["frozen_pass"], off
    assert off["c2a"]["rms"] > 10 * off["c2a"]["rms_limit"] and off["c2a"]["max_abs"] > off["c2a"]["max_limit"], off
    assert -1.4e-3 < off["c2a"]["mean_signed_rel"] < -0.7e-3, off
    assert 3e-4 < off["alt"]["mean_signed_rel"] < 6e-4, off


if __name__ == "__main__":   # subprocess body: port small_step_prep_wrf (product REAL path) against the pristine chain
    import numpy as np
    fixture, work = Path(sys.argv[1]), Path(sys.argv[2])
    import jax, jax.numpy as jnp
    import gpuwrf  # noqa: F401  (applies the product defaults)
    from jax.experimental import pallas as pl
    from jax._src.pallas import pallas_call as pc
    from gpuwrf.contracts.grid import DycoreMetrics
    from gpuwrf.contracts.state import BaseState, State
    from gpuwrf.dynamics.core import small_step_prep as prepmod
    import pristine_rk
    original = pc.pallas_call
    pl.pallas_call = pc.pallas_call = lambda *args, **kw: original(*args, **{**kw, "interpret": True})
    assert prepmod._NATIVE_RK_FP32, "product REAL RK path expected"
    f32 = np.float32
    with np.load(fixture) as z:
        data = {k: z[k] for k in z.files}
    meta = json.loads(bytes(data.pop("meta")).decode())
    opt, dt = int(meta["hypsometric_opt"]), float(meta["dt_s"])
    arrays = {k: jnp.asarray(v, jnp.float32) for k, v in data.items()}
    s = State.tree_unflatten(None, [arrays.get("state_" + n) for n in State.__slots__])
    b = BaseState(**{n: arrays.get("base_" + n) for n in BaseState.__slots__})
    m = DycoreMetrics(**{n: arrays["metric_" + n] for n in DycoreMetrics._array_names()}, precision="fp32")
    assert b.alb is None
    prep = jax.jit(lambda s_, b_, m_: prepmod.small_step_prep_wrf(s_, 1, dt, metrics=m_, reference_state=None, base_state=b_,
                                                                 hypsometric_opt=opt))(s, b, m)
    port = {n: np.asarray(getattr(prep, n)) for n in ("c2a", "al", "alt")}
    if not (work / "oracle.so").exists():
        pristine_rk.ROUTINES = (*pristine_rk.ROUTINES, "calc_alt")
        pristine_rk.build(work)
    else:
        pristine_rk.ROUTINES = (*pristine_rk.ROUTINES, "calc_alt")
    mub, phb = data["base_mub"], data["base_phb"]
    c3f, c4f, c3h, c4h = (data["metric_" + n] for n in ("c3f", "c4f", "c3h", "c4h"))
    ptop = f32(data["metric_p_top"].reshape(()))
    assert opt == 2
    upper = c3f[1:, None, None] * mub[None] + c4f[1:, None, None] + ptop
    lower = c3f[:-1, None, None] * mub[None] + c4f[:-1, None, None] + ptop
    half = c3h[:, None, None] * mub[None] + c4h[:, None, None] + ptop
    alb = ((phb[1:] - phb[:-1]) / half / np.log(lower / upper)).astype(f32)   # hydrostatic inverse of phb, as the port's kernel
    o = pristine_rk.Oracle(work / "oracle.so", s.theta.shape)
    for n in pristine_rk.VECTORS + pristine_rk.FIELDS2:
        if hasattr(m, n):
            o.set(n, getattr(m, n))
    o.set("dts", dt); o.set("p0", 100000.); o.set("t0", 300.); o.set("ptop", ptop)
    mu, theta = data["state_mu_perturbation"], data["state_theta"]
    for n, v in (("alb", alb), ("mub", mub), ("mu_1", mu), ("mu_2", mu), ("muts", mub + mu), ("mut", mub + mu),
                 ("ph_1", data["state_ph_perturbation"]), ("ph_2", data["state_ph_perturbation"]), ("phb", phb),
                 ("pb", data["base_pb"]), ("t_1", theta - f32(300)), ("t_2", theta - f32(300)), ("ww", np.zeros_like(data["state_w"]))):
        o.set(n, v)
    for n in ("u", "v", "w"):
        o.set(n + "_1", data["state_" + n]); o.set(n + "_2", data["state_" + n])
    for n in ("qv", "qc", "qr", "qi", "qs", "qg"):
        o.set(n, data["state_" + n])
    for n in ("muu", "muv", "muus", "muvs"):
        o.set(n, getattr(prep, n))
    o.run("calc_p_rho_phi", opt)      # the wrapper hands this integer to hypsometric_opt
    o.run("calc_alt", 1)
    shape = tuple(s.theta.shape)
    want = {n: o.field(n, shape) for n in ("al", "alt")}
    o.run("small_step_prep", 1)
    want["c2a"] = o.field("c2a", shape)
    out = dict(fix=bool(prepmod._HYPSOMETRIC_FIX), hypsometric_opt=opt, shape=list(shape),
               finite=bool(all(np.isfinite(v).all() for v in (*port.values(), *want.values()))))
    for n in ("c2a", "alt", "al"):
        got, ref = port[n].astype(np.float64), want[n].astype(np.float64)
        err = got - ref
        rms, maxabs = float(np.sqrt(np.mean(err ** 2))), float(np.abs(err).max())
        rms_ref, max_ref = float(np.sqrt(np.mean(ref ** 2))), float(np.abs(ref).max())
        ulp = np.abs(err) / np.spacing(np.maximum(np.abs(want[n]), np.finfo(f32).tiny)).astype(np.float64)
        rel = err / np.maximum(np.abs(ref), 1e-30)
        out[n] = dict(max_abs=maxabs, rms=rms, rms_limit=2e-5 * max(1., rms_ref), max_limit=2e-4 * max(1., max_ref),
                      frozen_pass=bool(rms <= 2e-5 * max(1., rms_ref) and maxabs <= 2e-4 * max(1., max_ref)),
                      max_rel=float(np.abs(rel).max()), mean_signed_rel=float(rel.mean()), max_ulp=float(ulp.max()))
    print(json.dumps(out))
    sys.stdout.flush(); os._exit(0)
