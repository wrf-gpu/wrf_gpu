"""v0.6.2 Fix N1: calc_p_rho_wrf(step=0) uses prep.t_save (WRF solve_em.F:1109-1116).

Default ON (GPUWRF_CALC_P_RHO_STEP0_TSAVE unset or != "0"); =0 restores v0.6.1
prep.theta_1 (step-start theta).
"""
from __future__ import annotations

import dataclasses
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

import jax.numpy as jnp
import numpy as np

REPO = Path(__file__).resolve().parents[2]


def test_n1_flag_registered_and_on_by_default() -> None:
    from gpuwrf.dynamics.core import calc_p_rho as cpr
    from gpuwrf.runtime import aot_cheap_key

    assert ("gpuwrf.dynamics.core.calc_p_rho", "_STEP0_TSAVE") in aot_cheap_key.IMPORT_TIME_ENV_CONSTANTS
    value = os.environ.get("GPUWRF_CALC_P_RHO_STEP0_TSAVE")
    assert cpr._STEP0_TSAVE is (value != "0")
    assert 'os.environ.get("GPUWRF_CALC_P_RHO_STEP0_TSAVE", "1") != "0"' in inspect.getsource(cpr)
    assert "theta_1=prep.t_save if _STEP0_TSAVE else prep.theta_1," in inspect.getsource(cpr.calc_p_rho_wrf)


def _probe_child(flag: str | None) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPUWRF_")}
    env.update(
        JAX_PLATFORMS="cpu",
        CUDA_VISIBLE_DEVICES="",
        JAX_ENABLE_X64="true",
        GPUWRF_FAST_DEFAULTS="1",
        GPUWRF_JAX_CACHE="0",
        GPUWRF_XLA_AUTOTUNE_CACHE="0",
        JAX_ENABLE_COMPILATION_CACHE="false",
        XLA_FLAGS="--xla_cpu_enable_fast_math=false --xla_cpu_max_isa=AVX",
        PYTHONPATH=str(REPO / "src"),
    )
    if flag is not None:
        env["GPUWRF_CALC_P_RHO_STEP0_TSAVE"] = flag
    code = r"""
import dataclasses, json
import jax
import jax.numpy as jnp
import numpy as np
import gpuwrf
from gpuwrf.dynamics.core import calc_p_rho as cpr
from gpuwrf.dynamics.core.small_step_prep import SmallStepPrepState

rng = np.random.default_rng(20261208)
nz, ny, nx = 6, 5, 4
mu_work = jnp.asarray(rng.normal(0.0, 15.0, (ny, nx)), jnp.float32)
muts = jnp.asarray(9.5e4 + rng.normal(0.0, 500.0, (ny, nx)), jnp.float32)
ph_work = jnp.asarray(rng.normal(0.0, 20.0, (nz + 1, ny, nx)), jnp.float32)
theta_work = jnp.asarray(rng.normal(0.0, 5000.0, (nz, ny, nx)), jnp.float32)
theta_1 = jnp.asarray(rng.normal(10.0, 5.0, (nz, ny, nx)), jnp.float32)
t_save = theta_1 + jnp.asarray(0.5, jnp.float32)
c2a = jnp.asarray(1.4e5 + rng.normal(0.0, 5e3, (nz, ny, nx)), jnp.float32)
alt = jnp.asarray(0.9 + rng.uniform(0.0, 0.4, (nz, ny, nx)), jnp.float32)
c1h = jnp.asarray(np.linspace(0.95, 0.1, nz), jnp.float32)
c2h = jnp.asarray(np.linspace(50.0, 2000.0, nz), jnp.float32)
rdnw = jnp.asarray(np.full(nz, -12.0), jnp.float32)
z3 = jnp.zeros_like(theta_work)
z2 = jnp.zeros_like(mu_work)
known = dict(
    rk_step=2, dt_rk=27.0, entry_state=None, theta_offset=jnp.asarray(300.0, jnp.float32),
    mu_work=mu_work, muts=muts, ph_work=ph_work, theta_work=theta_work,
    theta_1=theta_1, t_save=t_save, c2a=c2a, alt=alt, c1h=c1h, c2h=c2h, rdnw=rdnw,
)
kw = {
    f.name: known[f.name] if f.name in known
    else (f.default if f.default is not dataclasses.MISSING else (z2 if f.name.startswith(("mu", "msf")) else z3))
    for f in dataclasses.fields(SmallStepPrepState)
}
prep = SmallStepPrepState(**kw)
out = jax.jit(lambda p_: cpr.calc_p_rho_wrf(p_, step=0, non_hydrostatic=True))(prep)
# Reference WRF formulas directly (module_small_step_em.F:522-528)
_, p_tsave = cpr._calc_al_p(
    mu_work=mu_work, muts_total=muts, ph_work=ph_work, theta_work=theta_work,
    theta_1=t_save, c2a=c2a, alt=alt, c1h=c1h, c2h=c2h, rdnw=rdnw, t0=300.0,
)
_, p_theta1 = cpr._calc_al_p(
    mu_work=mu_work, muts_total=muts, ph_work=ph_work, theta_work=theta_work,
    theta_1=theta_1, c2a=c2a, alt=alt, c1h=c1h, c2h=c2h, rdnw=rdnw, t0=300.0,
)
print(json.dumps({
    "flag": bool(cpr._STEP0_TSAVE),
    "pm1_eq_p": bool(np.array_equal(np.asarray(out.pm1), np.asarray(out.p))),
    "max_vs_tsave": float(np.max(np.abs(np.asarray(out.p) - np.asarray(p_tsave)))),
    "max_vs_theta1": float(np.max(np.abs(np.asarray(out.p) - np.asarray(p_theta1)))),
    "tsave_vs_theta1": float(np.max(np.abs(np.asarray(p_tsave) - np.asarray(p_theta1)))),
}))
"""
    done = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_n1_default_uses_tsave_and_opt_out_uses_theta1() -> None:
    on = _probe_child(None)
    off = _probe_child("0")
    assert on["flag"] is True and off["flag"] is False
    assert on["pm1_eq_p"] is True and off["pm1_eq_p"] is True
    assert on["tsave_vs_theta1"] > 0.1
    assert on["max_vs_tsave"] == 0.0 and on["max_vs_theta1"] == on["tsave_vs_theta1"]
    assert off["max_vs_theta1"] == 0.0 and off["max_vs_tsave"] == off["tsave_vs_theta1"]
