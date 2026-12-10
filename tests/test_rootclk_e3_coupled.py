"""rootclk FA-C2-E3: the exact root walk (GPUWRF_ROOT_SPEC_STAGE_CLOCK=walk) uses WRF's COUPLED boundary records
for the relaxation targets (rings 1..relax_zone-1) and the end-of-step spec-zone reset, not the decoupled leaves.

Literal pristine-WRF references (no gpuwrf code in the expected values):
  * relax_bdy_dry (dyn_em/module_bc_em.F) -> relax_bdytend: fls = (bxs + dtbc*btxs) - (c1*mut+c2)*field
    (ru/rv coupled momentum, mass_weight for t' = theta - T0 and ph'); records coupled by real.exe.
  * spec_bdy_final (share/module_bc.F:2066, solve_em.F:4626-4705): spec-zone field = msf*(bxs + dtbc*btxs)/(c1*M+c2)
    with M = muts (t, ph) and muus/muvs = calc_mu_uv_1(muts) (u, v); msf only for u/v; mu uncoupled.
The released root forms both from the decoupled leaves; the deletion checks below require that form to miss WRF.
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gpuwrf.coupling import boundary_apply as ba
from gpuwrf.coupling import root_spec_walk as rsw
from gpuwrf.runtime import operational_mode as om
from scripts import o5_root_spec_walk_oracle as oracle
from test_o5_root_spec_walk import BW, CFG, INTERVAL, NX, NY, NZ, _case, _leaf, _sides
from test_v0234_nested_frozen_wrf_boundary_bundle import _wrf_relax

DT = 54.0
LEAD = 0.37 * INTERVAL   # well inside the record interval: the interpolation-form term is largest there


class _S(SimpleNamespace):
    def replace(self, _cast=True, **kw):
        d = dict(vars(self))
        d.update(kw)
        return _S(**d)


def _model(seed=3):
    """Boundary records (test_o5 _case) plus a model state whose mass differs from the boundary mass."""
    leaves, metrics, recs = _case()
    rng = np.random.default_rng(seed)
    tau = LEAD / INTERVAL
    mub = np.asarray(leaves.mub_bdy)  # only for shapes
    total_bdy = (1 - tau) * recs[0]["total"] + tau * recs[1]["total"]
    mu_total = total_bdy + 80.0 * rng.standard_normal((NY, NX))          # model mass != boundary mass
    phb = 2.0e4 + 1.0e3 * rng.random((NZ + 1, NY, NX))
    length = int(mub.shape[-1])
    fields = dict(
        theta=300.0 + 3.0 * rng.standard_normal((NZ, NY, NX)) + np.linspace(0, 60, NZ)[:, None, None],
        u=5.0 * rng.standard_normal((NZ, NY, NX + 1)),
        v=5.0 * rng.standard_normal((NZ, NY + 1, NX)),
        ph_perturbation=50.0 * rng.standard_normal((NZ + 1, NY, NX)),
        mu_perturbation=40.0 * rng.standard_normal((NY, NX)),
        mu_total=mu_total,
    )
    fields["ph_total"] = phb + fields["ph_perturbation"]
    state = _S(**vars(leaves), **{k: jnp.asarray(v) for k, v in fields.items()},
               phb_bdy=jnp.asarray(_leaf([_sides(phb), _sides(phb)], length)))
    msfty = 1.0 + 0.02 * rng.random((NY, NX))
    metrics = SimpleNamespace(**vars(metrics), msfty=jnp.asarray(msfty))
    return state, metrics, recs, fields, phb


def _target(recs, name):
    tau = LEAD / INTERVAL
    return (1 - tau) * recs[0][name] + tau * recs[1][name]


def _masses(metrics, mu_total):
    c = {n: np.asarray(getattr(metrics, n))[:, None, None] for n in ("c1h", "c2h", "c1f", "c2f")}
    muu = np.stack([oracle.mu_staggered_u(row) for row in mu_total])
    muv = np.stack([oracle.mu_staggered_u(col) for col in mu_total.T]).T
    return dict(h=c["c1h"] * mu_total + c["c2h"], f=c["c1f"] * mu_total + c["c2f"],
                u=c["c1h"] * muu + c["c2h"], v=c["c1h"] * muv + c["c2h"])


def _single_owner(shape):
    """Cells not claimed by two opposite relax rows at once (test_o5's 7-row grid: row 3 is both S and N
    ring 3; the native stencil lets one side own it, the literal oracle adds both).  Not a WRF case."""
    ny, nx = shape[-2:]
    y, x = np.arange(ny)[:, None], np.arange(nx)[None, :]
    return np.broadcast_to(~((2 * y == ny - 1) | (2 * x == nx - 1)), shape)


def _close(got, want, native, name, mask=None):
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    if mask is not None:
        got, want = got[mask], want[mask]
    scale = max(float(np.abs(want).max()), 1e-30)
    tol = 3e-5 * scale if native else 1e-10 * scale
    err = float(np.abs(got - want).max())
    assert err <= tol, (name, err, tol)


@pytest.fixture(params=[False, True], ids=["xla", "native"])
def native(request, monkeypatch):
    monkeypatch.setattr(ba, "_NATIVE_BOUNDARY_FP32", request.param)
    jax.clear_caches()
    yield request.param
    jax.clear_caches()


def _wrf_relax_expected(state, metrics, recs, fields):
    m = _masses(metrics, fields["mu_total"])
    msfuy, msfvx, msfty = (np.asarray(getattr(metrics, n))[None] for n in ("msfuy", "msfvx", "msfty"))
    return {
        "ru": _wrf_relax(m["u"] * fields["u"] / msfuy, _target(recs, "u"), dt=DT),
        "rv": _wrf_relax(m["v"] * fields["v"] / msfvx, _target(recs, "v"), dt=DT),
        "t": _wrf_relax(m["h"] * (fields["theta"] - 300.0), _target(recs, "t"), dt=DT) / msfty,
        "ph": _wrf_relax(m["f"] * fields["ph_perturbation"], _target(recs, "ph"), dt=DT) / msfty,
    }


def test_walk_relax_is_wrf_relax_bdy_dry_on_coupled_records(native) -> None:
    state, metrics, recs, fields, _ = _model()
    got = rsw.root_walk_relax(state, LEAD, metrics, DT, CFG)
    want = _wrf_relax_expected(state, metrics, recs, fields)
    for name, value in want.items():
        assert np.abs(value).max() > 0, name
        _close(getattr(got, name), value, native, name, mask=_single_owner(value.shape))
    # mu is uncoupled in WRF: unchanged from the released bundle.
    released = ba.specified_relax_dry_tendencies(state, LEAD, metrics, DT, CFG)
    np.testing.assert_array_equal(np.asarray(got.mu), np.asarray(released.mu))


def test_released_decoupled_relax_target_misses_wrf_when_the_masses_differ() -> None:
    """Deletion check: the released form (model mass * decoupled leaf) is not WRF's relax_bdy_dry."""
    state, metrics, recs, fields, _ = _model()
    released = ba.specified_relax_dry_tendencies(state, LEAD, metrics, DT, CFG)
    want = _wrf_relax_expected(state, metrics, recs, fields)
    for name in ("t", "ph", "ru", "rv"):
        keep = _single_owner(want[name].shape)
        diff = np.abs(np.asarray(getattr(released, name))[keep] - want[name][keep]).max()
        assert diff > 1e-4 * np.abs(want[name]).max(), name


def _wrf_spec_final_expected(state, metrics, recs, fields, phb):
    m = _masses(metrics, fields["mu_total"])
    ring = lambda shape: np.asarray(rsw._spec_rows(shape, CFG.spec_zone))[None]
    want = {}
    for name, field, mass, msf, offset in (
            ("u", "u", m["u"], np.asarray(metrics.msfuy)[None], 0.0),
            ("v", "v", m["v"], np.asarray(metrics.msfvx)[None], 0.0),
            ("t", "theta", m["h"], 1.0, 300.0),
            ("ph", "ph_perturbation", m["f"], 1.0, 0.0)):
        value = msf * _target(recs, name) / mass + offset
        want[field] = np.where(ring(fields[field].shape), value, fields[field])
    want["ph_total"] = np.where(ring(phb.shape), phb + want["ph_perturbation"], fields["ph_total"])
    return want


def test_walk_end_pin_is_wrf_spec_bdy_final(native) -> None:
    state, metrics, recs, fields, phb = _model()
    got = rsw.root_walk_spec_final(state, state, LEAD, metrics, CFG)
    want = _wrf_spec_final_expected(state, metrics, recs, fields, phb)
    for name, value in want.items():
        _close(getattr(got, name), value, native, name)
        ring = np.asarray(rsw._spec_rows(value.shape, CFG.spec_zone))[None] & np.ones(value.shape, bool)
        # Cells outside the spec zone are the input values, bit for bit.
        np.testing.assert_array_equal(np.asarray(getattr(got, name))[~ring], fields[name][~ring], err_msg=name)
    for name in ("mu_perturbation", "mu_total"):
        assert getattr(got, name) is getattr(state, name)


def test_released_decoupled_end_pin_misses_wrf_spec_bdy_final_inside_the_interval() -> None:
    """Deletion check: interpolating the decoupled leaf is not WRF's coupled record over the model mass."""
    state, metrics, recs, fields, phb = _model()
    want = _wrf_spec_final_expected(state, metrics, recs, fields, phb)
    pinned = ba._apply_3d_spec_only(state.theta, state.theta_bdy, LEAD, CFG)
    ring = np.asarray(rsw._spec_rows(pinned.shape, CFG.spec_zone))[None] & np.ones(pinned.shape, bool)
    diff = np.abs(np.asarray(pinned)[ring] - want["theta"][ring]).max()
    assert diff > 1e-3, diff


def test_production_seams_route_only_the_walk_to_the_coupled_forms() -> None:
    relax = inspect.getsource(om._specified_bdy_relax)
    assert "root_walk_relax if _root_spec_e3_active(namelist) else specified_relax_dry_tendencies" in relax
    step = inspect.getsource(om._physics_boundary_step_in_window)
    pin = step.split("bounded = apply_lateral_boundaries(", 1)[1]
    hook = pin.split("carry = carry.replace(census=observe_f2_state(", 1)[0]
    assert "if _root_spec_e3_active(namelist):" in hook
    assert "root_walk_spec_final(bounded, next_state, boundary_lead_seconds" in hook
    # WRF calls NO EOS after spec_bdy_final (solve_em.F:4549-4616); neither P nor AL is written after :11504.
    assert "diagnose_pressure" not in pin and "_refresh_grid_p" not in pin
    assert om.root_walk_relax is rsw.root_walk_relax and om.root_walk_spec_final is rsw.root_walk_spec_final


def test_e3_import_switch_registration_and_e1_interaction() -> None:
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys

    from gpuwrf.runtime import aot_cheap_key

    assert ("gpuwrf.coupling.root_spec_walk", "_ROOT_SPEC_COUPLED_E3") in aot_cheap_key.IMPORT_TIME_ENV_CONSTANTS

    def _probe(e1_val: str | None, e3_val: str | None) -> dict:
        env = {
            k: v for k, v in os.environ.items()
            if k not in {"GPUWRF_ROOT_SPEC_STAGE_CLOCK", "GPUWRF_ROOT_SPEC_COUPLED_E3"}
        }
        env.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
        if e1_val is not None:
            env["GPUWRF_ROOT_SPEC_STAGE_CLOCK"] = e1_val
        if e3_val is not None:
            env["GPUWRF_ROOT_SPEC_COUPLED_E3"] = e3_val
        code = (
            "import json; from types import SimpleNamespace; "
            "from gpuwrf.coupling import root_spec_walk as rsw; "
            "from gpuwrf.runtime import operational_mode as om; "
            "nl = SimpleNamespace(specified_bdy_cadence=True, run_boundary=True, "
            "grid=SimpleNamespace(bc=SimpleNamespace(source='wrfbdy')), "
            "boundary_config=SimpleNamespace(force_geopotential=True, nested_frozen_wrf_boundary_bundle=False)); "
            "print(json.dumps({'e3_const': bool(rsw._ROOT_SPEC_COUPLED_E3), "
            "'walk_active': bool(om._root_spec_walk_active(nl)), "
            "'e3_active': bool(om._root_spec_e3_active(nl))}))"
        )
        cp = subprocess.run([sys.executable, "-B", "-c", code], env=env, check=True, capture_output=True, text=True, timeout=120)
        return json.loads(cp.stdout.strip().splitlines()[-1])

    # Default: E1=walk, E3=1 -> both active.
    assert _probe(None, None) == {"e3_const": True, "walk_active": True, "e3_active": True}
    # E3=0 with E1=walk -> E1 alone, E3 inactive.
    assert _probe(None, "0") == {"e3_const": False, "walk_active": True, "e3_active": False}
    # E3=1 with E1=0 -> E3 explicitly inactive (no-op).
    assert _probe("0", "1") == {"e3_const": True, "walk_active": False, "e3_active": False}
    # Both 0 -> both inactive (v0.6.1).
    assert _probe("0", "0") == {"e3_const": False, "walk_active": False, "e3_active": False}
