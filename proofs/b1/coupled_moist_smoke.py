"""Thompson coupled moist-column tests: closure check + WRF residual parity.

Implements two separate, honest checks on `thompson_adapter` (both exit 1 on FAIL):

  1. `--mode closure` (default output: `proofs/b1/coupled_moist_smoke.json`):
     Tests water-mass closure against the unchanged 0.1% (`1e-3`) limit on the
     cloudy column where pristine WRF 4.7.1 itself closes (`qr` and `Nr` set to 0
     for frozen levels `k >= 13`; WRF relative residual `7.79e-5`, `wrf_gpu`
     `7.85e-5`). Also checks fp64 dtypes, evolution of all 11 written fields,
     surface precipitation accumulation (`+=`), and finiteness.

  2. `--mode wrf-residual` (default output: `proofs/b1/coupled_moist_wrf_residual_parity.json`):
     Runs the original extreme mixed-phase column (where rain overlaps snow/ice
     below 0 C at `k = 13..15`) and compares the total water residual against the
     stored pristine WRF 4.7.1 value in `proofs/b1/coupled_moist_wrf_reference.json`
     (`+0.583320 kg/m^2`, `2.6259%`). Pristine WRF 4.7.1 creates that same water
     because its Thompson rain limiter caps rain loss without capping the matching
     graupel gain (`module_mp_thompson.F`). No per-field check on the original
     column is shown as green (see sedimentation fall-speed order disclosure).

Running without `--mode` executes `--mode all` (both tests) and exits 1 if either fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from gpuwrf.contracts.grid import BCMetadata, GridSpec, Projection, TerrainProvenance, VerticalCoord
from gpuwrf.contracts.state import State, _state_field_shapes
from gpuwrf.coupling.physics_couplers import _thompson_column_from_state, thompson_adapter

GRAVITY = 9.80665
P0 = 100000.0
RD_CP = 287.0 / 1004.0
WRITTEN = ("theta", "qv", "qc", "qr", "qi", "qs", "qg", "Ni", "Nr", "Ns", "Ng")
ACCUMS = ("rain_acc", "snow_acc", "graupel_acc", "ice_acc")
ROOT = Path(__file__).resolve().parents[2]
REF_PATH = ROOT / "proofs" / "b1" / "coupled_moist_wrf_reference.json"
CLOSURE_OUT = ROOT / "proofs" / "b1" / "coupled_moist_smoke.json"
RESIDUAL_OUT = ROOT / "proofs" / "b1" / "coupled_moist_wrf_residual_parity.json"
CLOSURE_REL_LIMIT = 1.0e-3


def _grid(nz: int, ny: int, nx: int) -> GridSpec:
    projection = Projection("lambert", 30.0, -90.0, 3000.0, 3000.0, ny, nx)
    terrain = TerrainProvenance(
        source_path="analytic://b1-coupled-moist-smoke",
        sha256="analytic-b1-coupled-moist-smoke",
        shape=(ny, nx),
        units="m",
        projection_transform="flat",
        max_elevation_m=0.0,
        coastline_sanity_check_passed=True,
    )
    eta = jnp.linspace(1.0, 0.0, nz + 1, dtype=jnp.float64)
    vertical = VerticalCoord("hybrid_eta", nz, 5000.0, eta)
    bc = BCMetadata("ideal", ("w", "ph", "theta"), 1, "linear", True)
    return GridSpec(projection, terrain, vertical, bc, eta, jnp.zeros((ny, nx), dtype=jnp.float64))


def _moist_state(grid: GridSpec) -> State:
    shapes = _state_field_shapes(grid)
    arrays = {f: jnp.zeros(s, dtype=jnp.float64) for f, s in shapes.items()}
    nz, ny, nx = grid.nz, grid.ny, grid.nx

    p_col = jnp.linspace(92000.0, 25000.0, nz, dtype=jnp.float64)
    p = jnp.broadcast_to(p_col[:, None, None], (nz, ny, nx))
    z_faces = jnp.arange(nz + 1, dtype=jnp.float64) * 250.0
    ph = jnp.broadcast_to((GRAVITY * z_faces)[:, None, None], (nz + 1, ny, nx))
    T_col = jnp.linspace(285.0, 230.0, nz, dtype=jnp.float64)
    exner = (p_col / P0) ** RD_CP
    theta_col = T_col / exner
    theta = jnp.broadcast_to(theta_col[:, None, None], (nz, ny, nx))

    zk = jnp.arange(nz, dtype=jnp.float64)[:, None, None]
    qv = (6.0e-3 * jnp.exp(-zk / 8.0) + 1.0e-4) * jnp.ones((nz, ny, nx))
    warm = (zk < nz * 0.5).astype(jnp.float64)
    cold = (zk >= nz * 0.4).astype(jnp.float64)
    qc = 1.2e-3 * warm * jnp.ones((nz, ny, nx))
    qr = 6.0e-4 * warm * jnp.ones((nz, ny, nx))
    qi = 2.5e-4 * cold * jnp.ones((nz, ny, nx))
    qs = 4.0e-4 * cold * jnp.ones((nz, ny, nx))
    qg = 1.5e-4 * cold * jnp.ones((nz, ny, nx))

    arrays.update(
        p=p, p_total=p, p_perturbation=jnp.zeros_like(p),
        ph=ph, ph_total=ph, ph_perturbation=jnp.zeros_like(ph),
        theta=theta, qv=qv, qc=qc, qr=qr, qi=qi, qs=qs, qg=qg,
        Ni=1.0e4 * cold * jnp.ones((nz, ny, nx)),
        Nr=1.0e3 * warm * jnp.ones((nz, ny, nx)),
        Ns=5.0e2 * cold * jnp.ones((nz, ny, nx)),
        Ng=1.0e2 * cold * jnp.ones((nz, ny, nx)),
    )
    mu = jnp.ones((ny, nx), dtype=jnp.float64) * 90000.0
    arrays.update(mu=mu, mu_total=mu, mu_perturbation=jnp.zeros_like(mu))
    return State(**arrays)


def _closure_state(grid: GridSpec) -> State:
    """Same cloudy column, with qr and Nr zeroed for k >= 13 (no rain in frozen layers)."""
    base = _moist_state(grid)
    zk = jnp.arange(grid.nz, dtype=jnp.float64)[:, None, None]
    norain_frozen = (zk < 13).astype(jnp.float64)
    return base.replace(qr=base.qr * norain_frozen, Nr=base.Nr * norain_frozen)


def _load_wrf_reference() -> tuple[dict, str]:
    raw = REF_PATH.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def _column_budget(state: State, out: State, grid: GridSpec) -> dict:
    """Compute column water budget using the exact adapter input rho * dz weights."""
    col_in = _thompson_column_from_state(state, grid)
    m_col = np.asarray(col_in.rho, dtype=np.float64) * np.asarray(col_in.dz, dtype=np.float64)

    def _mass(s: State) -> np.ndarray:
        qtot = np.asarray(s.qv + s.qc + s.qr + s.qi + s.qs + s.qg, dtype=np.float64)
        return np.sum(np.moveaxis(qtot, 0, -1) * m_col, axis=-1)

    mass0 = _mass(state)
    mass1 = _mass(out)
    dm = mass1 - mass0
    precip_total = np.asarray(
        out.rain_acc + out.snow_acc + out.graupel_acc + out.ice_acc,
        dtype=np.float64,
    )
    signed_resid = dm + precip_total
    rel = np.abs(signed_resid) / np.maximum(mass0, 1e-30)
    idx = np.unravel_index(int(np.argmax(rel)), rel.shape)
    return {
        "m0_kg_m2": float(mass0[idx]),
        "dm_kg_m2": float(dm[idx]),
        "precip_kg_m2": float(precip_total[idx]),
        "signed_residual_kg_m2": float(signed_resid[idx]),
        "max_abs_residual_kg_m2": float(np.max(np.abs(signed_resid))),
        "max_rel_residual": float(np.max(rel)),
    }


def run_closure_test() -> dict:
    """Test 1: Water-mass closure (0.1% limit unchanged) on the column where WRF closes."""
    ref, ref_sha = _load_wrf_reference()
    ref_c = ref["closure_column_no_rain_frozen_k_ge_13"]
    nz, ny, nx = 32, 3, 3
    grid = _grid(nz, ny, nx)
    state = _closure_state(grid)
    dt = float(ref_c["dt_s"])

    out = thompson_adapter(state, dt, grid)

    fp64 = {f: str(getattr(out, f).dtype) for f in WRITTEN + ACCUMS}
    all_fp64 = all(v == "float64" for v in fp64.values())
    deltas = {f: float(jnp.max(jnp.abs(getattr(out, f) - getattr(state, f)))) for f in WRITTEN}
    evolved = {f: deltas[f] > 0.0 for f in WRITTEN}
    all_evolved = all(evolved.values())
    accum = {f: float(jnp.max(getattr(out, f))) for f in ACCUMS}
    accum_incremented = any(accum[f] > 0.0 for f in ACCUMS)
    finite = all(bool(jnp.all(jnp.isfinite(getattr(out, f)))) for f in WRITTEN + ACCUMS)

    budget = _column_budget(state, out, grid)
    closure_rel = budget["max_rel_residual"]
    closure_limit = float(ref_c["closure_relative_limit"])
    assert closure_limit == CLOSURE_REL_LIMIT
    closure_pass = closure_rel < closure_limit
    passed = bool(all_fp64 and all_evolved and accum_incremented and finite and closure_pass)

    record = {
        "schema": "gpuwrf.b1.coupled_moist_closure.v2",
        "test": "water_closure_no_rain_in_frozen_layers",
        "scenario": "cloudy column with qr=0 and Nr=0 for k>=13 (where pristine WRF 4.7.1 closes), 32 levels",
        "dt_s": dt,
        "verdict": "PASS" if passed else "FAIL",
        "overall_pass": passed,
        "pass": passed,
        "fp64_all_written_fields": all_fp64,
        "field_dtypes": fp64,
        "all_moisture_number_fields_evolve": all_evolved,
        "per_field_max_abs_delta": deltas,
        "field_evolved": evolved,
        "precip_accumulators_incremented": accum_incremented,
        "precip_accum_max_mm": accum,
        "all_finite": finite,
        "budget": budget,
        "water_closure_max_rel_residual": closure_rel,
        "water_closure_limit": closure_limit,
        "water_closure_pass": closure_pass,
        "wrf_reference_relative_residual": float(ref_c["wrf_relative_residual"]),
        "wrf_reference_file": REF_PATH.relative_to(ROOT).as_posix(),
        "wrf_reference_sha256": ref_sha,
        "wrf_source_sha256": ref["provenance"]["wrf_source_sha256"],
    }
    CLOSURE_OUT.parent.mkdir(parents=True, exist_ok=True)
    CLOSURE_OUT.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def run_wrf_residual_parity_test() -> dict:
    """Test 2: Original extreme column total water residual vs stored pristine WRF 4.7.1 value.

    Original WRF 4.7.1 creates +0.583320 kg/m^2 (2.6259%) on this column because its
    Thompson rain limiter caps rain loss without capping the matching graupel gain at
    levels k=13..15 where rain meets snow/ice below 0 C. No per-field check on this
    column is shown as green.
    """
    ref, ref_sha = _load_wrf_reference()
    ref_o = ref["original_extreme_mixed_phase_column"]
    nz, ny, nx = 32, 3, 3
    grid = _grid(nz, ny, nx)
    state = _moist_state(grid)
    dt = float(ref_o["dt_s"])

    out = thompson_adapter(state, dt, grid)
    finite = all(bool(jnp.all(jnp.isfinite(getattr(out, f)))) for f in WRITTEN + ACCUMS)
    budget = _column_budget(state, out, grid)

    wrf_resid = float(ref_o["wrf_residual_kg_m2"])
    wrf_rel = float(ref_o["wrf_relative_residual"])
    abs_tol = float(ref_o["total_residual_abs_tolerance_kg_m2"])
    rel_tol = float(ref_o["total_residual_rel_tolerance"])

    resid_diff_kg_m2 = abs(budget["signed_residual_kg_m2"] - wrf_resid)
    rel_diff = abs(budget["max_rel_residual"] - wrf_rel)
    parity_pass = (resid_diff_kg_m2 <= abs_tol) and (rel_diff <= rel_tol)
    passed = bool(finite and parity_pass)

    record = {
        "schema": "gpuwrf.b1.coupled_moist_wrf_residual_parity.v1",
        "test": "original_column_total_residual_vs_pristine_wrf",
        "scenario": ref_o["column_rule"],
        "dt_s": dt,
        "verdict": "PASS" if passed else "FAIL",
        "overall_pass": passed,
        "pass": passed,
        "all_finite": finite,
        "port_budget": budget,
        "wrf_reference": {
            "wrf_version": ref["provenance"]["wrf_version"],
            "wrf_source_file": ref["provenance"]["wrf_source_file"],
            "wrf_source_sha256": ref["provenance"]["wrf_source_sha256"],
            "wrf_input_bin_sha256": ref["provenance"]["wrf_original_column_input_bin_sha256"],
            "wrf_output_bin_sha256": ref["provenance"]["wrf_original_column_output_bin_sha256"],
            "wrf_m0_kg_m2": float(ref_o["wrf_m0_kg_m2"]),
            "wrf_residual_kg_m2": wrf_resid,
            "wrf_relative_residual": wrf_rel,
            "reference_file": REF_PATH.relative_to(ROOT).as_posix(),
            "reference_file_sha256": ref_sha,
        },
        "total_residual_abs_diff_kg_m2": resid_diff_kg_m2,
        "total_residual_abs_tolerance_kg_m2": abs_tol,
        "total_residual_rel_diff": rel_diff,
        "total_residual_rel_tolerance": rel_tol,
        "total_residual_parity_pass": parity_pass,
        "per_field_parity_gated": False,
        "why_wrf_creates_water": ref_o["why_wrf_does_not_close_on_this_column"],
        "sedimentation_order_disclosure": ref_o["sedimentation_order_disclosure"],
    }
    RESIDUAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    RESIDUAL_OUT.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Thompson coupled moist-column closure and WRF residual parity checks.")
    parser.add_argument("--mode", choices=("closure", "wrf-residual", "all"), default="all")
    args = parser.parse_args(argv)

    if args.mode == "closure":
        rec = run_closure_test()
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0 if rec["pass"] else 1
    if args.mode == "wrf-residual":
        rec = run_wrf_residual_parity_test()
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0 if rec["pass"] else 1

    rec_closure = run_closure_test()
    rec_resid = run_wrf_residual_parity_test()
    ok = bool(rec_closure["pass"] and rec_resid["pass"])
    combined = {
        "verdict": "PASS" if ok else "FAIL",
        "overall_pass": ok,
        "closure": rec_closure,
        "wrf_residual_parity": rec_resid,
    }
    print(json.dumps(combined, indent=2, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
