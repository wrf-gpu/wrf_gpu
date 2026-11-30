"""v0.13 CONSOLIDATED OPERATIONAL FUNCTIONAL SMOKE.

Goal (v0.13 "completely functional" gate): every physics option this port
advertises as OPERATIONAL -- i.e. one whose State adapter is threaded into the
operational scan (``runtime.operational_mode._SCAN_WIRED_OPTIONS`` +
``coupling.scan_adapters`` + ``coupling.physics_dispatch``) -- must ACTUALLY RUN
in the integration and produce finite, physical output, AND must measurably
MUTATE its expected fields (it truly ran, not a silent no-op).

POSITIONING: OPERATIONAL = wired into the scan and runs end-to-end here.
REFERENCE-ONLY (oracle infra only, fail-closed in the scan) is intentionally NOT
covered -- those are validated by their per-scheme oracle proofs, not by this
integration gate. This module is the self-documenting cross-check that the
OPERATIONAL surface is genuinely functional.

AUTHORITATIVE ENTRYPOINT
------------------------
Microphysics / surface-layer / PBL / cumulus / radiation are exercised through
``operational_mode._physics_step_forcing`` -- the EXACT per-step physics block the
operational scan body runs (dispatcher-selected mp -> surface-layer/land -> PBL ->
GWDO -> cumulus -> SW/LW radiation, in WRF physics-driver call order), gated first
by the real fail-closed authority ``_resolve_operational_suite``. Land-surface
(Noah-MP / Noah-classic) is exercised through the EXACT coupler steps the scan
calls (``noahmp_surface_step`` / ``noahclassic_surface_step``).

DISCIPLINE
----------
* NO masking / clamps / self-compare / synthetic happy-path. A scheme that breaks
  or is inert is reported as a real "not fully functional" finding (xfail with a
  precise reason), never silently skipped.
* CPU-only (the operational physics block is JIT-traceable on CPU == lowerable on
  the GPU scan). Tiny idealized columns keep the whole module fast (~<2 min on
  4 CPU cores).

Run (CPU, cores 24-27, NO GPU):
  JAX_PLATFORMS=cpu PYTHONPATH=src TF_CPP_MIN_LOG_LEVEL=3 taskset -c 24-27 \
      python -m pytest tests/test_v013_operational_smoke.py -q
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from gpuwrf.contracts.grid import (
    BCMetadata,
    DycoreMetrics,
    GridSpec,
    Projection,
    TerrainProvenance,
    VerticalCoord,
)
from gpuwrf.contracts.physics_registry import (
    ACCEPTED_BL_PBL_PHYSICS,
    ACCEPTED_CU_PHYSICS,
    ACCEPTED_MP_PHYSICS,
    ACCEPTED_RA_LW_PHYSICS,
    ACCEPTED_RA_SW_PHYSICS,
    ACCEPTED_SF_SFCLAY_PHYSICS,
)
from gpuwrf.contracts.state import State, Tendencies, _state_field_shapes
from gpuwrf.config.paths import wrf_run_dir
from gpuwrf.coupling.scan_adapters import (
    CU_SCAN_ADAPTERS,
    CU_STATELESS_SCAN_ADAPTERS,
    MP_SCAN_ADAPTERS,
    PBL_SCAN_ADAPTERS,
    SFCLAY_SCAN_ADAPTERS,
)
from gpuwrf.runtime.operational_mode import (
    DEFAULT_BL_PBL_PHYSICS,
    DEFAULT_MP_PHYSICS,
    OperationalNamelist,
    UnsupportedSchemeSelection,
    _SCAN_WIRED_OPTIONS,
    _apply_post_rk_microphysics,
    _microphysics_wrf_order_enabled,
    _physics_step_forcing,
    _resolve_operational_suite,
)
from gpuwrf.runtime.operational_state import initial_operational_carry

ROOT = Path(__file__).resolve().parents[1]
TIME_UTC = "2019-05-21T12:00:00Z"  # local noon over the Canary projection -> SW active

P0_PA, R_D, C_P, GRAVITY = 1.0e5, 287.0, 1004.0, 9.80665


# ============================================================================
# Authoritative OPERATIONAL set per category (derived from the scan-wiring; the
# disabled option 0 is excluded, it means "no scheme runs in that slot").
# sf_surface is special: it is wired via the use_noahmp toggle (Noah-MP=4) and
# the explicit Noah-classic (=2) hook, NOT via _SCAN_WIRED_OPTIONS, so it is
# enumerated explicitly below.
# ============================================================================
OPERATIONAL_MP = tuple(o for o in _SCAN_WIRED_OPTIONS["mp_physics"] if o != 0)
OPERATIONAL_BL = tuple(o for o in _SCAN_WIRED_OPTIONS["bl_pbl_physics"] if o != 0)
OPERATIONAL_SF_SFCLAY = tuple(o for o in _SCAN_WIRED_OPTIONS["sf_sfclay_physics"] if o != 0)
OPERATIONAL_CU = tuple(o for o in _SCAN_WIRED_OPTIONS["cu_physics"] if o != 0)
OPERATIONAL_RA_SW = tuple(o for o in _SCAN_WIRED_OPTIONS["ra_sw_physics"] if o != 0)
OPERATIONAL_RA_LW = tuple(o for o in _SCAN_WIRED_OPTIONS["ra_lw_physics"] if o != 0)
OPERATIONAL_SF_SURFACE = (2, 4)  # Noah-classic (explicit hook) + Noah-MP (use_noahmp)


# ============================================================================
# Minimal idealized grid + state builders (the validated b2 C-grid pattern: a
# deep, moist, windy column that gives every scheme something to act on).
# ============================================================================
def _grid(nz: int = 24, ny: int = 4, nx: int = 4, dx_m: float = 3000.0) -> GridSpec:
    eta = jnp.linspace(1.0, 0.0, nz + 1, dtype=jnp.float64)
    projection = Projection("lambert", 28.3, -16.4, dx_m, dx_m, nx, ny)
    terrain_meta = TerrainProvenance(
        source_path="v013-op-smoke", sha256="v013-op-smoke", shape=(ny, nx), units="m",
        projection_transform="native-wrf-lambert", max_elevation_m=0.0,
        coastline_sanity_check_passed=True,
    )
    vertical = VerticalCoord("hybrid_eta", nz, 5000.0, eta)
    bc = BCMetadata("ideal", (), 1, "linear", True)
    metrics = DycoreMetrics.flat(
        ny=ny, nx=nx, nz=nz, eta_levels=eta, top_pressure_pa=5000.0, provenance="v013-op-smoke-flat",
    )
    return GridSpec(projection, terrain_meta, vertical, bc, eta, jnp.zeros((ny, nx)), metrics=metrics)


def _cpu_tendencies(grid: GridSpec) -> Tendencies:
    """CPU-allocated zero tendencies (bypasses the GPU-only ``Tendencies.zeros``)."""

    nz, ny, nx = grid.nz, grid.ny, grid.nx
    z = lambda shape: jnp.zeros(shape, dtype=jnp.float64)  # noqa: E731
    return Tendencies(
        z((nz, ny, nx + 1)), z((nz, ny + 1, nx)), z((nz + 1, ny, nx)),
        z((nz, ny, nx)), z((nz, ny, nx)), z((nz, ny, nx)), z((nz + 1, ny, nx)), z((ny, nx)),
    )


def _base_state(grid: GridSpec, *, dz_m: float = 300.0, seed: int = 3) -> State:
    """Deep, moist, windy stratiform-ish column (b2 pattern, deterministic)."""

    nz, ny, nx = grid.nz, grid.ny, grid.nx
    rng = np.random.default_rng(seed)
    fields = {n: jnp.zeros(s, dtype=jnp.float64) for n, s in _state_field_shapes(grid).items()}
    z_iface = np.arange(nz + 1) * dz_m
    z_mid = 0.5 * (z_iface[:-1] + z_iface[1:])
    theta_col = 300.0 + 0.004 * z_mid
    p_col = P0_PA * (1.0 - GRAVITY * z_mid / (C_P * 290.0)) ** (C_P / R_D)

    def m3(base, noise):
        return jnp.asarray(base[:, None, None] + noise * rng.standard_normal((nz, ny, nx)), dtype=jnp.float64)

    fields["theta"] = m3(theta_col, 0.3)
    fields["p"] = m3(p_col, 50.0)
    fields["p_total"] = fields["p"]
    fields["qv"] = jnp.clip(m3(0.012 * np.exp(-z_mid / 3000.0), 5.0e-4), 0.0, None)
    fields["qc"] = jnp.clip(m3(np.where(z_mid < 4000.0, 4.0e-4, 0.0), 2.0e-5), 0.0, None)
    fields["qr"] = jnp.clip(m3(np.where((z_mid > 500.0) & (z_mid < 3000.0), 1.0e-4, 0.0), 1.0e-5), 0.0, None)
    fields["qi"] = jnp.clip(m3(np.where(z_mid > 6000.0, 5.0e-5, 0.0), 1.0e-6), 0.0, None)
    fields["qs"] = jnp.clip(m3(np.where(z_mid > 5000.0, 3.0e-5, 0.0), 1.0e-6), 0.0, None)
    fields["Ni"] = jnp.clip(m3(np.where(z_mid > 6000.0, 5.0e3, 0.0), 1.0e2), 0.0, None)
    fields["Nr"] = jnp.clip(m3(np.where((z_mid > 500.0) & (z_mid < 3000.0), 1.0e4, 0.0), 1.0e2), 0.0, None)
    fields["Ns"] = jnp.clip(m3(np.where(z_mid > 5000.0, 5.0e3, 0.0), 1.0e2), 0.0, None)
    fields["Nc"] = jnp.clip(m3(np.where(z_mid < 4000.0, 1.0e8, 0.0), 1.0e6), 0.0, None)
    fields["Nn"] = jnp.clip(m3(np.full(nz, 1.0e8), 1.0e6), 0.0, None)
    fields["u"] = jnp.asarray(6.0 + 0.5 * rng.standard_normal((nz, ny, nx + 1)), dtype=jnp.float64)
    fields["v"] = jnp.asarray(-2.0 + 0.5 * rng.standard_normal((nz, ny + 1, nx)), dtype=jnp.float64)
    fields["w"] = jnp.asarray(0.05 * rng.standard_normal((nz + 1, ny, nx)), dtype=jnp.float64)
    fields["qke"] = jnp.full((nz, ny, nx), 0.4, dtype=jnp.float64)
    ph = jnp.asarray(np.broadcast_to(GRAVITY * z_iface[:, None, None], (nz + 1, ny, nx)), dtype=jnp.float64)
    fields["ph"] = ph
    fields["ph_total"] = ph
    xland = np.ones((ny, nx))
    xland[:, nx // 2:] = 2.0
    fields["xland"] = jnp.asarray(xland, dtype=jnp.float64)
    fields["t_skin"] = jnp.asarray(np.where(xland > 1.5, 299.5, 304.0), dtype=jnp.float64)
    fields["soil_moisture"] = jnp.full((ny, nx), 0.3, dtype=jnp.float64)
    fields["mavail"] = jnp.where(jnp.asarray(xland) > 1.5, 1.0, 0.4).astype(jnp.float64)
    fields["roughness_m"] = jnp.where(jnp.asarray(xland) > 1.5, 2.85e-3, 0.15).astype(jnp.float64)
    fields["ustar"] = jnp.full((ny, nx), 0.3, dtype=jnp.float64)
    fields["rhosfc"] = jnp.full((ny, nx), 1.15, dtype=jnp.float64)
    fields["mu_total"] = jnp.full((ny, nx), 1.0e5, dtype=jnp.float64)
    fields["mu"] = jnp.full((ny, nx), 9.0e4, dtype=jnp.float64)
    fields["lu_index"] = jnp.zeros((ny, nx), dtype=jnp.int32)
    return State(**fields)


def _convective_state(grid: GridSpec, *, dz_m: float = 400.0, seed: int = 5) -> State:
    """Conditionally-unstable, near-saturated, warm-SST column so the deep-cumulus
    closures (KF/BMJ/Grell-Freitas) actually TRIGGER (a stratiform b2 profile does
    not, which would make a cumulus mutation assertion a false negative)."""

    nz, ny, nx = grid.nz, grid.ny, grid.nx
    rng = np.random.default_rng(seed)
    fields = {n: jnp.zeros(s, dtype=jnp.float64) for n, s in _state_field_shapes(grid).items()}
    z_iface = np.arange(nz + 1) * dz_m
    z_mid = 0.5 * (z_iface[:-1] + z_iface[1:])
    theta_col = 298.0 + 0.0035 * z_mid
    p_col = P0_PA * (1.0 - GRAVITY * z_mid / (C_P * 295.0)) ** (C_P / R_D)

    def m3(base, noise):
        return jnp.asarray(base[:, None, None] + noise * rng.standard_normal((nz, ny, nx)), dtype=jnp.float64)

    fields["theta"] = m3(theta_col, 0.2)
    fields["p"] = m3(p_col, 30.0)
    fields["p_total"] = fields["p"]
    qv = np.where(z_mid < 2000.0, 0.018, 0.016 * np.exp(-(z_mid - 2000.0) / 3000.0))
    fields["qv"] = jnp.clip(m3(qv, 3.0e-4), 1.0e-6, None)
    fields["qc"] = jnp.clip(m3(np.where(z_mid < 3000.0, 3.0e-4, 0.0), 2.0e-5), 0.0, None)
    fields["u"] = jnp.asarray(4.0 + 0.3 * rng.standard_normal((nz, ny, nx + 1)), dtype=jnp.float64)
    fields["v"] = jnp.asarray(1.0 + 0.3 * rng.standard_normal((nz, ny + 1, nx)), dtype=jnp.float64)
    fields["w"] = jnp.asarray(0.2 + 0.05 * rng.standard_normal((nz + 1, ny, nx)), dtype=jnp.float64)
    fields["qke"] = jnp.full((nz, ny, nx), 0.6, dtype=jnp.float64)
    ph = jnp.asarray(np.broadcast_to(GRAVITY * z_iface[:, None, None], (nz + 1, ny, nx)), dtype=jnp.float64)
    fields["ph"] = ph
    fields["ph_total"] = ph
    fields["xland"] = jnp.ones((ny, nx), dtype=jnp.float64)
    fields["t_skin"] = jnp.full((ny, nx), 303.0, dtype=jnp.float64)
    fields["soil_moisture"] = jnp.full((ny, nx), 0.35, dtype=jnp.float64)
    fields["mavail"] = jnp.full((ny, nx), 0.8, dtype=jnp.float64)
    fields["roughness_m"] = jnp.full((ny, nx), 0.1, dtype=jnp.float64)
    fields["ustar"] = jnp.full((ny, nx), 0.4, dtype=jnp.float64)
    fields["rhosfc"] = jnp.full((ny, nx), 1.15, dtype=jnp.float64)
    fields["mu_total"] = jnp.full((ny, nx), 1.0e5, dtype=jnp.float64)
    fields["mu"] = jnp.full((ny, nx), 9.0e4, dtype=jnp.float64)
    fields["lu_index"] = jnp.zeros((ny, nx), dtype=jnp.int32)
    # qv_flux drives the Tiedtke surface-moisture forcing; seed a realistic value.
    fields["qv_flux"] = jnp.full((ny, nx), 1.0e-4, dtype=jnp.float64)
    return State(**fields)


def _wrf_convective_case(grid: GridSpec, *, seed: int = 5) -> tuple[GridSpec, State]:
    """Hydrostatically self-consistent version of ``_convective_state`` for callers staged like WRF phy_prep.

    The legacy cumulus callers pass WRF's ``P=p_hyd``/``P8W=p_hyd_w`` (from MU and the hybrid
    coefficients) and dry ``th_phy``. ``DycoreMetrics.flat`` sets ``c1h=eta`` (WRF's terrain-following
    coordinate has ``c1=1, c2=0``), so its hydrostatic surface pressure is ~560 hPa, and
    ``_convective_state`` stores a dry theta in the theta_m leaf. Here: sigma metrics (c1=1, c2=0),
    p = p_hyd from MU, heights from the hypsometric equation, theta_m = theta*(1+Rv/Rd*qv); same
    conditionally-unstable, near-saturated profile (dry theta 298 K + 3.5 K/km, qv 18 g/kg below 2 km).
    """

    nz, ny, nx = grid.nz, grid.ny, grid.nx
    metrics = dataclasses.replace(grid.metrics, c1h=jnp.ones((nz,)), c2h=jnp.zeros((nz,)),
                                  c1f=jnp.ones((nz + 1,)), c2f=jnp.zeros((nz + 1,)))
    grid = dataclasses.replace(grid, metrics=metrics)
    base = _convective_state(grid, seed=seed)
    eta = np.asarray(grid.metrics.c3f, np.float64)
    p_top = float(np.asarray(grid.metrics.p_top))
    mu = 1.0e5 - p_top
    p_face_dry = p_top + mu * eta  # first guess for the level heights
    z_est = 287.0 * 285.0 / 9.81 * np.log(1.0e5 / (0.5 * (p_face_dry[:-1] + p_face_dry[1:])))
    rng = np.random.default_rng(seed)
    qv = np.clip(np.where(z_est < 2000.0, 0.018, 0.016 * np.exp(-(z_est - 2000.0) / 3000.0))[:, None, None]
                 + 3.0e-4 * rng.standard_normal((nz, ny, nx)), 1.0e-6, None)
    qc = np.clip(np.where(z_est < 3000.0, 3.0e-4, 0.0)[:, None, None] + 2.0e-5 * rng.standard_normal((nz, ny, nx)), 0.0, None)
    faces = [np.full((ny, nx), p_top)]
    for k in range(nz - 1, -1, -1):  # phy_prep :4950-4957 (dnw < 0)
        faces.append(faces[-1] - (1.0 + qv[k] + qc[k]) * mu * float(grid.metrics.dnw[k]))
    pw = np.stack(faces[::-1])
    p = 0.5 * (pw[:-1] + pw[1:])
    theta = (298.0 + 0.0035 * z_est)[:, None, None] + 0.2 * rng.standard_normal((nz, ny, nx))
    tv = theta * (p / 1.0e5) ** (287.0 / 1004.5) * (1.0 + 0.608 * qv)
    zw = np.concatenate([np.zeros((1, ny, nx)), np.cumsum(287.0 * tv / 9.81 * np.log(pw[:-1] / pw[1:]), axis=0)])
    f64 = lambda a: jnp.asarray(a, jnp.float64)
    state = base.replace(theta=f64(theta * (1.0 + (461.6 / 287.0) * qv)), qv=f64(qv), qc=f64(qc), p=f64(p),
                         ph=f64(9.81 * zw), mu=f64(np.full((ny, nx), mu)))
    return grid, state


def _namelist(grid: GridSpec, *, dt_s: float = 20.0, **over) -> OperationalNamelist:
    """Build a CPU operational namelist (from_grid's Tendencies.zeros is GPU-only)."""

    base = OperationalNamelist.from_grid(grid, dt_s=dt_s, tendencies=_cpu_tendencies(grid))
    return dataclasses.replace(
        base, time_utc=TIME_UTC, run_physics=True, radiation_cadence_steps=1, **over
    )


def _maxabs(a) -> float:
    return float(np.max(np.abs(np.asarray(a))))


def _changed(after, before, *, atol: float = 0.0) -> bool:
    return not np.allclose(np.asarray(after), np.asarray(before), atol=atol)


def _all_finite(state: State) -> bool:
    for leaf in jax.tree_util.tree_leaves(state):
        a = np.asarray(leaf)
        if np.issubdtype(a.dtype, np.floating) and not np.all(np.isfinite(a)):
            return False
    return True


# ============================================================================
# 0. The operational set is self-consistent (adapter table == scan-wired set).
# ============================================================================
def test_operational_set_is_consistent_with_adapter_tables() -> None:
    """Every scan-wired non-zero option (except the default-coupler-backed ones)
    has a concrete adapter; conversely every adapter is in the scan-wired set."""

    # microphysics: mp=8 is the default thompson_adapter and mp=28 the v0.16
    # aerosol-aware thompson_aero_adapter; both are coupler-backed and routed
    # explicitly in the step (not in MP_SCAN_ADAPTERS).
    assert set(MP_SCAN_ADAPTERS) | {DEFAULT_MP_PHYSICS, 28} >= set(OPERATIONAL_MP)
    assert set(MP_SCAN_ADAPTERS) <= set(OPERATIONAL_MP)
    # PBL: bl=5 MYNN + bl=2 MYJ are routed explicitly in the step (not in the table);
    # bl=9 CAM-UW likewise (v0.3.4): operational_mode calls camuw_pbl_adapter
    # explicitly and threads OperationalCarry.camuw_pbl -- assert that route exists.
    import inspect

    from gpuwrf.coupling.scan_adapters import camuw_pbl_adapter
    from gpuwrf.runtime import operational_mode
    from gpuwrf.runtime.operational_state import OperationalCarry

    explicit_pbl = {DEFAULT_BL_PBL_PHYSICS, 2, 16, 17}
    if 9 in OPERATIONAL_BL:
        assert 9 not in PBL_SCAN_ADAPTERS
        assert callable(camuw_pbl_adapter)
        assert "camuw_pbl" in {f.name for f in dataclasses.fields(OperationalCarry)}
        assert "camuw_pbl_adapter(" in inspect.getsource(operational_mode)
        explicit_pbl |= {9}
    if 10 in OPERATIONAL_BL:
        from gpuwrf.coupling.temf import pbl_step,surface_step
        assert callable(pbl_step) and callable(surface_step)
        assert 'temf' in {f.name for f in dataclasses.fields(OperationalCarry)}
        assert 'pbl_step(next_state,' in inspect.getsource(operational_mode)
        explicit_pbl |= {10}
    if 4 in OPERATIONAL_BL:
        from gpuwrf.coupling.qnse_adapter import qnse_pbl_step,qnse_surface_step
        assert callable(qnse_pbl_step) and callable(qnse_surface_step)
        assert 'qnse' in {f.name for f in dataclasses.fields(OperationalCarry)}
        assert 'qnse_pbl_step(' in inspect.getsource(operational_mode)
        explicit_pbl |= {4}
    assert set(PBL_SCAN_ADAPTERS) | explicit_pbl >= set(OPERATIONAL_BL)
    assert set(PBL_SCAN_ADAPTERS) <= set(OPERATIONAL_BL)
    # surface layer: sf=5 MYNN-sfclay (default) + sf=2 Janjic are routed explicitly.
    assert set(SFCLAY_SCAN_ADAPTERS) | {5, 2, 4, 10} >= set(OPERATIONAL_SF_SFCLAY)
    assert set(SFCLAY_SCAN_ADAPTERS) <= set(OPERATIONAL_SF_SFCLAY)
    # Resident cuplus uses an explicit raw-RK route, like the resident PBLs.
    from gpuwrf.coupling.cuplus import driver as cuplus_driver
    assert callable(cuplus_driver)
    assert 'cuplus' in {f.name for f in dataclasses.fields(OperationalCarry)}
    assert 'cuplus.driver(before,' in inspect.getsource(operational_mode)
    assert set(CU_SCAN_ADAPTERS) | {7,10,11} == set(OPERATIONAL_CU)
    assert set(CU_STATELESS_SCAN_ADAPTERS) <= set(CU_SCAN_ADAPTERS)


# ============================================================================
# 1. MICROPHYSICS -- every operational mp option runs in the step and condenses
#    moisture (qv changes). mp neighbours (PBL/cumulus/radiation) disabled so the
#    qv change is attributable to microphysics.
# ============================================================================
# mp=14 (WDM5) was scan-wired (MP_SCAN_ADAPTERS[14], _SCAN_WIRED_OPTIONS) but
# MISSING from the physics-dispatch routable table (coupling.physics_dispatch._MP_ENTRIES),
# so _resolve_operational_suite REJECTED it (advertised-operational but unroutable).
# CLOSED 2026-06-08: added _mp_entry(14, microphysics_wdm5, wdm5_physics_tendency) to
# _MP_ENTRIES. WDM5 now routes + runs functionally, so the gap set is empty.
_MP_DISPATCH_GAP: set[int] = set()


@pytest.mark.parametrize("mp", OPERATIONAL_MP)
def test_microphysics_operational_runs_and_mutates(mp: int) -> None:
    grid = _grid()
    state = _base_state(grid)
    if mp in (50,51,52,53,55,56,11):
        state = state.ensure_conditional_leaves(mp_physics=mp)
    nml = _namelist(grid, mp_physics=mp, bl_pbl_physics=0, sf_sfclay_physics=0, cu_physics=0)

    if mp in _MP_DISPATCH_GAP:
        pytest.xfail(
            f"mp_physics={mp} (WDM5) is scan-wired (MP_SCAN_ADAPTERS[{mp}], "
            "_SCAN_WIRED_OPTIONS) but MISSING from coupling.physics_dispatch._MP_ENTRIES "
            "-> _resolve_operational_suite (the operational fail-closed authority) "
            "REJECTS it, so it is advertised-operational but cannot run. Add the "
            "_mp_entry(14, 'gpuwrf.physics.microphysics_wdm5', 'wdm5_physics_tendency') "
            "dispatch row to close this."
        )

    _resolve_operational_suite(nml)  # operational authority must accept it
    carry = initial_operational_carry(state)
    forcing = _physics_step_forcing(carry, nml, 0.0, run_radiation=False)
    after = forcing.state
    if _microphysics_wrf_order_enabled():
        # WRF order (solve_em.F:3809): MP is the post-RK call, never entry physics.
        assert not _changed(after.qv, state.qv), f"mp={mp} still ran in entry physics"
        if mp == 56:
            # Preserve every real microstep in the unchanged JAX body. CPU
            # opt0 avoids the measured opt3 LLVM timeout; no NumPy arithmetic.
            import importlib.util
            from pathlib import Path
            path=Path(__file__).resolve().parents[1]/'proofs/evidence_d4647f4d81/cpu_executor.py'
            spec=importlib.util.spec_from_file_location('ntu_cpu_executor',path)
            helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
            with helper.CompiledCPUExecutor():
                after = _apply_post_rk_microphysics(after, nml)
        else:
            after = _apply_post_rk_microphysics(after, nml)
    assert _all_finite(after), f"mp={mp} produced a non-finite field"
    # microphysics condenses/evaporates -> moisture must change (not a no-op).
    assert _changed(after.qv, state.qv), f"mp={mp} did not mutate qv (silent no-op)"


# ============================================================================
# 2. PBL -- every operational PBL option runs and mixes momentum (u or v change).
#    mp/cumulus/radiation disabled so the u/v change is attributable to the PBL.
#    bl=2 (MYJ) is mandatorily paired with sf=2 (Janjic Eta); covered as a pair.
# ============================================================================
# bl=9 CAM-UW (v0.3.4) consumes surface-driver HFX/QFX/UST -> paired with sf=5 (fail-closed otherwise);
# its TKE is WRF's diagnosed TKE_PBL (eddy_scheme='diag_TKE', OperationalCarry.camuw_pbl), not State.qke.
_PBL_SFCLAY_PAIR = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 7: 1, 8: 1, 9: 5, 10: 10, 11: 1, 12: 1, 16: 1, 17: 1, 99: 1}
_PBL_TKE_SCHEMES = {2, 4, 5, 8, 11, 12}  # Shin-Hong TKE updates only in diag=1.


@pytest.mark.parametrize("bl", OPERATIONAL_BL)
def test_pbl_operational_runs_and_mixes(bl: int) -> None:
    grid = _grid()
    state = _base_state(grid)
    sf = _PBL_SFCLAY_PAIR[bl]
    if bl == 11:
        # Registry.EM_COMMON:1119 declares REAL QKE; use its REAL4 caller input,
        # rather than the legacy all-fp64 smoke fixture, for exact hold bytes.
        state = state.replace(_cast=False, qke=state.qke.astype(jnp.float32))
    nml = _namelist(
        grid, mp_physics=0, bl_pbl_physics=bl, sf_sfclay_physics=sf, cu_physics=0, use_noahmp=False
    )
    if bl in (16,17):
        from gpuwrf.coupling.epsilon_pbl import seed_epsilon_pbl_state
        state=seed_epsilon_pbl_state(state,bl)
        nml=dataclasses.replace(nml,rad_rk_tendf=1,use_flux_advection=True)
    _resolve_operational_suite(nml)
    if bl in (2,4,10,16,17):  # resident surface/PBL memory (MYJSFC/QNSE/TEMF/EEPS) is seeded at init
        from gpuwrf.runtime.operational_mode import _initial_carry_for_run
        carry = _initial_carry_for_run(state,nml)
    else:
        carry = initial_operational_carry(state)
    forcing = _physics_step_forcing(carry, nml, 0.0, run_radiation=False)
    if bl == 17:
        # Original KEPS :212-237 initializes on calls 1 AND 2, returning zero
        # tendencies. Exercise its third call before asserting active mixing.
        for step in (2,3):
            carry=forcing.carry.replace(state=forcing.state)
            forcing=_physics_step_forcing(carry,nml,(step-1)*nml.dt_s,run_radiation=False)
    after = forcing.state
    assert _all_finite(after), f"bl={bl} produced a non-finite field"
    # PBL mixes momentum: u or v must change (mp is off, so this is the PBL).
    if bl in (16,17):
        assert np.any(np.asarray(forcing.dry_tendencies.ru_tendf)) or np.any(np.asarray(forcing.dry_tendencies.rv_tendf))
        assert int(after.epsilon_pbl_step)==(3 if bl==17 else 1)
    else:
        assert _changed(after.u, state.u) or _changed(after.v, state.v), (
            f"bl={bl} did not mutate u/v (silent no-op)"
        )
    if bl == 11:
        # Registry.EM_COMMON:2475 defaults shinhong_tke_diag to 0.
        # Original module_bl_shinhong.F:1478 gates the TKE calculation;
        # its only TKE write is :1603, inside that diag=1 block through :1608.
        assert nml.shinhong_tke_diag == 0
        assert after.qke.dtype == state.qke.dtype
        assert np.asarray(after.qke).tobytes() == np.asarray(state.qke).tobytes()
    elif bl in _PBL_TKE_SCHEMES:
        assert _changed(after.qke, state.qke), f"bl={bl} (TKE scheme) did not update qke"
    if bl == 4:
        # Mandatory QNSE pair: cover the surface handles in the SAME coupled
        # call. Recompiling the identical bl=4/sf=4 configuration separately
        # took hundreds of CPU seconds in the measured shared smoke.
        assert _changed(after.ustar,state.ustar) or _changed(after.theta_flux,state.theta_flux)


def test_shinhong_diag1_operational_updates_tke() -> None:
    """Actual diag=1 caller mutates TKE; functional coverage, not oracle parity."""
    grid = _grid()
    state = _base_state(grid)
    state = state.replace(_cast=False, qke=state.qke.astype(jnp.float32))
    nml = _namelist(grid, mp_physics=0, bl_pbl_physics=11,
                    sf_sfclay_physics=1, cu_physics=0, use_noahmp=False,
                    shinhong_tke_diag=1)
    _resolve_operational_suite(nml)
    carry = initial_operational_carry(state)
    after = _physics_step_forcing(carry, nml, 0.0, run_radiation=False).state
    assert nml.shinhong_tke_diag == 1
    assert _all_finite(after), "Shin-Hong diag=1 produced a non-finite field"
    assert _changed(after.u, state.u) or _changed(after.v, state.v)
    # Original module_bl_shinhong.F:1478,1603: this mode computes/writes TKE.
    assert _changed(after.qke, state.qke), "Shin-Hong diag=1 did not update qke"


# ============================================================================
# 3. SURFACE LAYER -- every operational sfclay option runs and writes the
#    kinematic surface-flux handles (ustar / theta_flux). mp/PBL/cumulus disabled.
#    sf=2 (Janjic) is mandatorily paired with bl=2 (MYJ); covered as a pair.
# ============================================================================
_SFCLAY_PARAM = tuple(o for o in OPERATIONAL_SF_SFCLAY if o not in (2,4))


@pytest.mark.parametrize("sf", _SFCLAY_PARAM)
def test_sfclay_operational_runs_and_writes_fluxes(sf: int) -> None:
    grid = _grid()
    state = _base_state(grid)
    nml = _namelist(
        grid, mp_physics=0, bl_pbl_physics=sf if sf in (4,10) else 0, sf_sfclay_physics=sf, cu_physics=0, use_noahmp=False
    )
    _resolve_operational_suite(nml)
    if sf in (4,10):
        from gpuwrf.runtime.operational_mode import _initial_carry_for_run
        carry = _initial_carry_for_run(state,nml)
    else:
        carry = initial_operational_carry(state)
    forcing = _physics_step_forcing(carry, nml, 0.0, run_radiation=False)
    after = forcing.state
    assert _all_finite(after), f"sf={sf} produced a non-finite field"
    assert _changed(after.ustar, state.ustar) or _changed(after.theta_flux, state.theta_flux), (
        f"sf={sf} did not write surface-flux handles (silent no-op)"
    )


def test_myj_pair_operational_runs_and_mutates() -> None:
    """bl=2 (MYJ PBL) + sf=2 (Janjic Eta sfclay) is the mandatory MYJ pair; it
    covers both the bl=2 and sf=2 operational options. The pair must mix momentum,
    update the TKE carry (qke), and write a real ustar."""

    grid = _grid()
    state = _base_state(grid)
    nml = _namelist(
        grid, mp_physics=0, bl_pbl_physics=2, sf_sfclay_physics=2, cu_physics=0, use_noahmp=False
    )
    suite = _resolve_operational_suite(nml)
    assert suite.pbl.option == 2 and suite.surface_layer.option == 2
    from gpuwrf.runtime.operational_mode import _initial_carry_for_run
    carry = _initial_carry_for_run(state, nml)  # seeds the resident MYJSFC memory
    forcing = _physics_step_forcing(carry, nml, 0.0, run_radiation=False)
    after = forcing.state
    assert _all_finite(after), "MYJ pair produced a non-finite field"
    assert _changed(after.u, state.u) or _changed(after.v, state.v), "MYJ did not mix momentum"
    assert _changed(after.qke, state.qke), "MYJ did not update the TKE carry (qke)"


@pytest.mark.parametrize("bl,sf", [(2, 5), (5, 2), (2, 1), (1, 2)])
def test_myj_pairing_fails_closed_when_unpaired(bl: int, sf: int) -> None:
    """MYJ(2)/Janjic(2) must be selected together; a half-pair fails closed."""

    grid = _grid()
    nml = _namelist(grid, bl_pbl_physics=bl, sf_sfclay_physics=sf, use_noahmp=False)
    with pytest.raises(UnsupportedSchemeSelection):
        _resolve_operational_suite(nml)


# ============================================================================
# 4. CUMULUS -- the deep-convective closures must TRIGGER on a conditionally
#    unstable column and produce convective precip (rainc_acc > 0). mp/PBL off and
#    a larger dt so the cumulus step accumulates a measurable adjustment.
# ============================================================================
# cu=6 (modified Tiedtke) needs the WRF RQVFTEN/RQVBLTEN moisture-forcing hand-off.
# The operational runtime now threads RQVFTEN from the flux-form qv-advection
# diagnostic and RQVBLTEN from the PBL qv increment; selecting cu=6 without the
# flux-form path fails closed instead of advertising an inert scheme.
# cu=16 (New-Tiedtke, v0.23 F2) shares the Tiedtke-family flux-form
# moisture-advection requirement, so it also gets its own dedicated test below.
# cu=5/93 (Grell-3D / Grell-Devenyi) act only >= 4 points from the boundary
# (WRF ibegc/iendc), so the 4x4 smoke grid has no active column: they get their
# own 12x12 coupled smoke in tests/test_v034_grell_cumulus_wiring.py.
# cu=3 (Grell-Freitas) has the same lateral band (module_cu_gf_wrfdrv.F:264-277) and is
# scale-aware: at 3 km its updraft area fraction caps at frh_thresh, so a saturated cloud
# base shuts deep GF off (module_cu_gf_deep.F:462-471, :663 ierr=231 -- WRF's own rule, which
# the port reproduces). It runs below on a 12x12 grid (4x4 interior columns) at dx = 9 km.
# cu=4 (scale-aware SAS) reads WRF phy_prep p_hyd from mu_total + metrics; on this idealized
# column pristine WRF itself rejects every column at the 200 hPa cloud-depth (cthk) filter
# (verified with the proofs/v034/scalesas oracle), so its trigger/cadence test lives in
# tests/test_v034_scalesas_wiring.py on an oracle-active column.
# CuPlus requires its actual PBL/surface producers and Thompson/RRTMG profile;
# MP=0/PBL=0 below is intentionally unsupported. Its original active-column RK
# gates are tests/v040/cuplus/test_rk_caller.py, and the coupled receipts use
# the real 44-level Swiss domain with each admitted producer pairing.
_CU_TRIGGERING = tuple(o for o in OPERATIONAL_CU if o not in (4, 6, 16, 5, 93, 7, 10, 11))


@pytest.mark.parametrize('cu',[7,10,11])
def test_cuplus_refuses_missing_physics_producers(cu):
    grid=_grid()
    nml=_namelist(grid,mp_physics=0,bl_pbl_physics=0,sf_sfclay_physics=0,cu_physics=cu)
    with pytest.raises(UnsupportedSchemeSelection,match='cuplus'):
        _resolve_operational_suite(nml)


@pytest.mark.parametrize("cu", _CU_TRIGGERING)
def test_cumulus_operational_triggers_and_rains(cu: int) -> None:
    if cu in (14, 94, 95, 96, 99):
        from test_v040_sas94 import _active_setup
        grid,state,nml = _active_setup(cu)
    else:
        grid, state = _wrf_convective_case(_grid(ny=12, nx=12, dx_m=9000.0) if cu == 3 else _grid())
        # GF's closure reads the surface-driver HFX/QFX; sf=0 has none (module_surface_driver.F:1490
        # returns before any surface call), so GF gets the revised-MM5 surface layer.
        nml = _namelist(grid, dt_s=300.0, mp_physics=0, bl_pbl_physics=0, sf_sfclay_physics=1 if cu == 3 else 0,
                        cu_physics=cu)
    _resolve_operational_suite(nml)
    from gpuwrf.runtime.operational_mode import _initial_carry_for_run
    carry = _initial_carry_for_run(state, nml) if cu in (14,94,95,96,99) else initial_operational_carry(state)
    from gpuwrf.coupling.cu_forcing import cu_forcing_required, initial_cu_forcing
    if cu_forcing_required(cu):  # evidence-9810c01210: WRF's held RTHFTEN/RQVFTEN (zero at itimestep 1)
        carry = carry.replace(cu_forcing=initial_cu_forcing(state.theta))
    forcing = _physics_step_forcing(carry, nml, 0.0, run_radiation=False)
    after = forcing.state
    assert _all_finite(after), f"cu={cu} produced a non-finite field"
    # Deep convection fires on the unstable column: convective precip + heating.
    assert _maxabs(after.rainc_acc) > 0.0, f"cu={cu} did not trigger (no convective precip)"
    assert _changed(after.theta, state.theta), f"cu={cu} did not apply a convective tendency"


def test_cumulus_tiedtke_operational_triggers_with_real_qvften() -> None:
    """cu=6 (Tiedtke) runs through the operational physics step with real WRF-style
    RQVFTEN forcing from the flux-form qv-advection diagnostic, not a synthetic
    direct kernel injection."""

    grid, state = _wrf_convective_case(_grid())
    nml = _namelist(
        grid,
        dt_s=900.0,
        mp_physics=0,
        bl_pbl_physics=0,
        sf_sfclay_physics=0,
        cu_physics=6,
        use_flux_advection=True,
        moist_adv_opt=2,
    )
    _resolve_operational_suite(nml)
    # WRF hands the scheme the PREVIOUS step's held RQVFTEN (evidence-9810c01210 F14): seed it from the
    # flux-form qv-advection diagnostic and run itimestep 2 (WRF zeroes the forcing at step 1).
    from gpuwrf.runtime.operational_mode import _tiedtke_qvften_from_flux_advection
    qvften = _tiedtke_qvften_from_flux_advection(state, nml).astype(state.theta.dtype)
    carry = initial_operational_carry(state).replace(cu_forcing=(jnp.zeros_like(state.theta), qvften))
    forcing = _physics_step_forcing(carry, nml, float(nml.dt_s), run_radiation=False)
    after = forcing.state
    assert _all_finite(after), "cu=6 produced a non-finite field"
    assert _maxabs(after.rainc_acc) > 0.0, "cu=6 did not trigger (no convective precip)"
    assert _changed(after.theta, state.theta), "cu=6 did not apply a convective tendency"


def test_cumulus_ntiedtke_operational_triggers_with_real_forcing() -> None:
    """cu=16 (New-Tiedtke, v0.23 F2) runs through the operational physics step
    with real WRF-style RQVFTEN forcing (flux-form qv-advection diagnostic +
    PBL increment) and RTHFTEN (accumulated physics theta forcing) -- the
    machine-precision-proven kernel driven end-to-end, no synthetic injection."""

    grid, state = _wrf_convective_case(_grid())
    nml = _namelist(
        grid,
        dt_s=900.0,
        mp_physics=0,
        bl_pbl_physics=0,
        sf_sfclay_physics=0,
        cu_physics=16,
        use_flux_advection=True,
        moist_adv_opt=2,
    )
    _resolve_operational_suite(nml)
    # WRF hands the scheme the PREVIOUS step's held RQVFTEN (evidence-9810c01210 F14): seed it from the
    # flux-form qv-advection diagnostic and run itimestep 2 (WRF zeroes the forcing at step 1).
    from gpuwrf.runtime.operational_mode import _tiedtke_qvften_from_flux_advection
    qvften = _tiedtke_qvften_from_flux_advection(state, nml).astype(state.theta.dtype)
    carry = initial_operational_carry(state).replace(cu_forcing=(jnp.zeros_like(state.theta), qvften))
    forcing = _physics_step_forcing(carry, nml, float(nml.dt_s), run_radiation=False)
    after = forcing.state
    assert _all_finite(after), "cu=16 produced a non-finite field"
    assert _maxabs(after.rainc_acc) > 0.0, "cu=16 did not trigger (no convective precip)"
    assert _changed(after.theta, state.theta), "cu=16 did not apply a convective tendency"


def test_cumulus_ntiedtke_requires_qvften_source() -> None:
    """cu=16 must fail closed when the operational scan cannot diagnose RQVFTEN."""

    grid = _grid()
    nml = _namelist(
        grid,
        dt_s=900.0,
        mp_physics=0,
        bl_pbl_physics=0,
        sf_sfclay_physics=0,
        cu_physics=16,
        use_flux_advection=False,
    )
    with pytest.raises(UnsupportedSchemeSelection):
        _resolve_operational_suite(nml)


def test_cumulus_tiedtke_requires_qvften_source() -> None:
    """cu=6 must fail closed when the operational scan cannot diagnose RQVFTEN."""

    grid = _grid()
    nml = _namelist(
        grid,
        dt_s=900.0,
        mp_physics=0,
        bl_pbl_physics=0,
        sf_sfclay_physics=0,
        cu_physics=6,
        use_flux_advection=False,
    )
    with pytest.raises(UnsupportedSchemeSelection, match="RQVFTEN"):
        _resolve_operational_suite(nml)


# ============================================================================
# 5. RADIATION -- every operational SW/LW option runs and produces a finite,
#    NONZERO radiative heating rate (RTHRATEN). mp/PBL/sfclay/cumulus disabled so
#    the held RTHRATEN is purely the selected SW+LW pair.
# ============================================================================
def _goddard_radiation_smoke(grid, state):
    """Option 5 is a paired LW/SW driver with MP8 radii and real grid geometry."""
    from gpuwrf.coupling.physics_couplers import RRTMGRadiationStatic
    from gpuwrf.runtime.operational_mode import _initial_carry_for_run
    z=jnp.zeros((grid.ny,grid.nx),jnp.float32)
    static=RRTMGRadiationStatic(jnp.full_like(z,28.3),jnp.full_like(z,-16.4),z,z,z,z,jnp.ones_like(z))
    nml=_namelist(grid,mp_physics=8,bl_pbl_physics=0,sf_sfclay_physics=0,cu_physics=0,
                  ra_lw_physics=5,ra_sw_physics=5,use_mp_re=1,radiation_static=static)
    return nml,_initial_carry_for_run(state,nml)


@pytest.mark.parametrize("ra_sw", OPERATIONAL_RA_SW)
def test_ra_sw_operational_runs_and_heats(ra_sw: int) -> None:
    grid = _grid()
    if ra_sw in (7,99):
        # CPU-only legacy schemes require a paired MP8/Noah-MP caller. Their
        # actual qualified three-step Swiss runs are FG66/69, not this MP0
        # independent-half harness. Removing the admission guard fails here.
        with pytest.raises(ValueError,match='requires paired'):
            _namelist(grid,mp_physics=0,bl_pbl_physics=0,sf_sfclay_physics=0,
                      cu_physics=0,ra_sw_physics=ra_sw)
        return
    state = _base_state(grid)
    nml = _namelist(
        grid, mp_physics=0, bl_pbl_physics=0, sf_sfclay_physics=0, cu_physics=0, ra_sw_physics=ra_sw
    )
    if ra_sw==5:nml,carry=_goddard_radiation_smoke(grid,state)
    else:carry=initial_operational_carry(state)
    _resolve_operational_suite(nml)
    forcing = _physics_step_forcing(carry, nml, 0.0, run_radiation=True)
    rth = np.asarray(forcing.carry.rthraten)
    assert np.all(np.isfinite(rth)), f"ra_sw={ra_sw} produced a non-finite RTHRATEN"
    assert _maxabs(rth) > 0.0, f"ra_sw={ra_sw} produced a zero RTHRATEN (no heating)"


@pytest.mark.parametrize("ra_lw", OPERATIONAL_RA_LW)
def test_ra_lw_operational_runs_and_cools(ra_lw: int) -> None:
    grid = _grid()
    if ra_lw in (7,99):
        with pytest.raises(ValueError,match='requires paired'):
            _namelist(grid,mp_physics=0,bl_pbl_physics=0,sf_sfclay_physics=0,
                      cu_physics=0,ra_lw_physics=ra_lw)
        return
    state = _base_state(grid)
    # Held-Suarez (ra_lw=31) is a COMBINED idealized LW+SW scheme: WRF makes the
    # single HSRAD call and NO separate shortwave call, so the operational suite
    # fail-closes any real SW selection. Pin ra_sw=0 for it; the other LW schemes
    # keep the namelist default SW (selected independently of LW).
    sw_over = {"ra_sw_physics": 0} if ra_lw == 31 else {}
    nml = _namelist(
        grid, mp_physics=0, bl_pbl_physics=0, sf_sfclay_physics=0, cu_physics=0,
        ra_lw_physics=ra_lw, **sw_over,
    )
    if ra_lw==5:nml,carry=_goddard_radiation_smoke(grid,state)
    else:carry=initial_operational_carry(state)
    _resolve_operational_suite(nml)
    forcing = _physics_step_forcing(carry, nml, 0.0, run_radiation=True)
    rth = np.asarray(forcing.carry.rthraten)
    assert np.all(np.isfinite(rth)), f"ra_lw={ra_lw} produced a non-finite RTHRATEN"
    assert _maxabs(rth) > 0.0, f"ra_lw={ra_lw} produced a zero RTHRATEN (no LW exchange)"


def test_sw_and_lw_are_selected_independently() -> None:
    """The SW and LW selectors compose independently (changing one changes RTHRATEN)."""

    grid = _grid()
    state = _base_state(grid)

    def rth(ra_sw, ra_lw):
        nml = _namelist(
            grid, mp_physics=0, bl_pbl_physics=0, sf_sfclay_physics=0, cu_physics=0,
            ra_sw_physics=ra_sw, ra_lw_physics=ra_lw,
        )
        carry = initial_operational_carry(state)
        return np.asarray(_physics_step_forcing(carry, nml, 0.0, run_radiation=True).carry.rthraten)

    base = rth(4, 4)
    assert not np.allclose(base, rth(1, 4)), "changing ra_sw did not change RTHRATEN"
    assert not np.allclose(base, rth(4, 1)), "changing ra_lw did not change RTHRATEN"


# ============================================================================
# 6. LAND SURFACE -- the two operational LSMs run through the EXACT coupler steps
#    the scan invokes and advance their land carry + write finite surface fluxes.
# ============================================================================
_NOAHMP_TABLE_DIR = wrf_run_dir()
_HAVE_MPTABLE = (_NOAHMP_TABLE_DIR / "MPTABLE.TBL").exists()
_NOAHCLASSIC_SAVEPOINTS = ROOT / "proofs" / "v060" / "savepoints_noahclassic.json"


def _land_grid(nz: int = 12, ny: int = 2, nx: int = 3) -> GridSpec:
    return _grid(nz=nz, ny=ny, nx=nx)


def _land_state(grid: GridSpec) -> State:
    """All-land column for the LSM coupler steps (xland=1 everywhere)."""

    nz, ny, nx = grid.nz, grid.ny, grid.nx
    fields = {n: jnp.zeros(s, dtype=jnp.float64) for n, s in _state_field_shapes(grid).items()}
    z_iface = np.arange(nz + 1) * 300.0
    z_mid = 0.5 * (z_iface[:-1] + z_iface[1:])
    fields["theta"] = jnp.broadcast_to(jnp.asarray(300.0 + 0.004 * z_mid)[:, None, None], (nz, ny, nx))
    fields["p"] = jnp.broadcast_to(
        jnp.asarray(P0_PA * (1.0 - GRAVITY * z_mid / (C_P * 290.0)) ** (C_P / R_D))[:, None, None], (nz, ny, nx)
    )
    fields["p_total"] = fields["p"]
    fields["qv"] = jnp.full((nz, ny, nx), 8.0e-3, dtype=jnp.float64)
    fields["u"] = jnp.full((nz, ny, nx + 1), 4.0, dtype=jnp.float64)
    fields["v"] = jnp.full((nz, ny + 1, nx), 1.0, dtype=jnp.float64)
    ph = jnp.broadcast_to(jnp.asarray(GRAVITY * z_iface)[:, None, None], (nz + 1, ny, nx))
    fields["ph"] = ph
    fields["ph_total"] = ph
    fields["xland"] = jnp.ones((ny, nx), dtype=jnp.float64)
    fields["t_skin"] = jnp.full((ny, nx), 298.0, dtype=jnp.float64)
    fields["soil_moisture"] = jnp.full((ny, nx), 0.3, dtype=jnp.float64)
    fields["mavail"] = jnp.full((ny, nx), 0.6, dtype=jnp.float64)
    fields["roughness_m"] = jnp.full((ny, nx), 0.08, dtype=jnp.float64)
    fields["ustar"] = jnp.full((ny, nx), 0.3, dtype=jnp.float64)
    fields["rhosfc"] = jnp.full((ny, nx), 1.15, dtype=jnp.float64)
    fields["lu_index"] = jnp.zeros((ny, nx), dtype=jnp.int32)
    return State(**fields)


@pytest.mark.skipif(not _HAVE_MPTABLE, reason="pristine WRF MPTABLE not available (Noah-MP tables)")
def test_sf_surface_noahmp_operational_runs_and_advances_land() -> None:
    """sf_surface_physics=4 (Noah-MP) via the EXACT scan coupler noahmp_surface_step."""

    from gpuwrf.contracts.noahmp_state import NSNOW, NSOIL, NoahMPLandState, NoahMPStatic
    from gpuwrf.coupling.noahmp_surface_hook import noahmp_surface_step
    from gpuwrf.physics.noahmp.tables import load_noahmp_parameters

    grid = _land_grid()
    state = _land_state(grid)
    ny, nx = grid.ny, grid.nx
    shape = (ny, nx)
    zero = jnp.zeros(shape, dtype=jnp.float64)
    land = NoahMPLandState(
        tslb=jnp.broadcast_to(jnp.asarray(295.0), (NSOIL, ny, nx)),
        smois=jnp.broadcast_to(jnp.asarray(0.20), (NSOIL, ny, nx)),
        sh2o=jnp.broadcast_to(jnp.asarray(0.20), (NSOIL, ny, nx)),
        smcwtd=jnp.broadcast_to(jnp.asarray(0.20), shape),
        isnow=jnp.zeros(shape, dtype=jnp.int32),
        tsno=jnp.broadcast_to(jnp.asarray(273.0), (NSNOW, ny, nx)),
        snice=jnp.broadcast_to(zero, (NSNOW, ny, nx)), snliq=jnp.broadcast_to(zero, (NSNOW, ny, nx)),
        zsnso=jnp.broadcast_to(
            jnp.asarray([0.0, 0.0, 0.0, -0.05, -0.25, -0.7, -1.5]).reshape(NSNOW + NSOIL, 1, 1),
            (NSNOW + NSOIL, ny, nx),
        ),
        snowh=zero, sneqv=zero, sneqvo=zero, tauss=zero,
        albold=jnp.broadcast_to(jnp.asarray(0.2), shape),
        tv=jnp.broadcast_to(jnp.asarray(296.0), shape), tg=jnp.broadcast_to(jnp.asarray(295.0), shape),
        tah=jnp.broadcast_to(jnp.asarray(295.0), shape), eah=jnp.broadcast_to(jnp.asarray(2000.0), shape),
        canliq=zero, canice=zero, fwet=zero, lai=jnp.broadcast_to(jnp.asarray(2.0), shape),
        sai=jnp.broadcast_to(jnp.asarray(0.5), shape),
        cm=jnp.broadcast_to(jnp.asarray(0.01), shape), ch=jnp.broadcast_to(jnp.asarray(0.01), shape),
        t_skin=jnp.broadcast_to(jnp.asarray(295.0), shape), qsfc=jnp.broadcast_to(jnp.asarray(0.01), shape),
        znt=jnp.broadcast_to(jnp.asarray(0.05), shape), emiss=jnp.broadcast_to(jnp.asarray(0.97), shape),
        albedo=jnp.broadcast_to(jnp.asarray(0.2), shape), sfcrunoff=zero, udrunoff=zero,
    )
    static = NoahMPStatic(
        ivgtyp=jnp.full(shape, 5, dtype=jnp.int32), isltyp=jnp.full(shape, 6, dtype=jnp.int32),
        xland=jnp.ones(shape), landmask=jnp.ones(shape), lakemask=zero,
        lu_index=jnp.full(shape, 5, dtype=jnp.int32), tbot=jnp.broadcast_to(jnp.asarray(290.0), shape),
        dzs=jnp.asarray([0.05, 0.20, 0.45, 0.80]), zsoil=jnp.asarray([-0.05, -0.25, -0.7, -1.5]),
        lat=jnp.broadcast_to(jnp.asarray(28.0), shape), dx_m=3000.0,
        parameters=load_noahmp_parameters(_NOAHMP_TABLE_DIR),
        shdmax=jnp.broadcast_to(jnp.asarray(0.3), shape), shdfac=jnp.broadcast_to(jnp.asarray(0.3), shape),
    )

    class _Rad:
        soldn = jnp.full(shape, 600.0)
        lwdn = jnp.full(shape, 350.0)
        cosz = jnp.full(shape, 0.6)

    class _Clock:
        julian = 142.0
        yearlen = 365.0

    state_out, land_out = noahmp_surface_step(state, land, static, 90.0, radiation=_Rad(), clock=_Clock())
    assert _all_finite(state_out), "Noah-MP step produced a non-finite State field"
    for leaf in jax.tree_util.tree_leaves(land_out):
        assert np.all(np.isfinite(np.asarray(leaf))), "Noah-MP land carry has a non-finite leaf"
    # Noah-MP wrote real surface fluxes + re-derived CH + advanced the ground temperature.
    assert _maxabs(state_out.theta_flux) > 0.0, "Noah-MP did not write a surface theta flux"
    assert not np.allclose(np.asarray(land_out.ch), 0.01), "Noah-MP did not re-derive land CH (seed kept)"
    assert _changed(land_out.tg, land.tg), "Noah-MP did not advance the ground temperature carry"


@pytest.mark.skipif(
    not _NOAHCLASSIC_SAVEPOINTS.exists(),
    reason="proofs/v060/savepoints_noahclassic.json (WRF-derived Noah-classic bundle) not available",
)
def test_sf_surface_noahclassic_operational_runs_and_advances_land() -> None:
    """sf_surface_physics=2 (Noah classic) via the EXACT scan coupler
    noahclassic_surface_step, with the WRF-savepoint-derived static/land bundle."""

    from gpuwrf.coupling.noahclassic_surface_hook import (
        NoahClassicLandState,
        NoahClassicRadiation,
        NoahClassicStatic,
        noahclassic_surface_step,
    )
    from gpuwrf.physics.lsm_noah_classic import NoahClassicParams

    grid = _land_grid()
    state = _land_state(grid)
    ny, nx = grid.ny, grid.nx

    def tile(value, dtype=jnp.float64):
        return jnp.full((ny, nx), value, dtype=dtype)

    def tile4(values):
        arr = jnp.asarray(values, dtype=jnp.float64)
        return jnp.broadcast_to(arr, (ny, nx, arr.shape[0]))

    data = json.loads(_NOAHCLASSIC_SAVEPOINTS.read_text())
    col = next(c for c in data["columns"] if c["name"] == "daytime_veg10")
    rp = col["wrf"]["redprm"]
    snow = col["wrf"]["snow_in"]
    zero = jnp.zeros((ny, nx), dtype=jnp.float64)
    params = NoahClassicParams(
        bexp=tile(rp["bexp"]), dksat=tile(rp["dksat"]), dwsat=tile(rp["dwsat"]), psisat=tile(rp["psisat"]),
        quartz=tile(rp["quartz"]), f1=tile(rp["f1"]), smcmax=tile(rp["smcmax"]), smcwlt=tile(rp["smcwlt"]),
        smcref=tile(rp["smcref"]), smcdry=tile(rp["smcdry"]), kdt=tile(rp["kdt"]), frzx=tile(rp["frzx"]),
        slope=tile(rp["slope"]), snup=tile(rp["snup"]), salp=tile(rp["salp"]), czil=tile(rp["czil"]),
        sbeta=tile(rp["sbeta"]), csoil=tile(rp["csoil"]), fxexp=tile(rp["fxexp"]), zbot=tile(rp["zbot"]),
        cfactr=tile(rp["cfactr"]), cmcmax=tile(rp["cmcmax"]), rsmax=tile(rp["rsmax"]), topt=tile(rp["topt"]),
        rgl=tile(rp["rgl"]), hs=tile(rp["hs"]), rsmin=tile(rp["rsmin"]), lvcoef=tile(rp["lvcoef"]),
        nroot=tile(int(rp["nroot"]), dtype=jnp.int32), rtdis=tile4(rp["rtdis"]), alb=tile(rp["alb"]),
        embrd=tile(rp["embrd"]), xlai=tile(rp["xlai"]), z0brd=tile(rp["z0brd"]), shdfac=tile(rp["shdfac"]),
        is_urban=jnp.full((ny, nx), bool(col["vegtyp"] == col["isurban"])),
    )
    smav = (tile4(col["wrf"]["smc_in"]) - params.smcwlt[..., None]) / (params.smcmax - params.smcwlt)[..., None]
    static = NoahClassicStatic(
        params=params, zsoil=tile4(col["zsoil"]), sldpth=tile4(col["sldpth"]),
        snoalb=tile(col["state_in"]["snoalb"]), tbot=tile(col["tbot"]),
        solnet_albedo=tile(col["state_in"]["albbck"]), lwdn_emissivity=tile(col["state_in"]["emiss"]),
    )
    land = NoahClassicLandState(
        t1=tile(col["wrf"]["t1_in"]), stc=tile4(col["wrf"]["stc_in"]), smc=tile4(col["wrf"]["smc_in"]),
        sh2o=tile4(col["wrf"]["sh2o_in"]), cmc=tile(snow["cmc"]), sneqv=tile(snow["sneqv"]),
        snowh=tile(snow["snowh"]), sncovr=tile(snow["sncovr"]), snotime1=tile(col["state_in"]["snotime1"]),
        ribb=tile(col["wrf"]["chcm_in"]["ribb"]), flx4=zero, fvb=zero, fbur=zero, fgsn=zero,
        smcrel=smav, xlaidyn=params.xlai, hfx=zero, qfx=zero, lh=zero, grdflx=zero,
    )
    rad = NoahClassicRadiation(
        soldn=tile(col["wrf"]["forcing"]["soldn"]), lwdn=tile(col["wrf"]["forcing"]["glw"]),
        cosz=jnp.ones((ny, nx), dtype=jnp.float64),
    )

    from gpuwrf.runtime.noahmp_precipitation import seed_precipitation
    # WRF previous-step RAINBL/SR carry (module_surface_driver.F:1568, noahdrv.F:835/:859).
    held = seed_precipitation(state, with_sr=True)
    state_out, land_out = noahclassic_surface_step(state, land, static, 90.0, radiation=rad, precipitation=held)
    assert _all_finite(state_out), "Noah-classic step produced a non-finite State field"
    for leaf in jax.tree_util.tree_leaves(land_out):
        assert np.all(np.isfinite(np.asarray(leaf))), "Noah-classic land carry has a non-finite leaf"
    # Noah-classic wrote a real surface theta flux, advanced the soil column + skin temp.
    assert _maxabs(state_out.theta_flux) > 0.0, "Noah-classic did not write a surface theta flux"
    assert _changed(state_out.t_skin, state.t_skin), "Noah-classic did not advance the skin temperature"
    assert _changed(land_out.stc, land.stc), "Noah-classic did not advance the soil temperature column"


# --------------------------------------------------------------------------- #
# sf_surface_physics=1 (thermal-diffusion slab LSM) -- v0.17 operational        #
# --------------------------------------------------------------------------- #
def _slab_land_state(grid: GridSpec) -> State:
    """Mixed land/water column for the slab coupler (xland=1 land, =2 water).

    The surface layer would have written the kinematic flux handles
    (``theta_flux``/``qv_flux``/``rhosfc``) before the slab runs; seed realistic
    nonzero values so the slab can recover FLHC/FLQC.
    """

    nz, ny, nx = grid.nz, grid.ny, grid.nx
    fields = {n: jnp.zeros(s, dtype=jnp.float64) for n, s in _state_field_shapes(grid).items()}
    z_iface = np.arange(nz + 1) * 300.0
    z_mid = 0.5 * (z_iface[:-1] + z_iface[1:])
    fields["theta"] = jnp.broadcast_to(jnp.asarray(300.0 + 0.004 * z_mid)[:, None, None], (nz, ny, nx))
    fields["p"] = jnp.broadcast_to(
        jnp.asarray(P0_PA * (1.0 - GRAVITY * z_mid / (C_P * 290.0)) ** (C_P / R_D))[:, None, None], (nz, ny, nx)
    )
    fields["p_total"] = fields["p"]
    fields["qv"] = jnp.full((nz, ny, nx), 8.0e-3, dtype=jnp.float64)
    fields["u"] = jnp.full((nz, ny, nx + 1), 4.0, dtype=jnp.float64)
    fields["v"] = jnp.full((nz, ny + 1, nx), 1.0, dtype=jnp.float64)
    ph = jnp.broadcast_to(jnp.asarray(GRAVITY * z_iface)[:, None, None], (nz + 1, ny, nx))
    fields["ph"] = ph
    fields["ph_total"] = ph
    xland = np.ones((ny, nx))
    xland[:, nx - 1] = 2.0  # last column is water
    fields["xland"] = jnp.asarray(xland, dtype=jnp.float64)
    fields["t_skin"] = jnp.asarray(np.where(xland > 1.5, 299.0, 305.0), dtype=jnp.float64)
    fields["soil_moisture"] = jnp.full((ny, nx), 0.3, dtype=jnp.float64)
    fields["mavail"] = jnp.where(jnp.asarray(xland) > 1.5, 1.0, 0.4).astype(jnp.float64)
    fields["roughness_m"] = jnp.full((ny, nx), 0.08, dtype=jnp.float64)
    fields["ustar"] = jnp.full((ny, nx), 0.3, dtype=jnp.float64)
    fields["rhosfc"] = jnp.full((ny, nx), 1.15, dtype=jnp.float64)
    # Surface-layer-written kinematic fluxes (nonzero so FLHC/FLQC are well-posed).
    fields["theta_flux"] = jnp.full((ny, nx), 0.02, dtype=jnp.float64)   # ~23 W/m^2 HFX
    fields["qv_flux"] = jnp.full((ny, nx), 5.0e-6, dtype=jnp.float64)
    fields["lu_index"] = jnp.zeros((ny, nx), dtype=jnp.int32)
    return State(**fields)


def test_sf_surface_slab_operational_runs_and_advances_land() -> None:
    """sf_surface_physics=1 (thermal-diffusion slab LSM) via the EXACT scan coupler
    slab_surface_step. Advances the 5-layer TSLB land carry from a TMN/THC/EMISS
    static bundle + GSW/GLW radiation; water columns keep the surface-layer path."""

    from gpuwrf.coupling.slab_surface_hook import (
        SlabLandState,
        SlabRadiation,
        SlabStaticBundle,
        initial_slab_land,
        slab_surface_step,
    )

    grid = _land_grid()
    state = _slab_land_state(grid)
    ny, nx = grid.ny, grid.nx

    # 5-layer slab soil column (the only WRF slab configuration). WRF defaults:
    # ZS center depths and DZS thicknesses for the 5-layer thermal-diffusion model.
    zs = jnp.asarray([0.005, 0.025, 0.07, 0.16, 0.34], dtype=jnp.float64)
    dzs = jnp.asarray([0.01, 0.02, 0.06, 0.12, 0.22], dtype=jnp.float64)

    def tile(value):
        return jnp.full((ny, nx), value, dtype=jnp.float64)

    static = SlabStaticBundle(
        zs=zs, dzs=dzs,
        thc=tile(3.0),       # thermal inertia (Cal/cm/K/s^0.5), mid-range soil
        tmn=tile(287.0),     # deep-soil restore temperature (K)
        emiss=tile(0.98),
        snowc=tile(0.0),
        ifsnow=0,
    )
    land = initial_slab_land(state, static)
    rad = SlabRadiation(gsw=tile(450.0), glw=tile(330.0))  # daytime down-radiation

    # dt=90 s -> the kernel resolves the adaptive soil sub-step count statically.
    state_out, land_out = slab_surface_step(state, land, static, 90.0, radiation=rad)

    assert _all_finite(state_out), "slab step produced a non-finite State field"
    for leaf in jax.tree_util.tree_leaves(land_out):
        assert np.all(np.isfinite(np.asarray(leaf))), "slab land carry has a non-finite leaf"

    is_land = np.asarray(state.xland) < 1.5
    tsk_before = np.asarray(state.t_skin)
    tsk_after = np.asarray(state_out.t_skin)
    tslb_before = np.asarray(land.tslb)
    tslb_after = np.asarray(land_out.tslb)

    # Land columns: skin temp + the 5-layer soil column truly advanced.
    assert np.any(np.abs(tsk_after[is_land] - tsk_before[is_land]) > 0.0), \
        "slab did not advance the land skin temperature"
    assert np.any(np.abs(tslb_after[is_land] - tslb_before[is_land]) > 0.0), \
        "slab did not advance the land soil-temperature column"
    # Land wrote a finite ground heat capacity + sensible flux.
    assert np.all(np.asarray(land_out.capg)[is_land] > 0.0), "slab CAPG not positive on land"
    assert np.any(np.abs(np.asarray(land_out.hfx)[is_land]) > 0.0), "slab wrote no land HFX"

    # Water columns: skin temp + soil column UNCHANGED (WRF SLAB1D skips water).
    water = ~is_land
    if np.any(water):
        assert np.allclose(tsk_after[water], tsk_before[water]), \
            "slab altered a water-column skin temperature (must passthrough)"
        assert np.allclose(tslb_after[water], tslb_before[water]), \
            "slab altered a water-column soil temperature (must passthrough)"


# --------------------------------------------------------------------------- #
# sf_surface_physics=7 (Pleim-Xiu 2-layer ISBA LSM) -- v0.17 operational        #
# --------------------------------------------------------------------------- #
def test_sf_surface_pleim_xiu_operational_runs_and_advances_land() -> None:
    """sf_surface_physics=7 (Pleim-Xiu LSM) via the EXACT scan coupler
    pleim_xiu_surface_step. Advances the 2-layer ISBA carry (TG/T2/WG/W2/WR) from a
    WRF-derived ISBA/vegetation static bundle + GSW/GLW; water columns passthrough."""

    from gpuwrf.coupling.pleim_xiu_surface_hook import (
        PleimXiuLandState,
        PleimXiuRadiation,
        PleimXiuStaticBundle,
        initial_pleim_xiu_land,
        pleim_xiu_surface_step,
    )
    from gpuwrf.physics.lsm_pleim_xiu import PleimXiuStatic

    grid = _land_grid()
    # Reuse the slab mixed land/water state (it seeds the kinematic flux handles the
    # PX LSM recovers RMOL from, and a last-column water point for the passthrough).
    state = _slab_land_state(grid)
    ny, nx = grid.ny, grid.nx

    def tile(value):
        return jnp.full((ny, nx), value, dtype=jnp.float64)

    # WRF-consistent loam ISBA constants + vegetation (the exact SOILPROP/VEGELAND
    # values the fp64 pristine-WRF oracle exercises; proofs/v017 savepoints).
    params = PleimXiuStatic(
        vegfrc=tile(0.6), lai=tile(2.5), imperv=tile(0.0), canfra=tile(0.0),
        rstmin=tile(100.0), emissi=tile(0.98), znt=tile(0.1), wetfra=tile(0.0),
        hc_snow=tile(0.0), snow_fra=tile(0.0),
        wwlt=tile(0.1575470678036249), wfc=tile(0.2446026158944999), wres=tile(0.0369),
        cgsat=tile(3.77321), wsat=tile(0.447865), b=tile(5.967000000000001),
        c1sat=tile(1.8532), c2r=tile(0.8766392658445255), asoil=tile(0.1542298068529886),
        jp=tile(5.811999999999999), c3=tile(0.2613566013328523), ds1=tile(0.01), ds2=tile(0.99),
    )
    static = PleimXiuStaticBundle(params=params, ifsnow=0)
    land = initial_pleim_xiu_land(state, static)
    rad = PleimXiuRadiation(gsw=tile(600.0), glw=tile(350.0))  # daytime down-radiation

    # dt=180 s -> the kernel resolves the PX sub-step count statically.
    from gpuwrf.runtime.noahmp_precipitation import seed_precipitation
    # WRF previous-step RAINBL carry (module_surface_driver.F:1568, pxlsm.F:482).
    state_out, land_out = pleim_xiu_surface_step(state, land, static, 180.0, radiation=rad,
                                                 precipitation=seed_precipitation(state))

    assert _all_finite(state_out), "Pleim-Xiu step produced a non-finite State field"
    for leaf in jax.tree_util.tree_leaves(land_out):
        assert np.all(np.isfinite(np.asarray(leaf))), "Pleim-Xiu land carry has a non-finite leaf"

    is_land = np.asarray(state.xland) < 1.5
    # Land columns: the 2-layer ISBA soil state truly advanced.
    assert np.any(np.abs(np.asarray(land_out.tg)[is_land] - np.asarray(land.tg)[is_land]) > 0.0), \
        "Pleim-Xiu did not advance the surface soil temperature TG"
    assert np.any(np.abs(np.asarray(land_out.t2)[is_land] - np.asarray(land.t2)[is_land]) > 0.0), \
        "Pleim-Xiu did not advance the root-zone soil temperature T2"
    assert np.any(np.abs(np.asarray(land_out.wg)[is_land] - np.asarray(land.wg)[is_land]) > 0.0), \
        "Pleim-Xiu did not advance the surface soil moisture WG"
    # Land wrote a finite ground heat capacity + skin-temp update (TSK = TG).
    assert np.all(np.asarray(land_out.capg)[is_land] > 0.0), "Pleim-Xiu CAPG not positive on land"
    assert _changed(state_out.t_skin, state.t_skin), "Pleim-Xiu did not advance the skin temperature"

    # Water columns: TG/T2/WG/W2 UNCHANGED (WRF SURFPX skips XLAND>=1.5).
    water = ~is_land
    if np.any(water):
        for fld in ("tg", "t2", "wg", "w2"):
            before = np.asarray(getattr(land, fld))[water]
            after = np.asarray(getattr(land_out, fld))[water]
            assert np.allclose(after, before), \
                f"Pleim-Xiu altered a water-column {fld} (must passthrough)"
