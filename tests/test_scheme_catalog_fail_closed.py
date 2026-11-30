"""Fail-closed contract tests for the three-way WRF scheme support catalog.

These assert the v0.12.0 "no silent gaps" honesty contract:

* an implemented WRF suite validates silently;
* the Smagorinsky-vs-constant-K dynamics path is classified honestly;
* every recognized-but-unimplemented WRF scheme fails closed by name;
* every out-of-scope feature (WRF-Chem, WRF-Fire, FDDA, stochastic physics,
  moving nests) fails closed as a named scope decision;
* urban BEP/BEM and lake have qualified opt-in paths with explicit pairing limits;
* the catalog's ``implemented`` set never over-claims a reference-only scheme
  and never drifts from the frozen accept-matrix.
"""

from __future__ import annotations

import pytest

from gpuwrf.contracts.physics_registry import ACCEPTED_NAMELIST_OPTIONS
from gpuwrf.io.namelist_check import (
    UnsupportedNamelistOption,
    UnsupportedSchemeError,
    validate_namelist,
)
from gpuwrf.io.scheme_catalog import (
    OUT_OF_SCOPE_FEATURES,
    SupportStatus,
    assert_catalog_consistent,
    classify_control,
    classify_feature_switch,
    classify_scheme,
    iter_full_catalog,
    status_counts,
)


# --------------------------------------------------------------------------- #
# Catalog internal consistency (the honesty invariants).                      #
# --------------------------------------------------------------------------- #
def test_catalog_is_internally_consistent() -> None:
    assert_catalog_consistent()


def test_implemented_tracer_reason_retains_qualification_disclosure() -> None:
    """The public supported result must retain the pending scientific gates."""
    support = classify_control("tracer_opt", 2)
    assert support is not None
    assert support.status is SupportStatus.IMPLEMENTED
    assert "operators are CPU-oracle-qualified" in support.reason
    assert "GPU/coupled-forecast qualification pending" in support.reason
    assert "feedback=0" in support.reason
    assert "FAIL-explained: 1.3697e-4 > 1e-4" in support.reason
    assert "final composite D6 decides coupled qualification" in support.reason
    assert "GPU launches, memory and timing remain unmeasured" in support.reason


def test_implemented_set_matches_frozen_accept_matrix() -> None:
    """``IMPLEMENTED ∪ REFERENCE_ONLY`` must equal the frozen accept-matrix.

    This is the anti-over-claim guard: the public catalog cannot mark something
    implemented that the port has not accepted, nor silently drop an accepted
    scheme.
    """

    for key, accepted in ACCEPTED_NAMELIST_OPTIONS.items():
        passing = {
            s.code
            for s in iter_full_catalog()
            if s.key == key and s.status.passes_namelist_check
        }
        assert passing == set(accepted), (
            f"{key}: catalog-passing {sorted(passing)} != accepted {sorted(accepted)}"
        )


def test_every_enumerated_code_classified_into_one_status() -> None:
    counts = status_counts()
    assert counts[SupportStatus.IMPLEMENTED] > 0
    assert counts[SupportStatus.RECOGNIZED_FAIL_CLOSED] > 0
    # Total must equal the sum of the full WRF v4 enumeration we classify.
    assert sum(counts.values()) == sum(1 for _ in iter_full_catalog())


# --------------------------------------------------------------------------- #
# Contract requirement (1): an implemented combo validates OK.                #
# --------------------------------------------------------------------------- #
def test_implemented_suite_validates_ok() -> None:
    validate_namelist(
        {
            "physics": {
                "mp_physics": [8],
                "cu_physics": [1],
                "bl_pbl_physics": [5],
                "sf_sfclay_physics": [5],
                "sf_surface_physics": [4],
                "ra_lw_physics": [4],
                "ra_sw_physics": [4],
                "chem_opt": [0],  # explicitly-off out-of-scope switch is fine
            },
            "dynamics": {"rk_order": 3, "diff_opt": 2, "km_opt": 1},
        }
    )


# --------------------------------------------------------------------------- #
# Contract requirement (2): Smagorinsky / constant-K dynamics honesty.        #
# --------------------------------------------------------------------------- #
def test_smagorinsky_and_constant_k_classification_is_honest() -> None:
    """2-D Smag, constant-K, and the 3-D turbulence km_opt family are implemented."""

    # 2-D Smagorinsky horizontal diffusion is the wired real-data default.
    assert classify_scheme("diff_opt", 1).status is SupportStatus.IMPLEMENTED
    assert classify_scheme("km_opt", 4).status is SupportStatus.IMPLEMENTED
    assert classify_scheme("km_opt", 1).status is SupportStatus.IMPLEMENTED
    assert classify_scheme("km_opt", 3).status is SupportStatus.IMPLEMENTED
    assert classify_scheme("km_opt", 2).status is SupportStatus.IMPLEMENTED
    support=classify_scheme("km_opt",5)
    assert support.status is SupportStatus.IMPLEMENTED
    assert "CPU-oracle-qualified" in support.reason and "qualification pending" in support.reason
    validate_namelist({"dynamics": {"diff_opt": 2, "km_opt": 5}})
    validate_namelist({"dynamics": {"diff_opt": 1, "km_opt": 4}})
    validate_namelist({"dynamics": {"diff_opt": 2, "km_opt": 1}})
    validate_namelist({"dynamics": {"diff_opt": 2, "km_opt": 3}})


# --------------------------------------------------------------------------- #
# Contract requirement (3 & 4): out-of-scope fails closed.                    #
# --------------------------------------------------------------------------- #
def test_wrf_chem_option_fails_closed_out_of_scope() -> None:
    support = classify_feature_switch("chem_opt", 401)
    assert support is not None
    assert support.status is SupportStatus.OUT_OF_SCOPE

    with pytest.raises(UnsupportedSchemeError) as excinfo:
        validate_namelist({"chem": {"chem_opt": 401}})
    message = str(excinfo.value)
    assert "WRF-Chem" in message
    assert "out-of-scope" in message
    assert "chem_opt=0" in message  # the named alternative


@pytest.mark.parametrize(
    "key, value, feature_substring",
    [
        ("ifire", 2, "WRF-Fire"),
        ("wrf_hydro", 1, "WRF-Hydro"),
        ("grid_fdda", 3, "FDDA"),
        ("sppt", 2, "SPPT"),
        ("skebs", 2, "SKEBS"),
        ("spp", 2, "SPP"),
        ("num_moves", 3, "Moving"),
        ("sf_ocean_physics", 2, "ocean"),
    ],
)
def test_out_of_scope_feature_switches_fail_closed(
    key: str, value: int, feature_substring: str
) -> None:
    with pytest.raises(UnsupportedSchemeError) as excinfo:
        validate_namelist({"physics": {key: value}})
    sel = [s for s in excinfo.value.selections if s.key == key]
    assert sel, f"expected {key} to be rejected"
    assert sel[0].outcome == "out_of_scope"
    assert feature_substring in str(excinfo.value)


def test_out_of_scope_switch_off_passes() -> None:
    """A meteorology-only namelist that leaves chem/fire/fdda off passes."""

    validate_namelist(
        {
            "physics": {"mp_physics": [8], "bl_pbl_physics": [5]},
            "chem": {"chem_opt": 0},
            "fdda": {"grid_fdda": 0, "obs_nudge_opt": 0},
            "stoch": {"sppt": 0, "skebs": 0, "spp": 0},
        }
    )


def test_urban_bep_bem_and_lake_are_implemented() -> None:
    """Full canopy and urban PBL consumers graduated from the G3 scaffolds."""

    assert classify_scheme("sf_urban_physics", 2).status is SupportStatus.IMPLEMENTED
    assert classify_scheme("sf_urban_physics", 3).status is SupportStatus.IMPLEMENTED
    assert classify_scheme("sf_lake_physics", 1).status is SupportStatus.IMPLEMENTED
    assert classify_scheme("sf_urban_physics", 0).status is SupportStatus.IMPLEMENTED

    validate_namelist({"physics": {"sf_urban_physics": [2, 3], "sf_lake_physics": [1]}})

    # v0.4.0 (evidence-3166974836): the single-layer UCM is implemented (with Noah-MP), no longer refused.
    validate_namelist({"physics": {"sf_urban_physics": 1}})
    assert classify_scheme("sf_urban_physics", 1).status is SupportStatus.IMPLEMENTED


# --------------------------------------------------------------------------- #
# Recognized-but-unimplemented + reference-only behavior under validate_namelist.
# --------------------------------------------------------------------------- #
def test_recognized_unimplemented_scheme_fails_closed_by_name() -> None:
    # mp=28 (aerosol-aware Thompson) became IMPLEMENTED in v0.16; mp=29 (RCON,
    # the liquid-phase-modified Thompson-aero variant) remains the recognized-
    # but-unimplemented Thompson-family example.
    with pytest.raises(UnsupportedSchemeError) as excinfo:
        validate_namelist({"physics": {"mp_physics": [10, 29]}})  # domain 2 = RCON
    message = str(excinfo.value)
    assert "Thompson" in message
    assert "NOT YET IMPLEMENTED" in message


def test_reference_only_scheme_passes_namelist_layer() -> None:
    """Reference-only schemes (New-Tiedtke + v0.17 SAS-family/Grell-Devenyi/old-KF cumulus)
    are accepted at the namelist
    layer (the operational scan fail-closes them downstream with a named reason).
    NOTE: classic RRTM LW (ra_lw=1), Dudhia SW (ra_sw=1), and the v0.13 MYJ pair
    (bl=2 / sf=2) are now operationally scan-wired (IMPLEMENTED)."""

    # v0.23 F2: cu=16 graduated to IMPLEMENTED (machine-precision kernel +
    # ntiedtke_adapter scan wiring); v0.3.4: cu=4 scale-aware SAS too (bitwise vs the
    # pristine WRF REAL build); SAS95/96 remain reference-only; SAS94 graduated in v0.4.0.
    assert classify_scheme("cu_physics", 16).status is SupportStatus.IMPLEMENTED
    # v0.3.4 evidence-066e507dc1: Grell-3D (5) and Grell-Devenyi (93) graduated. cu=4 stays
    # reference-only (Python API): WRF ARW refuses it (check_a_mundo.F:671).
    assert classify_scheme("cu_physics", 5).status is SupportStatus.IMPLEMENTED
    assert classify_scheme("cu_physics", 93).status is SupportStatus.IMPLEMENTED
    for cu in (14,94,95,96,99):
        assert classify_scheme("cu_physics", cu).status is SupportStatus.IMPLEMENTED
    for cu in (4,):
        assert classify_scheme("cu_physics", cu).status is SupportStatus.REFERENCE_ONLY
    assert classify_scheme("ra_lw_physics", 1).status is SupportStatus.IMPLEMENTED
    assert classify_scheme("ra_sw_physics", 1).status is SupportStatus.IMPLEMENTED
    # v0.13: the MYJ PBL + Janjic Eta surface layer pair is now IMPLEMENTED.
    assert classify_scheme("bl_pbl_physics", 2).status is SupportStatus.IMPLEMENTED
    assert classify_scheme("sf_sfclay_physics", 2).status is SupportStatus.IMPLEMENTED
    # PBL reference endpoints: real WRF oracle evidence staged, operational scan
    # still fail-closes until traceable JAX kernels land. CAM-UW(9) graduated in
    # v0.3.4 (faithful r8 port vs the fixed pristine oracle proofs/v034/camuw_oracle).
    for pbl in (16,17):
        support=classify_scheme('bl_pbl_physics',pbl)
        assert support.status is SupportStatus.IMPLEMENTED
        assert 'EXPERIMENTAL' in support.reason and 'materially' in support.reason
    assert classify_scheme('bl_pbl_physics',4).status is SupportStatus.IMPLEMENTED
    assert classify_scheme('sf_sfclay_physics',4).status is SupportStatus.IMPLEMENTED
    assert classify_scheme("bl_pbl_physics", 9).status is SupportStatus.IMPLEMENTED
    # v0.13 Tier-3 batch2: GSFC/Goddard NUWRF longwave (ra_lw=5) is REFERENCE_ONLY
    # (fp64 pristine-WRF oracle staged; faithful JAX kernel = carry-over). It is
    # namelist-accepted (for a single-column reference comparison) and fail-closes
    # in the operational scan.
    assert classify_scheme("ra_lw_physics", 5).status is SupportStatus.IMPLEMENTED
    # v0.17 Tier-3: SSiB (sf_surface=8) is REFERENCE_ONLY (fp64 pristine-WRF
    # single-column oracle staged in proofs/v017/oracle/ssib; faithful JAX column
    # kernel = carry-over). RUC (sf_surface=3) graduated to IMPLEMENTED in v0.3.4
    # (physics.ruclsm + coupling.ruc_surface_hook, CPU-oracle-qualified).
    assert classify_scheme("sf_surface_physics", 3).status is SupportStatus.IMPLEMENTED
    assert classify_scheme("sf_surface_physics", 8).status is SupportStatus.IMPLEMENTED
    # v0.17/v0.18 radiation-longtail: CAM (3), new Goddard (5), FLG/UCLA (7) and
    # GFDL-Eta (99) LW+SW are accepted only for reference/oracle development. Each
    # has a real-WRF exact-driver oracle staged in proofs/v018/savepoints/ra_tail_wrf
    # (see tests/test_v018_ra_tail_oracle.py); none is operationally wired.
    for code in (7, 99):
        for key in ("ra_sw_physics","ra_lw_physics"):
            support=classify_scheme(key,code)
            assert support.status is SupportStatus.IMPLEMENTED
            assert "EXPERIMENTAL CPU-ONLY" in support.reason
            assert "native GPU column kernel pending" in support.reason
    # v0.3.4 (lane evidence-8d4abd7d4f): CAM (3) LW+SW graduated to IMPLEMENTED (CPU-oracle-qualified).
    assert classify_scheme("ra_sw_physics", 3).status is SupportStatus.IMPLEMENTED
    assert classify_scheme("ra_lw_physics", 3).status is SupportStatus.IMPLEMENTED
    validate_namelist({"physics": {"cu_physics": [16, 4, 93, 94, 95, 96, 99]}})
    validate_namelist({"physics": {"bl_pbl_physics": [2], "sf_sfclay_physics": [2]}})
    validate_namelist({"physics": {"bl_pbl_physics": [4, 9, 10, 16, 17],"sf_sfclay_physics":[4,5,10,5,5]}})
    validate_namelist({"physics": {"ra_lw_physics": [5]}})
    validate_namelist({"physics": {"sf_surface_physics": [3]}})
    validate_namelist({"physics": {"sf_surface_physics": [8]}})
    validate_namelist(
        {"physics": {"ra_sw_physics": [3, 5, 7, 99], "ra_lw_physics": [3, 5, 7, 99]}}
    )


def test_unsupported_namelist_option_is_an_unsupported_scheme_error() -> None:
    """The CLI catches UnsupportedNamelistOption; it must subclass the umbrella."""

    assert issubclass(UnsupportedNamelistOption, UnsupportedSchemeError)


def test_combined_scheme_and_out_of_scope_failures_are_reported_together() -> None:
    """A namelist with both an unimplemented scheme and an out-of-scope feature
    reports BOTH in one message (no fail-on-first-category)."""

    with pytest.raises(UnsupportedSchemeError) as excinfo:
        validate_namelist(
            {"physics": {"mp_physics": [95]}, "chem": {"chem_opt": 401}}
        )
    keys = {s.key for s in excinfo.value.selections}
    assert "mp_physics" in keys
    assert "chem_opt" in keys


def test_out_of_scope_features_have_alternatives() -> None:
    """Every out-of-scope feature must name a concrete disable/alternative."""

    for feature in OUT_OF_SCOPE_FEATURES:
        assert feature.alternative.strip(), f"{feature.key} missing alternative"
        assert feature.reason.strip(), f"{feature.key} missing reason"


@pytest.mark.parametrize("raw", [2, [2], [0, 2]])
def test_gecros_refusal_names_upstream_defects(raw) -> None:
    entry = classify_control("opt_crop", 2)
    assert entry is not None
    assert entry.status is SupportStatus.RECOGNIZED_FAIL_CLOSED
    assert not entry.status.passes_namelist_check
    assert "EMERG" in entry.reason and "CFO/YGO" in entry.reason
    assert "8/8" in entry.reason and "NaN/Inf" in entry.reason
    assert "proofs/evidence_63efe969b8/UPSTREAM_WRF_BUGS.md" in entry.reason
    assert "opt_crop=0" in entry.alternative
    with pytest.raises(UnsupportedSchemeError) as excinfo:
        validate_namelist({"noah_mp": {"opt_crop": raw}})
    assert entry.reason in str(excinfo.value)
    validate_namelist({"noah_mp": {"opt_crop": 0}})
