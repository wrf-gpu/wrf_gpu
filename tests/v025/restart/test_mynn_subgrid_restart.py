"""Host restart and branch contract for MYNN subgrid state."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from netCDF4 import Dataset
import numpy as np
import pytest

from gpuwrf.runtime.checkpoint_branch import apply_overrides, load_manifest
from gpuwrf.runtime.checkpoint_consistency import checkpoint_validator
from gpuwrf.validation.wrf_restart_hydration import read_wrfrst


COMMON = ("qke", "qsq", "el_pbl", "qc_bl", "qi_bl", "cldfra_bl")


@pytest.fixture
def parent():
    volume = np.arange(8, dtype=np.float32).reshape(2, 2, 2) * np.float32(.01)
    return {
        "carries": {"d01": {"state_fields": {
            **{name: volume.copy() for name in COMMON},
            "tsq": volume.copy(), "cov": -volume, "sh3d": None,
            "qv": volume / 10, "qc": volume / 100, "qi": volume / 100,
            "mu_total": np.full((2, 2), 80_000, np.float32),
            "ph_total": np.broadcast_to(np.array([500, 800, 1900], np.float32)[:, None, None],
                                        (3, 2, 2)),
        }, "extra_fields": {"radiation": volume.copy()}}},
        "driver_state": {"outputs": {"d01": ["parent"]}},
        "own_steps": {"d01": 5},
    }


def validator(pbl=5):
    # A subgrid-only experiment needs no WRF resolved-field admission I/O.
    return checkpoint_validator(None, {"d01": SimpleNamespace(namelist=SimpleNamespace(bl_pbl_physics=pbl))})


def manifest(tmp_path, policy, **groups):
    path = tmp_path / "branch.json"
    path.write_text(json.dumps({"schema_version": 1,
                                "domains": {"d01": {"mynn_subgrid": policy, **groups}}}))
    return load_manifest(path)


def test_missing_switch_and_explicit_preserve_keep_parent_bits(parent, tmp_path):
    default, default_report = apply_overrides(parent, {"schema_version": 1}, validate=validator())
    enabled, enabled_report = apply_overrides(
        parent, manifest(tmp_path, {"mode": "preserve"}), validate=validator())
    expected = parent["carries"]["d01"]["state_fields"]
    for child in (default, enabled):
        assert child["driver_state"]["branch_start_steps"] == child["own_steps"] == {"d01": 5}
        assert child["driver_state"]["outputs"] == {"d01": []}
        for name, value in child["carries"]["d01"]["state_fields"].items():
            assert value is expected[name]
    assert default_report["fields"] == enabled_report["fields"] == {"d01": {}}
    assert default_report["consistency"]["d01"]["scope"] == "unchanged checkpoint bytes"


def test_neutralize_is_single_seam_and_keeps_resolved_water_and_geometry(parent, tmp_path):
    expected = parent["carries"]["d01"]["state_fields"]
    result, report = apply_overrides(
        parent, manifest(tmp_path, {"mode": "neutralize"}), validate=validator())
    actual = result["carries"]["d01"]["state_fields"]
    cleared = {*COMMON, "tsq", "cov"}
    assert set(report["fields"]["d01"]) == {f"state.{name}" for name in cleared}
    for name, arr in expected.items():
        if name in cleared:
            assert actual[name].dtype == arr.dtype and actual[name].shape == arr.shape
            assert not np.count_nonzero(actual[name]) and np.count_nonzero(arr)
        else:
            assert arr is actual[name]
    assert result["own_steps"] == {"d01": 5}
    assert result["carries"]["d01"]["extra_fields"] is parent["carries"]["d01"]["extra_fields"]
    water = lambda state: np.sum((state["qv"] + state["qc"] + state["qi"]) * state["mu_total"])
    assert water(actual) == water(expected)
    np.testing.assert_array_equal(np.diff(actual["ph_total"], axis=0), np.diff(expected["ph_total"], axis=0))


def test_preserve_policy_can_import_hashed_continuity_fields(parent, tmp_path):
    old = parent["carries"]["d01"]["state_fields"]
    donor = np.full_like(old["qsq"], 2.e-7)
    donor_file = tmp_path / "variance.npy"
    np.save(donor_file, donor, allow_pickle=False)
    operand = {"path": donor_file.name, "sha256": hashlib.sha256(donor_file.read_bytes()).hexdigest()}
    changes = manifest(tmp_path, {"mode": "preserve", "state": {
        "qsq": {"set": operand}, "cov": {"set": -1.e-5}, "cldfra_bl": {"set": .7},
    }})
    new, report = apply_overrides(parent, changes, validate=validator())
    actual = new["carries"]["d01"]["state_fields"]
    assert report["fields"]["d01"]["state.qsq"] == donor.size
    assert actual["qsq"].tobytes() == donor.tobytes()
    assert actual["qke"] is old["qke"]
    np.save(donor_file, donor * 2, allow_pickle=False)
    with pytest.raises(ValueError, match="hash changed"):
        apply_overrides(parent, changes, validate=validator())


@pytest.mark.parametrize(("policy", "groups", "error"), [
    ({"mode": "neutralize", "state": {"qsq": {"set": 0}}}, {}, "cannot be combined"),
    ({"mode": "reset_clock"}, {}, "mode must be"),
    ({"mode": "preserve", "state": {"qv": {"set": 0}}}, {}, "unsupported field"),
    ({"mode": "preserve"}, {"state": {"qke": {"set": 0}}}, "declare QKE edits"),
    ({"mode": "preserve"}, {"state": None}, "unsupported field"),
])
def test_refuses_ambiguous_or_out_of_scope_policies(tmp_path, policy, groups, error):
    with pytest.raises(ValueError, match=error):
        manifest(tmp_path, policy, **groups)


@pytest.mark.parametrize(("field", "value", "error"), [
    ("qsq", -1, "cannot be negative"),
    ("cldfra_bl", 1.1, "cannot exceed 1"),
    ("sh3d", .125, "no active MYNN subgrid"),
])
def test_refuses_bad_subgrid_operands(parent, tmp_path, field, value, error):
    changes = manifest(tmp_path, {"mode": "preserve", "state": {field: {"set": value}}})
    with pytest.raises(ValueError, match=error):
        apply_overrides(parent, changes, validate=validator())


def test_refuses_inactive_mynn_or_missing_carry(parent, tmp_path):
    changes = manifest(tmp_path, {"mode": "neutralize"})
    with pytest.raises(ValueError, match="requires bl_pbl_physics=5"):
        apply_overrides(parent, changes, validate=validator(pbl=1))
    parent["carries"]["d01"]["state_fields"].pop("qsq")
    with pytest.raises(ValueError, match="lacks required MYNN subgrid fields"):
        apply_overrides(parent, changes, validate=validator())


def write_original_wrf_record(path, stamp="2023-01-15_00:01:30", steps=5, xtime=1.5):
    with Dataset(path, "w") as ds:
        ds.createDimension("Time", 1)
        ds.createDimension("DateStrLen", 19)
        ds.createVariable("Times", "S1", ("Time", "DateStrLen"))[0] = np.frombuffer(
            stamp.encode("ascii"), "S1")
        ds.setncatts({"SIMULATION_START_DATE": "2023-01-15_00:00:00", "DT": 18.,
                      "USE_THETA_M": 1, "MP_PHYSICS": 8, "RA_LW_PHYSICS": 4, "RA_SW_PHYSICS": 4,
                      "BL_PBL_PHYSICS": 5, "CU_PHYSICS": 0, "SF_SURFACE_PHYSICS": 4})
        for name, value in {"ITIMESTEP": steps, "STEPRA": 33, "STEPBL": 1, "STEPCU": 1}.items():
            ds.createVariable(name, "i4", ("Time",))[0] = value
        for name, value in {"XTIME": xtime, "QKE": .5, "QSQ": 1.e-6, "TSQ": .25,
                            "COV": -1.e-4, "SH3D": .625}.items():
            ds.createVariable(name, "f4", ("Time",))[0] = value


def test_original_wrf_pdf_moment_reads_are_opt_in(tmp_path):
    path = tmp_path / "wrfrst_d01_2023-01-15_00:01:30"
    write_original_wrf_record(path)
    default = read_wrfrst(path)
    enabled = read_wrfrst(path, mynn_subgrid=True)
    assert default.sha256 == enabled.sha256 and default.own_steps == enabled.own_steps == 5
    assert set(enabled.values) - set(default.values) == {"TSQ", "COV", "SH3D"}
    for name, value in default.values.items():
        assert value.tobytes() == enabled.values[name].tobytes()
    for name, expected in {"TSQ": .25, "COV": -1.e-4, "SH3D": .625}.items():
        assert enabled.values[name].tobytes() == np.float32(expected).tobytes()


def test_opt_in_age_checks_wrf_real_minutes_and_exact_step(tmp_path):
    stamp = "2023-01-15_00:01:48"  # tau = 6 * 18 s; XTIME cannot represent 1.8 min exactly.
    path = tmp_path / f"wrfrst_d01_{stamp}"
    write_original_wrf_record(path, stamp, steps=6, xtime=1.8)
    restored = read_wrfrst(path, mynn_subgrid=True)
    assert restored.own_steps == 6
    assert (restored.stamp - restored.epoch).total_seconds() == 108
    for wrong_steps, wrong_xtime in [(5, 1.8), (6, np.nextafter(np.float32(1.8), np.float32(2)))]:
        write_original_wrf_record(path, stamp, steps=wrong_steps, xtime=wrong_xtime)
        with pytest.raises(ValueError, match="own-step/DT/XTIME/epoch"):
            read_wrfrst(path, mynn_subgrid=True)


def test_host_policy_stays_outside_the_traced_source_fingerprint():
    from gpuwrf.runtime.aot_cheap_key import _trace_reachable_source_files

    root = Path(__file__).resolve().parents[3] / "src" / "gpuwrf"
    sources = _trace_reachable_source_files(root)
    assert sources is not None and root / "runtime/operational_mode.py" in sources
    for host_module in ("runtime/checkpoint_branch.py", "runtime/checkpoint_consistency.py",
                        "validation/wrf_restart_hydration.py"):
        assert root / host_module not in sources
