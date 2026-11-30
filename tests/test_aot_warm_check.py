"""Mutation tests for the CPU gate. Campaign replays use native artifacts."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import aot_warm_check as warm


def test_main_requires_load_exact_roster_hlo_and_bytes(tmp_path):
    hlo = "b" * 64
    path = tmp_path / "d01" / f"{hlo}.xlaexec"
    path.parent.mkdir()
    path.write_bytes(b"test")
    ref = {"main_hlo": {"d01": hlo}}
    row = {"source": "loaded", "paths": [str(path)], "sha256": hashlib.sha256(b"test").hexdigest(),
           "runtime_key": hlo, "cheap_key": None, "hlo_sha256": hlo}
    warm.main_loads(ref, {"programs": {"d01": row}})
    for programs in ({}, {"d01": dict(row, source="captured")},
                     {"d01": dict(row, hlo_sha256="a" * 64)}, {"d01": dict(row, sha256="a" * 64)}):
        with pytest.raises(ValueError):
            warm.main_loads(ref, {"programs": programs})


def test_live_scan_and_archived_sequences():
    live = {"elfs": [{"root_callers_over1k": [("kernel", 1234, 1)]}]}
    archive = json.loads(json.dumps(live))
    warm.compare_scan(live, archive)
    archive["elfs"][0]["root_callers_over1k"][0][1] -= 1
    with pytest.raises(ValueError, match="rescan differs"):
        warm.compare_scan(live, archive)


def test_stage_frozen_decisions_atomically(tmp_path):
    donor = tmp_path / "donor"
    donor.mkdir()
    file = donor / ("a" * 43 + ".textproto")
    file.write_bytes(b"decision")
    ref = {"autotune": {"directory": str(donor), "decisions": {file.name: warm.digest(file)}}}
    copy = tmp_path / "warm"
    assert warm.seed(ref, copy)["decision_files"] == 1
    assert (copy / file.name).read_bytes() == file.read_bytes()
    assert not (copy / file.name).samefile(file)
    with pytest.raises(ValueError, match="already exists"):
        warm.seed(ref, copy)
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="donor decision changed"):
        warm.seed(ref, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_post_gate_before_publication_and_dropped_call(tmp_path):
    def write(name, data):
        path = tmp_path / name
        path.write_text(json.dumps(data))
        return {"path": str(path), "bytes": path.stat().st_size, "sha256": warm.digest(path)}

    hlo = "a" * 64
    blob = tmp_path / "d01" / f"{hlo}.xlaexec"
    blob.parent.mkdir()
    blob.write_bytes(b"test blob")
    programs = {"d01": {"source": "loaded", "paths": [str(blob)], "sha256": warm.digest(blob),
                        "runtime_key": hlo, "cheap_key": None, "hlo_sha256": hlo}}
    proof = write("native.json", {"verdict": "PIPELINE_GREEN", "all_domains_finite": True,
                "all_outputs_present": True, "device": "cuda:0", "hours": 1, "effective_hours": 1,
                "domains": ["d01"], "per_domain": {"d01": {"own_steps": 1, "final_state_finite": True,
                    "wrfout_count": 2, "expected_wrfout_count": 2}},
                "metadata": {"nested_aot": {"domains": programs}}})
    scope = write("SCOPE.json", {})
    device = write("DEVICE.json", {"pid": 123, "platform": "gpu"})
    reference = {"main_hlo": {"d01": hlo}, "main_blob_sha256": {"d01": warm.digest(blob)},
                 "init_calls": {}, "helper_cache_keys": {}}
    pre = write("WARM_MAIN_PRESTEP.json", {"status": "PASS", "programs": programs,
                "reference": write("reference.json", reference), "device": device,
                "authority": write("OFFICIAL_LOCK.json", {}), "loader": write("NATIVE_GPU_LOADER.json", {}),
                "forecast_steps_committed": {"d01": 0}, "pid": 123})
    ledger = write("WARM_COMPILES.json", {"status": "PASS", "model_pid": 123, "scope": scope,
                "main_programs": programs, "compiler_calls": [], "cold_programs": 0})
    write("MODEL_RESULT.json", {"status": "PASS", "programs": programs, "native": proof,
                                "startup": [], "warm_compiles": ledger, "warm_main_prestep": pre})
    root = tmp_path / "HELPER_JITS"
    root.mkdir()
    assert warm.check(reference, tmp_path, None)["cold_programs"] == 0
    (root / "unreported").mkdir()
    with pytest.raises(ValueError, match="compile coverage differs"):
        warm.check(reference, tmp_path, None)
