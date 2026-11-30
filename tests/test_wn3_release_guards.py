"""WN3 release guards (evidence-9ca8c6ca73 false passes): WRF globals on EVERY paired frame + the full CPU-WRF header (scorer);
twin manifest attests the MEASURED source commit/tree and the actual CLI input files before writing anything."""
from __future__ import annotations

from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")
REPO = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


score = _load("wn3_score")
GLOBALS = {name: 1 for name in score.REQUIRED_GLOBAL_ATTRS}
RAMP = np.arange(8, dtype="f4")


def _frame(path: Path, attrs: dict, shift: float = 0.0) -> Path:
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("x", 8)
        for name, values in {"T2": RAMP + shift, "SMOIS": RAMP * 0.1, "W": RAMP - 3}.items():
            ds.createVariable(name, "f4", ("x",))[:] = values
        for key, value in attrs.items():
            ds.setncattr(key, value)
    return path


def _pair(tmp_path: Path, cpu_attrs: dict = GLOBALS, frames: int = 3):
    cpu = [_frame(tmp_path / f"cpu_{i}.nc", cpu_attrs, i) for i in range(frames)]
    gpu = [_frame(tmp_path / f"gpu_{i}.nc", cpu_attrs, i) for i in range(frames)]
    return cpu, gpu


def test_full_header_on_every_frame_passes(tmp_path):
    cpu, gpu = _pair(tmp_path, {**GLOBALS, "TITLE": "OUTPUT FROM WRF V4", "EXTRA_WRF_GLOBAL": "x"})
    result = score.output_integrity(cpu, gpu)
    assert result["pass"] and result["global_attrs"]["by_frame"] == {} and result["global_attrs"]["frames_checked"] == 3


@pytest.mark.parametrize("frame", [0, 1, 2])
def test_required_global_missing_on_any_single_frame_fails(tmp_path, frame):
    cpu, gpu = _pair(tmp_path)
    with netCDF4.Dataset(gpu[frame], "r+") as ds:
        ds.delncattr("PARENT_ID")
    result = score.output_integrity(cpu, gpu)
    assert result["pass"] is False
    assert result["global_attrs"]["by_frame"] == {gpu[frame].name: {"missing_vs_cpu": ["PARENT_ID"], "missing_required": ["PARENT_ID"]}}
    assert result["global_attrs"]["missing_required"] == ["PARENT_ID"]


def test_cpu_extra_global_missing_from_gpu_fails(tmp_path):
    cpu, gpu = _pair(tmp_path)
    for path in cpu:
        with netCDF4.Dataset(path, "r+") as ds:
            ds.EXTRA_WRF_GLOBAL = "frozen CPU header"
    result = score.output_integrity(cpu, gpu)
    assert result["pass"] is False
    assert result["global_attrs"]["missing_vs_cpu"] == ["EXTRA_WRF_GLOBAL"] and not result["global_attrs"]["missing_required"]
    assert sorted(result["global_attrs"]["by_frame"]) == sorted(p.name for p in gpu)


def test_cpu_extra_global_missing_on_last_frame_only_fails(tmp_path):
    cpu, gpu = _pair(tmp_path, {**GLOBALS, "EXTRA_WRF_GLOBAL": "x"})
    with netCDF4.Dataset(gpu[-1], "r+") as ds:
        ds.delncattr("EXTRA_WRF_GLOBAL")
    result = score.output_integrity(cpu, gpu)
    assert result["pass"] is False and list(result["global_attrs"]["by_frame"]) == [gpu[-1].name]


def test_documented_optional_global_may_be_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(score, "OPTIONAL_CPU_GLOBALS", {"EXTRA_WRF_GLOBAL": "test-only optional"})
    cpu, gpu = _pair(tmp_path)
    for path in cpu:
        with netCDF4.Dataset(path, "r+") as ds:
            ds.EXTRA_WRF_GLOBAL = "x"
    result = score.output_integrity(cpu, gpu)
    assert result["pass"] and result["global_attrs"]["optional_missing_allowed"] == {"EXTRA_WRF_GLOBAL": "test-only optional"}


def test_required_minimum_is_never_optional_via_cpu_absence(tmp_path):
    # CPU lacking a required name does not excuse the GPU: the alisios minimum is checked independently.
    cpu, gpu = _pair(tmp_path, {k: v for k, v in GLOBALS.items() if k != "DT"})
    result = score.output_integrity(cpu, gpu)
    assert result["pass"] is False and result["global_attrs"]["missing_required"] == ["DT"]


@pytest.mark.parametrize("cpu_n,gpu_n", [(3, 2), (0, 0)])
def test_unequal_or_empty_pairing_fails(tmp_path, cpu_n, gpu_n):
    cpu, gpu = _pair(tmp_path)
    result = score.output_integrity(cpu[:cpu_n], gpu[:gpu_n])
    assert result["pass"] is False and result["pairing_ok"] is False


# ---- twin manifest: measured source + measured inputs (scripts/wn3_twin_manifest.py) ----
manifest_mod = _load("wn3_twin_manifest")
ISSUE = "20260227_18z"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def world(tmp_path, monkeypatch):
    snap = tmp_path / "snapshot"
    (snap / "src" / "gpuwrf").mkdir(parents=True)
    (snap / "scripts").mkdir()
    (snap / "src" / "gpuwrf" / "__init__.py").write_text("x = 1\n")
    (snap / "scripts" / "wn3_forecast.py").write_text("# harness\n")
    _git(snap, "init", "-q")
    _git(snap, "add", "-A")
    _git(snap, "commit", "-q", "-m", "snap")
    server = tmp_path / "server"
    case = server / f"wg_{ISSUE}_a1" / "run" / "run"
    case.mkdir(parents=True)
    for name in (*manifest_mod.INPUTS, "namelist.input"):
        (case / name).write_bytes(f"server {name}".encode())
    staged = tmp_path / "cases" / f"{ISSUE}_a1"  # what our arms pass: symlinks to the server files
    staged.mkdir(parents=True)
    for name in (*manifest_mod.INPUTS, "namelist.input"):
        (staged / name).symlink_to(case / name)
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text("{}")
    monkeypatch.setattr(manifest_mod, "CASES", server)
    monkeypatch.setattr(manifest_mod, "THRESHOLDS", thresholds)
    return {"tmp": tmp_path, "snap": snap, "case": case, "staged": staged,
            "head": _git(snap, "rev-parse", "HEAD"), "tree": _git(snap, "rev-parse", "HEAD:src/gpuwrf")}


def _arm(w, launcher: bool = False, **over):
    arm = w["tmp"] / ("arm_l" if launcher else "arm_h")
    (arm / "wrfout" / "proofs").mkdir(parents=True, exist_ok=True)
    for nest in ("d01", "d02", "d03"):
        for h in (0, 1):
            (arm / "wrfout" / f"wrfout_{nest}_2026-02-28_0{h}:00:00").write_bytes(b"frame")
    argv = ["run", "--input-dir", str(over.pop("input_dir", w["staged"])), "--max-dom", "3", "--hours", "1"]
    if launcher:
        receipt = {"schema": "gpuwrf-parallel-case-v1", "rc": 0, "command": argv, "env": {}, "outputs": [],
                   "source": {"gpuwrf_path": str(w["snap"] / "src" / "gpuwrf"), "git_head": w["head"],
                              "src_tree": w["tree"], "dirty": False}}
        (arm / "wrfout" / "proofs" / "nested_pipeline_run.json").write_text(json.dumps(
            {"device": "cuda:0", "namelist_path": str(Path(argv[2]) / "namelist.input"), "metadata": {"domains": {}}}))
        if "source" in over:
            receipt["source"] = over.pop("source")
    else:
        receipt = {"rc": 0, "device": {"platform": "gpu", "kind": "test"}, "git_head": w["head"], "src_tree": w["tree"],
                   "argv": [str(w["snap"] / "scripts" / "wn3_forecast.py")], "cli_argv": argv, "runtime_namelist": {},
                   "derived": {"segments": [], "segment_rate_s_per_fc_h": []}}
        (arm / "arm_env.txt").write_text("JAX_PLATFORMS=cuda\n")
    receipt.update(over)
    (arm / "receipt.json").write_text(json.dumps(receipt))
    return arm


def _run(w, arm, monkeypatch):
    out = w["tmp"] / f"manifest_{arm.name}.json"
    monkeypatch.setattr(sys, "argv", ["m", ISSUE, str(arm), "1", str(w["snap"]), str(out), "--partial"])
    return out


def _refused(w, arm, monkeypatch, match):
    out = _run(w, arm, monkeypatch)
    with pytest.raises(SystemExit, match=match):
        manifest_mod.main()
    assert not out.exists() and not out.with_name(out.stem + "_namelist_diff.json").exists(), "wrote before attesting"


@pytest.mark.parametrize("launcher", [False, True])
def test_attested_run_writes_manifest(world, monkeypatch, launcher):
    out = _run(world, _arm(world, launcher), monkeypatch)
    manifest_mod.main()
    m = json.loads(out.read_text())
    assert m["gpu_commit"] == world["head"] and m["gpu_source_attestation"]["src_tree"] == world["tree"]
    files = m["gpu_input_attestation"]["files"]
    assert all(v["sha256"] == v["server_sha256"] for v in files.values()) and len(files) == 8
    assert m["input_sha256"] == {n: files[n]["sha256"] for n in manifest_mod.INPUTS}


@pytest.mark.parametrize("resolved", [True, False])
def test_launcher_manifest_attests_the_executed_options(world, monkeypatch, resolved):
    arm = _arm(world, launcher=True)
    proof = arm / "wrfout" / "proofs" / "nested_pipeline_run.json"
    doc = json.loads(proof.read_text())
    full = {"mp_physics": 8, "bl_pbl_physics": 5, "sf_sfclay_physics": 5, "ra_lw_physics": 4, "ra_sw_physics": 4,
            "diff_opt": 1, "km_opt": 4, "damp_opt": 3, "dt_s": 54.0, "mass_shape": [44, 70, 120]}
    doc["metadata"]["domains"] = {d: {"namelist": {"dt_s": 54.0, "cu_physics": 1},
                                      **({"namelist_resolved": full} if resolved else {})} for d in ("d01", "d02", "d03")}
    proof.write_text(json.dumps(doc))
    out = _run(world, arm, monkeypatch)
    manifest_mod.main()
    diff = json.loads(out.with_name(out.stem + "_namelist_diff.json").read_text())
    if resolved:
        assert diff["gpu_resolved_options"] == {d: full for d in ("d01", "d02", "d03")}
        assert "namelist_resolved" in diff["gpu_resolved_options_source"]
    else:  # v0.3.0 proofs: the summary, labelled as such
        assert diff["gpu_resolved_options"]["d01"] == {"dt_s": 54.0, "cu_physics": 1}
        assert "14-control summary" in diff["gpu_resolved_options_source"]


def test_byte_identical_input_copies_are_accepted(world, monkeypatch):
    copies = world["tmp"] / "copies"
    copies.mkdir()
    for name in (*manifest_mod.INPUTS, "namelist.input"):
        (copies / name).write_bytes((world["case"] / name).read_bytes())
    _run(world, _arm(world, input_dir=copies), monkeypatch)
    manifest_mod.main()


@pytest.mark.parametrize("launcher", [False, True])
def test_refuses_measured_commit_different_from_snapshot(world, monkeypatch, launcher):
    zero = "0" * 40
    over = {"source": {"gpuwrf_path": str(world["snap"] / "src" / "gpuwrf"), "git_head": zero, "src_tree": world["tree"],
                       "dirty": False}} if launcher else {"git_head": zero}
    _refused(world, _arm(world, launcher, **over), monkeypatch, "source commit")


def test_refuses_measured_src_tree_different_from_snapshot(world, monkeypatch):
    _refused(world, _arm(world, src_tree="f" * 40), monkeypatch, "source commit")


def test_refuses_dirty_snapshot(world, monkeypatch):
    (world["snap"] / "src" / "gpuwrf" / "__init__.py").write_text("x = 2\n")
    _refused(world, _arm(world), monkeypatch, "uncommitted")


def test_refuses_harness_script_outside_snapshot(world, monkeypatch):
    _refused(world, _arm(world, argv=["/elsewhere/scripts/wn3_forecast.py"]), monkeypatch, "not inside the snapshot")


@pytest.mark.parametrize("source", [None, "elsewhere", "dirty"])
def test_refuses_launcher_without_matching_source_record(world, monkeypatch, source):
    rec = {"gpuwrf_path": str(world["snap"] / "src" / "gpuwrf"), "git_head": world["head"], "src_tree": world["tree"], "dirty": False}
    rec = None if source is None else {**rec, "gpuwrf_path": "/elsewhere/src/gpuwrf"} if source == "elsewhere" else {**rec, "dirty": True}
    _refused(world, _arm(world, True, source=rec), monkeypatch, "source|dirty|imported gpuwrf")


@pytest.mark.parametrize("launcher", [False, True])
def test_refuses_measured_input_dir_different_from_server_inputs(world, monkeypatch, launcher):
    wrong = world["tmp"] / "different-input"
    wrong.mkdir()
    _refused(world, _arm(world, launcher, input_dir=wrong), monkeypatch, "measured CLI input path")


def test_refuses_one_input_with_different_bytes(world, monkeypatch):
    bad = world["tmp"] / "bad"
    bad.mkdir()
    for name in (*manifest_mod.INPUTS, "namelist.input"):
        (bad / name).write_bytes((world["case"] / name).read_bytes() + (b"!" if name == "wrfbdy_d01" else b""))
    _refused(world, _arm(world, input_dir=bad), monkeypatch, "wrfbdy_d01")


def test_refuses_receipt_without_input_dir(world, monkeypatch):
    _refused(world, _arm(world, cli_argv=["run", "--max-dom", "3"]), monkeypatch, "no --input-dir")


def test_launcher_receipt_records_the_imported_source():
    spec = importlib.util.spec_from_file_location("pc_source", REPO / "scripts" / "parallel_cases.py")
    pc = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO / "src"))
    try:
        spec.loader.exec_module(pc)
        src = pc.source_ref()
    finally:
        sys.path.remove(str(REPO / "src"))
    assert Path(src["gpuwrf_path"]).resolve() == (REPO / "src" / "gpuwrf").resolve()
    if (REPO / ".git").exists():
        assert src["git_head"] == _git(REPO, "rev-parse", "HEAD") and src["src_tree"] == _git(REPO, "rev-parse", "HEAD:src/gpuwrf")


@pytest.fixture
def nightly(tmp_path):
    issue = "20261120_18z"
    status_dir = tmp_path / issue
    status_dir.mkdir()
    status = {
        "schema": "alisios.nightly9.status.v1",
        "issue": issue,
        "verdict": "DONE",
        "done_utc": "2026-11-21T04:32:55+00:00",
        "updated_utc": "2026-11-21T04:33:00Z",
        "run_id": "ops-nightly-9nest:20261120_18z:v033:a1",
        "run_attempt": 1,
        "family": "wn3_9nest_nightly",
        "steps": {"gpu": {"status": "DONE"}, "cleanup": {"status": "DONE"}},
    }
    cross = tmp_path / "NIGHTLY_DONE.md"
    cross.write_text("Dated control for 20261120_18z\n")
    receipt = tmp_path / "ACCEPTED.json"

    def seal(*, accepted_issue=issue, replaces=None, accepted_utc="2026-11-21T04:34:00Z"):
        semantic = json.dumps({k: v for k, v in status.items() if k != "updated_utc"},
                              separators=(",", ":"), sort_keys=True).encode()
        receipt.write_text(json.dumps({
            "schema": "wrf_gpu2.rw3_nightly_acceptance.v1", "by": "manager", "accepted": True,
            "accepted_utc": accepted_utc, "issue": accepted_issue, "verdict": status["verdict"],
            "done_utc": status["done_utc"], "status_semantic_sha256": hashlib.sha256(semantic).hexdigest(),
            "cross_sha256": hashlib.sha256(cross.read_bytes()).hexdigest(),
            **({"replaces_scheduled_issue": replaces} if replaces is not None else {}),
        }))
        return hashlib.sha256(receipt.read_bytes()).hexdigest()

    def run(receipt_sha, *, next_nightly="2026-11-22T01:45:00Z", as_of="2026-11-21T04:35:00Z",
            hard_end="2026-11-21T12:00:00Z", accepted_issue=issue):
        path = tmp_path / accepted_issue / "STATUS.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(status, indent=2))
        return subprocess.run([
            sys.executable, "-I", str(REPO / "scripts/release/rw3_nightly_admission.py"),
            "--issue", accepted_issue, "--status-root", str(tmp_path), "--cross", str(cross),
            "--acceptance", str(receipt), "--acceptance-sha256", receipt_sha,
            "--as-of", as_of, "--budget-s", "7200",
            "--hard-end", hard_end, "--next-nightly-start", next_nightly,
            "--not-before-completion", "2026-11-21T01:45:00Z",
        ], capture_output=True, text=True, check=False, timeout=10)

    return tmp_path, status, cross, receipt, seal, run


def test_rw3_nightly_allows_refresh_during_polling_window(nightly):
    _, status, _, _, seal, run = nightly
    pin = seal()
    original = run(pin)
    assert original.returncode == 0, original.stderr
    status["updated_utc"] = "2026-11-21T04:35:01Z"
    refresh = run(pin)
    assert refresh.returncode == 0, refresh.stderr
    before, after = json.loads(original.stdout), json.loads(refresh.stdout)
    assert before["status_semantic_sha256"] == after["status_semantic_sha256"]
    assert before["status_sha256"] != after["status_sha256"]
    wrong_cutoff = run(pin, next_nightly="2026-11-21T04:40:00Z")
    assert wrong_cutoff.returncode == 4 and "next actual Nightly start" in wrong_cutoff.stderr


@pytest.mark.parametrize(("field", "replacement", "message"), [
    ("issue", "20261119_18z", "schema or issue"),
    ("verdict", "DEGRADED", "verdict differs"),
    ("done_utc", "2026-11-21T04:36:00Z", "timestamp"),
    ("family", "someone_else", "STATUS content"),
    ("run_id", "different_producer", "STATUS content"),
    ("run_attempt", 2, "STATUS content"),
    ("steps", {"gpu": {"status": "FAILED"}}, "GPU status"),
    ("steps", {"gpu": {"status": "DONE"}, "cleanup": {"status": "PENDING"}}, "active steps"),
])
def test_rw3_nightly_refuses_substantive_change(nightly, field, replacement, message):
    _, status, _, _, seal, run = nightly
    pin = seal()
    status[field] = replacement
    result = run(pin)
    assert result.returncode == 4 and message in result.stderr and not result.stdout


def test_rw3_nightly_accepts_accepted_degraded_and_refuses_fresh_future_receipt(nightly):
    _, status, _, _, seal, run = nightly
    status["verdict"] = "DEGRADED"
    result = run(seal())
    assert result.returncode == 0, result.stderr
    status["done_utc"] = "2026-11-21T04:36:00Z"
    result = run(seal())
    assert result.returncode == 4 and "timestamp" in result.stderr


def test_rw3_refuses_changed_receipt_cross_or_newer_issue(nightly):
    root, _, cross, receipt, seal, run = nightly
    pin = seal()
    original = cross.read_bytes()
    cross.write_bytes(original + b"changed")
    refusal = run(pin)
    assert refusal.returncode == 4 and "cross evidence" in refusal.stderr
    cross.write_bytes(original)
    receipt.write_bytes(receipt.read_bytes() + b" ")
    refusal = run(pin)
    assert refusal.returncode == 4 and "receipt digest" in refusal.stderr
    (root / "20261121_18z").mkdir()
    refusal = run(seal())
    assert refusal.returncode == 4 and "newer Nightly issue" in refusal.stderr


def test_rw3_scheduled_issue_advances_even_without_a_status_directory(nightly):
    _, _, _, _, seal, run = nightly
    pin = seal()
    bounds = dict(hard_end="2026-11-22T12:00:00Z", next_nightly="2026-11-23T01:45:00Z")
    prior_cycle = run(pin, as_of="2026-11-22T01:44:59Z", **bounds)
    assert prior_cycle.returncode == 0, prior_cycle.stderr
    due = run(pin, as_of="2026-11-22T01:45:00Z", **bounds)
    assert due.returncode == 4 and "precedes scheduled issue 20261121_18z" in due.stderr


def test_rw3_newer_empty_issue_veto_is_independent_of_recent_running_lookback(nightly):
    root, _, _, _, seal, run = nightly
    (root / "20261126_18z").mkdir()
    result = run(seal())
    assert result.returncode == 4 and "newer Nightly issue exists: 20261126_18z" in result.stderr


def test_rw3_12z_requires_pinned_replacement_and_absent_18z_directory(nightly):
    root, status, _, _, seal, run = nightly
    scheduled, replacement = "20261120_18z", "20261120_12z"
    (root / scheduled).rmdir()
    status["issue"] = replacement
    bad = run(seal(accepted_issue=replacement), accepted_issue=replacement)
    assert bad.returncode == 4 and f"explicitly replace scheduled issue {scheduled}" in bad.stderr
    digest = seal(accepted_issue=replacement, replaces=scheduled)
    ok = run(digest, accepted_issue=replacement)
    assert ok.returncode == 0, ok.stderr
    assert json.loads(ok.stdout)["scheduled_issue"] == scheduled
    (root / scheduled).mkdir()
    superseded = run(digest, accepted_issue=replacement)
    assert superseded.returncode == 4 and f"newer Nightly issue exists: {scheduled}" in superseded.stderr


def test_rw3_adopter_passes_the_corrected_entry_clock(nightly):
    root, status, cross, receipt, seal, run = nightly
    # Both observations are after the accepted terminal status. A 50-minute
    # lag changes the verdict only through the budget versus reservation.
    status.update(done_utc="2026-11-21T03:30:00Z")
    digest = seal(accepted_utc="2026-11-21T03:35:00Z")
    assert run(digest).returncode == 0

    tools = REPO / "scripts/release"
    env = os.environ | {
        "ROLE": "rw3", "W45R_PY": sys.executable, "W45R_TOOLS": str(tools), "CAP_MIN": "120",
        "GA_END_UTC": "2026-11-21T12:00:00Z", "RUN": str(root),
        "RW3_NIGHTLY_ISSUE": status["issue"], "RW3_NIGHTLY_STATUS_ROOT": str(root),
        "RW3_NIGHTLY_CROSS": str(cross), "RW3_NIGHTLY_ACCEPTANCE": str(receipt),
        "RW3_NIGHTLY_ACCEPTANCE_SHA256": digest,
        "RW3_NIGHTLY_COMPLETION_FLOOR_UTC": "2026-11-21T01:45:00Z",
        "RW3_NIGHTLY_NEXT_START_UTC": "2026-11-21T06:00:00Z",
    }

    def launch(at):
        epoch = str(int(datetime.fromisoformat(at).timestamp()))
        return subprocess.run(["bash", "-c", 'source "$1"', "rw3-entry", str(tools / "rw3_nightly_preflight.sh")],
                              env=env | {"NOW": epoch}, capture_output=True, text=True, timeout=10)

    corrected = launch("2026-11-21T04:35:00+00:00")
    assert corrected.returncode == 4 and "next actual Nightly start" in corrected.stderr
    assert not (root / "NIGHTLY.json").exists()
    lagged = launch("2026-11-21T03:45:00+00:00")
    assert lagged.returncode == 0, lagged.stderr
    proof = json.loads((root / "NIGHTLY.json").read_text())
    assert proof["clock_source"] == "entry_corrected_epoch" and proof["as_of_utc"] == "2026-11-21T03:45:00+00:00"
