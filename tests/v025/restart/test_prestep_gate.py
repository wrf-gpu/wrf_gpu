"""A real PJRT helper cannot reach a numerical call when the scanner refuses it."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from gpuwrf.runtime.prestep_gate import Gate, publish


def child_env():
    """pytest adds src to its own sys.path; a fresh interpreter needs the same checkout."""
    src = str(Path(__file__).resolve().parents[3] / "src")
    previous = os.environ.get("PYTHONPATH")
    return dict(os.environ, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="",
                PYTHONPATH=src + os.pathsep + previous if previous else src)


def settings(path, timeout):
    publish(
        path / "settings.json",
        {"arm": "cold", "run_id": "cpu-negative", "timeout_s": timeout, "cut_sha256": "b" * 64},
    )


def test_timeout_never_releases(tmp_path):
    settings(tmp_path, 0.05)
    gate = Gate(tmp_path)
    gate.phase = "forecast"
    with pytest.raises(TimeoutError, match="scanner did not return"):
        gate.returned("late", "a" * 64, hashlib.sha256(b"unit").hexdigest(), "cold", b"unit")
    assert not gate.classes and not gate.calls
    assert (gate.requests / "000001/request.json").is_file()


def test_real_native_helper_refused_before_use(tmp_path):
    settings(tmp_path, 60)
    # Fresh process so that a native fatal refusal cannot be swallowed by an AOT retry in pytest.
    snippet = """
import sys
from contextlib import ExitStack
from contextvars import ContextVar
from pathlib import Path
import jax
import numpy as np
from gpuwrf.runtime.prestep_gate import Gate
from gpuwrf.runtime.prestep_native import install_pjrt
root=Path(sys.argv[1]); gate=Gate(root); gate.phase="forecast"
assert jax.devices()[0].platform=="cpu"
@jax.jit
def late_helper(x):
    return x+1
with ExitStack() as scope:
    install_pjrt(scope,gate,{},ContextVar("hlo",default=None),ContextVar("aot",default=None),
                 ContextVar("explicit",default=False))
    fn=late_helper.lower(np.array([1,2],dtype=np.int32)).compile()
    (root/"DISPATCHED").touch()
    fn(np.array([1,2],dtype=np.int32)).block_until_ready()
"""
    process = subprocess.Popen(
        [sys.executable, "-B", "-c", snippet, str(tmp_path)],
        env=child_env(),
    )
    import time

    end = time.monotonic() + 55
    slot = tmp_path / "requests/000001"
    req = slot / "request.json"
    try:
        while not req.exists():
            assert process.poll() is None and time.monotonic() < end
            time.sleep(0.025)
        raw = req.read_bytes()
        job = json.loads(raw)
        assert job["kind"] == "helper" and not (tmp_path / "DISPATCHED").exists()
        assert hashlib.sha256(Path(job["artifact"]).read_bytes()).hexdigest() == job["blob_sha256"]
        publish(
            slot / "verdict.json",
            dict(
                request_sha256=hashlib.sha256(raw).hexdigest(),
                nonce=job["nonce"],
                run_id=job["run_id"],
                model_pid=job["pid"],
                memory_max_bytes=12 * 2**30,
                status="FAIL",
                reason="intentional delayed-helper refusal",
            ),
        )
        assert process.wait(timeout=15) == 86
        assert not (tmp_path / "DISPATCHED").exists()
        assert "refused" in json.loads((tmp_path / "STOP.json").read_bytes())["reason"]
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_old_roster_refused_before_warm(tmp_path):
    donor = tmp_path / "cold.json"
    blob = b'{"complete":false}'
    donor.write_bytes(blob)
    publish(
        tmp_path / "settings.json",
        dict(
            arm="warm",
            run_id="warm",
            timeout_s=1,
            cut_sha256="a" * 64,
            cold_roster={"path": str(donor), "sha256": hashlib.sha256(blob).hexdigest()},
        ),
    )
    with pytest.raises(ValueError, match="incomplete"):
        Gate(tmp_path)


def test_known_cold_class_loaded_late_reuses_exact_byte_proof(tmp_path):
    blob = b"cache-class-control"
    digest = hashlib.sha256(blob).hexdigest()
    row = ("previously_seen", "a" * 64, digest)
    path = tmp_path / "cold-roster.json"
    pin = publish(
        path,
        dict(arm="cold", complete=True, model={"hours": 72}, cut_sha256="c" * 64, classes=[row], programs={}),
    )
    publish(
        tmp_path / "settings.json",
        dict(
            arm="warm",
            run_id="warm",
            timeout_s=0.05,
            cut_sha256="c" * 64,
            cold_roster={"path": str(path), "sha256": pin},
        ),
    )
    gate = Gate(tmp_path)
    gate.phase = "forecast"
    gate.returned(*row, "persistent", blob)
    assert gate.number == 0
    with pytest.raises(TimeoutError):
        gate.returned(row[0], row[1], "f" * 64, "persistent", b"changed")


def test_host_gate_paths_leave_real_trace_and_restart_key_unchanged(monkeypatch):
    from gpuwrf.runtime.aot_cheap_key import global_trace_env_hash

    directory = "WRF_K1_PRESTEP_DIR"
    timeout = "WRF_E41_CUOBJDUMP_TIMEOUT_S"
    monkeypatch.delenv(directory, raising=False)
    monkeypatch.delenv(timeout, raising=False)
    baseline = global_trace_env_hash()
    for value in ("/x/attemptA/native-gate", "/x/attemptB/native-gate"):
        monkeypatch.setenv(directory, value)
        monkeypatch.setenv(timeout, "1800")
        assert global_trace_env_hash() == baseline
    monkeypatch.setenv("GPUWRF_UNKNOWN_SCIENTIFIC_CONTROL_FOR_TEST", "1")
    assert global_trace_env_hash() != baseline


def test_selected_main_before_paired_pass_is_fatal(tmp_path):
    settings(tmp_path, 1)
    # An actual CPU PJRT executable, not a forecast/fidelity fixture. If the
    # planner invokes this return it changes the input. The subsequent attempted
    # live call must terminate before a scanner decision exists.
    code = """
import sys
from pathlib import Path
import jax
import numpy as np
from gpuwrf.runtime.prestep_gate import Gate,sha
root=Path(sys.argv[1])
x=np.array([7], dtype=np.int32)
fn=jax.jit(lambda a:a+3).lower(x).compile()
gate=Gate(root); gate.programs["d01"]={"sha256":sha(bytes(fn.runtime_executable().serialize()))}
gate.phase="planning"
assert gate.main_call("d01",fn,(x,),{}) is x
assert gate.planned=={"d01"} and not gate.used
gate.phase="bootstrap"
gate.main_call("d01",fn,(x,),{})
(root/"returned").touch()
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code, str(tmp_path)],
        env=child_env(),
        timeout=75,
    )
    assert proc.returncode == 86 and not (tmp_path / "returned").exists()
    assert "preceded paired PASS" in json.loads((tmp_path / "STOP.json").read_bytes())["reason"]


@pytest.mark.parametrize("action", ["PASS", "FAIL", "TIMEOUT"])
def test_enabled_pair_interface(tmp_path, action):
    cold = tmp_path / "cold"
    cold.mkdir()
    settings(cold, 0.75 if action == "TIMEOUT" else 45)
    _pair_worker(cold, action, warm=False)
    if action == "PASS":
        warm = tmp_path / "warm"
        warm.mkdir()
        donor = cold / "ROSTER.json"
        publish(
            warm / "settings.json",
            dict(
                arm="warm",
                run_id="warm",
                timeout_s=45,
                cut_sha256="b" * 64,
                cold_roster={"path": str(donor), "sha256": hashlib.sha256(donor.read_bytes()).hexdigest()},
            ),
        )
        _pair_worker(warm, "PASS", warm=True)
        a, b = (json.loads((p / "ROSTER.json").read_bytes()) for p in (cold, warm))
        for name in ("d01", "fused/d02"):
            assert a["programs"][name]["source"] == "captured" and b["programs"][name]["source"] == "loaded"
            for field in ("hlo_sha256", "optimized_hlo_sha256", "sha256"):
                assert a["programs"][name][field] == b["programs"][name][field]
        assert a["model"]["pid_start"] != b["model"]["pid_start"]


def _pair_worker(tmp_path, action, *, warm):
    import time

    fixture = Path(__file__).with_name("prestep_interface_cpu.py")
    proc = subprocess.Popen(
        [sys.executable, "-B", str(fixture), str(tmp_path)],
        env=dict(child_env(), JAX_COMPILATION_CACHE_DIR=str(tmp_path / "jax-cache")),
    )
    try:
        for seq, base_kind in enumerate(("prestep", "final") if action == "PASS" else ("prestep",), 1):
            kind = ("cache-" + base_kind) if warm else base_kind
            slot = tmp_path / "requests" / f"{seq:06d}"
            request = slot / "request.json"
            due = time.monotonic() + 90
            while not request.is_file():
                assert proc.poll() is None and time.monotonic() < due
                time.sleep(0.025)
            raw = request.read_bytes()
            doc = json.loads(raw)
            assert doc["kind"] == kind
            if base_kind == "prestep":
                assert not list(tmp_path.glob("*.executed"))
                assert set(doc["execution"]["execution"]["programs"]) == {"d01", "fused/d02"}
                assert len(doc["execution"]["execution"]["startup"]) == 18
                time.sleep(0.12)
                assert not list(tmp_path.glob("*.executed"))
            if action != "TIMEOUT":
                publish(
                    slot / "verdict.json",
                    dict(
                        status=action,
                        nonce=doc["nonce"],
                        run_id=doc["run_id"],
                        model_pid=doc["pid"],
                        request_sha256=hashlib.sha256(raw).hexdigest(),
                        memory_max_bytes=12 * 2**30,
                        reason="CPU interface test verdict",
                    ),
                )
        assert proc.wait(timeout=35) == (0 if action == "PASS" else 86)
        if action == "PASS":
            roster = json.loads((tmp_path / "ROSTER.json").read_bytes())
            assert roster["model"]["backend"] == "cpu" and roster["complete"] is True
            assert len(list(tmp_path.glob("*.executed"))) == 2
        else:
            assert not list(tmp_path.glob("*.executed")) and not (tmp_path / "ROSTER.json").exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
