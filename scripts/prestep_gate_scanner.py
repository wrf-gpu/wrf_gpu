#!/usr/bin/env python3
"""CPU side of the K1 rendezvous. Run in its own 12-GiB scope with the same cache view."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import wave_cubin_gate as stock
from gpuwrf.runtime.prestep_gate import publish, read, require, sha, stamp


def helper_scan(job, out, root):
    """Scan the actual PJRT return; the ordinary JAX-cache encoding permits kernel-free identity helpers."""
    import zstandard

    p = Path(job["artifact"])
    require(p.parent == root and p.name == "helper-" + job["blob_sha256"] + ".xlaexec", "unbound helper path")
    raw = p.read_bytes()
    require(sha(raw) == job["blob_sha256"], "helper digest differs")
    cache = out / "returned-cache"
    with cache.open("xb") as stream:
        stream.write(zstandard.ZstdCompressor().compress(bytes(4) + raw))
    del raw
    try:
        rec = stock.scan_executable(stock.Executable(cache, "jax_cache", job["name"]), out, None)
        strict = stock.strict_transpose([rec], out, [(job["name"], job["blob_sha256"])])
        require(
            rec["blob_sha256"] == job["blob_sha256"]
            and strict["status"] == "PASS"
            and not any(
                e["stack_over256"] or e["nonleaf_over1k"] or e["callgraph_unknown"] for e in rec["elfs"]
            ),
            "strict helper gate refused the native executable",
        )
        publish(out / "helper_gate.json", {"record": rec, "strict": strict})
        return {"blob_sha256": rec["blob_sha256"], "kind": rec["kernel_class"]}
    finally:
        cache.unlink(missing_ok=True)


def full_scan(job, out, root, cache):
    # The two inventories come from the held model process. The stock scanner consumes these exact bytes.
    execution = out / "PRESTEP_E41_INPUT.json"
    proof = out / "PRESTEP_NATIVE_INVENTORY.json"
    publish(execution, job["execution"])
    publish(proof, job["proof"])
    result = stock.main(
        [
            str(cache),
            str(out / "scan"),
            "*",
            "--run-proof",
            str(proof),
            "--strict-transpose",
            "--strict-inventory",
            str(execution),
        ]
    )
    require(result == 0, "stock strict E41 failed")
    scan = out / "scan/wave_gate.json"
    data = read(scan)
    st = data["strict_transpose"]
    coverage = data["coverage"]
    require(
        st["e41_strict_gate"] == data["e41_gate"] == coverage["status"] == "PASS"
        and len(data["entries"]) == coverage["n_discovered"] == coverage["n_scanned"] > 0,
        "strict coverage incomplete",
    )
    scanned = {r["blob_sha256"] for r in data["entries"]}
    missing = [row for row in job["classes"] if row[2] not in scanned]
    supplemental={}
    for name,hlo,blob in missing:
        if blob in supplemental:
            continue
        directory=out/("transient-"+blob)
        directory.mkdir()
        proof=helper_scan({"artifact":str(root/("helper-"+blob+".xlaexec")),"name":name,"blob_sha256":blob},directory,root)
        supplemental[blob]=proof

    return {
        "scan": {"path": str(scan), "sha256": sha(scan.read_bytes()), "bytes": scan.stat().st_size},
        "entries": len(data["entries"]),
        "transient_native_returns":supplemental,
    }


def serve(root, cache, timeout):
    require(
        os.environ.get("JAX_PLATFORMS") == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "scanner must have a CPU-only environment",
    )
    cgroup = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().split("::", 1)[1].strip().lstrip(
        "/"
    )
    require((cgroup / "memory.max").read_text().strip() == str(12 * 2**30), "scanner scope must be 12 GiB")
    cfg = read(root / "settings.json")
    require(os.environ.get("WRF_E41_CUOBJDUMP_TIMEOUT_S") == "1800", "expected extended disassembly limit")
    require(
        root.resolve(strict=True) == root and cache.resolve(strict=True) == cache,
        "scanner paths must be canonical",
    )
    donor = None
    if cfg["arm"] == "warm":
        d = cfg["cold_roster"]
        raw = Path(d["path"]).read_bytes()
        require(sha(raw) == d["sha256"], "wrong warm donor")
        donor = json.loads(raw)
        require(
            donor["complete"] and donor["arm"] == "cold" and donor["cut_sha256"] == cfg["cut_sha256"],
            "unqualified warm donor",
        )
    known = set(tuple(c) for c in donor["classes"]) if donor else set()
    pid = nonce = None
    end = time.monotonic() + timeout
    for seq in range(1, 1000000):
        slot = root / "requests" / f"{seq:06d}"
        req = slot / "request.json"
        while not req.exists():
            require(time.monotonic() < end and not (root / "STOP.json").exists(), "model stopped or expired")
            time.sleep(0.05)
        raw = req.read_bytes()
        job = json.loads(raw)
        out = slot / "scan-evidence"
        out.mkdir()
        verdict = {
            "request_sha256": sha(raw),
            "nonce": job["nonce"],
            "model_pid": job["pid"],
            "run_id": job["run_id"],
            "started": stamp(),
            "scope": str(cgroup),
            "memory_max_bytes": 12 * 2**30,
        }
        failed = False
        try:
            require(job["run_id"] == cfg["run_id"] and job["cut_sha256"] == cfg["cut_sha256"], "foreign run")
            if pid is None:
                pid, nonce = job["pid"], job["nonce"]
            require(
                (pid, nonce) == (job["pid"], job["nonce"]) and job["seq"] == seq, "mixed process/sequence"
            )
            kind = job["kind"]
            if kind == "helper":
                verdict["evidence"] = helper_scan(job, out, root)
                known.add((job["name"], job["hlo_sha256"], job["blob_sha256"]))
            elif kind in ("prestep", "final"):
                require(donor is None, "warm path attempted cold full scan")
                verdict["evidence"] = full_scan(job, out, root, cache)
            elif kind in ("cache-prestep", "cache-final"):
                require(
                    donor is not None and all(tuple(c) in known for c in job["classes"]),
                    "unproven warm class",
                )

                def mains(programs):
                    return {
                        k: (r["hlo_sha256"], r["optimized_hlo_sha256"], r["sha256"])
                        for k, r in programs.items()
                    }

                require(
                    mains(job["execution"]["execution"]["programs"]) == mains(donor["programs"]),
                    "warm main drift",
                )
                verdict["evidence"] = {"classes": len(job["classes"]), "cold_roster": cfg["cold_roster"]}
            else:
                raise ValueError("unexpected scan request")
            verdict["status"] = "PASS"
        except Exception as exc:
            verdict.update(status="FAIL", reason=f"{type(exc).__name__}: {exc}")
            failed = True
        verdict.update(ended=stamp(), memory_peak_bytes=int((cgroup / "memory.peak").read_text()))
        publish(slot / "verdict.json", verdict)
        if failed:
            return 2
        if job["kind"] in ("final", "cache-final"):
            return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("cache", type=Path)
    ap.add_argument("--timeout", type=int, required=True)
    a = ap.parse_args()
    sys.exit(serve(a.directory, a.cache, a.timeout))
