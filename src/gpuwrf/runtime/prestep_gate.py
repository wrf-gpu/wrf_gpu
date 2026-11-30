"""Host-side rendezvous between the native model process and its independent E41 scanner.

A request is visible only after its contents are complete. A verdict is valid for one
request, process and run. A gate error is fatal: the normal AOT paths intentionally
catch BaseException and would otherwise continue with an unqualified fallback.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import secrets
import threading
import time
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def publish(path, value):
    raw = (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()
    tmp = path.with_name(path.name + "." + secrets.token_hex(8))
    try:
        with tmp.open("xb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return sha(raw)


def stamp():
    from datetime import datetime, timezone

    with Path("/proc/self/statm").open() as stream:
        rss = int(stream.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    return {"utc": datetime.now(timezone.utc).isoformat(), "mono_ns": time.monotonic_ns(), "rss_bytes": rss}


class Gate:
    def __init__(self, directory):
        self.root = Path(directory)
        require(
            self.root.is_absolute() and self.root.resolve(strict=True) == self.root, "invalid gate directory"
        )
        self.config = read(self.root / "settings.json")
        require(self.config["arm"] in ("cold", "warm", "twin"), "invalid gate mode")
        self.warm = self.config["arm"] == "warm"
        self.timeout = float(self.config["timeout_s"])
        require(math.isfinite(self.timeout) and self.timeout > 0, "invalid scanner timeout")
        self.run = self.config["run_id"]
        self.nonce = secrets.token_hex(24)
        self.requests = self.root / "requests"
        self.requests.mkdir(mode=0o700)
        self.lock = threading.RLock()
        self.number = 0
        self.phase = "bootstrap"
        self.programs = {}
        self.classes = set()
        self.calls = []
        self.events = []
        self.used = set()
        self.planned = set()
        self.begin = stamp()
        self.known = set()
        if self.warm:
            donor = self.config["cold_roster"]
            raw = Path(donor["path"]).read_bytes()
            require(sha(raw) == donor["sha256"], "cold roster digest mismatch")
            cold = json.loads(raw)
            require(
                cold["complete"] is True
                and cold["arm"] == "cold"
                and cold.get("model", {}).get("hours") == 72
                and cold["cut_sha256"] == self.config["cut_sha256"],
                "incomplete/foreign cold roster",
            )
            self.known = {tuple(row) for row in cold["classes"]}
            self.cold_mains = cold["programs"]

    def stop(self, reason):
        try:
            publish(
                self.root / "STOP.json",
                {
                    "reason": str(reason),
                    "run_id": self.run,
                    "pid": os.getpid(),
                    "phase": self.phase,
                    "time": stamp(),
                },
            )
        finally:
            os._exit(86)

    def ask(self, kind, body):
        """Return the scanner's bound proof or throw before releasing the native call."""
        with self.lock:
            self.number += 1
            slot = self.requests / f"{self.number:06d}"
            slot.mkdir()
            request = {
                "kind": kind,
                "run_id": self.run,
                "nonce": self.nonce,
                "pid": os.getpid(),
                "seq": self.number,
                "cut_sha256": self.config["cut_sha256"],
                **body,
            }
            request_sha = publish(slot / "request.json", request)
            start = stamp()
            due = time.monotonic() + self.timeout
            response = slot / "verdict.json"
            while not response.exists():
                if time.monotonic() >= due:
                    raise TimeoutError(f"{kind}: scanner did not return within {self.timeout} s")
                time.sleep(0.05)
            raw = response.read_bytes()
            verdict = json.loads(raw)
            require(
                verdict["request_sha256"] == request_sha
                and verdict["nonce"] == self.nonce
                and verdict["run_id"] == self.run
                and verdict["model_pid"] == os.getpid()
                and verdict.get("memory_max_bytes") == 12 * 2**30
                and verdict["status"] == "PASS",
                f"{kind}: refused/stale verdict {verdict.get('reason')}",
            )
            event = {
                "kind": kind,
                "main_thread": threading.current_thread() is threading.main_thread(),
                "started": start,
                "ended": stamp(),
                "request_sha256": request_sha,
                "verdict_sha256": sha(raw),
                "verdict": str(response),
            }
            self.events.append(event)
            return event

    def keep_helper(self, digest, blob):
        """Keep a native return only if the production cache did not retain it or a new scan needs it."""
        path=self.root/("helper-"+digest+".xlaexec")
        with self.lock:
            if not path.exists():
                with path.open("xb") as f:
                    f.write(blob)
        return path

    def returned(self, name, hlo, blob_sha, source, blob):
        """A fresh late/warm executable cannot leave this call before its scan returns."""
        with self.lock:
            key = (name, hlo, blob_sha)
            is_new = key not in self.classes
            row = {
                "name": name,
                "hlo_sha256": hlo,
                "blob_sha256": blob_sha,
                "source": source,
                "after_prestep": self.phase == "forecast",
            }
            must_scan = (self.warm and (source == "cold" or key not in self.known)) or (
                not self.warm and self.phase == "forecast" and is_new
            )
            if must_scan:
                artifact=self.keep_helper(blob_sha,blob)
                event = self.ask(
                    "helper",
                    {"name": name, "hlo_sha256": hlo, "blob_sha256": blob_sha, "artifact": str(artifact)},
                )
                row.update(scan=event, release_ns=time.monotonic_ns())
                self.known.add(key)
            self.classes.add(key)
            self.calls.append(row)

    def main_call(self, name, invoke, pos, kwargs):
        """Prepare or invoke a selected opaque executable. An AOT fallback must never catch a refusal."""
        if name not in self.programs or name not in {"d01","fused/d02"}:
            self.stop("unbound forecast executable")
        if self.phase=="planning":
            self.planned.add(name)
            # These existing carries go only to the compile-only traversal and are discarded.
            return pos[0] if name=="d01" else (pos[0],tuple(pos[1]))
        if self.phase!="forecast":
            self.stop("forecast invocation preceded paired PASS")
        self.used.add(name)
        return invoke(*pos,**kwargs)

    def prestep(self, tree, init_events):
        require(
            self.phase == "planning" and self.planned == set(self.programs) == {"d01", "fused/d02"},
            "missing paired main returns",
        )
        roles = [{"program": row["kernel"], "sha256": row["status"]["blob_sha256"]} for row in init_events]
        from collections import Counter

        require(
            Counter(r["program"] for r in roles)
            == {"init_solve_rrtmg_sw_column": 9, "init_solve_rrtmg_lw_column": 9},
            "incomplete InitKernelCache events",
        )
        self.inventory = {"metadata": {"nested_aot": {"domains": self.programs}, "init_kernels": init_events}}
        self.execution = {"execution": {"programs": self.programs, "startup": roles}}
        publish(self.root / "PRESTEP_E41_INPUT.json", self.execution)
        publish(self.root / "PRESTEP_NATIVE_INVENTORY.json", self.inventory)
        if self.warm:
            require(
                {
                    k: (r["hlo_sha256"], r["optimized_hlo_sha256"], r["sha256"])
                    for k, r in self.programs.items()
                }
                == {
                    k: (r["hlo_sha256"], r["optimized_hlo_sha256"], r["sha256"])
                    for k, r in self.cold_mains.items()
                },
                "warm main differs",
            )
        self.ask(
            "cache-prestep" if self.warm else "prestep",
            {"execution": self.execution, "proof": self.inventory, "classes": sorted(self.classes)},
        )
        publish(
            self.root / "PRESTEP_PASS.json",
            {
                "programs": self.programs,
                "run_id": self.run,
                "pid": os.getpid(),
                "forecast_steps_committed": dict.fromkeys(tree.domains, 0),
                "time": stamp(),
            },
        )
        self.phase = "forecast"

    def finish(self, model):
        require(
            self.phase == "forecast" and self.used == set(self.programs),
            "forecast did not use both gated handles",
        )
        model_end = stamp()
        self.ask(
            "cache-final" if self.warm else "final",
            {"execution": self.execution, "proof": self.inventory, "classes": sorted(self.classes)},
        )
        roster = {
            "model": model,
            "begin": self.begin,
            "model_end": model_end,
            "ended": stamp(),
            "complete": True,
            "arm": self.config["arm"],
            "run_id": self.run,
            "pid": os.getpid(),
            "classes": sorted(self.classes),
            "calls": self.calls,
            "events": self.events,
            "programs": self.programs,
            "cut_sha256": self.config["cut_sha256"],
        }
        publish(self.root / "ROSTER.json", roster)
        self.phase = "done"
