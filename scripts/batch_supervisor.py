#!/usr/bin/env python3
"""Linux host-only batch watchdog. Run in a dedicated process for one owned tree.

Call watch() inside the official GPU lock with its inherited descriptor, or
around the official wrapper when it owns the reservation. The caller supplies
the already-approved cutoffs. Sample origin before admission if that interval
is part of the charge. Use charge(receipt) for replay and keep a nonzero result
or incomplete reap out of certification. The terminal receipt is the ledger
entry. Use a new attempt path for each independently approved restart.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time

SUSPEND_THRESHOLD_S = 0.25
INTERRUPTED_BY_SUSPEND = "INTERRUPTED_BY_SUSPEND"
SCHEMA = "wrf_gpu2.batch_charge.v1"
LIBC = ctypes.CDLL(None, use_errno=True)
PR_SET_CHILD_SUBREAPER = 36
PR_GET_CHILD_SUBREAPER = 37


@dataclass(frozen=True)
class Clock:
    boottime_s: float
    monotonic_s: float
    utc_s: float


def clock_sample():
    before = time.monotonic()
    boot = time.clock_gettime(time.CLOCK_BOOTTIME)
    return Clock(boot, (before + time.monotonic()) / 2, time.time())


def _duration(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid {name}")
    return value


def _pair_durations(origin, end):
    elapsed = _duration(end.boottime_s - origin.boottime_s, "BOOTTIME duration")
    awake = _duration(end.monotonic_s - origin.monotonic_s, "MONOTONIC duration")
    if awake - elapsed >= SUSPEND_THRESHOLD_S:
        raise ValueError("paired clocks moved backwards relative to each other")
    return elapsed, awake, max(0.0, elapsed - awake)


def _stop_time(now, origin, awake_deadline, boot_cutoff, utc_cutoff):
    if _pair_durations(origin, now)[2] >= SUSPEND_THRESHOLD_S:
        return awake_deadline
    return min(awake_deadline, now.monotonic_s + min(boot_cutoff - now.boottime_s, utc_cutoff - now.utc_s))


def charge(receipt):
    """Replay a paired terminal or a historical elapsed_s-only charge.

    Legacy elapsed_s was booked as reported. Its awake duration is unknown.
    Paired charges are rederived from the raw samples, including teardown.
    """
    if receipt.get("schema") == SCHEMA:
        origin, end = (Clock(**receipt[name]) for name in ("origin", "end"))
    elif "clock_origin" in receipt or "clock_end" in receipt:
        if receipt.get("schema") is not None:
            raise ValueError("unknown paired charge schema")
        origin, end = (Clock(*receipt[name], 0) for name in ("clock_origin", "clock_end"))
    else:
        if receipt.get("schema") is not None or "awake_elapsed_s" in receipt:
            raise ValueError("unrecognized charge receipt")
        elapsed = _duration(receipt["elapsed_s"], "legacy elapsed_s")
        return {"elapsed_s": elapsed, "awake_s": None, "suspended_s": None, "booked_s": elapsed}

    elapsed, awake, suspended = _pair_durations(origin, end)
    for key, expected in (("boottime_elapsed_s", elapsed), ("awake_elapsed_s", awake),
                          ("suspend_elapsed_s", suspended if suspended >= SUSPEND_THRESHOLD_S else 0.0)):
        if not math.isclose(_duration(receipt[key], key), expected, abs_tol=0.001, rel_tol=0):
            raise ValueError(f"{key} differs from paired samples")
    if (receipt.get("verdict") == INTERRUPTED_BY_SUSPEND) != (suspended >= SUSPEND_THRESHOLD_S):
        raise ValueError("suspend verdict differs from paired samples")
    return {"elapsed_s": elapsed, "awake_s": awake, "suspended_s": suspended, "booked_s": awake}


def write_once(path, value):
    """Publish a durable, immutable JSON entry without clobbering another writer."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.") as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fchmod(stream.fileno(), 0o444)
        os.fsync(stream.fileno())
        os.link(stream.name, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return fields[0], int(fields[1]), int(fields[19])


def _tree():
    """Read parent links only under this watchdog, including adopted orphans."""
    pending = [os.getpid()]
    tree = {}
    while pending:
        pid = pending.pop()
        try:
            threads = list(Path(f"/proc/{pid}/task").iterdir())
        except (FileNotFoundError, ProcessLookupError):
            continue
        for thread in threads:
            try:
                children = thread.joinpath("children").read_text().split()
            except (FileNotFoundError, ProcessLookupError):
                continue
            for child in map(int, children):
                identity = _identity(child)
                if child not in tree and identity is not None and identity[1] == pid:
                    tree[child] = identity
                    pending.append(child)
    return tree


def _live(proc):
    proc.poll()
    for _ in range(2):
        active = {}
        for pid, (state, parent, birth) in _tree().items():
            if state != "Z":
                active[pid] = (parent, birth)
            elif pid != proc.pid:
                try:
                    os.waitpid(pid, os.WNOHANG)
                except ChildProcessError:  # its original parent may still own the zombie
                    pass
        if active:
            break
        # An exiting parent can disappear during the procfs walk. Retry
        # before declaring that there are no adopted workers to reap.
    return active


def _open_pidfd(pid):
    # Miniconda exposes pidfd_send_signal but some builds omit pidfd_open.
    fd = LIBC.pidfd_open(pid, 0)
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return fd


def _pidfd_signal(pid, birth, sig):
    try:
        fd = _open_pidfd(pid)
        try:
            identity = _identity(pid)
            if identity is None or identity[2] != birth:
                return False
            signal.pidfd_send_signal(fd, sig)
            return True
        finally:
            os.close(fd)
    except ProcessLookupError:
        return False


def _prctl(option, arg):
    if LIBC.prctl(option, arg, 0, 0, 0):
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


@contextmanager
def _owned_supervisor():
    if _tree():
        raise RuntimeError("run the batch watchdog in a dedicated process without other children")
    previous = ctypes.c_int()
    _prctl(PR_GET_CHILD_SUBREAPER, ctypes.byref(previous))
    _prctl(PR_SET_CHILD_SUBREAPER, 1)
    received = []
    handlers = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            handlers[sig] = signal.signal(sig, lambda number, _: received.append(number))
        yield received
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        _prctl(PR_SET_CHILD_SUBREAPER, previous.value)


def _drain(proc, deadline, term, kill, poll):
    interventions = {}

    def send(pid, birth, sig):
        key = (pid, birth, sig)
        if key not in interventions and _pidfd_signal(pid, birth, sig):
            interventions[key] = {"pid": pid, "start_ticks": birth, "signal": sig.name}

    term_until = min(time.monotonic() + term, deadline - kill)
    while active := _live(proc):
        now = time.monotonic()
        if now < term_until:
            # Let an outer wrapper forward TERM to its own in-lock supervisor.
            targets = {proc.pid: active[proc.pid]} if proc.pid in active else active
            sig, next_check = signal.SIGTERM, term_until
        else:
            # Retire leaves first so wrapper and nested lock custodians
            # can outlive their workers, including at the awake deadline.
            parents = {parent for parent, _ in active.values()}
            targets = {pid: identity for pid, identity in active.items() if pid not in parents}
            sig, next_check = signal.SIGKILL, deadline
        for pid, (_, birth) in targets.items():
            send(pid, birth, sig)
        if now >= deadline:
            return _live(proc), list(interventions.values())
        time.sleep(min(poll, max(0.0, next_check - time.monotonic())))
    return {}, list(interventions.values())


def watch(argv, *, cutoff_boottime_s, cutoff_utc_s, origin=None, term_s=20.0, kill_s=5.0,
          poll_s=0.1, env=None, cwd=None, pass_fds=(), stdout=None, heartbeat=None):
    """Run one tree. Reserve teardown inside both work cutoffs and charge awake time.

    A pre-existing paired origin can include lock admission in the charge.
    Heartbeats must be bounded and cannot extend either cutoff.
    """
    for name, value in (("BOOTTIME cutoff", cutoff_boottime_s), ("UTC cutoff", cutoff_utc_s),
                        ("TERM grace", term_s), ("KILL reserve", kill_s), ("poll period", poll_s)):
        _duration(value, name)
    if kill_s == 0 or poll_s == 0:
        raise ValueError("KILL reserve and poll period must be positive")
    origin = origin if origin is not None else clock_sample()
    _duration(origin.boottime_s, "origin BOOTTIME")
    _duration(origin.monotonic_s, "origin MONOTONIC")
    _duration(origin.utc_s, "origin UTC")
    # UTC may step backwards. Clamp the original awake deadline by the UTC
    # reservation as it stood at admission and never mint new time on wake.
    awake_deadline = origin.monotonic_s + min(cutoff_boottime_s - origin.boottime_s,
                                               cutoff_utc_s - origin.utc_s)
    reserve = term_s + kill_s
    proc, reason, remaining, interventions = None, None, {}, []
    exit_fd = None
    exit_poll = select.poll()
    with _owned_supervisor() as received:
        try:
            while True:
                if proc is not None and proc.poll() is not None:
                    break
                now = clock_sample()
                if _pair_durations(origin, now)[2] >= SUSPEND_THRESHOLD_S:
                    reason = INTERRUPTED_BY_SUSPEND
                    break
                if received:
                    reason = f"watchdog received signal {received[0]}"
                    break
                work_left = min(cutoff_boottime_s - now.boottime_s, cutoff_utc_s - now.utc_s,
                                awake_deadline - now.monotonic_s) - reserve
                if work_left <= 0:
                    reason = "work cutoff reached at the teardown reserve"
                    break
                if proc is None:
                    proc = subprocess.Popen(argv, cwd=cwd, env=env, pass_fds=pass_fds,
                                            stdout=stdout, stderr=subprocess.STDOUT if stdout is not None else None)
                    exit_fd = _open_pidfd(proc.pid)
                    exit_poll.register(exit_fd, select.POLLIN)
                    continue
                if heartbeat is not None:
                    heartbeat()
                exit_poll.poll(math.ceil(min(poll_s, work_left) * 1000))
        except (OSError, RuntimeError, ValueError) as exc:
            reason = str(exc)
        finally:
            if exit_fd is not None:
                os.close(exit_fd)
            if proc is not None:
                now = clock_sample()
                try:
                    drain_deadline = _stop_time(now, origin, awake_deadline, cutoff_boottime_s, cutoff_utc_s)
                except ValueError:
                    drain_deadline = min(now.monotonic_s, awake_deadline)
                remaining, interventions = _drain(proc, drain_deadline, term_s, kill_s, poll_s)
        end = clock_sample()

    elapsed, awake, suspended = _pair_durations(origin, end)
    interrupted = suspended >= SUSPEND_THRESHOLD_S
    command_rc = proc.poll() if proc is not None else None
    all_reaped = not remaining and (proc is None or command_rc is not None)
    missed_cutoff = (end.utc_s >= cutoff_utc_s or end.boottime_s >= cutoff_boottime_s
                     or end.monotonic_s >= awake_deadline)
    unexpected_teardown = reason is None and not (interrupted or missed_cutoff or received) and bool(interventions)
    if interrupted:
        reason = INTERRUPTED_BY_SUSPEND
    elif missed_cutoff:
        reason = reason or "teardown reached the original cutoff"
    elif received:
        reason = reason or f"watchdog received signal {received[0]}"
    elif unexpected_teardown:
        reason = "command exit required owned descendant teardown"
    if not all_reaped or unexpected_teardown:
        rc = 125
    elif reason is not None:
        rc = 124
    else:
        rc = 128 - command_rc if command_rc < 0 else command_rc
    return {
        "schema": SCHEMA, "rc": rc, "command_rc": command_rc, "reason": reason,
        "verdict": INTERRUPTED_BY_SUSPEND if interrupted else ("PASS" if rc == 0 else "FAILED"),
        "origin": asdict(origin), "end": asdict(end), "cutoff_utc_s": cutoff_utc_s,
        "cutoff_boottime_s": cutoff_boottime_s, "awake_deadline_monotonic_s": awake_deadline,
        "boottime_elapsed_s": elapsed, "awake_elapsed_s": awake,
        "suspend_elapsed_s": suspended if interrupted else 0.0,
        "teardown": {"left": sorted(remaining), "interventions": interventions, "all_reaped": all_reaped},
    }


def utc_seconds(stamp):
    try:
        if not stamp.endswith(("Z", "+00:00")):
            raise ValueError
        return datetime.fromisoformat(stamp.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp()
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an explicit UTC timestamp") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--cutoff-boottime-s", type=float, required=True)
    parser.add_argument("--cutoff-utc", type=utc_seconds, required=True)
    parser.add_argument("--term-s", type=float, default=20)
    parser.add_argument("--kill-s", type=float, default=5)
    parser.add_argument("--pass-fd", action="append", type=int, default=[])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("expected -- COMMAND")
    try:
        if args.receipt.exists() or args.receipt.is_symlink():
            raise FileExistsError(args.receipt)
        # A killed watchdog leaves a reservation instead of silently reusing
        # the attempt or charging it as a zero-duration run.
        origin = clock_sample()
        write_once(args.receipt.with_name(args.receipt.name + ".started"), asdict(origin))
        receipt = watch(command, cutoff_boottime_s=args.cutoff_boottime_s, cutoff_utc_s=args.cutoff_utc,
                        term_s=args.term_s, kill_s=args.kill_s, pass_fds=args.pass_fd, origin=origin)
        write_once(args.receipt, receipt)
        return receipt["rc"]
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"batch watchdog: {exc}", file=sys.stderr)
        return 125


if __name__ == "__main__":
    sys.exit(main())
