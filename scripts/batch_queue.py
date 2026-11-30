#!/usr/bin/env python3
"""Observe the official kernel GPU flock and delegate GO admission to go_window.

The waiter's free observation never grants device access. Call admit_locked
from inside the official wrapper for the same attempt and current GO pin.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import stat
import sys

if __package__:
    from . import go_window
else:
    import go_window


class QueueBusy(RuntimeError):
    """An official GPU flock already exists. Retry without changing the GO."""


def lock_holders(path=None):
    """Return kernel flock owner PIDs for this inode (including inherited flocks)."""
    path = Path(path) if path is not None else go_window.GPU_LOCK
    try:
        meta = path.lstat()
    except FileNotFoundError:
        return ()
    if not stat.S_ISREG(meta.st_mode):
        raise go_window.WindowError(f"official GPU lock is not a regular file: {path}")
    identity = os.major(meta.st_dev), os.minor(meta.st_dev), meta.st_ino
    holders = set()
    with Path("/proc/locks").open() as stream:
        for line in stream:
            row = line.split()
            # Pending waiters have an extra "->" field before the lock type.
            if row[1:3] != ["FLOCK", "ADVISORY"]:
                continue
            major, minor, inode = row[5].split(":")
            if (int(major, 16), int(minor, 16), int(inode)) == identity:
                holders.add(int(row[4]))
    if not os.path.samestat(path.lstat(), meta):
        raise go_window.WindowError("official GPU lock inode changed during the probe")
    return tuple(sorted(holders))


def preflight(go, seal_policy, predecessors, *, attempt, arm):
    """Probe actual occupancy for every predecessor, including named terminals."""
    holders = lock_holders()
    if holders:
        # Busy only postpones a still-current, schedulable GO. Even a lock
        # that never becomes free must not keep an expired waiter alive.
        doc, policy, begin, end = go_window._authority(go, seal_policy, current=True)
        if not go_window._id(attempt) or arm not in policy["arms"] or predecessors != policy["allowed_predecessors"]:
            raise go_window.WindowError("attempt, arm or predecessors differ from the seal")
        go_window._predecessor(doc, predecessors, begin)
        go_window._lease(go, doc, policy["lane"], end)
        arms = policy["arms"]
        remaining = sum(policy["arm_caps_s"][name] for name in arms[arms.index(arm):])
        if go_window._sample()[1] + go_window.UNCERTAINTY_US + remaining * go_window.SECOND_US > end:
            raise go_window.WindowError("insufficient time for the remaining reservation")
        raise QueueBusy(f"official GPU lock is held (kernel PID(s) {', '.join(map(str, holders))})")
    return go_window.admit(go, seal_policy, predecessors, attempt=attempt, arm=arm)


def admit_locked(go, seal_policy, predecessors, *, attempt, arm):
    """Revalidate the exact predecessor and official wrapper after taking the lock."""
    return go_window.admit(go, seal_policy, predecessors, attempt=attempt, arm=arm, locked=True)


def supervision_bounds(admission):
    """Translate the locked GO reservation into batch_supervisor.watch kwargs."""
    if admission.get("gpu_locked") is not True:
        raise go_window.WindowError("watchdog needs an in-lock reservation")
    return {
        "cutoff_boottime_s": admission["cutoff_boottime_ns"] / 10**9,
        "cutoff_utc_s": (go_window._utc(admission["window_utc"][1]) - admission["uncertainty_us"]) / 10**6,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "locked"))
    parser.add_argument("request", type=Path, help="JSON object with go, seal_policy, predecessors, attempt and arm")
    args = parser.parse_args(argv)
    try:
        request = json.loads(args.request.read_text())
        print(json.dumps((preflight if args.phase == "preflight" else admit_locked)(**request), sort_keys=True))
    except QueueBusy as exc:
        print(f"batch queue: {exc}", file=sys.stderr)
        return os.EX_TEMPFAIL
    except (go_window.WindowError, OSError, ValueError, TypeError, KeyError) as exc:
        print(f"batch queue: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
