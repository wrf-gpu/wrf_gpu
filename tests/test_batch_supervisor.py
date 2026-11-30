"""CPU watchdog regression controls using private owned process trees."""
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest

from scripts import batch_supervisor as batch


def test_regular_cli_and_immutable_charge(tmp_path):
    origin = batch.clock_sample()
    ledger = tmp_path / "arm.json"
    command = [sys.executable, batch.__file__, "--receipt", str(ledger),
               "--cutoff-boottime-s", str(origin.boottime_s + 10),
               "--cutoff-utc", batch.datetime.fromtimestamp(origin.utc_s + 10, batch.timezone.utc).isoformat(),
               "--term-s", "0.1", "--kill-s", "0.1", "--",
               sys.executable, "-c", "raise SystemExit(37)"]
    assert subprocess.run(command, timeout=5).returncode == 37
    before = ledger.read_bytes()
    receipt = json.loads(before)
    assert receipt["command_rc"] == 37 and receipt["teardown"]["all_reaped"]
    assert batch.charge(receipt)["booked_s"] == receipt["awake_elapsed_s"]
    assert subprocess.run(command, timeout=5).returncode == 125
    assert ledger.read_bytes() == before


def test_success_and_inherited_descriptor(tmp_path):
    with (tmp_path / "private-fd").open("a") as stream:
        origin = batch.clock_sample()
        receipt = batch.watch([sys.executable, "-c", f"import os; os.fstat({stream.fileno()})"],
                              cutoff_boottime_s=origin.boottime_s + 5, cutoff_utc_s=origin.utc_s + 5,
                              term_s=0.1, kill_s=0.1, poll_s=0.01, pass_fds=(stream.fileno(),))
    assert receipt["verdict"] == "PASS"
    assert receipt["teardown"] == {"all_reaped": True, "left": [], "interventions": []}


def test_clock_jump_before_spawn_and_utc_cutoff(monkeypatch, tmp_path):
    origin = batch.clock_sample()
    command = [sys.executable, "-c", "from pathlib import Path; Path('started').touch()"]
    kwargs = dict(cutoff_boottime_s=origin.boottime_s + 10, cutoff_utc_s=origin.utc_s + 10,
                  term_s=0.1, kill_s=0.1, origin=origin, cwd=tmp_path)
    monkeypatch.setattr(batch, "clock_sample", lambda: replace(origin, boottime_s=origin.boottime_s + 6500,
                                                              utc_s=origin.utc_s + 6500))
    receipt = batch.watch(command, **kwargs)
    assert receipt["verdict"] == batch.INTERRUPTED_BY_SUSPEND
    monkeypatch.setattr(batch, "clock_sample", lambda: replace(origin, utc_s=origin.utc_s + 6500))
    receipt = batch.watch(command, **kwargs)
    assert receipt["rc"] == 124 and receipt["suspend_elapsed_s"] == 0
    assert receipt["command_rc"] is None and not (tmp_path / "started").exists()


def test_suspended_child_tree_reaped_and_sibling_untouched(tmp_path):
    source = """
from dataclasses import replace
import json
import os
from pathlib import Path
import signal
import sys
from scripts import batch_supervisor as batch

root = Path(sys.argv[1])
ready = root / "ready"
descendant = root / "descendant"
child = '''
import os
from pathlib import Path
import signal
import sys
signal.signal(signal.SIGTERM, signal.SIG_IGN)
if not os.fork():
    os.setsid()
    Path(sys.argv[1]).write_text(str(os.getpid()))
    os.kill(os.getpid(), signal.SIGSTOP)
else:
    Path(sys.argv[2]).write_text(str(os.getpid()))
while True:
    signal.pause()
'''
real_sample = batch.clock_sample
origin = real_sample()
def wake():
    clock = real_sample()
    if ready.exists() and descendant.exists():
        return replace(clock, boottime_s=clock.boottime_s + 6500, utc_s=clock.utc_s + 6500)
    return clock

batch.clock_sample = wake
receipt = batch.watch([sys.executable, "-c", child, str(descendant), str(ready)],
                      cutoff_boottime_s=origin.boottime_s + 1.5, cutoff_utc_s=origin.utc_s + 1.5,
                      term_s=0.15, kill_s=0.15, poll_s=0.01, origin=origin)
print(json.dumps(receipt))
"""
    with subprocess.Popen([sys.executable, "-c", "import signal; signal.pause()"]) as sibling:
        try:
            result = subprocess.run([sys.executable, "-c", source, str(tmp_path)],
                                    capture_output=True, text=True, check=True, timeout=5)
            receipt = json.loads(result.stdout)
            assert receipt["rc"] == 124 and receipt["verdict"] == batch.INTERRUPTED_BY_SUSPEND
            assert receipt["end"]["monotonic_s"] < receipt["awake_deadline_monotonic_s"]
            charge = batch.charge(receipt)
            assert charge["suspended_s"] == pytest.approx(6500)
            assert charge["booked_s"] < 1.5
            assert receipt["teardown"]["all_reaped"]
            assert {x["signal"] for x in receipt["teardown"]["interventions"]} == {"SIGTERM", "SIGKILL"}
            for name in ("ready", "descendant"):
                assert not Path(f"/proc/{(tmp_path / name).read_text()}").exists()
            assert sibling.poll() is None
        finally:
            sibling.send_signal(signal.SIGKILL)


def test_replay_legacy_and_reject_tampered_charge():
    assert batch.charge({"elapsed_s": 5.25}) == {
        "elapsed_s": 5.25, "awake_s": None, "suspended_s": None, "booked_s": 5.25,
    }
    origin, end = batch.Clock(5, 4, 100), batch.Clock(1008, 7, 1103)
    row = {"schema": batch.SCHEMA, "origin": asdict(origin), "end": asdict(end),
           "boottime_elapsed_s": 1003, "awake_elapsed_s": 3, "suspend_elapsed_s": 1000,
           "verdict": batch.INTERRUPTED_BY_SUSPEND}
    assert batch.charge(row)["booked_s"] == 3
    with pytest.raises(ValueError, match="awake_elapsed_s"):
        batch.charge(row | {"awake_elapsed_s": 1003})
    with pytest.raises(ValueError, match="suspend verdict"):
        batch.charge(row | {"verdict": "PASS"})
