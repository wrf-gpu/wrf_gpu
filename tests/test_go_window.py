"""CPU-only exercise of the manager ledger, lock and publication boundary."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

import pytest

from scripts import go_window as gw


class Campaign:
    def __init__(self, base, *, name="DEMO", predecessor=None, witness=True):
        self.name = name
        self.lane = name.lower()
        self.root = base / "runs"
        self.root.mkdir(parents=True)
        self.out = self.root / "attempt1" / "A"
        self.out.mkdir(parents=True)
        self.package = base / "package"
        self.package.mkdir()
        shutil.copyfile(gw.__file__, self.package / "go_window.py")
        self.policy = {
            "helper_version": gw.VERSION, "campaign": name, "lane": self.lane, "campaign_root": str(self.root),
            "arms": ["A", "B"], "arm_caps_s": {"A": 60, "B": 30}, "floors_B": {"data": 1, "root": 1},
            "reviewers": ["reviewer"], "time_evidence_required": witness,
            "window_policy": {
                "earliest_utc": "2026-11-23T18:00Z", "latest_utc": "2026-11-25T05:00Z",
                "nominal_window_utc": ["2026-11-23T23:00Z", "2026-11-24T01:30Z"],
                "max_duration_s": 9000, "max_pull_forward_s": 18000, "max_defer_s": 100800,
                "clock_uncertainty_us": 2_000_000,
            },
            "allowed_predecessors": [{"id": "GPU_FREE"}] + ([predecessor] if predecessor else []),
        }
        self.seal_policy = write(self.package / "GO_WINDOW_POLICY.json", self.policy)
        inventory = self.package / "PACKAGE.sha256"
        inventory.write_text("".join(f"{gw.pin_file(path)['sha256']}  {path.name}\n"
                                     for path in sorted(self.package.iterdir())))
        self.seal = gw.pin_file(inventory)["sha256"]
        critic = write(base / "CRITIC.json", {"package_seal_sha256": self.seal, "verdict": "PASS", "reviewer": "reviewer"})
        self.go_doc = {
            "schema": "alisios.manager.go.v1", "decision": "GO", "approved_by": "release_operator",
            "executor": "wrf_gpu2", "campaign": name, "package_seal_sha256": self.seal, "critic": critic,
            "arms": ["A", "B"], "arm_caps_s": {"A": 60, "B": 30}, "budget_gpu_s": 90,
            "data_floor_B": 1, "root_floor_B": 1, "predecessor_id": "GPU_FREE",
            "window_utc": ["2026-11-23T23:00Z", "2026-11-24T01:30Z"],
        }
        self.go = self.issue("R1")
        self.registry = self.out / "registry.jsonl"

    def issue(self, suffix, *, register=True, **changes):
        doc = self.go_doc | changes
        pin = write(gw.GO_DIR / f"MANAGER_GO_{self.name}_{suffix}.json", doc)
        if register:
            append(gw.GO_DIR / "GO_LEDGER.jsonl", {"go_file": pin["path"], "issuer": "release_operator", "sha256": pin["sha256"]})
        self.lease(pin, doc["window_utc"][1])
        return pin

    def lease(self, go, expires):
        (gw.LEASE_DIR / f"{self.lane}.lease").write_text(
            f"label: {self.lane}\nlane: {self.lane}\napproved-by: manager test\n"
            f"go-sha256: {go['sha256']}\npackage-seal-sha256: {self.seal}\nexpires-utc: {expires}\n"
        )

    def revoke(self, *, multiple=False):
        target = {key: self.go[key] for key in ("path", "sha256")}
        if multiple:
            name = f"MANAGER_GO_REVOKE_{self.name}_R1.json"
            doc = {"schema": "alisios.manager.go.v1", "status": "REVOKED", "revokes": [target]}
        else:
            name = f"MANAGER_REVOKE_{self.name}_R1.json"
            doc = {"schema": "alisios.manager.go_revocation.v1", "revokes": target}
        pin = write(gw.GO_DIR / name, doc | {"approved_by": "release_operator"})
        append(gw.GO_DIR / "GO_LEDGER.jsonl", {"go_file": pin["path"], "issuer": "release_operator", "sha256": pin["sha256"]})

    def admit(self, *, go=None, locked=False):
        return gw.admit(go or self.go, self.seal_policy, self.policy["allowed_predecessors"],
                        attempt="attempt1", arm="A", locked=locked)

    def persist(self, lock):
        return gw.record_admission(self.admit(locked=True), lock)

    def provisional(self, admission, checkpoint=lambda _: None):
        binding = json.loads(Path(admission["path"]).read_bytes())["binding"]
        payload = {"status": "PASS", "binding": binding, "admission": admission}
        self.registry_event(binding, "DONE_HELD")
        checkpoint("registry_event")
        registry = gw._atomic_record(self.out / gw.ARTIFACTS["registry_readback"],
                                     payload | {"registry_status": "DONE_HELD"})
        checkpoint("registry_readback")
        receipt = gw._atomic_record(self.out / gw.ARTIFACTS["receipt"], payload | {"registry_readback": registry})
        checkpoint("receipt")
        pins = {"admission": admission, "registry_readback": registry, "receipt": receipt}
        if self.policy["time_evidence_required"]:
            pins["time_evidence"] = gw._atomic_record(self.out / gw.ARTIFACTS["time_evidence"], payload)
            checkpoint("time_evidence")
        return pins

    def registry_event(self, binding, status):
        append(self.registry, {"binding": binding, "status": status})

    def registry_status(self, binding):
        if not self.registry.exists():
            return None
        statuses = [row["status"] for row in map(json.loads, self.registry.read_text().splitlines())
                    if row["binding"] == binding]
        return statuses[-1] if statuses else None

    def recover(self, admission, lock):
        return gw.recover(admission, lock=lock, registry_status=self.registry_status,
                          append_registry_failed=lambda binding: self.registry_event(binding, "FAILED"))


def append(path, value):
    with path.open("a") as file:
        file.write(json.dumps(value) + "\n")
        file.flush()
        os.fsync(file.fileno())


def write(path, value):
    path.write_text(json.dumps(value) + "\n")
    return gw.pin_file(path)


@pytest.fixture
def host(tmp_path, monkeypatch):
    for key in ("CROSS", "GO_DIR", "LEASE_DIR", "NIGHTLY_STATUS", "WN3_SOURCE"):
        path = tmp_path / key.lower()
        path.mkdir()
        monkeypatch.setattr(gw, key, path)
    for key in ("GPU_LOCK", "GPU_HOLDER", "MAILBOX", "QUIET", "BOOT_ID"):
        monkeypatch.setattr(gw, key, tmp_path / key.lower())
    gw.GPU_LOCK.touch()
    gw.MAILBOX.touch()
    gw.BOOT_ID.write_text("admission-boot\n")
    monkeypatch.setattr(gw, "_nightly_inactive", lambda: True)
    real_gpu_check = gw._gpu_check

    def mock_locked(lane, locked, *, gpu_free):
        if not locked:
            real_gpu_check(lane, locked, gpu_free=gpu_free)

    monkeypatch.setattr(gw, "_gpu_check", mock_locked)

    origin = gw._utc("2026-11-23T23:00:10Z")

    def clock(when, *, boot_offset_s=0):
        now = gw._utc(when)
        boot = (86_400 + boot_offset_s) * 10**9 + (now - origin) * 1000
        monkeypatch.setattr(gw, "_sample", lambda *, after_utc=False: (boot, now))

    clock("2026-11-23T23:00:10Z")
    return clock


@pytest.fixture
def campaign(tmp_path, host):
    return Campaign(tmp_path / "demo")


@pytest.mark.parametrize("mode", [fcntl.LOCK_SH, fcntl.LOCK_EX])
def test_gpu_free_and_recheck(campaign, host, mode):
    with gw.GPU_LOCK.open("a") as busy:
        fcntl.flock(busy, mode)
        with pytest.raises(gw.WindowError, match="GPU_FREE"):
            campaign.admit()
    preflight = campaign.admit()
    assert preflight["gpu_locked"] is False
    assert preflight["predecessor"] == {"id": "GPU_FREE"}
    with gw.campaign_lock(campaign.root) as lock:
        with pytest.raises(gw.WindowError, match="original reservation"):
            gw.record_admission(preflight, lock)
    host("2026-11-24T01:29:00Z")
    with pytest.raises(gw.WindowError, match="remaining reservation"):
        campaign.admit(locked=True)


def test_official_lock_cpu_private(tmp_path):
    """Exercise the real inherited FD/kernel check using a private bash holder."""
    wrapper = tmp_path / "holder.sh"
    script = tmp_path / "entry.py"
    lock = tmp_path / "lock"
    holder = tmp_path / "holder"
    wrapper.write_text(
        'exec 9>>"$LOCK"\nflock -x 9\n'
        'token="gpuwrf-lock-$$-1-2"\n'
        'printf "holder=demo pid=%s since=now token=%s cmd=cpu-test\\n" "$$" "$token" > "$HOLDER"\n'
        'export GPUWRF_GPU_LOCK_HELD=1 GPUWRF_GPU_LOCK_FD=9 GPUWRF_GPU_LOCK_LABEL=demo\n'
        'export GPUWRF_GPU_LOCK_FILE="$LOCK" GPUWRF_GPU_LOCK_HOLDER_FILE="$HOLDER" GPUWRF_GPU_LOCK_TOKEN="$token"\n'
        '"$@" &\nwait "$!"\n',
    )
    script.write_text(
        "import os\nfrom pathlib import Path\nfrom scripts import go_window as g\n"
        "g.GPU_LOCK = Path(os.environ['LOCK'])\ng.GPU_HOLDER = Path(os.environ['HOLDER'])\n"
        "g.WRAPPER = Path(os.environ['WRAPPER'])\ng._gpu_check('demo', True, gpu_free=False)\n"
        "os.close(9)\n"
        "try:\n    g._gpu_check('demo', True, gpu_free=False)\n"
        "except FileNotFoundError:\n    pass\nelse:\n    raise AssertionError('accepted a missing inherited fd')\n",
    )
    env = os.environ | {"LOCK": str(lock), "HOLDER": str(holder), "WRAPPER": str(wrapper),
                        "PYTHONPATH": str(Path(gw.__file__).resolve().parents[1])}
    subprocess.run(["/usr/bin/bash", str(wrapper), sys.executable, "-B", str(script)], env=env, check=True, timeout=10)


def test_pull_forward_requires_registration_and_new_lease(campaign, host):
    original = campaign.go
    previous_seal = gw.pin_file(campaign.package / "PACKAGE.sha256")
    changes = {"supersedes": original, "window_utc": ["2026-11-23T22:30Z", "2026-11-24T01:00Z"]}
    host("2026-11-23T22:30:04Z")
    unregistered = campaign.issue("DRAFT", register=False, **changes)
    with pytest.raises(gw.WindowError, match="missing from the manager ledger"):
        campaign.admit(go=unregistered)
    pulled = campaign.issue("R2", **changes)
    campaign.lease(original, "2026-11-24T01:30Z")
    with pytest.raises(gw.WindowError, match="lease"):
        campaign.admit(go=pulled)
    with pytest.raises(gw.WindowError, match="superseded"):
        campaign.admit(go=original)
    campaign.lease(pulled, changes["window_utc"][1])
    admission = campaign.admit(go=pulled)
    assert admission["window_utc"] == changes["window_utc"]
    assert admission["binding"]["package_seal_sha256"] == previous_seal["sha256"]
    assert gw.pin_file(campaign.package / "PACKAGE.sha256") == previous_seal


@pytest.mark.parametrize("change,match", [
    ("superseded", "superseded"),
    ("unregistered", "missing from the manager ledger"),
    ("go_removed", "manager GO file is missing"),
    ("revoked", "GO was revoked"),
    ("revoked_multiple", "GO was revoked"),
    ("lease_removed", "live manager lease is missing"),
    ("lease_reissued", "differs from admitted lease pin"),
])
def test_record_admission_rechecks_live_authority_at_publication(campaign, monkeypatch, change, match):
    reservation = campaign.admit(locked=True)
    lease = Path(reservation["lease"]["path"])
    fsync = os.fsync

    def revoke_after_stage_sync(fd):
        fsync(fd)
        if not os.readlink(f"/proc/self/fd/{fd}").endswith(f".{gw.ADMISSION}.pending"):
            return
        if change == "superseded":
            campaign.issue("R2", supersedes=campaign.go)
            campaign.lease(campaign.go, campaign.go_doc["window_utc"][1])
        elif change == "unregistered":
            (gw.GO_DIR / "GO_LEDGER.jsonl").write_text("")
        elif change == "go_removed":
            Path(campaign.go["path"]).unlink()
        elif change.startswith("revoked"):
            campaign.revoke(multiple=change == "revoked_multiple")
        elif change == "lease_removed":
            lease.unlink()
        else:
            campaign.lease(campaign.go, "2026-11-24T02:00Z")

    monkeypatch.setattr(os, "fsync", revoke_after_stage_sync)
    with gw.campaign_lock(campaign.root) as lock:
        with pytest.raises(gw.WindowError, match=match):
            gw.record_admission(reservation, lock)
    assert not (campaign.out / gw.ADMISSION).exists()
    assert not (campaign.out / f".{gw.ADMISSION}.pending").exists()


@pytest.mark.parametrize("field,delta,match", [
    ("window_utc", ["2026-11-23T17:59Z", "2026-11-23T20:00Z"], "UTC window bounds"),
    ("window_utc", ["2026-11-23T18:00Z", "2026-11-23T20:00Z"], "pull-forward"),
    ("window_utc", ["2026-11-23T23:00Z", "2026-11-24T01:31Z"], "UTC window bounds"),
    ("root_floor_B", 0, "lowers sealed ROOT"),
    ("budget_gpu_s", 89, "arm scope"),
    ("predecessor_terminal", {"path": "/wrong"}, "no predecessor terminal"),
    ("predecessor_id", "UNKNOWN", "unsealed or ambiguous predecessor"),
])
def test_bad_go(campaign, field, delta, match):
    replacement = campaign.issue("R2", supersedes=campaign.go, **{field: delta})
    with pytest.raises(gw.WindowError, match=match):
        campaign.admit(go=replacement)


@pytest.mark.parametrize("when,accepted", [
    ("2026-11-23T22:59:59Z", False), ("2026-11-23T23:00:00Z", False),
    ("2026-11-23T23:00:02Z", True), ("2026-11-24T01:28:28Z", True),
    ("2026-11-24T01:28:29Z", False), ("2026-11-24T01:30:00Z", False),
])
def test_admission_reservation_edges(campaign, host, when, accepted):
    host(when)
    if accepted:
        row = campaign.admit()
        assert row["remaining_s"] == 90
        assert row["cutoff_boottime_ns"] - row["admitted_boottime_ns"] == 60 * 10**9
    else:
        with pytest.raises(gw.WindowError, match="remaining reservation"):
            campaign.admit()


@pytest.mark.parametrize("clock_change", ["utc_cutoff", "utc_rollback", "arm_boottime"])
def test_admission_rechecks_clocks_after_staging_fsync(campaign, host, monkeypatch, clock_change):
    fsync = os.fsync
    crossed = []
    with gw.campaign_lock(campaign.root) as lock:
        record = campaign.admit(locked=True)
        boot, utc = gw._sample()
        changed = {
            "utc_cutoff": (boot, gw._utc("2026-11-24T01:30:01Z")),
            "utc_rollback": (boot, utc - 3 * gw.SECOND_US),
            "arm_boottime": (record["cutoff_boottime_ns"], utc + 60 * gw.SECOND_US),
        }[clock_change]

        def flush(fd):
            fsync(fd)
            if Path(os.readlink(f"/proc/self/fd/{fd}")).name == f".{gw.ADMISSION}.pending":
                monkeypatch.setattr(gw, "_sample", lambda *, after_utc=False: changed)
                crossed.append(True)

        monkeypatch.setattr(os, "fsync", flush)
        with pytest.raises(gw.WindowError, match="admission clock discontinuity or UTC/BOOTTIME cutoff"):
            gw.record_admission(record, lock)
    assert crossed == [True]
    assert not (campaign.out / gw.ADMISSION).exists()
    assert not (campaign.out / f".{gw.ADMISSION}.pending").exists()


def test_nightly_due_at_arm_boundary(campaign, host, monkeypatch):
    campaign.admit()
    host("2026-11-24T00:04:00Z")
    source = gw.WN3_SOURCE / "20261123_12z"
    source.mkdir()
    write(source / "manifest.json", {"status": "PENDING"})
    campaign.admit(locked=True)
    write(source / "manifest.json", {"status": "SUCCEEDED"})
    with pytest.raises(gw.NightlyYield, match="due for 20261123_12z") as error:
        campaign.admit(locked=True)
    assert error.value.disposition == "YIELD_NIGHTLY"
    status = gw.NIGHTLY_STATUS / source.name
    status.mkdir()
    write(status / "STATUS.json", {"verdict": "SKIPPED"})
    campaign.admit(locked=True)
    monkeypatch.setattr(gw, "_nightly_inactive", lambda: False)
    with pytest.raises(gw.NightlyYield, match="active"):
        campaign.admit(locked=True)


def test_nightly_block_and_dated_owner_exception(campaign, host):
    campaign.go = campaign.issue("R2", supersedes=campaign.go,
                                 window_utc=["2026-11-23T19:30Z", "2026-11-23T22:00Z"])
    host("2026-11-23T19:38:58Z")
    campaign.admit()
    host("2026-11-23T19:39:00Z")
    with pytest.raises(gw.NightlyYield, match="overlaps Nightly"):
        campaign.admit()
    (gw.CROSS / "OWNER_RUN_THROUGH_20261122.md").write_text("Different day")
    with pytest.raises(gw.NightlyYield, match="overlaps Nightly"):
        campaign.admit()
    (gw.CROSS / "OWNER_RUN_THROUGH_20261123.md").write_text("Manager recorded explicit owner instruction")
    campaign.admit()
    source = gw.WN3_SOURCE / "20261123_12z"
    source.mkdir()
    write(source / "manifest.json", {"status": "SUCCEEDED"})
    with pytest.raises(gw.NightlyYield, match="due"):
        campaign.admit()


def predecessor_entry(campaign):
    return {
        "id": "PRIOR", "terminal_path": str(campaign.root / "{attempt}" / "TERMINAL.json"),
        "terminal_schema": "demo.terminal.v1", "producer": campaign.name, "package_seals": [campaign.seal],
        "verdicts": ["PASS", "STOP"],
        "mailbox_regex": (r"^demo: MARKER END (?P<verdict>PASS|STOP|HOLD) GO=(?P<go_prefix>[a-f0-9]{8}) "
                          r"(?P<path>\S+) SHA (?P<sha256>[a-f0-9]{64})$"),
    }


def publish_terminal(campaign, certificate, *, verdict="PASS", **override):
    row = {"schema": "demo.terminal.v1", "attempt": "attempt1", "producer": campaign.name, "verdict": verdict,
           "seal": campaign.seal, "utc": "2026-11-23T23:02:00Z", "go_sha256": campaign.go["sha256"]}
    if certificate:
        row["receipt"] = gw.consumer_accept(certificate)["artifacts"]["receipt"]
    row.update(override)
    pin = write(campaign.out.parent / "TERMINAL.json", row)
    return row, pin


@pytest.mark.parametrize("variant", ["PASS", "STOP", "HOLD", "marker", "scope", "path", "certificate", "order"])
def test_predecessor_same_attempt(campaign, tmp_path, host, variant):
    with gw.campaign_lock(campaign.root) as lock:
        admission = campaign.persist(lock)
        certificate = gw.certify(campaign.provisional(admission), lock=lock)
    kwargs = {}
    if variant in {"STOP", "HOLD"}:
        kwargs["verdict"] = variant
        certificate = None
    if variant == "scope":
        kwargs["go_sha256"] = "b" * 64
    if variant == "order":
        kwargs["utc"] = "2026-11-23T23:04:00Z"
    row, terminal = publish_terminal(campaign, certificate, **kwargs)
    marker_prefix = row["go_sha256"][:8] if variant != "marker" else "a" * 8
    if variant == "path":
        terminal = write(campaign.out / "TERMINAL.json", row)
    gw.MAILBOX.write_text(f"2026-11-23T23:03:00Z demo: MARKER END {row['verdict']} GO={marker_prefix} "
                          f"{terminal['path']} SHA {terminal['sha256']}\n")
    successor = Campaign(tmp_path / "successor", name="OTHER", predecessor=predecessor_entry(campaign))
    successor.go = successor.issue("R2", supersedes=successor.go, predecessor_id="PRIOR",
                                   predecessor_terminal=terminal,
                                   predecessor_certificate=None if variant == "certificate" else certificate,
                                   window_utc=["2026-11-23T23:03:00Z", "2026-11-24T01:30Z"])
    host("2026-11-23T23:03:02Z")
    if variant in {"PASS", "STOP"}:
        assert successor.admit()["predecessor"]["terminal"] == terminal
    else:
        with pytest.raises(gw.WindowError, match="predecessor|CERTIFIED_PASS"):
            successor.admit()


def test_only_certificate_qualifies_and_is_idempotent(campaign, host):
    with gw.campaign_lock(campaign.root) as lock:
        admission = campaign.persist(lock)
        artifacts = campaign.provisional(admission)
        fake_pin = artifacts["receipt"] | {"path": str(campaign.out / gw.CERTIFICATE)}
        with pytest.raises(gw.PublicationIncomplete, match="lock is busy"):
            gw.consumer_accept(fake_pin)
        host("2026-11-24T01:29:57Z")
        cert = gw.certify(artifacts, lock=lock)
        assert gw.certify(artifacts, lock=lock) == cert
    host("2026-11-24T04:30:00Z")
    row = gw.consumer_accept(cert)
    assert row["status"] == "CERTIFIED_PASS"
    assert row["admission"] == admission
    assert row["artifacts"]["receipt"] == artifacts["receipt"]
    replacement = campaign.out / "replacement.json"
    write(replacement, {"status": "PASS"})
    replacement.replace(campaign.out / gw.ARTIFACTS["receipt"])
    with pytest.raises(gw.WindowError, match="pinned file changed"):
        gw.consumer_accept(cert)


@pytest.mark.parametrize("when", ["2026-11-24T01:29:58Z", "2026-11-24T01:30:00Z"])
def test_strict_cutoff_and_registry_correction(campaign, host, when):
    with gw.campaign_lock(campaign.root) as lock:
        admission = campaign.persist(lock)
        artifacts = campaign.provisional(admission)
        host(when)
        with pytest.raises(gw.WindowError, match="strict GO cutoff"):
            gw.certify(artifacts, lock=lock)
        before = campaign.registry.read_bytes()
        late = campaign.recover(admission, lock)
        assert campaign.recover(admission, lock) == late
        ledger = campaign.registry.read_bytes()
        assert ledger.startswith(before)
        assert len(ledger.splitlines()) == 2
        assert json.loads(ledger.splitlines()[-1])["status"] == "FAILED"
        assert not (campaign.out / gw.CERTIFICATE).exists()


def test_time_sample_follows_final_provisional_fsync(campaign, host, monkeypatch):
    with gw.campaign_lock(campaign.root) as lock:
        admission = campaign.persist(lock)
        artifacts = campaign.provisional(admission)
        host("2026-11-24T01:29:57Z")
        fsync_dir = gw._fsync_dir

        def finish_after_cutoff(path):
            fsync_dir(path)
            if path == campaign.out:
                host("2026-11-24T01:29:58Z")

        monkeypatch.setattr(gw, "_fsync_dir", finish_after_cutoff)
        with pytest.raises(gw.WindowError, match="strict GO cutoff"):
            gw.certify(artifacts, lock=lock)
        assert not (campaign.out / gw.CERTIFICATE).exists()


def test_recovery_keeps_admitted_cutoff_after_supersession(campaign, host):
    with gw.campaign_lock(campaign.root) as lock:
        admission = campaign.persist(lock)
        campaign.provisional(admission)
        campaign.issue("R2", supersedes=campaign.go, window_utc=["2026-11-24T00:30Z", "2026-11-24T03:00Z"])
        host("2026-11-24T01:31:00Z")
        assert campaign.recover(admission, lock)["path"] == str(campaign.out / gw.LATE)


@pytest.mark.parametrize("recover", [False, True])
def test_already_admitted_attempt_uses_historical_authority(campaign, host, recover):
    with gw.campaign_lock(campaign.root) as lock:
        admission = campaign.persist(lock)
        artifacts = campaign.provisional(admission)
        campaign.revoke()
        (gw.LEASE_DIR / f"{campaign.lane}.lease").unlink()
        host("2026-11-23T23:00:30Z")
        pin = campaign.recover(admission, lock) if recover else gw.certify(artifacts, lock=lock)
    assert gw.consumer_accept(pin)["admission"] == admission


@pytest.mark.parametrize("when,boot_offset_s", [
    ("2026-11-24T01:20:00Z", 660),  # BOOTTIME at 01:31, UTC rolled back.
    ("2026-11-24T01:29:57Z", 1),    # BOOTTIME equals the correlated strict cutoff.
])
def test_correlated_cutoff_rejects_lagging_utc_and_retires_registry(campaign, host, when, boot_offset_s):
    with gw.campaign_lock(campaign.root) as lock:
        admission = campaign.persist(lock)
        artifacts = campaign.provisional(admission)
        host(when, boot_offset_s=boot_offset_s)
        with pytest.raises(gw.PublicationLate, match="strict GO cutoff"):
            gw.certify(artifacts, lock=lock)
        late = campaign.recover(admission, lock)
        observation = json.loads(Path(late["path"]).read_bytes())
        assert observation["status"] == "LATE"
        assert observation["observed_utc"] == gw._timestamp(gw._utc(when))
        assert observation["observed_boottime_ns"] == gw._sample()[0]
        assert campaign.registry_status(observation["binding"]) == "FAILED"
        assert campaign.recover(admission, lock) == late


@pytest.mark.parametrize("boot_offset_s", [-3, 3, 2])
def test_clock_continuity_bound(campaign, host, boot_offset_s):
    with gw.campaign_lock(campaign.root) as lock:
        admission = campaign.persist(lock)
        artifacts = campaign.provisional(admission)
        host("2026-11-23T23:00:30Z", boot_offset_s=boot_offset_s)
        if abs(boot_offset_s) > 2:
            with pytest.raises(gw.WindowError, match="publication clock discontinuity"):
                gw.certify(artifacts, lock=lock)
            with pytest.raises(gw.WindowError, match="recovery clock discontinuity"):
                campaign.recover(admission, lock)
            assert not (campaign.out / gw.CERTIFICATE).exists()
            assert not (campaign.out / gw.LATE).exists()
            host("2026-11-23T23:00:40Z")
        pin = campaign.recover(admission, lock)
    row = gw.consumer_accept(pin)
    assert row["observed_boot_id"] == "admission-boot"
    assert (row["observed_boottime_ns"], gw._utc(row["observed_utc"])) == gw._sample()


def test_recovery_rechecks_correlated_end_after_final_fsync(campaign, host, monkeypatch):
    with gw.campaign_lock(campaign.root) as lock:
        admission = campaign.persist(lock)
        campaign.provisional(admission)
        host("2026-11-24T01:29:57Z")
        fsync_dir = gw._fsync_dir

        def finish_after_correlated_cutoff(path):
            fsync_dir(path)
            if path == campaign.out:
                host("2026-11-24T01:29:57Z", boot_offset_s=1)

        monkeypatch.setattr(gw, "_fsync_dir", finish_after_correlated_cutoff)
        assert campaign.recover(admission, lock)["path"] == str(campaign.out / gw.LATE)
        assert not (campaign.out / gw.CERTIFICATE).exists()


@pytest.mark.parametrize("entrypoint", ["certify", "recover"])
def test_certificate_rechecks_cutoff_after_its_staging_fsync(campaign, host, monkeypatch, entrypoint):
    fsync = os.fsync
    crossed = []
    with gw.campaign_lock(campaign.root) as lock:
        admission = campaign.persist(lock)
        artifacts = campaign.provisional(admission)
        host("2026-11-24T01:29:57Z")

        def flush(fd):
            fsync(fd)
            if Path(os.readlink(f"/proc/self/fd/{fd}")).name == f".{gw.CERTIFICATE}.pending":
                host("2026-11-24T01:30:01Z")
                crossed.append(True)

        monkeypatch.setattr(os, "fsync", flush)
        if entrypoint == "certify":
            with pytest.raises(gw.PublicationLate, match="strict GO cutoff"):
                gw.certify(artifacts, lock=lock)
        late = campaign.recover(admission, lock)
        assert late["path"] == str(campaign.out / gw.LATE)
        binding = json.loads(Path(admission["path"]).read_bytes())["binding"]
        assert campaign.registry_status(binding) == "FAILED"
    assert crossed == [True]
    assert not (campaign.out / gw.CERTIFICATE).exists()
    assert not (campaign.out / f".{gw.CERTIFICATE}.pending").exists()


def test_forward_step_alone_does_not_retire_attempt(campaign, host):
    with gw.campaign_lock(campaign.root) as lock:
        admission = campaign.persist(lock)
        artifacts = campaign.provisional(admission)
        host("2026-11-24T01:31:00Z", boot_offset_s=-660)
        with pytest.raises(gw.WindowError, match="publication clock discontinuity"):
            gw.certify(artifacts, lock=lock)
        with pytest.raises(gw.WindowError, match="recovery clock discontinuity"):
            campaign.recover(admission, lock)
        assert not (campaign.out / gw.LATE).exists()
        host("2026-11-24T01:21:00Z")
        assert campaign.recover(admission, lock)["path"] == str(campaign.out / gw.CERTIFICATE)


@pytest.mark.parametrize("mutation", ["missing_pair", "clock_step", "wrong_boot", "correlated_end"])
def test_consumer_verifies_certificate_clock_pair(campaign, host, mutation):
    with gw.campaign_lock(campaign.root) as lock:
        admission = campaign.persist(lock)
        artifacts = campaign.provisional(admission)
        host("2026-11-24T01:29:57Z")
        pin = gw.certify(artifacts, lock=lock)
    row = gw.consumer_accept(pin)
    if mutation == "missing_pair":
        del row["observed_boottime_ns"]
    elif mutation == "clock_step":
        row["observed_boottime_ns"] -= 3 * 10**9
    elif mutation == "wrong_boot":
        row["observed_boot_id"] = "other-boot"
    else:
        row["observed_boottime_ns"] += 10**9
    cert = Path(pin["path"])
    cert.unlink()
    with pytest.raises(gw.WindowError, match="clock|cutoff"):
        gw.consumer_accept(write(cert, row))


def test_recovery_new_boot_cannot_certify(campaign, host):
    with gw.campaign_lock(campaign.root) as lock:
        admission = campaign.persist(lock)
        campaign.provisional(admission)
        gw.BOOT_ID.write_text("other-boot")
        with pytest.raises(gw.WindowError, match="clock discontinuity"):
            campaign.recover(admission, lock)
        host("2026-11-24T01:30:00Z")
        assert campaign.recover(admission, lock)["path"] == str(campaign.out / gw.LATE)


def test_optional_time_evidence(tmp_path, host):
    campaign = Campaign(tmp_path / "optional", witness=False)
    with gw.campaign_lock(campaign.root) as lock:
        admission = campaign.persist(lock)
        certificate = gw.certify(campaign.provisional(admission), lock=lock)
    assert set(gw.consumer_accept(certificate)["artifacts"]) == {"registry_readback", "receipt"}


def kill_child():
    os.kill(os.getpid(), signal.SIGKILL)


def child_exit(func):
    pid = os.fork()
    if pid == 0:
        try:
            func()
        except BaseException:
            import traceback
            traceback.print_exc()
        os._exit(1)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == -signal.SIGKILL


@pytest.mark.parametrize("checkpoint", [
    "admission", "registry_event", "registry_readback", "receipt", "time_evidence",
    "staged_certificate", "certificate_link", "certificate",
])
@pytest.mark.parametrize("recovery_late", [False, True])
def test_producer_termination_after_each_write(campaign, host, checkpoint, recovery_late):
    def producer():
        def stop_at(stage):
            if stage == checkpoint:
                kill_child()

        with gw.campaign_lock(campaign.root) as lock:
            admission = campaign.persist(lock)
            stop_at("admission")
            pins = campaign.provisional(admission, stop_at)
            if checkpoint in {"staged_certificate", "certificate_link"}:
                link = os.link

                def interrupt(temporary, path):
                    stop_at("staged_certificate")
                    link(temporary, path)
                    stop_at("certificate_link")

                os.link = interrupt
            gw.certify(pins, lock=lock)
            stop_at("certificate")

    child_exit(producer)
    cert = campaign.out / gw.CERTIFICATE
    admission = gw.pin_file(campaign.out / gw.ADMISSION)
    raw = campaign.out / "raw_keep"
    raw.write_bytes(b"raw forecast fixture")
    committed = checkpoint in {"certificate_link", "certificate"}
    if not committed:
        assert not cert.exists()
        with pytest.raises(gw.PublicationIncomplete, match="missing"):
            gw.consumer_accept({"path": str(cert), "bytes": 0, "sha256": "a" * 64})
    host("2026-11-24T01:30:00Z" if recovery_late else "2026-11-23T23:01:00Z")
    with gw.campaign_lock(campaign.root) as lock:
        if committed or not recovery_late and checkpoint in {"time_evidence", "staged_certificate"}:
            assert campaign.recover(admission, lock) == gw.pin_file(cert)
        elif recovery_late:
            late = campaign.recover(admission, lock)
            assert late["path"] == str(campaign.out / gw.LATE)
            result = json.loads(Path(admission["path"]).read_bytes())
            assert campaign.registry_status(result["binding"]) == (None if checkpoint == "admission" else "FAILED")
        else:
            with pytest.raises(gw.PublicationIncomplete, match="incomplete"):
                campaign.recover(admission, lock)
    if cert.exists():
        assert gw.consumer_accept(gw.pin_file(cert))["status"] == "CERTIFIED_PASS"
    assert not (campaign.out / f".{gw.CERTIFICATE}.pending").exists()
    assert raw.read_bytes() == b"raw forecast fixture"


@pytest.mark.parametrize("checkpoint", ["late_marker", "registry_update"])
def test_recovery_termination_is_idempotent(campaign, host, checkpoint):
    with gw.campaign_lock(campaign.root) as lock:
        admission = campaign.persist(lock)
        campaign.provisional(admission)
    host("2026-11-24T01:30:00Z")

    def recovery():
        def correct(binding):
            if checkpoint == "late_marker":
                kill_child()
            campaign.registry_event(binding, "FAILED")
            kill_child()

        with gw.campaign_lock(campaign.root) as lock:
            gw.recover(admission, lock=lock, registry_status=campaign.registry_status, append_registry_failed=correct)

    child_exit(recovery)
    with gw.campaign_lock(campaign.root) as lock:
        before = gw.pin_file(campaign.out / gw.LATE)
        assert campaign.recover(admission, lock) == before
        assert campaign.recover(admission, lock) == before
    assert [json.loads(line)["status"] for line in campaign.registry.read_text().splitlines()] == ["DONE_HELD", "FAILED"]
