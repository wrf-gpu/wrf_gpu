"""Exercise the GO stack with a real private ALISIOS registry and kernel flock."""
import fcntl
import json
import os

import pytest

from scripts import alisios_registry, batch_custody, batch_queue, go_window as gw
from test_go_window import Campaign, host, predecessor_entry, publish_terminal, write


def request(campaign, go=None):
    return dict(go=go or campaign.go, seal_policy=campaign.seal_policy,
                predecessors=campaign.policy["allowed_predecessors"], attempt="attempt1", arm="A")


def test_queue_named_predecessor_and_pull_forward(tmp_path, host):
    predecessor = Campaign(tmp_path / "previous", name="PREV")
    with gw.campaign_lock(predecessor.root) as lock:
        admission = predecessor.persist(lock)
        cert = gw.certify(predecessor.provisional(admission), lock=lock)
    host("2026-11-23T23:00:10Z")
    entry = predecessor_entry(predecessor)
    terminal, pin = publish_terminal(predecessor, cert, verdict="STOP", utc="2026-11-23T23:00:10Z")
    gw.MAILBOX.write_text(f"{terminal['utc']} demo: MARKER END STOP GO={predecessor.go['sha256'][:8]} "
                          f"{pin['path']} SHA {pin['sha256']}\n")
    follower = Campaign(tmp_path / "next", name="NEXT", predecessor=entry)
    later = follower.issue("R2", supersedes=follower.go, predecessor_id=entry["id"],
                           predecessor_terminal=pin, window_utc=["2026-11-23T23:01Z", "2026-11-24T01:30Z"])
    host("2026-11-23T23:01:03Z")
    with gw.GPU_LOCK.open("a") as busy:
        fcntl.flock(busy, fcntl.LOCK_SH)
        assert batch_queue.lock_holders() == (os.getpid(),)
        with pytest.raises(batch_queue.QueueBusy):
            batch_queue.preflight(**request(follower, later))
        host("2026-11-24T01:29:00Z")
        with pytest.raises(gw.WindowError, match="remaining reservation"):
            batch_queue.preflight(**request(follower, later))
        host("2026-11-23T23:01:03Z")
    gw.GPU_HOLDER.write_text("stale launcher with a still-live PID")
    assert batch_queue.lock_holders() == ()
    admitted = batch_queue.preflight(**request(follower, later))
    assert admitted["predecessor"]["terminal"] == pin
    with pytest.raises(gw.WindowError, match="in-lock"):
        batch_queue.supervision_bounds(admitted)
    free = follower.issue("R3", supersedes=later)
    with pytest.raises(gw.WindowError, match="superseded"):
        batch_queue.admit_locked(**request(follower, later))
    locked = batch_queue.admit_locked(**request(follower, free))
    assert locked["predecessor"] == {"id": "GPU_FREE"}
    assert batch_queue.supervision_bounds(locked)["cutoff_boottime_s"] == locked["cutoff_boottime_ns"] / 10**9
    with pytest.raises(gw.WindowError, match="differ from the seal"):
        batch_queue.preflight(**(request(follower, free) | {"predecessors": [entry]}))


@pytest.fixture
def custody(tmp_path, host, monkeypatch):
    # Even production alias controls use a private stand-in.
    atlas = tmp_path / "atlas"
    atlas.mkdir()
    production = tmp_path / "production"
    production.mkdir()
    monkeypatch.setattr(alisios_registry, "PRODUCTION_ATLAS", production)
    registry = alisios_registry.Registry(atlas_dir=atlas, smoke=True)
    campaign = Campaign(tmp_path / "demo", witness=False)
    with gw.campaign_lock(campaign.root) as lock:
        admission = campaign.persist(lock)
        adapter = batch_custody.Custody(admission, lock=lock, registry=registry, by="evidence-8dfa450e46")
        yield adapter, registry, production


START = dict(producer="evidence-8dfa450e46", purpose="private host integration", family="batch",
             forcing="WN3", engine="GPU WRF", nests="9/3/1 km", lead_h=24,
             issue="20260227_18z", retention="raw_delete_after_extract")
END = {"corpus": "retained", "ended_utc": "2026-11-23T23:00:11Z"}


def stage(adapter, **options):
    commit = adapter.stage_held(END, **options)
    proof = {"status": "PASS", "binding": adapter.binding, "admission": adapter.admission,
             "registry_readback": commit}
    receipt = write(adapter.out / gw.ARTIFACTS["receipt"], proof)
    return {"admission": adapter.admission, "registry_readback": commit, "receipt": receipt}


def data_row(adapter):
    return {"id": "CUT01", "name": "Readback cuts", "path": str(adapter.out / "cuts"),
            "size_bytes": 98765432, "status": "CLEAN", "rule": "held post-chain cuts"}


def release_evidence(adapter, raw, digest, size):
    d270 = adapter.out / "D270"
    d270.mkdir(exist_ok=True)
    cuts = {}
    for name in ("D270_d03.npz", "STATIONS_JOINTK.csv"):
        cut = d270 / name
        cut.write_bytes(b"private retained product")
        pin = gw.pin_file(cut)
        cuts[name] = {"bytes": pin["bytes"], "sha256": pin["sha256"]}
    return {
        "inventory": write(adapter.out / "RAW_LIST.json", {
            "status": "COMPLETE_HELD", "descendants_reaped": True, "bytes": size,
            "files": [{"path": str(raw), "bytes": size, "regular": True, "sha256": digest}]}),
        "d270": write(d270 / "MANIFEST.json", {"status": "PASS", "files": cuts,
                                             "domains": {"d03": {"history_sha256": {raw.name: digest}}}}),
    }


def journal_receipt(adapter, cert, entries, receipt_name, **updates):
    journal = adapter.out / "RAW_RELEASE_JOURNAL.jsonl"
    journal.write_text("".join(json.dumps(event) + "\n" for event in entries))
    pin = gw.pin_file(journal)
    intent = entries[0]
    proof = {"status": "PASS", "binding": adapter.binding, "admission": adapter.admission, "certificate": cert,
             "count": 1, "bytes_released": intent["bytes"], "inventory_sha256": intent["inventory_sha256"],
             "d270_sha256": intent["d270_sha256"], "journal": pin, "journal_sha256": pin["sha256"]}
    return write(adapter.out / receipt_name, proof | updates)


def test_real_registry_happy_path_and_journal_retry(custody):
    adapter, registry, _ = custody
    assert adapter.start(START) == adapter.run_id
    data = data_row(adapter)
    raw = adapter.out / "wrfout" / "wrfout_d03"
    raw.parent.mkdir()
    raw.write_bytes(b"private")
    evidence = release_evidence(adapter, raw, gw.pin_file(raw)["sha256"], raw.stat().st_size)
    artifacts = stage(adapter, data_map_rows=[data], raw_release=evidence)
    original_commit = artifacts["registry_readback"]
    assert adapter.stage_held(END, data_map_rows=[data], raw_release=evidence) == original_commit
    with pytest.raises(gw.PublicationIncomplete):
        adapter.prepare_release({"path": str(adapter.out / gw.CERTIFICATE), "bytes": 0, "sha256": "0" * 64})
    assert not (registry.atlas / "DATA_REGISTRY.jsonl").exists()

    cert = adapter.certify(artifacts)
    assert adapter.prepare_release(cert) == adapter.binding
    assert adapter.prepare_release(cert) == adapter.binding
    assert adapter._state()[0]["status"] == "DONE_HELD"
    events = registry.reg.rl.read_events(registry.atlas / "DATA_REGISTRY.jsonl")
    assert len(events) == 1 and events[0]["size_bytes"] == data["size_bytes"]
    intent = {"action": "intent", "path": str(raw), "bytes": raw.stat().st_size,
              "sha256": gw.pin_file(raw)["sha256"], "go_sha256": adapter.binding["go_sha256"],
              "inventory_sha256": evidence["inventory"]["sha256"], "d270_sha256": evidence["d270"]["sha256"]}
    journal = adapter.out / "RAW_RELEASE_JOURNAL.jsonl"
    partial = journal_receipt(adapter, cert, [intent], "PARTIAL_RELEASE.json")
    with pytest.raises(alisios_registry.RegistryError, match="incomplete intent"):
        adapter.record_clean(cert, partial)
    assert raw.read_bytes() == b"private" and adapter._state()[0]["status"] == "DONE_HELD"
    raw.unlink()
    forged = intent | {"sha256": "c" * 64, "bytes": 42}
    wrong = journal_receipt(adapter, cert, [forged, forged | {"action": "released"}], "WRONG_ROW.json")
    with pytest.raises(alisios_registry.RegistryError, match="certified file paths, hashes or sizes"):
        adapter.record_clean(cert, wrong)
    completed = [intent, intent | {"action": "released"}]
    wrong = journal_receipt(adapter, cert, completed, "WRONG_PIN.json", d270_sha256="e" * 64)
    with pytest.raises(alisios_registry.RegistryError, match="certified RAW inventory or D270 proof"):
        adapter.record_clean(cert, wrong)
    release = journal_receipt(adapter, cert, completed, "RAW_RELEASE.json")
    before = journal.read_bytes()
    journal.write_text("altered")
    with pytest.raises(gw.WindowError, match="pinned file changed"):
        adapter.record_clean(cert, release)
    assert adapter._state()[0]["status"] == "DONE_HELD"
    journal.write_bytes(before)
    adapter.record_clean(cert, release)
    adapter.record_clean(cert, release)
    assert [e["status"] for e in registry._events()[1:]] == ["DONE_HELD", "DONE_CLEAN"]
    assert adapter._state()[0]["raw_deleted"] is True


def test_false_clean_without_certified_inventory(custody):
    adapter, registry, _ = custody
    adapter.start(START)
    cert = adapter.certify(stage(adapter))
    raw = adapter.out / "wrfout" / "wrfout_d03_never_created"
    raw.parent.mkdir()
    fake = {"action": "intent", "path": str(raw), "bytes": 42, "sha256": "a" * 64,
            "inventory_sha256": "b" * 64, "d270_sha256": "c" * 64, "go_sha256": adapter.binding["go_sha256"]}
    release = journal_receipt(adapter, cert, [fake, fake | {"action": "released"}], "RAW_RELEASE.json")
    for operation in (lambda: adapter.record_clean(cert, release), lambda: adapter.prepare_release(cert)):
        with pytest.raises(alisios_registry.RegistryError, match="certified inventory and D270 pins"):
            operation()
    assert [row["status"] for row in registry._events()[1:]] == ["DONE_HELD"]


def test_release_checks_retained_export_sha256(custody):
    adapter, registry, _ = custody
    adapter.start(START)
    raw = adapter.out / "wrfout" / "wrfout_d03"
    raw.parent.mkdir()
    raw.write_bytes(b"held")
    evidence = release_evidence(adapter, raw, gw.pin_file(raw)["sha256"], raw.stat().st_size)
    cert = adapter.certify(stage(adapter, data_map_rows=[data_row(adapter)], raw_release=evidence))
    cut = adapter.out / "D270/D270_d03.npz"
    before = cut.read_bytes()
    cut.write_bytes(b"X" + before[1:])
    with pytest.raises(alisios_registry.RegistryError, match="export SHA-256 differs"):
        adapter.prepare_release(cert)
    assert raw.read_bytes() == b"held"
    assert not (registry.atlas / "DATA_REGISTRY.jsonl").exists()
    cut.write_bytes(before)
    assert adapter.prepare_release(cert) == adapter.binding


def test_held_only_certification_can_commit_data(custody):
    adapter, registry, _ = custody
    adapter.start(START)
    data = data_row(adapter)
    artifacts = stage(adapter, data_map_rows=[data])
    path = registry.atlas / "DATA_REGISTRY.jsonl"
    with pytest.raises(gw.PublicationIncomplete):
        adapter.commit_data({"path": str(adapter.out / gw.CERTIFICATE), "bytes": 0, "sha256": "0" * 64})
    assert not path.exists()
    cert = adapter.certify(artifacts)
    adapter.commit_data(cert)
    adapter.commit_data(cert)
    events = registry.reg.rl.read_events(path)
    assert len(events) == 1 and events[0]["id"] == data["id"]
    assert adapter._state()[0]["status"] == "DONE_HELD"
    with pytest.raises(alisios_registry.RegistryError, match="certified inventory and D270 pins"):
        adapter.prepare_release(cert)


def test_missing_raw_and_rewritten_d270_refused_before_certification(custody):
    adapter, _, _ = custody
    adapter.start(START)
    raw = adapter.out / "wrfout" / "wrfout_d03"
    raw.parent.mkdir()
    evidence = release_evidence(adapter, raw, "a" * 64, 42)
    with pytest.raises(alisios_registry.RegistryError, match="full held RAW inventory"):
        adapter.stage_held(END, raw_release=evidence)
    assert adapter._state()[0]["status"] == "STARTED"
    raw.write_bytes(b"held")
    manifest = adapter.out / "D270/MANIFEST.json"
    evidence = release_evidence(adapter, raw, gw.pin_file(raw)["sha256"], raw.stat().st_size)
    valid = manifest.read_bytes()
    different_history = json.loads(valid)
    different_history["domains"]["d03"]["history_sha256"][raw.name] = "b" * 64
    altered = write(manifest, different_history)
    with pytest.raises(alisios_registry.RegistryError, match="differs from D270 input"):
        adapter.stage_held(END, raw_release=evidence | {"d270": altered})
    manifest.write_bytes(valid)
    artifacts = stage(adapter, raw_release=evidence)
    manifest.write_text("{}")
    for operation in (lambda: adapter.certify(artifacts), adapter.recover):
        with pytest.raises(gw.WindowError, match="pinned file changed"):
            operation()
    assert not (adapter.out / gw.CERTIFICATE).exists()


def test_bad_registry_start_and_data_do_not_progress(custody, capsys):
    adapter, registry, _ = custody
    with pytest.raises(alisios_registry.RegistryError, match="schema"):
        adapter.start(START | {"lead_h": 0})
    assert "lead_h muss 1..1104 sein" in capsys.readouterr().err
    assert registry._events() == []
    adapter.start(START)
    with pytest.raises(registry.reg.rl.RegistryError, match="id:"):
        adapter.stage_held(END, data_map_rows=[data_row(adapter) | {"id": "bad row"}])
    assert adapter._state()[0]["status"] == "STARTED"
    assert not adapter.commit_path.exists()


def test_smoke_data_store_cannot_alias_canonical(custody):
    adapter, registry, production = custody
    adapter.start(START)
    canonical = production / "DATA_REGISTRY.jsonl"
    canonical.write_text("immutable")
    os.link(canonical, registry.atlas / canonical.name)
    with pytest.raises(alisios_registry.RegistryError, match="private copies"):
        adapter.stage_held(END, data_map_rows=[data_row(adapter)])
    assert canonical.read_text() == "immutable"
    assert adapter._state()[0]["status"] == "STARTED"


def test_stale_effective_registry_blocks_certification(custody):
    adapter, registry, _ = custody
    adapter.start(START)
    artifacts = stage(adapter)
    registry.update({"run_id": adapter.run_id, "by": "review", "rc": 1, "status": "FAILED"},
                    authorization="private changed state")
    with pytest.raises(alisios_registry.RegistryError, match="stale registry"):
        adapter.certify(artifacts)
    assert not (adapter.out / gw.CERTIFICATE).exists()


def test_late_recovery_corrects_real_registry_once_and_retains_raw(custody, host):
    adapter, registry, _ = custody
    adapter.start(START)
    raw = adapter.out / "private-held-file"
    raw.write_bytes(b"held")
    stage(adapter)
    host("2026-11-24T01:30Z")
    first = adapter.recover()
    assert adapter.recover() == first
    assert json.loads((adapter.out / gw.LATE).read_bytes())["status"] == "LATE"
    assert [e["status"] for e in registry._events()[1:]] == ["DONE_HELD", "FAILED"]
    assert adapter._state()[0]["raw_deleted"] is False and raw.read_bytes() == b"held"


def test_recover_timely_prepared_registry(custody):
    adapter, _, _ = custody
    adapter.start(START)
    stage(adapter)
    assert adapter.recover()["path"] == str(adapter.out / gw.CERTIFICATE)


def test_reconstruct_commit_after_real_registry_end(custody, monkeypatch):
    adapter, registry, _ = custody
    adapter.start(START)

    def interrupted(*_args):
        raise OSError("interrupted before readback")

    with monkeypatch.context() as patch:
        patch.setattr(batch_custody, "write_once", interrupted)
        with pytest.raises(OSError, match="before readback"):
            adapter.stage_held(END)
    assert adapter._state()[0]["status"] == "DONE_HELD"
    assert not adapter.commit_path.exists()
    with pytest.raises(gw.PublicationIncomplete):
        adapter.recover()
    artifacts = stage(adapter)
    adapter.certify(artifacts)
    assert [event["event"] for event in registry._events()] == ["start", "end"]
