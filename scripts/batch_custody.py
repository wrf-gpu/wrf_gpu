"""ALISIOS registry and RAW custody adapter for a go_window admission.

Use under the campaign's exclusive lock. Stage DONE_HELD, then certify using
the exact REGISTRY_COMMIT pin. Use commit_data for held-only arms. For RAW
release, pass the post-check RAW_LIST and D270 manifest pins to stage_held.
After certification, prepare_release verifies the exports and commits any
planned DATA rows. The campaign still owns disposition and the durable
unlink journal. Pass its completed journal receipt to record_clean.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat

if __package__:
    from . import alisios_registry, go_window
    from .batch_supervisor import write_once
else:
    import alisios_registry
    import go_window
    from batch_supervisor import write_once


def _need(condition, reason):
    if not condition:
        raise alisios_registry.RegistryError(reason)


class Custody:
    def __init__(self, admission, *, lock, registry, by):
        record, self.out, _, _ = go_window._publication_context(admission)
        go_window._require_writer(lock, self.out)
        self.admission = admission
        self.binding = record["binding"]
        self.lock = lock
        self.registry = registry
        self.by = by
        digest = hashlib.sha256(json.dumps(self.binding, sort_keys=True).encode()).hexdigest()
        self.run_id = f"batch:{digest}"
        self.commit_path = self.out / go_window.ARTIFACTS["registry_readback"]

    @property
    def _registry_path(self):
        return self.registry.atlas / self.registry.reg.rl.WRF_REGISTRY_NAME

    @contextmanager
    def _registry_read(self):
        # ALISIOS writers take this same lock. Keep a staged readback valid
        # through certificate publication.
        with self.registry._environment():
            with self._registry_path.with_suffix(".jsonl.lock").open("a") as stream:
                fcntl.flock(stream, fcntl.LOCK_SH)
                yield

    def _state(self, events=None):
        events = self.registry._events() if events is None else events
        rows = [e for e in events if e.get("run_id") == self.run_id]
        state = self.registry.reg.rl.fold_wrf(rows).get(self.run_id)
        if state is not None:
            _need(state["kind"] == "run" and state["run_dir"] == str(self.out),
                  "registry run directory differs from the admission")
        return state, next((e for e in rows if e.get("event") == "end"), None)

    def start(self, metadata):
        """Use this run_id in the in-lock child environment."""
        _need(not ({"run_id", "run_dir", "by"} & metadata.keys()), "start overrides its admission binding")
        self.registry.start(dict(metadata, run_id=self.run_id, run_dir=str(self.out), by=self.by))
        return self.run_id

    def _data_plan(self, rows):
        _need(isinstance(rows, (tuple, list)) and all(
            isinstance(row, dict) and type(row.get("size_bytes")) is int for row in rows
        ), "DATA rows require explicit measured size_bytes")
        reg = self.registry.reg
        plan = reg.receipt_rows_to_events({"data_map_rows": list(rows)}, self.by,
                                          f"batch:{self.admission['sha256']}")
        _need(len({row["id"] for row in plan}) == len(plan), "duplicate DATA row ID")
        for row in plan:
            reg.rl.validate_data_event(dict(row, schema=reg.rl.DATA_SCHEMA, ts_utc=reg.rl.utc_now()))
        return plan

    def _data_matches(self, plan):
        rl = self.registry.reg.rl
        path = self.registry.atlas / rl.DATA_REGISTRY_NAME
        if self.registry.smoke:
            production = alisios_registry.PRODUCTION_ATLAS / path.name
            for local, live in ((path, production), (path.with_suffix(".jsonl.lock"),
                                                     production.with_suffix(".jsonl.lock"))):
                _need(not local.is_symlink() and not (local.exists() and live.exists() and local.samefile(live)),
                      "smoke DATA registry files must be private copies")
        attached = rl.fold_data(rl.read_events(path))
        missing = []
        for row in plan:
            current = attached.get(row["id"])
            if current is None:
                missing.append(row)
            else:
                _need(all(current.get(key) == val for key, val in row.items() if key != "event"),
                      f"stale or conflicting DATA row {row['id']}")
        return missing

    @staticmethod
    def _verify_cut(path, cut):
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(stream.fileno())
            _need(stat.S_ISREG(before.st_mode) and before.st_size == cut["bytes"],
                  f"D270 retained export changed before SHA-256 readback: {path.name}")
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
            after = path.lstat()
            _need(os.path.samestat(before, after) and before.st_ctime_ns == after.st_ctime_ns
                  and digest.hexdigest() == cut["sha256"], f"D270 retained export SHA-256 differs: {path.name}")

    def _release_evidence(self, pins, *, held=False, durable=False, verify_cuts=False):
        _need(isinstance(pins, dict) and set(pins) == {"inventory", "d270"},
              "RAW release requires certified inventory and D270 pins")
        for role, name in (("inventory", "RAW_LIST.json"), ("d270", "D270/MANIFEST.json")):
            _need(isinstance(pins[role], dict) and pins[role].get("path") == str(self.out / name),
                  f"wrong RAW release evidence path for {role}")
        inventory = go_window._object(go_window._pin(pins["inventory"]))
        d270 = go_window._object(go_window._pin(pins["d270"]))
        rows, domains = inventory.get("files"), d270.get("domains")
        _need(inventory.get("status") == "COMPLETE_HELD" and inventory.get("descendants_reaped") is True
              and isinstance(rows, list) and rows and d270.get("status") == "PASS"
              and isinstance(domains, dict) and domains, "RAW release requires complete, reaped RAW and D270 PASS")

        histories = {}
        for domain in domains.values():
            sources = domain.get("history_sha256") if isinstance(domain, dict) else None
            _need(isinstance(sources, dict) and sources and histories.keys().isdisjoint(sources),
                  "D270 history inventory is missing or ambiguous")
            histories.update(sources)
        cuts = d270.get("files")
        expected_cuts = {f"D270_{domain}.npz" for domain in domains} | {"STATIONS_JOINTK.csv"}
        _need(isinstance(cuts, dict) and cuts.keys() == expected_cuts,
              "D270 retained cuts and stations do not match the manifest domains")
        for name, cut in cuts.items():
            path = self.out / "D270" / name
            _need(path.parent == self.out / "D270" and path.is_file() and not path.is_symlink()
                  and isinstance(cut, dict) and go_window._sha(cut.get("sha256"))
                  and type(cut.get("bytes")) is int and cut["bytes"] == path.stat().st_size,
                  f"D270 retained export does not match the manifest: {name}")
            if verify_cuts:
                self._verify_cut(path, cut)
        raw = self.out / "wrfout"
        _need(raw.is_dir() and raw.resolve() == raw, "RAW directory identity is missing or redirected")
        authorized = {}
        for row in rows:
            name = row.get("path") if isinstance(row, dict) else None
            _need(isinstance(name, str), "RAW inventory path is missing")
            path = Path(name)
            _need(name == str(raw / path.name) and path.name not in authorized and row.get("regular") is True
                  and type(row.get("bytes")) is int and row["bytes"] >= 0 and go_window._sha(row.get("sha256"))
                  and histories.get(path.name) == row["sha256"], "RAW inventory row differs from D270 input")
            authorized[path.name] = {key: row[key] for key in ("path", "sha256", "bytes")}
        _need(authorized.keys() == histories.keys()
              and sum(row["bytes"] for row in authorized.values()) == inventory.get("bytes"),
              "RAW inventory count or bytes differ from the post-check")
        if held:
            # The post-check and approved unlinker verify native file digests.
            # Check held custody here without rereading the RAW payloads.
            _need({path.name for path in raw.iterdir()} == authorized.keys(), "certification requires the full held RAW inventory")
            for name, row in authorized.items():
                metadata = (raw / name).lstat()
                _need(stat.S_ISREG(metadata.st_mode) and metadata.st_nlink == 1 and metadata.st_size == row["bytes"],
                      f"held RAW differs from the certified inventory: {name}")
        if durable:
            # Preserve the metadata referenced by the certificate across a
            # crash. Campaign custody makes the retained export durable.
            for pin in pins.values():
                with Path(pin["path"]).open("rb") as stream:
                    os.fsync(stream.fileno())
            go_window._fsync_dir(self.out / "D270")
        return authorized

    @staticmethod
    def _release_note(pins):
        return f"RAW release plan {pins['inventory']['sha256']} {pins['d270']['sha256']}"

    def _authorized_inventory(self, row, *, held=False, durable=False, verify_cuts=False):
        pins = row.get("raw_release")
        inventory = self._release_evidence(pins, held=held, durable=durable, verify_cuts=verify_cuts)
        _need(row["registry_end"].get("notes", "").endswith(" | " + self._release_note(pins)),
              "registry terminal does not bind the certified RAW release plan")
        return inventory

    def stage_held(self, metadata, *, data_map_rows=(), raw_release=None):
        """Idempotently stage exact post-check metadata while leaving RAW held.

        metadata is ALISIOS end metadata, including explicit ended_utc and
        any extract paths with their existing readback SHAs. raw_release is
        the approved post-check's {inventory, d270} pins, when applicable.
        """
        _need(not ({"run_id", "by", "rc", "status", "raw_deleted"} & metadata.keys()),
              "terminal metadata overrides its admission or custody")
        reg = self.registry.reg
        reg.rl.parse_ts(metadata["ended_utc"])
        plan = self._data_plan(data_map_rows)
        fields = dict(metadata, run_id=self.run_id, by=self.by, rc=0, status="DONE_HELD", raw_deleted=False)
        note = f"Provisional GO readback: {self.admission['sha256']}"
        fields["notes"] = " | ".join(filter(None, (fields.get("notes"), note)))
        if raw_release is not None:
            self._release_evidence(raw_release, held=True)
            fields["notes"] += " | " + self._release_note(raw_release)
        alisios_registry.argv_for("end", fields)
        expected = {key: val for key, val in fields.items() if val is not None and key not in ("size", "extract")}
        expected["extracts"] = reg.parse_extracts(fields.get("extract"), hash_missing=False)
        _need(all(e.get("sha256") for e in expected["extracts"]), "extract readback requires pinned SHA-256")
        if fields.get("size") is not None:
            expected["size_bytes"] = reg.parse_size(fields["size"])
        with self.registry._environment():
            if plan:
                self._data_matches(plan)
            state, terminal = self._state()
            _need(state is not None, "registry has no start for this admission")
            if terminal is None:
                self.registry.end(fields)
            with self._registry_read():
                state, terminal = self._state()
                _need(terminal is not None and all(terminal.get(key) == val for key, val in expected.items()),
                      "registry terminal differs from the staged result")
                row = {"status": "PASS", "binding": self.binding, "admission": self.admission,
                       "registry_status": "DONE_HELD", "registry_end": terminal, "data_plan": plan}
                if raw_release is not None:
                    row["raw_release"] = raw_release
                self._check_held(state, terminal, row)
                try:
                    write_once(self.commit_path, row)
                except FileExistsError:
                    pin = go_window.pin_file(self.commit_path)
                    _need(go_window._object(go_window._pin(pin)) == row, "registry commit already has other evidence")
                return go_window.pin_file(self.commit_path)

    @staticmethod
    def _check_held(state, terminal, row):
        _need(state is not None and terminal == row["registry_end"] and state.get("status") == "DONE_HELD"
              and all(state.get(key) == terminal.get(key) for key in ("rc", "raw_deleted", "corpus", "extracts")),
              "stale registry commit or changed effective RAW custody")

    def _commit(self, pin):
        _need(pin["path"] == str(self.commit_path), "wrong registry commit path")
        row = go_window._object(go_window._pin(pin))
        _need(row.get("binding") == self.binding and row.get("admission") == self.admission
              and row.get("registry_status") == "DONE_HELD", "wrong registry commit binding")
        return row

    def certify(self, artifacts):
        _need(artifacts["admission"] == self.admission, "publication belongs to another admission")
        row = self._commit(artifacts["registry_readback"])
        if row.get("raw_release") is not None:
            uncertified = not (self.out / go_window.CERTIFICATE).exists()
            self._authorized_inventory(row, held=uncertified, durable=uncertified)
        with self._registry_read():
            self._check_held(*self._state(), row)
            return go_window.certify(artifacts, lock=self.lock)

    def _update(self, fields, check):
        # register's public update accepts any existing ID. Use its real
        # append transport with the admission-specific CAS under its flock.
        rl = self.registry.reg.rl
        event = dict(fields, event="update", schema=rl.WRF_SCHEMA, run_id=self.run_id,
                     by=self.by, ts_utc=rl.utc_now(), extracts=[])
        rl.validate_wrf_event(event)
        with self.registry._environment():
            rl._append(self._registry_path, event, lambda events: check(*self._state(events)))

    def recover(self):
        """Drive the original cutoff and canonical registry correction via go_window."""
        late = self.out / go_window.LATE
        with ExitStack() as reading:
            def status(binding):
                _need(binding == self.binding, "recovery belongs to another admission")
                if late.exists():
                    reading.close()  # release the read lock before a possible FAILED append
                    with self._registry_read():
                        state, _ = self._state()
                        return state["status"] if state else None
                reading.enter_context(self._registry_read())
                state, end = self._state()
                if state and state["status"] == "DONE_HELD" and self.commit_path.exists():
                    row = self._commit(go_window.pin_file(self.commit_path))
                    self._check_held(state, end, row)
                    if row.get("raw_release") is not None:
                        self._authorized_inventory(row, held=True, durable=True)
                elif state and state["status"] in go_window.REGISTRY_SUCCESS:
                    raise go_window.PublicationIncomplete("registry commit needs reconstruction from post-check evidence")
                return state["status"] if state else None

            def fail(binding):
                _need(binding == self.binding, "registry correction belongs to another admission")

                def check(state, end):
                    _need(state is not None and state.get("status") == "DONE_HELD"
                          and state.get("raw_deleted") is False and end is not None and end["status"] == "DONE_HELD",
                          "late registry success no longer matches held custody")

                self._update({"status": "FAILED", "rc": 124, "raw_deleted": False,
                              "notes": f"GO window closed before certification: {self.admission['sha256']}"}, check)

            return go_window.recover(self.admission, lock=self.lock, registry_status=status,
                                     append_registry_failed=fail)

    def _certified_commit(self, certificate):
        _need(certificate["path"] == str(self.out / go_window.CERTIFICATE), "wrong certificate path")
        go_window._require_writer(self.lock, self.out)
        # consumer_accept takes a shared campaign lock. This writer already
        # holds the exclusive lock used by the same verification routine.
        try:
            row = go_window._accept(certificate, self.out)
        except FileNotFoundError as exc:
            raise go_window.PublicationIncomplete("certificate or its bound publication is missing") from exc
        _need(row["admission"] == self.admission, "certificate belongs to another admission")
        return self._commit(row["artifacts"]["registry_readback"])

    def _commit_data(self, row):
        with self._registry_read():
            self._check_held(*self._state(), row)
            plan = row["data_plan"]
            if plan:
                rl = self.registry.reg.rl
                for entry in self._data_matches(plan):
                    try:
                        rl.append_data_event(entry, atlas=self.registry.atlas)
                    except rl.RegistryError:
                        if self._data_matches([entry]):
                            raise
                _need(not self._data_matches(plan), "DATA registry readback incomplete")

    def commit_data(self, certificate):
        """Publish planned DATA for the certified arm while RAW remains held."""
        self._commit_data(self._certified_commit(certificate))

    def prepare_release(self, certificate):
        """Verify retained export bytes and publish DATA before any RAW unlink."""
        row = self._certified_commit(certificate)
        self._authorized_inventory(row, verify_cuts=True)
        self._commit_data(row)
        return self.binding

    def _check_release_journal(self, proof, row):
        # The MYNN R13 journal records one durable intent and one completion
        # per file. Both records must match the attempt and exact inventory.
        inventory = self._authorized_inventory(row)
        pins = row["raw_release"]
        common = {"inventory_sha256": pins["inventory"]["sha256"], "d270_sha256": pins["d270"]["sha256"],
                  "go_sha256": self.binding["go_sha256"]}
        _need(proof["count"] == len(inventory) and all(proof.get(key) == common[key]
              for key in ("inventory_sha256", "d270_sha256")),
              "release receipt differs from the certified RAW inventory or D270 proof")
        data = go_window._pin(proof["journal"])
        _need(data.endswith(b"\n"), "RAW journal has an incomplete final record")
        journal = [go_window._object(line) for line in data.splitlines()]
        expected = [dict(inventory[name], **common, action=action) for name in sorted(inventory)
                    for action in ("intent", "released")]
        _need(len(journal) == len(expected), "RAW journal has an incomplete intent or wrong count")
        _need(journal == expected, "RAW journal differs from the certified file paths, hashes or sizes")
        byte_count = sum(file["bytes"] for file in inventory.values())
        _need(type(proof.get("bytes_released")) is int and byte_count == proof["bytes_released"]
              and not any((self.out / "wrfout").iterdir()),
              "RAW journal bytes or remaining RAW differ from the release receipt")

    def record_clean(self, certificate, release):
        """Record checked journal completion, idempotently after crash/retry."""
        row = self._certified_commit(certificate)
        proof = go_window._object(go_window._pin(release))
        _need(Path(release["path"]).parent == self.out and proof.get("status") == "PASS"
              and proof.get("binding") == self.binding and proof.get("admission") == self.admission
              and proof.get("certificate") == certificate and type(proof.get("count")) is int
              and proof["count"] > 0 and isinstance(proof.get("journal"), dict)
              and proof["journal"].get("path") == str(self.out / "RAW_RELEASE_JOURNAL.jsonl")
              and proof["journal"].get("sha256") == proof.get("journal_sha256"),
              "release receipt does not prove completion for this admission and certificate")
        self._check_release_journal(proof, row)
        note = f"RAW journal committed: {release['sha256']}"

        def check(state, terminal):
            self._check_held(state, terminal, row)

        with self.registry._environment():
            _need(not row["data_plan"] or not self._data_matches(row["data_plan"]), "DATA rows are incomplete")
            state, terminal = self._state()
            if state and state.get("status") == "DONE_CLEAN":
                _need(terminal == row["registry_end"] and state.get("raw_deleted") is True and state.get("notes") == note,
                      "RAW release already recorded with other evidence")
                return
            self._update({"status": "DONE_CLEAN", "raw_deleted": True, "notes": note}, check)
            state, _ = self._state()
            _need(state.get("status") == "DONE_CLEAN" and state.get("notes") == note,
                  "RAW release update did not read back")
