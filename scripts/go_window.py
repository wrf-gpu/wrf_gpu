"""Shared host-side admission and publication for flexible manager GO windows.

A package seals a JSON policy and this helper in PACKAGE.sha256. The policy
names the campaign, lane, campaign root, ordered arm caps (including teardown),
disk floors, reviewers, window policy and allowed predecessors. Manager GOs in
GO_LEDGER.jsonl select a window and a predecessor. Each replacement pins its
superseded GO and needs a new lease with full go-sha256 and package-seal-sha256
fields. Reservation publication rechecks the live ledger and exact lease.
Packages retain their source, resources-in-flight, suspend, reaping, science,
registry and RAW-custody checks.

Call admit before the wrapper and again with locked=True inside its inherited
lock. Use cutoff_boottime_ns in the arm supervisor. Under campaign_lock, persist
the locked admission with record_admission and commit the provisional registry
readback, receipt and optional time evidence. Each provisional JSON carries the
record's binding and status PASS. Pass their exact pins to certify. Publish the
returned certificate pin to consumers. Call recover under the same lock, with
the adapter for the exact attempt's canonical append-only registry.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, time as day_time, timedelta, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import time

VERSION = "wrf_gpu2.go_window.v1"
UNCERTAINTY_US = 2_000_000
SECOND_US = 1_000_000
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
CROSS = Path("<REVIEW_RECEIPT>")
GO_DIR = CROSS / "GO"
MAILBOX = Path("evidence-09dd18bdc928")
LEASE_DIR = Path("/tmp/wrf_gpu2_run_approvals")
GPU_LOCK = Path("/tmp/wrf_gpu2_gpu.lock")
GPU_HOLDER = GPU_LOCK.with_suffix(".lock.holder")
WRAPPER = Path("<USER_HOME>/src/wrf_gpu2/scripts/with_gpu_lock.sh")
DATA = Path("<DATA_ROOT>")
QUIET = Path("/tmp/wrf_gpu2_quiet")
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
NIGHTLY_STATUS = Path("<DATA_ROOT>/alisios/state/nightly_9nest")
WN3_SOURCE = Path("<DATA_ROOT>/alisios/data/wn3_earth_engine")
NIGHTLY_TERMINAL = {"DONE", "FAILED", "DEGRADED", "SKIPPED"}
REGISTRY_SUCCESS = {"DONE_CLEAN", "DONE_HELD"}
ARTIFACTS = {
    "registry_readback": "REGISTRY_COMMIT.json",
    "receipt": "RECEIPT.json",
    "time_evidence": "TIME_EVIDENCE.json",
}
ADMISSION = "GO_WINDOW_ADMISSION.json"
CERTIFICATE = "CERTIFIED_PASS.json"
LATE = "GO_WINDOW_LATE.json"


class WindowError(RuntimeError):
    """A STOP: authority, evidence or remaining window does not qualify."""

    disposition = "STOP"


class NightlyYield(WindowError):
    """YIELD_NIGHTLY at an arm boundary."""

    disposition = "YIELD_NIGHTLY"


class PublicationIncomplete(WindowError):
    """An unqualified attempt that recovery can revisit."""


class PublicationLate(WindowError):
    """An unqualified attempt with evidence that the deadline elapsed."""

    def __init__(self, observation):
        super().__init__("provisional publication missed the strict GO cutoff")
        self.observation = observation


def _need(condition, reason):
    if not condition:
        raise WindowError(reason)


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _id(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]*", value) is not None


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _utc(value):
    """UTC microseconds without float timestamps or implicit local time."""
    _need(isinstance(value, str) and re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,6})?)?(?:Z|\+00:00)", value
    ), "expected an explicit UTC timestamp")
    try:
        delta = datetime.fromisoformat(value.replace("Z", "+00:00")) - EPOCH
    except ValueError as error:
        raise WindowError("invalid UTC timestamp") from error
    return (delta.days * 86400 + delta.seconds) * SECOND_US + delta.microseconds


def _timestamp(micros):
    return (EPOCH + timedelta(microseconds=micros)).isoformat().replace("+00:00", "Z")


def _sample(*, after_utc=False):
    # Anchor admission on the earlier BOOTTIME and measure completion on the
    # later BOOTTIME so the sampling interval cannot extend the reservation.
    if after_utc:
        utc = time.time_ns() // 1000
        return time.clock_gettime_ns(time.CLOCK_BOOTTIME), utc
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME), time.time_ns() // 1000


def _canonical(path):
    _need(path.is_absolute() and path.resolve() == path, f"noncanonical path: {path}")
    return path


def _load(path):
    path = _canonical(Path(path))
    # D275/CPDEMO pin path, size and SHA. Hash the bytes we actually parse.
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        _need(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), f"not a regular file: {path}")
        data = stream.read()
    return {"path": str(path), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}, data


def _pin(pin):
    _need(isinstance(pin, dict) and set(pin) == {"path", "bytes", "sha256"}
          and isinstance(pin["path"], str) and _integer(pin["bytes"]) and _sha(pin["sha256"]),
          "expected a path/bytes/SHA-256 pin")
    ref, data = _load(pin["path"])
    _need(ref == pin, f"pinned file changed: {pin['path']}")
    return data


def _object(data):
    def unique(pairs):
        result = dict(pairs)
        _need(len(result) == len(pairs), "duplicate JSON field")
        return result

    try:
        value = json.loads(data, object_pairs_hook=unique)
    except (ValueError, UnicodeError) as error:
        raise WindowError("invalid JSON authority or evidence") from error
    _need(isinstance(value, dict), "expected a JSON object")
    return value


def _policy(pin, seal):
    policy = _object(_pin(pin))
    path = Path(pin["path"])
    inventory, text = _load(path.with_name("PACKAGE.sha256"))
    _need(inventory["sha256"] == seal, "GO did not bind the package inventory")
    entries = {}
    for line in text.decode().splitlines():
        digest, sep, name = line.partition("  ")
        member = Path(name)
        _need(sep and _sha(digest) and member.parts and not member.is_absolute()
              and str(member) == name and ".." not in member.parts and name not in entries,
              "invalid sealed package member")
        entries[name] = digest
    member = policy.get("helper_path", "go_window.py")
    helper = Path(__file__).resolve()
    _need(member in entries and
          entries[member] == pin_file(path.parent / member)["sha256"] == pin_file(helper)["sha256"] and
          entries.get(path.name) == pin["sha256"] and policy.get("helper_version") == VERSION,
          "policy and running helper must be in the same reviewed package")
    _need(_id(policy.get("campaign")) and _id(policy.get("lane")), "invalid sealed campaign or lane")
    arms = policy["arms"]
    caps = policy["arm_caps_s"]
    _need(isinstance(arms, list) and arms and all(_id(arm) for arm in arms)
          and isinstance(caps, dict) and len(arms) == len(caps) and set(arms) == set(caps)
          and all(_integer(cap, 1) for cap in caps.values()), "invalid sealed arm order or cap")
    _canonical(Path(policy["campaign_root"]))
    return policy


def _window(doc, policy):
    bounds = policy["window_policy"]
    earliest, latest = map(_utc, (bounds["earliest_utc"], bounds["latest_utc"]))
    nominal_begin, nominal_end = map(_utc, bounds["nominal_window_utc"])
    begin, end = map(_utc, doc["window_utc"])
    _need(all(_integer(bounds[key]) for key in ("max_duration_s", "max_pull_forward_s", "max_defer_s"))
          and type(bounds["clock_uncertainty_us"]) is int
          and bounds["clock_uncertainty_us"] == UNCERTAINTY_US, "invalid sealed window bounds")
    _need(earliest <= begin < end <= latest and earliest <= nominal_begin < nominal_end <= latest
          and end - begin <= bounds["max_duration_s"] * SECOND_US, "outside sealed UTC window bounds")
    for shift in (begin - nominal_begin, end - nominal_end):
        _need(-bounds["max_pull_forward_s"] * SECOND_US <= shift <= bounds["max_defer_s"] * SECOND_US,
              "outside sealed pull-forward/defer limits")
    return begin, end


def _go(pin):
    _need(isinstance(pin, dict) and isinstance(pin.get("path"), str), "missing manager GO pin")
    path = Path(pin["path"])
    _need(path.parent == GO_DIR, "GO must be in the canonical manager directory")
    try:
        doc = _object(_pin(pin))
    except FileNotFoundError as error:
        raise WindowError("manager GO file is missing") from error
    _need(doc.get("schema") == "alisios.manager.go.v1" and doc.get("decision") == "GO"
          and doc.get("approved_by") == "release_operator" and doc.get("executor") == "wrf_gpu2"
          and _sha(doc.get("package_seal_sha256")), "invalid manager GO authority")
    return doc


def _ledger(go, doc, *, current):
    # WSTART resume's canonical GO_LEDGER join. Use the ledger as the
    # publication boundary for replacements, including stale-lease refusals.
    prefix = f"MANAGER_GO_{doc['campaign']}_"
    path = Path(go["path"])
    _need(path.name.startswith(prefix) and path.suffix == ".json", "wrong GO campaign filename")
    entries = {}
    revocation_prefixes = ("MANAGER_REVOKE_", "MANAGER_GO_REVOKE_")
    prefix_bytes = prefix.encode()
    revocation_bytes = tuple(p.encode() for p in revocation_prefixes) if current else ()
    _, ledger = _load(GO_DIR / "GO_LEDGER.jsonl")
    for line in ledger.splitlines():
        if prefix_bytes not in line and not any(p in line for p in revocation_bytes):
            continue
        row = _object(line)
        if row.get("issuer") != "release_operator" or not isinstance(row.get("go_file"), str):
            continue
        candidate = Path(row["go_file"])
        if candidate.parent != GO_DIR or candidate.suffix != ".json":
            continue
        if current and candidate.name.startswith(revocation_prefixes):
            _check_revocation(go, candidate, row.get("sha256"))
            continue
        if not candidate.name.startswith(prefix):
            continue
        _need(_sha(row.get("sha256")), "invalid manager ledger digest")
        _need(candidate not in entries or entries[candidate] == row["sha256"], "GO ledger rewrote an issued path")
        entries[candidate] = row["sha256"]
    _need(entries.get(path) == go["sha256"], "GO missing from the manager ledger")
    head = None
    for candidate, digest in entries.items():
        ref, data = _load(candidate)
        _need(ref["sha256"] == digest, "registered manager GO changed")
        other = _object(data)
        if (other.get("campaign"), other.get("package_seal_sha256")) != (
            doc["campaign"], doc["package_seal_sha256"]
        ):
            continue
        _need(other.get("approved_by") == "release_operator" and other.get("decision") == "GO"
              and other.get("supersedes") == head
              and all(other.get(key) == doc[key] for key in ("critic", "arms", "arm_caps_s", "budget_gpu_s")),
              "replacement GO differs from its registered reviewed scope")
        head = ref
        if not current and head == go:
            return
    _need(head == go, "GO was superseded")


def _check_revocation(go, path, digest):
    ref, data = _load(path)
    _need(ref["sha256"] == digest, "registered manager revocation changed")
    doc = _object(data)
    schema = doc.get("schema")
    revoked = {"REVOKE", "REVOKED"}
    _need(doc.get("approved_by") == "release_operator" and (
        schema == "alisios.manager.go_revocation.v1"
        or schema == "alisios.manager.go.v1" and (doc.get("decision") in revoked or doc.get("status") in revoked)
    ), "invalid manager revocation authority")
    targets = doc.get("revokes")
    if isinstance(targets, dict):
        targets = [targets]
    _need(isinstance(targets, list), "invalid manager revocation targets")
    for target in targets:
        if isinstance(target, dict) and target.get("path") == go["path"] and target.get("sha256") == go["sha256"]:
            raise WindowError("GO was revoked")


def _authority(go, seal_policy, *, current):
    doc = _go(go)
    policy = _policy(seal_policy, doc["package_seal_sha256"])
    _need(doc.get("campaign") == policy["campaign"] and doc.get("arms") == policy["arms"]
          and doc.get("arm_caps_s") == policy["arm_caps_s"]
          and doc.get("budget_gpu_s") == sum(policy["arm_caps_s"].values()), "GO changed the sealed arm scope")
    _ledger(go, doc, current=current)
    critic = _object(_pin(doc["critic"]))
    _need(critic.get("verdict") == "PASS" and critic.get("reviewer") in policy["reviewers"]
          and critic.get("package_seal_sha256") == doc["package_seal_sha256"], "missing scoped critic PASS")
    floors = policy["floors_B"]
    for key in ("data", "root"):
        floor = floors[key]
        asked = doc[f"{key}_floor_B"]
        _need(_integer(floor) and _integer(asked, floor), f"GO lowers sealed {key.upper()} floor")
    begin, end = _window(doc, policy)
    _need(end - begin >= doc["budget_gpu_s"] * SECOND_US, "sealed campaign budget cannot fit the GO window")
    return doc, policy, begin, end


def _lease(go, doc, lane, end):
    try:
        ref, text = _load(LEASE_DIR / f"{lane}.lease")
    except FileNotFoundError as error:
        raise WindowError("live manager lease is missing") from error
    pairs = [line.split(": ", 1) for line in text.decode().splitlines() if ": " in line]
    fields = dict(pairs)
    _need(len(fields) == len(pairs) and fields.get("label") == fields.get("lane") == lane
          and fields.get("approved-by", "").startswith("manager ")
          and fields.get("go-sha256") == go["sha256"]
          and fields.get("package-seal-sha256") == doc["package_seal_sha256"]
          and _utc(fields.get("expires-utc")) >= end, "lease does not cover the exact GO and window")
    return ref


def _mailbox(entry, terminal, pin, begin):
    pattern = entry["mailbox_regex"]
    _need(pattern.startswith("^") and pattern.endswith("$"), "predecessor MAILBOX regex must be anchored")
    regex = re.compile(pattern)
    expected = {"verdict": terminal["verdict"], "go_prefix": terminal["go_sha256"][:8],
                "path": pin["path"], "sha256": pin["sha256"]}
    _need(set(regex.groupindex) == expected.keys(), "wrong predecessor MAILBOX captures")
    written = _utc(terminal["utc"])
    # D275 R6's terminal-to-MAILBOX publication join, with sealed marker shape.
    with _canonical(MAILBOX).open() as stream:
        for line in stream:
            stamp, _, message = line.rstrip("\n").partition(" ")
            match = regex.fullmatch(message)
            if match and match.groupdict() == expected and written <= _utc(stamp) <= begin:
                return stamp
    raise WindowError("predecessor publication missing before GO start")


def _predecessor(doc, entries, begin):
    ids = [entry["id"] for entry in entries]
    chosen = doc.get("predecessor_id")
    _need(len(ids) == len(set(ids)) and chosen in ids, "unsealed or ambiguous predecessor")
    entry = entries[ids.index(chosen)]
    terminal_pin = doc.get("predecessor_terminal")
    cert_pin = doc.get("predecessor_certificate")
    if chosen == "GPU_FREE":
        _need(entry == {"id": "GPU_FREE"} and terminal_pin is None and cert_pin is None,
              "GPU_FREE has no predecessor terminal")
        return {"id": chosen}
    terminal = _object(_pin(terminal_pin))
    _need(_id(terminal.get("attempt")) and _sha(terminal.get("go_sha256"))
          and terminal_pin["path"] == entry["terminal_path"].replace("{attempt}", terminal["attempt"])
          and terminal.get("schema") == entry["terminal_schema"] and terminal.get("producer") == entry["producer"]
          and terminal.get("seal") in entry["package_seals"] and terminal.get("verdict") in entry["verdicts"]
          and terminal["verdict"] in {"PASS", "STOP", "HOLD"}, "wrong predecessor terminal identity")
    published = _mailbox(entry, terminal, terminal_pin, begin)
    if terminal["verdict"] == "PASS":
        cert = consumer_accept(cert_pin)
        _need(all(cert["binding"][key] == terminal[field] for key, field in
                  (("go_sha256", "go_sha256"), ("package_seal_sha256", "seal"), ("attempt", "attempt")))
              and cert["artifacts"]["receipt"] == terminal.get("receipt")
              and _utc(cert["observed_utc"]) <= _utc(terminal["utc"]), "predecessor certificate belongs to another publication")
    else:
        _need(cert_pin is None, "STOP/HOLD cannot carry a PASS certificate")
    return {"id": chosen, "terminal": terminal_pin, "certificate": cert_pin, "mailbox_utc": published}


def _nightly_inactive():
    # WSTART resume R3 verifies the loaded systemd unit with a bounded query.
    runtime = f"/run/user/{os.getuid()}"
    env = {"LC_ALL": "C", "XDG_RUNTIME_DIR": runtime, "DBUS_SESSION_BUS_ADDRESS": f"unix:path={runtime}/bus"}
    try:
        out = subprocess.check_output(
            ["/usr/bin/systemctl", "--user", "show", "alisios-nightly-9nest.service", "-p", "LoadState", "-p", "ActiveState"],
            env=env, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise NightlyYield("Nightly service status unavailable") from error
    fields = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    return fields.get("LoadState") == "loaded" and fields.get("ActiveState") == "inactive"


def _night_status(path, field):
    try:
        value = _object(_load(path)[1]).get(field)
        if isinstance(value, str):
            return value
    except FileNotFoundError:
        return None
    except (OSError, WindowError) as error:
        raise NightlyYield(f"Nightly status unavailable: {path}") from error
    raise NightlyYield(f"Nightly status has no {field}: {path}")


def _nightly(now, arm_s):
    # The previous 12Z issue remains relevant through midnight. Check today's
    # source as well in case it appears before the nominal issue time.
    start = EPOCH + timedelta(microseconds=now - UNCERTAINTY_US)
    finish = EPOCH + timedelta(microseconds=now + UNCERTAINTY_US, seconds=arm_s)
    today = start.date()
    dates = (today - timedelta(days=1), today) if start.hour < 12 else (today,)
    for date in dates:
        issue = date.strftime("%Y%m%d_12z")
        source = WN3_SOURCE / issue / "manifest.json"
        status = NIGHTLY_STATUS / issue / "STATUS.json"
        if _night_status(source, "status") == "SUCCEEDED" and _night_status(status, "verdict") not in NIGHTLY_TERMINAL:
            raise NightlyYield(f"Nightly is due for {issue}")
    day = today
    while day <= finish.date():
        begin = datetime.combine(day, day_time(19, 40), timezone.utc)
        end = datetime.combine(day, day_time(22), timezone.utc)
        if start < end and finish > begin:
            exception = CROSS / f"OWNER_RUN_THROUGH_{day:%Y%m%d}.md"
            if not exception.is_file() or exception.resolve() != exception or not exception.stat().st_size:
                raise NightlyYield(f"arm overlaps Nightly block on {day:%Y-%m-%d}")
        day += timedelta(days=1)


def _lock_pattern(meta, mode="WRITE"):
    device_inode = f"{os.major(meta.st_dev):x}:{os.minor(meta.st_dev):x}:{meta.st_ino}"
    major, minor, inode = device_inode.split(":")
    return rf"\bFLOCK\s+ADVISORY\s+{mode}\s+(\d+)\s+0*{major}:0*{minor}:{inode}\s+0 EOF\b"


def _fd_owner(pid, fd, meta):
    proc = Path("/proc") / str(pid)
    _need(os.path.samestat((proc / f"fd/{fd}").stat(), meta), "lock descriptor inode differs")
    match = re.search(_lock_pattern(meta), (proc / f"fdinfo/{fd}").read_text())
    _need(match is not None, "descriptor has no exclusive kernel flock")
    return match[1]


def _gpu_check(lane, locked, *, gpu_free):
    if not locked:
        if gpu_free and GPU_LOCK.exists():
            # A preflight observation only. In-lock admission always rechecks.
            pattern = _lock_pattern(GPU_LOCK.stat(), "(?:READ|WRITE)")
            _need(re.search(pattern, Path("/proc/locks").read_text()) is None,
                  "GPU_FREE is waiting for the official lock")
        return
    expected = {"HELD": "1", "FD": "9", "FILE": str(GPU_LOCK), "HOLDER_FILE": str(GPU_HOLDER), "LABEL": lane}
    _need(all(os.environ.get("GPUWRF_GPU_LOCK_" + key) == value for key, value in expected.items()),
          "official GPU lock environment differs")
    token = os.environ.get("GPUWRF_GPU_LOCK_TOKEN", "")
    match = re.fullmatch(r"gpuwrf-lock-(\d+)-\d+-\d+", token)
    _need(match is not None, "official lock token differs")
    holder = int(match[1])
    record = GPU_HOLDER.read_text()
    _need(re.fullmatch(rf"holder={re.escape(lane)} pid={holder} since=\S+ token={re.escape(token)} cmd=.+\n", record),
          "official lock holder differs")
    pid = os.getppid()
    while pid > 1 and pid != holder:
        pid = int((Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[1])
    _need(pid == holder, "official GPU lock holder is not a live ancestor")
    proc = Path("/proc") / str(holder)
    argv = (proc / "cmdline").read_bytes().split(b"\0")
    _need((proc / "exe").samefile("/usr/bin/bash") and len(argv) >= 2, "wrong official GPU wrapper")
    wrapper = Path(os.fsdecode(argv[1]))
    actual = wrapper if wrapper.is_absolute() else (proc / "cwd").resolve() / wrapper
    _need(pin_file(actual.resolve())["sha256"] == pin_file(WRAPPER)["sha256"], "wrong official GPU wrapper bytes")
    meta = _canonical(GPU_LOCK).stat()
    _need(_fd_owner("self", 9, meta) == _fd_owner(holder, 9, meta), "inherited descriptor lost the official GPU flock")


def _binding(go, doc, attempt, arm):
    return {"go_sha256": go["sha256"], "package_seal_sha256": doc["package_seal_sha256"],
            "attempt": attempt, "arm": arm}


def _attempt_dir(policy, attempt, arm):
    return _canonical(Path(policy["campaign_root"]) / attempt / arm)


def admit(go, seal_policy, predecessors, *, attempt, arm, locked=False):
    """Revalidate authority at each arm boundary and return a reservation."""
    doc, policy, begin, end = _authority(go, seal_policy, current=True)
    _need(_id(attempt) and arm in policy["arms"], "unknown arm or attempt")
    _need(predecessors == policy["allowed_predecessors"], "predecessors differ from the seal")
    predecessor = _predecessor(doc, predecessors, begin)
    lease = _lease(go, doc, policy["lane"], end)
    boot_id = BOOT_ID.read_text().strip()
    _need(not QUIET.exists(), "QUIET")
    _need(shutil.disk_usage(DATA).free >= doc["data_floor_B"]
          and shutil.disk_usage("/").free >= doc["root_floor_B"], "DATA/ROOT admission floor")
    if not _nightly_inactive():
        raise NightlyYield("Nightly service is active or unverified")
    _gpu_check(policy["lane"], locked, gpu_free=predecessor["id"] == "GPU_FREE")
    caps = policy["arm_caps_s"]
    remaining = sum(caps[name] for name in policy["arms"][policy["arms"].index(arm):])
    boot, now = _sample()
    _nightly(now, caps[arm])
    _need(begin <= now - UNCERTAINTY_US and now + UNCERTAINTY_US < end
          and now + UNCERTAINTY_US + remaining * SECOND_US <= end,
          "outside GO window or insufficient time for the remaining reservation")
    window_cutoff = boot + (end - now - UNCERTAINTY_US) * 1000
    return {"schema": VERSION, "binding": _binding(go, doc, attempt, arm), "go": go, "seal_policy": seal_policy,
            "lease": lease, "predecessor": predecessor, "gpu_locked": locked, "boot_id": boot_id,
            "window_utc": doc["window_utc"], "uncertainty_us": UNCERTAINTY_US, "admitted_utc": _timestamp(now),
            "admitted_boottime_ns": boot, "remaining_s": remaining, "arm_cap_s": caps[arm],
            "cutoff_boottime_ns": min(window_cutoff, boot + caps[arm] * 10**9),
            "attempt_dir": str(_attempt_dir(policy, attempt, arm))}


@dataclass(frozen=True)
class CampaignLock:
    root: Path
    fd: int


@contextmanager
def campaign_lock(root, *, shared=False):
    """Take the package's nonblocking .campaign.lock on its existing root."""
    root = _canonical(Path(root))
    flags = os.O_RDONLY if shared else os.O_WRONLY | os.O_CREAT
    fd = os.open(root / ".campaign.lock", flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o644)
    try:
        _need(stat.S_ISREG(os.fstat(fd).st_mode), "invalid campaign lock")
        try:
            fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise PublicationIncomplete("campaign lock is busy") from error
        yield CampaignLock(root, fd)
    finally:
        os.close(fd)


def _require_writer(lock, out):
    _need(out.parents[1] == lock.root, "wrong campaign lock for attempt")
    _fd_owner("self", lock.fd, (lock.root / ".campaign.lock").stat())


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_record(path, value, *, before_link=None):
    # CPDEMO's immutable link publication, with a retryable staging name.
    # Campaign lock serializes recovery with any live writer to this attempt.
    temporary = path.with_name(f".{path.name}.pending")
    temporary.unlink(missing_ok=True)
    try:
        with temporary.open("x") as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fchmod(stream.fileno(), 0o444)
            os.fsync(stream.fileno())
        if before_link is not None:
            before_link()
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    _fsync_dir(path.parent)
    return _load(path)[0]


def pin_file(path):
    """Return the exact path/bytes/SHA pin accepted by the helper."""
    return _load(path)[0]


def _checked_admission(record, *, current):
    doc, policy, begin, end = _authority(record["go"], record["seal_policy"], current=current)
    binding = record["binding"]
    attempt, arm = binding["attempt"], binding["arm"]
    _need(_id(attempt) and arm in policy["arms"], "invalid admitted attempt or arm")
    out = _attempt_dir(policy, attempt, arm)
    now = _utc(record["admitted_utc"])
    boot = record["admitted_boottime_ns"]
    caps = policy["arm_caps_s"]
    cap = caps[arm]
    remaining = sum(caps[name] for name in policy["arms"][policy["arms"].index(arm):])
    _need(record["schema"] == VERSION and record["gpu_locked"] is True and _integer(boot)
          and isinstance(record.get("boot_id"), str) and record["boot_id"]
          and binding == _binding(record["go"], doc, attempt, arm) and record["attempt_dir"] == str(out)
          and record["window_utc"] == doc["window_utc"] and record["uncertainty_us"] == UNCERTAINTY_US
          and record["predecessor"]["id"] == doc["predecessor_id"]
          and record["remaining_s"] == remaining and record["arm_cap_s"] == cap
          and begin <= now - UNCERTAINTY_US and now + UNCERTAINTY_US < end
          and now + UNCERTAINTY_US + remaining * SECOND_US <= end
          and record["cutoff_boottime_ns"] == boot + min((end - now - UNCERTAINTY_US) * 1000, cap * 10**9),
          "admission record does not bind the original reservation")
    return out, end, policy, doc


def record_admission(admission, lock):
    """Persist the in-lock reservation before launching the arm."""
    out = _canonical(Path(admission["attempt_dir"]))
    _require_writer(lock, out)

    def check_live_authority():
        _, end, policy, doc = _checked_admission(admission, current=True)
        _gpu_check(policy["lane"], True, gpu_free=False)
        _need(_lease(admission["go"], doc, policy["lane"], end) == admission["lease"],
              "live lease differs from admitted lease pin")
        observation = _clock_evidence()
        _need(observation["observed_boottime_ns"] < admission["cutoff_boottime_ns"]
              and _publication_timing(admission, observation, end) == "TIMELY",
              "admission clock discontinuity or UTC/BOOTTIME cutoff expired")

    _fsync_dir(out.parent)
    _fsync_dir(lock.root)
    return _atomic_record(out / ADMISSION, admission, before_link=check_live_authority)


def _publication_context(admission_pin):
    record = _object(_pin(admission_pin))
    out, end, policy, _ = _checked_admission(record, current=False)
    _need(admission_pin["path"] == str(out / ADMISSION), "wrong admission path")
    time_evidence = policy.get("time_evidence_required", False)
    _need(type(time_evidence) is bool, "invalid sealed time evidence policy")
    roles = ARTIFACTS if time_evidence else {key: ARTIFACTS[key] for key in ("registry_readback", "receipt")}
    return record, out, end, roles


def _artifacts(pins, admission, record, out, roles, *, sync=False):
    _need(isinstance(pins, dict) and pins.keys() == roles.keys(), "incomplete publication artifacts")
    for role, name in roles.items():
        pin = pins[role]
        _need(isinstance(pin, dict) and pin.get("path") == str(out / name), f"wrong {role} artifact path")
        row = _object(_pin(pin))
        _need(row.get("binding") == record["binding"] and row.get("admission") == admission
              and row.get("status") == "PASS", f"{role} belongs to another admission or did not pass")
        if role == "registry_readback":
            _need(row.get("registry_status") in REGISTRY_SUCCESS, "registry readback has no effective success")
        elif role == "receipt":
            _need(row.get("registry_readback") == pins["registry_readback"], "receipt binds a different registry readback")
        if sync:
            with Path(pin["path"]).open("rb") as stream:
                os.fsync(stream.fileno())
    if sync:
        _fsync_dir(out)


def _clock_evidence():
    boot_id = BOOT_ID.read_text().strip()
    boot, now = _sample(after_utc=True)
    return {"observed_utc": _timestamp(now), "observed_boottime_ns": boot, "observed_boot_id": boot_id}


def _publication_timing(record, observation, end):
    utc = _utc(observation.get("observed_utc"))
    boot_ns = observation.get("observed_boottime_ns")
    boot_id = observation.get("observed_boot_id")
    _need(_integer(boot_ns) and isinstance(boot_id, str) and boot_id, "missing publication clock pair")
    utc_late = utc + UNCERTAINTY_US >= end
    if boot_id != record["boot_id"]:
        # Recovery after reboot can retire an expired attempt. It cannot
        # certify across incomparable BOOTTIME epochs.
        return "LATE" if utc_late else "DISCONTINUITY"
    admitted_utc = _utc(record["admitted_utc"])
    elapsed_ns = boot_ns - record["admitted_boottime_ns"]
    projected_end_ns = (end - admitted_utc - UNCERTAINTY_US) * 1000
    if elapsed_ns >= projected_end_ns:
        return "LATE"
    utc_delta_ns = (utc - admitted_utc) * 1000
    if min(elapsed_ns, utc_delta_ns) < 0 or abs(utc_delta_ns - elapsed_ns) > UNCERTAINTY_US * 1000:
        return "DISCONTINUITY"
    return "LATE" if utc_late else "TIMELY"


def _accept(cert, out):
    _need(not (out / LATE).exists(), "attempt already marked LATE")
    row = _object(_pin(cert))
    admission = row["admission"]
    record, expected, end, roles = _publication_context(admission)
    _need(expected == out and row["schema"] == VERSION and row["status"] == "CERTIFIED_PASS"
          and row["binding"] == record["binding"] and row["window_utc"] == record["window_utc"]
          and row["uncertainty_us"] == UNCERTAINTY_US, "certificate binding differs")
    _need(_publication_timing(record, row, end) == "TIMELY", "certificate clock discontinuity or strict GO cutoff")
    _artifacts(row["artifacts"], admission, record, out, roles)
    return row


def consumer_accept(cert):
    """Verify a certificate pin against the original authority and artifacts."""
    _need(isinstance(cert, dict) and isinstance(cert.get("path"), str), "missing CERTIFIED_PASS pin")
    path = _canonical(Path(cert["path"]))
    _need(path.name == CERTIFICATE and len(path.parents) >= 4, "wrong certificate path")
    out = path.parent
    try:
        with campaign_lock(out.parents[1], shared=True):
            row = _accept(cert, out)
            _fsync_dir(out)
            return row
    except FileNotFoundError as error:
        raise PublicationIncomplete("certificate or its bound publication is missing") from error


def _certify(admission, pins, record, out, end, roles):
    path = out / CERTIFICATE
    _need(not (out / LATE).exists(), "attempt already marked LATE")
    if path.exists():
        existing = pin_file(path)
        row = _accept(existing, out)
        _need(row["admission"] == admission and row["artifacts"] == pins, "attempt already certified with other evidence")
        _fsync_dir(out)
        return existing
    _artifacts(pins, admission, record, out, roles, sync=True)

    def check_time():
        observation = _clock_evidence()
        timing = _publication_timing(record, observation, end)
        if timing == "LATE":
            raise PublicationLate(observation)
        _need(timing == "TIMELY", "publication clock discontinuity exceeds admitted clock bounds")
        return observation

    observation = check_time()
    # The staged JSON carries this observation. Recheck after its own fsync
    # so the evidence cannot outlive the window before the atomic link.
    return _atomic_record(path, {"schema": VERSION, "status": "CERTIFIED_PASS", "binding": record["binding"],
                                 "admission": admission, "window_utc": record["window_utc"],
                                 "uncertainty_us": UNCERTAINTY_US, "artifacts": pins, **observation},
                          before_link=check_time)


def certify(publication_artifacts, *, lock):
    """Publish and return the pin of the only qualified PASS for this attempt.

    publication_artifacts contains admission, registry_readback, receipt and
    time_evidence if the seal requires it. The certificate records a post-fsync
    UTC and BOOTTIME pair on the admitted boot. Use recover to mark LATE and
    correct the canonical registry after the original cutoff.
    """
    admission = publication_artifacts["admission"]
    record, out, end, roles = _publication_context(admission)
    _require_writer(lock, out)
    pins = {key: value for key, value in publication_artifacts.items() if key != "admission"}
    return _certify(admission, pins, record, out, end, roles)


def recover(admission, *, lock, registry_status, append_registry_failed):
    """Recover the original certification or return its immutable LATE pin.

    The registry callbacks receive the exact admission binding. Read current
    effective status from the canonical registry and append a FAILED update
    for that attempt if needed. Both callbacks run under the campaign lock.
    The package must preserve its RAW custody during this operation.
    """
    record, out, end, roles = _publication_context(admission)
    _require_writer(lock, out)
    cert = out / CERTIFICATE
    pending = out / f".{CERTIFICATE}.pending"
    if cert.exists():
        pin = pin_file(cert)
        _accept(pin, out)
        pending.unlink(missing_ok=True)
        _fsync_dir(out)
        return pin

    late = out / LATE
    binding = record["binding"]
    if not late.exists():
        observation = _clock_evidence()
        timing = _publication_timing(record, observation, end)
        _need(timing != "DISCONTINUITY", "recovery clock discontinuity exceeds admitted clock bounds")
        if timing == "TIMELY":
            if not all((out / name).is_file() for name in roles.values()) or registry_status(binding) not in REGISTRY_SUCCESS:
                raise PublicationIncomplete("provisional publication is incomplete")
            pins = {role: pin_file(out / name) for role, name in roles.items()}
            try:
                return _certify(admission, pins, record, out, end, roles)
            except PublicationLate as error:
                observation = error.observation
        pin = _atomic_record(late, {"schema": VERSION, "status": "LATE", "binding": binding,
                                   "admission": admission, **observation})
    else:
        pin, data = _load(late)
        marker = _object(data)
        _need(marker["schema"] == VERSION and marker["status"] == "LATE" and marker["binding"] == binding
              and marker["admission"] == admission and _publication_timing(record, marker, end) == "LATE",
              "LATE marker differs from the original reservation")
        _fsync_dir(out)
    pending.unlink(missing_ok=True)
    if registry_status(binding) in REGISTRY_SUCCESS:
        append_registry_failed(binding)
        _need(registry_status(binding) == "FAILED", "canonical registry correction did not commit")
    return pin
