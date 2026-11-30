"""CPU-side warm gate for the Cloud and K1 native campaign evidence formats.

inventory RUN captures the main HLO pins, init calls and persistent helper
variants from a completed private cold run. seed REFERENCE DEST stages its
autotune decisions into a new private directory before JAX starts. main REFERENCE PRESTEP_E41_INPUT
checks actual main loads before stepping. check REFERENCE RUN reconciles the
native compile ledger with the E41 scan of each returned helper. Supplying a
fresh SCAN_DIR repeats disassembly for an independent CPU rehearsal.
All commands emit JSON and return nonzero on refusal. The inputs are read-only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

import wave_cubin_gate as e41

SHA = re.compile("[0-9a-f]{64}")
JIT = re.compile(r"(.+)-([0-9a-f]{64})-cache")
STEP_MODULES = {"jit__advance_chunk_fori", "jit_fused_jit"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def ref(path):
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}


def write(path, doc):
    with path.open("x") as f:
        json.dump(doc, f, sort_keys=True, allow_nan=False)
    return ref(path)


def pinned(ref, expected=None):
    path = Path(ref["path"])
    require(expected is None or path == expected, f"wrong artifact path: {path}")
    require(path.stat().st_size == ref["bytes"] and digest(path) == ref["sha256"],
            f"artifact hash or length differs: {path}")
    return path


def completed(run, *, donor):
    """Bind the donor through final admission. A post gate precedes that admission."""
    if (run / "MODEL_RESULT.json").is_file():
        model_path = run / "MODEL_RESULT.json"
        if donor:
            final = read(run / "POST_PASS.json")
            scope = read(run / "SCOPE.json")
            require(final["status"] == "PASS" and scope["cold"] is True
                    and scope["cache"] == str(run / "jax") and scope["run_id"] == final["run_id"],
                    "expected a completed private cold donor")
            pinned(final["model_result"], model_path)
        model = read(model_path)
        proof_path = pinned(model["native"])
        cache = run / "jax"
    else:
        model_path, history_path = run / "NATIVE_EXECUTION.json", run / "HISTORY_MANIFEST.json"
        if donor:
            final = read(run / "CERTIFIED_PASS.json")
            receipt = read(pinned(final["artifacts"]["receipt"], run / "RECEIPT.json"))
            require(final["status"] == "CERTIFIED_PASS" and receipt["status"] == "PASS"
                    and receipt["measurements"]["execution_class"] == "private-cold",
                    "missing completed K1 receipt")
            pinned(receipt["native_execution"], model_path)
            pinned(receipt["history_manifest"], history_path)
        model = read(model_path)
        history = read(history_path)
        proof_path = pinned(history["native"])
        cache = run / "cache/jax"
    require(proof_path.is_relative_to(run), "foreign native proof")
    proof = read(proof_path)
    require(model["status"] == "PASS" and proof["verdict"] == "PIPELINE_GREEN" and proof["all_domains_finite"] is True
            and proof["all_outputs_present"] is True and proof["device"].startswith("cuda")
            and proof["hours"] == proof["effective_hours"] > 0, "incomplete native GPU run")
    domains = proof["per_domain"]
    require(domains and set(domains) == set(proof["domains"]), "incomplete domain inventory")
    for name, row in domains.items():
        require(row["final_state_finite"] is True and row["own_steps"] > 0
                and row["wrfout_count"] == row["expected_wrfout_count"] > 0,
                f"incomplete domain: {name}")
    require(set(proof["metadata"]["nested_aot"]["domains"]) == set(model["programs"]),
            "final stepping roster disagrees with native execution")
    return model, proof, cache, proof_path


def inventory(run, autotune_dir=None):
    model, proof, cache, proof_path = completed(run, donor=True)
    request = read(run / "PRESTEP_E41_INPUT.json")
    prestep = read(run / "PRESTEP_E41_PASS.json")
    scan = read(pinned(prestep["cpu_scan"], run / "E41_PRESTEP/CPU_E41.json"))
    pinned(scan["request"], run / "PRESTEP_E41_INPUT.json")
    require(scan["status"] == "PASS" and scan["qualification"]["hard_gate"] == "PASS",
            "reference lacks qualified prestep E41")
    require(request["execution"]["programs"] == model["programs"] and model["programs"],
            "prestep and final executed programs differ")
    mains = {}
    for name, row in model["programs"].items():
        hlo = row["hlo_sha256"]
        require(e41.STEP_PROGRAM.fullmatch(name.replace("/", "_"))
                and row["source"] == "captured" and SHA.fullmatch(hlo), f"invalid cold main: {name}")
        paths = [Path(p) for p in row["paths"] if Path(p).stem == hlo]
        require(len(paths) == 1 and paths[0].parent.name == name.replace("/", "_")
                and paths[0].is_relative_to(cache / "aot") and digest(paths[0]) == row["sha256"],
                f"unbound executable for {name}")
        key = row["cheap_key"]
        require(isinstance(key, str) and SHA.fullmatch(key), f"missing cheap key: {name}")
        cheap = paths[0].with_name(f"k_{key}.xlaexec")
        require(str(cheap) in row["paths"] and (cheap.samefile(paths[0]) or digest(cheap) == row["sha256"]),
                f"missing or different cheap alias for {name}")
        mains[name] = hlo
    helpers = defaultdict(list)
    paths = sorted(cache.glob("*-cache"))
    traced = None
    if "compiler_trace" in model:
        traced = read(pinned(model["compiler_trace"], run / "COMPILER_TRACE.json"))["persistent_programs"]
        require(set(traced) == {str(p) for p in paths}, "cold cache differs from final compiler trace")
    for path in paths:
        match = JIT.fullmatch(path.name)
        require(match is not None and path.stat().st_size > 0, f"invalid JIT entry: {path}")
        if traced is not None:
            item = traced[str(path)]
            require(item["name"] == match[1] and item["key_fingerprint"] == match[2]
                    and item["sha256"] == digest(path), f"cache bytes differ from trace: {path}")
        if match[1] not in STEP_MODULES:
            helpers[match[1]].append(match[2])
    require(helpers, "no retained helper JITs in completed cold cache")
    startup = Counter()
    init_blobs = defaultdict(set)
    for row in model["startup"]:
        path = Path(row["path"])
        require(path.is_relative_to(cache / "aot") and path.parent.name == row["program"]
                and digest(path) == row["sha256"], f"unbound init executable: {path}")
        startup[row["program"]] += 1
        init_blobs[row["program"]].add(row["sha256"])
    from gpuwrf.runtime.aot_autotune import DECISION_FILE, DIRECTORY
    if autotune_dir is None:
        locations = (cache / DIRECTORY, run / "cache/autotune", run / "tmp/gpuwrf/autotune")
        candidates = [p for p in locations if p.is_dir()]
        require(len(candidates) == 1, "select the effective compiler directory with --autotune-dir")
        autotune_dir = candidates[0]
    decisions = {p.name: digest(p) for p in autotune_dir.iterdir() if DECISION_FILE.fullmatch(p.name)}
    return {"schema": "aot-warm-inventory-v2", "proof": str(proof_path),
            "proof_sha256": digest(proof_path), "hours": proof["effective_hours"],
            "qualification": ref(run / "E41_PRESTEP/CPU_E41.json"),
            "completed_run": ref(run / ("POST_PASS.json" if (run / "POST_PASS.json").is_file() else "CERTIFIED_PASS.json")),
            "main_hlo": mains, "init_calls": dict(startup), "helper_cache_keys": dict(helpers),
            "main_cheap_keys": {n: r["cheap_key"] for n, r in model["programs"].items()},
            "main_blob_sha256": {n: r["sha256"] for n, r in model["programs"].items()},
            "init_blob_shas": {name: sorted(values) for name, values in init_blobs.items()},
            "autotune": {"directory": str(autotune_dir.resolve()), "decisions": decisions},
            "helper_source": "verified compiler trace" if traced is not None else "retained private cold cache"}


def populate_seed(reference, pool):
    """Create a fresh private pool. The caller controls publication to the model."""
    source = Path(reference["autotune"]["directory"])
    expected = reference["autotune"]["decisions"]
    require(not pool.resolve().is_relative_to(source.resolve()), "destination inside donor pool")
    pool.mkdir()
    for name, sha in expected.items():
        require(re.fullmatch(r"[A-Za-z0-9_-]{43}\.textproto", name), "invalid fusion decision key")
        data = (source / name).read_bytes()
        require(hashlib.sha256(data).hexdigest() == sha, f"donor decision changed: {name}")
        (pool / name).write_bytes(data)
    return len(expected)


def seed(reference, destination):
    """Publish a verified copy atomically, without writing or linking to the donor."""
    from gpuwrf.io.field_override import _publish
    source = Path(reference["autotune"]["directory"])
    require(not destination.resolve().is_relative_to(source.resolve()), "destination inside donor pool")
    require(not os.path.lexists(destination), "seed destination already exists")
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        pool = Path(staging) / "decisions"
        count = populate_seed(reference, pool)
        _publish(pool, destination)
    return {"status": "SEEDED", "directory": str(destination), "decision_files": count}


def k1_permit(reference_path, run, scanner_cpus, fresh_helper_key=None):
    """Seal a completed K1 donor for a new warm scope. The donor remains read-only."""
    reference = read(reference_path)
    model, _, cache, proof_path = completed(run, donor=True)
    require(reference["proof_sha256"] == digest(proof_path) and
            reference["completed_run"] == ref(run / "CERTIFIED_PASS.json"), "wrong full K1 donor")
    pre = read(pinned(model["prestep"], run / "PRESTEP_E41_PASS.json"))
    qual = read(pinned(pre["cpu_scan"], run / "E41_PRESTEP/CPU_E41.json"))
    require(reference["qualification"] == pre["cpu_scan"] and pre["status"] == qual["status"]
            == qual["qualification"]["hard_gate"] == "PASS", "unqualified K1 donor")
    scan = read(pinned(qual["scan"], run / "E41_PRESTEP/wave_gate.json"))
    aot, by_inode = defaultdict(dict), {}
    for row in scan["entries"]:
        if row["source_kind"] != "aot":
            continue
        name = row["program"].replace("fused_", "fused/")
        for address in (row["path"], *row["aliases"]):
            path = Path(address)
            require(path.is_relative_to(cache / "aot") and path.resolve(strict=True) == path,
                    "foreign K1 executable")
            st = path.stat()
            inode = (st.st_dev, st.st_ino)
            if inode not in by_inode:
                by_inode[inode] = digest(path)
            require(by_inode[inode] == row["blob_sha256"], "changed K1 executable")
            aot[name][address] = row["blob_sha256"]
    require({p for table in aot.values() for p in table} == {str(p) for p in (cache/"aot").rglob("*.xlaexec")},
            "K1 AOT scan coverage differs")
    for name, row in model["programs"].items():
        require(reference["main_hlo"][name] == row["hlo_sha256"] and
                all(aot[name][p] == row["sha256"] for p in row["paths"]), "K1 step binding differs")
    tracer = read(pinned(model["compiler_trace"], run / "COMPILER_TRACE.json"))
    entries = tracer["persistent_programs"]
    require(set(entries) == {str(p) for p in cache.glob("*-cache")}, "K1 persistent inventory differs")
    persistent = {}
    for address, row in entries.items():
        path = Path(address)
        require(row["path"] == address and row["sha256"] == digest(path), "changed K1 JIT entry")
        persistent[address] = dict(row, bytes=path.stat().st_size)
    # One controlled validation miss may be withheld from the sealed read
    # allowlist. Its bytes stay in the donor; only a freshly scanned return
    # can then serve this request.
    intentional = None
    if fresh_helper_key is not None:
        matches = [p for p, row in persistent.items() if row["key_fingerprint"] == fresh_helper_key]
        require(len(matches) == 1, "requested diagnostic helper is absent or ambiguous")
        row = persistent.pop(matches[0])
        require(row["name"] not in STEP_MODULES and row["name"] in reference["helper_cache_keys"]
                and fresh_helper_key in reference["helper_cache_keys"][row["name"]], "invalid diagnostic helper")
        intentional = row
    return {"schema": "aot-full-k1-permit-v1", "reference": ref(reference_path), "site": str(cache.parent),
            "execution": ref(run / "NATIVE_EXECUTION.json"), "compiler": model["compiler_trace"],
            "qualification": pre["cpu_scan"], "helper_scan_cpus": scanner_cpus,
            "intentional_helper_miss": intentional,
            "allowed": {"aot": dict(aot), "persistent": persistent,
                        "fingerprints": sorted(reference["main_hlo"].values())}}


def load_k1_permit(permit_path, reference_path):
    permit, reference = read(permit_path), read(reference_path)
    require(permit["schema"] == "aot-full-k1-permit-v1" and permit["reference"] == ref(reference_path)
            and permit["qualification"] == reference["qualification"], "unbound full K1 permit")
    pinned(reference["completed_run"])
    pinned(permit["execution"])
    pinned(permit["qualification"])
    return permit


def main_loads(reference, execution):
    expected = reference["main_hlo"]
    rows = execution["programs"]
    require(expected and rows.keys() == expected.keys(), "main roster differs")
    for name, hlo in expected.items():
        require(rows[name]["source"] == "loaded", f"main was not warm: {name}")
        require(SHA.fullmatch(hlo) and rows[name]["hlo_sha256"] == hlo, f"main HLO differs: {name}")
        row = rows[name]
        require(SHA.fullmatch(row["runtime_key"]) and row["runtime_key"] in (row["cheap_key"], hlo)
                and len(row["paths"]) == 1,
                f"unbound main load: {name}")
        path = Path(row["paths"][0])
        require(path.parent.name == name.replace("/", "_") and path.suffix == ".xlaexec"
                and path.stem in (hlo, f"k_{row['cheap_key']}") and digest(path) == row["sha256"],
                f"loaded main executable differs: {name}")


def compare_scan(live, archived):
    # The scanner emits tuple rows in memory. Its JSON archive contains lists.
    require(json.loads(json.dumps(live, allow_nan=False)) == archived, "E41 rescan differs")


def clean_helper(live):
    require(live["kinput_transpose_over500"] == [], "helper kInput gate failed or incomplete")
    if e41.is_no_kernel(live):
        require(live["kinput_transpose_status"] == "NO_KERNEL_IDENTITY_HLO" and
                set(live["no_kernel_hlo_ops"]) <= e41.NO_KERNEL_OPS, "unproven kernel-free helper")
        return
    require(live["kinput_transpose_status"] == "MEASURED_RICH_JIT_HLO" and live["elfs"],
            "helper lacks measured HLO or CUDA ELF")
    for elf in live["elfs"]:
        require(elf["kernels"] > 0 and elf["max_stack_B"] <= 256 and not elf["stack_over256"]
                and not elf["nonleaf_over1k"] and not elf["callgraph_unknown"], "helper cubin gate failed")


def scan_helper(artifact, name):
    require(artifact.name == "executable-cache" and name and name not in STEP_MODULES, "invalid helper return")
    out = artifact.parent
    record = e41.scan_executable(e41.Executable(artifact, "jax_cache", name), out, None)
    clean_helper(record)
    label = hashlib.sha256(str(artifact).encode()).hexdigest()[:12]
    evidence = [ref(out / f"hlo_scan_{label}.json")] if record["elfs"] else []
    evidence.extend(ref(out / f"cubin_scan_{label}_e{i}.json") for i in range(len(record["elfs"])))
    return write(out / "CPU_SCAN.json", {"status": "PASS", "program": name, "artifact": ref(artifact),
                                         "record": record, "evidence": evidence})


def scan_call(row, directory, out, scope, pid):
    name = row["name"]
    require(isinstance(name, str) and name and name not in STEP_MODULES and SHA.fullmatch(row["hlo_sha256"]),
            f"invalid helper: {name}")
    done = read(pinned(row["pass_record"], directory / "PASS.json"))
    begin = read(pinned(done["begin"], directory / "BEGIN.json"))
    require((begin["name"], begin["hlo_sha256"], begin["scope"], begin["pid"])
            == (name, row["hlo_sha256"], scope, pid), "unbound compiler call")
    require(all(begin.get(k) == row.get(k) for k in ("native_event", "prestep", "jax_cache_key")),
            "compiler event binding differs")
    require(done["scan"] == row["e41"], "compile ledger refers to different scan")
    require(math.isfinite(done["compile_s"]) and done["compile_s"] == row["compile_s"] >= 0,
            "invalid helper compile time")
    old = read(pinned(row["e41"], directory / "CPU_SCAN.json"))
    artifact = pinned(old["artifact"], directory / "executable-cache")
    require(old["status"] == "PASS" and old["program"] == name
            and old["record"]["blob_sha256"] == done["serialized_sha256"], "unbound helper return")
    record = old["record"]
    require(record["path"] == str(artifact) and record["source_kind"] == "jax_cache"
            and record["program"] == name, "scan describes a different executable")
    clean_helper(record)
    label = hashlib.sha256(str(artifact).encode()).hexdigest()[:12]
    files = ([f"hlo_scan_{label}.json"] + [f"cubin_scan_{label}_e{i}.json" for i in range(len(record["elfs"]))]
             if record["elfs"] else [])
    require(len(old["evidence"]) == len(files), "incomplete E41 sidecar inventory")
    for ref, filename in zip(old["evidence"], files, strict=True):
        pinned(ref, directory / filename)
    if out is not None:
        actual = e41.scan_executable(e41.Executable(artifact, "jax_cache", name), out, None)
        compare_scan(actual, record)
    return record["blob_sha256"]


def check_init_load(reference, row):
    path = Path(row["path"])
    require(path.parent.name == row["program"] and row["sha256"] in reference["init_blob_shas"][row["program"]]
            and digest(path) == row["sha256"], f"init blob differs: {path}")


def check(reference, run, out):
    model, proof, _, _ = completed(run, donor=False)
    main_loads(reference, model)
    k1 = (run / "NATIVE_EXECUTION.json").is_file()
    device_path = run / ("NATIVE_DEVICE.json" if k1 else "DEVICE.json")
    device = read(device_path)
    pre = read(pinned(model["warm_main_prestep"], run / "WARM_MAIN_PRESTEP.json"))
    pinned(pre["authority"], run / "OFFICIAL_LOCK.json")
    pinned(pre["loader"], run / "NATIVE_GPU_LOADER.json")
    pinned(pre["device"], device_path)
    require(pre["status"] == "PASS" and device["platform"] in ("gpu", "cuda")
            and pre["pid"] == device["pid"] and read(pinned(pre["reference"])) == reference
            and pre["forecast_steps_committed"] == dict.fromkeys(proof["domains"], 0), "unbound warm prestep")
    require(set(pre["programs"]) == set(model["programs"]), "warm prestep roster differs")
    for name, row in pre["programs"].items():
        require(row["source"] == "loaded" and row["hlo_sha256"] == reference["main_hlo"][name]
                and row["sha256"] == reference["main_blob_sha256"][name] == model["programs"][name]["sha256"],
                f"main execution changed after prestep: {name}")
    native_count = None
    if k1:
        trace = read(pinned(model["compiler_trace"], run / "COMPILER_TRACE.json"))
        methods = ("compile", "compile_and_load", "compile_ifrt_program")
        coverage = [f"{cls}.{m}" for cls in ("Client", "CompileOnlyPyClient") for m in methods]
        log = Path(model["model_log"])
        prefix = "WREBIND_NATIVE_COMPILE "
        require(log.is_relative_to(run), "foreign model log")
        events = [json.loads(line[len(prefix):]) for line in log.read_text().splitlines() if line.startswith(prefix)]
        require(log.is_relative_to(run) and trace["schema"] == "wrebind.native_compiler_trace.v1"
                and trace["pid"] == device["pid"] and trace["backend_class"] == "Client"
                and trace["coverage"] == coverage and trace["wall_ns"] > 0
                and trace["native_calls"] == events and all(e["api"] == "Client.compile_and_load" for e in events)
                and 0 <= trace["persistent_hits"] <= trace["persistent_requests"], "unbound K1 native calls")
        native_count = len(events)
        permit = load_k1_permit(pinned(model["cache_permit"]), pinned(pre["reference"]))
        allowed = permit["allowed"]["persistent"]
        hits = model["ledger"]["sealed_persistent_cache_records"]
        require(model["ledger"]["forecast_phase_entered"] is True
                and set(trace["persistent_programs"]) == {hit["path"] for hit in hits},
                "K1 trace and observed sealed reads differ")
        for hit in hits:
            path = hit["path"]
            recorded = trace["persistent_programs"][path]
            require(all(allowed[path][k] == hit[k] == recorded[k] for k in ("name", "sha256", "native_sha256")),
                    f"K1 persistent return differs from permit: {path}")
    if native_count == 0 and "warm_compiles" not in model:
        require(not permit.get("intentional_helper_miss"), "diagnostic helper miss was not exercised")
        init = Counter(row["program"] for row in model["startup"])
        require(init == reference["init_calls"], "init call roster differs")
        for row in model["startup"]:
            check_init_load(reference, row)
        return {"status": "PASS", "hours": proof["effective_hours"], "main_hlo": reference["main_hlo"],
                "init_calls": dict(init), "cold_programs": 0, "helper_calls": {}, "new_helper_names": []}
    require("warm_compiles" in model, "missing per-call WARM_COMPILES evidence")
    ledger = read(pinned(model["warm_compiles"], run / "WARM_COMPILES.json"))
    pinned(ledger["scope"], run / ("OFFICIAL_LOCK.json" if k1 else "SCOPE.json"))
    pid = device["pid"]
    require(ledger["status"] == "PASS" and ledger["model_pid"] == pid
            and ledger["main_programs"] == model["programs"], "unbound warm ledger")
    calls = ledger["compiler_calls"]
    if k1:
        def event_id(event):
            return event["api"], event["thread"], event["offset_ns"]
        require(len({event_id(e) for e in events}) == len(events)
                and Counter(map(event_id, events)) == Counter(event_id(row["native_event"]) for row in calls),
                "K1 returns do not match the individual native compiler events")
        omitted = permit.get("intentional_helper_miss")
        if omitted:
            cache_key = Path(omitted["path"]).name.removesuffix("-cache")
            require(cache_key in model["ledger"]["unsealed_persistent_cache_misses"] and
                    any(row["name"] == omitted["name"] and row.get("jax_cache_key") == cache_key for row in calls),
                    "diagnostic helper miss was not exercised")
    directories = [Path(row["pass_record"]["path"]).parent for row in calls]
    require((native_count is None or native_count == len(calls))
            and len(set(directories)) == len(calls) == ledger["cold_programs"]
            and set(directories) == set((run / "HELPER_JITS").iterdir()), "compile coverage differs")
    if out is not None:
        out.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    scanned = {}
    for row, directory in zip(calls, directories, strict=True):
        require(row["hlo_sha256"] not in reference["main_hlo"].values(), "main HLO compiled as helper")
        scan_call(row, directory, out, ledger["scope"], pid)
        scanned[str(directory / "PASS.json")] = row
        counts[row["name"]] += 1
    init = Counter(row["program"] for row in model["startup"])
    require(init == reference["init_calls"], "init call roster differs")
    for row in model["startup"]:
        if row["source"] == "helper_e41":
            record = str(pinned(row["helper_pass"]))
            call = scanned.get(record)
            require(call is not None and call["pass_record"] == row["helper_pass"]
                    and call["name"] == "jit_" + row["program"].removeprefix("init_")
                    and call["hlo_sha256"] == row["hlo_sha256"], "unscanned init")
        else:
            require(row["source"] in ("exact_hlo", "cheap_key") and SHA.fullmatch(row["hlo_sha256"]),
                    "unverified init load")
            check_init_load(reference, row)
    return {"status": "PASS", "hours": proof["effective_hours"], "main_hlo": reference["main_hlo"],
            "cold_programs": len(calls), "helper_calls": dict(counts), "init_calls": dict(init),
            "new_helper_names": sorted(counts.keys() - reference["helper_cache_keys"].keys())}


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="cmd", required=True)
    scanner = cmds.add_parser("scan-helper")
    scanner.add_argument("artifact", type=Path)
    scanner.add_argument("name")
    permit = cmds.add_parser("k1-permit")
    permit.add_argument("reference", type=Path)
    permit.add_argument("run", type=Path)
    permit.add_argument("--scanner-cpus", required=True)
    permit.add_argument("--fresh-helper-key", help="one cold JAX cache fingerprint to withhold for a diagnostic arm")
    baseline = cmds.add_parser("inventory")
    baseline.add_argument("run", type=Path)
    baseline.add_argument("--autotune-dir", type=Path)
    stage = cmds.add_parser("seed")
    stage.add_argument("reference", type=Path)
    stage.add_argument("destination", type=Path)
    prestep = cmds.add_parser("main")
    prestep.add_argument("reference", type=Path)
    prestep.add_argument("request", type=Path)
    post = cmds.add_parser("check")
    post.add_argument("reference", type=Path)
    post.add_argument("run", type=Path)
    post.add_argument("scan_dir", type=Path, nargs="?")
    args = parser.parse_args()
    try:
        require(os.environ.get("JAX_PLATFORMS") == "cpu", "set JAX_PLATFORMS=cpu")
        if args.cmd == "k1-permit":
            result = k1_permit(args.reference.resolve(), args.run.resolve(), args.scanner_cpus, args.fresh_helper_key)
        elif args.cmd == "scan-helper":
            result = scan_helper(args.artifact.resolve(), args.name)
        elif args.cmd == "inventory":
            result = inventory(args.run.resolve(), args.autotune_dir)
        else:
            ref = read(args.reference)
            require(ref["schema"] in ("aot-warm-inventory-v1", "aot-warm-inventory-v2"), "unknown inventory schema")
            if args.cmd == "seed":
                result = seed(ref, args.destination)
            elif args.cmd == "main":
                main_loads(ref, read(args.request)["execution"])
                result = {"status": "PASS", "main_hlo": ref["main_hlo"]}
            else:
                result = check(ref, args.run.resolve(), args.scan_dir)
    except (OSError, KeyError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
        print(json.dumps({"status": "STOP", "reason": str(exc)}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(cli())
