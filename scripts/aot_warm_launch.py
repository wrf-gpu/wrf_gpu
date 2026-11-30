"""Bind a separately authorized warm launch to one completed native cold donor."""
import os
from pathlib import Path
import re
import shutil
import subprocess

from aot_warm_check import completed, digest, load_k1_permit, pinned, populate_seed, read, ref, require


def package_source(package):
    """The new package seal covers this choice for cold and warm processes alike."""
    pin = read(package / "AOT_SOURCE.json")
    source = Path(pin["source"])
    commit = pin["commit"]
    require(source.is_absolute() and source.resolve(strict=True) == source
            and re.fullmatch(r"[0-9a-f]{40}", commit), "invalid sealed AOT source")
    git = ["git", "--no-optional-locks", "-C", str(source)]
    require(subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() == commit,
            "AOT source commit differs from package")
    return source, commit


def check_source(package):
    source, commit = package_source(package)
    paths = ["src/gpuwrf", "scripts/run_parallel_cases.sh", "scripts/parallel_cases.py"]
    git = ["git", "--no-optional-locks", "-C", str(source)]
    require(not subprocess.check_output([*git, "status", "--porcelain=v1", "--untracked-files=all", "--", *paths]),
            "candidate runtime or fanout is dirty")
    return commit


def runtime_source(package):
    from gpuwrf.runtime import aot_autotune
    source, commit = package_source(package)
    require(aot_autotune.portable() and Path(aot_autotune.__file__).resolve().is_relative_to(source / "src")
            and aot_autotune.PROVENANCE == "native-compile-return-v2", "wrong native portable runtime")
    return {"commit": commit, "provenance": aot_autotune.PROVENANCE}


def check_donor_source(package, fields):
    _, commit = package_source(package)
    run = pinned(read(pinned(fields["warm_reference"]))["completed_run"]).parent
    model = read(run / ("NATIVE_EXECUTION.json" if "permit" in fields else "MODEL_RESULT.json"))
    require(model.get("portable_source") == {"commit": commit, "provenance": "native-compile-return-v2"},
            "cold donor lacks matching portable runtime provenance")


def resolve(order, family):
    """Call only on an authenticated GO (or a CPU draft); the descriptor is content-pinned."""
    binding = order["portable_warm"]
    spec = read(pinned(binding))
    require(spec["schema"] == "aot-warm-launch-v1" and spec["family"] == family,
            "wrong portable warm launch class")
    cpus = spec["helper_scan_cpus"]
    require(isinstance(cpus, str) and re.fullmatch(r"(?:0|[1-9]\d*)(?:,(?:0|[1-9]\d*))*", cpus)
            and len(set(cpus.split(","))) == len(cpus.split(",")), "invalid scanner CPU set")
    reference = read(pinned(spec["warm_reference"]))
    terminal = pinned(reference["completed_run"])
    run = terminal.parent
    require(family in ("wolke", "k1") and terminal.name == ("POST_PASS.json" if family == "wolke" else "CERTIFIED_PASS.json"),
            "wrong cold donor terminal")
    model, proof, cache, proof_path = completed(run, donor=True)
    hlo = {k: row["hlo_sha256"] for k, row in model["programs"].items()}
    require(reference["schema"] == "aot-warm-inventory-v2" and reference["proof"] == str(proof_path)
            and reference["proof_sha256"] == digest(proof_path)
            and reference["hours"] == proof["hours"] == (30 if family == "wolke" else 72)
            and set(hlo) == {"d01", "fused/d02"} and reference["main_hlo"] == hlo
            and reference["main_blob_sha256"] == {k: row["sha256"] for k, row in model["programs"].items()}
            and reference["main_cheap_keys"] == {k: row["cheap_key"] for k, row in model["programs"].items()},
            "warm reference differs from completed producer")
    qualification = reference["qualification"]
    pinned(qualification, run / "E41_PRESTEP/CPU_E41.json")
    fields = dict(warm_binding=binding, warm_reference=spec["warm_reference"], helper_scan_cpus=cpus,
                  cache=str(cache), e41=qualification, hlo=hlo)
    if "omit_init" in spec:
        omit = spec["omit_init"]
        name, sha, init_hlo = omit["program"], omit["sha256"], omit["hlo"]
        require(name in ("init_solve_rrtmg_sw_column", "init_solve_rrtmg_lw_column")
                and sha in reference["init_blob_shas"][name] and re.fullmatch("[0-9a-f]{64}", init_hlo),
                "invalid diagnostic init variant")
        dirs = {Path(row["path"]).parent for row in model["startup"]
                if row["program"] == name and row["sha256"] == sha}
        require(len(dirs) == 1, "init variant is not bound to one donor directory")
        directory, = dirs
        require(directory.name == name and directory.is_relative_to(cache / "aot")
                and directory.resolve(strict=True) == directory, "foreign diagnostic init directory")
        fields["omit_init"] = {"program": name, "sha256": sha, "hlo": init_hlo, "directory": str(directory)}
    if family == "k1":
        permit = load_k1_permit(pinned(spec["permit"]), pinned(spec["warm_reference"]))
        require(permit["site"] == str(cache.parent) and permit["execution"] == ref(run / "NATIVE_EXECUTION.json")
                and permit["compiler"] == model["compiler_trace"] and permit["helper_scan_cpus"] == cpus,
                "K1 permit differs from completed producer, trace or scanner CPU set")
        fields["permit"] = spec["permit"]
    else:
        post = read(terminal)
        require(post["day"] == "20260114" and post["e41_scan_receipt"] == qualification,
                "Wolke donor day or qualification differs")
    return fields


def verify_fields(order, family, actual):
    fields = resolve(order, family)
    reserved = {"warm_binding", "warm_reference", "helper_scan_cpus", "cache", "e41", "hlo", "permit", "omit_init"}
    require(fields.keys() == actual.keys() & reserved and all(actual[k] == value for k, value in fields.items()),
            "warm launch differs from GO")
    return fields


def seed_private(work, fields):
    if "omit_init" in fields:
        omitted = fields["omit_init"]
        directory = Path(omitted["directory"])
        view = work / "tmp/portable-init"
        view.mkdir()
        aliases = {p.stem for p in directory.glob("*.xlaexec") if digest(p) == omitted["sha256"]}
        require(omitted["hlo"] in aliases and any(name.startswith("k_") for name in aliases),
                "diagnostic init requires both verified exact and cheap addresses")
        for path in directory.iterdir():
            require(path.is_file() and not path.is_symlink(), "unsupported file in diagnostic init directory")
            if path.suffix in (".xlaexec", ".meta") and path.stem in aliases:
                continue
            shutil.copyfile(path, view / path.name)
    return populate_seed(read(pinned(fields["warm_reference"])), work / "tmp/portable-autotune")


def tune_address(work, fields):
    # K1 persistent JIT keys retain the original flag spelling. Its private
    # seed is overmounted at that address. Wolke exercises a relocated XDG.
    return Path(fields["cache"]).parent / "autotune" if "permit" in fields else work / "tmp/portable-autotune"


def environment(work, fields):
    return {"GPUWRF_AOT_RELOCATE": "1", "GPUWRF_AOT_VERIFY": "1",
            "GPUWRF_JAX_CACHE_DIR": fields["cache"], "JAX_COMPILATION_CACHE_DIR": fields["cache"],
            "GPUWRF_XLA_AUTOTUNE_CACHE_DIR": str(tune_address(work, fields)),
            "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": ""}


def mount_pins(fields, *extra):
    args = []
    for pin in (fields["warm_binding"], fields["warm_reference"], fields["e41"], *extra):
        path = pinned(pin)
        require(path.resolve(strict=True) == path, "noncanonical warm mount")
        args.extend(("--ro-bind", str(path), str(path)))
    return args


def init_mount(work, fields):
    if "omit_init" not in fields:
        return []
    return ["--ro-bind", str(work / "tmp/portable-init"), fields["omit_init"]["directory"]]


def check_diagnostic_init(fields, model):
    if "omit_init" in fields:
        omitted = fields["omit_init"]
        require(any(row["program"] == omitted["program"] and row.get("source") == "helper_e41"
                    and row["hlo_sha256"] == omitted["hlo"] for row in model["startup"]),
                "diagnostic init did not return from a fresh E41-qualified compile")


def mounted(work, fields):
    """Check the actual namespace and initial decision contents before importing JAX."""
    expected = environment(work, fields)
    require(all(os.environ.get(k) == v for k, v in expected.items()), "incorrect warm model environment")
    pins = [fields["warm_binding"], fields["warm_reference"], fields["e41"]]
    if "permit" in fields:
        pins.append(fields["permit"])
    require(all(os.statvfs(pinned(pin)).f_flag & os.ST_RDONLY for pin in pins)
            and os.statvfs(fields["cache"]).f_flag & os.ST_RDONLY, "warm inputs must be read-only")
    if "omit_init" in fields:
        omitted = fields["omit_init"]
        directory = Path(omitted["directory"])
        require(directory.samefile(work / "tmp/portable-init") and os.statvfs(directory).f_flag & os.ST_RDONLY
                and not (directory / (omitted["hlo"] + ".xlaexec")).exists()
                and all(digest(p) != omitted["sha256"] for p in directory.glob("*.xlaexec")),
                "diagnostic init or another alias still visible")
    root = tune_address(work, fields)
    private = work / "tmp/portable-autotune"
    require(root.samefile(private) and not os.statvfs(root).f_flag & os.ST_RDONLY,
            "autotune decisions must use the private writable seed")
    decisions = read(pinned(fields["warm_reference"]))["autotune"]["decisions"]
    require(set(decisions) == {p.name for p in root.iterdir()}
            and all(digest(root / name) == sha for name, sha in decisions.items()),
            "warm seed differs from admitted decisions")
    return {"decisions": len(decisions), "autotune": str(root), "cache": fields["cache"],
            "helper_scan_cpus": fields["helper_scan_cpus"], "hlo": fields["hlo"]}


def cpu_prestep(work, fields, device):
    """Exercise both real cache lookups on a CPU; CUDA executables must stay unloaded."""
    from gpuwrf.runtime.aot_autotune import portable
    from gpuwrf.runtime.aot_precompile import prefetch_domain_blobs
    require(device.platform == os.environ.get("JAX_PLATFORMS") == "cpu" and portable()
            and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not list(Path("/dev").glob("nvidia*")),
            "CPU probe requires a CUDA-free target namespace")
    reference = read(pinned(fields["warm_reference"]))
    rows = {}
    with prefetch_domain_blobs(reference["main_cheap_keys"], Path(fields["cache"]), dev=device, max_workers=1) as handle:
        for name, future in handle.futures.items():
            call, status = future.result()
            require(call is None and not status["loaded"], "CUDA donor unexpectedly returned a CPU executable")
            rows[name] = {"hlo": fields["hlo"][name], "lookup": status}
    require(rows.keys() == fields["hlo"].keys(), "CPU prefetch did not visit both main addresses")
    return {"device": device.platform, "mains": rows, "forecast_steps": 0}
