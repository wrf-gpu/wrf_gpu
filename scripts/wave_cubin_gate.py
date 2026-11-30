"""CPU E41 gate: JAX entries AND every cached domain/fused stepping AOT blob.

Usage: wave_cubin_gate.py CACHE OUT [JIT_GLOB] [--run-proof nested_pipeline_run.json]
                          [--strict-transpose --strict-loaded NAME=BLOB_SHA256 ...]
The optional run proof also rejects an entirely absent domain-program directory.
Default discovery always includes AOT stepping blobs; JIT_GLOB filters only JIT.

--strict-transpose is the live rule for small-grid surface layouts (v0.5.3 B1a). The same
oversized surface body is a kInput fusion in one compile and a kLoop fusion in another, and a
producer-chain classifier can miss it, so the strict rule does not classify: no fusion body that
contains a transpose may exceed 500 optimized-HLO instructions, whatever its kind.
Strict mode scans every JAX-cache executable (helpers too) and every AOT blob (init programs
too). Every kernel executable must be measured on its own rich optimized HLO. A compact AOT blob
is a failure: equal CUDA ELF images in a rich executable of the same cache do not bind that
executable's HLO to the blob the model loads, so they are reported and never accepted. The arm
therefore exports rich blobs (GPUWRF_AOT_KEEP_TRACE_METADATA=1; the loader then refuses compact
ones), and the gate reads the exact bytes the model loads.
--strict-loaded NAME=SHA256 names a serialized executable the model process loaded;
--strict-inventory FILE is the chain's prestep request (PRESTEP_E41_INPUT.json: execution.programs
and execution.startup) and needs --run-proof. The pins must be complete: every named blob is
scanned, every AOT blob of the cache is named, every stepping program of the run proof is pinned, and
the request's init pins equal the run proof's init roster (metadata.init_kernels, the product's
InitKernelCache.events rows). A sidecar without its blob, and a program directory without a blob
under any AOT tag, is a refusal for every program class.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sqlite3
import struct

DEFAULT_JIT_GLOB = "jit__advance_chunk*,jit_fused_jit*"
TOOLS = Path(__file__).resolve().parent / "e41"
STEP_PROGRAM = re.compile(r"(?:fused_)?d\d+\Z")
# A JAX-cache executable without native CUDA ELF is accepted ONLY when its optimized HLO moves/aliases buffers and
# nothing else (eager identity converts lower to `parameter -> copy`: a memcpy, no kernel). Any other op without ELF
# (fusion, custom-call, while, conditional, collectives, sort, ...) stays a refusal. AOT stepping blobs never qualify.
NO_KERNEL_OPS = frozenset({"parameter", "copy", "bitcast", "tuple", "get-tuple-element", "constant"})
_HLO_SECTION = frozenset({"FileNames", "FunctionNames", "FileLocations", "StackFrames"})
_HLO_INSTR = re.compile(r"\s*(?:ROOT\s+)?%?[\w.\-]+\s*=\s*(?P<rest>\S.*)\Z")
_HLO_OPCODE = re.compile(r"\s*(?P<op>[a-z][a-z0-9\-]*)\(")


@dataclass(frozen=True)
class Executable:
    path: Path
    kind: str
    program: str | None = None
    aliases: tuple[str, ...] = ()


def discover(cache: Path, pattern: str = DEFAULT_JIT_GLOB, *, aux_aot: bool = False) -> list[Executable]:
    if not cache.is_dir():
        raise ValueError(f"cache directory does not exist: {cache}")
    found = [Executable(p, "jax_cache") for p in sorted({p for part in pattern.split(",") for p in cache.glob(part + "-cache")})]
    # Both HLO-addressed and cheap-key aliases are scanned; inode identity avoids
    # rereading hardlinked aliases, without conflating different domain programs.
    grouped = {}
    for path in sorted((cache / "aot").glob("*/*.xlaexec")) + sorted((cache / "aot").glob("*/*/*.xlaexec")):
        program = path.stem if path.parent.parent.name == "aot" else path.parent.name
        if not STEP_PROGRAM.fullmatch(program) and not aux_aot:
            continue  # init_radiation/other auxiliary AOT programs are not steps (strict mode scans them too).
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"missing/empty AOT stepping blob: {path}")
        stat = path.stat()
        key = (program, stat.st_dev, stat.st_ino)
        grouped.setdefault(key, []).append(path)
    for (program, _, _), paths in grouped.items():
        found.append(Executable(paths[0], "aot", program, tuple(str(p) for p in paths[1:])))
    # Sidecars are evidence that a program was compiled. Never silently omit a
    # child whose blob was deleted while its metadata/last-key marker remains.
    declared = set()
    for tag in sorted((cache / "aot").glob("*")):
        if not tag.is_dir():
            continue
        for path in tag.iterdir():
            # Strict mode judges each (tag, program) directory by its own path: a blob of the same
            # program under another tag does not cover a directory that holds none.
            if aux_aot and path.is_dir() and not any(blob.is_file() and blob.stat().st_size for blob in path.glob("*.xlaexec")):
                raise ValueError(f"AOT program directory without a blob: {path}")
            name = path.name if path.is_dir() else path.stem
            if (aux_aot or STEP_PROGRAM.fullmatch(name)) and (path.is_dir() or path.suffix == ".meta"):
                declared.add(name)
    for meta in list((cache / "aot").glob("*/*.meta")) + list((cache / "aot").glob("*/*/*.meta")):
        program = meta.stem if meta.parent.parent.name == "aot" else meta.parent.name
        if (aux_aot or STEP_PROGRAM.fullmatch(program)) and not meta.with_suffix(".xlaexec").is_file():
            raise ValueError(f"missing AOT stepping blob declared by metadata: {meta}")
    present = {entry.program for entry in found if entry.kind == "aot"}
    if missing := declared - present:
        raise ValueError(f"missing AOT stepping program(s): {sorted(missing)}")
    if not found:
        raise ValueError("no stepping executable entries; cannot pass gate")
    return found


def proof_init_kernels(path: Path) -> set[tuple[str, str]]:
    """Init executables the model process compiled or loaded, from the run proof (strict request mode).

    ``metadata.init_kernels`` holds the product's ``InitKernelCache.events`` rows; a cold run records
    ``kernel`` and ``status.blob_sha256`` for each. The roster comes from the model process, not from
    what is left in the cache, so a blob that is missing together with its sidecar is still expected.
    """
    rows = json.loads(path.read_text()).get("metadata", {}).get("init_kernels")
    if not isinstance(rows, list):
        raise ValueError(f"run proof has no init-kernel roster (metadata.init_kernels): {path}")
    roster = set()
    for row in rows:
        status = row.get("status") if isinstance(row, dict) else None
        kernel, sha = (row.get("kernel"), status.get("blob_sha256")) if isinstance(status, dict) else (None, None)
        if not isinstance(kernel, str) or STEP_PROGRAM.fullmatch(kernel) or not re.fullmatch(r"[0-9a-f]{64}", str(sha)):
            raise ValueError(f"run proof has an init-kernel row without kernel name and blob sha256: {path}")
        roster.add((kernel, sha))
    return roster


def proof_programs(path: Path) -> set[str]:
    proof = json.loads(path.read_text())
    programs = proof.get("metadata", {}).get("nested_aot", {}).get("domains", {})
    if not programs:
        raise ValueError(f"run proof has no AOT stepping program inventory: {path}")
    return {name.replace("/", "_") for name in programs}


def is_no_kernel(record: dict) -> bool:
    if record.get("kernel_class") != "NO_KERNEL":
        return False
    if record.get("elfs") or record.get("source_kind") != "jax_cache" or not record.get("no_kernel_hlo_ops"):
        raise ValueError(f"inconsistent NO_KERNEL record: {record.get('path')}")
    return True


def assert_coverage(expected: list[Executable], records: list[dict], required: set[str] = frozenset()):
    paths = {str(entry.path) for entry in expected}
    # A NO_KERNEL JIT entry is scanned (its whole HLO was classified); it never covers an AOT stepping program.
    measured = {record["path"] for record in records if record.get("elfs") or is_no_kernel(record)}
    if missing := paths - measured:
        raise ValueError(f"unscanned stepping executable(s): {sorted(missing)}")
    programs = {record.get("program") for record in records if record.get("elfs")}
    if missing := required - programs:
        raise ValueError(f"run program(s) absent from scan: {sorted(missing)}")


def _elfs(blob: bytes):
    pos = 0
    while (offset := blob.find(b"\x7fELF", pos)) >= 0:
        # Only native CUDA ELF64/LE images. Incidental ELF magic in metadata is
        # not a cubin (E188). A recognized but damaged CUDA image is a refusal.
        if blob[offset:offset + 7] != b"\x7fELF\x02\x01\x01" or blob[offset + 18:offset + 20] != b"\xbe\x00":
            pos = offset + 4
            continue
        try:
            if struct.unpack_from("<H", blob, offset + 0x34)[0] != 64:
                raise ValueError("invalid ELF header size")
            phoff = struct.unpack_from("<Q", blob, offset + 0x20)[0]
            phe, phn = struct.unpack_from("<HH", blob, offset + 0x36)
            shoff = struct.unpack_from("<Q", blob, offset + 0x28)[0]
            she, shn = struct.unpack_from("<HH", blob, offset + 0x3A)
            if (phn and phe != 56) or not shn or she != 64:
                raise ValueError("unsupported ELF table layout")
            end = max(phoff + phe * phn, shoff + she * shn)
            if offset + end > len(blob):
                raise ValueError("truncated ELF tables")
            for k in range(phn):
                header = offset + phoff + k * phe
                off = struct.unpack_from("<Q", blob, header + 8)[0]
                size = struct.unpack_from("<Q", blob, header + 32)[0]
                end = max(end, off + size)
            for k in range(shn):
                section = offset + shoff + k * she
                off, size = struct.unpack_from("<QQ", blob, section + 0x18)
                if struct.unpack_from("<I", blob, section + 4)[0] != 8:
                    end = max(end, off + size)
            if end <= 0 or offset + end > len(blob):
                raise ValueError("truncated ELF")
        except (struct.error, ValueError) as exc:
            raise ValueError(f"invalid CUDA ELF at {offset}: {exc}") from exc
        yield blob[offset:offset + end]
        pos = offset + end


def _gpu_payload(blob, ax, asm):
    size, pos = asm._read_varint(blob, 0)
    if pos + size > len(blob):
        raise ValueError("truncated IFRT header")
    values = [v for f, w, v in ax._proto_fields(blob[pos + size:]) if f == 1 and w == 2]
    if len(values) != 1:
        raise ValueError("missing/duplicate GPU backend payload")
    return values[0]


def _record(blob, index, ax, asm):
    rf = _gpu_payload(blob, ax, asm)
    count = 0
    for begin, info, data_pos in asm._chunks(rf):
        if count <= index < count + info["num_records"]:
            if info["type"] != ord("r"):
                raise ValueError("unsupported Riegeli record chunk")
            data, _ = asm._read_logical(rf, data_pos, info["data_size"])
            if len(data) != info["data_size"]:
                raise ValueError("truncated Riegeli data")
            records = asm._decode_simple_chunk(data, info["num_records"])
            if sum(map(len, records)) != info["decoded_size"]:
                raise ValueError("Riegeli decoded size mismatch")
            return records[index - count]
        count += info["num_records"]
    raise ValueError(f"missing Riegeli record {index}")


def _optimized_hlo_proto(blob, ax, asm):
    gpu = _gpu_payload(blob, ax, asm)
    if ax._gpu_blob_format(blob) == ax.GPU_THUNK_FORMAT:
        chunks = asm._chunks(gpu)
        begin, info, data_pos = chunks[-1]
        data, _ = asm._read_logical(gpu, data_pos, info["data_size"])
        if info["type"] != ord("r") or info["num_records"] < 1:
            raise ValueError("missing single optimized-HLO rest record")
        records = asm._decode_simple_chunk(data, info["num_records"])
        if sum(map(len, records)) != info["decoded_size"]:
            raise ValueError("Riegeli decoded size mismatch")
        # The optimized HLO is the LAST record of the thunk executable. Most writers flush it as its own one-record final
        # chunk; small executables (e.g. jit_wrapped initializers) pack all records into one final chunk. Accept only that
        # packing: exactly one record-chunk in total (signature chunk 's' with 0 records excepted), so the HLO record is
        # still the single last record of the executable and record index 2 (native ELF) is unchanged.
        if info["num_records"] != 1:
            data_chunks = [c for c in chunks if not (c[1]["type"] == ord("s") and c[1]["num_records"] == 0)]
            if len(data_chunks) != 1:
                raise ValueError("missing single optimized-HLO rest record")
        gpu = records[-1]
    hwc = next(v for f, w, v in ax._proto_fields(gpu) if f == 1)
    return next(v for f, w, v in ax._proto_fields(hwc) if f == 1)


def _optimized_hlo(blob, ax, asm):
    import jaxlib._jax as J
    return J.HloModule.from_serialized_hlo_module_proto(_optimized_hlo_proto(blob, ax, asm)).to_string()


def hlo_text_opcodes(text: str) -> Counter:
    """Opcode multiset of every instruction in every computation of an HloModule text. Fail-closed: any line that is not
    module header, debug-metadata section, computation header/close or a parsed instruction is a refusal."""
    ops, inside, computations = Counter(), False, 0
    for line in text.splitlines():
        stripped = line.strip()
        if inside:
            if stripped == "}":
                inside = False
                continue
            m = _HLO_INSTR.match(line)
            if not m:
                raise ValueError(f"unparsed HLO instruction line: {stripped[:120]}")
            rest, i = m["rest"], 0
            if rest.startswith("("):  # tuple shape: balanced parentheses
                depth = 0
                for i, c in enumerate(rest):
                    depth += (c == "(") - (c == ")")
                    if depth == 0:
                        break
                else:
                    raise ValueError(f"unbalanced HLO tuple shape: {stripped[:120]}")
                i += 1
            else:
                i = rest.find(" ")
            op = _HLO_OPCODE.match(rest, i) if i > 0 else None
            if not op:
                raise ValueError(f"HLO opcode not found: {stripped[:120]}")
            ops[op["op"]] += 1
        elif not stripped or stripped in _HLO_SECTION or stripped.startswith("HloModule ") or re.match(r"\d+ ", stripped):
            continue
        elif stripped.endswith("{") and "->" in stripped:
            inside, computations = True, computations + 1
        else:
            raise ValueError(f"unparsed HLO module line: {stripped[:120]}")
    if inside or not computations or not ops:
        raise ValueError("truncated or empty HLO module text")
    return ops


def hlo_proto_opcodes(proto: bytes, ax) -> Counter:
    """Same multiset from the serialized HloModuleProto (computations = 3, instructions = 2, opcode = 2)."""
    ops = Counter()
    for f, w, comp in ax._proto_fields(proto):
        if f == 3 and w == 2:
            for g, v, instr in ax._proto_fields(comp):
                if g == 2 and v == 2:
                    codes = [o for h, x, o in ax._proto_fields(instr) if h == 2 and x == 2]
                    if len(codes) != 1:
                        raise ValueError("HLO instruction without a single opcode")
                    ops[codes[0].decode("ascii")] += 1
    return ops


def classify_no_kernel(text: str, proto_ops: Counter | None = None) -> Counter:
    """Return the opcode multiset when the HLO is kernel-free, else raise. The text and proto multisets must agree."""
    ops = hlo_text_opcodes(text)
    if proto_ops is not None and proto_ops != ops:
        raise ValueError(f"HLO text/proto opcode multisets differ: {dict(ops)} vs {dict(proto_ops)}")
    if bad := sorted(set(ops) - NO_KERNEL_OPS):
        raise ValueError(f"kernel-bearing HLO ops {bad}")
    return ops


def checked_resource_rows(rows):
    if not rows:
        raise ValueError("no measured kernel resources")
    for row in rows:
        if any(type(row[k]) is not int or row[k] < 0 for k in ["stack", "sass", "calls", "callees"]):
            raise ValueError("invalid cubin resource count")
    return rows


def _scanner(name):
    spec = importlib.util.spec_from_file_location(f"e41_{name}", TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _label(path) -> str:
    return hashlib.sha256(str(path).encode()).hexdigest()[:12]


def load_inventory(path: Path) -> tuple[list[tuple[str, str]], dict]:
    """Prestep request of the package chain (PRESTEP_E41_INPUT.json), written by the model process at the
    dispatch point: execution.programs = stepping blobs it captured or loaded, execution.startup = init blobs."""
    raw = path.read_bytes()
    execution = json.loads(raw).get("execution")
    programs = execution.get("programs") if isinstance(execution, dict) else None
    startup = execution.get("startup") if isinstance(execution, dict) else None
    if not isinstance(programs, dict) or not programs or not isinstance(startup, list):
        raise ValueError("strict inventory needs execution.programs and execution.startup")
    sha = re.compile(r"[0-9a-f]{64}")
    pins = []
    for name, row in sorted(programs.items()):
        if not isinstance(row, dict) or not STEP_PROGRAM.fullmatch(str(name).replace("/", "_")) \
                or row.get("source") not in ("captured", "loaded") or not sha.fullmatch(str(row.get("sha256"))):
            raise ValueError(f"strict inventory has a malformed stepping program: {name}")
        pins.append((str(name).replace("/", "_"), row["sha256"]))
    for row in startup:
        program = row.get("program") if isinstance(row, dict) else None
        if not isinstance(program, str) or STEP_PROGRAM.fullmatch(program) or not sha.fullmatch(str(row.get("sha256"))):
            raise ValueError("strict inventory has a malformed startup row")
        pins.append((program, row["sha256"]))
    return pins, {"file": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
                  "steps": [name for name, _ in pins[:len(programs)]], "startup": len(startup),
                  "startup_pins": sorted(pins[len(programs):])}


def strict_transpose(records: list[dict], out: Path, loaded, required_steps=frozenset(), init_roster=None) -> dict:
    """Any-kind transposing-fusion rule over every scanned executable, bound to the loaded blobs."""
    pins = sorted(loaded.items()) if isinstance(loaded, dict) else list(loaded)
    title = lambda rec: rec.get("entry") or Path(rec["path"]).name
    over, unresolved, rich, equal_native = {}, [], {}, {}
    for rec in records:
        if not rec.get("elfs"):
            continue  # NO_KERNEL entries hold no fusion (classified on their whole HLO)
        scan_file = out / f"hlo_scan_{_label(rec['path'])}.json"
        if rec.get("kinput_transpose_status", "").startswith("MEASURED_RICH") and scan_file.is_file():
            rich.setdefault(tuple(elf["sha256"] for elf in rec["elfs"]), []).append(title(rec))
            rows = [[row["fusion"], row["kind"], row["n_instr"]]
                    for row in json.loads(scan_file.read_text())["transpose_hero_fusions"] if row["n_instr"] > 500]
            if rows:
                over[title(rec)] = rows
        else:
            unresolved.append([title(rec), rec.get("kinput_transpose_status", "NO_HLO_SCAN")])
        if any(elf.get("callgraph_unknown") for elf in rec["elfs"]):
            unresolved.append([title(rec), "CALLGRAPH_UNKNOWN"])
    for rec in records:  # information only: a rich executable with the same native code is no proof for this blob's HLO
        if rec.get("elfs") and [title(rec), rec.get("kinput_transpose_status")] in unresolved:
            same = rich.get(tuple(elf["sha256"] for elf in rec["elfs"]))
            if same:
                equal_native[title(rec)] = same
    by_sha = {}
    for rec in records:
        if rec.get("elfs") or is_no_kernel(rec):
            by_sha.setdefault(rec.get("blob_sha256"), []).append(rec)
    missing, bound, named = [], {}, set()
    for name, sha in pins:
        hits = [rec for rec in by_sha.get(sha, []) if rec.get("program") in (None, name)]
        if not hits:
            missing.append([name, sha])
            continue
        named.update(rec["path"] for rec in hits)
        if STEP_PROGRAM.fullmatch(name):
            bound[name] = {"blob_sha256": sha, "entries": [title(rec) for rec in hits],
                           "kernels": sum(elf.get("kernels", 0) for elf in hits[0]["elfs"]),
                           "max_stack_B": max(elf["max_stack_B"] for elf in hits[0]["elfs"])}
    # Completeness of the pins: no AOT blob of this cache may be unnamed, no stepping program unpinned.
    unnamed = sorted(title(rec) for rec in records if rec.get("source_kind") == "aot" and rec["path"] not in named)
    unpinned = sorted(set(required_steps) - set(bound) - {name for name, _ in missing})
    # Init programs: the run proof's roster and the request's startup pins are two records of the same
    # model process and must name the same executables, whatever the cache still holds.
    init_pins = {(name, sha) for name, sha in pins if not STEP_PROGRAM.fullmatch(name)}
    init_gap = [] if init_roster is None else sorted(map(list, set(init_roster) - init_pins))
    init_extra = [] if init_roster is None else sorted(map(list, init_pins - set(init_roster)))
    failed = bool(over or unresolved or missing or unnamed or unpinned or init_gap or init_extra or not pins)
    return {"status": "FAIL" if failed else "PASS", "limit_hlo_instructions": 500, "kinds": "any",
            "transpose_fusion_over500": over, "unresolved": unresolved, "equal_native_code_not_accepted": equal_native,
            "loaded": bound, "loaded_pins": len(pins), "loaded_not_scanned": missing, "no_loaded_binding": not pins,
            "aot_not_loaded": unnamed, "steps_not_pinned": unpinned,
            "init_not_pinned": init_gap, "init_pinned_not_in_proof": init_extra,
            "init_roster": None if init_roster is None else len(init_roster)}


def scan_executable(entry: Executable, out: Path, db: Path) -> dict:
    import zstandard
    from gpuwrf.runtime import aot_executable as ax, aot_slim_module as asm
    blob = entry.path.read_bytes()
    if entry.kind == "jax_cache":
        blob = zstandard.ZstdDecompressor().decompress(blob, max_output_size=1 << 33)[4:]
    label = _label(entry.path)
    rec = {"entry": entry.path.name, "path": str(entry.path), "source_kind": entry.kind,
           "program": entry.program, "aliases": list(entry.aliases),
           "format": ax._gpu_blob_format(blob), "blob_sha256": hashlib.sha256(blob).hexdigest(), "elfs": []}
    if rec["format"] not in (ax.GPU_THUNK_FORMAT, ax.GPU_LEGACY_FORMAT):
        raise ValueError(f"not a supported serialized GPU executable: {entry.path}")
    native = _record(blob, 2, ax, asm) if rec["format"] == ax.GPU_THUNK_FORMAT else blob
    for i, cubin in enumerate(_elfs(native)):
        cp = out / f"{label}_e{i}.cubin"
        cp.write_bytes(cubin)
        try:
            rows = checked_resource_rows(_scanner("cubin_scan").scan(cp))
            (out / f"cubin_scan_{label}_e{i}.json").write_text(json.dumps(rows, indent=1, allow_nan=False) + "\n")
            rec["elfs"].append({"elf": i, "sha256": hashlib.sha256(cubin).hexdigest(), "kernels": len(rows),
                "max_stack_B": max(row["stack"] for row in rows),
                "stack_over256": [(row["kernel"][:100], row["stack"]) for row in rows if row["stack"] > 256],
                "root_callers_over1k": [(row["kernel"], row["sass"], row["calls"])
                                       for row in rows if row["sass"] > 1000 and row["calls"]],
                "nonleaf_over1k": [dict(callee, kernel=row["kernel"]) for row in rows for callee in row["nonleaf_over1k"]],
                "callgraph_unknown": [dict(item, kernel=row["kernel"]) for row in rows for item in row["callgraph_unknown"]]})
        finally:
            cp.unlink(missing_ok=True)
    if not rec["elfs"]:
        if entry.kind != "jax_cache":
            raise ValueError(f"no native CUDA ELF in executable: {entry.path}")
        try:
            ops = classify_no_kernel(_optimized_hlo(blob, ax, asm), hlo_proto_opcodes(_optimized_hlo_proto(blob, ax, asm), ax))
        except Exception as exc:
            raise ValueError(f"no native CUDA ELF in executable: {entry.path} ({type(exc).__name__}: {exc})") from exc
        rec.update(kernel_class="NO_KERNEL", no_kernel_hlo_ops=dict(sorted(ops.items())),
                   kinput_transpose_status="NO_KERNEL_IDENTITY_HLO", kinput_transpose_over500=[])
        return rec
    rec["kernel_class"] = "KERNEL"
    try:
        text = _optimized_hlo(blob, ax, asm)
        if re.search(r"%?slim\.(?:zero|convert|out|root)[.\s=]", text):
            rec.update(kinput_transpose_status="UNKNOWN_AOT_METADATA", kinput_transpose_over500=None)
        else:
            hlo = _scanner("hlo_scan").scan_text(text)
            (out / f"hlo_scan_{label}.json").write_text(json.dumps(hlo, indent=1, allow_nan=False) + "\n")
            rec["kinput_transpose_over500"] = [(t.get("name") or t.get("fusion"), t["n_instr"])
                for t in hlo["transpose_hero_fusions"] if t["kind"] == "kInput" and t["n_instr"] > 500]
            rec["kinput_transpose_status"] = "MEASURED_RICH_JIT_HLO" if entry.kind == "jax_cache" else "MEASURED_RICH_AOT_HLO"
    except Exception as exc:
        rec["hlo_error"] = f"{type(exc).__name__}: {exc}"
        rec["kinput_transpose_over500"] = None
        rec["kinput_transpose_status"] = "UNKNOWN_HLO_ERROR"
    return rec


def run_gate(cache: Path, out: Path, pattern=DEFAULT_JIT_GLOB, run_proof=None, scanner=scan_executable,
             *, strict_loaded=None):
    # A refusal must not leave a previous passing verdict at the requested path.
    (out / "wave_gate.json").unlink(missing_ok=True)
    if strict_loaded is not None and pattern not in (DEFAULT_JIT_GLOB, "*"):
        raise ValueError("strict mode scans every JAX-cache executable: no JIT glob")
    entries = discover(cache, pattern) if strict_loaded is None else discover(cache, "*", aux_aot=True)
    required = {entry.program for entry in entries if entry.kind == "aot"}
    # Standard wave layout: WAVE/cache/jax and WAVE/runs/CASE/wrfout/proofs.
    # Use producer inventories by default when present, so deleting an entire
    # child directory cannot turn the gate into an apparent root-only PASS.
    proofs = [Path(run_proof)] if run_proof else sorted((cache.parent.parent / "runs").glob("*/wrfout/proofs/nested_pipeline_run.json"))
    for proof in proofs:
        required |= proof_programs(proof)
    init_roster = None
    if strict_loaded is not None and proofs:
        # With a run proof the init pins are checked against the model process's own roster; every
        # proof must carry one, so a caller cannot get a verdict that skips the init programs.
        init_roster = set().union(*(proof_init_kernels(proof) for proof in proofs))
    out.mkdir(parents=True, exist_ok=True)
    db = out / "empty_timing.sqlite"
    with sqlite3.connect(db) as connection:
        connection.execute("create table if not exists StringIds(id integer,value text)")
        connection.execute("create table if not exists CUPTI_ACTIVITY_KIND_KERNEL(shortName integer,start integer,end integer,gridX integer)")
    try:
        records = [scanner(entry, out, db) for entry in entries]
        assert_coverage(entries, records, required)
    finally:
        db.unlink(missing_ok=True)
    # Identical native code is not proof of identical optimized-HLO counts.
    # Compact AOT metadata remains UNKNOWN even if another JIT has the same ELF.
    no_kernel = [rec for rec in records if is_no_kernel(rec)]
    no_kernel_ops = sum((Counter(rec["no_kernel_hlo_ops"]) for rec in no_kernel), Counter())
    no_measured_kernels = len(no_kernel) == len(records)  # only kernel-free entries: nothing was measured -> FAIL
    hard = any(elf["stack_over256"] for rec in records for elf in rec["elfs"])
    conservative = any(elf["nonleaf_over1k"] for rec in records for elf in rec["elfs"]) or any(rec.get("kinput_transpose_over500") for rec in records)
    unknown_native = any(elf.get("callgraph_unknown") for rec in records for elf in rec["elfs"])
    unknown_hlo = any(rec.get("kinput_transpose_status", "").startswith("UNKNOWN") for rec in records)
    verdict = "FAIL" if hard or conservative or no_measured_kernels else ("INCOMPLETE" if unknown_native or unknown_hlo else "PASS")
    strict = None if strict_loaded is None else strict_transpose(
        records, out, strict_loaded, {name for name in required if STEP_PROGRAM.fullmatch(name)}, init_roster)
    if strict is not None:
        if strict["status"] == "FAIL":
            verdict = "FAIL"
        # Every unknown is a strict failure, so a strict pass leaves nothing INCOMPLETE.
        strict["e41_strict_gate"] = "PASS" if verdict == "PASS" else "FAIL"
    gate = {"cache": str(cache), "entries": records, "n_entries": len(records), "e41_gate": verdict,
            "n_no_kernel": len(no_kernel), "no_kernel_hlo_ops": dict(sorted(no_kernel_ops.items())),
            "no_kernel_entries": [rec["entry"] if "entry" in rec else rec["path"] for rec in no_kernel],
            "no_measured_kernels": no_measured_kernels,
            "hard_stack_gate": "FAIL" if hard else "PASS", "conservative_flags": bool(conservative),
            "coverage": {"status": "PASS", "aot_programs": sorted({entry.program for entry in entries if entry.kind == "aot"}),
                         "required_run_programs": sorted(required), "run_proofs": [str(p) for p in proofs],
                         "n_discovered": len(entries), "n_scanned": len(records)}}
    if strict is not None:
        gate["strict_transpose"] = strict
    (out / "wave_gate.json").write_text(json.dumps(gate, indent=1, allow_nan=False))
    return gate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("module_glob", nargs="?", default=DEFAULT_JIT_GLOB)
    parser.add_argument("--run-proof", type=Path)
    parser.add_argument("--strict-transpose", action="store_true",
                        help="fail on any transposing fusion body above 500 HLO instructions of any kind, and on anything unmeasured")
    parser.add_argument("--strict-loaded", action="append", default=[], metavar="NAME=BLOB_SHA256",
                        help="serialized executable the model process loaded before its first forecast step (repeatable)")
    parser.add_argument("--strict-inventory", type=Path,
                        help="PRESTEP_E41_INPUT.json of the model process: execution.programs and execution.startup")
    args = parser.parse_args(argv)
    loaded, inventory = [], None
    for item in args.strict_loaded:
        name, _, sha = item.partition("=")
        if not name or not re.fullmatch(r"[0-9a-f]{64}", sha) or (name, sha) in loaded:
            parser.error(f"invalid --strict-loaded: {item}")
        loaded.append((name, sha))
    if args.strict_inventory:
        try:
            pins, inventory = load_inventory(args.strict_inventory)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        loaded += pins
    if bool(loaded) != args.strict_transpose:
        parser.error("--strict-transpose needs --strict-loaded or --strict-inventory, and the reverse")
    if args.strict_inventory and not args.run_proof:
        parser.error("--strict-inventory needs --run-proof: the request's stepping programs are checked against it")
    if Path("/tmp/wrf_gpu2_quiet").exists():
        raise SystemExit("QUIET")
    if os.environ.get("JAX_PLATFORMS") != "cpu":
        raise SystemExit("wave_cubin_gate is CPU-only: set JAX_PLATFORMS=cpu")
    if args.strict_transpose:
        gate = run_gate(args.cache, args.out, args.module_glob, args.run_proof, strict_loaded=loaded)
        if inventory is not None:
            gate["strict_transpose"]["inventory"] = inventory
            (args.out / "wave_gate.json").write_text(json.dumps(gate, indent=1, allow_nan=False))
        print("STRICT", gate["strict_transpose"]["e41_strict_gate"], "| transposing fusions >500 (any kind)",
              gate["strict_transpose"]["transpose_fusion_over500"], "| unresolved", gate["strict_transpose"]["unresolved"],
              "| loaded not scanned", gate["strict_transpose"]["loaded_not_scanned"], flush=True)
    else:
        gate = run_gate(args.cache, args.out, args.module_glob, args.run_proof)
    print("E41", gate.get("e41_gate", gate["hard_stack_gate"]), "| STACK>256", gate["hard_stack_gate"], "| callee/HLO flags", gate["conservative_flags"],
          "| entries", gate["n_entries"], "| NO_KERNEL", gate.get("n_no_kernel", 0), "| AOT programs", gate["coverage"]["aot_programs"], flush=True)
    if args.strict_transpose:
        return 0 if gate["strict_transpose"]["e41_strict_gate"] == "PASS" else 2
    return 0 if gate.get("e41_gate", gate["hard_stack_gate"]) == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
