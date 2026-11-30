"""Strict any-kind transposing-fusion rule of the E41 gate (v0.5.3 B1, small-grid surface layouts).

The standard gate counts only kInput bodies. The oversized surface Exner body of the nine-nest
d05/d06 programs is kInput on the GPU build (564/522) and kLoop in the deviceless build (572/522),
and a producer-chain classifier lets a 506-instruction body through when one ``copy`` sits between
``power`` and ``slice`` (merge critic, 28 Nov 2026). The strict rule therefore does not classify.

The executable blob, its CUDA ELF extraction and the HLO scanner are real; only the optimized-HLO
text and the disassembler rows are supplied by the test.
"""
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts/wave_cubin_gate.py"
spec = importlib.util.spec_from_file_location("e41_gate_strict_tested", SCRIPT)
gate = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = gate
spec.loader.exec_module(gate)
ADD = Path(__file__).with_name("fixtures") / "e41" / "g0_add.jaxcache.zst"
ADD_NAME = "jit_add-a3b990826d388b0552d93d29143635135d533a4777fde07ea1facf8576ca90fd-cache"
VOLUME, PLANE, ROOT = "f32[51,54,44]", "f32[51,54,1]", "f32[44,51,54]"


def exner_body(name, extra, copy=False):
    """The critic's body: transpose, ``extra`` adds, scale, power, optional copy, lowest-level slice."""
    lines = [f"%{name} {{", f"  %param = {ROOT} parameter(0)",
             f"  %trans = {VOLUME} transpose(%param), dimensions={{1,2,0}}"]
    previous = "%trans"
    for i in range(extra):
        lines.append(f"  %extra.{i} = {VOLUME} add({previous}, %trans)")
        previous = f"%extra.{i}"
    lines += [f"  %scale = {VOLUME} multiply(%trans, {previous})", f"  %exner = {VOLUME} power(%scale, %trans)"]
    if copy:
        lines.append(f"  %layout_copy = {VOLUME} copy(%exner)")
    producer = "%layout_copy" if copy else "%exner"
    return lines + [f"  ROOT %near_surface = {PLANE} slice({producer}), slice={{[0:51], [0:54], [0:1]}}", "}"]


def plain_body(name, n_instr):
    lines = [f"%{name} {{", f"  %param = {ROOT} parameter(0)"]
    previous = "%param"
    for i in range(n_instr - 2):
        lines.append(f"  %sum.{i} = {ROOT} add({previous}, %param)")
        previous = f"%sum.{i}"
    return lines + [f"  ROOT %result = {ROOT} negate({previous})", "}"]


def module(*bodies):
    """bodies: (kind, lines). Instruction counts include the parameter and the root."""
    text = ["HloModule jit_fused_jit", ""]
    calls = []
    for index, (kind, lines) in enumerate(bodies):
        text += lines
        shape = PLANE if "near_surface" in lines[-2] else ROOT
        calls.append(f"  %fusion.{index} = {shape} fusion(%in), kind={kind}, calls={lines[0].split()[0]}")
    text += ["ENTRY %main {", f"  %in = {ROOT} parameter(0)", *calls,
             f"  ROOT %out = ({ROOT}) tuple(%in)", "}"]
    return "\n".join(text) + "\n"


def body_size(lines):
    return len(lines) - 2


@pytest.fixture
def real_blob_cache(tmp_path, monkeypatch):
    scanner = gate._scanner

    class Native:
        @staticmethod
        def scan(path):
            return [{"kernel": "loop_add_fusion", "stack": 160, "sass": 12, "calls": 0, "callees": 0,
                     "nonleaf_over1k": [], "callgraph_unknown": []}]

    monkeypatch.setattr(gate, "_scanner", lambda name: Native if name == "cubin_scan" else scanner(name))
    cache = tmp_path / "cache"
    cache.mkdir()
    shutil.copyfile(ADD, cache / ADD_NAME)
    sha = gate.run_gate(cache, tmp_path / "plain", "*")["entries"][0]["blob_sha256"]

    def run(text, loaded="same", out="strict"):
        monkeypatch.setattr(gate, "_optimized_hlo", lambda *a: text)
        return gate.run_gate(cache, tmp_path / out, "*",
                             strict_loaded={"fused_d02": sha} if loaded == "same" else loaded)

    return run, cache, sha


def test_default_mode_has_no_strict_block(tmp_path, real_blob_cache, monkeypatch):
    run, cache, _ = real_blob_cache
    text = module(("kLoop", exner_body("fused_computation", 567)))  # 572 instructions, kLoop
    monkeypatch.setattr(gate, "_optimized_hlo", lambda *a: text)
    result = gate.run_gate(cache, tmp_path / "default", "*")
    assert "strict_transpose" not in result and result["e41_gate"] == "PASS"  # the soft spot of the standard rule
    assert result["entries"][0]["kinput_transpose_over500"] == []


def test_deviceless_control_form_572_522_fails(real_blob_cache):
    run, _, sha = real_blob_cache
    d05, d06 = exner_body("fused_computation", 567), exner_body("fused_computation.1", 517)
    assert (body_size(d05), body_size(d06)) == (572, 522)
    result = run(module(("kLoop", d05), ("kLoop", d06)))
    strict = result["strict_transpose"]
    assert result["e41_gate"] == "FAIL" and strict["status"] == "FAIL" and result["hard_stack_gate"] == "PASS"
    assert strict["transpose_fusion_over500"] == {ADD_NAME: [["fusion.0", "kLoop", 572], ["fusion.1", "kLoop", 522]]}
    assert strict["loaded"]["fused_d02"]["blob_sha256"] == sha and not strict["unresolved"]


def test_live_control_form_kinput_fails_both_rules(real_blob_cache):
    run, _, _ = real_blob_cache
    result = run(module(("kInput", exner_body("fused_computation", 559)), ("kInput", exner_body("fused_computation.1", 517))))
    assert [tuple(row) for row in result["entries"][0]["kinput_transpose_over500"]] == [("fusion.0", 564), ("fusion.1", 522)]
    assert result["e41_gate"] == "FAIL"
    assert [row[2] for row in result["strict_transpose"]["transpose_fusion_over500"][ADD_NAME]] == [564, 522]


@pytest.mark.parametrize(("copy", "size"), [(False, 505), (True, 506)])
def test_critic_counterexample_stops_with_and_without_the_copy(real_blob_cache, copy, size):
    run, _, _ = real_blob_cache
    body = exner_body("fused_computation", 500, copy=copy)
    assert body_size(body) == size
    result = run(module(("kLoop", body)))
    assert result["e41_gate"] == "FAIL"
    assert result["strict_transpose"]["transpose_fusion_over500"] == {ADD_NAME: [["fusion.0", "kLoop", size]]}


def test_clean_candidate_form_passes(real_blob_cache):
    run, _, sha = real_blob_cache
    # Candidate form: the largest transposing body is 408; a larger body without transpose is not this rule's business.
    result = run(module(("kInput", exner_body("fused_computation", 403)), ("kLoop", plain_body("fused_computation.1", 900)),
                        ("kLoop", exner_body("fused_computation.2", 495))))
    strict = result["strict_transpose"]
    assert result["e41_gate"] == "PASS" and strict["status"] == "PASS"
    assert strict["transpose_fusion_over500"] == {} and strict["unresolved"] == [] and strict["loaded_not_scanned"] == []
    assert strict["loaded"] == {"fused_d02": {"blob_sha256": sha, "entries": [ADD_NAME], "kernels": 1, "max_stack_B": 160}}
    assert strict["equal_native_code_not_accepted"] == {} and strict["aot_not_loaded"] == [] and strict["steps_not_pinned"] == []


def test_limit_is_exclusive_at_500(real_blob_cache):
    run, _, _ = real_blob_cache
    assert run(module(("kLoop", exner_body("fused_computation", 495))))["strict_transpose"]["status"] == "PASS"  # 500
    assert run(module(("kLoop", exner_body("fused_computation", 496))), out="over")["strict_transpose"]["status"] == "FAIL"


@pytest.mark.parametrize("loaded", [{}, {"fused_d02": "0" * 64}])
def test_clean_program_without_the_loaded_blob_fails(real_blob_cache, loaded):
    run, _, sha = real_blob_cache
    result = run(module(("kLoop", exner_body("fused_computation", 100))), loaded=loaded)
    strict = result["strict_transpose"]
    assert result["e41_gate"] == "FAIL" and strict["transpose_fusion_over500"] == {}
    assert strict["no_loaded_binding"] is (not loaded) and strict["loaded_not_scanned"] == [list(i) for i in loaded.items()]


def test_one_of_two_loaded_programs_missing_fails(real_blob_cache):
    run, _, sha = real_blob_cache
    strict = run(module(("kLoop", exner_body("fused_computation", 100))),
                 loaded={"fused_d02": sha, "d01": "1" * 64})["strict_transpose"]
    assert strict["status"] == "FAIL" and strict["loaded_not_scanned"] == [["d01", "1" * 64]] and set(strict["loaded"]) == {"fused_d02"}


def test_unmeasured_hlo_is_a_failure_not_incomplete(real_blob_cache):
    run, _, _ = real_blob_cache
    compact = module(("kLoop", exner_body("fused_computation", 10))).replace("%extra.0 =", "%slim.zero.0 =")
    result = run(compact)
    assert result["entries"][0]["kinput_transpose_status"] == "UNKNOWN_AOT_METADATA"
    assert result["e41_gate"] == "FAIL" and result["strict_transpose"]["unresolved"] == [[ADD_NAME, "UNKNOWN_AOT_METADATA"]]


def test_missing_scan_file_is_unresolved(tmp_path):
    record = {"entry": "x-cache", "path": str(tmp_path / "x-cache"), "blob_sha256": "2" * 64, "program": None,
              "kinput_transpose_status": "MEASURED_RICH_JIT_HLO",
              "elfs": [{"sha256": "a" * 64, "kernels": 3, "max_stack_B": 32, "callgraph_unknown": []}]}
    strict = gate.strict_transpose([record], tmp_path, {"fused_d02": "2" * 64})
    assert strict["status"] == "FAIL" and strict["unresolved"] == [["x-cache", "MEASURED_RICH_JIT_HLO"]]


def test_unknown_callgraph_and_foreign_program_name(tmp_path):
    path = tmp_path / "aot/tag/d01/root.xlaexec"
    record = {"entry": path.name, "path": str(path), "blob_sha256": "3" * 64, "program": "d01",
              "kinput_transpose_status": "MEASURED_RICH_AOT_HLO",
              "elfs": [{"sha256": "a" * 64, "kernels": 3, "max_stack_B": 32, "callgraph_unknown": [{"kernel": "k"}]}]}
    (tmp_path / f"hlo_scan_{gate._label(path)}.json").write_text(json.dumps({"transpose_hero_fusions": []}))
    strict = gate.strict_transpose([record], tmp_path, {"fused_d02": "3" * 64})
    # The blob belongs to d01: it cannot stand in for the loaded fused/d02 program.
    assert strict["unresolved"] == [[path.name, "CALLGRAPH_UNKNOWN"]] and strict["loaded_not_scanned"] == [["fused_d02", "3" * 64]]


def test_cli_pairs_the_flags_and_exits_nonzero(real_blob_cache, tmp_path, monkeypatch):
    run, cache, sha = real_blob_cache
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setattr(gate, "_optimized_hlo", lambda *a: module(("kLoop", exner_body("fused_computation", 500, copy=True))))
    for argv in (["--strict-transpose"], ["--strict-loaded", f"fused_d02={sha}"],
                 ["--strict-transpose", "--strict-loaded", "fused_d02=abc"]):
        with pytest.raises(SystemExit) as refused:
            gate.main([str(cache), str(tmp_path / "cli"), "*", *argv])
        assert refused.value.code == 2
    strict_args = ["--strict-transpose", "--strict-loaded", f"fused_d02={sha}"]
    assert gate.main([str(cache), str(tmp_path / "cli"), "*", *strict_args]) == 2
    assert json.loads((tmp_path / "cli/wave_gate.json").read_text())["strict_transpose"]["status"] == "FAIL"
    assert gate.main([str(cache), str(tmp_path / "cli-default"), "*"]) == 0  # the standard rule alone lets it through
    monkeypatch.setattr(gate, "_optimized_hlo", lambda *a: module(("kLoop", exner_body("fused_computation", 100))))
    assert gate.main([str(cache), str(tmp_path / "cli-clean"), "*", *strict_args]) == 0


# --- Delta 1 of the merge critic: production AOT blobs are compact, helpers and init programs must be covered.

IDENTITY = Path(__file__).with_name("fixtures") / "e41" / "g0_identity_convert.jaxcache.zst"
CONVERT_NAME = "jit_convert_element_type-1f92d308a67ddf22f87c07430dc982a808f2090560669a643951fd7fc07bca9e-cache"
CLEAN = module(("kLoop", exner_body("fused_computation", 100)))
COMPACT = CLEAN.replace("%extra.0 =", "%slim.zero.0 =")


def aot_copy(cache, program, mutate=False):
    """The same serialized executable as a production AOT blob (raw bytes, no JAX-cache framing)."""
    import zstandard
    blob = bytearray(zstandard.ZstdDecompressor().decompress(ADD.read_bytes(), max_output_size=1 << 33)[4:])
    if mutate:  # one byte inside the CUDA ELF image, behind its tables: other native code, same structure
        blob[len(blob) - 9] ^= 1
    path = cache / "aot/tag" / program / "k_cheap.xlaexec"
    path.parent.mkdir(parents=True)
    path.write_bytes(bytes(blob))
    return gate.hashlib.sha256(bytes(blob)).hexdigest()


def identity_blob():
    import zstandard
    return zstandard.ZstdDecompressor().decompress(IDENTITY.read_bytes(), max_output_size=1 << 33)[4:]


def texts(monkeypatch, *sequence, repeat=None):
    """Optimized-HLO text per kernel executable, in scan order (JAX-cache entries by name, then AOT blobs by path).
    The kernel-less identity helper keeps its real HLO."""
    queue, real, identity = iter(sequence), gate._optimized_hlo, identity_blob()
    monkeypatch.setattr(gate, "_optimized_hlo",
                        lambda blob, ax, asm: real(blob, ax, asm) if blob == identity else (repeat or next(queue)))


def test_compact_aot_blob_fails_even_with_equal_native_code_in_a_clean_rich_executable(real_blob_cache, tmp_path, monkeypatch):
    """Equal CUDA ELF images do not bind the rich executable's HLO to the blob the model loads (merge critic, delta 2)."""
    _, cache, jit_sha = real_blob_cache
    aot_sha = aot_copy(cache, "fused_d02")
    texts(monkeypatch, CLEAN, COMPACT)
    result = gate.run_gate(cache, tmp_path / "equal-native", strict_loaded=[("fused_d02", aot_sha)])
    strict = result["strict_transpose"]
    assert [r["kinput_transpose_status"] for r in result["entries"]] == ["MEASURED_RICH_JIT_HLO", "UNKNOWN_AOT_METADATA"]
    assert [e["sha256"] for e in result["entries"][0]["elfs"]] == [e["sha256"] for e in result["entries"][1]["elfs"]]
    assert strict["status"] == "FAIL" and strict["e41_strict_gate"] == "FAIL" and result["e41_gate"] == "FAIL"
    assert strict["unresolved"] == [["k_cheap.xlaexec", "UNKNOWN_AOT_METADATA"]]
    assert strict["equal_native_code_not_accepted"] == {"k_cheap.xlaexec": [ADD_NAME]} and strict["transpose_fusion_over500"] == {}


def test_rich_aot_blob_is_judged_on_its_own_hlo(real_blob_cache, tmp_path, monkeypatch):
    _, cache, _ = real_blob_cache
    aot_sha = aot_copy(cache, "fused_d02")
    texts(monkeypatch, CLEAN, CLEAN)
    clean = gate.run_gate(cache, tmp_path / "rich-clean", strict_loaded=[("fused_d02", aot_sha)])
    assert clean["entries"][1]["kinput_transpose_status"] == "MEASURED_RICH_AOT_HLO"
    assert clean["strict_transpose"]["e41_strict_gate"] == "PASS" and clean["e41_gate"] == "PASS"
    # The rich JIT of the same native code is clean, the loaded blob's own HLO is not: the blob decides.
    texts(monkeypatch, CLEAN, module(("kInput", exner_body("fused_computation", 559))))
    dirty = gate.run_gate(cache, tmp_path / "rich-dirty", strict_loaded=[("fused_d02", aot_sha)])
    assert dirty["strict_transpose"]["transpose_fusion_over500"] == {"k_cheap.xlaexec": [["fusion.0", "kInput", 564]]}
    assert dirty["strict_transpose"]["e41_strict_gate"] == "FAIL"


LIVE = Path(__file__).with_name("fixtures") / "e41" / "v051_nine_nest_live_gate_records.json"


def live_case(tmp_path, name, *, bodies_in_rich_scan, rich_export=None):
    """Records of the real live v0.5.1 nine-nest cache: two rich JIT entries, two compact AOT blobs with the
    same ELF sha256. The scan files of that run are gone, so the rows come from its own kInput list."""
    records = json.loads(LIVE.read_text())["entries"]
    out = tmp_path / name
    out.mkdir()
    for rec in records:
        rows = [{"fusion": fusion, "kind": "kInput", "n_instr": size} for fusion, size in rec["kinput_transpose_over500"] or []]
        if rec["source_kind"] == "aot":
            if rich_export is None:
                continue  # production export: compact HLO, no scan
            rec["kinput_transpose_status"] = "MEASURED_RICH_AOT_HLO"
            rows = [{"fusion": "loop_add_compare_divide_power_select_fusion", "kind": "kInput", "n_instr": 564},
                    {"fusion": "loop_add_compare_divide_power_select_fusion.1", "kind": "kInput", "n_instr": 522}] \
                if rich_export == "bodies" and rec["program"] == "fused_d02" else []
        elif not bodies_in_rich_scan:
            rows = []
        (out / f"hlo_scan_{gate._label(rec['path'])}.json").write_text(json.dumps({"transpose_hero_fusions": rows}))
    pins = [(rec["program"], rec["blob_sha256"]) for rec in records if rec["source_kind"] == "aot"]
    return gate.strict_transpose(records, out, pins, {"d01", "fused_d02"}), records


def test_live_564_522_case_fails_as_recorded(tmp_path):
    strict, records = live_case(tmp_path, "recorded", bodies_in_rich_scan=True)
    fused_jit, = (r["entry"] for r in records if r["entry"].startswith("jit_fused_jit"))
    assert strict["status"] == "FAIL"
    assert strict["transpose_fusion_over500"] == {fused_jit: [
        ["loop_add_compare_divide_power_select_fusion", "kInput", 564],
        ["loop_add_compare_divide_power_select_fusion.1", "kInput", 522]]}
    assert [status for _, status in strict["unresolved"]] == ["UNKNOWN_AOT_METADATA"] * 2


def test_live_564_522_case_cannot_pass_through_a_rich_scan_without_the_bodies(tmp_path):
    """Mandatory regression (merge critic, delta 2): same blob and ELF pins, a rich scan that lacks the two
    bodies. The compact blobs the model loads stay unmeasured, so the verdict must be FAIL."""
    strict, records = live_case(tmp_path, "counter", bodies_in_rich_scan=False)
    assert strict["transpose_fusion_over500"] == {}
    assert strict["status"] == "FAIL" and len(strict["unresolved"]) == 2
    assert set(strict["equal_native_code_not_accepted"]) == {r["entry"] for r in records if r["source_kind"] == "aot"}
    assert set(strict["loaded"]) == {"d01", "fused_d02"} and strict["aot_not_loaded"] == [] and strict["steps_not_pinned"] == []


def test_live_case_with_rich_export_is_decided_by_the_loaded_blobs(tmp_path):
    dirty, records = live_case(tmp_path, "rich-bodies", bodies_in_rich_scan=False, rich_export="bodies")
    fused_blob, = (r["entry"] for r in records if r["source_kind"] == "aot" and r["program"] == "fused_d02")
    assert dirty["status"] == "FAIL" and list(dirty["transpose_fusion_over500"]) == [fused_blob] and dirty["unresolved"] == []
    clean, _ = live_case(tmp_path, "rich-clean", bodies_in_rich_scan=False, rich_export="clean")
    assert clean["status"] == "PASS" and clean["unresolved"] == [] and clean["equal_native_code_not_accepted"] == {}


def test_compact_aot_blob_without_any_rich_executable_is_unresolved(real_blob_cache, tmp_path, monkeypatch):
    _, cache, _ = real_blob_cache
    aot_sha = aot_copy(cache, "fused_d02")
    (cache / ADD_NAME).unlink()
    shutil.copyfile(IDENTITY, cache / CONVERT_NAME)
    texts(monkeypatch, COMPACT)
    result = gate.run_gate(cache, tmp_path / "no-rich", strict_loaded=[("fused_d02", aot_sha)])
    assert result["strict_transpose"]["unresolved"] == [["k_cheap.xlaexec", "UNKNOWN_AOT_METADATA"]]
    assert result["e41_gate"] == "FAIL" and result["strict_transpose"]["equal_native_code_not_accepted"] == {}


def test_strict_mode_scans_helpers_and_init_programs_the_default_skips(real_blob_cache, tmp_path, monkeypatch):
    _, cache, jit_sha = real_blob_cache
    shutil.copyfile(IDENTITY, cache / CONVERT_NAME)  # helper JIT outside the default glob (kernel-less identity)
    shutil.copyfile(ADD, cache / "jit_solve_rrtmg_lw_column-0000-cache")  # helper JIT with kernels
    init_sha = aot_copy(cache, "init_solve_rrtmg_lw_column")
    assert init_sha == jit_sha  # same serialized executable, here as an init AOT program
    texts(monkeypatch, repeat=CLEAN)
    with pytest.raises(ValueError, match="no stepping executable entries"):
        gate.discover(cache)  # none of these is a stepping JIT or a stepping AOT program for the default gate
    result = gate.run_gate(cache, tmp_path / "all", strict_loaded=[("jit_add", jit_sha)])
    names = {r["entry"] for r in result["entries"]}
    assert names == {ADD_NAME, CONVERT_NAME, "jit_solve_rrtmg_lw_column-0000-cache", "k_cheap.xlaexec"}
    assert result["coverage"]["aot_programs"] == ["init_solve_rrtmg_lw_column"] and result["n_no_kernel"] == 1
    with pytest.raises(ValueError, match="no JIT glob"):
        gate.run_gate(cache, tmp_path / "glob", "jit_add*", strict_loaded=[("jit_add", jit_sha)])


REAL_REQUEST = Path(__file__).with_name("fixtures") / "e41" / "k1_prestep_request_execution.json"


def request_file(tmp_path, programs, startup):
    path = tmp_path / f"PRESTEP_E41_INPUT.{len(list(tmp_path.glob('PRESTEP_E41_INPUT.*')))}.json"
    path.write_text(json.dumps({"execution": {"programs": programs, "startup": startup}}))
    return path


def test_reader_takes_the_real_prestep_request_of_the_package_chain():
    real = json.loads(REAL_REQUEST.read_text())["execution"]
    pins, summary = gate.load_inventory(REAL_REQUEST)
    assert summary["steps"] == ["d01", "fused_d02"] and summary["startup"] == len(real["startup"]) == 18
    assert pins[:2] == [("d01", real["programs"]["d01"]["sha256"]), ("fused_d02", real["programs"]["fused/d02"]["sha256"])]
    assert {name for name, _ in pins[2:]} == {"init_solve_rrtmg_lw_column", "init_solve_rrtmg_sw_column"}
    assert len({sha for _, sha in pins}) == 20


def proof_file(tmp_path, init_rows, name="PRESTEP_NATIVE_INVENTORY.json"):
    """Run proof as the prestep writes it: stepping roster plus the product's InitKernelCache.events rows."""
    path = tmp_path / name
    data = {"metadata": {"nested_aot": {"domains": {"d01": {}, "fused/d02": {}}}}}
    if init_rows is not None:
        data["metadata"]["init_kernels"] = [
            {"kernel": kernel, "hlo_sha256": "6" * 64, "hit": False, "status": {"aot_written": True, "blob_sha256": sha}}
            for kernel, sha in init_rows]
    path.write_text(json.dumps(data))
    return path


INIT = "init_solve_rrtmg_lw_column"


@pytest.fixture
def prestep_cache(real_blob_cache, tmp_path, monkeypatch):
    _, cache, _ = real_blob_cache
    shutil.copyfile(IDENTITY, cache / CONVERT_NAME)  # kernel-less helper JIT: scanned, classified, no fusion
    sha = {name: aot_copy(cache, name) for name in ("d01", "fused_d02", INIT)}
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    steps = {"d01": {"sha256": sha["d01"], "source": "captured"}, "fused/d02": {"sha256": sha["fused_d02"], "source": "captured"}}
    init = [{"program": INIT, "sha256": sha[INIT], "path": "unused"}]
    proof = proof_file(tmp_path, [(INIT, sha[INIT])])

    def cli(out, programs, startup, proof=proof):
        texts(monkeypatch, repeat=CLEAN)  # rich export: every AOT blob carries its own readable HLO
        argv = [str(cache), str(tmp_path / out), "--strict-transpose", "--strict-inventory",
                str(request_file(tmp_path, programs, startup))] + (["--run-proof", str(proof)] if proof else [])
        rc = gate.main(argv)
        return rc, json.loads((tmp_path / out / "wave_gate.json").read_text())["strict_transpose"]

    return cli, cache, steps, init, sha


def test_request_must_pin_the_complete_set_of_steps_and_init_programs(prestep_cache, tmp_path):
    cli, cache, steps, init, sha = prestep_cache
    rc, strict = cli("complete", steps, init)
    assert rc == 0 and strict["e41_strict_gate"] == "PASS" and strict["loaded_pins"] == 3 and strict["init_roster"] == 1
    assert strict["aot_not_loaded"] == [] and strict["steps_not_pinned"] == [] and strict["unresolved"] == []
    assert strict["init_not_pinned"] == [] and strict["init_pinned_not_in_proof"] == []
    assert strict["inventory"]["steps"] == ["d01", "fused_d02"] and strict["inventory"]["startup"] == 1
    # The critic's truncations: a request without d01, and one without the init pins, must not pass.
    rc, strict = cli("no-d01", {"fused/d02": steps["fused/d02"]}, init)
    assert rc == 2 and strict["steps_not_pinned"] == ["d01"] and strict["aot_not_loaded"] == ["k_cheap.xlaexec"]
    rc, strict = cli("no-init", steps, [])
    assert rc == 2 and strict["aot_not_loaded"] == ["k_cheap.xlaexec"] and strict["init_not_pinned"] == [[INIT, sha[INIT]]]
    # An init program the model process reached that is not among the scanned blobs stops the arm.
    rc, strict = cli("unscanned-init", steps, init + [{"program": "init_solve_rrtmg_sw_column", "sha256": "4" * 64, "path": "u"}])
    assert rc == 2 and strict["loaded_not_scanned"] == [["init_solve_rrtmg_sw_column", "4" * 64]]
    assert strict["init_pinned_not_in_proof"] == [["init_solve_rrtmg_sw_column", "4" * 64]]
    with pytest.raises(SystemExit) as refused:  # no independent roster, no verdict
        cli("no-proof", steps, init, proof=None)
    assert refused.value.code == 2


def test_missing_init_pin_is_caught_when_its_blob_is_gone_with_the_sidecar_left(prestep_cache, tmp_path):
    """Merge critic, delta 3, the exact counter-probe: shortened request, init .xlaexec removed, its .meta kept."""
    cli, cache, steps, init, sha = prestep_cache
    blob = cache / "aot/tag" / INIT / "k_cheap.xlaexec"
    blob.with_suffix(".meta").write_text(json.dumps({"blob_sha256": sha[INIT]}))
    rc, strict = cli("with-sidecar-and-blob", steps, init)
    assert rc == 0 and strict["e41_strict_gate"] == "PASS"
    blob.unlink()
    with pytest.raises(ValueError, match="AOT program directory without a blob"):  # the directory holds only the sidecar
        cli("blob-gone-sidecar-left", steps, [])
    assert not (tmp_path / "blob-gone-sidecar-left/wave_gate.json").exists()


def test_missing_init_pin_is_caught_when_blob_and_sidecar_are_both_gone(prestep_cache, tmp_path):
    """The expected init set comes from the model process (run proof), not from what the cache holds."""
    cli, cache, steps, init, sha = prestep_cache
    shutil.rmtree(cache / "aot/tag" / INIT)
    rc, strict = cli("init-erased", steps, [])
    assert rc == 2 and strict["e41_strict_gate"] == "FAIL" and strict["aot_not_loaded"] == []
    assert strict["init_not_pinned"] == [[INIT, sha[INIT]]] and strict["init_roster"] == 1


def test_run_proof_without_an_init_roster_gives_no_strict_verdict(prestep_cache, tmp_path):
    cli, cache, steps, init, sha = prestep_cache
    with pytest.raises(ValueError, match="no init-kernel roster"):
        cli("proof-without-roster", steps, init, proof=proof_file(tmp_path, None, "stock_proof.json"))
    for bad in ([("d01", sha[INIT])], [(INIT, "xyz")]):
        with pytest.raises(ValueError, match="init-kernel row without"):
            cli("proof-bad-row", steps, init, proof=proof_file(tmp_path, bad, "bad_proof.json"))
    # The same holds for a caller of the function: a run proof in strict mode always brings the roster.
    with pytest.raises(ValueError, match="no init-kernel roster"):
        gate.run_gate(cache, tmp_path / "api", run_proof=proof_file(tmp_path, None, "stock_proof2.json"),
                      strict_loaded=[("fused_d02", sha["fused_d02"])])


def test_sidecar_without_blob_is_refused_for_every_program_class_in_strict_mode(real_blob_cache, tmp_path, monkeypatch):
    _, cache, jit_sha = real_blob_cache
    step_sha = aot_copy(cache, "fused_d02")
    orphan = cache / "aot/tag" / INIT / "k_gone.meta"
    orphan.parent.mkdir(parents=True)
    orphan.write_text("{}")
    texts(monkeypatch, repeat=CLEAN)
    assert gate.run_gate(cache, tmp_path / "default")["e41_gate"] == "PASS"  # the default gate looks at stepping programs only
    with pytest.raises(ValueError, match="AOT program directory without a blob"):
        gate.run_gate(cache, tmp_path / "strict", strict_loaded=[("fused_d02", step_sha)])
    other = orphan.with_name("k_present.xlaexec")
    other.write_bytes((cache / "aot/tag/fused_d02/k_cheap.xlaexec").read_bytes())
    with pytest.raises(ValueError, match="missing AOT stepping blob declared by metadata"):  # a blob next to it does not cover the sidecar
        gate.run_gate(cache, tmp_path / "strict-sidecar", strict_loaded=[("fused_d02", step_sha)])
    other.unlink()
    orphan.unlink()  # an init program directory with neither blob nor sidecar
    with pytest.raises(ValueError, match="AOT program directory without a blob"):
        gate.run_gate(cache, tmp_path / "strict-dir", strict_loaded=[("fused_d02", step_sha)])


@pytest.mark.parametrize("program", [INIT, "fused_d02", "d01"])
def test_empty_program_directory_under_a_second_tag_is_refused(prestep_cache, tmp_path, program):
    """Merge critic, delta 4, the exact counter-probe: complete request and cache, plus a second AOT tag with
    an empty directory of a program whose blob exists under the first tag. The other tag does not cover it."""
    cli, cache, steps, init, sha = prestep_cache
    rc, strict = cli("complete", steps, init)
    assert rc == 0 and strict["e41_strict_gate"] == "PASS"
    extra = cache / "aot/other-native-tag" / program
    extra.mkdir(parents=True)
    with pytest.raises(ValueError, match="AOT program directory without a blob") as refused:
        cli("two-tags", steps, init)
    assert str(extra) in str(refused.value) and not (tmp_path / "two-tags/wave_gate.json").exists()
    (extra / "k_other.xlaexec").write_bytes(b"")  # an empty file is no blob either
    with pytest.raises(ValueError, match="AOT program directory without a blob|missing/empty AOT stepping blob"):
        cli("two-tags-empty-file", steps, init)


def test_default_gate_keeps_its_name_level_directory_rule(real_blob_cache, tmp_path, monkeypatch):
    _, cache, _ = real_blob_cache
    aot_copy(cache, "fused_d02")
    (cache / "aot/other-native-tag" / INIT).mkdir(parents=True)
    (cache / "aot/other-native-tag/fused_d02").mkdir()
    texts(monkeypatch, repeat=CLEAN)
    assert gate.run_gate(cache, tmp_path / "default")["e41_gate"] == "PASS"  # unchanged without the strict flag


@pytest.mark.parametrize(("programs", "startup"), [
    ({}, []), (None, []), ({"fused/d02": {"sha256": "0" * 64, "source": "captured"}}, None),
    ({"init_radiation": {"sha256": "0" * 64, "source": "captured"}}, []),
    ({"fused/d02": {"sha256": "xyz", "source": "captured"}}, []),
    ({"fused/d02": {"sha256": "0" * 64, "source": "fallback"}}, []),
    ({"d01": {"sha256": "0" * 64, "source": "loaded"}}, ["init"]),
    ({"d01": {"sha256": "0" * 64, "source": "loaded"}}, [{"program": "d02", "sha256": "0" * 64}]),
    ({"d01": {"sha256": "0" * 64, "source": "loaded"}}, [{"program": "init_x"}]),
])
def test_request_that_is_not_a_complete_prestep_record_is_refused(tmp_path, programs, startup):
    with pytest.raises(ValueError, match="strict inventory"):
        gate.load_inventory(request_file(tmp_path, programs, startup))
