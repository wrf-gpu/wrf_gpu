"""Hooks for a separately admitted warm forecast in the native launcher process."""
from __future__ import annotations

import hashlib
from contextvars import ContextVar
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from aot_warm_check import read, ref, require, write, STEP_MODULES
from wave_cubin_gate import STEP_PROGRAM

_miss = ContextVar("k1_sealed_lookup_miss", default=None)


def observe_cache_miss(key):
    _miss.set(key)


def prefetch_rows(handle, reference):
    """Read metadata from the actual returned callables, at the product's exact cache address."""
    rows = {}
    for name, hlo in reference["main_hlo"].items():
        call, status = handle.futures[name].result()
        require(call is not None and status["loaded"] and status["source"] == "aot_blob",
                f"main prefetch refused: {name} {status.get('error')}")
        meta = call.meta
        key = reference["main_cheap_keys"][name]
        require(meta.hlo_sha256 == hlo and meta.cheap_key == key and meta.blob_sha256 == reference["main_blob_sha256"][name],
                f"main prefetch identity differs: {name}")
        rows[name] = {"source": "loaded", "paths": [status["blob_path"]], "runtime_key": key,
                      "cheap_key": key, "hlo_sha256": hlo, "sha256": meta.blob_sha256}
    return rows


def install_main_preflight(pipeline, work, cache, reference_path, device, abort):
    """Install after native domain-loader instrumentation, before scheduler dispatch."""
    from gpuwrf.runtime import aot_precompile as aot
    reference = read(reference_path)
    dispatch = pipeline.run_operational_domain_tree
    original_load = aot.load_domain_blob
    state = {}

    def checked_load(name, *args, **kwargs):
        if STEP_PROGRAM.fullmatch(name.replace("/", "_")) and name not in reference["main_hlo"]:
            abort(f"unexpected warm main: {name}")
            raise RuntimeError("warm abort returned")
        result = original_load(name, *args, **kwargs)
        call = result[0] if isinstance(result, tuple) else result
        if name in reference["main_hlo"]:
            if call is None and kwargs.get("hlo_sha256"):
                abort(f"exact warm main load failed: {name}")
                raise RuntimeError("warm abort returned")
            if call is None:
                return result  # cheap alias miss may retry the exact-HLO address
            if call.meta.hlo_sha256 != reference["main_hlo"][name]:
                abort(f"actual main load differs from frozen HLO: {name}")
                raise RuntimeError("warm abort returned")
            admitted = state.get("programs", {}).get(name)
            if admitted and call.meta.blob_sha256 != admitted["sha256"]:
                abort(f"actual main load differs from prestep bytes: {name}")
                raise RuntimeError("warm abort returned")
        return result

    def first(tree, **config):
        import jax
        backend_device = device if device is not None else jax.devices()[0]
        pipeline.run_operational_domain_tree = dispatch
        require(backend_device.platform in ("gpu", "cuda") and os.environ.get("GPUWRF_GPU_LOCK_HELD") == "1",
                "warm native gate requires the admitted GPU process")
        steps = config["initial_own_steps"]
        require(steps and dict.fromkeys(tree.domains, 0) == steps, "warm gate invoked after forecast steps")
        device_file = work / ("NATIVE_DEVICE.json" if (work / "NATIVE_DEVICE.json").is_file() else "DEVICE.json")
        require(read(device_file)["pid"] == os.getpid(), "wrong native model process")
        # Registered futures can be consumed by the real runtime's cheap-key loader.
        # A different runtime address still goes through the normal strict loader.
        with aot.prefetch_domain_blobs(reference["main_cheap_keys"], cache, dev=backend_device, max_workers=1) as handle:
            rows = prefetch_rows(handle, reference)
            state["programs"] = rows
            state["receipt"] = write(work / "WARM_MAIN_PRESTEP.json", {
                "status": "PASS", "programs": rows, "forecast_steps_committed": steps,
                "reference": ref(reference_path), "authority": ref(work / "OFFICIAL_LOCK.json"),
                "loader": ref(work / "NATIVE_GPU_LOADER.json"), "device": ref(device_file),
                "pid": os.getpid()})
            return dispatch(tree, **config)

    aot.load_domain_blob = checked_load
    pipeline.run_operational_domain_tree = first
    return lambda: state["receipt"]


def install_helper_returns(work, scope_path, main_hlo, abort, *, native_event, scanner_cpus):
    """Capture and qualify K1 helper returns at the native client before releasing them to JAX.

    Call after allocator re-exec, before model imports. Wolke can continue to
    use its existing WARM_COMPILES producer with the identical record layout.
    """
    from jax._src import compiler
    from jaxlib.mlir import ir
    from jaxlib import _jax
    import zstandard

    scope = ref(scope_path)
    root = work / "HELPER_JITS"
    root.mkdir()
    cls = _jax.Client
    original = cls.compile_and_load
    lookup = compiler.compile_or_get_cached
    calls, startup, installed = [], {}, {}

    def no_main(backend, module, *args, **kwargs):
        if ir.StringAttr(module.operation.attributes["sym_name"]).value in STEP_MODULES:
            abort("warm main requested JAX fallback")
            raise RuntimeError("warm abort returned")
        token = _miss.set(None)
        try:
            return lookup(backend, module, *args, **kwargs)
        finally:
            _miss.reset(token)

    def observed(client, module, *args, **kwargs):
        try:
            name = ir.StringAttr(module.operation.attributes["sym_name"]).value
            require(client.platform in ("gpu", "cuda") and name not in STEP_MODULES, "unexpected native compile")
            ir_bytes = module.operation.get_asm(binary=True, enable_debug_info=False)
            hlo = hashlib.sha256(ir_bytes).hexdigest()
            require(hlo not in main_hlo.values(), "main HLO disguised as helper")
            directory = Path(tempfile.mkdtemp(prefix="compile-", dir=root))
            event = native_event()
            require(event is not None and event["api"] == "Client.compile_and_load", "missing K1 client event")
            prestep = not (work / "WARM_MAIN_PRESTEP.json").exists()
            cache_key = _miss.get()
            begin = write(directory / "BEGIN.json", {"pid": os.getpid(), "scope": scope, "name": name,
                                                     "hlo_sha256": hlo, "native_event": event, "prestep": prestep,
                                                     "jax_cache_key": cache_key})
            start = time.monotonic()
            executable = original(client, module, *args, **kwargs)
            seconds = time.monotonic() - start
            blob = bytes(executable.serialize())
            artifact = directory / "executable-cache"
            artifact.write_bytes(zstandard.ZstdCompressor().compress(bytes(4) + blob))
            env = {k: v for k, v in os.environ.items() if not k.startswith("GPUWRF_GPU_LOCK_")}
            env.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", GPUWRF_JAX_CACHE="0")
            with (directory / "scanner.log").open("xb") as log:
                subprocess.run(["taskset", "-c", scanner_cpus, "nice", "-n", "19", sys.executable, "-B",
                                str(Path(__file__).with_name("aot_warm_check.py")),
                                "scan-helper", str(artifact), name], env=env, check=True, timeout=240,
                               stdout=log, stderr=subprocess.STDOUT)
            scan = ref(directory / "CPU_SCAN.json")
            native_sha = hashlib.sha256(blob).hexdigest()
            require(read(directory / "CPU_SCAN.json")["record"]["blob_sha256"] == native_sha,
                    "scanner did not qualify this native return")
            done = write(directory / "PASS.json", {"begin": begin, "scan": scan,
                         "compile_s": seconds, "serialized_sha256": native_sha})
            calls.append({"name": name, "hlo_sha256": hlo, "compile_s": seconds,
                          "pass_record": done, "e41": scan, "native_event": event, "prestep": prestep,
                          "jax_cache_key": cache_key})
            if name in ("jit_solve_rrtmg_sw_column", "jit_solve_rrtmg_lw_column"):
                startup[name, hlo] = executable, done
            return executable
        except BaseException as exc:
            abort(str(exc))
            raise

    def refuse(*_args, **_kwargs):
        abort("untracked native compiler entry")
        raise RuntimeError("warm abort returned")

    for typ in (cls, _jax.CompileOnlyPyClient):
        for name in ("compile", "compile_and_load", "compile_ifrt_program", "compile_and_load_ifrt_program"):
            if hasattr(typ, name):
                hook = observed if typ is cls and name == "compile_and_load" else refuse
                setattr(typ, name, hook)
                installed[typ, name] = hook
    compiler.compile_or_get_cached = no_main

    def checked_init(name, hlo, executable):
        native, receipt = startup[name, hlo]
        require(native is executable, "init did not receive the scanned executable")
        return receipt

    def finish(programs):
        require(compiler.compile_or_get_cached is no_main
                and all(getattr(t, n) is hook for (t, n), hook in installed.items()),
                "native compile observation was replaced")
        require(set(programs) == set(main_hlo) and all(row["source"] == "loaded"
                and row["hlo_sha256"] == main_hlo[name] for name, row in programs.items()),
                "executing main roster or HLO differs")
        return write(work / "WARM_COMPILES.json", {"status": "PASS", "scope": scope,
                     "model_pid": os.getpid(), "main_programs": programs, "cold_programs": len(calls),
                     "compiler_calls": calls})
    return finish, checked_init
