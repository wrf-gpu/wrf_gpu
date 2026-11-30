"""Install host observations only inside one opt-in operational CLI invocation."""

from __future__ import annotations

from contextlib import ExitStack
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
import os
import time

from gpuwrf.runtime.prestep_gate import Gate, require, sha

MAIN_MODULES = {"jit__advance_chunk_fori": "d01", "jit_fused_jit": "fused/d02"}
ACTIVE = ContextVar("wrf_prestep_active", default=False)


def intercept(stack, owner, name, make):
    original = getattr(owner, name)
    replacement = make(original)
    setattr(owner, name, replacement)
    stack.callback(setattr, owner, name, original)


def install_pjrt(stack, gate, native_mains, hlo_scope, aot_scope, explicit):
    """Observe the real JAX cache lookup and the native client return before its first caller."""
    from jax._src import compiler
    from jaxlib import _jax

    cache_record=ContextVar("wrf_native_cache_record",default=None)
    def cache_key(original):
        @wraps(original)
        def keyed(*args,**kwargs):
            key=original(*args,**kwargs)
            record=cache_record.get()
            if record is not None:
                record["key"]=key
            return key
        return keyed

    def around_lookup(original):
        @wraps(original)
        def lookup(backend, module, *a, **kw):
            name = str(module.operation.attributes["sym_name"]).strip('"')
            # HLO is a stable class identifier; exact returned bytes are bound separately.
            hlo = sha(module.operation.get_asm(binary=True, enable_debug_info=False))
            tok = hlo_scope.set((name, hlo))
            evidence={}
            cache_token=cache_record.set(evidence)
            try:
                if name in MAIN_MODULES and (not explicit.get() or gate.warm or gate.phase != "planning"):
                    gate.stop("unexpected main JIT instead of the selected explicit executable")
                result=original(backend,module,*a,**kw)
                if "blob" in evidence:
                    key=evidence.get("key")
                    cache=os.environ.get("JAX_COMPILATION_CACHE_DIR")
                    if not (key and cache and (Path(cache)/(key+"-cache")).is_file()):
                        gate.keep_helper(evidence["sha256"],evidence["blob"])
                return result
            finally:
                cache_record.reset(cache_token)
                hlo_scope.reset(tok)

        return lookup

    def remember(scope, exe, blob, source):
        name, hlo = scope
        identity = sha(blob)
        if name in MAIN_MODULES:
            require(not gate.warm and gate.phase == "planning", "unexpected cold main return")
            native_mains[MAIN_MODULES[name]] = (exe, identity)
        else:
            gate.returned(name, hlo, identity, source, blob)
            record=cache_record.get()
            if not gate.warm and gate.phase!="forecast" and source=="cold" and record is not None:
                # Keep at most the current lookup until JAX has applied its *production* persistence policy.
                record.update(blob=blob,sha256=identity)

    def around_compile(original):
        @wraps(original)
        def compile_native(client, module, *a, **kw):
            try:
                scope = hlo_scope.get()
                require(scope is not None, "untracked PJRT compile")
                result = original(client, module, *a, **kw)
                remember(scope, result, bytes(result.serialize()), "cold")
                return result
            except BaseException as exc:
                gate.stop(exc)

        return compile_native

    def around_deserialize(original):
        @wraps(original)
        def load_native(client, blob, *a, **kw):
            try:
                result = original(client, blob, *a, **kw)
                if aot_scope.get() is not None:
                    name, hlo, meta_sha = aot_scope.get()
                    require(meta_sha == sha(blob), "AOT metadata differs from PJRT input bytes")
                    if name in MAIN_MODULES.values():
                        require(
                            gate.warm and gate.phase in ("bootstrap", "planning"),
                            "unexpected main AOT load",
                        )
                        native_mains[name] = (result, meta_sha)
                    else:
                        gate.returned(name, hlo, meta_sha, "aot_blob", blob)
                else:
                    require(hlo_scope.get() is not None, "untracked executable deserialization")
                    remember(hlo_scope.get(), result, blob, "persistent")
                return result
            except BaseException as exc:
                gate.stop(exc)

        return load_native

    def unexpected(original):
        @wraps(original)
        def refuse(*a, **kw):
            gate.stop("untracked PJRT entry " + original.__name__)

        return refuse

    intercept(stack, compiler, "_get_cache_key", cache_key)
    intercept(stack, compiler, "compile_or_get_cached", around_lookup)
    intercept(stack, _jax.Client, "compile_and_load", around_compile)
    intercept(stack, _jax.Client, "deserialize_executable", around_deserialize)
    for owner in (_jax.Client, _jax.CompileOnlyPyClient):
        for name in (
            "compile",
            "compile_and_load",
            "compile_ifrt_program",
            "compile_and_load_ifrt_program",
        ):
            if (owner, name) != (_jax.Client, "compile_and_load") and hasattr(owner, name):
                intercept(stack, owner, name, unexpected)


def live_hlo(role, native):
    """Digest the optimized module returned by PJRT, including on a cache load."""
    modules = native.hlo_modules()
    require(len(modules) == 1, "expected one optimized stepping module")
    from jaxlib import _jax
    options = _jax.HloPrintOptions()
    # A PJRT reload may renumber source-location tables for the identical binary.
    # The native blob SHA still independently binds every serialized byte, including literals.
    options.print_metadata = False
    body = modules[0].to_string(options).encode("utf-8")
    name = body.split(None, 2)[1].rstrip(b",").decode()
    expected = next(k for k, v in MAIN_MODULES.items() if v == role)
    require(name == expected or name.startswith(expected + "."), "incorrect live HLO module: " + name)
    return {"optimized_hlo_sha256":sha(body),"optimized_hlo_bytes":len(body),"module_name":name,
            "hlo_print_profile":"PJRT-default-except-source-metadata-off-v1"}


def require_product_device(args):
    import jax
    require(
        not args.dry_run
        and args.max_dom == 9
        and args.hours == 72
        and os.environ.get("GPUWRF_GPU_LOCK_HELD") == "1",
        "the prestep gate requires the locked K1 nine-nest CLI",
    )
    require(os.environ.get("GPUWRF_AOT_KEEP_TRACE_METADATA") == "1", "K1 requires rich Cut settings")
    require(jax.devices()[0].platform == "gpu", "prestep gate requires the real GPU backend")


def enabled_run(directory, run, args):
    """All intercepted methods are restored before returning to a Python caller."""
    import jax
    from jax._src import stages
    from gpuwrf.runtime import aot_executable as ax

    gate = Gate(directory)
    token = ACTIVE.set(True)
    try:
        require_product_device(args)
        hlo_scope = ContextVar("wrf_native_module", default=None)
        aot_scope = ContextVar("wrf_loaded_aot", default=None)
        explicit = ContextVar("wrf_explicit_compile", default=False)
        native_mains = {}
        compiled_mains = {}
        init_caches = []
        census_work = {}
        effective_radt = {}
        own_steps = {}
        timestep = {}
        exports = []

        def compile_scope(original):
            @wraps(original)
            def lowered(self, *a, **kw):
                tok = explicit.set(True)
                try:
                    obj = original(self, *a, **kw)
                    for name, (native, _) in native_mains.items():
                        if obj.runtime_executable() is native:
                            compiled_mains[id(obj)] = (name, obj)
                    return obj
                finally:
                    explicit.reset(tok)

            return lowered

        def compiled_call(original):
            @wraps(original)
            def call(self, *pos, **kw):
                row = compiled_mains.get(id(self))
                if row is None:
                    return original(self, *pos, **kw)
                return gate.main_call(row[0], original.__get__(self, type(self)), pos, kw)

            return call

        aot_name = ContextVar("wrf_aot_name", default=None)

        def named_load(original):
            @wraps(original)
            def load(name, *a, **kw):
                tok = aot_name.set(name)
                try:
                    return original(name, *a, **kw)
                finally:
                    aot_name.reset(tok)

            return load

        def loaded_aot(original):
            @wraps(original)
            def load(blob, meta, *a, **kw):
                try:
                    name = aot_name.get()
                    require(name is not None, "AOT load outside named scope")
                    tok = aot_scope.set((name, meta.hlo_sha256, meta.blob_sha256))
                    try:
                        call = original(blob, meta, *a, **kw)
                    finally:
                        aot_scope.reset(tok)
                    if name not in MAIN_MODULES.values():
                        return call
                    require(
                        native_mains[name][0] is call.loaded_executable, "AOT bound a different PJRT handle"
                    )
                    row = {
                        **live_hlo(name, call.loaded_executable),
                        "source": "loaded",
                        "sha256": meta.blob_sha256,
                        "hlo_sha256": meta.hlo_sha256,
                        "cheap_key": meta.cheap_key,
                    }
                    require(gate.programs.setdefault(name, row) == row, "second main class")

                    @wraps(call)
                    def guarded(*pos, **kwargs):
                        return gate.main_call(name, call, pos, kwargs)

                    return guarded
                except BaseException as exc:
                    gate.stop(exc)

            return load

        def captured_aot(original):
            @wraps(original)
            def capture(name, compiled, *a, **kw):
                start = time.monotonic_ns()
                try:
                    result = original(name, compiled, *a, **kw)
                except BaseException as exc:
                    if name in MAIN_MODULES.values():
                        gate.stop(exc)
                    raise
                if name in MAIN_MODULES.values():
                    try:
                        native, actual = native_mains[name]
                        require(
                            native is compiled.runtime_executable()
                            and result["aot_written"]
                            and result["blob_sha256"] == actual,
                            "rich export differs from returned main",
                        )
                        hlo = ax.hlo_sha256_from_lowered(kw["lowered"])
                        require(hlo and hlo == kw["hlo_sha256"], "export HLO differs from live lowering")
                        row = {
                            **live_hlo(name, native),
                            "source": "captured",
                            "sha256": actual,
                            "hlo_sha256": hlo,
                            "cheap_key": kw["cheap_key"],
                        }
                        require(gate.programs.setdefault(name, row) == row, "second main class")
                        compiled_mains[id(compiled)] = (name, compiled)
                    except BaseException as exc:
                        gate.stop(exc)
                exports.append(
                    {
                        "program": name,
                        "phase": gate.phase,
                        "wall_s": (time.monotonic_ns() - start) / 1e9,
                        "bytes": result.get("aot_blob_bytes"),
                    }
                )
                return result

            return capture

        def register_init(original):
            @wraps(original)
            def init(self, *a, **kw):
                original(self, *a, **kw)
                init_caches.append(self)

            return init

        def first(original):
            @wraps(original)
            def dispatch(tree, **kw):
                if gate.phase == "bootstrap":
                    try:
                        runtime = kw["prepared_runtime"]
                        require(
                            tuple(tree.domains) == tuple(f"d{i:02}" for i in range(1, 10))
                            and not kw["feedback_enabled"]
                            and runtime is not None
                            and runtime.tree is tree
                            and runtime.fused_cascade("d02") is not None
                            and kw["root_steps"] > 0
                            and not any(kw["initial_own_steps"].values()),
                            "unsupported prestep scheduler",
                        )
                        gate.phase = "planning"
                        # Same call sites, cadence, alarms, record windows and initial carries as the forecast.
                        # Neither selected numerical program executes during this one-root planning traversal.
                        result = original(tree, **dict(kw, root_steps=1, output=lambda *_: None))
                        require(
                            result.own_steps
                            == {
                                name: int(
                                    tree.domains["d01"].namelist.dt_s / tree.domains[name].namelist.dt_s
                                )
                                for name in tree.domains
                            },
                            "planning did not traverse the complete cascade",
                        )
                        with gate.lock:
                            gate.prestep(tree, [event for cache in init_caches for event in cache.events])
                    except BaseException as exc:
                        gate.stop(exc)
                actual = original(tree, **kw)
                own_steps.update(actual.own_steps)
                for domain, carry in actual.carries.items():
                    timestep[domain] = float(tree.domains[domain].namelist.dt_s)
                    effective_radt[domain] = float(tree.domains[domain].namelist.radiation_interval_s) / 60
                    if carry.census is not None:
                        census_work[domain] = carry.census.work
                return actual

            return dispatch

        with ExitStack() as stack:
            install_pjrt(stack, gate, native_mains, hlo_scope, aot_scope, explicit)
            intercept(stack, stages.Lowered, "compile", compile_scope)
            intercept(stack, stages.Compiled, "__call__", compiled_call)
            from gpuwrf.integration import nested_pipeline as pipeline
            from gpuwrf.integration.init_kernels import InitKernelCache
            from gpuwrf.runtime import aot_precompile as ap

            intercept(stack, InitKernelCache, "__init__", register_init)
            intercept(stack, ax, "load", loaded_aot)
            intercept(stack, ap, "load_domain_blob", named_load)
            intercept(stack, ap, "_serialize_domain_blob", captured_aot)
            intercept(stack, pipeline, "run_operational_domain_tree", first)
            rc = run(args)
            if rc == 0:
                from gpuwrf.diagnostics.census import WORK

                require(
                    len(own_steps) == 9 and all(own_steps[d] * dt == 72 * 3600 for d, dt in timestep.items()),
                    "cold/warm roster requires the complete 9N72 forecast",
                )
                count_index = WORK.index("radiation_tendency_calls")
                counts = {d: int(jax.device_get(value)[count_index]) for d, value in census_work.items()}
                gate.finish(
                    {
                        "hours": 72,
                        "own_steps": own_steps,
                        "timestep_s": timestep,
                        "rich_exports": exports,
                        "backend": jax.devices()[0].platform,
                        "device": str(jax.devices()[0]),
                        "effective_radt_minutes": effective_radt,
                        "radiation_calls": counts,
                        "pid_start": str(os.getpid()) + "-" + str(gate.begin["mono_ns"]),
                        "rich": os.environ.get("GPUWRF_AOT_KEEP_TRACE_METADATA"),
                        "XLA_FLAGS": os.environ.get("XLA_FLAGS", ""),
                        "cpu_affinity": sorted(os.sched_getaffinity(0)),
                        "source": str(Path(__file__).resolve()),
                    }
                )
            return rc
    finally:
        ACTIVE.reset(token)
