"""CPU interface fixture for the enabled native gate. Never used by production or rehearsals."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import json
from contextlib import ExitStack

import jax
import numpy as np
from gpuwrf.integration import nested_pipeline as pipeline
from gpuwrf.integration.init_kernels import InitKernelCache
from gpuwrf.runtime import aot_executable as ax, aot_precompile as ap, prestep_native as gate
from gpuwrf.runtime.prestep_gate import sha

root = Path(sys.argv[1])
config = json.loads((root / "settings.json").read_text())
warm = config["arm"] == "warm"
x = jax.device_put(np.asarray([2, 5], dtype=np.int32))
children = (x,)
built = {}


@jax.jit
def _advance_chunk_fori(x):
    return x + 3


@jax.jit
def fused_jit(parent, child):
    return parent + 1, tuple(q + 2 for q in child)


dt = {f"d{i:02}": 54 if i == 1 else 18 if i == 2 else 6 for i in range(1, 10)}
domains = {
    k: SimpleNamespace(namelist=SimpleNamespace(dt_s=t, radiation_interval_s=600)) for k, t in dt.items()
}
tree = SimpleNamespace(domains=domains)
runtime = SimpleNamespace(tree=tree, fused_cascade=lambda name: fused_jit if name == "d02" else None)


def export(name, compiled, cache_dir, **kwargs):
    blob = bytes(compiled.runtime_executable().serialize())
    (root / (name.replace("/", "_") + ".cpu-bin")).write_bytes(blob)
    return dict(aot_written=True, blob_sha256=sha(blob), aot_blob_bytes=len(blob))


def cpu_load(blob, meta, *args, **kwargs):
    # The fixture supplies the Python ABI. PJRT deserialization and execution are real.
    from jaxlib import _jax

    dev = jax.devices()[0]
    native = dev.client.deserialize_executable(blob, _jax.DeviceList((dev,)), None)

    def call(*args):
        out = native.execute(jax.tree.leaves(args))
        return out[0] if meta.role == "d01" else (out[0], (out[1],))

    call.loaded_executable = native
    return call


def load_domain(name):
    source = Path(config["cold_roster"]["path"])
    row = json.loads(source.read_text())["programs"][name]
    blob = (source.parent / (name.replace("/", "_") + ".cpu-bin")).read_bytes()
    meta = SimpleNamespace(
        role=name, hlo_sha256=row["hlo_sha256"], blob_sha256=row["sha256"], cheap_key=row["cheap_key"]
    )
    return ax.load(blob, meta)


def scheduler(current_tree, *, root_steps, **options):
    planning = root_steps == 1
    for name, fn, args in (("d01", _advance_chunk_fori, (x,)), ("fused/d02", fused_jit, (x, children))):
        if name not in built and warm:
            built[name] = ap.load_domain_blob(name)
        if name not in built:
            low = fn.lower(*args)
            compiled = low.compile()
            ap._serialize_domain_blob(
                name,
                compiled,
                None,
                lowered=low,
                hlo_sha256=ax.hlo_sha256_from_lowered(low),
                cheap_key="unit-" + name,
            )
            built[name] = compiled
        out = built[name](*args)
        if planning:
            assert (out is x) if name == "d01" else (out[0] is x and out[1][0] is x)
        else:
            assert (root / "PRESTEP_PASS.json").is_file()
            if name == "d01":
                np.testing.assert_array_equal(out, [5, 8])
            else:
                np.testing.assert_array_equal(out[0], [3, 6])
                np.testing.assert_array_equal(out[1][0], [4, 7])
            (root / (name.replace("/", "_") + ".executed")).touch()
    return SimpleNamespace(
        own_steps={d: int(root_steps * 54 / t) for d, t in dt.items()},
        carries={d: SimpleNamespace(census=None) for d in dt},
    )


def run(args):
    init = InitKernelCache(root / "unused-cache")
    init.events = [
        {
            "kernel": "init_solve_rrtmg_" + side + "_column",
            "status": {"blob_sha256": sha((d + side).encode())},
        }
        for d in dt
        for side in ("sw", "lw")
    ]
    pipeline.run_operational_domain_tree(
        tree,
        prepared_runtime=runtime,
        root_steps=4800,
        feedback_enabled=False,
        initial_own_steps=dict.fromkeys(dt, 0),
        output=None,
    )
    return 0


def require_cpu(args):
    assert jax.devices()[0].platform == "cpu"


# Only device admission, physical WRF scheduling and disk export are fixture boundaries.
# The enabled_run / first / paired main guards, return handles, request and finish are the product's.
with ExitStack() as stack:
    stack.enter_context(patch.object(gate, "require_product_device", require_cpu))
    stack.enter_context(patch.object(pipeline, "run_operational_domain_tree", scheduler))
    stack.enter_context(patch.object(ap, "_serialize_domain_blob", export))
    if warm:
        stack.enter_context(patch.object(ap, "load_domain_blob", load_domain))
        stack.enter_context(patch.object(ax, "load", cpu_load))
    sys.exit(gate.enabled_run(root, run, SimpleNamespace()))
