"""Fresh-process CPU AOT probe. Both cache locations are private to the caller."""
import hashlib
import json
import os
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from gpuwrf.integration.init_kernels import _StaticKwargs
from gpuwrf.runtime import aot_autotune as tune, aot_cheap_key as ck, aot_executable as ax, aot_precompile as ap

mode, directory = sys.argv[1:3]
dev, = jax.devices()
assert dev.platform == os.environ["JAX_PLATFORMS"] == "cpu" and tune.portable()
cache = Path(directory)

@jax.jit
def add(x, y):
    return x + y

args = (jnp.arange(4, dtype=jnp.float32), jnp.ones(4, dtype=jnp.float32))
key = ck.cheap_key(add, args, {}, _StaticKwargs(()))
result = {"phase": mode, "key": key, "exec_env": ck.exec_env_hash(), "backend": dev.platform}
assert key
if mode in ("warm", "conflict", "missing"):
    call, status = ap.load_domain_blob("d01", cache, cheap_key=key, return_status=True)
    if mode == "warm":
        assert status["source"] == "aot_blob" and np.array_equal(call(*args), [1, 2, 3, 4])
        result.update(source=status["source"], hlo=call.meta.hlo_sha256, blob=call.meta.blob_sha256)
    else:
        assert call is None and "fingerprint mismatch" in status["error"], status
        result["refusal"] = status["error"]
else:
    lowered = add.lower(*args)
    events = []
    def event(name, **_):
        events.append(name)
    jax.monitoring.register_event_listener(event)
    if mode == "restore-during-compile":
        from jaxlib import _jax
        original = _jax.Client.compile_and_load
        decision = Path(sys.argv[3])
        def replace_then_restore(client, *a, **kw):
            old = decision.read_bytes()
            decision.write_bytes(Path(sys.argv[4]).read_bytes())
            result["initial_sha256"] = hashlib.sha256(old).hexdigest()
            result["during_sha256"] = hashlib.sha256(decision.read_bytes()).hexdigest()
            try:
                executable = original(client, *a, **kw)
                result["native_return"] = type(executable).__name__
                return executable
            finally:
                decision.write_bytes(old)
                result["restored_sha256"] = hashlib.sha256(decision.read_bytes()).hexdigest()
        _jax.Client.compile_and_load = replace_then_restore
    try:
        compiled = lowered.compile()
    finally:
        if mode == "restore-during-compile":
            _jax.Client.compile_and_load = original
    jax.monitoring.unregister_event_listener(event)
    result["persistent_hits_during_compile"] = events.count("/jax/compilation_cache/cache_hits")
    if mode == "persistent-hit":
        assert result["persistent_hits_during_compile"] > 0, events
    if mode == "restore-during-compile":
        assert result["native_return"] and result["persistent_hits_during_compile"] == 0
        assert result["initial_sha256"] == result["restored_sha256"] != result["during_sha256"]
    if mode in ("delete-after-compile", "replace-after-compile"):
        decision = Path(sys.argv[3])
        if mode == "delete-after-compile":
            decision.unlink()
        else:
            decision.write_bytes(Path(sys.argv[4]).read_bytes())
    out = ap._serialize_domain_blob("d01", compiled, str(cache), cheap_key=key,
                                    key_schema=ck.KEY_SCHEMA, lowered=lowered)
    if mode == "cold":
        assert out["aot_written"], out
        result.update(hlo=out["hlo_sha256"], blob=out["blob_sha256"])
    else:
        assert not out["aot_written"], out
        reason = ("needs provenance" if mode in ("persistent-hit", "restore-during-compile")
                  else "changed after native compilation")
        assert reason in out["aot_error"], out
        result["refusal"] = out["aot_error"]
print(json.dumps(result))
