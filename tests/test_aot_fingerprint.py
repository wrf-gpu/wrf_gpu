"""Host admission controls: missing fingerprint fields never imply a match."""
import dataclasses
import pickle
import shutil
import os
import json
import subprocess
import sys
from pathlib import Path

import jax
import pytest

from gpuwrf.runtime import aot_executable as ax, aot_precompile as ap, aot_cheap_key as ck
from tests.test_aot_executable import _compile_dropping_graph
from tests._jax_cache_isolation import private_jax_cache


@pytest.fixture
def live():
    return ax.target_fingerprint(jax.devices()[0])


def test_empty_fingerprint_refused(live):
    assert not ax.fingerprint_matches({}, live)
    assert ax.fingerprint_matches({}, live, allow_legacy_fingerprint=True)


def test_relocated_autotune_lookup_and_native_load(tmp_path, monkeypatch):
    def run(phase, xdg, *extra, jit="jit"):
        directory = xdg / "gpuwrf/autotune"
        env = dict(os.environ, JAX_PLATFORMS="cpu", GPUWRF_AOT_RELOCATE="1",
                   XDG_CACHE_HOME=str(xdg), XLA_FLAGS=f"--xla_gpu_per_fusion_autotune_cache_dir={directory}",
                   GPUWRF_JAX_CACHE="1", JAX_COMPILATION_CACHE_DIR=str(tmp_path / jit),
                   JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES="", JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0")
        if xdg == warm:
            env["GPUWRF_XLA_AUTOTUNE_CACHE_DIR"] = str(directory)
        child = subprocess.run([sys.executable, str(Path(__file__).parent / "helpers/aot_portable_process.py"),
                                phase, str(tmp_path / "aot"), *map(str, extra)], env=env,
                               capture_output=True, text=True, timeout=120)
        assert child.returncode == 0, child.stderr
        return json.loads(child.stdout.splitlines()[-1])

    cold, warm = tmp_path / "cold", tmp_path / "warm"
    directory = cold / "gpuwrf/autotune"
    directory.mkdir(parents=True)
    key = "a" * 43 + ".textproto"
    decision = directory / key
    decision.write_bytes(b"first")
    exported = run("cold", cold)
    run("persistent-hit", cold)
    shutil.copytree(cold, warm)
    loaded = run("warm", warm)
    assert all(exported[k] == loaded[k] for k in ("key", "exec_env", "hlo", "blob"))
    replacement = warm / "gpuwrf/autotune" / key
    replacement.write_bytes(b"second")
    assert run("conflict", warm)["key"] == exported["key"]
    run("restore-during-compile", cold, decision, replacement, jit="restore-jit")
    for kind in ("symlink", "hardlink"):
        root = tmp_path / kind
        pool = root / "gpuwrf/autotune"
        pool.mkdir(parents=True)
        outside = root / "outside"
        outside.write_bytes(decision.read_bytes())
        entry = pool / key
        if kind == "symlink":
            entry.symlink_to(outside)
        else:
            entry.hardlink_to(outside)
        run("restore-during-compile", root, outside, replacement, jit=f"{kind}-jit")
    run("replace-after-compile", cold, decision, replacement, jit="replace-jit")
    run("delete-after-compile", cold, decision, jit="delete-jit")
    run("missing", cold)


def test_autotune_file_and_codegen_options_remain_bound(tmp_path):
    from gpuwrf.runtime.aot_autotune import xla_identity

    result = tmp_path / "result with spaces"
    result.write_bytes(b"result")
    flags = f'--xla_gpu_load_autotune_results_from="{result}" --xla_gpu_autotune_level=4'
    original = xla_identity(flags)
    relocated = tmp_path / "moved"
    result.rename(relocated)
    flags = flags.replace(str(result), str(relocated))
    assert original == xla_identity(flags)
    assert original != xla_identity(flags.replace("level=4", "level=0"))
    relocated.write_bytes(b"changed")
    assert original != xla_identity(flags)
    relocated.unlink()
    with pytest.raises(FileNotFoundError):
        xla_identity(flags)


def test_read_cache_keys_its_exact_inputs_and_ignores_scratch(tmp_path):
    from gpuwrf.runtime import aot_autotune as tune

    flags = f"--{tune.DIRECTORY}={tmp_path} --xla_gpu_experimental_autotune_cache_mode=read"
    empty = tune.xla_identity(flags, snapshot=False)
    (tmp_path / "unrelated.textproto").write_text("not an XLA fusion key")
    assert tune.xla_identity(flags) == empty
    (tmp_path / ("x" * 43 + ".textproto")).write_bytes(b"choice")
    populated = tune.xla_identity(flags, snapshot=False)
    assert populated != empty and not tune.compatible(empty, populated)


def test_shared_store_checks_producer_decisions_before_rebinding():
    from gpuwrf.runtime import aot_hlo_store as store

    from gpuwrf.runtime.aot_autotune import PROVENANCE
    def fingerprint(**decisions):
        return dict(ax.target_fingerprint(), autotune_provenance=PROVENANCE,
                    xla_flags={"flags": [], "per_fusion": True, "decisions": decisions})
    saved = fingerprint(fusion="producer")
    record = {"compile_fingerprint": saved}
    assert store._producer_fingerprint(record, fingerprint(fusion="producer", later="another")) == saved
    with pytest.raises(store.Refused, match="compile provenance"):
        store._producer_fingerprint(record, fingerprint(fusion="other"))
    with pytest.raises(store.Refused, match="compile provenance"):
        store._producer_fingerprint({}, fingerprint(fusion="producer"))


@pytest.mark.parametrize('key', ['jaxlib_version', 'jax_version', 'device_kind',
                                  'platform', 'compute_capability', 'cuda_driver',
                                  'x64', 'xla_flags'])
def test_each_required_field_missing_or_mismatched(live, key):
    assert ax.fingerprint_matches(live, live)
    partial = dict(live)
    del partial[key]
    assert not ax.fingerprint_matches(partial, live)
    assert ax.fingerprint_matches(partial, live, allow_legacy_fingerprint=True)
    bad = dict(live, **{key: 'MISMATCH'})
    assert not ax.fingerprint_matches(bad, live)
    assert not ax.fingerprint_matches(bad, live, allow_legacy_fingerprint=True)


def test_unknown_target_refused_except_cpu_capability(live):
    assert live['platform'] == 'cpu'
    assert live['compute_capability'] is None
    assert ax.fingerprint_matches(live, live)
    for key in live:
        if key == 'compute_capability':
            continue
        unknown = dict(live, **{key: None})
        assert not ax.fingerprint_matches(unknown, unknown), key
    gpu_unknown = dict(live, platform='gpu', compute_capability=None)
    assert not ax.fingerprint_matches(gpu_unknown, gpu_unknown)


@pytest.mark.parametrize('missing', [True, False])
def test_internal_loaders_require_named_legacy_opt_in(tmp_path, monkeypatch, missing):
    with private_jax_cache(monkeypatch, tmp_path / 'jit') as cache:
        compiled, args, expected = _compile_dropping_graph(0)
        blob, meta = ax.serialize(compiled)
        if missing:
            meta = dataclasses.replace(meta, fingerprint={})
        opts = {} if missing else {'check_fingerprint': False}
        error = 'fingerprint mismatch' if missing else 'requires allow_legacy_fingerprint=True'
        with pytest.raises(RuntimeError, match=error):
            ax.load(blob, meta, **opts)
        call = ax.load(blob, meta, allow_legacy_fingerprint=True, **opts)
        assert (call(*args)['y'] == expected['y']).all()
        bp, mp = ap._aot_blob_paths('d01', cache)
        ap._atomic_write_bytes(bp, blob)
        ap._atomic_write_bytes(mp, pickle.dumps(meta))
        for loader in (ap.load_domain_blob, ap._load_domain_blob):
            call, status = loader('d01', cache, return_status=True, **opts)
            assert call is None and not status['loaded']
            assert error in status['error']
            call, status = loader('d01', cache, return_status=True,
                                  allow_legacy_fingerprint=True, **opts)
            assert status['loaded'] and call is not None
            assert (call(*args)['y'] == expected['y']).all()


def test_unnamed_bypass_cannot_consume_prefetch(tmp_path, monkeypatch):
    with private_jax_cache(monkeypatch, tmp_path / 'jit') as cache:
        compiled, _, _ = _compile_dropping_graph(0)
        status = ap._serialize_domain_blob('d01', compiled, str(cache), cheap_key='a' * 64,
                                          key_schema=ck.KEY_SCHEMA)
        assert status['aot_written']
        with ap.prefetch_domain_blobs({'d01': 'a' * 64}, cache, dev=jax.devices()[0]) as handle:
            call, status = handle.futures['d01'].result(timeout=10)
            assert call is not None, status
            call, status = ap.load_domain_blob('d01', cache, cheap_key='a' * 64,
                                               check_fingerprint=False, return_status=True)
            assert call is None and not status['loaded']
            assert 'requires allow_legacy_fingerprint=True' in status['error']
        assert not ap._prefetched_loads and not ap._active_prefetches
