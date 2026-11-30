"""evidence-ff4d3e6456 #3: GPUWRF_THOMPSON_TABLE_ARGS — mp8 Thompson DOUBLE tables as traced operands.

CPU only (interpret mode for the Pallas full column). Gates: OFF treedef/adapter unchanged,
ON kernel outputs byte-equal to the baked-constant kernel, operands deletion-sensitive
(a perturbed table changes the output), no 37^4 f64 constant left in the ON lowering,
one aliased device copy shared by every bind, checkpoint reference round trip.
"""
from dataclasses import replace
from functools import partial
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gpuwrf.coupling import thompson_runtime_adapter as tra
from gpuwrf.kernels import phys_thompson_full as full
from gpuwrf.physics import thompson_column as tc
from gpuwrf.physics import thompson_table_operands as tto
from gpuwrf.physics import thompson_tables as tt

C24 = dict(GPUWRF_THOMPSON_NATIVE_REAL="1", GPUWRF_THOMPSON_COLUMN_SED="1", GPUWRF_THOMPSON_SED_FP32="1",
           GPUWRF_THOMPSON_COLUMN_LAYOUT="1", GPUWRF_THOMPSON_FULL_COLUMN="1",
           GPUWRF_THOMPSON_FULL_COLUMN_EARLY_EXIT="1", GPUWRF_THOMPSON_SED_PREP_FUSED="0",
           GPUWRF_THOMPSON_IMPLICIT_SED="0", GPUWRF_THOMPSON_MIXED_PHASE_WRF="1")


@pytest.fixture
def c24(monkeypatch):
    for key, value in C24.items():
        monkeypatch.setenv(key, value)
    tto._BOUND.clear()
    jax.clear_caches()
    yield
    tto._BOUND.clear()
    jax.clear_caches()


def _nl(option=8, **kwargs):
    from gpuwrf.contracts.grid import GridSpec
    from gpuwrf.runtime.operational_mode import OperationalNamelist
    return OperationalNamelist(GridSpec.canary_3km_template(), None, None, 18., mp_physics=option,
                               ra_sw_physics=0, ra_lw_physics=0, sf_sfclay_physics=0, bl_pbl_physics=0,
                               cu_physics=0, **kwargs)


def _state(ncol, nz=12):
    """Mixed-phase column (snow + supercooled rain + riming cloud at 263 K): cold tables are read."""
    shape = (ncol, nz)
    f = lambda v: jnp.full(shape, v, jnp.float32)  # noqa: E731
    T, p = f(263.0), f(7.0e4)
    qv = (0.95 * tc.saturation_mixing_ratio_liquid(p, T)).astype(jnp.float32)
    return tc.ThompsonColumnState(qv=qv, qc=f(2.0e-4), qr=f(1.0e-4), qi=f(1.0e-5), qs=f(2.0e-4), qg=f(1.0e-4),
                                  Ni=f(1.0e4), Nr=f(1.0e3), Ns=f(0.0), Ng=f(0.0), T=T, p=p,
                                  rho=tc.density_from_pressure_temperature(p, T, qv), dz=f(250.0), w=f(0.0))


def _bytes(tree):
    return [np.asarray(leaf).tobytes() for leaf in jax.tree.leaves(tree)]


def _cpu():
    return jax.devices("cpu")[0]


def _scoped(state, ops):
    with tto.table_scope(ops):
        return full.full_column(state, 18.0, interpret=True)


def _resolved_in_fresh_process(**env):
    """Import-time resolution of both evidence-ff4d3e6456 flags in a fresh interpreter (CPU only)."""
    import os
    import subprocess
    import sys
    child = {k: v for k, v in os.environ.items() if k not in ("GPUWRF_THOMPSON_TABLE_ARGS", "GPUWRF_MCICA_FUSED_MASK")}
    from pathlib import Path
    import gpuwrf
    src = str(Path(gpuwrf.__file__).resolve().parents[1])  # the tree under test, not an installed copy
    child.update(JAX_PLATFORMS="cpu", PYTHONPATH=os.pathsep.join(filter(None, (src, child.get("PYTHONPATH")))), **env)
    code = ("from gpuwrf.physics import thompson_table_operands as t; from gpuwrf.kernels import rad_mcica as m; "
            "print(t.TABLE_ARGS, m._FUSED_MASK, m.lw_cloud_mask is m._fused_lw_cloud_mask, "
            "m.sw_cloud_mask is m._fused_sw_cloud_mask)")
    out = subprocess.run([sys.executable, "-c", code], env=child, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.split()[-4:]


def test_flags_default_on_and_zero_rolls_back():
    assert _resolved_in_fresh_process() == ["True", "True", "True", "True"]  # unset = on
    assert _resolved_in_fresh_process(GPUWRF_THOMPSON_TABLE_ARGS="0", GPUWRF_MCICA_FUSED_MASK="0") == \
        ["False", "False", "False", "False"]  # =0 = released program
    assert _resolved_in_fresh_process(GPUWRF_THOMPSON_TABLE_ARGS="0") == ["False", "True", "True", "True"]
    assert _resolved_in_fresh_process(GPUWRF_MCICA_FUSED_MASK="0") == ["True", "False", "False", "False"]


def test_rollback_bind_is_identity(monkeypatch):
    monkeypatch.setattr(tto, "TABLE_ARGS", False)
    nl = _nl(8)
    assert tto.bind_thompson_table_operands(nl) is nl
    children, aux = nl.tree_flatten()
    assert not any(a == ("thompson_table_operands",) for a in aux if isinstance(a, tuple))
    assert jax.tree.flatten(_nl(8, thompson_table_operands=None))[1] == jax.tree.flatten(nl)[1]
    assert tra.selected_adapter(nl) is tra.thompson_adapter


def test_flag_values_are_validated():
    assert tto._resolve_flag("0") is False and tto._resolve_flag("1") is True
    for bad in ("", "on", "2", "true"):
        with pytest.raises(ValueError):
            tto._resolve_flag(bad)


def test_operands_alias_module_buffers_and_are_shared(c24):
    ops = tto.device_operands(_cpu())
    assert tto.device_operands(_cpu()) is ops  # one copy for every domain
    module_tables = tt.ThompsonTableBundle(*list(tc.THOMPSON_TABLES))
    for bound, module in zip(ops.tables, module_tables):
        assert bound.unsafe_buffer_pointer() == module.unsafe_buffer_pointer()
    module_cold = tt.ColdCollectionTables(*list(tt.COLD_COLLECTION_TABLES))
    host = tt.load_wrf_cold_collection_tables()
    assert type(ops.cold) is type(host)
    aliased = 0
    for name, bound, value in zip(ops.cold._fields, ops.cold, host):
        assert np.asarray(bound).dtype == np.float64
        assert np.asarray(bound).tobytes() == np.asarray(value).tobytes(), name  # identical table bytes
        if name in module_cold._fields and np.array_equal(np.asarray(getattr(module_cold, name)), value):
            assert bound.unsafe_buffer_pointer() == getattr(module_cold, name).unsafe_buffer_pointer(), name
            aliased += 1
    assert aliased == 16  # qr_acr_qs x12 + qr_acr_qg x4; qcfz planes (idx_n 66) and tcg_racg are uploaded


def test_kernel_bytes_equal_with_operands(c24):
    state = _state(3)
    ops = tto.device_operands(_cpu())
    baked = jax.jit(lambda s: full.full_column(s, 18.0, interpret=True))(state)
    traced = jax.jit(_scoped)(state, ops)
    assert _bytes(traced) == _bytes(baked)


def test_operands_are_read_deletion_sensitive(c24):
    state = _state(3)
    ops = tto.device_operands(_cpu())
    reference = jax.jit(_scoped)(state, ops)
    cold = ops.cold._replace(**{n: getattr(ops.cold, n) * 1.5 for n in ("tmr_racg", "tcr_gacr", "tcs_racs1",
                                                                         "tmr_racs1", "tpi_qcfz", "tni_qcfz")})
    warm = ops.tables._replace(t_Efrw=ops.tables.t_Efrw * 0.5, qrfz=ops.tables.qrfz * 1.5)
    for mutant in (ops._replace(cold=cold), ops._replace(tables=warm)):
        assert _bytes(jax.jit(_scoped)(state, mutant)) != _bytes(reference)


def _f64_table_constants(text):
    return re.findall(r"stablehlo\.constant dense<.*?> : tensor<(37x37x37x37|37x9x37x37|61605x4)xf64>", text)


def test_no_baked_table_constants_when_operands_are_arguments(c24):
    state = _state(2)
    ops = tto.device_operands(_cpu())
    off = jax.jit(lambda s: full.full_column(s, 18.0, interpret=True)).lower(state).as_text()
    on = jax.jit(_scoped).lower(state, ops).as_text()
    assert len(_f64_table_constants(off)) >= 17
    assert _f64_table_constants(on) == []


def test_jitted_step_takes_operands_without_leaking_tracers(c24, monkeypatch):
    """The scope opens inside step_thompson_column_with_precip from its own argument: two programs of different
    shapes in one process (the F0/E206 order) stay finite and equal the baked path."""
    original = full.pl.pallas_call
    monkeypatch.setattr(full.pl, "pallas_call", lambda *a, **k: original(*a, **{**k, "interpret": True}))
    ops = tto.device_operands(_cpu())
    for ncol in (2, 3):
        state = _state(ncol)
        baked = tc.step_thompson_column_with_precip(state, 18.0)
        traced = jax.jit(lambda s, o: tc.step_thompson_column_with_precip(s, 18.0, table_operands=o))(state, ops)
        assert _bytes(traced) == _bytes(baked)


def test_namelist_child_round_trip_and_adapter_selection(c24, monkeypatch):
    ops = tto.device_operands(_cpu())
    base = _nl(8)
    on = replace(base, thompson_table_operands=ops)
    leaves, tree = jax.tree.flatten(on)
    assert tree != jax.tree.flatten(base)[1]
    assert len(leaves) == len(jax.tree.leaves(base)) + len(jax.tree.leaves(ops))
    back = jax.tree.unflatten(tree, leaves)
    assert all(a is b for a, b in zip(jax.tree.leaves(back.thompson_table_operands), jax.tree.leaves(ops)))
    with_afwa = replace(on, afwa_severe_opt=1)
    back = jax.tree.unflatten(*jax.tree.flatten(with_afwa)[::-1])
    assert back.afwa_severe_opt == 1 and back.thompson_table_operands is not None
    selected = tra.selected_adapter(on)
    assert isinstance(selected, partial) and selected.func is tra.thompson_table_operand_adapter
    assert selected.keywords["table_operands"] is ops
    monkeypatch.setattr(tto, "TABLE_ARGS", True)
    bound = tto.bind_thompson_table_operands(replace(base, run_physics=True), device=_cpu())
    assert bound.thompson_table_operands is ops


def test_checkpoint_reference_round_trip(c24, monkeypatch):
    monkeypatch.setattr(tto, "TABLE_ARGS", True)
    nl = tto.bind_thompson_table_operands(_nl(8, run_physics=True), device=_cpu())
    stripped, ref = tto.checkpoint_split(nl)
    assert stripped.thompson_table_operands is None and isinstance(ref, tto.ThompsonTableOperandsRef)
    monkeypatch.setattr("gpuwrf.runtime.operational_mode._operational_device", _cpu)
    restored = tto.checkpoint_restore(stripped, ref)
    assert restored.thompson_table_operands is tto.device_operands(_cpu())
    with pytest.raises(ValueError):
        tto.checkpoint_restore(stripped, tto.ThompsonTableOperandsRef("0" * 64))


@pytest.mark.parametrize("module", ["gpuwrf.runtime.checkpoint", "gpuwrf.io.restart"])
def test_checkpoint_payload_carries_only_the_reference(c24, monkeypatch, module):
    import importlib
    mod = importlib.import_module(module)
    monkeypatch.setattr(tto, "TABLE_ARGS", True)
    monkeypatch.setattr("gpuwrf.runtime.operational_mode._operational_device", _cpu)
    nl = tto.bind_thompson_table_operands(_nl(8, run_physics=True), device=_cpu())
    host = mod._hostify_namelist(nl, nl.grid)
    assert isinstance(host.thompson_table_operands, tto.ThompsonTableOperandsRef)
    restored = mod._restore_namelist(host, nl.grid)
    assert restored.thompson_table_operands is tto.device_operands(_cpu())
    plain = mod._restore_namelist(mod._hostify_namelist(_nl(8), _nl(8).grid), _nl(8).grid)
    assert plain.thompson_table_operands is None


def test_mode_switch_never_reuses_operands_and_checkpoint_attests_the_bound_set(c24, monkeypatch):
    """evidence-ca1d00ee2e FIX 2 #1: the bind cache is keyed by (device, mixed-phase mode); the checkpoint digest is the
    content digest of the operands actually bound; restore in the other mode refuses."""
    monkeypatch.setattr(tto, "TABLE_ARGS", True)
    monkeypatch.setattr("gpuwrf.runtime.operational_mode._operational_device", _cpu)
    nl = _nl(8, run_physics=True)
    mixed = tto.bind_thompson_table_operands(nl, device=_cpu())
    assert type(mixed.thompson_table_operands.cold) is tt.WrfColdCollectionTables
    _, ref_mixed = tto.checkpoint_split(mixed)
    assert ref_mixed.digest == tto.content_digest(mixed.thompson_table_operands)

    monkeypatch.setenv("GPUWRF_THOMPSON_MIXED_PHASE_WRF", "0")
    cold = tto.bind_thompson_table_operands(nl, device=_cpu())
    assert cold.thompson_table_operands is not mixed.thompson_table_operands
    assert type(cold.thompson_table_operands.cold) is tt.ColdCollectionTables
    _, ref_cold = tto.checkpoint_split(cold)
    assert ref_cold.digest == tto.content_digest(cold.thompson_table_operands) != ref_mixed.digest
    with pytest.raises(ValueError):  # mixed-mode checkpoint restored in cold mode
        tto.checkpoint_restore(nl, ref_mixed)
    with pytest.raises(ValueError):  # mixed operands traced in cold mode
        _scoped(_state(2), mixed.thompson_table_operands)
    assert tto.checkpoint_restore(nl, ref_cold).thompson_table_operands is cold.thompson_table_operands

    monkeypatch.setenv("GPUWRF_THOMPSON_MIXED_PHASE_WRF", "1")
    with pytest.raises(ValueError):
        tto.checkpoint_restore(nl, ref_cold)
    assert tto.checkpoint_restore(nl, ref_mixed).thompson_table_operands is mixed.thompson_table_operands
    foreign = mixed.thompson_table_operands._replace(tables=mixed.thompson_table_operands.tables)
    with pytest.raises(ValueError):  # equal leaves, but not the bound object: never attested
        tto.checkpoint_split(replace(nl, thompson_table_operands=foreign))
