"""#2 init radiation skip (evidence-810bd468e1cf, default on): CPU contract tests.

PROD byte gate (all carry leaves after the first d01 step and three d02 steps equal, skip vs
solve, one shared executable) lives in the lane evidence; these tests pin the switch scope, the
zero seed's exact avals, and the key placement.
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from gpuwrf.integration import init_radiation_skip as irs
from gpuwrf.runtime import aot_cheap_key as ck


def _cfg(**kw):
    return SimpleNamespace(**{"emit_initial_history": False, "resume_checkpoint": None, "branch_from": None, **kw})


def test_scope(monkeypatch):
    monkeypatch.delenv(irs.SWITCH, raising=False)
    assert irs.requested(_cfg()) == (True, None)                  # default on since v0.5.3
    for off in ("0", "off", "false", ""):
        monkeypatch.setenv(irs.SWITCH, off)
        assert irs.requested(_cfg()) == (False, "switch off"), off
    monkeypatch.setenv(irs.SWITCH, "1")
    assert irs.requested(_cfg()) == (True, None)
    for kw in ({"emit_initial_history": True}, {"resume_checkpoint": "x"}, {"branch_from": "y"}):
        assert irs.requested(_cfg(**kw))[0] is False, kw


def test_zero_seed_has_the_solve_avals():
    def solve(state, land):
        rad = (jnp.maximum(state * 2.0, 0.0).astype(jnp.float64), land + 1, jnp.sum(state) * 0 + 3.0)
        return rad, {"diag": state.astype(jnp.float32), "flag": land.astype(jnp.int32)}

    state = jnp.linspace(-1.0, 1.0, 12, dtype=jnp.float32).reshape(3, 4)
    land = jnp.ones((3, 4), jnp.float64)
    real, seed = solve(state, land), irs.zero_seed(solve, state, land)
    assert jax.tree_util.tree_structure(real) == jax.tree_util.tree_structure(seed)
    for a, b in zip(jax.tree_util.tree_leaves(real), jax.tree_util.tree_leaves(seed)):
        assert jax.typeof(a) == jax.typeof(b)                     # shape, dtype, weak type
        assert not np.asarray(b).any()


def test_off_load_call_unchanged():
    from gpuwrf.integration import nested_pipeline as pipeline

    src = inspect.getsource(pipeline)
    # OFF branch: the call as before the switch (with the aux4 sources of the composed candidate)
    assert "_load_domains(\n                config, names, aux4_sources=aux4_sources\n            )" in src
    assert "config, names, aux4_sources=aux4_sources, skip_init_radiation=True" in src


def test_switch_is_aot_key_inert_but_splits_the_memory_plan():
    assert ck.trace_env_is_inert(irs.SWITCH)
    assert not ck.is_process_infra_env(irs.SWITCH) and not irs.SWITCH.endswith("_DIR")
