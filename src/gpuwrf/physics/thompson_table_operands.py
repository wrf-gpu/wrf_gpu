"""GPUWRF_THOMPSON_TABLE_ARGS (default on; =0 rolls back): mp_physics=8 Thompson DOUBLE lookup tables as
device-resident traced operands of the step programs instead of baked f64 HLO constants.

OFF: nothing here is reached; every step program bakes ~110 MB of f64 table constants
(``thompson_full_column`` operands: THOMPSON_TABLES + the cold-collection set) and each
compiled program holds its own device copy, next to the module-level jnp arrays.

ON: the same table bytes ride as ``OperationalNamelist.thompson_table_operands`` (like the
mp38 ``thompson_hail_tables``). One device copy per device is shared by every domain and
program: leaves alias the module-level THOMPSON_TABLES / COLD_COLLECTION_TABLES buffers
where the bytes are equal (verified once at bind) and only the remainder (mixed-phase
qcfz planes at idx_n=66, effective tcg_racg) is uploaded once. Tables stay f64 (WRF
R8SIZE). The full-column kernel reads them through ``table_scope``, which the jitted
``step_thompson_column_with_precip`` opens from its own traced argument, so no tracer is
held across a jit boundary (FINDINGS E206).

Scope: mp_physics=8 with the native full-column kernel only; other paths keep constants.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import os
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import numpy as np

def _resolve_flag(raw: str) -> bool:
    if raw not in ("0", "1"):
        raise ValueError(f"GPUWRF_THOMPSON_TABLE_ARGS must be 0 or 1, got {raw!r}")
    return raw == "1"


# Resolved at import (registered in aot_cheap_key.IMPORT_TIME_ENV_CONSTANTS).
TABLE_ARGS = _resolve_flag(os.environ.get("GPUWRF_THOMPSON_TABLE_ARGS", "1"))


class ThompsonTableOperands(NamedTuple):
    """The two table bundles ``thompson_full_column`` takes as operands (f64 device arrays)."""

    tables: Any  # thompson_tables.ThompsonTableBundle
    cold: Any    # WrfColdCollectionTables (mixed phase) or ColdCollectionTables


@dataclass(frozen=True)
class ThompsonTableOperandsRef:
    """Checkpoint stand-in for bound operands: their content digest only (no arrays)."""

    digest: str


_ACTIVE: contextvars.ContextVar = contextvars.ContextVar("gpuwrf_thompson_table_operands", default=None)


@contextlib.contextmanager
def table_scope(operands):
    """Trace-time scope: ``thompson_full_column`` takes ``operands`` instead of its constants."""
    token = _ACTIVE.set(operands)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def active_operands():
    return _ACTIVE.get()


def _sources():
    """(table bundle, cold bundle) with the values full_column bakes with the flag off (host or module arrays).

    Mixed phase: the host NumPy set that ``thompson_column._mixed_phase_cold_tables`` converts per call
    (same values, same NamedTuple type); otherwise the module COLD_COLLECTION_TABLES bundle.
    """
    from gpuwrf.physics import thompson_column as tc
    from gpuwrf.physics import thompson_tables as tt

    tables = tt.ThompsonTableBundle(*list(tc.THOMPSON_TABLES))
    if tc._mixed_phase_wrf_enabled():
        cold = tt.load_wrf_cold_collection_tables()
    else:
        cold = tt.ColdCollectionTables(*list(tc.COLD_COLLECTION_TABLES))
    return tables, cold


def _mixed_mode() -> bool:
    from gpuwrf.physics import thompson_column as tc

    return bool(tc._mixed_phase_wrf_enabled())


def content_digest(operands) -> str:
    """SHA-256 over every bound leaf (bundle/field name, shape, dtype, bytes): identifies the operands themselves."""
    h = hashlib.sha256(b"thompson-table-operands-v2")
    for bundle_name, bundle in zip(operands._fields, operands):
        h.update(f"{bundle_name}:{type(bundle).__name__}|".encode())
        for name, value in zip(bundle._fields, bundle):
            host = np.ascontiguousarray(np.asarray(value))
            h.update(f"{name}|{host.shape}|{host.dtype.str}|".encode())
            h.update(memoryview(host).cast("B"))
    return h.hexdigest()


def expected_cold_type():
    """The cold-bundle type full_column selects in the current GPUWRF_THOMPSON_MIXED_PHASE_WRF mode."""
    from gpuwrf.physics import thompson_tables as tt

    return tt.WrfColdCollectionTables if _mixed_mode() else tt.ColdCollectionTables


def applies(namelist) -> bool:
    """True when the step programs of ``namelist`` reach the native Thompson full-column kernel."""
    if not TABLE_ARGS or int(namelist.mp_physics) != 8 or not bool(namelist.run_physics):
        return False
    from gpuwrf.physics import thompson_column as tc

    return bool(tc._full_column_enabled())


class _Bound(NamedTuple):
    operands: ThompsonTableOperands
    digest: str


# Keyed by device AND table-selection mode: a mode switch never reuses the other mode's operands.
_BOUND: dict[tuple[str, int, bool], _Bound] = {}


def _alias_or_upload(value, module_leaf, device):
    """Commit ``value`` on ``device``, aliasing ``module_leaf``'s buffer when the bytes are equal."""
    host = np.asarray(value)
    if module_leaf is not None:
        resident = np.asarray(module_leaf)
        if resident.dtype == host.dtype and resident.shape == host.shape and np.array_equal(
                resident.view(np.uint8), host.view(np.uint8)):
            return jax.device_put(module_leaf, device)
    return jax.device_put(host, device)


def _bound_entry(device) -> _Bound:
    """One committed f64 copy per (device, mode), shared by every domain (built on the host, never in a trace)."""
    key = (device.platform, int(device.id), _mixed_mode())
    entry = _BOUND.get(key)
    if entry is not None:
        return entry
    from gpuwrf.physics import thompson_tables as tt

    tables, cold = _sources()
    if type(cold) is not expected_cold_type():
        raise RuntimeError("Thompson cold-table selection changed during bind; refusing an inconsistent binding")
    module_cold = tt.ColdCollectionTables(*list(tt.COLD_COLLECTION_TABLES))
    module_fields = module_cold._fields
    bound_tables = type(tables)(*(_alias_or_upload(v, v, device) for v in tables))
    bound_cold = type(cold)(*(
        _alias_or_upload(v, getattr(module_cold, name) if name in module_fields else None, device)
        for name, v in zip(cold._fields, cold)))
    bound = ThompsonTableOperands(bound_tables, bound_cold)
    leaves = jax.tree.leaves(bound)
    if any(isinstance(leaf, jax.core.Tracer) for leaf in leaves):
        raise RuntimeError("bind_thompson_table_operands must run outside a trace (FINDINGS E206)")
    if any(np.dtype(leaf.dtype) != np.float64 for leaf in leaves):
        raise ValueError("Thompson table operands must stay DOUBLE (WRF R8SIZE); enable jax x64")
    entry = _Bound(bound, content_digest(bound))  # once per (device, mode): the checkpoint identity
    _BOUND[key] = entry
    return entry


def device_operands(device) -> ThompsonTableOperands:
    return _bound_entry(device).operands


def bound_digest(operands) -> str:
    """Content digest recorded when ``operands`` were bound; refuses operands this module did not bind."""
    for entry in _BOUND.values():
        if entry.operands is operands:
            return entry.digest
    raise ValueError("Thompson table operands were not bound by bind_thompson_table_operands; refusing to attest them")


def bind_thompson_table_operands(namelist, device=None):
    """Attach the shared device tables to ``namelist`` when the flag applies; else return it unchanged."""
    if not applies(namelist):
        return namelist
    from dataclasses import replace

    if device is None:
        from gpuwrf.runtime.operational_mode import _operational_device
        device = _operational_device()
    return replace(namelist, thompson_table_operands=device_operands(device))


def checkpoint_split(namelist):
    """(namelist without bound operands, ThompsonTableOperandsRef | None) for a pickle payload."""
    from dataclasses import is_dataclass, replace

    operands = getattr(namelist, "thompson_table_operands", None) if is_dataclass(namelist) else None
    if operands is None:
        return namelist, None
    if isinstance(operands, ThompsonTableOperandsRef):
        return replace(namelist, thompson_table_operands=None), operands
    return replace(namelist, thompson_table_operands=None), ThompsonTableOperandsRef(bound_digest(operands))


def checkpoint_restore(namelist, ref):
    """Re-bind in the current mode; REFUSE unless the re-bound operands carry the checkpoint's content digest."""
    if ref is None:
        return namelist
    if not applies(namelist):
        raise ValueError("Thompson table-operand checkpoint reference, but GPUWRF_THOMPSON_TABLE_ARGS does not "
                         "apply to this namelist; refusing to resume with a different step program")
    restored = bind_thompson_table_operands(namelist)
    if bound_digest(restored.thompson_table_operands) != ref.digest:
        raise ValueError("checkpoint was written with other Thompson table operands (mode or table bytes); "
                         "refusing to resume")
    return restored
