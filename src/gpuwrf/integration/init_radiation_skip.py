"""No t=0 radiation solve at init when nothing reads it (GPUWRF_SKIP_INIT_RADIATION, default on since v0.5.3;
=0 restores the solve).

WRF has no radiation call at initialization: ``radiation_driver`` first runs at itimestep 1,
before the surface driver (``module_radiation_driver.F``). The port seeds the held Noah-MP
radiation (``carry.noahmp_rad``) and the RRTMG driver diagnostics with one eager t=0 solve per
domain (``noahmp_initial_rad``). The first step overwrites both: ``run_radiation`` is true at step 1,
``_refresh_rrtmg_driver`` replaces rate and diagnostics before the land model, and the Noah-MP
tuple is rebuilt from the refreshed diagnostics; only ``shadow_height_m`` survives, and the loader
keeps that from the carry template (``preserve_initial_height``).

The seed is read before step 1 only by the lead-zero history frame (``emit_initial_history``)
and by resumed/branched runs, so the switch applies to neither, and only the plain single-member
forward run requests it (DFI, restart hydration, batch and the two-way initial feedback keep the
solve). In its place the loader seeds zeros with the exact pytree, shapes, dtypes and weak types
of the solve's result, taken from an abstract trace of the same function (no lowering, no
compile, no execution); if that trace fails the solve runs as before. The step programs see the
same avals, so their compiled programs and AOT keys do not change.
"""
from __future__ import annotations

import os
from typing import Any, Callable

SWITCH = "GPUWRF_SKIP_INIT_RADIATION"


def requested(config: Any) -> tuple[bool, str | None]:
    """(skip?, reason it does not) for the main nested run under ``config``."""
    if os.environ.get(SWITCH, "1").strip().lower() not in {"1", "true", "yes", "on"}:
        return False, "switch off"
    if bool(getattr(config, "emit_initial_history", False)):
        return False, "lead-zero history reads the t=0 radiation"
    if getattr(config, "resume_checkpoint", None) is not None or getattr(config, "branch_from", None) is not None:
        return False, "resumed or branched run"
    return True, None


def _zeros(shape_dtype: Any) -> Any:
    import jax.numpy as jnp
    from jax._src.lax import lax as lax_internal

    value = jnp.zeros(shape_dtype.shape, shape_dtype.dtype)
    if getattr(shape_dtype, "weak_type", False):
        value = lax_internal._convert_element_type(value, shape_dtype.dtype, weak_type=True)
    return value


def zero_seed(solve: Callable[..., Any], *args: Any) -> Any:
    """Zeros shaped exactly like ``solve(*args)`` (abstract trace only)."""
    import jax

    return jax.tree_util.tree_map(_zeros, jax.eval_shape(solve, *args))


__all__ = ["SWITCH", "requested", "zero_seed"]
