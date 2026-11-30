"""LW and SW coefficient tables clamp both ends of the row index."""

import jax
import numpy as np
import pytest
from jax.extend.core import jaxprs_in_params

from gpuwrf.physics import rrtmg_constants, rrtmg_lw, rrtmg_sw


def _gather_modes(jaxpr):
    for eqn in jaxpr.eqns:
        if eqn.primitive is jax.lax.gather_p:
            yield eqn.params["mode"]
        for nested in jaxprs_in_params(eqn.params):
            yield from _gather_modes(nested)


@pytest.mark.parametrize("solver", [rrtmg_lw, rrtmg_sw])
def test_coefficient_row_gather_mode(solver, monkeypatch):
    table = jax.ShapeDtypeStruct((3, 2), np.float32)
    indices = jax.ShapeDtypeStruct((2, 3), np.int32)
    modes = jax.lax.GatherScatterMode
    selector = jax.jit(solver._take_rows)
    try:
        for enabled, expected in ((False, modes.FILL_OR_DROP), (True, modes.CLIP)):
            monkeypatch.setattr(rrtmg_constants, "CLIP_COEFFICIENT_ROWS", enabled)
            selector.clear_cache()
            traced = selector.trace(table, indices).jaxpr
            assert list(_gather_modes(traced)) == [expected], (solver.__name__, enabled)
    finally:
        selector.clear_cache()


@pytest.mark.parametrize("solver", [rrtmg_lw, rrtmg_sw])
def test_clipped_coefficient_rows_preserve_selected_bits(solver, monkeypatch):
    # Distinguish both edges, signed zero and separately encoded NaNs.
    bits = np.array(
        [[0x80000000, 0x7FC01111], [0, 0x7FC02222], [0x7F800000, 0xFF800000]],
        dtype=np.uint32,
    )
    indices = np.array([[-2147483648, -1, 0], [1, 2, 2147483647]], dtype=np.int32)
    expected = bits[[[0, 0, 0], [1, 2, 2]]]
    take_rows = jax.jit(solver._take_rows)
    try:
        for enabled in (False, True):
            monkeypatch.setattr(rrtmg_constants, "CLIP_COEFFICIENT_ROWS", enabled)
            take_rows.clear_cache()
            actual = np.asarray(take_rows(bits.view(np.float32), indices))
            np.testing.assert_array_equal(actual.view(np.uint32), expected)
    finally:
        take_rows.clear_cache()
