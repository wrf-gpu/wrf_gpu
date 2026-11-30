import runpy
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from gpuwrf.kernels import layout_pin
from gpuwrf.runtime.operational_mode import _use_root_noah_seam


@pytest.mark.parametrize("value,expected", [(None, True), ("1", True), ("0", False)])
def test_root_noah_seam_import_default_and_override(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("GPUWRF_ROOT_NOAH_SEAM", raising=False)
    else:
        monkeypatch.setenv("GPUWRF_ROOT_NOAH_SEAM", value)
    assert runpy.run_path(layout_pin.__file__)["ROOT_NOAH_SEAM"] is expected


@pytest.mark.parametrize("enabled,shape,spacing,boundary,specified,expected", [
    (True, (70, 120), (9000, 9000), True, True, True),
    (False, (70, 120), (9000, 9000), True, True, False),
    (True, (64, 64), (9000, 9000), True, True, False),
    (True, (17, 241), (9000, 9000), True, True, True),
    (True, (70, 120), (9000, 9000), True, False, False),
    (True, (70, 120), (9000, 9000), False, True, False),
    (True, (70, 120), (3000, 3000), True, True, False),
    (True, (70, 120), (9000, 3000), True, True, False),
])
def test_root_selection(monkeypatch, enabled, shape, spacing, boundary, specified, expected):
    monkeypatch.setattr(layout_pin, "ROOT_NOAH_SEAM", enabled)
    ny, nx = shape
    dx_m, dy_m = spacing
    nl = SimpleNamespace(
        run_boundary=boundary,
        grid=SimpleNamespace(bc=SimpleNamespace(source="wrfbdy"),
                             projection=SimpleNamespace(ny=ny, nx=nx, dx_m=dx_m, dy_m=dy_m)),
        boundary_config=SimpleNamespace(force_geopotential=specified),
    )
    assert _use_root_noah_seam(nl) is expected


def test_full_noah_groups_share_one_barrier():
    def outputs(land, forcing, diag, flux):
        a, b, c, d = layout_pin.array_firewall(({"land": land}, (forcing, None), diag, flux))
        assert b[1] is None
        return a["land"], b[0], c, d

    arg = jax.ShapeDtypeStruct((70, 120), jnp.float32)
    graph = jax.make_jaxpr(outputs)(arg, arg, arg, arg).jaxpr
    barrier, = graph.eqns
    assert barrier.primitive.name == "optimization_barrier"
    assert tuple(barrier.invars) == tuple(graph.invars)
    assert tuple(barrier.outvars) == tuple(graph.outvars)
