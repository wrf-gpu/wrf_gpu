"""Regression for the small-grid Noah/sfclay phase boundary."""
import jax
import jax.numpy as jnp
import pytest

from gpuwrf.kernels import layout_pin


@pytest.mark.parametrize(('shape', 'active'), [((64, 64), True), ((72, 57), False)])
def test_only_surface_outputs_are_fenced(monkeypatch, shape, active):
    monkeypatch.setattr(layout_pin, 'SMALL_GRID_SURFACE_LAYOUT', True)
    assert layout_pin.surface_plane_layout((44, *shape)) is active
    inputs = tuple(jnp.array(i, dtype=jnp.float32) for i in range(4))

    def boundary(*values):
        return layout_pin._noah_surface_outputs(values, shape)

    graph = jax.make_jaxpr(boundary)(*inputs).jaxpr
    fences = [e for e in graph.eqns if e.primitive.name == 'optimization_barrier']
    if active:
        fence, = fences
        assert tuple(fence.invars) == tuple(graph.invars[2:])
        assert tuple(graph.outvars) == (*graph.invars[:2], *fence.outvars)
    else:
        assert not fences
        assert tuple(graph.outvars) == tuple(graph.invars)


def test_flattened_noah_columns_keep_original_fence(monkeypatch):
    monkeypatch.setattr(layout_pin, 'SMALL_GRID_SURFACE_LAYOUT', True)
    assert not layout_pin.surface_plane_layout((12,))
    values = (jnp.ones(12),) * 4
    graph = jax.make_jaxpr(lambda *xs: layout_pin._noah_surface_outputs(xs, (12,)))(*values).jaxpr
    fence, = [eq for eq in graph.eqns if eq.primitive.name == 'optimization_barrier']
    assert tuple(fence.invars) == tuple(graph.invars)


@pytest.mark.parametrize(('enabled', 'shape', 'expected'), [
    (True, (54, 57), True),
    (True, (72, 57), False),
    (False, (54, 57), False),
])
def test_mynn_length_fences_the_column_output(monkeypatch, enabled, shape, expected):
    monkeypatch.setattr(layout_pin, 'SMALL_GRID_SURFACE_LAYOUT', enabled)

    def to_mynn_length(length):
        return layout_pin.mynn_length_firewall(jnp.moveaxis(length, 0, -1), shape)

    arg = jax.ShapeDtypeStruct((44, *shape), jnp.float32)
    graph = jax.make_jaxpr(to_mynn_length)(arg).jaxpr
    transpose, = [eq for eq in graph.eqns if eq.primitive.name == 'transpose']
    fences = [eq for eq in graph.eqns if eq.primitive.name == 'optimization_barrier']
    if expected:
        fence, = fences
        assert tuple(fence.invars) == tuple(transpose.outvars)
        assert tuple(graph.outvars) == tuple(fence.outvars)
    else:
        assert not fences
        assert tuple(graph.outvars) == tuple(transpose.outvars)


@pytest.mark.parametrize(('enabled', 'shape', 'fenced'), [
    (True, (51, 54), True),
    (True, (72, 57), False),
    (False, (51, 54), False),
])
def test_step_diffusion_inputs_get_their_own_operands(monkeypatch, enabled, shape, fenced):
    from collections import namedtuple
    monkeypatch.setattr(layout_pin, 'SMALL_GRID_SURFACE_LAYOUT', enabled)
    reference_type = namedtuple('Reference', ('theta',))

    def inputs(theta, metric, base):
        reference, namelist, base_state = layout_pin.step_diffusion_firewall(
            reference_type(theta), {'metric': metric}, (base,))
        return reference.theta, namelist['metric'], base_state[0]

    args = (jnp.ones((44, *shape), jnp.float32), jnp.ones(shape, jnp.float32), jnp.ones((44, *shape), jnp.float32))
    graph = jax.make_jaxpr(inputs)(*args).jaxpr
    fences = [eq for eq in graph.eqns if eq.primitive.name == 'optimization_barrier']
    if fenced:
        fence, = fences
        assert set(fence.invars) == set(graph.invars)
        assert set(graph.outvars) == set(fence.outvars)
    else:
        assert not fences
        assert tuple(graph.outvars) == tuple(graph.invars)
