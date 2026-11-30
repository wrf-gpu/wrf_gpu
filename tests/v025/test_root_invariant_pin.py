"""GPUWRF_E41_ROOT_INVARIANTS: layout-only pin of the nine specified-root loop invariants.

Source lane: evidence-55e4d8672a (c1 measurement) with the main-source helper staged by evidence-f5f76d3088.
The nine slots were measured on main's real d01 program (v0.5.2 GPU compile, 9 of 212
rank >= 2 loop slots not row-major): aux4 SST, Noah tbot, msftx, msfty, sina and the
u/v/w/theta tendency buffers. These tests are structural regression checks, not fidelity.
"""
from collections import namedtuple
import inspect

import jax
import jax.numpy as jnp
import numpy as np

from gpuwrf.contracts.grid import DycoreMetrics
from gpuwrf.contracts.state import Tendencies
from gpuwrf.io.lower_boundary import LowerBoundary
from gpuwrf.kernels import layout_pin
from gpuwrf.runtime import aot_cheap_key, operational_mode as om

NY, NX, NZ = 3, 4, 2
PINNED_METRICS = ("msftx", "msfty", "sina")
PINNED_TENDENCIES = ("u", "v", "w", "theta")


class _Namelist:
    """Stand-in with OperationalNamelist's pytree child order."""

    def __init__(self, children, aux="aux"):
        self.children, self.aux = tuple(children), aux

    def tree_flatten(self):
        return self.children, self.aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(children, aux)


def _metrics(arrays):
    obj = object.__new__(DycoreMetrics)
    return DycoreMetrics.tree_unflatten(("provenance", "real"), arrays) if arrays is not None else obj


def _build(values):
    names = DycoreMetrics._array_names()
    it = iter(values)
    tendencies = Tendencies(*(next(it) for _ in Tendencies.__slots__))
    metrics = _metrics(tuple(next(it) for _ in names))
    tbot, shdfac, sst, other = next(it), next(it), next(it), next(it)
    lower_fields = {name: (sst if name == "sst" else other) for name in LowerBoundary._fields}
    clock = namedtuple("Clock", ("lower_boundary", "seconds"))(LowerBoundary(**lower_fields), other)
    namelist = _Namelist((tendencies, metrics, "radiation", None, None, (tbot, shdfac), "lower"))
    return namelist, clock


def _n_values():
    return len(Tendencies.__slots__) + len(DycoreMetrics._array_names()) + 4


def _flat(namelist, clock):
    tendencies, metrics, *_rest, noah_case, _lower = namelist.children
    out = [getattr(tendencies, name) for name in Tendencies.__slots__]
    out += list(metrics.tree_flatten()[0])
    out += [noah_case[0], noah_case[1], clock.lower_boundary.sst, clock.seconds]
    return out


def test_real_interfaces_still_match_the_helper():
    assert set(PINNED_METRICS) <= set(DycoreMetrics._array_names())
    assert set(PINNED_TENDENCIES) <= set(Tendencies.__slots__)
    assert "sst" in LowerBoundary._fields
    source = inspect.getsource(om.OperationalNamelist.tree_flatten)
    order = [source.index(token) for token in (
        "self.tendencies,", "self.metrics,", "self.radiation_static,", "self.gwdo_statics,",
        "self.data_assimilation,", "noahmp_case,\n", "children += (self.lower_boundary,)")]
    assert order == sorted(order)


def test_default_is_off_and_registered_in_the_aot_key():
    assert ("gpuwrf.kernels.layout_pin", "PIN_ROOT_INVARIANTS") in aot_cheap_key.IMPORT_TIME_ENV_CONSTANTS
    source = inspect.getsource(layout_pin)
    assert 'PIN_ROOT_INVARIANTS = os.environ.get("GPUWRF_E41_ROOT_INVARIANTS", "0") == "1"' in source


def test_exactly_the_nine_invariants_get_a_row_major_constraint():
    count = _n_values()
    args = [jnp.full((NZ, NY, NX), float(i + 1), jnp.float32) for i in range(count)]

    def pinned(*values):
        return _flat(*layout_pin.pin_root_invariants(*_build(values)))

    graph = jax.make_jaxpr(pinned)(*args).jaxpr
    assert {eq.primitive.name for eq in graph.eqns} == {"layout_constraint"}
    names = (list(Tendencies.__slots__) + list(DycoreMetrics._array_names())
             + ["tbot", "shdfac", "sst", "other"])
    expected = set(PINNED_TENDENCIES) | set(PINNED_METRICS) | {"tbot", "sst"}
    constrained = {}
    for eq in graph.eqns:
        (source,), (result,) = eq.invars, eq.outvars
        assert tuple(eq.params["layout"].major_to_minor) == (0, 1, 2)
        constrained[names[graph.invars.index(source)]] = result
    assert set(constrained) == expected and len(graph.eqns) == 9
    for name, invar, outvar in zip(names, graph.invars, graph.outvars, strict=True):
        assert outvar is (constrained[name] if name in expected else invar)
    # Layout only: the values are returned bit for bit.
    for before, after in zip(args, jax.jit(pinned)(*args), strict=True):
        assert np.asarray(before).tobytes() == np.asarray(after).tobytes()


def test_absent_optional_inputs_are_left_alone():
    namelist = _Namelist((None, None, "radiation", None, None, None))
    clock = namedtuple("Clock", ("lower_boundary",))(None)
    pinned_namelist, pinned_clock = layout_pin.pin_root_invariants(namelist, clock)
    assert pinned_namelist.children == namelist.children and pinned_namelist.aux == namelist.aux
    assert pinned_clock is clock


def test_only_a_specified_root_selects_the_pin():
    source = inspect.getsource(om._advance_chunk_fori.__wrapped__)
    assert "layout_pin.PIN_ROOT_INVARIANTS and _acoustic_lateral_bc_flags(namelist)[1]" in source
    assert "if pin_root else (namelist, clock_base)" in source
