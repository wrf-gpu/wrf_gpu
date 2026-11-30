"""GPUWRF_BOUNDARY_RETILE: the re-tiled lateral-boundary ring kernels are byte-identical to the released tiling.

CPU interpreter, all four kernels (boundary_ring_relax_real, boundary_spec_final_real,
boundary_dry_relax_real, boundary_ring_update_real), level counts that are and are not
multiples of the tile, nz = 1 (mu), windowed and full record stacks, with/without base,
relax, coupling and in-kernel mass. A geometry mutant (one level tile short) must be caught.
Only the launch geometry changes, so the reference is the released kernel itself; WRF
fidelity of that kernel is covered by its own oracles (this is a bitwise refactor gate).
"""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

from gpuwrf.kernels import dyn_boundary_fp32 as kb
from gpuwrf.kernels import dyn_ring_relax_fp32 as kr

F32 = np.float32
SHAPES = ((11, 14, 45), (5, 12, 70), (9, 11, 33), (17, 13, 64), (1, 12, 40), (45, 9, 40))


def _rng(seed):
    return np.random.default_rng(seed)


def _ring_relax_cases(nz, ny, nx, rng, relax=5, spec=1):
    side_len = max(ny, nx)
    field = jnp.asarray(rng.normal(size=(nz, ny, nx)).astype(F32))
    value = jnp.asarray(rng.normal(size=(4, relax+1, nz, side_len)).astype(F32))
    rate = jnp.asarray(rng.normal(size=(4, relax+1, nz, side_len)).astype(F32))
    fcx = jnp.asarray(rng.uniform(.1, 1, size=(relax+1,)).astype(F32))
    gcx = jnp.asarray(rng.uniform(.1, 1, size=(relax+1,)).astype(F32))
    mass = (jnp.asarray(rng.uniform(8e4, 1e5, size=(ny, nx)).astype(F32)),
            jnp.asarray(rng.uniform(0, 1, size=(nz,)).astype(F32)), jnp.asarray(rng.uniform(0, 1e3, size=(nz,)).astype(F32)))
    for r in (rate, None):
        for m in (None, mass):
            yield lambda r=r, m=m: kr.ring_relax_tendency(field, value, r, fcx, gcx, spec=spec, relax=relax, mass=m)
    values = jnp.asarray(rng.normal(size=(3, 4, 2, nz, side_len)).astype(F32))
    for s in (1, 2):
        yield lambda s=s: kr.ring_spec_final(values, mass[0], mass[1], mass[2], spec=s)


def _boundary_cases(nz, ny, nx, rng, relax=5, spec=1, records=3, interval=10800.0):
    side_len = max(ny, nx) + 1
    mu = jnp.asarray(rng.uniform(8e4, 1e5, size=(ny, nx)).astype(F32))
    c1 = jnp.asarray(rng.uniform(0, 1, size=(nz,)).astype(F32))
    c2 = jnp.asarray(rng.uniform(0, 1e3, size=(nz,)).astype(F32))
    msf = jnp.asarray(rng.uniform(.9, 1.1, size=(ny, nx)).astype(F32))
    fcx = jnp.asarray(rng.uniform(.1, 1, size=(relax+1,)).astype(F32))
    gcx = jnp.asarray(rng.uniform(.1, 1, size=(relax+1,)).astype(F32))
    field = jnp.asarray((300 + rng.normal(size=(nz, ny, nx))).astype(F32))
    lead = jnp.asarray(4321.0, jnp.float32)
    for rec in (1, records):
        leaf = jnp.asarray((300 + rng.normal(size=(rec, 4, relax+1, nz, side_len))).astype(F32))
        for kind in ('theta', 'u', 'v', 'ph', 'mu') if nz == 1 or rec == 1 else ('theta', 'u', 'w'):
            for coupled in (False, True):
                yield lambda leaf=leaf, kind=kind, coupled=coupled: kb.dry_relax(
                    field, mu, c1, c2, msf, leaf, lead, interval, fcx, gcx, kind=kind, coupled=coupled,
                    spec=spec, relax=relax)
        base = jnp.asarray(rng.normal(size=leaf.shape).astype(F32))
        for do_relax in (False, True):
            yield lambda leaf=leaf, do_relax=do_relax: kb.ring_update(
                field, leaf, lead, interval, fcx, gcx, spec=spec, relax=relax, do_relax=do_relax)
            yield lambda leaf=leaf, base=base, do_relax=do_relax: kb.ring_update(
                field, leaf, lead, interval, fcx, gcx, spec=spec, relax=relax, do_relax=do_relax, base=base)
    # windowed record stack (root record window): base slot 1, last = records-2 of a 5-record stack
    leaf = jnp.asarray((300 + rng.normal(size=(records, 4, relax+1, nz, side_len))).astype(F32))
    window = jnp.asarray([1, 3], jnp.int32)
    yield lambda: kb.dry_relax(field, mu, c1, c2, msf, leaf, jnp.asarray(14000.0, jnp.float32), interval, fcx, gcx,
                               kind='theta', coupled=False, spec=spec, relax=relax, window=window)
    yield lambda: kb.ring_update(field, leaf, jnp.asarray(14000.0, jnp.float32), interval, fcx, gcx,
                                 spec=spec, relax=relax, do_relax=True, window=window)
    # storage dtype kept by ring_update (bf16 carry leaf)
    yield lambda: kb.ring_update(field.astype(jnp.bfloat16), leaf, lead, interval, fcx, gcx,
                                 spec=spec, relax=relax, do_relax=True)


def _run(make, kt, monkeypatch):
    monkeypatch.setattr(kb, 'RETILE_KT', kt)
    out = make()
    return np.asarray(out.astype(jnp.float32) if out.dtype == jnp.bfloat16 else out).tobytes()


@pytest.mark.parametrize('shape', SHAPES, ids=lambda s: 'x'.join(map(str, s)))
def test_retiled_ring_kernels_are_byte_identical(shape, monkeypatch):
    nz, ny, nx = shape
    rng = _rng(nz * 1000 + nx)
    makers = list(_ring_relax_cases(nz, ny, nx, rng)) + list(_boundary_cases(nz, ny, nx, rng))
    kts = (8, 2, 16, 32) if nz >= 17 else (8,)
    for i, make in enumerate(makers):
        ref = _run(make, 0, monkeypatch)
        for kt in kts:
            assert _run(make, kt, monkeypatch) == ref, (shape, i, kt)


def test_retile_geometry_mutant_is_caught(monkeypatch):
    """One level tile short (the top levels never written) must differ from the released kernel."""
    nz, ny, nx = 11, 14, 45
    makers = list(_ring_relax_cases(nz, ny, nx, _rng(3)))[:1] + list(_boundary_cases(nz, ny, nx, _rng(4)))[:1]
    refs = [_run(m, 0, monkeypatch) for m in makers]
    real = kb.retile_launch
    monkeypatch.setattr(kb, 'retile_launch', lambda nz, kt: (real(nz, kt)[0] - 1, real(nz, kt)[1]) if kt else real(nz, kt))
    for make, ref in zip(makers, refs):
        assert _run(make, 8, monkeypatch) != ref


def test_retile_switch_parsing_and_registry():
    from gpuwrf.runtime.aot_cheap_key import IMPORT_TIME_ENV_CONSTANTS
    assert ('gpuwrf.kernels.dyn_boundary_fp32', 'RETILE_KT') in IMPORT_TIME_ENV_CONSTANTS
    parse = kb._retile_levels
    assert [parse(v) for v in (None, '', '0', 'off', 'on', '1', '2', '4', '8', '16', '32')] == [0, 0, 0, 0, 8, 8, 2, 4, 8, 16, 32]
    for bad in ('3', '44', '64', 'yes please'):
        with pytest.raises(ValueError):
            parse(bad)
    assert kb.retile_launch(44, 0) == (44, 1) and kb.retile_launch(44, 8) == (6, 4) and kb.retile_launch(1, 8) == (1, 4)
    assert kb.retile_launch(45, 2) == (23, 2)


@pytest.mark.parametrize('value,expected', [(None, 8), ('on', 8), ('1', 8), ('0', 0), ('off', 0), ('', 0), ('4', 4)])
def test_retile_import_default_and_override(monkeypatch, value, expected):
    """Unset selects the re-tiled kernels (8 levels per program); 0/off is the rollback to the released tiling."""
    import runpy
    if value is None:
        monkeypatch.delenv('GPUWRF_BOUNDARY_RETILE', raising=False)
    else:
        monkeypatch.setenv('GPUWRF_BOUNDARY_RETILE', value)
    assert runpy.run_path(kb.__file__)['RETILE_KT'] == expected


def test_retile_import_refuses_unknown_value(monkeypatch):
    import runpy
    monkeypatch.setenv('GPUWRF_BOUNDARY_RETILE', '3')
    with pytest.raises(ValueError):
        runpy.run_path(kb.__file__)
