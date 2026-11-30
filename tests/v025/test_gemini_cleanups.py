"""GPUWRF_GEMINI_CLEANUPS parts (evidence-ddfc4e317d, default ON since v0.5.3, =0 rolls back): CPU unit gates.

Kernel parts are compared ON vs OFF in the Pallas interpreter on synthetic operands that take every branch, with
finite operands (identical bytes) and with NaN / +Inf / -Inf operands (the same cells stay non-finite): regression
identity only; the real-state carry comparison is in proofs/evidence_ddfc4e317d/RESULT.md.
"""
import inspect
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gpuwrf.kernels import gemini_cleanups as gem


def test_parts_parse_sorted_and_registered():
    from gpuwrf.runtime import aot_cheap_key
    assert gem.parse_parts("") == () and gem.parse_parts("0") == ()
    assert gem.parse_parts("1") == gem.ALL_PARTS == ("dpn", "mcheck")
    assert gem.parse_parts("mcheck_dpn_mcheck") == ("dpn", "mcheck")
    for dropped in ("selfsub", "pd8", "div", "zolrib", "dpn_nosuchpart"):   # tried and dropped parts are not selectable
        with pytest.raises(ValueError):
            gem.parse_parts(dropped)
    assert ("gpuwrf.kernels.gemini_cleanups", "PARTS") in aot_cheap_key.IMPORT_TIME_ENV_CONSTANTS


def test_default_is_on_and_zero_rolls_back():
    import inspect
    import os
    assert 'os.environ.get("GPUWRF_GEMINI_CLEANUPS", "1")' in inspect.getsource(gem)   # unset -> all parts
    value = os.environ.get("GPUWRF_GEMINI_CLEANUPS")
    assert gem.PARTS == gem.parse_parts("1" if value is None else value)
    assert gem.parse_parts("0") == () and not any(part in gem.parse_parts("0") for part in gem.ALL_PARTS)


def _bytes_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert a.tobytes() == b.tobytes()


def _same_bits_or_same_nonfinite(a, b):
    """Every value agrees: identical bytes where finite, and NaN / +Inf / -Inf sit in the same cells."""
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape
    finite = np.isfinite(a)
    assert np.array_equal(finite, np.isfinite(b))
    assert a[finite].tobytes() == b[finite].tobytes()
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.array_equal(np.isposinf(a), np.isposinf(b)) and np.array_equal(np.isneginf(a), np.isneginf(b))
    return int((~finite).sum())


def _moisture_columns():
    rng = np.random.default_rng(7)
    ncol, nz = 300, 9   # > 2 blocks of 128, last block partly padded
    qv = rng.uniform(1e-4, 1e-2, (ncol, nz)).astype(np.float32)
    qc = rng.uniform(-1e-6, 1e-5, (ncol, nz)).astype(np.float32)   # some negative condensate
    qi = rng.uniform(-1e-6, 1e-5, (ncol, nz)).astype(np.float32)
    qv[::7, :3] = -2e-4                 # borrowing down to the surface: repaid from the column
    qv[5::11] = -1e-3                   # whole column negative: nothing to repay from (aa >= .5 or no mass)
    qv[3::13, 4] = -0.0                 # signed zero survives
    thl = rng.uniform(280, 320, (ncol, nz)).astype(np.float32)
    dp = rng.uniform(500, 3000, (ncol, nz)).astype(np.float32)
    exner = rng.uniform(.6, 1., (ncol, nz)).astype(np.float32)
    return [qv, qc, qi, thl, dp, exner]


def _moisture_arms(monkeypatch, fields):
    from gpuwrf.kernels import phys_mynn_cloudmix as cm
    args = tuple(jnp.asarray(a) for a in fields)
    monkeypatch.setattr(gem, "PARTS", ())
    off = jax.jit(lambda *a: cm.moisture_check(*a))(*args)
    monkeypatch.setattr(gem, "PARTS", ("mcheck",))
    on = jax.jit(lambda *a: cm.moisture_check(*a))(*args)
    return on, off


def test_moisture_check_masked_sweeps_are_byte_identical(monkeypatch):
    """Columns without a deficit, with a repaid surface deficit (aa < .5) and with an unrepayable one (aa >= .5)."""
    fields = _moisture_columns()
    on, off = _moisture_arms(monkeypatch, fields)
    for a, b in zip(on, off, strict=True):
        _bytes_equal(a, b)
    # the test is not vacuous: the repay sweep changed some columns and left others alone
    changed = (np.asarray(off[0]) != np.maximum(fields[0], np.float32(1e-20))).any(axis=1)
    assert changed.any() and (~changed).any()


@pytest.mark.parametrize("field", [0, 1, 2, 3, 4, 5])   # qv, qc, qi, thl, dp, exner
def test_moisture_check_masks_do_not_hide_nonfinite_values(monkeypatch, field):
    """NaN / +Inf / -Inf in any operand reach the same output cells with and without the masks (deficit and clean columns)."""
    fields = _moisture_columns()
    bad = fields[field]
    for k, value in enumerate((np.nan, np.inf, -np.inf)):
        bad[20 + k, 2 * k] = value          # clean columns
        bad[7 * (3 + k), 1 + k] = value     # columns with a repaid surface deficit
        bad[5 + 11 * (2 + k), 8 - k] = value   # columns that are negative throughout
        bad[140 + k, 0] = value             # surface level, second block
    on, off = _moisture_arms(monkeypatch, fields)
    nonfinite = sum(_same_bits_or_same_nonfinite(a, b) for a, b in zip(on, off, strict=True))
    assert nonfinite > 0     # the bad values did reach the outputs in both arms


def _dpn_arms(top_lid, split, nonfinite=False):
    """ON and OFF leaves of the large-step u/v kernel pair in the interpreter (fresh trace per arm)."""
    from gpuwrf.kernels import dyn_uvtend_fp32 as uv
    rng = np.random.default_rng(11)
    nz, ny, nx = 6, 7, 9
    r = lambda *shape, lo=.5, hi=1.5: jnp.asarray(rng.uniform(lo, hi, shape).astype(np.float32))
    m = types.SimpleNamespace(
        c1h=r(nz), c2h=r(nz), c1f=r(nz + 1), c2f=r(nz + 1), rdnw=r(nz, lo=-2, hi=-1), fnm=r(nz), fnp=r(nz),
        msfux=r(ny, nx + 1), msfuy=r(ny, nx + 1), msfvx=r(ny + 1, nx), msfvy=r(ny + 1, nx), msfty=r(ny, nx),
        f=r(ny, nx, lo=-1e-4, hi=1e-4), e=r(ny, nx, lo=-1e-4, hi=1e-4), cosa=r(ny, nx), sina=r(ny, nx, lo=-1, hi=1))
    args = (r(nz, ny, nx + 1), r(nz, ny + 1, nx), r(nz, ny, nx + 1, lo=-9, hi=9), r(nz, ny + 1, nx, lo=-9, hi=9),   # ut vt u v
            r(nz + 1, ny, nx, lo=-1, hi=1), r(nz + 1, ny, nx, lo=-50, hi=50), r(nz, ny, nx, lo=-900, hi=900),       # w ph p
            r(nz, ny, nx, lo=3e4, hi=1e5), r(nz, ny, nx, lo=-.02, hi=.02), r(nz, ny, nx, lo=.8, hi=3.),             # pb al alt
            r(nz, ny, nx, lo=1e2, hi=1e5), r(nz, ny, nx + 1), r(nz, ny + 1, nx),                                    # php cqu cqv
            r(ny, nx, lo=8e4, hi=9e4), r(ny, nx, lo=-500, hi=500), r(ny, nx, lo=8e4, hi=9e4))                       # mub mup mus
    coef = r(5)
    if nonfinite:   # p is operand 6: bad values at the bottom, interior and top levels the dpn faces read
        p = np.array(args[6])
        for n, (k, j, i) in enumerate(((0, 1, 2), (1, 3, 4), (2, 5, 6), (nz - 1, 2, 7), (nz - 2, 4, 1), (3, 0, 0), (3, ny - 1, nx - 1))):
            p[k, j, i] = (np.nan, np.inf, -np.inf)[n % 3]
        args = args[:6] + (jnp.asarray(p),) + args[7:]
    out = []
    for masked in (False, True):
        uv._MASKED_DPN = masked
        out.append(jax.tree.leaves(jax.jit(lambda a, c: uv.large_step_uv_fp32(
            *a, m, c, rdx=1 / 3000., rdy=1 / 3000., top_lid=top_lid, curvature=True, split=split, interpret=True))(args, coef)))
    uv._MASKED_DPN = False
    return out


def test_dpn_masked_loads_are_byte_identical():
    """Same selection, same values. Run without FMA: with the default ISA XLA:CPU contracts a*b+c inside the
    interpreted kernel, and which pairs it contracts follows the fused expression shape (evidence-a987e7e24d FMA probe)."""
    import os, subprocess, sys
    from pathlib import Path
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_cpu_enable_fast_math=false --xla_cpu_max_isa=AVX",
               PYTHONPATH=str(Path(gem.__file__).resolve().parents[2]), GPUWRF_JAX_CACHE="0")
    done = subprocess.run([sys.executable, __file__, "dpn"], env=env, capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert "DPN_BYTES_OK 4" in done.stdout
    assert "DPN_NONFINITE_OK 4" in done.stdout   # NaN / Inf in p reach the same output cells with and without the masks


if __name__ == "__main__":   # subprocess body of test_dpn_masked_loads_are_byte_identical
    import sys
    assert sys.argv[1] == "dpn"
    count = 0
    for top_lid in (False, True):
        for split in (False, True):
            off, on = _dpn_arms(top_lid, split)
            assert len(on) == len(off) == (6 if split else 2)
            for a, b in zip(on, off, strict=True):
                _bytes_equal(a, b)
                assert float(np.abs(np.asarray(a)).max()) > 0
            count += 1
    print("DPN_BYTES_OK", count)
    count = 0
    for top_lid in (False, True):
        for split in (False, True):
            off, on = _dpn_arms(top_lid, split, nonfinite=True)
            assert sum(_same_bits_or_same_nonfinite(a, b) for a, b in zip(on, off, strict=True)) > 0
            count += 1
    print("DPN_NONFINITE_OK", count)
