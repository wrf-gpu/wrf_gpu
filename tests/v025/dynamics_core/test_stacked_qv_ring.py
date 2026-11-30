"""Discriminate overlapping QV strip records and per-species relax ownership."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import jax.numpy as jnp
from gpuwrf.kernels.dyn_scalar_update import _relax_target_index


def test_stacked_scalar_import_default_and_rollback():
    probe = (
        "from gpuwrf.runtime.operational_mode import _STACKED_SCALAR_UPDATE\n"
        "from gpuwrf.runtime.aot_cheap_key import module_const_env_hash\n"
        "print(int(_STACKED_SCALAR_UPDATE), module_const_env_hash())"
    )
    env = {**os.environ, "JAX_PLATFORMS": "cpu",
           "PYTHONPATH": str(Path(__file__).resolve().parents[3] / "src")}
    env.pop("GPUWRF_STACKED_SCALAR_UPDATE", None)

    def resolve(overrides):
        result = subprocess.check_output([sys.executable, "-c", probe],
                                         env={**env, **overrides}, text=True, timeout=60)
        return result.strip().split()

    default = resolve({})
    enabled = resolve({"GPUWRF_STACKED_SCALAR_UPDATE": "1"})
    disabled = resolve({"GPUWRF_STACKED_SCALAR_UPDATE": "0"})
    assert default == enabled
    assert enabled[0] == "1" and disabled[0] == "0"
    assert enabled[1] != disabled[1]


def test_five_qv_sample_indices_at_all_four_corners():
    ny, nx, width = 11, 15, 5
    length = max(ny, nx)
    records = np.arange(4 * width * length).reshape(4, width, length)
    dense = np.zeros((ny, nx), dtype=records.dtype)
    for d in range(width):
        dense[:, d] = records[0, d, :ny]
        dense[:, nx - 1 - d] = records[1, d, :ny]
        dense[d, :] = records[2, d, :nx]
        dense[ny - 1 - d, :] = records[3, d, :nx]

    # Check all relax cells, including ties, both orientations, non-overlap,
    # and all five neighbours; each strip address has a distinct value.
    samples = []
    for y, x in np.ndindex(ny, nx):
        depth = min(y, ny-1-y, x, nx-1-x)
        if not 1 <= depth < width-1:
            continue
        if min(y, ny-1-y) == depth:
            side = 2 if y == depth else 3
            toward = -1 if side == 2 else 1
            points = [(y,x,depth),(y,x+1,depth),(y,x-1,depth),
                      (y+toward,x,depth-1),(y-toward,x,depth+1)]
        else:
            side = 0 if x == depth else 1
            toward = -1 if side == 0 else 1
            points = [(y,x,depth),(y+1,x,depth),(y-1,x,depth),
                      (y,x+toward,depth-1),(y,x-toward,depth+1)]
        samples.extend((side,b,yy,xx) for yy,xx,b in points)
    side, b, yy, xx = np.asarray(samples).T
    args = tuple(jnp.asarray(a) for a in (side, b, yy, xx))
    for species in (0, 1, 7):
        s, d, i = _relax_target_index(species, *args, ny=ny, nx=nx, width=width)
        actual = records[np.asarray(s), np.asarray(d), np.asarray(i)]
        expected = dense[yy, xx] if species == 0 else records[side, b, np.where(side < 2, yy, xx)]
        np.testing.assert_array_equal(actual, expected)
    assert dense[1, 2] == records[0, 2, 1] != records[2, 1, 2]


def test_ring_kernel_south_corner_impulse():
    import jax
    from gpuwrf.backends import pallas as pl
    from jax.experimental.pallas import triton as pt
    from gpuwrf.coupling.boundary_apply import BoundaryConfig, _wrf_relax_weights
    from gpuwrf.kernels.dyn_scalar_update import _boundary_term

    ny, nx = 11, 15
    old = jnp.zeros((2, 1, ny, nx), jnp.float32)
    value = jnp.zeros((2, 4, 5, 1, nx), jnp.float32).at[:, 2, 1, 0, 2].set(1)
    rate = jnp.zeros_like(value)
    weights = jnp.asarray([_wrf_relax_weights(b, 6., BoundaryConfig()) for b in range(5)],
                          jnp.float32).T / 6.

    def kernel(old, value, rate, weights, mu, out):
        idx = jnp.arange(256, dtype=jnp.int32)
        y, x, k = idx // nx, idx % nx, jnp.zeros_like(idx)
        species = pl.program_id(0)
        zeros = jnp.zeros_like(idx, jnp.float32)
        val = _boundary_term(old, value, rate, weights, mu, jnp.ones_like(zeros), zeros,
                             species, k, y, x, idx < ny*nx, zeros,
                             ny=ny, nx=nx, spec=1, relax=4, interpret=True)
        pt.store(out.at[species, k, y, x], val, mask=idx < ny*nx)

    run = pl.pallas_call(kernel, grid=(2,), out_shape=jax.ShapeDtypeStruct(old.shape, old.dtype),
                         interpret=True)
    got = np.asarray(run(old, value, rate, weights, jnp.ones((ny, nx), jnp.float32)))
    np.testing.assert_array_equal(got[0], 0.)
    np.testing.assert_allclose(got[1, 0, 1, 2], 0.03, rtol=2e-7)
