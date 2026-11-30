"""Native WRF REAL preparation and finish for an unrolled acoustic stage."""
from __future__ import annotations

import os

import jax
import jax.numpy as jnp
from gpuwrf.backends import pallas as pl
from gpuwrf.kernels.dyn_rk_fp32 import _rn
from jax.experimental.pallas import triton as pt

ENABLED = os.environ.get("GPUWRF_ACOUSTIC_B4", "0") == "1"


def initial_uv(refs, axis, k, y, x, valid, interpret):
    """Evaluate the existing coupled_work_fp32 expression on the first UV load."""
    def load(name, index):
        return pt.load(refs[name].at[index], mask=valid, other=jnp.float32(0))

    c1, c2 = load("c1h", (k,)), load("c2h", (k,))
    def rn(op, a, b):
        return _rn(op, a, b, interpret=interpret)

    stage_mass = rn("add", rn("mul", c1, load("mu" + axis + "s", (y, x))), c2)
    current_mass = rn("add", rn("mul", c1, load("mu" + axis, (y, x))), c2)
    reference = load(axis + "_ref", (k, y, x))
    saved = load(axis + "_1", (k, y, x))
    work = rn("sub", rn("mul", stage_mass, reference), rn("mul", current_mass, saved))
    if axis == "u":
        return rn("div", work, load("msfuy", (y, x)))
    metric = load("msfvx", (y, x))
    return rn("mul", work, rn("div", jnp.ones_like(metric), metric))


def finish(prep, acoustic, heat, seconds, trips, fluxes):
    """Write physical U/V/W/theta and optional WRF sumflux on their native grids."""
    fields = dict(u=acoustic.u, v=acoustic.v, w=acoustic.w, theta=acoustic.theta_coupled_work,
                  muts=acoustic.muts, mut=prep.mut, muu=prep.muu, muv=prep.muv,
                  msfuy=prep.msfuy, msfvx=prep.msfvx, msfty=prep.msfty,
                  c1h=prep.c1h, c2h=prep.c2h, c1f=prep.c1f, c2f=prep.c2f,
                  u_save=prep.u_save, v_save=prep.v_save, w_save=prep.w_save, t_save=prep.t_save,
                  offset=prep.theta_offset)
    if heat is not None:
        fields["heat"] = heat
    if fluxes:
        fields.update(ru_m=acoustic.ru_m, rv_m=acoustic.rv_m, ww_m=acoustic.ww_m, ww_save=prep.ww_save)
    fields = {k: jnp.asarray(v, jnp.float32) for k, v in fields.items()}
    outputs = dict(u=acoustic.u, v=acoustic.v, w=acoustic.w, theta=acoustic.theta_coupled_work)
    if fluxes:
        outputs.update(ru=acoustic.ru_m, rv=acoustic.rv_m, ww=acoustic.ww_m)
    shapes = tuple(jax.ShapeDtypeStruct(v.shape, jnp.float32) for v in outputs.values())
    nz, ny, nx = acoustic.theta.shape
    tile = 256

    def kernel(*args):
        refs = dict(zip(fields, args[:len(fields)], strict=True))
        out = dict(zip(outputs, args[len(fields):], strict=True))
        linear = pl.program_id(0) * tile + jnp.arange(tile, dtype=jnp.int32)
        for axis in ("u", "v", "w", "theta"):
            levels, rows, cols = out[axis].shape
            k, y, x = linear // (rows * cols), linear // cols % rows, linear % cols
            mask = linear < levels * rows * cols
            here = (k, y, x)
            def load(name, idx):
                return pt.load(refs[name].at[idx], mask=mask, other=jnp.float32(0))
            def store(name, value):
                pt.store(out[name].at[here], value, mask=mask)
            c1 = load("c1f" if axis == "w" else "c1h", (k,))
            c2 = load("c2f" if axis == "w" else "c2h", (k,))
            if axis in ("u", "v"):
                # calc_mu_uv_1 copies the nearest mass at each physical outside face.
                yl, yr = (y, y) if axis == "u" else (jnp.maximum(y-1, 0), jnp.minimum(y, ny-1))
                xl, xr = (x, x) if axis == "v" else (jnp.maximum(x-1, 0), jnp.minimum(x, nx-1))
                left, right = load("muts", (yl, xl)), load("muts", (yr, xr))
                face = x if axis == "u" else y
                width = nx if axis == "u" else ny
                live = jnp.where((face == 0) | (face == width), left, jnp.float32(.5) * (left + right))
                current = load("mu" + axis, (y, x))
            else:
                current, live = load("mut", (y, x)), load("muts", (y, x))
            current_mass = c1 * current + c2
            live_mass = c1 * live + c2
            floor = jnp.float32(1e-12)
            denom = jnp.where(jnp.abs(live_mass) > floor, live_mass, jnp.where(live_mass >= 0, floor, jnp.float32(-1e-12)))
            saved = load("t_save" if axis == "theta" else axis + "_save", here)
            work = load(axis, here)
            if axis == "theta":
                if "heat" in refs:
                    work = work - jnp.float32(seconds) * current_mass * load("heat", here)
                store(axis, (work + saved * current_mass) / denom + refs["offset"][()])
            else:
                metric = load({"u": "msfuy", "v": "msfvx", "w": "msfty"}[axis], (y, x))
                store(axis, (metric * work + saved * current_mass) / denom)
                if fluxes:
                    if axis == "w":
                        store("ww", load("ww_m", here) / jnp.float32(trips) + load("ww_save", here))
                    else:
                        velocity = "r" + axis
                        store(velocity, load(velocity + "_m", here) / jnp.float32(trips) + current_mass * saved / metric)

    size = max(v.size for v in outputs.values())
    return pl.pallas_call(kernel, out_shape=shapes, grid=((size + tile - 1) // tile,),
                          name="acoustic_stage_finish", compiler_params=pt.CompilerParams(num_warps=4))(*fields.values())
