"""Hash the actual FDDA-RK source and carry lowering at 0516 FDDA-B shapes.

Run in fresh CPU processes with baseline and candidate gpuwrf on PYTHONPATH.
Absent/empty aliases and different runtime mask values can be checked in the
candidate. Run geometry, records, options and release REAL glue are used.
"""

import argparse
from dataclasses import replace
from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
from netCDF4 import Dataset
import numpy as np

from gpuwrf.assimilation.fdda_grid import initial_fdda_carry
from gpuwrf.contracts.grid import GridSpec, VerticalCoord
from gpuwrf.coupling.fdda_rk import fdda_dtype, fdda_finish, fdda_step_sources
from gpuwrf.io.namelist_parser import parse_namelist
from gpuwrf.io.wrffdda import load_grid_fdda
from gpuwrf.runtime import aot_cheap_key as key
from gpuwrf.runtime.operational_mode import OperationalNamelist


class Entry(NamedTuple):
    u: object
    v: object
    theta: object
    qv: object
    mu_perturbation: object
    ph_perturbation: object
    p_perturbation: object
    pblh: object


class Base(NamedTuple):
    phb: object
    mub: object
    pb: object


def fdda_program(carry, namelist, before, pblh, base, lead, final_mu):
    coupled, rates = fdda_step_sources(carry, before, pblh, base, namelist, lead,
                                       specified_or_nested=True, periodic_x=False)
    return fdda_finish(coupled, final_mu, namelist), rates


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def grid_from_case(path):
    with Dataset(path) as ds:
        topo = jnp.asarray(np.asarray(ds["HGT"][0], np.float32))
        levels = jnp.asarray(np.asarray(ds["ZNW"][0], np.float32))
        c1h, c2h = (jnp.asarray(np.asarray(ds[k][0], np.float32)) for k in ("C1H", "C2H"))
        dx, dy = float(ds.DX), float(ds.DY)
    ny, nx = topo.shape
    template = GridSpec.canary_3km_template()
    grid = replace(
        template,
        projection=replace(template.projection, dx_m=dx, dy_m=dy, nx=nx, ny=ny),
        terrain=replace(template.terrain, shape=topo.shape),
        vertical=VerticalCoord("hybrid_eta", int(levels.size) - 1, 5000., levels),
        metrics=None, eta_levels=levels, terrain_height=topo,
    )
    return replace(grid, metrics=replace(grid.metrics, c1h=c1h, c2h=c2h))


def program(case, on_b_namelist, run_dir, mode):
    cfg = parse_namelist(on_b_namelist)
    if mode == "empty":
        cfg["fdda"]["gpuwrf_fdda_mask_file"] = ""
    elif mode == "ne-disabled":
        cfg["fdda"]["gpuwrf_fdda_ne_pbl_mask"] = False
    elif mode == "ne":
        cfg["fdda"].update(gpuwrf_fdda_ne_pbl_mask=True, guv=[1e-4, 0, 0])
    elif mode == "masked":
        cfg["fdda"]["gpuwrf_fdda_mask_file"] = "fdda-mask-d01.json"
    grid = grid_from_case(case / "wrfinput_d01")
    nz, ny, nx = grid.nz, grid.ny, grid.nx
    inputs = load_grid_fdda(run_dir, cfg, "d01", run_start=datetime(2026, 5, 17), dt_s=54,
                            nz=nz, ny=ny, nx=nx, run_seconds=43200)
    namelist = OperationalNamelist(grid=grid, tendencies=None, metrics=grid.metrics, dt_s=54,
                                    rad_rk_tendf=1, data_assimilation=inputs)
    carr = initial_fdda_carry(inputs, jnp.float32, with_history=True)
    shape = (nz, ny, nx)

    def f32(shape):
        return jax.ShapeDtypeStruct(shape, jnp.float32)

    before = Entry(f32((nz, ny, nx+1)), f32((nz, ny+1, nx)),
                   f32(shape), f32(shape), f32((ny, nx)), f32((nz+1, ny, nx)), f32(shape), f32((ny, nx)))
    base = Base(f32((nz+1, ny, nx)), f32((ny, nx)), f32(shape))
    args = (carr, namelist, before, f32((ny, nx)), base,
            jax.ShapeDtypeStruct((), jnp.float64), f32((ny, nx)))
    lowered = jax.jit(fdda_program).lower(*args)
    hlo = str(lowered.compiler_ir("stablehlo"))
    jp = str(jax.make_jaxpr(fdda_program)(*args))
    return {
        "grid_kji": shape, "records": inputs.record_steps, "options": vars(inputs.options),
        "stablehlo_sha256": digest(hlo), "jaxpr_sha256": digest(jp),
        "program_key": key.program_key(fdda_program, args, {}, namelist),
        "shape_key": key.carry_aval_hash(args, {}),
        "static_key": key.static_config_hash(namelist),
        "env_key": key.global_trace_env_hash(),
        "import_flags_key": key.module_const_env_hash(),
        "source_key": key.source_fingerprint_hash(),
        "hlo_ops": {kind: hlo.count("stablehlo." + kind) for kind in
                    ("multiply", "subtract", "broadcast_in_dim", "minimum", "maximum", "select", "compare", "case")},
    }


def main():
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("case", type=Path)
    parse.add_argument("on_b_namelist", type=Path)
    parse.add_argument("work", type=Path)
    parse.add_argument("mode", choices=("absent", "empty", "masked", "ne-disabled", "ne"))
    args = parse.parse_args()
    assert jax.devices()[0].platform == "cpu"
    assert fdda_dtype() == jnp.float32 and jax.config.jax_enable_x64
    result = program(args.case, args.on_b_namelist,
                     args.work if args.mode == "masked" else args.case, args.mode)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
