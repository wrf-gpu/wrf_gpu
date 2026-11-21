"""Read ``wrffdda_d0N`` (WRF auxinput10, real.exe ``grid_fdda >= 1``) for grid nudging.

real.exe writes one record per analysis time t_n (main/real_em.F:904-1110,1246):
``*_NDG_OLD`` = analysis(t_n), ``*_NDG_NEW`` = analysis(t_n+1), ``T_NDG`` = dry
``th_phy - t0``.  wrf.exe reads the next record at every auxinput10 alarm,
``RingTime = start``, ``RingInterval = gfdda_interval_m``, ``StopTime = start +
gfdda_end_h`` (frame/module_domain.F:2318).  The port keeps the records the run
reads on device. Each read must match the actual domain clock exactly.
"""

from __future__ import annotations

from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from gpuwrf.io.auxiliary_time import match_alarm_records, parse_auxiliary_times, record_selection
from gpuwrf.io.fdda_namelist import (
    _index, _value, grid_fdda_code, grid_fdda_mask_selection, grid_fdda_options, wrffdda_filename,
)

_FIELDS = (("u", "U_NDG"), ("v", "V_NDG"), ("t", "T_NDG"), ("q", "Q_NDG"))


def read_times(path: Path) -> list[datetime]:
    from gpuwrf.io.netcdf_lock import Dataset

    with Dataset(path, "r") as ds:
        return parse_auxiliary_times(ds)


def load_grid_fdda(run_dir, wrf_namelist: Mapping[str, Any], domain: str, *, run_start: datetime,
                   dt_s: float | Fraction, nz: int, ny: int, nx: int,
                   run_seconds: float | Fraction | None = None,
                   dx_m: float | None = None):
    """Return ``GridFddaInputs`` for ``domain`` or None when grid_fdda=0.

    Raises ``ValueError`` for unsupported selections, a missing file, a missing
    exact-time record, shape mismatches or non-finite analyses.
    """

    mask_filename, ne_pbl = grid_fdda_mask_selection(wrf_namelist)
    options = grid_fdda_options(wrf_namelist, domain, float(dt_s))
    if options is None:
        return None
    import jax.numpy as jnp
    from gpuwrf.io.netcdf_lock import Dataset

    from gpuwrf.assimilation.fdda_grid import GridFddaInputs, GridFddaOptions
    from gpuwrf.assimilation.fdda_spectral import SpectralFddaInputs, SpectralFddaOptions

    spectral = grid_fdda_code(wrf_namelist, domain) == 2

    run_dir = Path(run_dir)
    path = run_dir / wrffdda_filename(wrf_namelist, domain)
    if not path.is_file():
        raise ValueError(f"{domain}: grid_fdda={2 if spectral else 1} needs the real.exe analysis file {path} (auxinput10)")
    interval_s = int(options["interval_m"]) * 60
    end_s = int(options["end_h"]) * 3600 if int(options["end_h"]) > 0 else None  # 0 -> stream never stops
    dt = dt_s if isinstance(dt_s, Fraction) else Fraction(str(dt_s))
    horizon = Fraction(str(run_seconds)) if run_seconds is not None else None

    with Dataset(path, "r") as ds:
        steps, indices = match_alarm_records(
            path, "auxinput10", parse_auxiliary_times(ds), run_start=run_start, dt_s=dt,
            interval_s=interval_s, end_s=end_s, run_seconds=horizon,
        )
        if not indices:
            raise ValueError(f"{path}: run reads no auxinput10 records")
        count = len(indices)
        selection = record_selection(indices)
        shapes = {"u": (nz, ny, nx + 1), "v": (nz, ny + 1, nx), "t": (nz, ny, nx), "q": (nz, ny, nx)}
        fields = _FIELDS
        if spectral:
            shapes["ph"] = (nz + 1, ny, nx)
            fields += (("ph", "PH_NDG"),)
        arrays: dict[str, Any] = {}
        for name, var in fields:
            for suffix in ("OLD", "NEW"):
                if f"{var}_{suffix}" not in ds.variables:
                    raise ValueError(f"{path}: missing {var}_{suffix} required by grid_fdda={2 if spectral else 1}")
                raw = np.ma.asarray(ds[f"{var}_{suffix}"][selection])
                if np.ma.getmaskarray(raw).any():
                    raise ValueError(f"{path}: {var}_{suffix} contains missing data")
                a = np.asarray(raw, dtype=np.float32)
                if spectral and name in ("u", "v", "ph") and a.shape == (count, nz, ny, nx):
                    # WRF's packed fdda3d I/O can serialize every species on
                    # mass dimensions despite the U/V/PH member stagger tags.
                    # The spectral caller only reads this mass footprint; pad
                    # the unused east/north/top slot for the public State layout.
                    padding = [(0, 0)] * 4
                    padding[{"u": 3, "v": 2, "ph": 1}[name]] = (0, 1)
                    a = np.pad(a, padding)
                if a.shape != (count, *shapes[name]) or not np.isfinite(a).all():
                    raise ValueError(f"{path}: {var}_{suffix} must be finite {(count, *shapes[name])}, "
                                     f"got {a.shape}")
                arrays[f"{name}_{suffix.lower()}"] = jnp.asarray(a)
    if spectral:
        return SpectralFddaInputs(**arrays, options=SpectralFddaOptions(**options), record_steps=steps)
    if mask_filename or ne_pbl:
        from gpuwrf.assimilation.fdda_grid import GridFddaMask, MaskedGridFddaInputs, MynnFddaMask
        from gpuwrf.io.fdda_mask import ne_inflow_support, read_mask

        if ne_pbl:
            mask = MynnFddaMask(jnp.asarray(ne_inflow_support(wrf_namelist, (ny, nx))))
        else:
            mask = GridFddaMask(*map(jnp.asarray, read_mask(run_dir, mask_filename, wrf_namelist, run_start, (ny, nx))))
        return MaskedGridFddaInputs(
            **arrays, options=GridFddaOptions(**options), record_steps=steps, mask=mask,
        )
    base = GridFddaInputs(**arrays, options=GridFddaOptions(**options), record_steps=steps)
    from gpuwrf.io.wrfsfdda import surface_code
    code = surface_code(wrf_namelist, domain)
    if not code:
        return base
    if dx_m is None:
        raise ValueError(f"{domain}: surface FDDA requires the domain dx_m")
    return _load_surface_fdda(base, run_dir, wrf_namelist, domain, code, run_start=run_start,
                              dt_s=dt, ny=ny, nx=nx, dx_m=float(dx_m), run_seconds=horizon)


def _load_surface_fdda(base, run_dir, namelist, domain, code, *, run_start, dt_s, ny, nx, dx_m, run_seconds):
    """Bind each auxinput9 alarm to the exact file row returned by WRF's cursor."""
    import jax.numpy as jnp
    from gpuwrf.assimilation.fdda_surface import SurfaceAnalysis, SurfaceFddaOptions, SurfaceGridFddaInputs
    from gpuwrf.io.netcdf_lock import Dataset
    from gpuwrf.io.wrfsfdda import effective_surface_radius, surface_interval

    index = _index(domain)
    interval = surface_interval(namelist, index)
    end_h = int(_value(namelist, "sgfdda_end_h", index))
    template = str(_value(namelist, "sgfdda_inname", 0)).strip().strip("'\"")
    filename = template.replace("<domain>", f"{index + 1:02d}")
    if "<" in filename:
        raise ValueError(f"{domain}: unresolved sgfdda_inname {filename!r}")
    path = run_dir / filename
    if not path.is_file():
        raise ValueError(f"{domain}: grid_sfdda requires {path} (auxinput9)")
    with Dataset(path, "r") as ds:
        steps, indices = match_alarm_records(
            path, "auxinput9", parse_auxiliary_times(ds), run_start=run_start, dt_s=dt_s,
            interval_s=interval * 60, end_s=end_h * 3600 or None, run_seconds=run_seconds,
        )
        if not steps:
            raise ValueError(f"{path}: run reads no auxinput9 records")
        selection = record_selection(indices)
        fields = {}
        for field, field_shape in (("u10", (ny, nx + 1)), ("v10", (ny + 1, nx)), ("th2", (ny, nx)),
                                   ("q2", (ny, nx)), ("odis", (ny, nx))):
            shape = (len(indices), *field_shape)
            for side in ("old", "new"):
                key = f"{field.upper()}_NDG_{side.upper()}"
                if key not in ds.variables:
                    raise ValueError(f"{path}: missing {key}")
                raw = np.ma.asarray(ds[key][selection])
                if np.ma.getmaskarray(raw).any() or raw.shape != shape or not np.isfinite(raw).all():
                    raise ValueError(f"{path}: {key} must be finite {shape} with no missing values")
                with np.errstate(over="ignore", invalid="ignore"):
                    array = np.asarray(raw, dtype=np.float32)
                if not np.isfinite(array).all():
                    raise ValueError(f"{path}: {key} must remain finite when converted to REAL32")
                fields[f"{field}_{side}"] = jnp.asarray(array)
    options = SurfaceFddaOptions(
        **dict(vars(base.options), end_h_sfc=end_h), surface_code=code, interval_m_sfc=interval,
        guv_sfc=float(_value(namelist, "guv_sfc", index)), gt_sfc=float(_value(namelist, "gt_sfc", index)),
        gq_sfc=float(_value(namelist, "gq_sfc", index)), rinblw=effective_surface_radius(namelist, index), dx_m=dx_m,
    )
    return SurfaceGridFddaInputs(
        **dict(vars(base), options=options), surface=SurfaceAnalysis(**fields), surface_steps=steps,
    )
