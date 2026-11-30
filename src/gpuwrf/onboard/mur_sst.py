"""Overlay a frozen MUR v4.1 analysis on metgrid files for stock WRF real.exe."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from fractions import Fraction
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from gpuwrf.io.auxiliary_time import parse_auxiliary_times
from gpuwrf.io.namelist_parser import parse_namelist
from gpuwrf.io.netcdf_lock import Dataset
from gpuwrf.onboard.forcing import sha256


MUR_ID = "MUR-JPL-L4-GLOB-v04.1"
WRF_TIME = "%Y-%m-%d_%H:%M:%S"
MASS_GRID = ("Time", "south_north", "west_east")
COAST_LIMIT_KM = 5
EARTH_RADIUS_KM = 6371.0088


def _row(controls, key, index, default=None):
    value = controls.get(key, default)
    if isinstance(value, list):
        return value[index] if index < len(value) and value[index] is not None else default
    return value if index == 0 else default


def _schedule(path):
    nml = parse_namelist(path)
    tc, domains, physics = (nml[section] for section in ("time_control", "domains", "physics"))
    interval = int(tc["interval_seconds"])
    count = int(domains["max_dom"])
    if (
        count < 1 or count > 99 or interval <= 0
        or physics.get("sst_update") != 1 or physics.get("sst_skin", 0)
        or any(_row(physics, "sf_lake_physics", index, 0) for index in range(count))
        or any(_row(physics, "sf_ocean_physics", index, 0) for index in range(count))
        or domains.get("feedback", 1) != 0 or domains.get("use_adaptive_time_step", False)
        or tc.get("restart", False) or tc.get("cycling", False)
        or tc.get("io_form_auxinput4") != 2
        or tc.get("auxinput4_inname", "wrflowinp_d<domain>") != "wrflowinp_d<domain>"
    ):
        raise ValueError("requires one-way fixed-step cold-start NetCDF aux4, with lake/skin/ocean options off")
    if any(
        value and (not isinstance(value, list) or any(value))
        for key, value in tc.items()
        if key.startswith(("auxinput4_begin", "auxinput4_end"))
        or (key.startswith("auxinput4_interval_") and key != "auxinput4_interval_m")
    ):
        raise ValueError("requires minute-based aux4 at the metgrid interval with no begin or cutoff")

    def stamp(prefix, index):
        return datetime(*[
            int(_row(tc, f"{prefix}_{unit}", index, None if unit in ("year", "month", "day") else 0))
            for unit in ("year", "month", "day", "hour", "minute", "second")
        ], tzinfo=timezone.utc)

    start, end = stamp("start", 0), stamp("end", 0)
    duration = int((end - start).total_seconds())
    run_seconds = sum(int(tc.get(f"run_{unit}", 0)) * factor for unit, factor in
                      (("days", 86400), ("hours", 3600), ("minutes", 60), ("seconds", 1)))
    if duration < interval or duration % interval or run_seconds not in (0, duration):
        raise ValueError("requires a shared run window of whole metgrid intervals")
    root_dt = int(domains["time_step"]) + Fraction(
        int(domains.get("time_step_fract_num", 0)), int(domains.get("time_step_fract_den", 1)))
    timesteps = []
    for index in range(count):
        minutes = _row(tc, "auxinput4_interval_m", index, 0) or _row(tc, "auxinput4_interval", index, 0)
        if (stamp("start", index), stamp("end", index)) != (start, end) or int(minutes) * 60 != interval:
            raise ValueError("every domain needs the shared start/end and aux4 interval equal to metgrid")
        if not _row(tc, "input_from_file", index, False):
            raise ValueError(f"d{index + 1:02d}: expected input_from_file=.true.")
        dt = root_dt
        if index:
            parent = int(_row(domains, "parent_id", index, 0))
            ratio = int(_row(domains, "parent_time_step_ratio", index, 0))
            if not 1 <= parent <= index or ratio <= 0:
                raise ValueError(f"d{index + 1:02d}: invalid parent timestep binding")
            dt = timesteps[parent - 1] / ratio
        if dt <= 0 or interval % dt:
            raise ValueError(f"d{index + 1:02d}: aux4 labels must fall on exact timesteps")
        timesteps.append(dt)
    labels = [start + timedelta(seconds=offset) for offset in range(0, duration + 1, interval)]
    return count, labels


def _read_mur(path):
    with Dataset(path) as ds:
        if (getattr(ds, "id", None) != MUR_ID
                or getattr(ds["analysed_sst"], "units", None) != "degree_C"
                or getattr(ds["time"], "units", None) != "seconds since 1970-01-01T00:00:00Z"
                or any(ds[key].dimensions != ("time", "latitude", "longitude")
                       for key in ("analysed_sst", "mask"))):
            raise ValueError("expected the NOAA jplMURSST41 regional NetCDF schema")
        times = ds["time"][:]
        if times.shape != (1,) or np.ma.is_masked(times) or not np.isfinite(times[0]):
            raise ValueError("MUR subset must contain one finite UTC analysis time")
        valid = datetime.fromtimestamp(float(times[0]), timezone.utc)
        if valid != valid.replace(hour=9, minute=0, second=0, microsecond=0):
            raise ValueError("MUR analysis must be labelled 09:00 UTC")
        axes = []
        for name, unit, limit in (("latitude", "degrees_north", 60), ("longitude", "degrees_east", 180)):
            var = ds[name]
            axis = np.ma.asarray(var[:], dtype=np.float64)
            if (var.dimensions != (name,) or getattr(var, "units", None) != unit
                    or axis.size < 2 or np.ma.is_masked(axis) or np.any(np.abs(axis) > limit)
                    or not np.allclose(np.diff(axis), 0.01, rtol=0, atol=2e-5)):
                raise ValueError(f"MUR {name} must be an ascending contiguous 0.01° regional axis")
            axes.append(np.asarray(axis))
        if len(axes[0]) * len(axes[1]) > 5_000_000:
            raise ValueError("subset MUR to at most five million regional cells before ingest")
        sst = np.ma.asarray(ds["analysed_sst"][0], dtype=np.float64).filled(np.nan) + 273.15
        mask = np.ma.asarray(ds["mask"][0]).filled(0)
        if np.any((mask == 1) & (~np.isfinite(sst) | (sst <= 250) | (sst >= 350))):
            raise ValueError("MUR open-sea cells must contain finite SST in the WRF update range")
        return valid, *axes, np.where(mask == 1, sst, np.nan)


def _nearest_index(axis, coords):
    upper = np.searchsorted(axis, coords).clip(1, len(axis) - 1)
    lower = upper - 1
    return np.where(coords - axis[lower] <= axis[upper] - coords, lower, upper)


def _sample(lat_axis, lon_axis, sst, lat, lon):
    if (np.any((lat < lat_axis[0]) | (lat > lat_axis[-1]))
            or np.any((lon < lon_axis[0]) | (lon > lon_axis[-1]))):
        raise ValueError("MUR regional subset does not enclose the WRF ocean grid")
    rows, cols = _nearest_index(lat_axis, lat), _nearest_index(lon_axis, lon)
    coastal = ~np.isfinite(sst[rows, cols])
    filled = 0
    max_distance = 0.0
    radius = COAST_LIMIT_KM / EARTH_RADIUS_KM
    pad = np.rad2deg(radius)
    max_hav = np.sin(radius / 2) ** 2
    for i in np.flatnonzero(coastal):
        # Require the full search box, even if a closer donor is available inside the subset.
        lon_pad = pad / np.cos(np.deg2rad(abs(lat[i]) + pad))
        south, north = lat[i] - pad, lat[i] + pad
        west, east = lon[i] - lon_pad, lon[i] + lon_pad
        if not (lat_axis[0] <= south <= north <= lat_axis[-1] and lon_axis[0] <= west <= east <= lon_axis[-1]):
            raise ValueError(f"MUR subset needs a {COAST_LIMIT_KM} km margin around coastal WRF cells")
        y0, y1 = lat_axis.searchsorted(south), lat_axis.searchsorted(north, side="right")
        x0, x1 = lon_axis.searchsorted(west), lon_axis.searchsorted(east, side="right")
        y = np.deg2rad(lat_axis[y0:y1, None])
        dy = np.sin((y - np.deg2rad(lat[i])) / 2) ** 2
        dx = np.sin(np.deg2rad(lon_axis[None, x0:x1] - lon[i]) / 2) ** 2
        hav = dy + np.cos(y) * np.cos(np.deg2rad(lat[i])) * dx
        donor = np.where(np.isfinite(sst[y0:y1, x0:x1]), hav, np.inf)
        flat = np.argmin(donor)
        best = donor.flat[flat]
        if best > max_hav:
            continue  # Retain the original metgrid forcing outside the coastal search radius.
        filled += 1
        max_distance = max(max_distance, float(2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(best))))
        iy, ix = np.unravel_index(flat, donor.shape)
        rows[i], cols[i] = y0 + iy, x0 + ix
    return sst[rows, cols].astype(np.float32), filled, max_distance


def _grid(ds, label):
    def field(name):
        var = ds[name]
        values = var[0]
        if var.dimensions != MASS_GRID or np.ma.is_masked(values) or not np.isfinite(values).all():
            raise ValueError(f"{ds.filepath()}: invalid metgrid mass field {name}")
        return np.asarray(values)

    if parse_auxiliary_times(ds) != [label.replace(tzinfo=None)] or getattr(ds, "FLAG_SST", 0) != 1:
        raise ValueError(f"{ds.filepath()}: expected one matching metgrid time and FLAG_SST=1")
    land, category = field("LANDMASK"), field("LU_INDEX")
    if not np.isin(land, (-1, 0, 1)).all():
        raise ValueError(f"{ds.filepath()}: invalid WPS LANDMASK")
    if "SEAICE" in ds.variables and np.any(field("SEAICE") != 0):
        raise ValueError(f"{ds.filepath()}: the MUR pilot requires ice-free forcing")
    wet = (land < 0.5) & (category == ds.ISWATER)
    return field("XLAT_M"), field("XLONG_M"), wet


def stage_mur(source: Path, expected_sha256: str, case: Path, output: Path, issue: datetime) -> dict:
    """Stage private metgrid copies and publish them together with their provenance."""
    if issue.tzinfo is None or issue.utcoffset() != timedelta(0):
        raise ValueError("issue must be an explicit UTC datetime")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix=".mur-stage-", dir=output.parent) as temp:
        private_source = Path(temp) / "mur_source.nc"
        shutil.copyfile(source, private_source)
        if sha256(private_source) != expected_sha256:
            raise ValueError("MUR source SHA256 differs from the pinned input")
        valid, *mur = _read_mur(private_source)
        staged = Path(temp) / "metgrid"
        staged.mkdir()
        namelist = staged / "namelist.input"
        shutil.copyfile(case / "namelist.input", namelist)
        count, labels = _schedule(namelist)
        if not valid <= issue <= labels[0]:
            raise ValueError("requires analysis valid time <= issue <= WRF start")
        receipt = {
            "schema": "gpuwrf.mur_metgrid.v1", "product": MUR_ID, "source_sha256": expected_sha256,
            "analysis_valid_utc": valid.isoformat(), "issue_utc": issue.isoformat(), "time_policy": "hold_at_issue",
            "target_mask": "LANDMASK < 0.5 and LU_INDEX == ISWATER",
            "sampling": "nearest_lat_lon_then_nearest_open_sea", "coastal_limit_km": COAST_LIMIT_KM,
            "unresolved_water": "retain_original_metgrid",
            "metgrid_labels_utc": [label.isoformat() for label in labels], "domains": {},
            "namelist_sha256": sha256(namelist),
        }
        for domain in range(1, count + 1):
            name = f"d{domain:02d}"
            records = []
            for index, label in enumerate(labels):
                filename = f"met_em.{name}.{label:{WRF_TIME}}.nc"
                original, target = case / filename, staged / filename
                shutil.copyfile(original, target)
                input_sha256 = sha256(target)
                with Dataset(target, "r+") as ds:
                    lat, lon, wet = _grid(ds, label)
                    if index == 0:
                        grid = lat, lon, wet
                        values, coastal, max_km = _sample(*mur, lat[wet].astype(float), lon[wet].astype(float))
                        selected = wet.copy()
                        observed = np.isfinite(values)
                        selected[wet] = observed
                        retained = wet & ~selected
                    elif not all(np.array_equal(a, b) for a, b in zip(grid, (lat, lon, wet))):
                        raise ValueError(f"{filename}: metgrid coordinates or ocean mask changed")
                    for field in ("SST", "SKINTEMP"):
                        var = ds[field]
                        if (var.dimensions != MASS_GRID or var.dtype != np.dtype("float32")
                                or var.units != "K"
                                or any(key in var.ncattrs() for key in ("scale_factor", "add_offset"))):
                            raise ValueError(f"{filename}: {field} must be unpacked REAL4 kelvin on the mass grid")
                        original_values = var[0]
                        background = original_values[retained]
                        if (np.ma.is_masked(background) or not np.isfinite(np.asarray(background)).all()
                                or np.any((background <= 250) | (background >= 350))):
                            raise ValueError(f"{filename}: invalid original {field} on unresolved water")
                        original_values[selected] = values[observed]
                        var[0] = original_values
                records.append({"file": filename, "input_sha256": input_sha256,
                                "output_sha256": sha256(target)})
            receipt["domains"][name] = {"ocean_cells": int(wet.sum()), "mapped_cells": int(observed.sum()),
                                         "coastal_cells": coastal, "retained_cells": int(retained.sum()),
                                         "max_coastal_distance_km": max_km, "records": records}
        (staged / "mur_ingest.json").write_text(json.dumps(receipt, indent=2) + "\n")
        output.mkdir()
        try:
            staged.replace(output)
        except OSError:
            output.rmdir()
            raise
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--case", required=True, type=Path, help="directory containing namelist.input and met_em files")
    parser.add_argument("--output", required=True, type=Path, help="fresh directory for real.exe inputs")
    parser.add_argument("--issue", required=True, type=datetime.fromisoformat, help="issue timestamp, e.g. 2026-07-21T18:00:00Z")
    args = parser.parse_args()
    try:
        stage_mur(args.source, args.sha256, args.case, args.output, args.issue)
    except (KeyError, OSError, TypeError, ValueError, ZeroDivisionError) as exc:
        parser.exit(1, f"MUR ingest: {exc}\n")


if __name__ == "__main__":
    main()
