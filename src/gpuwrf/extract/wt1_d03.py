"""Offline Joint-K station samples and optional SGS cloud fields from retained d03 history."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from gpuwrf.extract.collector import _atomic_bytes, _sha256_file
from gpuwrf.extract.offline import _attr_start, _times, frame_time
from gpuwrf.extract.v1_fields import G, column_mass

SCHEMA = "gpuwrf.extract.wt1-d03.v1"
STATION_FILE = "STATIONS_JOINTK.csv"
SGS_FILE = "d03_sgs_cloud.npz"
UNITS = {
    "u10_east": "m s-1", "v10_north": "m s-1", "T2c": "degC", "RH": "%", "Td": "degC",
    "spd": "m s-1", "dir": "degrees from north", "U10": "m s-1 (grid x)", "V10": "m s-1 (grid y)",
    "T2": "K", "Q2": "kg kg-1", "SWDOWN": "W m-2", "GLW": "W m-2", "PBLH": "m", "HFX": "W m-2", "LH": "W m-2",
}
STATION_COLUMNS = ("phys_id", "role", "lat", "lon", "domain", "actual_time_unix_s", *UNITS)
SURFACE = ("U10", "V10", "T2", "Q2", "PSFC", "SWDOWN", "GLW", "PBLH", "HFX", "LH")
GRID = ("XLAT", "XLONG")
ROTATION = ("COSALPHA", "SINALPHA")
SGS_UNITS = {"LWP_TOT": "kg m-2", "CLOUD_MASK_TOT": "1", "Z_BASE_TOT": "m MSL", "Z_BASE_TOT_AGL": "m AGL"}
SGS_THRESHOLD = 1e-5  # q168 v5 compares the float64 sum to this threshold.
MASS = ("MU", "MUB", "C1H", "C2H", "DNW")
XY = ("south_north", "west_east")
Z = ("bottom_top",)
ZW = ("bottom_top_stag",)


def _weights(xlat, xlon, lat, lon):
    """ALISIOS jointk_shadow.wrf_weights, preserving input precision and summation order."""
    dy = (xlat - lat) * 111320.0
    dx = (xlon - lon) * 111320.0 * math.cos(math.radians(lat))
    j, i = np.unravel_index(np.argmin(np.hypot(dx, dy)), xlat.shape)
    ny, nx = xlat.shape
    j, i = min(max(j, 1), ny - 2), min(max(i, 1), nx - 2)
    jac = np.array([[(xlat[j, i + 1] - xlat[j, i - 1]) / 2, (xlat[j + 1, i] - xlat[j - 1, i]) / 2],
                    [(xlon[j, i + 1] - xlon[j, i - 1]) / 2, (xlon[j + 1, i] - xlon[j - 1, i]) / 2]])
    di, dj = np.linalg.solve(jac, np.array([lat - xlat[j, i], lon - xlon[j, i]]))
    fi, fj = i + di, j + dj
    i0, j0 = int(np.floor(fi)), int(np.floor(fj))
    i0, j0 = min(max(i0, 0), nx - 2), min(max(j0, 0), ny - 2)
    a, b = fi - i0, fj - j0
    return [(j0, i0, (1 - a) * (1 - b)), (j0, i0 + 1, a * (1 - b)),
            (j0 + 1, i0, (1 - a) * b), (j0 + 1, i0 + 1, a * b)]


def _point_weights(grid, points):
    xlat, xlon = grid["XLAT"], grid["XLONG"]
    if min(xlat.shape) < 3:
        raise ValueError("Joint-K needs at least 3 by 3 mass cells")
    south, north, west, east = xlat.min(), xlat.max(), xlon.min(), xlon.max()
    return [_weights(xlat, xlon, lat, lon) if south < lat < north and west < lon < east else None
            for _, _, lat, lon in points]


def _station_values(surface, weights):
    # Each member starts out as a (time, y, x) stack, as in Joint-K. The dtype of each
    # multiply follows the original NumPy array * scalar operator, including for one frame.
    vals = {name: sum(arr[:, j, i] * weight for j, i, weight in weights)
            for name, arr in surface.items()}
    if "u10_east" in vals and "v10_north" in vals:
        u, v = vals["u10_east"], vals["v10_north"]
        vals.update(spd=np.hypot(u, v), dir=(np.degrees(np.arctan2(-u, -v)) + 360) % 360)
    if "T2" in vals:
        vals["T2c"] = vals["T2"] - 273.15
    if all(name in vals for name in ("T2c", "Q2", "PSFC")):
        t2c = vals["T2c"]
        q = vals["Q2"]
        p = vals["PSFC"] / 100.0
        es = 6.112 * np.exp(17.62 * t2c / (243.12 + t2c))
        rh = 100.0 * (q * p / (0.622 + q)) / es
        with np.errstate(invalid="ignore", divide="ignore"):
            g = np.log(np.clip(rh, 1, None) / 100) + 17.62 * t2c / (243.12 + t2c)
            td = 243.12 * g / (17.62 - g)
        vals.update(RH=rh, Td=td)
    return vals


def _read(ds, name, dims):
    if name not in ds.variables:
        return None
    var = ds[name]
    if var.dimensions != ("Time", *dims):
        raise ValueError(f"{ds.filepath()}: {name} has unexpected dimensions {var.dimensions}")
    values = var[0]
    if np.ma.getmaskarray(values).any():
        raise ValueError(f"{ds.filepath()}: {name} has masked/fill values")
    values = np.asarray(values, np.float32)
    if not np.isfinite(values).all() or (np.abs(values) >= 1e30).any():
        raise ValueError(f"{ds.filepath()}: {name} has non-finite/fill values")
    return values


def _read_surface(ds, rotation):
    fields = {name: _read(ds, name, XY) for name in SURFACE}
    # WT1 teacher rotation rounds once, before Joint-K interpolates the earth-relative grids.
    c, s = (rotation[name] for name in ROTATION)
    if all(values is not None for values in (fields["U10"], fields["V10"], c, s)):
        u, v = fields["U10"].astype("f8"), fields["V10"].astype("f8")
        fields["u10_east"] = (u * c - v * s).astype("f4")
        fields["v10_north"] = (v * c + u * s).astype("f4")
    return fields


def _sgs_fields(ds):
    """q168 v5 definitions, with availability tracked independently for each derived field."""
    attrs = ds.ncattrs()
    if "BL_PBL_PHYSICS" not in attrs:
        return {}, dict.fromkeys(SGS_UNITS, "MISSING_BL_PBL_PHYSICS")
    if int(ds.getncattr("BL_PBL_PHYSICS")) != 5:
        return {}, dict.fromkeys(SGS_UNITS, "UNAVAILABLE_NON_MYNN")
    qc, qbl = (_read(ds, name, (*Z, *XY)) for name in ("QCLOUD", "QC_BL"))
    if qc is None or qbl is None:
        return {}, dict.fromkeys(SGS_UNITS, "MISSING_CLOUD_WATER_SOURCE")
    total = qc.astype("f8") + qbl
    cloudy = total >= SGS_THRESHOLD
    present = cloudy.any(axis=0)
    out = {"CLOUD_MASK_TOT": present.astype("i1")}
    status = dict.fromkeys(SGS_UNITS, "OK")
    raw_mass = {name: _read(ds, name, XY if name in ("MU", "MUB") else Z) for name in MASS}
    if all(values is not None for values in raw_mass.values()):
        mass = column_mass(raw_mass)
        if (mass <= 0).any():
            raise ValueError(f"{ds.filepath()}: nonpositive native hybrid dry mass")
        out["LWP_TOT"] = (total * mass).sum(axis=0).astype("f4")
    else:
        status["LWP_TOT"] = "MISSING_DRY_MASS_SOURCE"
    ph, phb = (_read(ds, name, (*ZW, *XY)) for name in ("PH", "PHB"))
    hgt = _read(ds, "HGT", XY)
    if ph is None or phb is None:
        status["Z_BASE_TOT"] = status["Z_BASE_TOT_AGL"] = "MISSING_GEOPOTENTIAL_SOURCE"
    else:
        zw = (ph.astype("f8") + phb) / G
        if zw.shape[0] != total.shape[0] + 1 or (np.diff(zw, axis=0) <= 0).any():
            raise ValueError(f"{ds.filepath()}: invalid w-level geometry")
        base = np.take_along_axis(zw, cloudy.argmax(axis=0)[None], axis=0)[0]
        base[~present] = np.nan
        out["Z_BASE_TOT"] = base.astype("f4")
        if hgt is None:
            status["Z_BASE_TOT_AGL"] = "MISSING_TERRAIN_SOURCE"
        else:
            out["Z_BASE_TOT_AGL"] = (base - hgt).astype("f4")
    return out, status


def _read_points(path):
    import pyarrow.parquet as pq

    columns = ("phys_id", "role", "lat", "lon")
    records = pq.read_table(path, columns=list(columns)).to_pylist()
    points = []
    seen = set()
    for rec in records:
        pid, role, lat, lon = (rec[name] for name in columns)
        if not isinstance(pid, str) or not pid or pid in seen or not isinstance(role, str) or not role:
            raise ValueError(f"invalid or duplicate WT1 point identity: {pid!r}/{role!r}")
        if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 360):
            raise ValueError(f"invalid WT1 coordinates for {pid!r}")
        seen.add(pid)
        points.append((pid, role, float(lat), float(lon)))
    if not points:
        raise ValueError("WT1 point set is empty")
    return points


def _write_stations(path, points, weights, axis, series):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(STATION_COLUMNS)
        for point, weight in zip(points, weights):
            if weight is None:
                writer.writerow((*point, "NONE", *([""] * (len(STATION_COLUMNS) - 5))))
                continue
            vals = _station_values(series, weight)
            for index, actual in enumerate(axis["actual_time_unix_s"]):
                writer.writerow((*point, "d03", actual,
                                 *(repr(float(vals[name][index])) if vals.get(name) is not None
                                   and np.isfinite(vals[name][index]) else "" for name in UNITS)))


def _identity(path):
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": _sha256_file(path)}


def _file_stamp(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _check_source(path, fd, initial):
    if _file_stamp(os.fstat(fd)) != initial or _file_stamp(path.stat()) != initial:
        raise ValueError(f"{path}: input identity changed during extraction")


@contextmanager
def _bound_source(path):
    """Keep the same inode open across hashing and decoding, and refuse changed inputs."""
    with path.open("rb") as stream:
        fd = stream.fileno()
        initial = _file_stamp(os.fstat(fd))
        # netCDF4 needs a filename for disk-backed decoding. The Linux descriptor
        # path names this open file even if the input directory entry is replaced.
        fd_path = Path(f"/proc/self/fd/{fd}")
        info = {"path": str(path), "bytes": initial[2], "sha256": _sha256_file(fd_path)}
        _check_source(path, fd, initial)
        yield stream, fd_path, info
        _check_source(path, fd, initial)


def extract_d03(paths, points_path: Path, issue: datetime, out: Path, *, sgs: bool = False) -> dict:
    """Extract only the explicitly supplied retained, single-record d03 history files."""
    from netCDF4 import Dataset

    if out.exists():
        raise FileExistsError(out)
    with _bound_source(points_path) as (stream, _, points_identity):
        points = _read_points(stream)
    frames = sorted((frame_time(path), path) for path in paths)
    if not frames:
        raise ValueError("at least one d03 frame is required")
    axis = {"lead_h": [], "tau_h": [], "actual_time_unix_s": [], "time_offset_seconds": []}
    source_frames, sgs_status = [], []
    surface = {}
    products = {}
    grid = None
    rotation = {}
    for index, ((domain, actual), path) in enumerate(frames):
        lead_s = int((actual - issue).total_seconds())
        lead, offset = divmod(lead_s, 3600)
        if domain != "d03" or not (6 <= lead <= np.iinfo(np.int16).max and 0 <= offset < 60):
            raise ValueError(f"{path}: expected d03 and a WT1 actual time within [nominal, nominal + 60 s)")
        if axis["lead_h"] and lead <= axis["lead_h"][-1]:
            raise ValueError(f"{path}: duplicate WT1 lead {lead}")
        for key, value in zip(axis, (lead, lead - 6, int(actual.timestamp()), offset)):
            axis[key].append(value)
        with _bound_source(path) as (_, fd_path, identity), Dataset(fd_path) as ds:
            ds.set_auto_scale(False)
            if int(ds.getncattr("GRID_ID")) != 3 or _times(ds, path) != actual:
                raise ValueError(f"{path}: GRID_ID or NetCDF Times disagrees with file name")
            if _attr_start(ds) != issue + timedelta(hours=6):
                raise ValueError(f"{path}: expected WT1 model start at issue + 6 hours")
            frame_grid = {name: _read(ds, name, XY) for name in GRID}
            if any(values is None for values in frame_grid.values()):
                raise ValueError(f"{path}: missing station geometry")
            if grid is None:
                grid = frame_grid
                weights = _point_weights(grid, points)
                if sgs:
                    shape = (len(frames), *grid["XLAT"].shape)
                    products = {name: np.full(shape, -1, "i1") if name == "CLOUD_MASK_TOT"
                                else np.full(shape, np.nan, "f4") for name in SGS_UNITS}
            elif any(not np.array_equal(frame_grid[name], grid[name]) for name in GRID):
                raise ValueError(f"{path}: station geometry changed between frames")
            frame_rotation = {name: _read(ds, name, XY) for name in ROTATION}
            for name, values in frame_rotation.items():
                if values is not None and not np.array_equal(rotation.setdefault(name, values), values):
                    raise ValueError(f"{path}: {name} changed between frames")
            fields = _read_surface(ds, frame_rotation)
            identity["missing_surface_sources"] = [name for name in SURFACE if fields[name] is None]
            identity["missing_surface_sources"].extend(name for name in ROTATION if frame_rotation[name] is None)
            for name, values in fields.items():
                if values is not None:
                    if name not in surface:
                        surface[name] = np.full((len(frames), *values.shape), np.nan, "f4")
                    surface[name][index] = values
            if sgs:
                values, status = _sgs_fields(ds)
                sgs_status.append(status)
                for name, value in values.items():
                    products[name][index] = value
        source_frames.append(identity)
    time_axis = {key: np.asarray(axis[key], dtype) for key, dtype in
                 (("lead_h", "i2"), ("tau_h", "i2"), ("actual_time_unix_s", "i8"), ("time_offset_seconds", "f4"))}
    out.mkdir()
    _write_stations(out / STATION_FILE, points, weights, time_axis, surface)
    outputs = [STATION_FILE]
    if sgs:
        np.savez_compressed(out / SGS_FILE, **time_axis, **products)
        outputs.append(SGS_FILE)
    manifest = {"schema": SCHEMA, "status": "COMPLETE", "issue": issue.strftime("%Y%m%d_%Hz"), "domain": "d03",
                "extractor_sha256": _sha256_file(Path(__file__)),
                "point_file": points_identity, "points": len(points), "in_d03": sum(w is not None for w in weights),
                "frames": [{**source, **{key: axis[key][i] for key in axis}} for i, source in enumerate(source_frames)],
                "station_columns": STATION_COLUMNS, "station_units": UNITS,
                "artifacts": {name: _identity(out / name) for name in outputs}}
    if sgs:
        manifest["sgs"] = {"units": SGS_UNITS, "threshold_kg_kg": SGS_THRESHOLD, "frame_status": sgs_status,
                           "missing_mask_value": -1}
    _atomic_bytes(out / "MANIFEST.json", (json.dumps(manifest, indent=2) + "\n").encode())
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", required=True, help="WT1 issue as YYYYMMDD_HHz (UTC)")
    parser.add_argument("--points", type=Path, required=True, help="frozen WT1 POINTS.parquet")
    parser.add_argument("--out", type=Path, required=True, help="fresh output directory")
    parser.add_argument("--sgs", action="store_true", help="also deliver d03_sgs_cloud.npz")
    parser.add_argument("frames", type=Path, nargs="+", help="explicit retained d03 wrfout files")
    args = parser.parse_args(argv)
    try:
        issue = datetime.strptime(args.issue, "%Y%m%d_%Hz").replace(tzinfo=timezone.utc)
        if issue.strftime("%Y%m%d_%Hz") != args.issue:
            raise ValueError("--issue must be YYYYMMDD_HHz")
        extract_d03(args.frames, args.points, issue, args.out, sgs=args.sgs)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
