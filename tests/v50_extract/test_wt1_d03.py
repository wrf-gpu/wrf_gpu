"""Contract edge cases for the offline d03 WT1 adapter."""
import csv
import json
import shutil

import netCDF4
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gpuwrf.extract import wt1_d03 as wt1


def _frame(path, hour, *, pbl=5, sgs=True, mass=True, surface=True, rotation=wt1.ROTATION):
    with netCDF4.Dataset(path, "w") as ds:
        for name, length in (("Time", 1), ("DateStrLen", 19), ("south_north", 3), ("west_east", 3),
                             ("bottom_top", 2), ("bottom_top_stag", 3)):
            ds.createDimension(name, length)
        ds.GRID_ID = 3
        ds.BL_PBL_PHYSICS = pbl
        ds.SIMULATION_START_DATE = "2026-02-28_00:00:00"
        ds.createVariable("Times", "S1", ("Time", "DateStrLen"))[0] = list(f"2026-02-28_{hour:02d}:00:06")

        def write(name, dims, value):
            ds.createVariable(name, "f4", ("Time", *dims))[0] = value

        y, x = np.indices((3, 3), dtype="f4")
        for name, value in {"XLAT": 28 + 0.01*y, "XLONG": -16 + 0.01*x,
                            "U10": 5, "V10": 2, "T2": 300, "PSFC": 100000, "HFX": 0}.items():
            write(name, wt1.XY, value)
        for name in rotation:
            write(name, wt1.XY, 1 if name == "COSALPHA" else 0)
        if surface:
            write("Q2", wt1.XY, 0.01)
            write("SWDOWN", wt1.XY, 100)
        qc = np.zeros((2, 3, 3), "f4")
        qc[0, 0, 0] = 6e-6
        qc[1, 1, 1] = 1.4e-5
        write("QCLOUD", (*wt1.Z, *wt1.XY), qc)
        if sgs:
            qbl = np.zeros_like(qc)
            qbl[0, 0, 0] = 5e-6
            write("QC_BL", (*wt1.Z, *wt1.XY), qbl)
        write("PH", (*wt1.ZW, *wt1.XY), 0)
        write("PHB", (*wt1.ZW, *wt1.XY), np.array([0, 981, 1962], "f4")[:, None, None])
        write("HGT", wt1.XY, 0)
        if mass:
            for name, value in {"MU": 1000, "MUB": 88000}.items():
                write(name, wt1.XY, value)
            for name, value in {"C1H": [0.75, 0.5], "C2H": [22250, 44500], "DNW": [-0.25, -0.75]}.items():
                write(name, wt1.Z, value)


def _inputs(tmp_path):
    points = tmp_path / "POINTS.parquet"
    pq.write_table(pa.table({"phys_id": ["sea", "outside"], "role": ["sar_support_geometry_only", "station"],
                             "lat": [28.005, 29.0], "lon": [-15.995, -17.0]}), points)
    frames = [tmp_path / f"wrfout_d03_2026-02-28_{i:02d}:00:06" for i in range(4)]
    _frame(frames[0], 0)
    _frame(frames[1], 1, mass=False, surface=False)
    _frame(frames[2], 2, pbl=1)  # A non-MYNN writer can still advertise QC_BL.
    _frame(frames[3], 3, sgs=False)
    return points, frames


def _args(tmp_path, points):
    return ["--issue", "20260227_18z", "--points", str(points), "--out", str(tmp_path / "products")]


def test_real_file_interface_preserves_zero_and_missing_per_channel(tmp_path):
    points, frames = _inputs(tmp_path)
    out = tmp_path / "products"
    assert wt1.main([*_args(tmp_path, points), "--sgs", *map(str, reversed(frames))]) == 0
    manifest = json.loads((out / "MANIFEST.json").read_text())
    assert manifest["status"] == "COMPLETE"
    assert manifest["point_file"]["sha256"] == wt1._sha256_file(points)
    for name, info in manifest["artifacts"].items():
        assert info["sha256"] == wt1._sha256_file(out / name)
    with (out / wt1.STATION_FILE).open() as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == wt1.STATION_COLUMNS
    assert [row["phys_id"] for row in rows] == ["sea"] * 4 + ["outside"]
    assert float(rows[0]["HFX"]) == 0.0
    assert float(rows[0]["U10"]) == 5.0
    assert float(rows[0]["SWDOWN"]) == 100.0
    assert rows[1]["Q2"] == rows[1]["RH"] == rows[1]["SWDOWN"] == ""
    assert "Q2" in manifest["frames"][1]["missing_surface_sources"]
    assert rows[-1]["domain"] == "NONE" and rows[-1]["actual_time_unix_s"] == ""
    with np.load(out / wt1.SGS_FILE) as sgs:
        np.testing.assert_array_equal(sgs["lead_h"], [6, 7, 8, 9])
        np.testing.assert_array_equal(sgs["tau_h"], [0, 1, 2, 3])
        np.testing.assert_array_equal(sgs["time_offset_seconds"], [6, 6, 6, 6])
        assert sgs["CLOUD_MASK_TOT"].dtype == np.int8
        assert sgs["Z_BASE_TOT"][0, 0, 0] == 0.0 and sgs["Z_BASE_TOT_AGL"][0, 0, 0] == 0.0
        assert sgs["CLOUD_MASK_TOT"][0, 0, 0] == 1
        assert np.isnan(sgs["Z_BASE_TOT"][0, 0, 1]) and sgs["CLOUD_MASK_TOT"][0, 0, 1] == 0
        expected = (float(np.float32(6e-6)) + float(np.float32(5e-6))) * 89000 * 0.25 / 9.81
        assert sgs["LWP_TOT"][0, 0, 0] == np.float32(expected)
        assert np.isnan(sgs["LWP_TOT"][1]).all() and sgs["CLOUD_MASK_TOT"][1, 0, 0] == 1
        assert (sgs["CLOUD_MASK_TOT"][2:] == -1).all() and np.isnan(sgs["LWP_TOT"][2:]).all()
    assert manifest["sgs"]["frame_status"][1]["LWP_TOT"] == "MISSING_DRY_MASS_SOURCE"
    assert manifest["sgs"]["frame_status"][2]["LWP_TOT"] == "UNAVAILABLE_NON_MYNN"
    assert manifest["sgs"]["frame_status"][3]["LWP_TOT"] == "MISSING_CLOUD_WATER_SOURCE"


def test_station_only_and_no_overwrite(tmp_path):
    points, frames = _inputs(tmp_path)
    with netCDF4.Dataset(frames[0], "a") as ds:
        ds["QC_BL"][0, 0, 0, 0] = np.float32(9.96921e36)
    args = [*_args(tmp_path, points), str(frames[0])]
    assert wt1.main(args) == 0
    out = tmp_path / "products"
    assert sorted(p.name for p in out.iterdir()) == ["MANIFEST.json", wt1.STATION_FILE]
    original = (out / "MANIFEST.json").read_bytes()
    with pytest.raises(SystemExit, match="1"):
        wt1.main(args)
    assert (out / "MANIFEST.json").read_bytes() == original


def test_per_frame_rotation_absence_keeps_native_and_sgs_products(tmp_path):
    points, frames = _inputs(tmp_path)
    _frame(frames[0], 0, rotation=())
    _frame(frames[2], 2, rotation=("SINALPHA",))
    assert wt1.main([*_args(tmp_path, points), "--sgs", *map(str, frames[:3])]) == 0
    out = tmp_path / "products"
    manifest = json.loads((out / "MANIFEST.json").read_text())
    assert manifest["frames"][0]["missing_surface_sources"][-2:] == list(wt1.ROTATION)
    assert manifest["frames"][2]["missing_surface_sources"][-1:] == ["COSALPHA"]
    with (out / wt1.STATION_FILE).open() as f:
        rows = list(csv.DictReader(f))
    for row in (rows[0], rows[2]):
        assert all(row[name] == "" for name in ("u10_east", "v10_north", "spd", "dir"))
        assert [float(row[name]) for name in ("U10", "V10", "T2", "SWDOWN")] == [5, 2, 300, 100]
    assert float(rows[1]["u10_east"]) == 5
    assert float(rows[1]["v10_north"]) == 2
    with np.load(out / wt1.SGS_FILE) as sgs:
        assert sgs["CLOUD_MASK_TOT"][0, 0, 0] == sgs["CLOUD_MASK_TOT"][2, 0, 0] == 1
        assert (sgs["LWP_TOT"][[0, 2], 0, 0] > 0).all()


@pytest.mark.parametrize("source", ["frame", "point_file"])
@pytest.mark.parametrize("phase", ["hash", "decode"])
def test_input_replacement_refuses_publication(tmp_path, monkeypatch, capsys, source, phase):
    points, frames = _inputs(tmp_path)
    target = frames[0] if source == "frame" else points
    replacement = tmp_path / "replacement"
    shutil.copyfile(target, replacement)

    if phase == "hash":
        original = wt1._sha256_file

        def hash_then_replace(path):
            stamp = path.stat()
            digest = original(path)
            if target.stat().st_ino == stamp.st_ino:
                replacement.replace(target)
            return digest

        monkeypatch.setattr(wt1, "_sha256_file", hash_then_replace)
    else:
        name = "_read_surface" if source == "frame" else "_read_points"
        original = getattr(wt1, name)

        def decode_then_replace(*args):
            values = original(*args)
            replacement.replace(target)
            return values

        monkeypatch.setattr(wt1, name, decode_then_replace)
    with pytest.raises(SystemExit, match="1"):
        wt1.main([*_args(tmp_path, points), "--sgs", str(frames[0])])
    assert not replacement.exists()
    assert not (tmp_path / "products").exists()
    assert f"{target}: input identity changed during extraction" in capsys.readouterr().err


@pytest.mark.parametrize("bad_input", ["duplicate", "timestamp", "fill"])
def test_invalid_inputs_cannot_publish_a_receipt(tmp_path, capsys, bad_input):
    points, frames = _inputs(tmp_path)
    files = [str(frames[0])]
    if bad_input == "duplicate":
        files *= 2
    else:
        with netCDF4.Dataset(frames[0], "a") as ds:
            if bad_input == "timestamp":
                ds["Times"][0, -1] = "7"
            else:
                ds["QC_BL"][0, 0, 0, 0] = np.float32(9.96921e36)
    with pytest.raises(SystemExit, match="1"):
        wt1.main([*_args(tmp_path, points), "--sgs", *files])
    assert not (tmp_path / "products" / "MANIFEST.json").exists()
    assert {"duplicate": "duplicate WT1 lead", "timestamp": "NetCDF Times disagrees",
            "fill": "QC_BL has masked/fill values"}[bad_input] in capsys.readouterr().err
