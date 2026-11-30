from datetime import datetime, timezone

from netCDF4 import Dataset
import numpy as np
import pytest

from gpuwrf.onboard import mur_sst
from gpuwrf.onboard.forcing import sha256
from gpuwrf.onboard.mur_sst import stage_mur


@pytest.fixture
def mur_case(tmp_path):
    case = tmp_path / "case"
    case.mkdir()
    (case / "namelist.input").write_text(
        """
&time_control
 run_hours=6, start_year=2026, start_month=7, start_day=22, start_hour=0,
 end_year=2026, end_month=7, end_day=22, end_hour=6,
 interval_seconds=21600, io_form_auxinput4=2, auxinput4_interval=360, input_from_file=.true.,
/
&domains
 max_dom=1, time_step=27, feedback=0,
/
&physics
 sst_update=1,
/
"""
    )
    lat, lon = 28 + 0.01 * np.arange(25), -17 + 0.01 * np.arange(25)
    source = tmp_path / "mur.nc"
    valid = datetime(2026, 7, 16, 9, tzinfo=timezone.utc)
    with Dataset(source, "w") as ds:
        ds.id = "MUR-JPL-L4-GLOB-v04.1"
        ds.createDimension("time", 1)
        time = ds.createVariable("time", "f8", ("time",))
        time.units = "seconds since 1970-01-01T00:00:00Z"
        time[:] = valid.timestamp()
        for name, axis, units in (("latitude", lat, "degrees_north"), ("longitude", lon, "degrees_east")):
            ds.createDimension(name, len(axis))
            variable = ds.createVariable(name, "f4", (name,))
            variable.units = units
            variable[:] = axis
        dims = ("time", "latitude", "longitude")
        mask = ds.createVariable("mask", "i1", dims)
        mask[:] = 2
        mask[0, 10, [3, 9]] = 1
        # The retained target at [10, 15] is 0.04° away along both axes.
        # This donor is inside the search box but about 5.9 km from the target.
        mask[0, 14, 19] = 1
        sst = ds.createVariable("analysed_sst", "f8", dims)
        sst.units = "degree_C"
        sst[:] = 99  # Finite land samples must not be used.
        sst[0, 10, [3, 9]] = [22, 23]
        sst[0, 14, 19] = 24
    for hour in (0, 6):
        label = f"2026-07-22_{hour:02d}:00:00"
        with Dataset(case / f"met_em.d01.{label}.nc", "w") as ds:
            ds.FLAG_SST = 1
            ds.ISWATER = 17
            for name, size in (("Time", 1), ("DateStrLen", 19), ("south_north", 1), ("west_east", 5)):
                ds.createDimension(name, size)
            ds.createVariable("Times", "S1", ("Time", "DateStrLen"))[0] = np.frombuffer(label.encode(), "S1")
            for name, values in {
                "LANDMASK": [-1, 0, 0, 0, 1],
                "LU_INDEX": [17, 17, 17, 21, 17],
                "XLAT_M": lat[[10, 10, 10, 11, 12]],
                "XLONG_M": lon[[3, 8, 15, 3, 3]],
                "SST": [290 + hour] * 5,
                "SKINTEMP": [291 + hour] * 5,
            }.items():
                variable = ds.createVariable(name, "f4", ("Time", "south_north", "west_east"))
                variable.units = "K" if name in ("SST", "SKINTEMP") else ""
                variable[0, 0] = values
    return source, case


def test_mur_hold_preserves_background_beyond_coastal_limit(mur_case, tmp_path):
    source, case = mur_case
    output = tmp_path / "output"
    issue = datetime(2026, 7, 21, 18, tzinfo=timezone.utc)
    receipt = stage_mur(source, sha256(source), case, output, issue)
    assert (output / "namelist.input").read_bytes() == (case / "namelist.input").read_bytes()
    domain = receipt["domains"]["d01"]
    assert (domain["mapped_cells"], domain["coastal_cells"], domain["retained_cells"]) == (2, 1, 1)
    for record, hour in zip(domain["records"], (0, 6), strict=True):
        name = record["file"]
        assert sha256(case / name) == record["input_sha256"]
        assert sha256(output / name) == record["output_sha256"]
        with Dataset(output / name) as ds:
            for field, old in (("SST", 290), ("SKINTEMP", 291)):
                np.testing.assert_array_equal(
                    ds[field][0, 0], np.array([295.15, 296.15, *[old + hour] * 3], dtype=np.float32)
                )
    with pytest.raises(FileExistsError):
        stage_mur(source, sha256(source), case, output, issue)


def test_mur_rejects_unpinned_source_future_analysis_and_wrong_alarm(mur_case, tmp_path):
    source, case = mur_case
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="SHA256"):
        stage_mur(source, "0" * 64, case, output, datetime(2026, 7, 21, tzinfo=timezone.utc))
    with pytest.raises(ValueError, match="analysis valid time"):
        stage_mur(source, sha256(source), case, output, datetime(2026, 7, 16, tzinfo=timezone.utc))
    namelist = case / "namelist.input"
    original = namelist.read_text()
    namelist.write_text(original.replace("auxinput4_interval=360", "auxinput4_interval=180"))
    with pytest.raises(ValueError, match="aux4 interval equal to metgrid"):
        stage_mur(source, sha256(source), case, output, datetime(2026, 7, 21, tzinfo=timezone.utc))
    namelist.write_text(original.replace("input_from_file=.true.", "input_from_file=.false."))
    with pytest.raises(ValueError, match="input_from_file"):
        stage_mur(source, sha256(source), case, output, datetime(2026, 7, 21, tzinfo=timezone.utc))
    assert not output.exists()


def test_mur_decodes_the_verified_copy_if_upstream_file_changes(mur_case, tmp_path, monkeypatch):
    source, case = mur_case
    expected = sha256(source)

    def replace_after_first_checksum(path):
        digest = sha256(path)
        if digest == expected:
            source.write_bytes(b"replacement")
        return digest

    monkeypatch.setattr(mur_sst, "sha256", replace_after_first_checksum)
    receipt = stage_mur(source, expected, case, tmp_path / "output",
                        datetime(2026, 7, 21, 18, tzinfo=timezone.utc))
    assert source.read_bytes() == b"replacement"
    assert receipt["source_sha256"] == expected
