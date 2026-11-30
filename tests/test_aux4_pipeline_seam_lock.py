"""The nested pipeline is the only caller that can admit the aux4-active path: it must ask the
real root-seam predicate of the domain's built namelist, and refuse when it is absent or false.
The product CLI must refuse the same case on a resume."""
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

START = datetime(2023, 1, 15)
SOURCE = Path(__file__).resolve().parents[1] / "examples/switzerland_d01"


def _case(tmp_path, *, dveg=7, begin_h=0):
    from netCDF4 import Dataset

    case = tmp_path / "case"
    case.mkdir()
    for name in ("wrfinput_d01", "wrfbdy_d01"):
        (case / name).symlink_to(SOURCE / name)
    text = (SOURCE / "namelist.input").read_text()
    aux = " io_form_auxinput4 = 2,\n auxinput4_interval = 60,\n"
    if begin_h:
        aux += f" auxinput4_begin_h = {begin_h},\n"
    text = text.replace("&time_control\n", "&time_control\n" + aux, 1)
    text = text.replace("&physics\n", "&physics\n sst_update = 1,\n", 1)
    (case / "namelist.input").write_text(text + f"\n&noah_mp\n dveg = {dveg},\n/\n")
    with Dataset(SOURCE / "wrfinput_d01") as src, Dataset(case / "wrflowinp_d01", "w") as ds:
        start = datetime.strptime(bytes(src["Times"][0]).decode(), "%Y-%m-%d_%H:%M:%S")
        ny, nx = src["SST"].shape[1:]
        for dim, size in (("Time", 3), ("DateStrLen", 19), ("south_north", ny), ("west_east", nx)):
            ds.createDimension(dim, size)
        times = ds.createVariable("Times", "S1", ("Time", "DateStrLen"))
        for record in range(3):
            stamp = start + timedelta(hours=record)
            times[record] = np.frombuffer(f"{stamp:%Y-%m-%d_%H:%M:%S}".encode(), dtype="S1")
        for field, source in (("SST", "SST"), ("SEAICE", None), ("VEGFRA", "VEGFRA"), ("ALBBCK", None), ("LAI", "LAI")):
            row = np.asarray(src[source][0]) if source else np.zeros((ny, nx), np.float32)
            ds.createVariable(field, "f4", ("Time", "south_north", "west_east"))[:] = np.broadcast_to(row, (3, ny, nx))
    return case


def _load(case, tmp_path):
    from gpuwrf.integration.nested_pipeline import NestedPipelineConfig, _load_domains

    config = NestedPipelineConfig(case, tmp_path / "out", tmp_path / "proof", hours=1, max_dom=1)
    return _load_domains(config, ("d01",))[1]["d01"].namelist


@pytest.mark.parametrize("predicate", ["absent", False, True])
def test_pipeline_admits_active_aux4_only_through_the_seam_predicate(tmp_path, monkeypatch, predicate):
    from gpuwrf.runtime import operational_mode

    seen = []
    if predicate == "absent":
        monkeypatch.delattr(operational_mode, "_use_root_noah_seam", raising=False)
    else:
        monkeypatch.setattr(operational_mode, "_use_root_noah_seam",
                            lambda namelist: seen.append(namelist) or predicate, raising=False)
    case = _case(tmp_path)
    if predicate is True:
        namelist = _load(case, tmp_path)
        assert type(namelist.lower_boundary).__name__ == "LowerBoundaryWithLAI"
    else:
        with pytest.raises(ValueError, match=r"d01: prescribed aux4 LAI.*root Noah seam"):
            _load(case, tmp_path)
    if predicate != "absent":
        (asked,) = seen
        assert type(asked).__name__ == "OperationalNamelist" and asked.grid.projection.dx_m == 3000.0


@pytest.mark.parametrize("dveg,begin_h,extra", [
    (7, 0, []), (4, 6, []), (7, 0, ["--extend-run"]),
])
def test_product_cli_refuses_active_aux4_on_resume(tmp_path, capsys, dveg, begin_h, extra):
    from gpuwrf import cli

    case = _case(tmp_path, dveg=dveg, begin_h=begin_h)
    rc = cli.main(["run", "--input-dir", str(case), "--output-dir", str(tmp_path / "out"), "--hours", "1",
                   "--dry-run", "--resume-checkpoint", str(tmp_path / "checkpoint"), *extra])
    assert rc != 0
    assert "gpuwrf: error: auxinput4 preflight: d01:" in capsys.readouterr().err
