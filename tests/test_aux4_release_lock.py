"""v0.5.3 aux4 lock coupled to the root Noah seam (rnd 28.11, option a, condition 3).

The aux4-active path (delayed auxinput4_begin, prescribed aux4 LAI under Noah-MP
dveg 7/8/9) runs only on a domain where the root Noah seam is active; every
other case stays fail-closed, in the pre-JAX CLI preflight and in the loader.
Ordinary aux4 (zero begin, no prescribed LAI) is unaffected.
"""
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

import gpuwrf.io.lower_boundary_setup as setup
from gpuwrf.io.lower_boundary_setup import (
    aux4_seam_preflight,
    load_checked_lower_boundary,
    root_seam_admissible,
)

START = datetime(2023, 1, 15)
LOADER = dict(run_start=START, dt_s=18, shape=(1, 1), run_seconds=7200)


def _write_aux4(path, offsets=(0, 3600), lai=True):
    from netCDF4 import Dataset

    with Dataset(path, "w") as ds:
        for dim, size in (("Time", len(offsets)), ("DateStrLen", 19), ("y", 1), ("x", 1)):
            ds.createDimension(dim, size)
        times = ds.createVariable("Times", "S1", ("Time", "DateStrLen"))
        for record, offset in enumerate(offsets):
            stamp = START + timedelta(seconds=offset)
            times[record] = np.frombuffer(f"{stamp:%Y-%m-%d_%H:%M:%S}".encode(), dtype="S1")
        fields = [("SST", 290), ("SEAICE", 0), ("VEGFRA", 50), ("ALBBCK", .12)] + ([("LAI", 2.5)] if lai else [])
        for field, value in fields:
            ds.createVariable(field, "f4", ("Time", "y", "x"))[:] = value


def _namelist(dveg=4, begin_h=0, interval=(60,), lsm=4, sst=1):
    controls = {"io_form_auxinput4": 2, "auxinput4_interval": list(interval)}
    if begin_h:
        controls["auxinput4_begin_h"] = [begin_h]
    return {"physics": {"sst_update": [sst], "sf_surface_physics": [lsm]},
            "time_control": controls, "noah_mp": {"dveg": dveg},
            "domains": {"dx": 9000, "dy": 9000, "e_we": [121], "e_sn": [71]}}


# --- loader: authoritative, fail-closed unless the caller proves the seam ---

@pytest.mark.parametrize("dveg", [7, 8, 9])
def test_loader_refuses_prescribed_lai_without_seam_and_loads_it_with_seam(tmp_path, dveg):
    _write_aux4(tmp_path / "wrflowinp_d01")
    with pytest.raises(ValueError, match=r"d01: prescribed aux4 LAI.*root Noah seam.*CPU-WRF"):
        load_checked_lower_boundary(tmp_path, _namelist(dveg=dveg), "d01", **LOADER)
    boundary = load_checked_lower_boundary(tmp_path, _namelist(dveg=dveg), "d01", seam_active=True, **LOADER)
    assert type(boundary).__name__ == "LowerBoundaryWithLAI"
    np.testing.assert_array_equal(boundary.activation_steps, [0, 200])


def test_loader_refuses_delayed_begin_without_seam(tmp_path):
    _write_aux4(tmp_path / "wrflowinp_d01", offsets=(3600, 7200), lai=False)
    (tmp_path / "wrfinput_d01").symlink_to(tmp_path / "wrflowinp_d01")
    with pytest.raises(ValueError, match=r"d01: delayed auxinput4_begin needs"):
        load_checked_lower_boundary(tmp_path, _namelist(begin_h=1), "d01", **LOADER)


def test_loader_ordinary_aux4_needs_no_seam(tmp_path):
    _write_aux4(tmp_path / "wrflowinp_d01")  # LAI present, dveg 4: WRF does not prescribe it
    boundary = load_checked_lower_boundary(tmp_path, _namelist(dveg=4), "d01", **LOADER)
    assert type(boundary).__name__ == "LowerBoundary"
    _write_aux4(tmp_path / "wrflowinp_d01", lai=False)
    boundary = load_checked_lower_boundary(tmp_path, _namelist(dveg=7), "d01", **LOADER)
    assert type(boundary).__name__ == "LowerBoundary"


def test_shorter_aux4_input_reuses_primed_window_without_compile(tmp_path, monkeypatch):
    import jax
    from jax._src import compiler
    from gpuwrf.integration.record_windows import RecordWindows, WINDOW_RECORDS
    from gpuwrf.io.lower_boundary import lower_boundary_fields

    def initial_window(records):
        _write_aux4(tmp_path / "wrflowinp_d01",
                    offsets=tuple(3600 * i for i in range(records)), lai=False)
        boundary = load_checked_lower_boundary(tmp_path, _namelist(), "d01", **LOADER)
        assert boundary.activation_steps.shape == (records,)
        window = RecordWindows(dt_s=18, lower_boundary=boundary).initial_lower_boundary()
        assert window.activation_steps.shape == (WINDOW_RECORDS,)
        return window

    @jax.jit
    def first_sst(window):
        return lower_boundary_fields(window, 0)["SST"]

    # Prime once with the 72 h record count. The 48 h loader and the same
    # windowed call must succeed with all compile-or-cache lookups forbidden.
    full = np.asarray(first_sst(initial_window(13)))

    def unexpected_compile(*args, **kwargs):
        pytest.fail("the shorter AUX4 input requested a JAX executable")

    monkeypatch.setattr(compiler, "compile_or_get_cached", unexpected_compile)
    short = np.asarray(first_sst(initial_window(9)))
    assert full.dtype == short.dtype
    assert full.tobytes() == short.tobytes()


# --- pre-JAX preflight ---

def test_preflight_admits_active_root_only_with_seam(tmp_path):
    _write_aux4(tmp_path / "wrflowinp_d01")
    with pytest.raises(ValueError, match="d01: prescribed aux4 LAI"):
        aux4_seam_preflight(tmp_path, _namelist(dveg=7), ("d01",), root_seam=False)
    aux4_seam_preflight(tmp_path, _namelist(dveg=7), ("d01",), root_seam=True)
    with pytest.raises(ValueError, match="d01: delayed auxinput4_begin needs"):
        aux4_seam_preflight(tmp_path, _namelist(begin_h=6), ("d01",), root_seam=False)
    aux4_seam_preflight(tmp_path, _namelist(begin_h=6), ("d01",), root_seam=True)


def test_preflight_keeps_nests_fail_closed_even_with_root_seam(tmp_path):
    for domain in ("d01", "d02"):
        _write_aux4(tmp_path / f"wrflowinp_{domain}")
    nml = _namelist(dveg=7, interval=(60, 60))
    with pytest.raises(ValueError, match="d02: prescribed aux4 LAI"):
        aux4_seam_preflight(tmp_path, nml, ("d01", "d02"), root_seam=True)
    # A nest without an aux4 interval reads nothing, as in WRF.
    aux4_seam_preflight(tmp_path, _namelist(dveg=7, interval=(60, 0)), ("d01", "d02"), root_seam=True)
    nml = _namelist(interval=(60, 60))
    nml["time_control"]["auxinput4_begin_h"] = [0, 1]
    with pytest.raises(ValueError, match="d02: delayed auxinput4_begin"):
        aux4_seam_preflight(tmp_path, nml, ("d02",), root_seam=True)


@pytest.mark.parametrize("kwargs,lai", [
    (dict(dveg=4), True), (dict(dveg=7), False), (dict(dveg=7, lsm=2), True), (dict(dveg=7, sst=0, begin_h=6), True),
])
def test_preflight_ordinary_cases_need_no_seam(tmp_path, kwargs, lai):
    _write_aux4(tmp_path / "wrflowinp_d01", lai=lai)
    aux4_seam_preflight(tmp_path, _namelist(**kwargs), ("d01",), root_seam=False)


def test_root_seam_admissible_mirrors_the_seam_predicate(monkeypatch):
    from gpuwrf.kernels import layout_pin

    monkeypatch.setattr(layout_pin, "ROOT_NOAH_SEAM", False, raising=False)
    assert not root_seam_admissible(_namelist(), True)
    monkeypatch.setattr(layout_pin, "ROOT_NOAH_SEAM", True, raising=False)
    assert root_seam_admissible(_namelist(), True)
    assert not root_seam_admissible(_namelist(), False)          # replay / non-native root
    small = _namelist()
    small["domains"].update(e_we=[60], e_sn=[60])                 # 59*59 <= 4096 columns
    assert not root_seam_admissible(small, True)
    coarse = _namelist()
    coarse["domains"].update(dx=3000, dy=3000)
    assert not root_seam_admissible(coarse, True)


# --- product CLI ---

def _swiss_case(tmp_path, *, dveg, begin_h=0):
    source = Path(__file__).resolve().parents[1] / "examples/switzerland_d01"
    case = tmp_path / "case"
    case.mkdir()
    for name in ("wrfinput_d01", "wrfbdy_d01"):
        (case / name).symlink_to(source / name)
    text = (source / "namelist.input").read_text()
    aux = " io_form_auxinput4 = 2,\n auxinput4_interval = 60,\n"
    if begin_h:
        aux += f" auxinput4_begin_h = {begin_h},\n"
    text = text.replace("&time_control\n", "&time_control\n" + aux, 1)
    text = text.replace("&physics\n", "&physics\n sst_update = 1,\n", 1)
    text += f"\n&noah_mp\n dveg = {dveg},\n/\n"
    (case / "namelist.input").write_text(text)
    _write_aux4(case / "wrflowinp_d01")
    return case


@pytest.mark.parametrize("dveg,begin_h,refused", [
    (7, 0, "prescribed aux4 LAI"), (4, 6, "delayed auxinput4_begin"), (4, 0, None),
])
def test_product_cli_refuses_active_aux4_without_seam(tmp_path, capsys, dveg, begin_h, refused):
    from gpuwrf import cli

    case = _swiss_case(tmp_path, dveg=dveg, begin_h=begin_h)
    rc = cli.main(["run", "--input-dir", str(case), "--output-dir", str(tmp_path / "out"),
                   "--hours", "1", "--dry-run"])
    err = capsys.readouterr().err
    if refused is None:
        assert rc == 0, err
    else:
        assert rc != 0
        assert "gpuwrf: error: auxinput4 preflight: d01:" in err and refused in err


@pytest.mark.parametrize("dveg,begin_h", [(7, 0), (4, 6)])
def test_product_cli_admits_active_aux4_on_a_seam_root(tmp_path, capsys, monkeypatch, dveg, begin_h):
    from gpuwrf import cli

    seen = []
    monkeypatch.setattr(setup, "root_seam_admissible", lambda nml, native: seen.append(native) or True)
    case = _swiss_case(tmp_path, dveg=dveg, begin_h=begin_h)
    rc = cli.main(["run", "--input-dir", str(case), "--output-dir", str(tmp_path / "out"),
                   "--hours", "1", "--dry-run"])
    err = capsys.readouterr().err
    assert rc == 0, err
    assert seen == [True]  # the native single-domain root


# --- dveg 2/5/6: WRF overwrites the prognostic LAI at every aux4 read (manager 28.11) ---

@pytest.mark.parametrize("dveg", [2, 5, 6])
def test_dynamic_vegetation_with_aux4_lai_is_refused_even_on_a_seam_root(tmp_path, dveg):
    _write_aux4(tmp_path / "wrflowinp_d01")
    with pytest.raises(ValueError, match=rf"d01: wrflowinp_d01 carries LAI and Noah-MP dveg={dveg}.*v0.5.4.*CPU-WRF"):
        aux4_seam_preflight(tmp_path, _namelist(dveg=dveg), ("d01",), root_seam=True)
    with pytest.raises(ValueError, match=rf"dveg={dveg} \(dynamic vegetation\)"):
        load_checked_lower_boundary(tmp_path, _namelist(dveg=dveg), "d01", seam_active=True, **LOADER)


@pytest.mark.parametrize("dveg", [2, 5, 6])
def test_dynamic_vegetation_without_an_lai_read_is_admitted(tmp_path, dveg):
    _write_aux4(tmp_path / "wrflowinp_d01", lai=False)          # WRF has nothing to overwrite
    aux4_seam_preflight(tmp_path, _namelist(dveg=dveg), ("d01",), root_seam=False)
    boundary = load_checked_lower_boundary(tmp_path, _namelist(dveg=dveg), "d01", **LOADER)
    assert type(boundary).__name__ == "LowerBoundary"
    _write_aux4(tmp_path / "wrflowinp_d01")
    aux4_seam_preflight(tmp_path, _namelist(dveg=dveg, sst=0), ("d01",), root_seam=False)   # no aux4 stream
    aux4_seam_preflight(tmp_path, _namelist(dveg=dveg, lsm=2), ("d01",), root_seam=False)   # not Noah-MP
    _write_aux4(tmp_path / "wrflowinp_d02")
    aux4_seam_preflight(tmp_path, _namelist(dveg=dveg, interval=(0, 0)), ("d02",), root_seam=False)  # nest reads nothing


@pytest.mark.parametrize("dveg", [1, 3, 4])
def test_table_vegetation_with_aux4_lai_is_unchanged(tmp_path, dveg):
    # PHENOLOGY replaces the read LAI by the MPTABLE value (module_sf_noahmplsm.F:1297): Nightly/WN3 class.
    _write_aux4(tmp_path / "wrflowinp_d01")
    aux4_seam_preflight(tmp_path, _namelist(dveg=dveg), ("d01",), root_seam=False)
    boundary = load_checked_lower_boundary(tmp_path, _namelist(dveg=dveg), "d01", **LOADER)
    assert type(boundary).__name__ == "LowerBoundary"


@pytest.mark.parametrize("dveg", [1, 3, 4, 7])
def test_crop_model_with_aux4_lai_is_refused_under_every_dveg(tmp_path, dveg):
    # opt_crop > 0: PHENOLOGY is skipped on cropland (module_sf_noahmplsm.F:1295), so the read LAI is used there.
    nml = _namelist(dveg=dveg)
    nml["noah_mp"]["opt_crop"] = 1
    _write_aux4(tmp_path / "wrflowinp_d01")
    with pytest.raises(ValueError, match=r"d01: wrflowinp_d01 carries LAI and Noah-MP opt_crop=1 .*v0.5.4.*CPU-WRF"):
        aux4_seam_preflight(tmp_path, nml, ("d01",), root_seam=True)
    with pytest.raises(ValueError, match=r"opt_crop=1 \(crop model"):
        load_checked_lower_boundary(tmp_path, nml, "d01", seam_active=True, **LOADER)
    _write_aux4(tmp_path / "wrflowinp_d01", lai=False)          # nothing to overwrite
    aux4_seam_preflight(tmp_path, nml, ("d01",), root_seam=False)
    assert type(load_checked_lower_boundary(tmp_path, nml, "d01", **LOADER)).__name__ == "LowerBoundary"
    _write_aux4(tmp_path / "wrflowinp_d01")
    nml["noah_mp"]["opt_crop"] = 0
    if dveg != 7:
        aux4_seam_preflight(tmp_path, nml, ("d01",), root_seam=False)


def test_product_cli_refuses_dynamic_vegetation_with_aux4_lai(tmp_path, capsys, monkeypatch):
    from gpuwrf import cli

    monkeypatch.setattr(setup, "root_seam_admissible", lambda nml, native: True)
    case = _swiss_case(tmp_path, dveg=5)
    rc = cli.main(["run", "--input-dir", str(case), "--output-dir", str(tmp_path / "out"),
                   "--hours", "1", "--dry-run"])
    err = capsys.readouterr().err
    assert rc != 0
    assert "gpuwrf: error: auxinput4 preflight: d01: wrflowinp_d01 carries LAI and Noah-MP dveg=5" in err
