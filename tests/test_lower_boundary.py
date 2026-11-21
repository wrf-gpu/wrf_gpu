"""Control/branch regression. CPU-WRF evidence is wn3_lower_boundary_gate.py."""
from dataclasses import dataclass
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gpuwrf.io.lower_boundary import (
    LowerBoundary, apply_lower_boundary, load_lower_boundary, lower_boundary_history,
)
from gpuwrf.io.lower_boundary_setup import load_checked_lower_boundary
from gpuwrf.io.scheme_catalog import SupportStatus, classify_control


def _write_aux4(path, start, offsets):
    from netCDF4 import Dataset

    with Dataset(path, "w") as ds:
        for dim, size in (("Time", len(offsets)), ("DateStrLen", 19), ("y", 1), ("x", 1)):
            ds.createDimension(dim, size)
        times = ds.createVariable("Times", "S1", ("Time", "DateStrLen"))
        for record, offset in enumerate(offsets):
            stamp = start + timedelta(seconds=offset)
            times[record] = np.frombuffer(f"{stamp:%Y-%m-%d_%H:%M:%S}".encode(), dtype="S1")
        for field, value in (("SST", 290), ("SEAICE", 0), ("VEGFRA", 50), ("ALBBCK", .12)):
            ds.createVariable(field, "f4", ("Time", "y", "x"))[:] = value
        ds["SST"][:, 0, 0] = 290 + np.arange(len(offsets))


def _aux4_controls():
    return {"physics": {"sst_update": 1},
            "time_control": {"io_form_auxinput4": 2, "auxinput4_interval": 60}}


def test_native_aux4_setup_checks_exact_alarm_before_loading_sst(tmp_path):
    start = datetime(2026, 5, 17)
    namelist = _aux4_controls()
    _write_aux4(tmp_path / "wrflowinp_d01", start, (0, 3600))
    kwargs = dict(run_start=start, shape=(1, 1), run_seconds=7200)
    with pytest.raises(ValueError, match=r"Could not find matching time.*auxinput4.*01:00:18"):
        load_checked_lower_boundary(tmp_path, namelist, "d01", dt_s=54, **kwargs)
    boundary = load_checked_lower_boundary(tmp_path, namelist, "d01", dt_s=18, **kwargs)
    np.testing.assert_array_equal(boundary.activation_steps, [0, 200])


@pytest.mark.parametrize(
    "dt,offsets,steps,rows",
    [(18, (0, 0, 120, 3600, 3600, 7200, 9000), (0, 200, 400), (0, 3, 5)),
     (54, (0, 3618, 7236), (0, 67, 134), (0, 1, 2))],
)
def test_aux4_consumes_exact_cursor_rows(tmp_path, dt, offsets, steps, rows):
    start = datetime(2026, 5, 17)
    _write_aux4(tmp_path / "wrflowinp_d01", start, offsets)
    boundary = load_checked_lower_boundary(tmp_path, _aux4_controls(), "d01", run_start=start,
                                           dt_s=dt, shape=(1, 1), run_seconds=10800)
    np.testing.assert_array_equal(boundary.activation_steps, steps)
    np.testing.assert_array_equal(boundary.sst[:, 0, 0], 290 + np.asarray(rows))
    for i, (step, row) in enumerate(zip(steps[1:], rows[1:], strict=True), 1):
        assert float(lower_boundary_history(boundary, step)["SST"][0, 0]) == 290 + rows[i - 1]
        assert float(lower_boundary_history(boundary, step + 1)["SST"][0, 0]) == 290 + row


def test_regular_aux4_retains_terminal_payload(tmp_path):
    start = datetime(2026, 5, 17)
    _write_aux4(tmp_path / "wrflowinp_d01", start, (0, 3600, 7200))
    case = _aux4_controls()
    expected = load_lower_boundary(tmp_path, case, "d01", run_start=start, dt_s=18, shape=(1, 1))
    actual = load_checked_lower_boundary(tmp_path, case, "d01", run_start=start,
                                         dt_s=18, shape=(1, 1), run_seconds=7200)
    for a, b in zip(actual, expected, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


@pytest.mark.parametrize("interval_key", ["auxinput4_interval", "auxinput4_interval_m"])
def test_aux4_omitted_nest_interval_leaves_no_reads(tmp_path, interval_key):
    start = datetime(2026, 5, 17)
    nml = _aux4_controls()
    del nml["time_control"]["auxinput4_interval"]
    nml["time_control"][interval_key] = 60
    _write_aux4(tmp_path / "wrflowinp_d01", start, (0, 3600))
    args = dict(run_start=start, dt_s=18, shape=(1, 1), run_seconds=7200)
    np.testing.assert_array_equal(load_checked_lower_boundary(tmp_path, nml, "d01", **args).activation_steps,
                                  [0, 200])
    assert load_checked_lower_boundary(tmp_path, nml, "d02", **args) is None


def test_aux4_omitted_nest_begin_defaults_to_zero(tmp_path):
    start = datetime(2026, 5, 17)
    nml = _aux4_controls()
    nml["time_control"].update(auxinput4_interval=[60, 60], auxinput4_begin_h=1)
    _write_aux4(tmp_path / "wrflowinp_d02", start, (0, 3600))
    args = dict(run_start=start, dt_s=18, shape=(1, 1), run_seconds=7200)
    with pytest.raises(ValueError, match="delayed auxinput4_begin"):
        load_checked_lower_boundary(tmp_path, nml, "d01", **args)
    actual = load_checked_lower_boundary(tmp_path, nml, "d02", **args)
    np.testing.assert_array_equal(actual.activation_steps, [0, 200])


@pytest.fixture
def real_wn3_0227(tmp_path):
    from gpuwrf.assimilation.letkf.alisios_guard import GUARD, guarded_session
    from gpuwrf.io.gen2_accessor import parse_namelist

    path = Path("<DATA_ROOT>/server/work/src/alisios/wrf_gen/wg_20260227_18z_a1/run/run")
    nml_path = path / "namelist.input"
    files = (nml_path, *(path / f"wrflowinp_d{i:02d}" for i in range(1, 4)))
    if not GUARD.is_file():
        pytest.skip("ALISIOS reference guard unavailable")
    valid_days = ["20260228", "20260301", "20260302", "20260303"]
    allowed = {nml_path: "20260227", **{p: valid_days for p in files[1:]}}
    with guarded_session(allowed, ["20260227"], tmp_path / "guard",
                         purpose="WRF auxinput4 alarm regression, WN3 0227"):
        if not all(p.is_file() for p in files):
            pytest.skip("read-only WN3 0227 reference unavailable")
        yield path, parse_namelist(nml_path)


@pytest.mark.parametrize("cutoff", ["6", "6,0,0"])
def test_wn3_0227_aux4_cutoff_applies_to_its_own_domain(real_wn3_0227, tmp_path, cutoff):
    from gpuwrf.io.auxiliary_time import parse_auxiliary_times
    from gpuwrf.io.gen2_accessor import parse_namelist
    from gpuwrf.io.netcdf_lock import Dataset

    path, _ = real_wn3_0227
    original = (path / "namelist.input").read_text()
    namelist_path = tmp_path / "namelist.input"
    namelist_path.write_text(original.replace("&time_control", f"&time_control\n auxinput4_end_h = {cutoff},", 1))
    nml = parse_namelist(namelist_path)
    assert nml["time_control"]["auxinput4_end_h"] == (6 if cutoff == "6" else [6, 0, 0])
    for domain, dt, active_hours in (("d01", 54, (0, 6)), ("d02", 18, (0, 6, 12)),
                                      ("d03", 6, (0, 6, 12))):
        with Dataset(path / f"wrflowinp_{domain}") as ds:
            start = parse_auxiliary_times(ds)[0]
            sst = np.asarray(ds["SST"][:3], dtype=np.float32)
        boundary = load_checked_lower_boundary(path, nml, domain, run_start=start,
                                               dt_s=dt, shape=sst.shape[1:], run_seconds=18 * 3600)
        steps = np.asarray(boundary.activation_steps)
        np.testing.assert_array_equal(steps[steps * dt < 18 * 3600],
                                      [hour * 3600 // dt for hour in active_hours])
        assert np.any(sst[1] != sst[2])
        # History at the cutoff time precedes that solve's aux read.
        for own_step, row in ((21600 // dt, 0), (21600 // dt + 1, 1),
                              (43200 // dt + 1, len(active_hours) - 1),
                              (64800 // dt, len(active_hours) - 1)):
            np.testing.assert_array_equal(lower_boundary_history(boundary, own_step)["SST"], sst[row])


def test_wn3_0227_aux4_refuses_delayed_begin_before_attaching_sst(real_wn3_0227):
    path, nml = real_wn3_0227
    nml["time_control"]["auxinput4_begin_h"] = [6, 0, 0]
    with pytest.raises(ValueError, match="delayed auxinput4_begin.*requires a step 0 read"):
        load_checked_lower_boundary(path, nml, "d01", run_start=datetime(2026, 2, 28),
                                    dt_s=54, shape=(70, 120), run_seconds=18 * 3600)


def test_wn3_0227_aux4_exact_50_second_parent_clock(real_wn3_0227):
    from gpuwrf.integration.run_alignment import dt_by_domain
    from gpuwrf.io.auxiliary_time import parse_auxiliary_times
    from gpuwrf.io.netcdf_lock import Dataset

    path, nml = real_wn3_0227
    domains = nml["domains"]
    domains["time_step"] = 50
    child = SimpleNamespace(parent_id=domains["parent_id"][1],
                            parent_grid_ratio=domains["parent_grid_ratio"][1])
    run = SimpleNamespace(namelist=nml, grid=lambda domain: child)
    dt = dt_by_domain(run, ("d01", "d02"), exact=True)["d02"]
    assert dt == Fraction(50, 3)
    with Dataset(path / "wrflowinp_d02") as ds:
        start = parse_auxiliary_times(ds)[0]
        sst = np.asarray(ds["SST"][:3], dtype=np.float32)
    boundary = load_checked_lower_boundary(path, nml, "d02", run_start=start, dt_s=dt,
                                           shape=sst.shape[1:], run_seconds=18 * 3600)
    np.testing.assert_array_equal(boundary.activation_steps[:3], [0, 1296, 2592])
    np.testing.assert_array_equal(boundary.sst[:3], sst)


@dataclass(frozen=True)
class Surface:
    t_skin: object
    xland: object

    def replace(self, **kw):
        from dataclasses import replace
        return replace(self, **kw)


@dataclass(frozen=True)
class Carry:
    state: Surface
    noahmp_land: object = None

    def replace(self, **kw):
        from dataclasses import replace
        return replace(self, **kw)


def boundary():
    sst = jnp.asarray([[[280., 290., 250., 350.]], [[285., 295., 249., 351.]]], jnp.float32)
    return LowerBoundary(jnp.asarray([0, 400], jnp.int32), sst,
                         jnp.zeros_like(sst), jnp.zeros_like(sst), jnp.full_like(sst, .08))


def test_aux4_before_solve_phase_and_resumed_step():
    b = boundary()
    # One-based step401 begins at21600s, while step400/output21600s uses record0.
    for own_step, expected in ((0, 280.), (400, 280.), (401, 285.), (800, 285.)):
        assert float(lower_boundary_history(b, own_step)["SST"][0, 0]) == expected


def test_wrf_open_interval_and_land_mask_without_clamping():
    carry = Carry(Surface(jnp.full((1, 4), 299.), jnp.asarray([[2., 1., 2., 2.]])))
    for step, expected in ((400, 280.), (401, 285.)):
        actual, fields = apply_lower_boundary(carry, boundary(), jnp.asarray(step))
        np.testing.assert_array_equal(actual.state.t_skin, [[expected, 299., 299., 299.]])
        # Input fields still carry 250/350 or249/351: a WRF branch, no repair.
        np.testing.assert_array_equal(fields["SST"], boundary().sst[int(step > 400)])


def test_off_is_identity_and_never_opens_aux4(tmp_path):
    marker = object()
    assert apply_lower_boundary(marker, None, 1) == (marker, None)
    assert load_lower_boundary(tmp_path / "absent", {"physics": {"sst_update": 0}}, "d03",
                               run_start=datetime(2026, 2, 28), dt_s=6, shape=(2, 3)) is None
    assert lower_boundary_history(None, 100) == {}


def test_supported_namelist_values_and_invalid_value_fail_closed():
    for value in (0, 1):
        assert classify_control("sst_update", value).status == SupportStatus.IMPLEMENTED
    assert classify_control("sst_update", 2).status == SupportStatus.RECOGNIZED_FAIL_CLOSED
