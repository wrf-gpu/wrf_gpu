"""Cross-check the setup schedule against the pristine WRF time library."""

from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path
import os
import shutil
import subprocess

import pytest

from gpuwrf.io.auxiliary_time import match_alarm_records


@pytest.fixture(scope="module")
def wrf_alarm_replay(tmp_path_factory):
    root = Path(__file__).resolve().parents[3]
    library = root / "data/wrf_pristine/WRF/external/esmf_time_f90"
    compiler = os.environ.get("WRF_PRISTINE_FC") or shutil.which("gfortran")
    if not compiler or not (library / "libesmf_time.a").is_file():
        pytest.skip("pristine WRF libesmf_time.a and matching gfortran required")
    program = tmp_path_factory.mktemp("wrf_alarm") / "replay"
    subprocess.run(
        [compiler, "-I", str(library), str(Path(__file__).with_name("replay_auxiliary_alarm.f90")),
         str(library / "libesmf_time.a"), "-o", str(program)],
        check=True, timeout=30,
    )
    return program


@pytest.mark.parametrize(
    "dt,interval,end,duration,resume_step,expected",
    [
        (54, 3600, 21600, 43200, 0,
         ((0, 0), (67, 3618), (134, 7236), (200, 10800), (267, 14418), (334, 18036), (400, 21600))),
        (54, 3600, 3600, 43200, 0, ((0, 0),)),
        (54, 10800, 21600, 43200, 0, ((0, 0), (200, 10800), (400, 21600))),
        (54, 21600, 21600, 43200, 0, ((0, 0), (400, 21600))),
        (54, 10800, 21600, 21600, 0, ((0, 0), (200, 10800))),
        (54, 10800, 21600, 21654, 99, ((200, 10800), (400, 21600))),
        (54, 10800, 21600, 21654, 200, ((200, 10800), (400, 21600))),
        (54, 60, 300, 324, 0, ((0, 0), (2, 108), (3, 162), (4, 216), (5, 270))),
        (120, 60, 300, 360, 0, ((0, 0), (1, 120), (2, 240))),
        (Fraction(50, 3), 21600, 43200, 64800, 0,
         ((0, 0), (1296, 21600), (2592, 43200))),
    ],
)
def test_pristine_alarm_table(wrf_alarm_replay, dt, interval, end, duration, resume_step, expected):
    replay = subprocess.run(
        [str(wrf_alarm_replay)],
        input=f"{dt.numerator} {dt.denominator} {interval} {end} {duration} {resume_step}\n",
        capture_output=True, text=True, check=True, timeout=10,
    )
    rings = tuple(tuple(map(int, line.split())) for line in replay.stdout.splitlines())
    assert rings == expected

    # Native GPUWRF resumes reuse the original setup table and global step;
    # WRF restores an in-flight alarm, with or without a pending current read.
    # Compare within the original cutoff window.
    start = datetime(2026, 5, 17)
    offsets = [0, *(offset for _, offset in rings if offset)]
    times = [start + timedelta(seconds=offset) for offset in offsets]
    steps, indices = match_alarm_records(
        Path("wrffdda_d01"), "auxinput10", times, run_start=start, dt_s=dt,
        interval_s=interval, run_seconds=duration, end_s=end,
    )
    assert tuple((step, offsets[i]) for step, i in zip(steps, indices) if step >= resume_step) == rings
