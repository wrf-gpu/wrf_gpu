"""Native namelist delivery against retained real three-domain inputs."""
import json
from pathlib import Path
import re
import shutil

import pytest

from gpuwrf.cli import main
from gpuwrf.io.gen2_accessor import Gen2Run
from gpuwrf.io.namelist_parser import NamelistInput


@pytest.fixture(scope="module")
def wn3(tmp_path_factory):
    from gpuwrf.assimilation.letkf.alisios_guard import GUARD, guarded_session

    case = Path("<DATA_ROOT>/server/work/src/alisios/wrf_gen/wg_20260227_18z_a1/run/run")
    if not GUARD.is_file():
        pytest.skip("ALISIOS reference guard unavailable")
    allowed = {case / "namelist.input": "20260227", case / "wrfbdy_d01": [
        "20260228", "20260301", "20260302", "20260303",
    ]}
    allowed.update({case / f"wrfinput_d{i:02d}": "20260228" for i in range(1, 4)})
    staged = tmp_path_factory.mktemp("wn3_0227")
    with guarded_session(allowed, ["20260227"], staged / "guard", purpose="WN3 0227 nested namelist regression"):
        if not all(path.is_file() for path in allowed):
            pytest.skip("retained WN3 0227 inputs unavailable")
        for path in allowed:
            shutil.copyfile(path, staged / path.name)
    return staged


def _dry_run(case, path, output):
    args = ["run", "--input-dir", str(case), "--domains-from-namelist",
            "--hours", "1", "--output-dir", str(output), "--dry-run"]
    if path is not None:
        args.extend(("--namelist", str(path)))
    return main(args)


@pytest.mark.parametrize("spacing", ["9000, 3000, 1000", "9000", "9000, 8000, 7000"])
@pytest.mark.parametrize("delivery", ["default", "explicit_inline", "external"])
def test_nested_alignment_and_grid_use_the_selected_namelist(wn3, tmp_path, capsys, spacing, delivery):
    case = tmp_path / "case"
    case.mkdir()
    for name in ("wrfinput_d01", "wrfinput_d02", "wrfinput_d03", "wrfbdy_d01"):
        (case / name).symlink_to(wn3 / name)
    inline = case / "namelist.input"
    selected = tmp_path / "selected.input" if delivery == "external" else inline
    text = (wn3 / "namelist.input").read_text()
    inline.write_text(text)
    # WN3's inline 54 s step fails a one-hour alignment check. An override of
    # 45 s yields a valid 45/15/5 s chain on the same real.exe inputs.
    text = re.sub(r"(?m)^( time_step\s*=).*", r"\1 45,", text)
    selected.write_text(re.sub(r"(?m)^( d[xy]\s*=).*", rf"\1 {spacing},", text))
    assert _dry_run(case, None if delivery == "default" else selected, tmp_path / "out") == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["effective_max_dom"] == 3
    assert plan["namelist_path"] == str(selected)
    selection = NamelistInput.read(selected) if delivery == "external" else None
    run = Gen2Run(case, namelist_input=selection)
    for domain, expected in (("d01", 9000.0), ("d02", 3000.0), ("d03", 1000.0)):
        projection = run.grid(domain).as_grid_spec().projection
        assert (projection.dx_m, projection.dy_m) == (expected, expected)


@pytest.mark.parametrize(("key", "value", "error"), [
    ("start_hour", "3, 3, 3", "conflicts with start_hour"),
    ("i_parent_start", "1, 17, 92", "I_PARENT_START=16 conflicts"),
    ("interval_seconds", "10800", "boundary Times conflict with interval_seconds"),
    ("parent_time_step_ratio", "1, 3, 2", "parent_time_step_ratio=2 must match"),
    ("time_step", "0", "root time_step must be finite and positive"),
    ("p_top_requested", "6000", "P_TOP=5000 conflicts with p_top_requested=6000"),
    ("dx", "8999", "conflicts with dx=8999"),
])
def test_external_namelist_refuses_conflicts_with_real_inputs(wn3, tmp_path, capsys, key, value, error):
    selected = tmp_path / "selected.input"
    text = (wn3 / "namelist.input").read_text()
    selected.write_text(re.sub(rf"(?m)^( {key}\s*=).*", rf"\1 {value},", text))
    assert _dry_run(wn3, selected, tmp_path / "out") == 2
    assert error in capsys.readouterr().err
