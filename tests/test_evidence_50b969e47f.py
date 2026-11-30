"""evidence-433e1dd668 locks (EVIDENCE-433E1DD668-03..08): refuse namelists the port would run differently from WRF.

One mutant per rule (key set or omitted -> expected refusal) and the pinned production
namelists (live Nightly 20261127_18z, K1-R4 20261125_18z, WN3 0227, PROD 20260725,
shipped Swiss example) admitted without a message. The lock module must stay outside the
AOT trace closure so it cannot change a program or a key.
"""
import ast
from pathlib import Path

import pytest

from gpuwrf.io.namelist_check import _coerce_config
from gpuwrf.io.namelist_locks import namelist_lock_refusals, require_namelist_locks
from gpuwrf.io.namelist_parser import parse_namelist

REPO = Path(__file__).resolve().parents[1]
FIX = REPO / "tests" / "fixtures" / "evidence_50b969e47f"
PRODUCTION = {
    "live_20261127_18z": FIX / "live_20261127_18z.namelist.input",
    "k1r4_20261125_18z": FIX / "k1r4_20261125_18z.namelist.input",
    "wn3_20260227_18z": FIX / "wn3_20260227_18z.namelist.input",
    "prod_20260725": FIX / "prod_20260725.namelist.input",
    "swiss_example": REPO / "examples" / "switzerland_d01" / "namelist.input",
}


def _domains(nml):
    max_dom = nml["domains"]["max_dom"]
    max_dom = max_dom[0] if isinstance(max_dom, (list, tuple)) else max_dom
    return tuple(f"d{i:02d}" for i in range(1, int(max_dom) + 1))


def _live():
    return parse_namelist(PRODUCTION["live_20261127_18z"])


def _wn3():
    return parse_namelist(PRODUCTION["wn3_20260227_18z"])


def _refused(nml, needle, **kw):
    errors = namelist_lock_refusals(nml, _domains(nml), **kw)
    assert any(needle in e for e in errors), errors
    with pytest.raises(ValueError, match="evidence-433e1dd668 locks"):
        require_namelist_locks(nml, _domains(nml), **kw)


@pytest.mark.parametrize("name", sorted(PRODUCTION))
def test_production_namelists_admitted_both_parser_forms(name):
    nml = parse_namelist(PRODUCTION[name])
    assert namelist_lock_refusals(nml, _domains(nml)) == []
    # CLI form (one-item lists for scalars) must give the same answer.
    cli_form = _coerce_config(PRODUCTION[name])
    assert namelist_lock_refusals(cli_form, _domains(nml)) == []


# EVIDENCE-433E1DD668-03 ------------------------------------------------------------------
def test_omitted_feedback_refused_when_nested():
    nml = _live()
    del nml["domains"]["feedback"]
    _refused(nml, "feedback is omitted")


def test_omitted_feedback_admitted_with_explicit_run_choice_or_single_domain():
    nml = _live()
    del nml["domains"]["feedback"]
    assert namelist_lock_refusals(nml, _domains(nml), feedback=False) == []
    assert namelist_lock_refusals(nml, ("d01",)) == []


# EVIDENCE-433E1DD668-04 ------------------------------------------------------------------
@pytest.mark.parametrize("key", ["diff_opt", "km_opt"])
def test_omitted_diffusion_selector_refused_like_wrf(key):
    nml = _live()
    del nml["dynamics"][key]
    _refused(nml, f"&dynamics {key} is omitted")


@pytest.mark.parametrize("key", ["diff_opt", "km_opt"])
@pytest.mark.parametrize("assignment,parsed", [
    (",", None),
    ("1*, 4, 4,", [None, 4, 4]),
    ("-1,", -1),
])
def test_unset_diffusion_root_refused_like_wrf(tmp_path, key, assignment, parsed):
    path = tmp_path / "namelist.input"
    path.write_text(f"&dynamics\n {key} = {assignment}\n/\n")
    dynamics = parse_namelist(path)["dynamics"]
    assert dynamics[key] == parsed
    nml = _wn3()
    nml["dynamics"][key] = dynamics[key]
    _refused(nml, f"&dynamics {key} is omitted or unset for d01")
    if not isinstance(parsed, list):
        nml["dynamics"][key] = [parsed]
        _refused(nml, f"&dynamics {key} is omitted or unset for d01")


@pytest.mark.parametrize("key,root", [("diff_opt", 1), ("km_opt", 4)])
def test_null_diffusion_child_inherits_d01_in_wrf(tmp_path, key, root):
    path = tmp_path / "namelist.input"
    path.write_text(f"&dynamics\n {key} = {root}, , {root},\n/\n")
    given = parse_namelist(path)["dynamics"][key]
    assert given == [root, None, root]
    nml = _wn3()
    nml["dynamics"][key] = given
    _refused(nml, f"&dynamics {key} is unset for d02: WRF inherits the d01 value {root}")
    # A d01 value of zero agrees with the port's default for an unset child,
    # including when that final null slot also supplies the port's short-list fill.
    nml["dynamics"][key] = [0, None]
    assert namelist_lock_refusals(nml, _domains(nml)) == []


def test_short_diffusion_list_refused_when_wrf_fill_differs():
    nml = _wn3()
    nml["dynamics"]["km_opt"] = [4, 2]           # WRF d03 = 4 (d01 fill), port would repeat 2
    _refused(nml, "&dynamics km_opt lists 2 value(s) for 3 domains")
    nml["dynamics"]["km_opt"] = [4]              # WRF fill and port repeat agree
    assert namelist_lock_refusals(nml, _domains(nml)) == []


def test_cli_dry_run_refuses_null_diffusion_child(tmp_path, capsys):
    from gpuwrf.cli import main

    source = PRODUCTION["wn3_20260227_18z"].read_text()
    text = source.replace("km_opt                              = 4, 4, 4,",
                          "km_opt                              = 4, , 4,")
    path = tmp_path / "namelist.input"
    path.write_text(text)
    assert parse_namelist(path)["dynamics"]["km_opt"] == [4, None, 4]
    assert main(["run", "--input-dir", str(tmp_path), "--output-dir", str(tmp_path / "out"),
                 "--domains-from-namelist", "--hours", "3", "--dry-run"]) == 2
    err = capsys.readouterr().err
    assert "evidence-433e1dd668 locks" in err and "km_opt is unset for d02: WRF inherits the d01 value 4" in err


def test_omitted_interval_seconds_refused():
    nml = _live()
    del nml["time_control"]["interval_seconds"]
    _refused(nml, "interval_seconds is omitted")


def test_omitted_num_soil_layers_admitted_like_wrf():
    # WRF check_a_mundo.F:3566-3594 sets num_soil_layers from sf_surface_physics (Noah-MP 4).
    nml = _live()
    del nml["physics"]["num_soil_layers"]
    assert namelist_lock_refusals(nml, _domains(nml)) == []


# EVIDENCE-433E1DD668-05/06/07 ------------------------------------------------------------
@pytest.mark.parametrize("group,key,bad,good", [
    ("domains", "interp_method_type", 3, 2),
    ("bdy_control", "spec_exp", 0.33, 0.0),
    ("bdy_control", "spec_bdy_width", 6, 5),
    ("domains", "use_adaptive_time_step", True, False),
])
def test_unbound_explicit_keys_refused(group, key, bad, good):
    nml = _live()
    nml[group][key] = bad
    _refused(nml, f"&{group} {key}=")
    nml[group][key] = good
    assert namelist_lock_refusals(nml, _domains(nml)) == []


def test_adaptive_time_step_text_logical_refused():
    nml = _live()
    nml["domains"]["use_adaptive_time_step"] = ".true."
    _refused(nml, "use_adaptive_time_step")


# EVIDENCE-433E1DD668-08 ------------------------------------------------------------------
def test_hypsometric_opt_group_and_value():
    nml = _live()
    nml["dynamics"]["hypsometric_opt"] = 2
    _refused(nml, "&dynamics hypsometric_opt")
    nml = _live()
    nml["domains"]["hypsometric_opt"] = 1
    _refused(nml, "&domains hypsometric_opt=1")
    nml["domains"]["hypsometric_opt"] = 2
    assert namelist_lock_refusals(nml, _domains(nml)) == []


# Wiring and key invariance ----------------------------------------------------
def _calls(path, name):
    tree = ast.parse(path.read_text())
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call)
            and getattr(n.func, "id", getattr(n.func, "attr", None)) == name]


def test_cli_and_nested_loader_call_the_lock():
    src = REPO / "src" / "gpuwrf"
    assert _calls(src / "cli.py", "require_namelist_locks")
    assert _calls(src / "integration" / "nested_pipeline.py", "require_namelist_locks")


def test_nested_loader_refuses_before_any_case_read(tmp_path):
    from gpuwrf.integration.nested_pipeline import NestedPipelineConfig, _load_domains

    text = PRODUCTION["wn3_20260227_18z"].read_text().replace(" feedback                            = 0,\n", "")
    assert "feedback" not in text
    (tmp_path / "namelist.input").write_text(text)
    config = NestedPipelineConfig(input_dir=tmp_path, output_dir=tmp_path / "o", proof_dir=tmp_path / "p",
                                  hours=1, max_dom=3)
    with pytest.raises(ValueError, match="feedback is omitted"):
        _load_domains(config, ("d01", "d02", "d03"))


def test_lock_module_outside_aot_trace_closure():
    from gpuwrf.runtime import aot_cheap_key as key

    root = key._gpuwrf_package_root()
    files = {p.relative_to(root).as_posix() for p in key._trace_reachable_source_files(root)}
    assert "io/namelist_locks.py" not in files
    assert "io/namelist_binding.py" in files  # sanity: the closure is the real one
