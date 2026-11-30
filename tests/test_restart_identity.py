"""Native restart identities must survive the manifest/journal JSON boundary."""
from dataclasses import replace
from datetime import datetime, timezone
import json
from types import SimpleNamespace

import pytest

from gpuwrf.contracts.grid import GridSpec
from gpuwrf.integration.nested_pipeline import NestedPipelineConfig
from gpuwrf.io.namelist_parser import NamelistInput
from gpuwrf.io.noahmp_options import NoahMPOptions
from gpuwrf.runtime.operational_mode import OperationalNamelist
from gpuwrf.runtime.restart_store import HistoryJournal, RestartStore, nested_identity


@pytest.fixture
def identity_case(tmp_path):
    grid = GridSpec.canary_3km_template()
    namelist = OperationalNamelist(grid=grid, tendencies=None, metrics=grid.metrics, dt_s=18.)
    config = NestedPipelineConfig(tmp_path, tmp_path / 'out', tmp_path / 'proof', hours=1, max_dom=1)
    start = datetime(2024, 6, 1, 12, tzinfo=timezone.utc)
    return config, namelist, start


@pytest.mark.parametrize('options', [
    None,
    NoahMPOptions(opt_irr=2, opt_irrm=3),
    NoahMPOptions(opt_alb=1, bats=(0.4, 0.9, 0.8, 0.2, 0.3, 0.4, 0.5)),
])
def test_native_identity_is_json_canonical(identity_case, options):
    config, namelist, start = identity_case
    namelist = replace(namelist, noahmp_options=options)
    identity = nested_identity(config, {'d01': SimpleNamespace(namelist=namelist)}, start)
    assert identity == json.loads(json.dumps(identity, allow_nan=False))
    assert identity['noahmp_irrigation_config']['d01'] == (
        [0, 0] if options is None else [options.opt_irr, options.opt_irrm])
    if options is not None and options.bats is not None:
        assert identity['noahmp_options_config']['d01']['bats'] == list(options.bats)


def test_native_journal_reopens_with_fresh_identity_and_refuses_changes(identity_case, tmp_path):
    config, namelist, start = identity_case
    bundles = {'d01': SimpleNamespace(namelist=namelist)}
    original = nested_identity(config, bundles, start)
    store = RestartStore(tmp_path / 'store', 10**7, 2, 0)
    store.root.mkdir()
    journal = HistoryJournal(store, original)
    fresh = nested_identity(config, bundles, start)
    HistoryJournal(store, fresh, journal.stream)
    for field in ('source_sha256', 'inputs', 'namelists', 'noahmp_irrigation_config'):
        changed = dict(fresh, **{field: {'changed': True}})
        with pytest.raises(ValueError, match='identity'):
            HistoryJournal(store, changed, journal.stream)


@pytest.mark.parametrize("selection", ["external", "same_directory", "same_directory_alias"])
def test_restart_binds_effective_namelist_bytes_and_history_policy(identity_case, tmp_path, selection):
    config, namelist, start = identity_case
    bundles = {"d01": SimpleNamespace(namelist=namelist)}
    inline = tmp_path / "namelist.input"
    inline.write_text("&time_control\n history_interval=45,\n/\n")
    selected_path = tmp_path / ("external.input" if selection == "external" else "namelist.variant")
    target = selected_path
    if selection == "same_directory_alias":
        target = tmp_path / "namelist.target"
        selected_path.symlink_to(target)
        (tmp_path / "namelist.alias").symlink_to(target)
    target.write_bytes(inline.read_bytes())
    baseline = nested_identity(config, bundles, start)
    selected = NamelistInput.read(selected_path)
    override = replace(config, namelist_input=selected)
    assert baseline["inputs"] == {"namelist.input": selected.sha256}
    override_identity = nested_identity(override, bundles, start)
    assert override_identity == baseline
    store = RestartStore(tmp_path / "store", 10**7, 2, 0)
    store.root.mkdir()
    journal = HistoryJournal(store, baseline)
    HistoryJournal(store, override_identity, journal.stream)

    inline.write_text("&time_control\n history_interval=60,\n/\n")
    target.write_text("&time_control\n history_interval=15,\n/\n")
    # Identity authenticates the admitted bytes even after either path changes.
    assert nested_identity(override, bundles, start) == baseline
    if selection == "same_directory_alias":
        replacement = tmp_path / "replacement.input"
        replacement.write_bytes(target.read_bytes())
        selected_path.unlink()
        selected_path.symlink_to(replacement)
        assert nested_identity(override, bundles, start) == baseline
    changed = nested_identity(replace(config, namelist_input=NamelistInput.read(selected_path)), bundles, start)
    assert changed["inputs"]["namelist.input"] != baseline["inputs"]["namelist.input"]
    assert changed["output_policy"]["history"]["interval_minutes"] == {"d01": 15.0}
    with pytest.raises(ValueError, match="identity"):
        HistoryJournal(store, changed, journal.stream)
