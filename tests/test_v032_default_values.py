"""Independent literal contract for the reviewed v0.3.2 dynamics-core selection (P2 nested layout pin)."""
import os
import pytest
from gpuwrf import _fast_defaults as defaults

EXPECTED = {
    # v0.3.2 registered GPUWRF_LAYOUT_PIN=1 (P2 nested-only row-major layout pins, a7d27236c).
    # v0.3.3 final source (6e38cbf17) extended the pin to the root step and set the mode to
    # 'ac_carry_cols_cum' (root-pin / evidence-68d1209290: pinned root programs keep the land/surface family
    # clean vs >500-instr surface fusions). Pin tracks the CURRENT registered selection.
    'GPUWRF_LAYOUT_PIN': 'ac_carry_cols_cum',
}


@pytest.fixture(autouse=True)
def _restore_release_default_environment():
    # apply_fast_path_defaults writes every unset release key, beyond EXPECTED.
    # Preserve the caller's full flag set and status for the following tests.
    keys = tuple(defaults.FAST_PATH_DEFAULTS) + ('GPUWRF_FAST_DEFAULTS',)
    before = {key: os.environ.get(key) for key in keys}
    status = dict(defaults.FAST_DEFAULTS_STATUS)
    try:
        yield
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        defaults.FAST_DEFAULTS_STATUS.clear()
        defaults.FAST_DEFAULTS_STATUS.update(status)


def test_v032_default_values_are_the_registered_selections():
    assert {key: defaults.FAST_PATH_DEFAULTS.get(key) for key in EXPECTED} == EXPECTED


@pytest.mark.parametrize('override', list(EXPECTED))
def test_v032_defaults_keep_each_explicit_optout(monkeypatch, override):
    for key in EXPECTED:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('GPUWRF_FAST_DEFAULTS', '1')
    monkeypatch.setenv(override, '0')
    defaults.apply_fast_path_defaults()
    expected = dict(EXPECTED, **{override: '0'})
    assert {key: os.environ.get(key) for key in EXPECTED} == expected


def test_v032_master_optout_leaves_new_selections_unset(monkeypatch):
    for key in EXPECTED:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('GPUWRF_FAST_DEFAULTS', '0')
    defaults.apply_fast_path_defaults()
    assert all(key not in os.environ for key in EXPECTED)
