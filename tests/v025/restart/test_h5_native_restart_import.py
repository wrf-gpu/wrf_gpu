"""Field-wise CPU audit on the original H5 0604 WRF restart.

The manifest records every native variable. The projected fields are the
independent H5 NumPy reference for the importer contract, including RK aliases.
Run with GPUWRF_FAST_DEFAULTS=1 and the retained H5 seed case.
"""
from dataclasses import replace
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path

import jax
from jax.experimental import pallas as pl
from netCDF4 import Dataset
import numpy as np
import pytest

from gpuwrf.assimilation.letkf.alisios_guard import guarded_session
from gpuwrf.backends import pallas
from gpuwrf.contracts import state as state_contract
from gpuwrf.integration.nested_pipeline import NestedPipelineConfig
from gpuwrf.runtime.operational_mode import _refresh_rrtmg_driver
from gpuwrf.runtime.restart_store import RestartStore
from gpuwrf.validation import wrf_restart_hydration as hydration


MANIFEST = Path(__file__).with_name('fixtures') / 'h5_native_restart_fields.json'
DEFAULT_CASE = '<DATA_ROOT>/wrf_gpu2/scratch/evidence-20600ac103/h5-0604-pdf0/seed'
GROUPS = {
    'state': 'state', 'base': 'base_state', 'land': 'noahmp_land',
    'rad': 'radiation_diagnostics', 'history': 'history_diagnostics',
    'precip': 'noahmp_precipitation',
}
TUPLE_FIELDS = {
    'cumulus_carry': ('W0AVG', 'NCA'),
    'cumulus_tendencies': ('RTHCUTEN', 'RQVCUTEN', 'RQCCUTEN', 'RQRCUTEN', 'RQICUTEN', 'RQSCUTEN', 'PRATEC'),
    'noahmp_rad': ('SWNORM', 'GLW', 'COSZEN'),
}
RK_ALIASES = {'carry.' + name for name in ('u_save', 'v_save', 'w_save', 't_save', 'ph_save', 'mu_save', 'muts')}


@pytest.fixture(scope='module')
def native_h5(tmp_path_factory):
    """Use the real RC-style root initialization with CPU placement."""
    if os.environ.get('GPUWRF_DYN_RK_FP32') != '1':
        pytest.skip('requires native release carries; set GPUWRF_FAST_DEFAULTS=1')
    data = json.loads(MANIFEST.read_text())
    case = Path(os.environ.get('GPUWRF_H5_RESTART_DIR', DEFAULT_CASE))
    source = case / data['source_file']
    if not source.is_file():
        pytest.skip('requires the original 0604 H5 CPU-WRF savepoint')
    with source.open('rb') as stream:
        assert file_digest(stream, 'sha256').hexdigest() == data['source_sha256']
    assert jax.default_backend() == 'cpu'
    restart = hydration.read_wrfrst(source, mynn_subgrid=True)
    work = tmp_path_factory.mktemp('native_h5')
    config = NestedPipelineConfig(input_dir=case, output_dir=work/'outputs',
        proof_dir=work/'proof', hours=3, max_dom=1, feedback=False, emit_initial_history=False)
    initial_inputs = {case / name: '20260605'
                      for name in ('wrfinput_d01', 'wrfbdy_d01', 'wrflowinp_d01')}
    original_pallas = pl.pallas_call

    def interpret(*args, **kwargs):
        kwargs['interpret'] = True
        kwargs.pop('compiler_params', None)
        return original_pallas(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patches, guarded_session(
            initial_inputs, ['20260604'], work/'guard', purpose='H5 original restart import'):
        patches.setattr(state_contract, '_gpu_device', lambda: jax.devices('cpu')[0])
        patches.setattr(pallas, 'cuda_native', lambda: False)
        patches.setattr(pl, 'pallas_call', interpret)
        _, bundles, _, _, _, templates = hydration.load_restart_templates(config, {'d01': restart})
    template, namelist = templates['d01'], bundles['d01'].namelist
    assert template.o3rad is None
    assert namelist.bl_mynn_cloudpdf == 0
    return data, restart, template, namelist


def field_signature(value):
    array = np.asarray(value)
    return [str(array.dtype), list(array.shape), sha256(array.tobytes()).hexdigest()]


def projected_value(carry, label):
    group, name = label.split('.', 1)
    if group in TUPLE_FIELDS:
        return getattr(carry, group)[TUPLE_FIELDS[group].index(name)]
    if group in ('land_history', 'energy_accumulators'):
        return getattr(carry, group)[name]
    if group == 'carry':
        return getattr(carry, name)
    return getattr(getattr(carry, GROUPS[group]), name)


def test_full_import_matches_every_native_h5_field(native_h5, tmp_path):
    data, restart, template, namelist = native_h5
    with Dataset(restart.path) as raw:
        raw.set_auto_maskandscale(False)
        assert {name: str(raw.getncattr(name)) for name in data['native_attributes']} == data['native_attributes']
        assert set(raw.variables) == set(data['native_fields'])
        assert set(restart.values) == set(data['reader_fields'])
        for name, expected in data['native_fields'].items():
            var = raw[name]
            assert field_signature(var[...]) == expected, name
            if name in restart.values:
                source = var[0] if var.dimensions and var.dimensions[0] == 'Time' else var[...]
                assert field_signature(restart.values[name]) == field_signature(source), name

    carry, phase, receipt = hydration.hydrate_wrfrst(template, restart, namelist, mynn_subgrid=True)
    assert restart.own_steps == receipt['own_steps'] == 200 and restart.dt_s == 54
    assert phase.radiation_cadence_steps == 33 and phase.cumulus_cadence_steps == 6
    assert restart.stamp.isoformat() == receipt['stamp'] == '2026-06-05T03:00:00+00:00'
    assert restart.epoch.isoformat() == receipt['epoch'] == '2026-06-05T00:00:00+00:00'
    assert len(data['native_fields']) == 801 and len(data['reader_fields']) == 197
    assert len(data['projected_fields']) == 205
    assert np.count_nonzero(carry.o3rad) == 44 * 70 * 120
    for label, expected in data['projected_fields'].items():
        assert field_signature(projected_value(carry, label)) == expected, label

    tuple_labels = {
        'kf.' + name: group + '.' + name
        for group in ('cumulus_carry', 'cumulus_tendencies') for name in TUPLE_FIELDS[group]
    }
    declared = {tuple_labels.get(row['leaf'], row['leaf']) for row in receipt['leaves']
                if row['policy'] == 'copied_or_declared_unit_conversion'}
    assert declared | RK_ALIASES == data['projected_fields'].keys()

    # The existing RRTMG held period retains the imported array. Verify the
    # ordinary checkpoint can carry it along with every other runtime leaf.
    held = _refresh_rrtmg_driver(carry, phase, 10800., False, None)
    assert held.o3rad is carry.o3rad
    store = RestartStore(tmp_path/'store', 512*1024**2, 1, 0)
    generation, _ = store.save({'d01': carry}, {'d01': 200}, {'d01': 54.}, {})
    snapshot, _ = store.read(generation)
    assert snapshot['own_steps'] == {'d01': 200}
    restored = snapshot['carries']['d01']
    assert jax.tree.structure(restored) == jax.tree.structure(carry)
    for a, b in zip(jax.tree.leaves(carry), jax.tree.leaves(restored), strict=True):
        assert field_signature(a) == field_signature(b)


def test_missing_ozone_holder_fix_is_opt_in(native_h5):
    _, restart, template, namelist = native_h5
    carry, _, receipt = hydration.hydrate_wrfrst(
        template, restart, namelist, require_ozone=False, mynn_subgrid=True)
    assert carry.o3rad is None
    assert all(row['leaf'] != 'carry.o3rad' for row in receipt['leaves'])

    # The legacy contract has no opt-in PDF-0 leaves. Use its template shape
    # to reach and verify the original missing-holder refusal.
    legacy = template.replace(state=template.state.replace(_cast=False, tsq=None, cov=None))
    with pytest.raises(ValueError, match='RC must provide a seeded held o3rad leaf'):
        hydration.hydrate_wrfrst(legacy, restart, replace(namelist, bl_mynn_cloudpdf=2))

    child = replace(namelist, boundary_config=replace(namelist.boundary_config, force_geopotential=False))
    with pytest.raises(ValueError, match='RC must provide a seeded held o3rad leaf'):
        hydration.hydrate_wrfrst(template, restart, child, mynn_subgrid=True)


@pytest.mark.parametrize(('defect', 'error'), [
    ('missing', 'missing active restart field: O3RAD'),
    ('shape', 'restart shape differs for carry.o3rad'),
    ('units', 'O3RAD Registry units label must be ppmv'),
])
def test_ozone_import_refuses_invalid_original_fields(native_h5, defect, error):
    _, restart, template, namelist = native_h5
    values, units = dict(restart.values), dict(restart.units)
    if defect == 'missing':
        del values['O3RAD']
    elif defect == 'shape':
        values['O3RAD'] = values['O3RAD'][:-1]
    else:
        units['O3RAD'] = 'unexpected'
    damaged = replace(restart, values=values, units=units)
    with pytest.raises(ValueError, match=error):
        hydration.hydrate_wrfrst(template, damaged, namelist, mynn_subgrid=True)
