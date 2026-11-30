"""Root-only masked PSU FDDA admission and device-step contract."""

from dataclasses import replace
from datetime import datetime, timedelta
import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gpuwrf.assimilation import fdda_grid as fg
from gpuwrf.io.fdda_namelist import fdda_namelist_errors
from gpuwrf.io.wrffdda import load_grid_fdda
from gpuwrf.runtime.aot_cheap_key import canonical_digest, carry_aval_hash, static_config_hash
from test_evidence_d72b560b65_namelist_io import _write_wrffdda


START = datetime(2026, 5, 17)
FILENAME = "fdda-mask-d01.json"
SHAPE = (24, 32)


def _case(tmp_path, *, interval=180, **asset_edits):
    data = {
        "schema": "gpuwrf.fdda_mask.v1", "run_start_utc": "2026-05-17T00:00:00Z",
        "issue_utc": "2026-05-16T18:00:00Z", "available_utc": "2026-05-16T17:55:00Z",
        "source": "unit fixture", "inflow_weight": np.ones(SHAPE).tolist(),
        "zi_msl_m": np.full(SHAPE, 1100).tolist(), "taper_depth_m": 300,
        "nest_buffer_root_cells": 1,
    }
    (tmp_path / FILENAME).write_text(json.dumps(data | asset_edits))
    _write_wrffdda(tmp_path / "wrffdda_d01",
                   [START + timedelta(minutes=interval * n) for n in range(1 + 360 // interval)],
                   nz=3, ny=SHAPE[0], nx=SHAPE[1])
    return {
        "fdda": {"gpuwrf_fdda_mask_file": FILENAME, "grid_fdda": [1, 0, 0],
                 "gfdda_interval_m": interval, "gfdda_end_h": 6, "gt": 1e-4, "guv": 2e-4},
        "bdy_control": {"spec_bdy_width": 3, "spec_zone": 1, "relax_zone": 3, "specified": True},
        "domains": {"max_dom": 3, "parent_id": [1, 1, 2], "parent_grid_ratio": [1, 3, 3],
                    "i_parent_start": [1, 10, 13], "j_parent_start": [1, 8, 10],
                    "e_we": [33, 49, 10], "e_sn": [25, 43, 10]},
    }


def _read(tmp_path, namelist, domain="d01"):
    return load_grid_fdda(tmp_path, namelist, domain, run_start=START,
                         dt_s=54.0, nz=3, ny=SHAPE[0], nx=SHAPE[1], run_seconds=43200)


def test_admission_masks_root_boundary_and_descendant_edges(tmp_path):
    cfg = _case(tmp_path)
    assert not fdda_namelist_errors(cfg, ("d01", "d02", "d03"))
    inputs = _read(tmp_path, cfg)
    assert type(inputs) is fg.MaskedGridFddaInputs
    assert inputs.record_steps == (0, 200, 400)
    support, zi, inv_depth = map(np.asarray, inputs.mask)
    assert not support[:4].any() and not support[:, :4].any() and not support[-4:].any() and not support[:, -4:].any()
    assert support[13, 8] == support[13, 9] == 0  # d02 edge x=9
    assert support[10, 13] == 0                  # d03 projected southwest corner (13, 10)
    assert support[12, 19] == support[6, 5] == 1
    assert np.all(zi == 1100) and inv_depth == np.float32(1 / 300)
    assert _read(tmp_path, cfg, "d02") is _read(tmp_path, cfg, "d03") is None


@pytest.mark.parametrize("change, error", [
    ({"fgdt": 0.1}, "fgdt=0"), ({"gq": 1e-4}, "gq=gph=fgdt=0"),
    ({"gph": 1e-4}, "gq=gph=fgdt=0"), ({"grid_sfdda": 1}, "grid_sfdda=gq"),
    ({"grid_fdda": [2, 0, 0]}, "grid_fdda=1 on d01"),
    ({"grid_fdda": [1, 0, 1]}, "grid_fdda=0 on children"),
    ({"gpuwrf_fdda_mask_file": ["a", "b"]}, "single filename"),
])
def test_refuses_unsupported_masked_work(tmp_path, change, error):
    cfg = _case(tmp_path)
    cfg["fdda"].update(change)
    with pytest.raises(ValueError, match=error):
        _read(tmp_path, cfg)


@pytest.mark.parametrize("edits, error", [
    ({"available_utc": "2026-05-16T18:01:00Z"}, "chronology"),
    ({"taper_depth_m": 0}, "taper_depth_m"),
    ({"zi_msl_m": [[1000]]}, "root mass shape"),
    ({"nest_buffer_root_cells": 0}, "positive integer"),
])
def test_refuses_invalid_case_asset(tmp_path, edits, error):
    cfg = _case(tmp_path, **edits)
    with pytest.raises(ValueError, match=error):
        _read(tmp_path, cfg)


@pytest.mark.parametrize("mode", ["off", "file", "mynn"])
def test_mask_selection_shares_the_mandatory_reader(tmp_path, mode):
    cfg = _case(tmp_path, interval=60)
    if mode != "file":
        cfg["fdda"].pop("gpuwrf_fdda_mask_file")
    if mode == "mynn":
        cfg["fdda"]["gpuwrf_fdda_ne_pbl_mask"] = True
        cfg["physics"] = {"bl_pbl_physics": [5, 5, 5]}
    with pytest.raises(ValueError, match=r"Could not find matching time.*01:00:18.*step 67"):
        _read(tmp_path, cfg)

    # Aligned alarms select exact rows and skip the intervening file records.
    cfg["fdda"]["gfdda_interval_m"] = 180
    times = [START + timedelta(minutes=m) for m in (-60, 0, 60, 180, 360, 720)]
    _write_wrffdda(tmp_path / "wrffdda_d01", times, nz=3, ny=SHAPE[0], nx=SHAPE[1])
    inputs = _read(tmp_path, cfg)
    assert inputs.record_steps == (0, 200, 400)
    for name in fg.FDDA_FIELDS:
        for side, offset in (("old", 0), ("new", 1)):
            actual = np.asarray(getattr(inputs, f"{name}_{side}"))
            expected = np.broadcast_to(
                (np.array([10, 30, 40], dtype=np.float32) + offset)[:, None, None, None], actual.shape
            )
            assert actual.tobytes() == expected.tobytes()


def _step(inputs, z_at_w, previous=None):
    state = previous if previous is not None else fg.initial_fdda_carry(inputs, jnp.float32, with_history=True)
    mass_shape = inputs.t_old.shape[1:]
    return fg.fdda_driver_tendencies(
        state, inputs, jnp.zeros_like(state.u_old), jnp.zeros_like(state.v_old),
        jnp.full(mass_shape, 300, jnp.float32), jnp.zeros(mass_shape, jnp.float32),
        jnp.zeros(SHAPE, jnp.float32), jnp.zeros(SHAPE, jnp.float32), z_at_w,
        10800.0, 201, jnp.float32, p_phy=jnp.full(mass_shape, 90000, jnp.float32),
    )


def test_off_lowering_and_argument_identity_and_on_configuration_value_lifetime(tmp_path):
    cfg = _case(tmp_path)
    on = _read(tmp_path, cfg)
    cfg["fdda"]["gpuwrf_fdda_mask_file"] = ""
    explicit = _read(tmp_path, cfg)
    del cfg["fdda"]["gpuwrf_fdda_mask_file"]
    absent = _read(tmp_path, cfg)
    assert type(absent) is type(explicit) is fg.GridFddaInputs
    z = jnp.broadcast_to(jnp.array([1000, 1200, 1400, 1800], jnp.float32)[:, None, None], (4, *SHAPE))
    step = jax.jit(_step)
    hlo = lambda inputs: str(step.lower(inputs, z).compiler_ir("stablehlo"))
    empty = replace(on, mask=on.mask._replace(support=jnp.zeros_like(on.mask.support)))
    assert hlo(absent) == hlo(explicit)
    assert hlo(on) == hlo(empty) != hlo(absent)
    key = lambda inputs: carry_aval_hash(((), inputs, z), {})
    assert key(absent) == key(explicit)
    assert key(on) == key(empty) != key(absent)
    assert canonical_digest(on) != canonical_digest(empty)  # restart identity binds values

    result = step(on, z)
    np.testing.assert_array_equal(result.rthndgdten[0], 0)
    np.testing.assert_array_equal(result.rthndgdten[1, 13, 8:10], 0)
    assert result.rthndgdten[2, 13, 6] > 0
    assert result.rundgdten[2, 13, 8] == 0  # touches protected cell 8
    assert result.rundgdten[2, 13, 6] > 0
    assert result.hfx_fdda[2, 13, 8] == 0
    assert result.hfx_fdda[2, 13, 6] > 0
    for blocked in (step(empty, z), step(on, z - 1000, previous=result)):
        for rate in (*blocked.tendencies, blocked.hfx_fdda):
            np.testing.assert_array_equal(np.asarray(rate).view(np.uint32), 0)


def test_masked_aot_binds_static_fdda_options_and_alarm_steps(tmp_path):
    cfg = _case(tmp_path)
    inputs = _read(tmp_path, cfg)
    changed_gain = replace(inputs, options=replace(inputs.options, guv=3e-4))
    changed_clock = replace(inputs, record_steps=(0, 199, 400))
    changed_operand = replace(inputs, mask=inputs.mask._replace(zi_msl_m=inputs.mask.zi_msl_m + 50))
    cfg["fdda"].pop("gpuwrf_fdda_mask_file")
    off = _read(tmp_path, cfg)

    def static_key(data_assimilation):
        # OperationalNamelist places data_assimilation among its dynamic children.
        namelist = SimpleNamespace(data_assimilation=data_assimilation,
                                   tree_flatten=lambda: ((data_assimilation,), ()))
        return static_config_hash(namelist)

    assert static_key(off) == canonical_digest(())
    assert len({static_key(variant) for variant in (off, inputs, changed_gain, changed_clock)}) == 4
    assert static_key(inputs) == static_key(changed_operand)


def _ne_case(tmp_path):
    cfg = _case(tmp_path)
    cfg["fdda"].pop("gpuwrf_fdda_mask_file")
    cfg["fdda"]["gpuwrf_fdda_ne_pbl_mask"] = True
    cfg["physics"] = {"bl_pbl_physics": [5, 5, 5]}
    return cfg


def test_ne_belt_and_opt_in_admission(tmp_path):
    cfg = _ne_case(tmp_path)
    # Allow a latitude outside the two small synthetic nest protection bands.
    cfg.pop("domains")
    inp = _read(tmp_path, cfg)
    assert isinstance(inp.mask, fg.MynnFddaMask)
    np.testing.assert_array_equal(inp.mask.support[-13:-4, 12], [0, .25, .5, .75, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(inp.mask.support[8, -13:-4], [0, .25, .5, .75, 1, 1, 1, 1, 1])
    assert inp.mask.support[5, 5] == 0
    assert inp.mask.support[2, 12] == inp.mask.support[12, -1] == 0
    assert _read(tmp_path, cfg, "d02") is _read(tmp_path, cfg, "d03") is None
    cfg["fdda"]["gpuwrf_fdda_mask_file"] = FILENAME
    with pytest.raises(ValueError, match="only one"):
        _read(tmp_path, cfg)
    cfg["fdda"].pop("gpuwrf_fdda_mask_file")
    cfg["physics"]["bl_pbl_physics"] = [1, 5, 5]
    with pytest.raises(ValueError, match="MYNN"):
        _read(tmp_path, cfg)


def test_ne_mask_uses_post_mynn_pblh_at_rk_source_seam(tmp_path, monkeypatch):
    from gpuwrf.coupling import fdda_rk
    monkeypatch.setattr(fdda_rk, "_real_glue", lambda: True)
    cfg = _ne_case(tmp_path)
    cfg.pop("domains")
    inp = _read(tmp_path, cfg)
    carry = fg.initial_fdda_carry(inp, jnp.float32, with_history=True)
    q = jnp.zeros_like(carry.q_old)
    ht = jnp.full(SHAPE, 200, jnp.float32)
    low = jnp.full(SHAPE, 700, jnp.float32)
    high = jnp.full(SHAPE, 1200, jnp.float32)
    state = SimpleNamespace(
        theta=jnp.full_like(q, 300), qv=q, u=jnp.zeros_like(carry.u_old), v=jnp.zeros_like(carry.v_old),
        pblh=low, mu_perturbation=jnp.zeros_like(ht), p_perturbation=q,
        ph_perturbation=jnp.zeros((4, *SHAPE), jnp.float32),
    )
    # k=1 spans 1100–1150 m AGL, between the old and new caps.
    heights = jnp.array([1200, 1300, 1350, 2600], jnp.float32)
    base = SimpleNamespace(phb=jnp.broadcast_to(heights[:, None, None] * np.float32(9.81), (4, *SHAPE)),
                           pb=jnp.full_like(q, 90000), mub=jnp.full_like(ht, 90000))
    metrics = SimpleNamespace(precision="fp32", c1h=jnp.ones(3, jnp.float32), c2h=jnp.zeros(3, jnp.float32))
    nml = SimpleNamespace(data_assimilation=inp, metrics=metrics, dt_s=54.,
                          grid=SimpleNamespace(terrain_height=ht))
    def sources(entry_pblh, current_pblh):
        entry = SimpleNamespace(**(vars(state) | {"pblh": entry_pblh}))
        return fdda_rk.fdda_step_sources(carry, entry, current_pblh, base, nml, 10800.,
                                         specified_or_nested=True, periodic_x=False)[1]

    # The same entry frame would nudge inside a boundary layer that just rose.
    rising = sources(low, high)
    for rate in rising:
        np.testing.assert_array_equal(np.asarray(rate).view(np.uint32), 0)
    # If the layer fell, use the new eligible volume. The one tall neighbor
    # still protects every wind face that touches it.
    falling = sources(high, low.at[16, 6].set(1200))
    u, v, theta, qv = map(np.asarray, falling)
    np.testing.assert_array_equal(theta[0], 0)  # lower interface is exactly at the cap
    assert theta[1, 16, 5] > 0 and theta[1, 16, 6] == 0
    assert u[1, 16, 6] == 0 and v[1, 17, 6] == 0
    assert u[1, 16, 5] > 0 and v[1, 17, 5] > 0
    np.testing.assert_array_equal(qv.view(np.uint32), 0)
