"""GPUWRF_THOMPSON_NO_MICRO_EXIT: WRF's `if (no_micro) return` as control flow of the full-column kernel.

CPU, Pallas interpreter, literal XLA (algsimp off, as in test_full_column_exits.py: the Triton lowering
evaluates the jaxpr literally). Three kinds of evidence, kept apart:
  * pristine WRF: the mp_gt_driver fixture raw_qv_columns.npz (13 no_micro columns incl. negative and
    sub-floor vapor and the driver's returned-negative repair) must hold with the exit ON;
  * regression (GPU port vs GPU port, not fidelity): every leaf of ON equals OFF in bytes on the pristine
    fixture, the exit fixture and constructed columns around each predicate term;
  * deletion sensitivity: dropping any one predicate term changes at least one leaf.
"""
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gpuwrf.kernels import phys_thompson_full as full
from gpuwrf.physics import thompson_column as tc

FIXTURES = Path(__file__).with_name("fixtures")
FLAGS = dict(
    GPUWRF_THOMPSON_FP32="0", GPUWRF_THOMPSON_NATIVE_REAL="1",
    GPUWRF_THOMPSON_COLUMN_SED="1", GPUWRF_THOMPSON_SED_FP32="1",
    GPUWRF_THOMPSON_COLUMN_LAYOUT="1", GPUWRF_THOMPSON_FULL_COLUMN="1",
    GPUWRF_THOMPSON_FULL_COLUMN_EARLY_EXIT="1", GPUWRF_THOMPSON_SED_PREP_FUSED="0",
    GPUWRF_THOMPSON_IMPLICIT_SED="0", GPUWRF_THOMPSON_MIXED_PHASE_WRF="1",
    GPUWRF_THOMPSON_WRF_CONSTANTS="1",
)
LITERAL_XLA = "--xla_disable_hlo_passes=algsimp"
SLOTS = tc.ThompsonColumnState.__slots__
PRECIP = ("cloudw", "graupel", "ice", "rain", "snow")          # jax.tree.leaves order of the precip dict
TERMS = ("qc", "qr", "qi", "qs", "qg", "ssati", "inadmissible")
R1 = np.float32(1.0e-12)


def _density(p, T, qv):
    return (np.float32(0.622) * p / (np.float32(tc.R_D) * T * (qv + np.float32(0.622)))).astype(np.float32)


def _pristine():
    z = dict(np.load(FIXTURES / "raw_qv_columns.npz"))
    f = lambda name: z["in_" + name].astype(np.float32)
    T, p, qv = f("th") * f("pii"), f("p"), f("qv")
    zero = np.zeros_like(qv)
    rho = _density(p, T, qv)
    return dict(qv=qv, qc=f("qc"), qr=f("qr"), qi=f("qi"), qs=f("qs"), qg=f("qg"), Ni=f("ni"), Nr=f("nr"),
                Ns=zero, Ng=zero, T=T, p=p, rho=rho, dz=f("dz8w"), w=f("w")), z


def _constructed():
    """Columns around every term of the predicate; `expect` is 1 where WRF's no_micro (and the exit) holds,
    0 where it does not and -1 where one REAL rounding of the saturation polynomial decides."""
    base, z = _pristine()
    profile = list(z["names"]).index("primary_raw")               # 292 K at the surface, 206 K at the top
    column = {k: v[profile].copy() for k, v in base.items()}
    for key in ("qc", "qr", "qi", "qs", "qg", "Ni", "Nr", "Ns", "Ng", "w"):
        column[key][:] = 0.0
    p_, t_ = jnp.asarray(column["p"]), jnp.asarray(column["T"])
    qsat = np.where(column["T"] <= tc.T_0, np.asarray(tc.saturation_mixing_ratio_ice(p_, t_)),
                    np.asarray(tc.saturation_mixing_ratio_liquid(p_, t_)))
    column["qv"] = (np.float32(0.3) * qsat).astype(np.float32)   # 30 % of saturation at every level
    column["rho"] = _density(column["p"], column["T"], column["qv"])
    warm = int(np.flatnonzero(column["T"] > 278.0)[-1])            # highest clearly warm level
    cold = int(np.flatnonzero(column["T"] < 245.0)[0])             # lowest level below 253.15 K
    assert warm < cold
    rows, names, expect = [], [], []

    def add(name, no_micro, **changes):
        c = {k: v.copy() for k, v in column.items()}
        for key, (level, value) in changes.items():
            c[key][level] = value
        rows.append(c); names.append(name); expect.append(int(no_micro))

    add("dry", True)
    # One term each, with an amount the retained body visibly processes (the mutants need these).
    add("cloud_warm", False, qc=(warm, 1.0e-5))
    add("rain_warm", False, qr=(warm, 1.0e-4), Nr=(warm, 1.0e3))
    add("ice_cold", False, qi=(cold, 1.0e-5), Ni=(cold, 1.0e5))
    add("snow_cold", False, qs=(cold, 1.0e-4))
    add("graupel_cold", False, qg=(cold, 1.0e-4))
    add("vapor_supersaturated_warm", False, qv=(warm, 0.05))
    add("vapor_supersaturated_cold", False, qv=(cold, 5.0e-3))
    add("inadmissible_hot_level", False, T=(20, 420.0), qc=(20, 5.0e-13), Nr=(20, 7.0))
    add("inadmissible_low_pressure", False, p=(43, 900.0), qi=(43, 4.0e-13), Ni=(43, 3.0))
    # Threshold and position: exactly R1 is not a hydrometeor; one ulp above is; bottom and top levels.
    up = np.nextafter(R1, np.float32(1.0))
    for key in ("qc", "qr", "qi", "qs", "qg"):
        add(f"{key}_at_R1_top", True, **{key: (43, R1)})
        add(f"{key}_above_R1_top", False, **{key: (43, up)})
        add(f"{key}_above_R1_bottom", False, **{key: (0, up)})
    # What WRF zeroes on a skipped column, and what it leaves alone.
    add("sub_R1_species_and_numbers", True, qc=(3, 9.0e-13), qr=(4, 5.0e-13), qi=(30, 9.9e-13),
        qs=(31, 1.0e-13), qg=(32, 2.0e-13), Ni=(30, 4.0e4), Nr=(4, 55.0))
    add("orphan_numbers", True, Ni=(25, 1.0e6), Nr=(2, 1.0e4), Ng=(10, 5.0e3), Ns=(11, 2.0e3))
    add("negative_species", True, qc=(5, -3.0e-7), qr=(6, -1.0e-9), qi=(28, -2.0e-8), qs=(29, -1.0e-6),
        qg=(33, -4.0e-7), Ni=(28, -10.0), Nr=(6, -5.0), Ns=(12, -9.0), Ng=(13, -2.0))
    add("signed_zero", True, qc=(7, -0.0), qr=(7, -0.0), qi=(7, -0.0), qs=(7, -0.0), qg=(7, -0.0),
        Ni=(7, -0.0), Nr=(7, -0.0), Ns=(7, -0.0), Ng=(7, -0.0), w=(7, -0.0))
    add("vertical_motion", True, w=(15, 3.5))
    # At saturation: ssati == 0 keeps no_micro, the first REAL above clears it (:1988-1990). The saturation
    # value comes from an eager evaluation, so these rows carry no expectation; ON must still equal OFF.
    for label, level, saturation in (("ice", cold, tc.saturation_mixing_ratio_ice),
                                     ("liquid", warm, tc.saturation_mixing_ratio_liquid)):
        qsat = np.float32(saturation(jnp.float32(column["p"][level]), jnp.float32(column["T"][level])))
        for step, value in (("below", np.nextafter(qsat, np.float32(0.0))), ("at", qsat),
                            ("above", np.nextafter(qsat, np.float32(1.0)))):
            add(f"saturation_{label}_{step}", -1, qv=(level, value))
    out = {k: np.stack([r[k] for r in rows]) for k in SLOTS}
    return out, names, np.asarray(expect)


def _mixed_phase(stride=12):
    """Real mixed-phase WRF columns (inputs only): active columns that must stay on the retained body."""
    z = np.load(FIXTURES / "mixed_phase_columns.npz")
    f = lambda name: z["in_" + name][::stride].astype(np.float32)
    T, p, qv = f("th") * f("pii"), f("p"), f("qv")
    zero = np.zeros_like(qv)
    return dict(qv=qv, qc=f("qc"), qr=f("qr"), qi=f("qi"), qs=f("qs"), qg=f("qg"), Ni=f("ni"), Nr=f("nr"),
                Ns=zero, Ng=zero, T=T, p=p, rho=_density(p, T, qv), dz=f("dz8w"), w=f("w"))


def _batch():
    pristine, z = _pristine()
    exits = np.load(FIXTURES / "exit_columns.npz")
    exits = {k: exits[k].astype(np.float32) for k in SLOTS}
    constructed, names, expect = _constructed()
    mixed = _mixed_phase()
    parts = (pristine, exits, mixed, constructed)
    labels = ([f"pristine:{n}" for n in z["names"]] + [f"exit_fixture:{i}" for i in range(len(exits["qv"]))]
              + [f"mixed_phase:{i}" for i in range(len(mixed["qv"]))] + [f"constructed:{n}" for n in names])
    return {k: np.concatenate([part[k] for part in parts]) for k in SLOTS}, labels, expect


def _run(out_dir, exit_on, mutant="", radar=False):
    out = Path(out_dir) / f"leaves_{exit_on}_{mutant or 'none'}_{int(radar)}.npz"
    env = {**os.environ, **FLAGS, "JAX_PLATFORMS": "cpu", "GPUWRF_THOMPSON_NO_MICRO_EXIT": exit_on,
           "XLA_FLAGS": f"{os.environ.get('XLA_FLAGS', '')} {LITERAL_XLA}".strip(),
           "PYTHONPATH": os.pathsep.join([str(Path(full.__file__).parents[2]), os.environ.get("PYTHONPATH", "")])}
    subprocess.run([sys.executable, __file__, str(out), mutant, str(int(radar))], env=env, check=True, timeout=2400)
    with np.load(out) as leaves:
        return {k: leaves[k] for k in leaves.files}


def _differing(a, b):
    assert sorted(a) == sorted(b), "leaf sets differ"
    for name in a:
        assert a[name].dtype == b[name].dtype and a[name].shape == b[name].shape, name
        assert np.isfinite(a[name]).all() and np.isfinite(b[name]).all(), f"nonfinite leaf {name}"
    return {name: sorted(set(np.argwhere(a[name].view(np.uint8).reshape(len(a[name]), -1)
                                         != b[name].view(np.uint8).reshape(len(b[name]), -1))[:, 0].tolist()))
            for name in a if a[name].tobytes() != b[name].tobytes()}


@pytest.fixture(scope="module")
def off(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("no_micro_off"), "0")


@pytest.fixture(scope="module")
def on(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("no_micro_on"), "1")


def test_batch_covers_skipped_and_active_columns():
    batch, labels, expect = _batch()
    assert len(labels) == len(batch["qv"]) and (expect == 1).sum() >= 10 and (expect == 0).sum() >= 15
    assert all(np.isfinite(v).all() and v.dtype == np.float32 for v in batch.values())


def test_exit_matches_retained_body_in_bytes(off, on):
    """Regression (port vs port): all 15 state leaves, 5 precipitation leaves and the exit count."""
    _batch_arrays, labels, _expect = _batch()
    bad = _differing({k: v for k, v in off.items() if k != "skipped"}, {k: v for k, v in on.items() if k != "skipped"})
    assert not bad, {name: [labels[i] for i in rows] for name, rows in bad.items()}


def test_exit_is_taken_exactly_on_wrf_no_micro_columns(on, off):
    """The constructed columns state WRF's predicate independently of the kernel code."""
    batch, labels, expect = _batch()
    start = len(labels) - len(expect)
    assert on["skipped"].dtype == np.bool_ and not off["skipped"].any()
    wrong = [labels[start + i] for i in range(len(expect)) if expect[i] >= 0 and on["skipped"][start + i] != expect[i]]
    assert not wrong, wrong
    names = [n.split(":", 1)[1] for n in labels if n.startswith("pristine:")]
    taken = {n for n, hit in zip(names, on["skipped"][:len(names)]) if hit}
    assert taken == {n for n in names if n.startswith("no_micro")}, taken


def test_skipped_columns_hold_what_wrf_leaves(on):
    """mp_thompson :1843-1936 zeroes sub-R1 species and numbers before the return; t1d is untouched."""
    batch, _labels, _expect = _batch()
    hit = on["skipped"]
    assert hit.sum() >= 20
    for key in ("qc", "qr", "qi", "qs", "qg", "Ni", "Nr"):
        assert not on[key][hit].any() and not np.signbit(on[key][hit]).any(), key
    np.testing.assert_array_equal(on["T"][hit], batch["T"][hit])
    assert not any(on[key][hit].any() for key in PRECIP)
    unrepaired = hit & ~(batch["qv"] < 0.0).any(axis=1)             # the driver repairs returned negatives
    np.testing.assert_array_equal(on["qv"][unrepaired], batch["qv"][unrepaired])


def test_pristine_no_micro_columns_with_exit_on(on):
    """Pristine mp_gt_driver output (itimestep 1) on the 13 no_micro columns of the raw-qv fixture."""
    _pristine_batch, z = _pristine()
    rows = [i for i, name in enumerate(z["names"]) if str(name).startswith("no_micro")]
    assert len(rows) == 13 and on["skipped"][rows].all()
    for port, wrf in (("qv", "wrf_qv"), ("qc", "wrf_qc"), ("qr", "wrf_qr"), ("qi", "wrf_qi"), ("qs", "wrf_qs"),
                      ("qg", "wrf_qg"), ("Ni", "wrf_ni"), ("Nr", "wrf_nr")):
        np.testing.assert_array_equal(on[port][rows], z[wrf][rows], err_msg=port)
    theta = on["T"][rows].astype(np.float32) / z["in_pii"][rows]     # driver :1357 th = t1d/pii
    np.testing.assert_array_equal(theta, z["wrf_th"][rows])
    assert not (on["rain"][rows] + on["snow"][rows] + on["graupel"][rows] + on["ice"][rows]).any()
    assert not z["wrf_rainnc"][rows].any()


@pytest.mark.parametrize("term", TERMS)
def test_every_predicate_term_is_load_bearing(off, tmp_path, term):
    mutant = _run(tmp_path, "1", term)
    assert _differing({k: v for k, v in off.items() if k != "skipped"},
                      {k: v for k, v in mutant.items() if k != "skipped"}), term


def test_radar_context_matches_retained_body(tmp_path):
    a, b = _run(tmp_path, "0", radar=True), _run(tmp_path, "1", radar=True)
    assert "radar_qv" in a and "radar_ng" in a and b["skipped"].any()
    assert not _differing({k: v for k, v in a.items() if k != "skipped"}, {k: v for k, v in b.items() if k != "skipped"})


def test_event_counters_keep_the_retained_body(monkeypatch):
    """The counters are trace side effects of the body's select: the exit must not be installed there."""
    monkeypatch.setattr(full, "_NO_MICRO_EXIT", True)
    monkeypatch.setattr(full, "_no_micro_column_exit", lambda *a, **k: (_ for _ in ()).throw(AssertionError("installed")))
    for key, value in FLAGS.items():
        monkeypatch.setenv(key, value)
    batch, _labels, _expect = _batch()
    state = tc.ThompsonColumnState(**{k: jnp.asarray(v[:2]) for k, v in batch.items()})
    jax.make_jaxpr(lambda s: full.full_column(s, 18.0, interpret=True, return_events=True))(state)
    with pytest.raises(AssertionError, match="installed"):
        jax.make_jaxpr(lambda s: full.full_column(s, 18.0, interpret=True))(state)


def test_exit_is_not_installed_without_the_wrf_no_micro_select(monkeypatch):
    """The staged (non mixed-phase) body has no no_micro select: the switch leaves that program alone."""
    for key, value in {**FLAGS, "GPUWRF_THOMPSON_MIXED_PHASE_WRF": "0"}.items():
        monkeypatch.setenv(key, value)
    batch, _labels, _expect = _batch()
    state = tc.ThompsonColumnState(**{k: jnp.asarray(v[:2]) for k, v in batch.items()})
    trace = lambda: str(jax.make_jaxpr(lambda s: full.full_column(s, 18.0, interpret=True))(state))
    reference = trace()
    monkeypatch.setattr(full, "_NO_MICRO_EXIT", True)
    monkeypatch.setattr(full, "_no_micro_column_exit", lambda *a, **k: (_ for _ in ()).throw(AssertionError("installed")))
    assert trace() == reference


def test_wrapper_refuses_a_body_call_without_raw_vapor():
    env = {"_thompson_source_sink_body": None, "_real_state": None, "_clip_species": None}
    full._no_micro_column_exit(env, tc, None)
    with pytest.raises(ValueError, match="wraps only the native REAL mixed-phase"):
        env["_thompson_source_sink_body"](None, 18.0, False, sediment=True, raw_vapor=False)


def test_default_is_on_and_registered_in_the_cache_key():
    from gpuwrf.runtime import aot_cheap_key as ck
    assert "GPUWRF_THOMPSON_NO_MICRO_EXIT" not in os.environ and full._NO_MICRO_EXIT is True
    assert ("gpuwrf.kernels.phys_thompson_full", "_NO_MICRO_EXIT") in ck.IMPORT_TIME_ENV_CONSTANTS


if __name__ == "__main__":  # child of _run: the flag is an import-time constant, XLA flags are fixed at backend start
    out_path, mutant_name, radar = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
    assert full._NO_MICRO_EXIT == (os.environ["GPUWRF_THOMPSON_NO_MICRO_EXIT"] == "1")
    assert jax.devices()[0].platform == "cpu"
    taken = []
    terms = full._no_micro_terms

    def recorded(tc_module, raw_entry, entry):
        values = terms(tc_module, raw_entry, entry)
        if mutant_name:                                              # mutant: one term never clears no_micro
            index = TERMS.index(mutant_name)
            values = tuple(jnp.zeros_like(v) if i == index else v for i, v in enumerate(values))
        return values

    full._no_micro_terms = recorded
    arrays, _labels, _expect = _batch()
    state = tc.ThompsonColumnState(**{k: jnp.asarray(v) for k, v in arrays.items()})
    if radar:  # the body imports it lazily; its package builds jnp module constants, which must not happen in a trace
        import gpuwrf.diagnostics.thompson_radar  # noqa: F401
    result = full.full_column(state, 18.0, interpret=True, return_radar_context=radar)
    leaves = {k: np.asarray(getattr(result[0], k)) for k in SLOTS}
    leaves.update({k: np.asarray(result[1][k]) for k in PRECIP})
    if radar:
        leaves.update(radar_qv=np.asarray(result[2][0]), radar_ng=np.asarray(result[2][1]))
    # Exit census with the kernel's own predicate, evaluated outside the kernel (reporting only).
    if full._NO_MICRO_EXIT:
        raw = tc._real_state(state)
        micro = np.zeros(arrays["qv"].shape, bool)
        for value in recorded(tc, raw, tc._real_state(tc._clip_species(raw))):
            micro |= np.asarray(value)
        leaves["skipped"] = ~micro.any(axis=1)
    else:
        leaves["skipped"] = np.zeros(len(arrays["qv"]), bool)
    np.savez(out_path, **leaves)
