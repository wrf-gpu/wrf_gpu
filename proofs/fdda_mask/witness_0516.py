"""REAL4 masked grid-FDDA witness on the sealed H180 0516 input strip.

Pass the padded H180 directory, staged ON-B namelist, original packed
wrffdda file, REAL4 caller, native ESMF alarm, and a private output directory. The cap and
inflow thresholds exercise the engine. RND owns the scientific prescription.
"""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timedelta
from itertools import repeat
import hashlib
import json
import pickle
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
from netCDF4 import Dataset
import numpy as np

from gpuwrf.assimilation import fdda_grid as fg
from gpuwrf.io.namelist_parser import parse_namelist
from gpuwrf.io.restart_schema import validate_grid_fdda
from gpuwrf.io.wrffdda import load_grid_fdda, read_times

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "o2_fdda/oracle"))
from make_savepoints import run_oracle  # noqa: E402

DT = 54
START = datetime(2026, 5, 17)
ISSUE = "2026-05-16T18:00:00Z"
YS, XS = slice(25, 70), slice(28, 63)
SHAPE = (44, 70, 120)
GAINS = (2e-4, 2e-4, 1e-4, 0)
RATE_NAMES = ("run", "rvn", "rth", "rqv")
INPUT_SHA = {
    "namelist.input": "ded895162478ce17641d61dc405f50ecb36199c980bfa5fcbd3f172c5054ee33",
    "wrfinput_d01": "b29b0e8e8be5c2a43f532e35a55b44910afda16cdd1e0ecb8e20ed662944ed6e",
    "wrffdda_d01": "e448a04be93fc7ece251240bfd2c29c8bffd9a2689f4d71752dc6030aea48a5b",
    "on_b_namelist": "6ae1733c370089bfa2c3726376a7704d8b50b5d5ac1df292fd36f727d5aa9af4",
    "packed": "057c2a0e0eb6a35e1618dc1c569f96d5b209b57d59635739fdd807ec3c0ea7e7",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def native_reads(exe, interval, labels, *, start=START):
    """Advance through exact auxinput10 Times in file order, as input_wrf does."""
    text = subprocess.check_output(
        [str(exe), str(start.year), str(start.month), str(start.day), str(interval), str(DT)], text=True)
    reads = {}
    cursor = 0
    for line in text.splitlines():
        step, seconds, stamp = line.split()
        now = datetime.fromisoformat(stamp.replace("_", "T"))
        while cursor < len(labels) and labels[cursor] != now:
            cursor += 1
        if cursor == len(labels):
            return reads, (int(step), stamp)
        reads[int(seconds)] = cursor + 1
        cursor += 1
    return reads, None


def ic_frame(path):
    with Dataset(path) as ds:
        def field(name):
            return np.asarray(ds[name][0], np.float32)

        qv = field("QVAPOR")
        rvrd = np.float32(461.6) / np.float32(287)
        return {
            "u": field("U"), "v": field("V"), "qv": qv,
            "th_phy": (field("THM") + np.float32(300)) / (1 + rvrd * qv),
            "z_at_w": (field("PH") + field("PHB")) / np.float32(9.81),
            "pblh": np.zeros_like(field("HGT")),
            "ht": field("HGT"), "mu_2": field("MU"), "mub": field("MUB"),
            "c1h": field("C1H"), "c2h": field("C2H"),
            "p_phy": field("P") + field("PB"),
        }


def stage_mask(work, initial):
    # Root north-side inflow test. Determine the local wind entering from the
    # north and the strongest dry-theta gradient in the candidate cap range from
    # the issue's own initial condition. The thresholds are for this CPU test.
    th, z, hgt = (initial[k] for k in ("th_phy", "z_at_w", "ht"))
    centers = (z[1:] + z[:-1]) * np.float32(0.5)
    mid = (centers[1:] + centers[:-1]) * np.float32(0.5)
    agl = mid - hgt
    gradient = np.diff(th, axis=0) / np.diff(centers, axis=0)
    k = np.argmax(np.where((agl >= 400) & (agl <= 2300), gradient, -np.inf), axis=0)
    zi = np.take_along_axis(mid, k[None], axis=0)[0]
    above = (centers > zi + 200) & (centers < zi + 1300)
    v = (initial["v"][:, 1:, :] + initial["v"][:, :-1, :]) * np.float32(0.5)
    normal = (v * above).sum(axis=0) / np.maximum(above.sum(axis=0), 1)
    inflow = np.clip(-normal / 5, 0, 1)
    distance = np.arange(SHAPE[1] - 1, -1, -1)[:, None]
    belt = np.clip((38 - distance) / 8, 0, 1)
    raw = (inflow * belt).astype(np.float32)
    data = {
        "schema": "gpuwrf.fdda_mask.v1", "run_start_utc": START.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "issue_utc": ISSUE, "available_utc": ISSUE,
        "source": "Technical fixture from same-issue GFS49 0516 IC; INPUT_SHA binds the payload",
        "inflow_weight": raw.tolist(), "zi_msl_m": zi.tolist(), "taper_depth_m": 300,
        "nest_buffer_root_cells": 1,
    }
    path = work / "fdda-mask-d01.json"
    path.write_text(json.dumps(data) + "\n")
    return path, raw, zi


def crop(key, a, *, ys=YS, xs=XS):
    y = slice(ys.start, ys.stop + 1) if key.startswith("v") else ys
    x = slice(xs.start, xs.stop + 1) if key.startswith("u") else xs
    return a[..., y, x]


def independent_weights(support, zi, depth, z):
    """Scalar reference from mass-cell geometry, with explicit adjacent-face gates."""
    t = np.empty_like(z[:-1])
    for col in np.ndindex(support.shape):
        for k in range(len(t)):
            loc = (k, *col)
            t[loc] = support[col] * min(1, max(0, (float(z[loc]) - zi[col]) / depth))
    u = np.zeros((*t.shape[:-1], t.shape[-1] + 1), np.float32)
    v = np.zeros((t.shape[0], t.shape[1] + 1, t.shape[2]), np.float32)
    for k, j, i in np.ndindex(t.shape):
        if i:
            u[k, j, i] = min(t[k, j, i - 1], t[k, j, i])
        if j:
            v[k, j, i] = min(t[k, j - 1, i], t[k, j, i])
    return u, v, t, np.zeros_like(t)


def carry_digest(carry):
    digest = hashlib.sha256()
    for leaf in jax.tree.leaves(carry):
        digest.update(np.ascontiguousarray(np.asarray(leaf)).tobytes())
    return digest.hexdigest()


def compare(label, interval_calls, refs, inputs, frame, weights, *, restart_at=(), current_pblh=None,
            gains=GAINS, origin=(YS.start, XS.start)):
    f32 = np.float32
    carry = fg.initial_fdda_carry(inputs, jnp.float32, with_history=True)

    @jax.jit
    def advance(carry, inputs, lead, step, pblh):
        return fg.fdda_driver_tendencies(
            carry, inputs, *(frame[k] for k in ("u", "v", "th_phy", "qv")), pblh,
            frame["ht"], frame["z_at_w"], lead, step, jnp.float32, p_phy=frame["p_phy"],
        )

    mt = frame["mub"] + frame["mu_2"]
    # WRF calc_mu_uv: sum perturbation and base components independently, left to right.
    def mface(x, y):
        return f32(0.5) * ((x[0] + x[1]) + y[0] + y[1])

    p, b = frame["mu_2"], frame["mub"]
    muu, muv = np.zeros_like(frame["u"][0]), np.zeros_like(frame["v"][0])
    # Match the actual parenthesized expression in the original WRF caller.
    muu[:, 1:-1] = mface((p[:, 1:], p[:, :-1]), (b[:, 1:], b[:, :-1]))
    muv[1:-1, :] = mface((p[1:], p[:-1]), (b[1:], b[:-1]))
    c1, c2 = (frame[k][:, None, None] for k in ("c1h", "c2h"))
    masses = [c1 * q + c2 for q in (muu, muv, mt, mt)]
    points = {}
    probe_weights = weights if current_pblh is None else weights[1]
    for name, weight in zip(RATE_NAMES[:3], probe_weights):
        # Retain a fixed active and protected point per variable through the replay.
        active = np.argwhere((weight > 0) & (weight < 1))
        if active.size == 0:
            active = np.argwhere(weight == 1)
        blocked = np.argwhere(weight == 0)
        points[name] = [tuple(index) for pool in (active, blocked)
                        if pool.size for index in (pool[len(pool) // 2],)]

    report = []
    replay = zip(interval_calls, refs, repeat(weights) if current_pblh is None else weights,
                 repeat(frame["pblh"]) if current_pblh is None else current_pblh)
    for call, ref, step_weights, pblh in replay:
        sec = call["secs"]
        raw = advance(carry, inputs, np.float64(sec), np.int32(call["itimestep"]), pblh)
        for name in fg.FDDA_FIELDS:
            for side in ("old", "new"):
                key = f"{name}_{side}"
                np.testing.assert_array_equal(getattr(raw, key), ref[key])

        coupled = fg.couple_fdda_rates(raw, mt, frame["mu_2"], frame["mub"], frame["c1h"], frame["c2h"], jnp.float32)
        owned = fg.owned_fdda_tendf(coupled, specified_or_nested=True)
        held = fg.finish_fdda_rates(coupled, frame["muts"], frame["c1h"], frame["c2h"], jnp.float32)
        sample = {"seconds": sec, "read": call["rec"], "rates": {},
                  "restart_carry_sha256": carry_digest(held)}
        for idx, (name, rate, cpl, own, w, mass, gain, field) in enumerate(zip(
                RATE_NAMES, raw.tendencies, coupled.tendencies, owned, step_weights, masses,
                gains, fg.FDDA_FIELDS)):
            expected = np.where(w > 0, ref["unc_" + name] * w, f32(0))
            protected = (w == 0) | (sec in (0, 21600, 21654))
            got = np.asarray(rate)
            np.testing.assert_array_equal(got[protected].view(np.uint32), 0)
            np.testing.assert_array_equal(np.asarray(cpl)[protected].view(np.uint32), 0)
            np.testing.assert_array_equal(np.asarray(own)[protected].view(np.uint32), 0)
            np.testing.assert_array_equal(np.asarray(held.tendencies[idx])[protected].view(np.uint32), 0)
            amp = np.maximum(np.abs(ref[field + "_old"]), np.abs(ref[field + "_new"]))
            if field == "t":
                amp = amp + np.abs(frame["th_phy"])
            tol = 4 * np.finfo(f32).eps * (np.abs(expected) + gain * amp)
            unc_err = np.abs(got - expected)
            assert np.isfinite(got).all() and (unc_err <= tol).all(), (label, sec, name, "unc")
            cm = expected * mass
            cpl_err = np.abs(np.asarray(cpl) - cm)
            assert (cpl_err <= tol * np.abs(mass) + 2 * np.finfo(f32).eps * np.abs(cm)).all(), (label, sec, name, "cpl")
            owned_ref = np.zeros_like(cm)
            owned_ref[:, 1:-1, 1:-1] = cm[:, 1:-1, 1:-1]
            tol_own = tol * np.abs(mass) + 2 * np.finfo(f32).eps * np.abs(cm)
            assert (np.abs(np.asarray(own) - owned_ref) <= tol_own).all(), (label, sec, name, "owned")
            sample["rates"][name] = dict(
                active=int(np.count_nonzero(got)), raw_max_abs_error=float(unc_err.max()),
                coupled_max_abs_error=float(cpl_err.max()),
            )
            if name in points:
                sample["rates"][name]["probe"] = [
                    {"kji_zero_based": [int(k), int(j + origin[0]), int(i + origin[1])],
                     "weight": float(w[k, j, i]), "raw": float(got[k, j, i]),
                     "coupled": float(cpl[k, j, i]), "native_raw": float(ref["unc_" + name][k, j, i]),
                     "masked_reference_coupled": float(cm[k, j, i])}
                    for k, j, i in points[name]
                ]
            if label != "zero" and sec == 10800 and idx < 3:
                assert np.count_nonzero(got) > 0, (label, sec, name)
        report.append(sample)
        carry = held
        if sec in restart_at:
            # Existing native v2 serialization rehosts and pickles this exact subtree.
            carry = pickle.loads(pickle.dumps(jax.tree.map(np.asarray, carry)))
            validate_grid_fdda(carry, SimpleNamespace(data_assimilation=inputs))
            carry = jax.tree.map(jnp.asarray, carry)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("case", "on_b_namelist", "packed", "fddagd", "alarm", "work"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    assert jax.devices()[0].platform == "cpu"
    args.work.mkdir(exist_ok=True)
    paths = {"packed": args.packed, "on_b_namelist": args.on_b_namelist}
    for key, digest in INPUT_SHA.items():
        assert sha(paths.get(key, args.case / key)) == digest, key
    label = read_times(args.packed)
    assert label == read_times(args.case / "wrffdda_d01")
    reads, missing = native_reads(args.alarm, 180, label)
    assert missing is None and reads == {0: 1, 10800: 2, 21600: 3}
    # Negative replay without assuming the ceil mapping conforms to input_wrf.
    hourly_labels = [START + timedelta(hours=k) for k in range(12)]
    assert native_reads(args.alarm, 60, hourly_labels) == ({0: 1}, (67, "2026-05-17_01:00:18"))

    names = parse_namelist(args.on_b_namelist)
    initial = ic_frame(args.case / "wrfinput_d01")
    path, raw_support, zi = stage_mask(args.work, initial)
    staged = args.work / "wrffdda_d01"
    if not staged.is_symlink():
        staged.symlink_to(args.case / "wrffdda_d01")
    names["fdda"].update(gpuwrf_fdda_mask_file=path.name, guv=[GAINS[0], 0, 0])
    nz, ny, nx = SHAPE
    domain_kw = dict(run_start=START, dt_s=DT, nz=nz, ny=ny, nx=nx, run_seconds=43200)
    model = load_grid_fdda(args.work, names, "d01", **domain_kw)
    assert all(load_grid_fdda(args.work, names, nest, **domain_kw) is None for nest in ("d02", "d03"))
    assert model.record_steps == tuple(seconds // DT for seconds in reads)
    np.testing.assert_array_equal(np.asarray(model.mask.zi_msl_m), zi)
    support = np.asarray(model.mask.support)
    assert np.any((raw_support > 0) & (support == 0))
    assert np.any(support > 0)
    mask = fg.GridFddaMask(crop("t", model.mask.support), crop("t", model.mask.zi_msl_m), model.mask.inv_taper_m)

    arrays = {f"{n}_{s}": crop(n, getattr(model, f"{n}_{s}")) for n in fg.FDDA_FIELDS for s in ("old", "new")}
    data = {key: np.asarray(value) for key, value in arrays.items()}
    records = [{key: value[r] for key, value in data.items()} for r in range(len(reads))]
    with Dataset(args.packed) as packed:
        for r, record in enumerate(records):
            for key, value in record.items():
                field = key[0]
                side = key.split("_")[1]
                ref = crop(field, np.asarray(packed[f"{field.upper()}_NDG_{side.upper()}"][r], np.float32))
                if field == "v":
                    # WRF packed analyses omit the north outer face while the GPU
                    # loader's C-grid record pads it with zero.
                    np.testing.assert_array_equal(value[..., -1, :].view(np.uint32), 0)
                    value = value[..., :-1, :]
                np.testing.assert_array_equal(ref.view(np.uint32), value.view(np.uint32))
    frame = {key: value if key in ("c1h", "c2h") else crop(key, value) for key, value in initial.items()}
    frame["muts"] = frame["mub"] + frame["mu_2"]
    calls = [dict(itimestep=sec // DT + 1, secs=sec, rec=reads.get(sec, 0), frame=1)
             for sec in (0, 54, 3564, 3618, 10746, 10800, 10854, 14364, 14418, 18036, 21546, 21600, 21654, 32400)]
    case = dict(frames=[frame], records=records, **{key: frame[key] for key in ("c1h", "c2h", "ht")})
    opts = {**asdict(model.options), "dt": DT, "dx": 9000, "specified": True}
    refs = run_oracle(args.fddagd, case, opts, calls, "r4", args.work)
    base = replace(model, **arrays, mask=mask)
    assert base.options.stepfg == 1 and base.options.if_ramping == 1 and base.options.dtramp_min == -120
    w_actual = independent_weights(np.asarray(mask.support), np.asarray(mask.zi_msl_m), 300, frame["z_at_w"])
    assert np.any((0 < w_actual[2]) & (w_actual[2] < 1))
    masks = (
        ("one", fg.GridFddaMask(jnp.ones_like(mask.support), jnp.full_like(mask.zi_msl_m, -1000), mask.inv_taper_m)),
        ("zero", mask._replace(support=jnp.zeros_like(mask.support))),
        ("realistic", mask),
    )
    report = {"input_sha256": INPUT_SHA, "crop_yx": [[YS.start, YS.stop], [XS.start, XS.stop]],
              "mask_sha256": sha(path), "pristine_real4_caller_sha256": sha(args.fddagd),
              "native_clock_sha256": sha(args.alarm), "reads": reads,
              "basis": {"raw": "dry theta K/s, U and V m/s²", "coupled": "raw times WRF hybrid dry mass (Pa)",
                        "height": "current lower w-interface, meters MSL", "tau": "seconds from WRF model start"},
              "arms": {}}
    for label, weights in masks:
        expected = independent_weights(np.asarray(weights.support), np.asarray(weights.zi_msl_m), 300, frame["z_at_w"])
        report["arms"][label] = compare(label, calls, refs, replace(base, mask=weights), frame, expected)
    report["arms"]["restart"] = compare("realistic", calls, refs, base, frame, w_actual, restart_at=(10746, 18036))
    assert report["arms"]["restart"] == report["arms"]["realistic"]
    (args.work / "witness.json").write_text(json.dumps(report, indent=2) + "\n")
    print("REAL4 masked FDDA witness passed", args.work / "witness.json")


if __name__ == "__main__":
    main()
