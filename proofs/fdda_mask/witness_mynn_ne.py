"""Replay the M2 north/east MYNN gate on pristine FDDA rates from both H180 cases."""

import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path

import jax
from netCDF4 import Dataset
import numpy as np

from gpuwrf.assimilation import fdda_grid as fg
from gpuwrf.io.namelist_parser import parse_namelist
from gpuwrf.io.wrffdda import load_grid_fdda, read_times
from witness_0516 import compare, crop, ic_frame, native_reads, run_oracle, sha

DAYS = {"20260516": datetime(2026, 5, 17), "20260604": datetime(2026, 6, 5)}
GEOMETRY_HASH = "0ec14f074bf2d26ddedc29f61c0fabe4793d45df0acd4b9aeafa8eb6b6c90a81"
YS, XS = slice(52, 70), slice(74, 120)
GAINS = (1e-4, 1e-4, 1e-4, 0)
CLOCK = (0, 54, 3672, 10746, 10800, 10854, 14364, 14418, 18036, 21546, 21600, 21654, 32400)


def strip(key, a):
    return crop(key, a, ys=YS, xs=XS)


def independent_weights(pblh, terrain, zw):
    """Independent scalar stencil for the northeast strip of the pinned grid.

    The north/east belts of this strip are separated from the projected nest
    buffers. The rest of the strip can touch a buffer only at zero belt weight.
    """
    t = np.zeros(zw.shape[0:1] + pblh.shape, np.float32)[:-1]
    for j, i in np.ndindex(pblh.shape):
        north, east = 69 - j - YS.start, 119 - i - XS.start
        if min(north, east) >= 5:
            horizontal = max(0, min(1, (12 - min(north, east)) / 4))
            cut = np.float32(pblh[j, i] + np.float32(300))
            for k in range(len(t)):
                if np.float32(zw[k, j, i] - terrain[j, i]) > cut:
                    t[k, j, i] = horizontal
    u = np.pad(np.minimum(t[..., :-1], t[..., 1:]), ((0, 0), (0, 0), (1, 1)))
    v = np.pad(np.minimum(t[:, :-1], t[:, 1:]), ((0, 0), (1, 1), (0, 0)))
    return u, v, t, np.zeros_like(t)


def pbl_samples(off_dir, start):
    # These samples come from native WRF OFF history. They drive the reference
    # component replay and are not inputs to a model forecast or target archive.
    files = sorted(off_dir.glob("wrfout_d01_*"))
    samples, pins = {}, {}
    for p in files[:7]:
        stamp = datetime.strptime(p.name.removeprefix("wrfout_d01_"), "%Y-%m-%d_%H:%M:%S")
        sec = int((stamp - start).total_seconds())
        with Dataset(p) as ds:
            samples[sec] = np.asarray(ds["PBLH"][0, YS, XS], np.float32)
        assert np.isfinite(samples[sec]).all() and (samples[sec] >= 0).all()
        pins[sec] = {"file": p.name, "sha256": sha(p)}
    assert 0 in samples and np.count_nonzero(samples[0]) == 0
    assert 10800 in samples and 21600 in samples
    return samples, pins


def run_case(args, tag, geometry):
    start = DAYS[tag]
    case_dir = args.inputs / f"GFS49_{tag}_18z_e45fdda180"
    native_dir = args.native / f"{tag}_18z"
    nml_path = native_dir / "ON-B/a2/namelist.input"
    packed_path = args.packed / f"{tag}_B"
    padded, ic = (case_dir / name for name in ("wrffdda_d01", "wrfinput_d01"))
    cfg = parse_namelist(nml_path)
    cfg["fdda"].update(gpuwrf_fdda_ne_pbl_mask=True, guv=[GAINS[0], 0, 0])
    labels = read_times(padded)
    assert labels == read_times(packed_path)
    reads, missing = native_reads(args.alarm, 180, labels, start=start)
    assert missing is None and reads == {0: 1, 10800: 2, 21600: 3}

    face = geometry["face_indices_zero_based"]
    with Dataset(ic) as ds:
        for var, key in (("XLAT_V", "face_lat"), ("XLONG_V", "face_lon")):
            np.testing.assert_array_equal(ds[var][0, -1, face], geometry[key])
    model = load_grid_fdda(case_dir, cfg, "d01", run_start=start, dt_s=54, nz=44, ny=70, nx=120, run_seconds=43200)
    assert model.record_steps == tuple(sec // 54 for sec in reads)
    assert isinstance(model.mask, fg.MynnFddaMask)
    assert (model.options.guv, model.options.gt, model.options.gq) == (1e-4, 1e-4, 0)
    assert (model.options.stepfg, model.options.end_h, model.options.if_ramping, model.options.dtramp_min) == (1, 6, 1, -120.0)
    arrays = {f"{key}_{side}": strip(key, getattr(model, f"{key}_{side}"))
              for key in fg.FDDA_FIELDS for side in ("old", "new")}
    records = [{key: np.asarray(value[idx]) for key, value in arrays.items()} for idx in range(len(reads))]
    with Dataset(packed_path) as packed:
        for r, record in enumerate(records):
            for key, padded_value in record.items():
                short = strip(key, np.asarray(packed[f"{key[0].upper()}_NDG_{key[2:].upper()}"][r]))
                if key.startswith("u"):
                    np.testing.assert_array_equal(padded_value[..., -1].view(np.uint32), 0)
                    padded_value = padded_value[..., :-1]
                elif key.startswith("v"):
                    np.testing.assert_array_equal(padded_value[..., -1, :].view(np.uint32), 0)
                    padded_value = padded_value[..., :-1, :]
                np.testing.assert_array_equal(short.view(np.uint32), padded_value.view(np.uint32))

    frame = {key: value if key in ("c1h", "c2h") else strip(key, value) for key, value in ic_frame(ic).items()}
    diagnostics, diagnostic_pins = pbl_samples(native_dir / "OFF/a1", start)
    # Each sampled call gets one native PBLH snapshot on both sides of the
    # comparison. Other entry fields stay fixed in this component replay.
    pblh_steps = [max(t for t in diagnostics if t <= sec) for sec in CLOCK]
    current = [diagnostics[t] for t in pblh_steps]
    weights = [independent_weights(a, frame["ht"], frame["z_at_w"]) for a in current]
    assert any(not np.array_equal(weights[1][2], w[2]) for w in weights[2:])
    frame["muts"] = frame["mub"] + frame["mu_2"]
    call_rows = [dict(itimestep=t // 54 + 1, secs=t, rec=reads.get(t, 0), frame=i)
                 for i, t in enumerate(CLOCK, start=1)]
    frames = [dict(frame, pblh=pblh) for pblh in current]
    work = args.work / tag
    work.mkdir(parents=True, exist_ok=True)
    refs = run_oracle(args.fddagd, dict(frames=frames, records=records, **{
        key: frame[key] for key in ("ht", "c1h", "c2h")}),
        {**asdict(model.options), "dt": 54, "dx": 9000, "specified": True}, call_rows, "r4", work)
    inp = fg.MaskedGridFddaInputs(**arrays, options=model.options, record_steps=model.record_steps,
                                  mask=fg.MynnFddaMask(strip("t", model.mask.support)))
    samples = compare("realistic", call_rows, refs, inp, frame, weights, current_pblh=current,
                      gains=GAINS, origin=(YS.start, XS.start), restart_at=(10746, 18036))
    return {
        "inputs": {str(p): sha(p) for p in (nml_path, padded, packed_path, ic)},
        "native_reads": reads, "cph02_north_face_coordinates_exact": len(face),
        "native_off_history_pblh_sources": diagnostic_pins,
        "samples": [{**sample, "pblh_at_fddagd_snapshot_lead_s": stamp}
                    for sample, stamp in zip(samples, pblh_steps, strict=True)],
    }


def main():
    parse = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "native", "packed", "geometry", "fddagd", "alarm", "work"):
        parse.add_argument(key, type=Path)
    args = parse.parse_args()
    assert jax.devices()[0].platform == "cpu"
    assert sha(args.geometry) == GEOMETRY_HASH
    geometry = json.loads(args.geometry.read_text())
    cases = {tag: run_case(args, tag, geometry) for tag in DAYS}
    report = {"raw_units": "U/V m s-2, dry theta K s-1", "coupled_basis": "raw times WRF hybrid dry mass in Pa",
              "fddagd_exe_sha256": sha(args.fddagd), "alarm_exe_sha256": sha(args.alarm),
              "cph02_geometry_sha256": GEOMETRY_HASH,
              "crop_yx": [[YS.start, YS.stop], [XS.start, XS.stop]], "cases": cases}
    (args.work / "M2_REAL4_WITNESS.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
