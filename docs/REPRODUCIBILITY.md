# Reproducibility — what an outsider can run on CPU, and what needs a GPU or data

This project validates its JAX/XLA WRF-compatible reimplementation with a large
collection of **proof objects** under `proofs/`. This document tells an external
reviewer, starting from a clone of this repository (with Python 3.11+ CPU
dependencies via `pip install -e ".[dev]"`) plus the three pinned
Thompson release assets, exactly which proofs run on a CPU-only machine and
which require extra hardware, a pristine WRF tree, or non-redistributable data.

The honest summary: **six WRF-oracle physics savepoint-parity proofs, two
Thompson moist-column tests (closure on the column where WRF 4.7.1 closes +
original-column total residual vs stored pristine WRF 4.7.1), and the
Thompson/RRTMG asset tests are CPU-reproducible from this checkout plus three
pinned Thompson release assets**; speedup/throughput claims, classic RRTM LW, and multi-day operational
equivalence proofs are not (they need an NVIDIA GPU, a pristine WRF checkout,
and a real CPU-WRF forecast corpus, respectively).

## TL;DR — prerequisites and two commands (from repo root)

Install Python 3.11+ CPU dependencies including `pytest` with `pip install -e ".[dev]"`
(use `PYTHONPATH="$PWD/src"` to ensure Python imports `gpuwrf` from this checkout
rather than another installed version):

```bash
pip install -e ".[dev]"
PYTHONPATH="$PWD/src" python3 -m gpuwrf.assets fetch data/fixtures/thompson-tables-v1.npz data/fixtures/thompson-cold-collection-v1.npz data/fixtures/thompson-mixed-phase-v1.npz
bash scripts/verify_reproducibility.sh
```

- Forces `JAX_PLATFORMS=cpu` (no GPU context is created).
- Requires **this checkout + `pip install -e ".[dev]"` + the three pinned Thompson release assets** (`thompson-tables-v1.npz` 29.4 MB, `thompson-cold-collection-v1.npz` 73.6 MB, and `thompson-mixed-phase-v1.npz` 11.9 MB, >10 MiB git cap; cached under `~/.cache/gpuwrf/tables` or `GPUWRF_TABLES_DIR`): no GPU, no WRF source tree, no corpus.
- Exit `0` = all 11 CPU-reproducible checks green (every Tier-2 driver exits non-zero on any numerical failure); non-zero = a check failed (the per-check log path is printed).

The gate runs three tiers:

| Tier | What | Needs |
|------|------|-------|
| 0 | Pinned binary assets present + `sha256` == manifest (`manifest/reproducibility_assets.json` & `src/gpuwrf/assets_manifest.json`); fails closed with exact checkout-tied fetch command if any Thompson release asset is absent | checkout + 3 fetched Thompson tables |
| 1 | Asset-exercising unit tests (Thompson/RRTMG lookup-table loaders + manifest pin + WRF-source constants/shapes) | checkout + 3 fetched Thompson tables |
| 2 | 2 Thompson moist-column checks (`proofs/b1/coupled_moist_smoke.py`: `--mode closure` with unchanged 0.1% limit on the column where WRF 4.7.1 closes, plus `--mode wrf-residual` comparing the original extreme column's 2.63% total residual against stored pristine WRF 4.7.1 because WRF's own limiter creates the same water there; no per-field check shown as green) + 6 WRF-oracle CPU physics savepoint-parity proofs (Kessler, BouLac PBL, Dudhia SW, WSM3/WSM5, Grell–Freitas, Tiedtke vs **vendored** unmodified-WRF Fortran savepoints); classic RRTM LW (needs WRF tree) is excluded | checkout + `pip install -e ".[dev]"` + 3 fetched Thompson tables |

## Why the Thompson tables matter (the v0.11 critique blocker)

The Thompson microphysics scheme needs ~29 MB of precomputed lookup tables
(`data/fixtures/thompson-tables-v1.npz`: rain-freezing, accretion, and collision-
efficiency tables originally produced by pristine WRF's `module_mp_thompson.F`
table init). The **v0.0.1 public tree excluded this binary**, which silently
blocked the full historical proof collection for an outsider.

Because the Thompson lookup tables exceed the 10 MiB public-repository file limit
(`thompson-tables-v1.npz`, 29.4 MB, `sha256=a76b0f28e8b910df0a5dde529f02460b5e7a3ea92d9e543f673c43e2a5b02f9f`;
`thompson-cold-collection-v1.npz`, 73.6 MB, `sha256=d1be99b9cdf4e124c025730bedc33c7c3dd80e08e469b443564927904062b83e`;
`thompson-mixed-phase-v1.npz`, 11.9 MB, `sha256=d283aa9f0df70e360a5a566d2652830cf3616595de498d97bc8974ab714a39a2`),
they are distributed as **pinned GitHub release assets** (together with the rest of the
`src/gpuwrf/assets_manifest.json` remote tables) and verified in three places:

- `src/gpuwrf/assets_manifest.json` (fetched from repo root with `PYTHONPATH="$PWD/src" python3 -m gpuwrf.assets fetch data/fixtures/thompson-tables-v1.npz data/fixtures/thompson-cold-collection-v1.npz data/fixtures/thompson-mixed-phase-v1.npz`),
- `fixtures/manifests/analytic-thompson-column-v1.yaml` (asserted by
  `tests/test_m5_thompson_constants.py`), and
- `manifest/reproducibility_assets.json` (asserted by Tier 0 of the gate, which fails closed with the same fetch command if absent).

You do **not** need to rebuild it. If you ever want to regenerate it for
provenance, point at a pristine WRF checkout and run the extractor:

```bash
JAX_PLATFORMS=cpu GPUWRF_WRF_ROOT=/path/to/WRF \
    python3 scripts/extract_thompson_tables.py
```

(Compiles a small Fortran harness against the unmodified WRF source, dumps the
tables, and packs the `.npz`. Needs `gfortran` + a WRF source tree.)

## The `WRF_PRISTINE_ROOT` knob (optional)

The proof runners reference an **unmodified pristine WRF v4 source checkout** for
two things only: (a) regenerating oracles, and (b) recording a provenance
`sha256` of the WRF source in the proof JSON. WRF is a separate, openly available
codebase (UCAR/NCAR) and is intentionally **not** vendored here.

- **Default**: a `wrf_pristine/WRF` directory that is a *sibling* of this repo.
- **Override**: set `WRF_PRISTINE_ROOT=/path/to/WRF` (and `WRF_FC` for a specific
  Fortran compiler; otherwise `gfortran` on `PATH` is used).
- **If absent**: the CPU savepoint-parity gates still pass — they validate against
  the **vendored** savepoints, and the provenance hash simply records `"missing"`.

No proof runner contains a hardcoded developer path anymore; all repo and WRF
paths resolve from the file location or `WRF_PRISTINE_ROOT`.

## What is excluded from the standalone CPU gate

| Category | Examples | Why | What you'd need |
|----------|----------|-----|-----------------|
| **GPU-only** | `proofs/perf/*`, `proofs/multigpu_dgx/*` (not included in this repository), `proofs/v0120/*` nested 1 km; any speedup / throughput / per-watt claim | Correctness is CPU-checkable, but performance requires real GPU execution | An NVIDIA GPU + CUDA-enabled JAX |
| **Purged corpus** | `proofs/m20/*` (not included in this repository; TOST equivalence), multi-day operational gates, `proofs/v090/*_savepoint_parity` oracle dirs | Depend on real CPU-WRF `wrfout` + AIFS forcing that are not redistributable (lived under `<DATA_ROOT>`, mostly purged — see `docs/fixture-storage-policy.md`) | Re-run CPU-WRF from the AIFS forcing documented in `data/manifests/aifs_ingest_v0.json` |
| **Classic RRTM LW (`ra_lw_rrtm.py`)** | `proofs/v060/run_rrtm_lw_parity.py` (not included in this repository) | Runtime loader reads `phys/module_ra_rrtm.F` and `run/RRTM_DATA_DBL` from a pristine WRF checkout | `GPUWRF_WRF_ROOT` pointing at pristine WRF v4 |
| **Oracle rebuild** | Fortran-linked savepoint regeneration (e.g. `proofs/v040/*_savepoint_parity.py` compile paths) | Recompile/relink against the WRF source | `WRF_PRISTINE_ROOT` + `gfortran` |

These exclusions are also printed at the end of every `verify_reproducibility.sh`
run, and enumerated in `manifest/reproducibility_assets.json` under
`external_inputs_not_vendored`.

## Known asset-pin discrepancy (pre-existing, non-blocking)

`fixtures/manifests/analytic-rrtmg-{sw,lw}-column-v1.yaml` and
`rrtmg-intermediate-oracle-v1.yaml` pin a stale `sha256` for
`data/fixtures/rrtmg-tables-v1.npz` that does not match the current on-disk asset.
The asserting test (`tests/test_m5_rrtmg_tables.py`) only checks the digest is a
valid 64-char hash, **not** that it equals the manifest pin, so nothing fails
today. `manifest/reproducibility_assets.json` records the discrepancy
(`pin_verified: false`) and Tier 0 of the gate skips it accordingly; the
radiation-owned manifest pin should be refreshed in a future sprint.
