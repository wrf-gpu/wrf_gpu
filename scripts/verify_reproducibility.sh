#!/usr/bin/env bash
#
# verify_reproducibility.sh -- outsider-facing CPU reproducibility gate.
#
# Runs the CPU-reproducible subset of the proof collection from a checkout of
# this repository (install Python 3.11+ CPU deps including pytest via
# `pip install -e ".[dev]"`) plus the three pinned >10 MiB Thompson lookup-table
# release assets:
#   1. Tier 0: binary assets present + sha256-matching the pinned manifest
#      (manifest/reproducibility_assets.json) -- including thompson-tables-v1.npz
#      (29.4 MB), thompson-cold-collection-v1.npz (73.6 MB), and
#      thompson-mixed-phase-v1.npz (11.9 MB), verified from the official
#      gpuwrf.assets cache (`PYTHONPATH="$PWD/src" python3 -m gpuwrf.assets fetch
#      data/fixtures/thompson-tables-v1.npz data/fixtures/thompson-cold-collection-v1.npz
#      data/fixtures/thompson-mixed-phase-v1.npz` or GPUWRF_TABLES_DIR);
#   2. Tier 1: asset-exercising unit tests (Thompson/RRTMG table loaders + pin);
#   3. Tier 2:
#      - 2 Thompson coupled moist-column tests (`proofs/b1/coupled_moist_smoke.py`):
#        (a) `--mode closure`: unchanged 0.1% (1e-3) water-closure limit on the
#            cloudy column where pristine WRF 4.7.1 itself closes (qr=Nr=0 for
#            k>=13; WRF 7.79e-5, wrf_gpu 7.85e-5);
#        (b) `--mode wrf-residual`: total water residual of the original extreme
#            mixed-phase column vs stored pristine WRF 4.7.1 value (+0.583320 kg/m2,
#            2.6259%), where WRF's own Thompson rain limiter creates water when rain
#            meets snow/ice below 0 C (no per-field check shown as green);
#      - 6 WRF-oracle CPU physics savepoint-parity proofs (JAX vs vendored
#        unmodified-WRF Fortran savepoints: Kessler, BouLac PBL, Dudhia SW,
#        WSM3/WSM5, Grell-Freitas, Tiedtke).
#      Every Tier-2 driver exits non-zero on any numerical failure.
#
# What this script DELIBERATELY does NOT run (and why) is printed at the end and
# documented in docs/REPRODUCIBILITY.md: GPU-only proofs, purged-corpus proofs,
# and classic RRTM LW (`proofs/v060/run_rrtm_lw_parity.py`, not included in this
# repository; needs a pristine WRF tree via GPUWRF_WRF_ROOT).
#
# CPU-only by construction: JAX_PLATFORMS=cpu is forced; no GPU context is created.
#
# Usage:
#   pip install -e ".[dev]"   # installs Python 3.11+ CPU deps including pytest
#   PYTHONPATH="$PWD/src" python3 -m gpuwrf.assets fetch data/fixtures/thompson-tables-v1.npz data/fixtures/thompson-cold-collection-v1.npz data/fixtures/thompson-mixed-phase-v1.npz
#   bash scripts/verify_reproducibility.sh
# Exit 0 = PASS (all 11 CPU-reproducible checks green); non-zero = FAIL.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export JAX_PLATFORMS="cpu"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-3}"
export XLA_PYTHON_CLIENT_PREALLOCATE="false"

PY="${PYTHON:-python3}"

# Pin Python/JAX to cores 0-3 by default (override via GPUWRF_VERIFY_REPRO_CORES,
# or set GPUWRF_VERIFY_REPRO_CORES=none to inherit caller's CPU affinity).
CORES="${GPUWRF_VERIFY_REPRO_CORES:-0-3}"
RUN=("$PY")
if [ "$CORES" != "none" ] && command -v taskset >/dev/null 2>&1; then
  RUN=(taskset -c "$CORES" "$PY")
fi

log="$(mktemp -t wrf_gpu_verify_reproducibility.XXXXXX.log)"
echo "verify_reproducibility: log=$log  root=$ROOT"
echo "JAX_PLATFORMS=$JAX_PLATFORMS  (CPU only; no GPU context is created)"
echo

declare -a NAMES=()
declare -a RESULTS=()
overall_rc=0

record() {  # record <name> <rc>
  NAMES+=("$1")
  if [ "$2" -eq 0 ]; then
    RESULTS+=("PASS")
    printf '  [PASS] %s\n' "$1"
  else
    RESULTS+=("FAIL")
    overall_rc=1
    printf '  [FAIL] %s (see %s)\n' "$1" "$log"
  fi
}

run_proof() {  # run_proof <label_or_relpath> [-- <relpath.py> [args...]]
  local rel="$1"; shift
  local label="proof: $rel"
  if [ "$#" -gt 0 ]; then
    label="proof: $rel $*"
  fi
  { echo "===== PROOF $rel $* ====="; "${RUN[@]}" "$rel" "$@"; } >>"$log" 2>&1
  record "$label" "$?"
}

run_pytest() {  # run_pytest <name> <test files...>
  local name="$1"; shift
  { echo "===== PYTEST $name ====="; "${RUN[@]}" -m pytest -q "$@"; } >>"$log" 2>&1
  record "pytest: $name" "$?"
}

# ----------------------------------------------------------------------------
# Tier 0 -- pinned binary assets present + sha256 == pinned manifest.
# Vendored assets (<10 MiB) are verified in-repo; pinned >10 MiB release assets
# (all three Thompson lookup tables) are resolved via gpuwrf.assets.asset_path()
# without downloading and fail closed with the exact checkout-tied fetch command
# if any is absent.
# ----------------------------------------------------------------------------
echo "[Tier 0] binary asset integrity (manifest/reproducibility_assets.json)"
{ echo "===== TIER0 asset integrity ====="; "${RUN[@]}" - <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
from gpuwrf import assets as gpuwrf_assets

man = json.loads(Path("manifest/reproducibility_assets.json").read_text(encoding="utf-8"))
am = gpuwrf_assets.manifest()["assets"]
bad = 0
for a in man["assets"]:
    rel = a["path"]
    if not a.get("pin_verified", False):
        print(f"SKIP (pin not verified upstream): {a['name']} -- {a.get('pin_discrepancy','')[:80]}")
        continue
    if a.get("vendored", True):
        p = Path(rel)
        if not p.is_file():
            print(f"MISSING vendored asset: {rel}")
            bad += 1
            continue
    else:
        info = am.get(rel)
        if not info or info.get("kind") != "remote":
            print(f"MANIFEST ERROR: {rel} is not registered as a remote release asset in src/gpuwrf/assets_manifest.json")
            bad += 1
            continue
        if info["sha256"] != a["checksum_sha256"] or int(info["bytes"]) != int(a["bytes"]):
            print(f"MANIFEST PIN MISMATCH for {rel}: reproducibility_assets.json != assets_manifest.json")
            bad += 1
            continue
        repo_p = Path(rel)
        cache_p = gpuwrf_assets.asset_path(rel)
        p = repo_p if repo_p.is_file() else cache_p
        if not p.is_file():
            fetch_cmd = a.get("fetch_cmd") or (
                'PYTHONPATH="$PWD/src" python3 -m gpuwrf.assets fetch '
                "data/fixtures/thompson-tables-v1.npz "
                "data/fixtures/thompson-cold-collection-v1.npz "
                "data/fixtures/thompson-mixed-phase-v1.npz"
            )
            print(
                f"MISSING release asset: {rel} ({a['bytes']} bytes, sha256 {a['checksum_sha256']}).\n"
                f"  Fetch from repo root with: {fetch_cmd}\n"
                f"  Or place the verified file at: {cache_p} (or set GPUWRF_TABLES_DIR)."
            )
            bad += 1
            continue
    data = p.read_bytes()
    if len(data) != int(a["bytes"]):
        print(f"SIZE MISMATCH: {p} got {len(data)} want {a['bytes']}")
        bad += 1
        continue
    h = hashlib.sha256(data).hexdigest()
    if h != a["checksum_sha256"]:
        print(f"SHA MISMATCH: {p} got {h} want {a['checksum_sha256']}")
        bad += 1
    else:
        print(f"OK {a['name']} ({len(data)} bytes) at {p} sha256 matches pin")
sys.exit(1 if bad else 0)
PYEOF
} >>"$log" 2>&1
record "tier0: pinned binary assets present + sha256-match" "$?"
echo

# ----------------------------------------------------------------------------
# Tier 1 -- asset-exercising unit tests (load the .npz tables, check the pin,
# check WRF-source constant values + table shapes). Pure CPU.
# ----------------------------------------------------------------------------
echo "[Tier 1] asset-exercising unit tests"
run_pytest "thompson tables + manifest pin" \
  tests/test_m5_thompson_constants.py tests/test_m5_thompson_tier1.py
run_pytest "rrtmg tables loader" \
  tests/test_m5_rrtmg_tables.py
echo

# ----------------------------------------------------------------------------
# Tier 2 -- 2 Thompson coupled moist-column tests (closure on the column where
# WRF closes + original-column total residual vs stored pristine WRF 4.7.1)
# plus 6 CPU WRF-oracle physics savepoint-parity proofs. Every driver exits
# non-zero on any numerical failure. No GPU, no corpus, no WRF tree.
# ----------------------------------------------------------------------------
echo "[Tier 2] 2 Thompson moist-column checks + 6 CPU WRF-oracle savepoint-parity proofs"
run_proof proofs/b1/coupled_moist_smoke.py --mode closure
run_proof proofs/b1/coupled_moist_smoke.py --mode wrf-residual
run_proof proofs/v060/run_kessler_parity.py
run_proof proofs/v060/run_boulac_parity.py
run_proof proofs/v060/run_dudhia_parity.py
run_proof proofs/v060/run_wsm_sm_parity.py
run_proof proofs/v060/run_grellfreitas_parity.py --fail-on-parity-fail
run_proof proofs/v060/run_tiedtke_gpubatch_parity.py --fail-on-parity-fail
echo

# ----------------------------------------------------------------------------
# Summary + honest gap list.
# ----------------------------------------------------------------------------
echo "=================== SUMMARY ==================="
for i in "${!NAMES[@]}"; do
  printf '  %-6s %s\n' "${RESULTS[$i]}" "${NAMES[$i]}"
done
echo

cat <<'GAPS'
=================== NOT RUN HERE (needs GPU, WRF tree, or purged data) ===================
The following parts of the proof collection are NOT run by this standalone CPU
gate (see docs/REPRODUCIBILITY.md and KNOWN_ISSUES.md):

  * GPU-only       proofs/perf/*, proofs/multigpu_dgx/* (not included in this repository),
                   proofs/v0120/* nested 1km, and ANY speedup / throughput claim ->
                   require an NVIDIA GPU.
  * WRF tree       classic RRTM LW (`proofs/v060/run_rrtm_lw_parity.py`, not included in
                   this repository; `ra_lw_rrtm.py` reads `phys/module_ra_rrtm.F` and
                   `run/RRTM_DATA_DBL` from a pristine WRF v4 checkout via GPUWRF_WRF_ROOT).
  * Purged corpus  proofs/m20/* (not included in this repository; TOST equivalence),
                   multi-day operational gates, and proofs/v090/*_savepoint_parity oracle
                   dirs -> require real CPU-WRF wrfout + AIFS forcing (not redistributable;
                   <DATA_ROOT>).
  * Oracle rebuild Fortran-linked savepoint regeneration + provenance sha256 over
                   the WRF source -> set WRF_PRISTINE_ROOT to a pristine WRF v4
                   checkout. Vendored savepoints make this OPTIONAL for the 6 WRF-oracle
                   gates above; without it, provenance hashes record "missing".
GAPS
echo

if [ "$overall_rc" -eq 0 ]; then
  echo "PASS verify_reproducibility (all 11 CPU-reproducible checks green) log=$log"
else
  echo "FAIL verify_reproducibility (one or more CPU checks failed) log=$log"
fi
exit "$overall_rc"
