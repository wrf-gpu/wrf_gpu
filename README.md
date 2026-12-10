# wrf_gpu

[![Version](https://img.shields.io/badge/version-v0.6.2-2ea44f)](release_notes/RELEASE_NOTES_v0.6.2.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-user%20guide-informational)](https://science-to-gpu.github.io/wrf_gpu/)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)

**WRF-compatible regional weather forecasts on a single NVIDIA GPU, checked against the original Fortran WRF.**

`wrf_gpu` rewrites WRF v4 ARW dynamics and physics in JAX, XLA, and Pallas.
It reads WPS/`real.exe` inputs and `namelist.input`, and writes WRF NetCDF
history files. It aims to use less time and, as an ongoing goal, less energy
per forecast hour.

[First forecast](#your-first-forecast-in-three-steps) ·
[User guide](https://science-to-gpu.github.io/wrf_gpu/) ·
[Published support matrix (v0.4.4)](docs/release/SUPPORT_MATRIX_v0.4.4.md) ·
[Validation](docs/release/VALIDATION_v0.4.0.md) ·
[Release notes](release_notes/RELEASE_NOTES_v0.6.2.md)

`wrf_gpu` is an independent open-source project, not WRF itself, and is not
affiliated with or endorsed by UCAR/NCAR.

## What's new in v0.6.2

- **WRF-aligned root boundaries and pressure updates.** Enables WRF's
  substep-walked outer-domain boundary clock, coupled outer-domain boundary
  relaxation and end-of-step pinning, stage-consistent initial pressure and
  density, and interior post-microphysics pressure refresh. Against v0.6.1 on
  three 72-hour Tenerife cases (same CPU-WRF reference), average error against
  CPU-WRF on the 3 km and 1 km domains fell by about 10% in two cases. The
  third case was mixed (1.4% lower overall, 2.1% higher on 1 km). These are
  comparisons with CPU-WRF, not with weather observations.
- **Migrated to `science-to-gpu`.** The repository, User's Guide
  (`https://science-to-gpu.github.io/wrf_gpu/`), and runtime asset download
  templates now point to `science-to-gpu/wrf_gpu`.
- **Smaller working tree without rewriting history.** Archives 1,463 historical
  v0.3.3 gallery files (302.68 MB) to a pinned GitHub Release tarball (`239.53`
  MB) and removes 19 unreferenced/retired PNGs, bringing the checked-out tree
  below 442 MB (`440.16` MB vs. 750.87 MB in v0.6.1) with full history and tags
  intact.
- **Release qualification status (1× RTX 5090).** Compiled kernel check:
  `PASS`; warm-cache and sealed-bundle replays:
  `PASS`; Swiss 24-hour check:
  `PASS`; 72-hour Tenerife release check (same-session v0.6.1 control first):
  `PASS` (strict raw field limits `FAIL` on 1 km in hours 67–72; passed the
  noise-floor, output, and v0.5.2 accuracy checks; no speed gain).

[Release notes](release_notes/RELEASE_NOTES_v0.6.2.md) · [Known issues](KNOWN_ISSUES.md)

## Tune WRF for your region

Compare forecasts with stations and test [surface parameters](docs/surface_params.md)
on held-out dates. The bundled physics list applies to v0.4.x. Physics
selection and continuous ensemble Kalman inversion require a list qualified
for the installed version and remain unavailable in v0.6.2.
[Regional tuning guide](docs/regional_optimization.md#availability-in-v061)

## Your first forecast in three steps

1. **Install** `wrf_gpu` with pip ([details](#install)), or build the
   [onboarding container](docs/onboarding.md#install-the-container) (includes
   WPS and WRF tools).
2. **Run the bundled 24-hour Swiss Alps example** ([Quickstart](#quickstart)).
3. **Forecast your own region.** Give a bounding box, grid spacing, and a recent
   GFS cycle (`YYYY-MM-DDT00`; NOMADS is rolling). `gpuwrf quickstart` downloads
   GFS data, runs WPS/`real.exe`, and starts the GPU forecast:

```bash
gpuwrf quickstart --profiles     # how large a grid fits on a 12-32 GB GPU
gpuwrf quickstart --bbox -17 28 -16 28.6 --resolution-km 9 \
  --date YYYY-MM-DDT00 --hours 3 --case-dir work/tenerife --run
```

A pip install also requires `pip install -e ".[onboard]"`, WPS, `real.exe`, and
WRF geography data (`WPS_ROOT`, `WPS_GEOG`); the container brings the WPS/WRF
tools, not the geography data. See the [region guide](docs/onboarding.md).
Estimated grids with 44 levels: about 276 × 276 points on 12 GB, or 496 × 496
on 32 GB. Region set-up is experimental: preparation is tested on three areas,
and forecasts for new regions have not been compared with CPU-WRF.

## Why wrf_gpu

- **Checked against Fortran WRF.** Compares hourly fields on identical inputs
  and preset limits.
- **Standard WRF workflows.** Reads WPS/`real.exe` inputs and writes WRF NetCDF
  outputs (`xarray`, `ncview`, `MetPy`, `WRF-Python`) with fixed nests and
  checkpoint resume.
- **Broad physics.** More than 80 WRF options run on the GPU; 66 physics
  configurations were compared with CPU-WRF for v0.4.0.
- **Card sharing.** Multiple independent cases can share one card when memory
  permits (4,462 MiB warm peak VRAM and 6.538 GiB median peak host RAM for one
  3-nest 9/3/1 km case on a 32 GiB RTX 5090 in v0.6.1; concurrency on smaller
  cards is unmeasured).

## Speed, fidelity, and energy

Measured on an **RTX 5090** with a **Ryzen 9 9950X** host; fair version
comparisons use the same case, session, and window (stepping excludes startup;
time to last output includes startup and output).

**v0.6.2 vs. v0.6.1 (same-session control first).** No speed gain: 72-hour
Tenerife steady-state `5.74` vs. `5.65` s per forecast hour (1.7% slower;
end-to-end `6.57` vs. `6.34`); peak VRAM `4,494` MiB (vs. `4,462`); peak RSS
`6.46` GiB (vs. `6.52`).
[v0.6.2 verification status](release_notes/RELEASE_NOTES_v0.6.2.md#verification-status).

**v0.6.1 vs. v0.5.2 (historical).** No measured speed gain across six v0.5.2 and
four v0.6.1 Tenerife runs: time to model end per forecast hour rose 2.44% mean
(4.47% median), median peak GPU memory fell 17.52% (5,410 to 4,462 MiB), and
median peak host RAM rose 4.68% (6.246 to 6.538 GiB)
([data](release_notes/RELEASE_NOTES_v0.6.1.md#72-hour-tenerife-qualification-rw3)).

**Energy efficiency (not measured yet).** Lower energy per forecast is a design
goal, not a measured claim. Earlier v0.3.2 energy figures assumed 200 W CPU
power with no power meter and are retired; paired GPU-vs-CPU energy has not
been measured end-to-end.

**Historical v0.3.2 benchmarks.** These two plots keep their original cases and
conditions (warm-cache GPU time including startup and output vs. CPU-WRF main
loop). The 3.3 s figure and later whole-run measurements used different
conditions; neither plot is a v0.6.2 comparison.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/release/img/v032_speed_dark.png"><img src="docs/release/img/v032_speed.png" alt="Historical v0.3.2, warm cache: Canary 9/3 km, 24-hour forecast, 92.3 s per forecast hour on 12-core CPU-WRF versus 3.3 s on one RTX 5090"></picture>

Four three-domain Tenerife forecasts shared one card:

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/release/img/v032_parallel_dark.png"><img src="docs/release/img/v032_parallel.png" alt="Historical v0.3.2, warm cache: four Tenerife forecasts on one RTX 5090, 5.5 s per case-forecast-hour versus 123.4 s for CPU-WRF on 3 x 4 cores"></picture>

[Original v0.3.2 measurement report](docs/release/V0.3.2.md) ·
[Scaling outlook — estimates, not measurements (historical extrapolations from v0.3.2 anchors; H100, B200, and B300 remain untested)](docs/release/V032_BEST_CASE_SCALING.md)

## Physics on the GPU

Options run at their documented scope; see the support matrix.

| Physics | Options running on the GPU | Default |
|---|---|---|
| Microphysics | 31 schemes: Kessler, Lin, WSM3–7, WDM5–7, Thompson (also aerosol-aware and hail), Morrison, Milbrandt–Yau, NSSL, Ferrier, Goddard, P3, CAM, Jensen–ISHMAEL, NTU, and more | Thompson |
| Cumulus | 15: Kain–Fritsch family, Betts–Miller–Janjić, Grell–Freitas, Grell 3D, Grell–Devenyi, Tiedtke, SAS family, Zhang–McFarlane | Kain–Fritsch (coarse domains) |
| Boundary layer | 14: YSU, MYJ, MYNN, ACM2, QNSE, BouLac, Shin–Hong, TEMF, UW, and more | MYNN |
| Surface layer | 8 | MYNN |
| Land and water | Noah-MP with its main options, RUC, SSiB; lake, urban canopy, and ocean mixed-layer models | Noah-MP |
| Radiation | RRTMG (with aerosol and scale-aware cloud fraction), RRTM, CAM, Goddard, Dudhia | RRTMG |

Every option in the table ran in at least one 24-hour GPU forecast compared
with CPU-WRF (Goddard radiation: six hours). Not every combination or option
inside nested domains is covered, and many non-default options are not yet tuned
for speed. The [support matrix](docs/release/SUPPORT_MATRIX_v0.4.4.md) gives
the status of each option. Unsupported choices stop before the run with a clear
reason.

## How we check it against WRF

We compare original Fortran WRF and `wrf_gpu` from identical inputs, checking
hourly fields on the full grid. Example tolerances are 1.5 K for 2 m
temperature, 120 Pa for surface pressure, and 1 mm for accumulated rain. Grid
and terrain fields must match exactly.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/release/v040_figures/readme_validation_dark.png"><img src="docs/release/v040_figures/readme_validation.png" alt="Hourly differences between wrf_gpu and CPU-WRF over a 24-hour, three-domain Tenerife forecast for ten fields, all far below the dotted acceptance limits"></picture>

In the v0.4.0 Tenerife example above, every field stays below a quarter of its
limit (max 2 m temperature difference: 0.09 K). For v0.4.0 this passed on
**66 physics configurations** and five Canary and Swiss cases; earlier v0.3.3
72-hour runs, including the cases that exceed the limits late in long runs, are
in the [validation report](docs/release/VALIDATION_v0.4.0.md#v033-seventy-two-hour-comparisons).

For v0.6.2, a 3-hour 9-nest check passed; multi-day 9-nest runs are not
requalified. Operational 9-nest qualification on driver 595.112 remains open.
See
[What's new](#whats-new-in-v062) and
[v0.6.2 verification details](release_notes/RELEASE_NOTES_v0.6.2.md#verification-status).

## Hardware and platform support

| Platform | Status | Notes |
|---|---|---|
| **NVIDIA RTX 5090** (Blackwell, 32 GiB, Linux x86_64, CUDA 13) | **Tested** | Sole qualification GPU (driver `595.112.07`, Ryzen 9 9950X). |
| **NVIDIA Ampere / Ada / Hopper / Blackwell** (8.0+, ≥ 12 GiB, CUDA 12/13) | **Expected (untested on v0.6.x)** | Same CUDA/XLA/Pallas stack; A100, L40S, H100, B200, B300 untested. |
| **AMD GPUs (ROCm) and Apple Metal** | **Not supported, never tested** | Uses NVIDIA PTX inline assembly; zero AMD or Metal runs. |
| **Single-domain multi-GPU** | **Not qualified; experimental, no benchmark** | [Experimental code](docs/MULTI_GPU.md) only, no benchmark. |
| **Pre-Ampere GPUs, native macOS/Windows GPU** | **Not supported** | Needs Linux x86_64 and NVIDIA 8.0+; CPU JAX for tests/tools only. |

## Install

Requires Linux x86_64, Python 3.11+, an NVIDIA Ampere or newer GPU (compute
capability 8.0+), CUDA 13 (tested; CUDA 12 via `jax[cuda12]` is untested on
v0.6.x), and WRF v4 runtime tables (`run/`).

```bash
git clone --depth 1 https://github.com/science-to-gpu/wrf_gpu.git
cd wrf_gpu
pip install "jax[cuda13]==0.10.*"
pip install -e .
export GPUWRF_WRF_ROOT=/path/to/WRF   # directory with WRF's run/ tables
```

Large microphysics tables (including Thompson) download on first use from GitHub
Releases with pinned SHA-256 checks. See the
[installation guide](https://science-to-gpu.github.io/wrf_gpu/installation.html)
for optional dependencies, containers, and offline caches.

## Quickstart

Bundled 3 km, 24-hour Swiss Alps case (15 January 2023; 42 × 42 × 44 mass
cells, Thompson, RRTMG, MYNN, and Noah-MP):

```bash
gpuwrf doctor examples/switzerland_d01
gpuwrf run --input-dir examples/switzerland_d01 \
  --output-dir runs/switzerland --domain d01 --hours 24 \
  --scratch-dir runs/switzerland_scratch
```

First runs compile for several minutes; later runs reuse the cache
([example](examples/switzerland_d01/README.md)).
For CPU asset checks, 6 WRF-oracle proofs, and 2 Thompson moist-column checks,
follow [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) (`scripts/verify_reproducibility.sh`).

## Run your own case

Bring `namelist.input`, `wrfinput_d0*`, and `wrfbdy_d01` from your usual WPS
and `real.exe` workflow, or let `gpuwrf quickstart` prepare them (step 3
above). For fixed nests, let the namelist decide the domains:

```bash
gpuwrf doctor /path/to/case
gpuwrf run --input-dir /path/to/case --output-dir runs/my_case \
  --domains-from-namelist --hours 24
```

**Nested runs.** Keep settings in `<input-dir>/namelist.input` or pass another
file with `--namelist`. Nested runs made before v0.6.1 ignored that file; rerun
them to apply it. Independent cases can share one card via
`scripts/run_parallel_cases.sh` ([multi-case guide](docs/MULTI_GPU.md)).
Single and nested runs resume from `wrf_gpu`'s own checkpoints (these cannot
restart CPU-WRF); see the [command guide](docs/release/USER_GUIDE_v0.4.3.md) and
[AI_OPERATOR.md](AI_OPERATOR.md).

## Limitations

- **Single-GPU execution and multi-GPU status.** One forecast runs on one GPU.
  Several independent forecasts can share one card; splitting one domain over
  several GPUs is [experimental](docs/MULTI_GPU.md) and not yet benchmarked.
- **Unsupported WRF features.** Not every WRF option or combination is
  supported. Moving nests, adaptive time steps, WRF-Chem, fire, and hydrology
  coupling are refused with a named reason (`opt_snf=5` on glacier points and
  groundwater option `opt_run=5` with glaciers are also refused).
- **Numerical differences and lead-time drift.** Results match CPU-WRF closely
  but not bit for bit, and differences grow with forecast length.
- **First-run compilation and cache scope.** The first run of a new grid or
  physics selection compiles for several minutes and needs extra host memory.
  Saved caches are keyed by version (`0.6.2`) and GPU architecture, so v0.6.1
  caches must be rebuilt.
- **Portability across GPU generations.** Portability checks depend on the GPU
  generation ([portability notes](release_notes/RELEASE_NOTES_v0.6.1.md#portability));
  only RTX 5090 has been qualified on v0.6.x.
- **Thompson fall-speed order.** Rain, snow, and graupel fall speeds use
  temperature and density after cloud condensation (WRF uses them before). In
  an extreme synthetic test column, rain is 0.6% higher and snow differs by up
  to 2.3% (60 s step); effect in real forecasts is not measured.
- **72-hour diagnostic and raw-field findings in v0.6.2.** Against v0.6.1 on
  three Tenerife cases, v0.6.2 improved two and was mixed on one. Open findings:
  - Raw field-limit exceedances on Tenerife `0227` 1 km (rain hours 67–72,
    vertical wind hour 69; release check `PASS`, strict raw limits `FAIL`,
    within CPU-WRF noise floor).
  - Elevated cloud-water error ratios in specific altitude bands on case `0502`
    3 km (900–1300 m, ratio 1.72) and upper-level bands (≥ 1300 m, up to 2.41
    on case `0614` 9 km) even though pooled inner-nest cloud water stayed within
    the 1.05 guard.
  - Zero graupel on `0502` 9 km hour 36 (v0.6.1 had non-zero graupel; outside
    the historical `0227` 1 km hour-72 trace graupel exception; under analysis)
    plus the historical `0227` 1 km hour-72 trace graupel class.
- **Four-nest checkpoint memory (unqualified).** Checkpoint and resume with
  four nests is not qualified; one run ran out of memory at 12 GiB host RAM.
- **v0.6.1 72-hour accuracy miss.** v0.6.1 **missed its preset 72-hour accuracy
  limit**: on one Tenerife case its errors against CPU-WRF were larger than
  v0.5.2 by a geometric mean of 4% (9 km), 16% (3 km), and 14% (1 km) (limits:
  5% per-domain geometric mean, 15% single field). Both runs passed the CPU-WRF
  noise-floor check and failed raw field and integrity checks; the cause remains
  open ([details](release_notes/RELEASE_NOTES_v0.6.1.md#verification-status)).
  In the v0.6.2 release check on the same case and with the same method, errors
  were 11% (9 km), 21% (3 km), and 11% (1 km) smaller than v0.5.2.
- **Heavy rain in long forecasts.** One 72-hour case has about 12–15% fewer
  heavy-rain cells on days 2 and 3
  ([under investigation](KNOWN_ISSUES.md#v042-heavy-rain-cells-on-the-1-km-tenerife-domain)).
- **Observation data path guard.** The optional path guard for observation data
  is ineffective in the public package; enforce your own path restrictions.

[Known issues](KNOWN_ISSUES.md) and
[v0.6.2 release notes](release_notes/RELEASE_NOTES_v0.6.2.md) list all open
items in detail.

## Release history

| Version | Highlights |
|---|---|
| v0.6.2 | WRF-aligned root boundaries, post-microphysics pressure refresh, `science-to-gpu` migration, tree < 442 MB; 72-hour check `PASS` (raw limits `FAIL` on 1 km in hours 67–72; no speed gain) |
| v0.6.1 | Warm starts for shorter inputs, hypsometric and first-call cloud fixes, nested namelist selection, revised kernels; missed its 72-hour accuracy limit |
| v0.6.0 candidate | WRF pressure and cloud-fraction fixes, quicker kernels, nested namelist binding |
| v0.5.0–v0.5.2 | WRF-clock SST and nudging, opt-in MYNN restart controls, experimental bare-ground roughness control with grid-locked files, branch series, stochastic physics in nests, AFWA wind maximum |
| v0.4.0–v0.4.6 | Over 80 WRF 4.7.1 physics options (66 configurations checked), two-way nesting, nudging, ensembles, shortwave/emissivity fixes; 72-hour gates passed with disclosed exceptions (graupel trace) |
| v0.3.2 | Historical speed benchmarks shown above |

See the [changelog](CHANGELOG.md) and [release notes](release_notes/README.md).

## Citing

If you use `wrf_gpu` in your work, please cite both the software and WRF itself:

```bibtex
@software{wrf_gpu,
  title   = {wrf_gpu: a GPU rewrite of the WRF ARW model in JAX},
  author  = {{wrf_gpu contributors}},
  year    = {2026},
  version = {0.6.2},
  url     = {https://github.com/science-to-gpu/wrf_gpu}
}
```

Skamarock, W. C., and co-authors, 2019: *A Description of the Advanced Research
WRF Model Version 4.* NCAR Technical Note NCAR/TN-556+STR,
doi:10.5065/1dfh-6p97.

## Get involved

Questions, bug reports, and independent validation on your own cases are welcome
as [GitHub issues](https://github.com/science-to-gpu/wrf_gpu/issues) (include
namelist, input source, version, and output cadence). See
[CONTRIBUTING.md](CONTRIBUTING.md); changes to the numerics need a comparison
with CPU-WRF, and speed-ups need matched timings.

## License

The project's own code is released under the [MIT License](LICENSE). Some files
keep their upstream terms: AER's RRTMG/RRTM code and data may not be sold; NCAR
MMM physics translations carry NCAR's BSD 3-Clause notice; WRF-derived material
carries the UCAR public-domain notice. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). WRF® is a registered
trademark of UCAR.
