# v0.6.0 — WRF pressure and cloud fixes, with less work on the GPU

The acoustic solver now uses the hypsometric option from your namelist.
For supported cold starts with hydrometeors, the first RRTMG call uses
WRF's cloud fraction. Nested runs also honor a separate `--namelist`
through initialization and stepping.

[Known issues](../KNOWN_ISSUES.md) · [v0.5.2 release notes](RELEASE_NOTES_v0.5.2.md)

## What runs by default

| Change | Where it helps |
|---|---|
| Hypsometric pressure | The acoustic calculation uses the selected WRF hypsometric option. |
| Scheduled SST and prescribed LAI | Native auxinput4 runs use WRF's clock and require the coupled Noah-MP path. Unsupported combinations fail at setup. |
| Noah-MP root coupling | Eligible root domains use a smaller compiled path between the land-surface solver and dynamics. |
| Boundary tiles | The GPU update uses smaller tiles at the domain edges. |
| Scalar update | Eight transported moisture species share a stacked Runge–Kutta update. |
| Thompson microphysics | The kernel skips work where there is no active microphysics to compute. |
| Tables and cloud mask | Thompson lookup tables are passed as operands and RRTMG builds the McICA mask in one fused operation. |
| Kernel cleanup | Simpler pressure and moisture-check expressions reduce compiled instruction count in selected kernels. |
| Startup radiation | Eligible cold starts without a lead-zero history frame skip the initial radiation call. Restart, branch and lead-zero output runs still take the original startup path. |
| First RRTMG cloud fraction | The first call follows WRF for the supported Thompson, RRTMG and MYNN cloud combinations. Cold starts without hydrometeors retain the existing result. |

## Opt-in and deferred work

- **Fused acoustic stages** remain available with
  `GPUWRF_ACOUSTIC_B4=1`. On the tested RTX 5090 compile the enabled path
  used 432 bytes of per-thread stack in one root kernel, above the release
  limit of 256 bytes.
- **Pre-dispatch inspection.** With `WRF_K1_PRESTEP_DIR` enabled, a cold start
  stops before the first step: the gate compares the compiled step program with
  its exported copy, and the export uses a different serialized format, so the
  identity check fails. Warm starts and runs without the gate are not affected.
  A fix is planned for v0.6.1.
- **Straight-step execution (B1)** stays out. Warm 24-hour repeats resolved
  no speed gain and peaked about 24% higher in device memory.
- **Eager initialization cache (B5)** stays out. Its measured gain with
  a warm JAX cache was 0.3–1.3 seconds per start. The separate startup
  radiation change above ships in this release.

## Speed, memory and compile time

We ran two pairs of three-hour forecasts per case on the same RTX 5090.
v0.5.2 ran first in each pair. Each version used its own warm cache, mounted
as a read-only lower layer with a fresh writable overlay per run. Stepping
uses the median interval between hourly root outputs. Peak GPU memory and
peak host RSS are for the model process.

| Case and metric | v0.5.2 runs | v0.6.0 runs | N/O | Repeat spread S | Upper bound | Result |
|---|---:|---:|---:|---:|---:|---|
| Canary Islands 9/3 km, stepping (s) | 3.075 / 2.971 | 3.005 / 2.773 | 0.956 | 8.0% | 1.036 | no resolved change |
| Canary Islands 9/3 km, peak GPU memory (MiB) | 3,898 / 3,898 | 2,988 / 2,988 | 0.767 | 0.0% | 0.767 | resolved decrease (−23%) |
| Canary Islands 9/3 km, peak host RSS (KiB) | 4,810,068 / 5,073,760 | 5,452,768 / 5,413,344 | 1.099 | 5.3% | 1.153 | resolved increase (+10%) |
| Tenerife 9/3/1 km, stepping (s) | 5.704 / 5.378 | 4.918 / 5.782 | 0.966 | 16.2% | 1.127 | no resolved change |
| Tenerife 9/3/1 km, peak GPU memory (MiB) | 5,202 / 5,202 | 4,462 / 4,462 | 0.858 | 0.0% | 0.858 | resolved decrease (−14%) |
| Tenerife 9/3/1 km, peak host RSS (KiB) | 5,841,432 / 5,841,800 | 6,672,364 / 6,802,756 | 1.153 | 1.9% | 1.173 | resolved increase (+15%) |

N/O is the ratio of the two version medians. S is the larger relative spread
across repeats. A decrease is resolved when N/O + S is below 1. An increase
is resolved when N/O − S is above 1. The stepping interval crosses 1 in both
cases, so neither resolves a speed change.

### Single cold-start measurements

With a fresh cache in each run, the first model step finished **20.3% sooner**
for the Canary Islands (442.29 → 352.47 s) and **0.6% sooner** for Tenerife
(644.42 → 640.62 s). The sum of instrumented compiler-call durations fell
**13.9%** in the Canary Islands case and rose **1.3%** in Tenerife. Each
comparison has one run per release. The compile-call totals are diagnostic.
The tests did not alternate the releases in repeated runs. We have no
general compile-wall comparison.

## Portability

Tested on an RTX 5090 (sm_120) and a GeForce GTX 1080 Ti (sm_61).
The GTX 1080 Ti compiled and ran v0.6.0 with CUDA 12 on an unsupported
opt-in path. That setup requires `GPUWRF_PRE_AMPERE_KERNEL_CALL=1` and
`GPUWRF_ALLOW_UNSUPPORTED_GPU=1`. The two-domain Canary Islands run also
used `GPUWRF_MIN_FREE_VRAM_GIB=8`.

The release cache is specific to its device and software environment.
A new environment builds its own programs on first use.

## Release checks

Six warm startup checks against the sealed CUDA bundle loaded the stored
step programs for the Canary Islands, Tenerife and nine-domain cases
without compiling a step program.

The full release validation report and the Swiss comparison with CPU-WRF
will follow. Status as of 1 December 2026. The [Swiss Alps example](../examples/switzerland_d01/README.md)
is a runnable demo. The frozen v0.6.0 executable produced finite lead-zero
and first-hour history files on an RTX 5090.

## Known differences from CPU-WRF

These differences remain open. Their effects at stations after 24 or
72 hours have not been measured individually.

- **Pressure after microphysics (D1).** WRF diagnoses pressure again
  after microphysics. This release refreshes it when carrying the
  finished stage forward.
- **Acoustic divergence memory (D2).** On a specified root domain the
  first acoustic stage carries the previous timestep's external-mode
  divergence memory into the next step. WRF resets it to zero. In the
  dry 9 km root oracle, deep-interior column mass after the first stage
  of step 2 differed by 2.28 Pa max and 0.169 Pa RMS against vector-math
  WRF, whose round-off bounds were 0.13 and 0.0271 Pa. Against the
  matching scalar WRF build the differences were 2.30 and 0.169 Pa,
  with bounds of 0.121 and 0.0266 Pa. The peak largely subsided by
  step end. The scalar-reference RMS remained just above its bound
  at 0.01668 versus 0.01659 Pa. Nests already reset this memory.
- **Geopotential time level (D3).** At Runge–Kutta stages 2 and 3 the
  acoustic vertical-velocity solve uses geopotential from the start
  of the step. WRF uses the current stage value. The direct difference
  at the end of stage 3 was 0.0012 m²/s² RMS per step (about 0.12 mm
  of geopotential height). In the upper levels it was 0.0021 m²/s²
  (about 0.21 mm), around one sixth of the WRF round-off band there.
- **Specified root boundary timing (E1).** The outermost specified root
  ring is advanced one root timestep ahead of WRF.
- **Dry root boundary interpolation (E3).** Dry fields are interpolated
  as decoupled values. WRF interpolates mass-coupled values and then
  divides by the mass at that time. Both agree at the boundary record
  times. At the midpoint of the checked six-hour interval the
  potential-temperature difference reached 0.0026 K, with a wind
  difference estimated at about 0.006 m/s. The root's first-stage and
  final pins for water vapour already use coupled records.

- **RRTMG shortwave.** The default uses PIFM (`kmodts=2`), as in stock
  WRF 4.7.1. With `GPUWRF_RRTMG_SW_REFTRA_WRF` or either SW/LW fusion
  flag off, legacy and diagnostic runs use Eddington two-stream
  (`kmodts=1`). This differs from stock WRF and can occur with
  `GPUWRF_FAST_DEFAULTS=0`. A fix is planned for v0.6.1.

## Upgrading

Rebuild saved executables for v0.6.0. The AOT cache directory includes the
model version. Existing WRF input and history formats still apply.

LETKF receipts now use the `letkf.*` schema IDs in place of `a1_da.*`.
This affects guarded-session receipts, observation-error tables and V5
scoring reports. Readers that match the schema ID need the new prefix.
