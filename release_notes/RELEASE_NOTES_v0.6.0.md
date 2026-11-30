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
- **Pre-dispatch inspection** is opt-in through `WRF_K1_PRESTEP_DIR`. It
  lets an external checker inspect the native executable before the first
  step. This release's check of the hook uses the CPU path.
- **Straight-step execution (B1)** stays out. Warm 24-hour repeats resolved
  no speed gain and peaked about 24% higher in device memory.
- **Eager initialization cache (B5)** stays out. Its measured gain with
  a warm JAX cache was 0.3–1.3 seconds per start. The separate startup
  radiation change above ships in this release.

## Speed, memory and compile time

Matched v0.5.2 and v0.6.0 runs on the same RTX 5090 use the same inputs,
host CPU allocation and output cadence. Stepping time covers the main
loop. Wall time includes startup and the final output. Cold compilation is
timed from process start until the first root step returns, with one pair
per case. Warm readiness runs from process start to first dispatch.

| Case and metric | v0.5.2 → v0.6.0 |
|---|---|
| Canary Islands 9/3 km, warm stepping per forecast hour | ‹Part C Canary stepping % and timings› |
| Canary Islands 9/3 km, warm wall per forecast hour | ‹Part C Canary wall % and timings› |
| Tenerife 9/3/1 km, warm stepping and wall per forecast hour | ‹Part C Tenerife stepping and wall % and timings› |
| Peak GPU memory and host RSS on warm runs | ‹Part C peaks and % by case› |
| Warm readiness | ‹Part C readiness % and timings by case› |
| Canary Islands and Tenerife cold compilation | ‹Part C compile % and timings by case, plus cold peak RSS› |

## Portability

‹Final sm_61 confirmation on GTX 1080 Ti with CUDA 12 and stock Triton.
Report cold/warm Swiss 1 h and Canary Islands 9/3 km 3 h, finite outputs
and exact history bytes on replay.›

## Release checks

‹Original CPU-WRF Swiss 24 h and WN3 Tenerife 72 h, output integrity,
warm and cross-date replays, strict executable scans and bundle replay
results for the frozen release.›

‹Swiss Alps example refresh after the 24-hour A3 comparison against
original CPU-WRF. Link the updated demo and its 25-pair evidence.›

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
