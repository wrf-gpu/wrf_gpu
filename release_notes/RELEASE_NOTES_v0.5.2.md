# v0.5.2 — WRF-clock inputs and restart controls

v0.5.2 checks scheduled SST and nudging input against the WRF clock before
stepping. It also adds research controls for selecting where grid nudging
acts and for handling MYNN turbulence fields at a restart. The research
controls are off by default.

[Known issues](../KNOWN_ISSUES.md) · [Decision and evidence summary](../docs/release/evidence/v052/MANAGER_DECISIONS.md) · [v0.5.1 release notes](RELEASE_NOTES_v0.5.1.md)

## What changes

- **Scheduled SST and nudging input.** Auxinput4 (SST), auxinput9 (surface
  analysis) and auxinput10 (grid analysis) follow WRF's domain clock,
  timing defaults and forward record selection. A missing timestamp at a
  scheduled read fails at setup. Existing aligned files preserve their
  selected inputs. [M] A 54-second root timestep first reaches an hourly
  alarm at 3,618 s. A record labelled 3,600 s is refused there. The CPU
  checks also cover a 50-second outer timestep and an exact 50/3-second
  inner timestep, plus the inclusive end-hour cutoff.
- **MYNN restart experiments.** Opt-in native import carries the supported
  held MYNN moments from an original WRF restart. A checkpoint branch can
  preserve or neutralize selected subgrid fields. The supported standalone
  RRTMG import also restores held ozone for the existing radiation
  cadence. These paths have focused CPU checks against original WRF
  savepoints. Their coupled GPU and station validation is pending.
- **Masked grid nudging.** Opt-in root-domain controls accept a static
  support mask or restrict nudging to the north and east inflow region
  above the current MYNN boundary-layer height plus 300 m. The controls
  are for experiments. The release's default forecast comparisons use them off.

## Portability

The release measurements use a single NVIDIA RTX 5090 and the CUDA path.
The inherited portability scope and compile-only checks are described in
the [v0.5.0 notes](RELEASE_NOTES_v0.5.0.md#portability-compile-checked-not-validated).

## Release checks

The model pin is `0eb7087db182`. Original CPU-WRF provides the forecast
fidelity reference. Matched GPU runs provide version and cache comparisons.

| Check | Measured result and scope |
|---|---|
| Default program identity | [M] The two v0.5.2 bundles before and after the B4 coverage fix preserve all 42 physical AOT blobs and metadata. The 21 distinct AOT program/HLO pairs match v0.5.1, including both WN3 stepping programs. |
| RW1 warm cache | [M] PASS. Three 3-hour replays match the cold history files byte for byte, with zero new compiles. Swiss 24 h and WN3 72 h match their short-run prefixes. |
| RW2 and RW4 bundle replay | [M] PASS. WN3 0502, 0614 and 0227 with 48-hour input replayed from the sealed bundle with zero new compiles. The standard WN3 arms shared one sealed key per stepping program. The `icloud=0` cross-date replay also reused its own sealed keys. |
| Swiss 24 h | [M] PASS against original CPU-WRF, with output integrity passing for 25 paired frames. |
| RW3 72 h WN3 Tenerife 9/3/1 km | [M] PASS_DISCLOSED. All 219 frames paired with original CPU-WRF. The frozen floor rule has six floor-limited rows, all d03 accumulated grid-scale rain RMSE at leads 67–72, with zero real failures. The sole output-integrity flag is the final-frame graupel trace below. |
| RW3 timing and memory | [M] Timing PASS_DISCLOSED under the stated sample limits below. Recorded 24-hour cohort mean size ratios were 1.00044× for host RSS and 1.00406× for model-process peak GPU memory. |
| Same-session compile control | [M] PASS at 0.99130× v0.5.1, under the 1.10 limit. Both B1 replays had zero new compiles and matched their own A3 outputs byte for byte. |
| Compiled resources | [M] Stack, native-call and flagged-fusion checks passed within the accepted compact AOT metadata class. The raw scanner reports INCOMPLETE for that metadata. |

### Same-session compile time

The two versions alternated by phase under one GPU lock, using separate
empty caches and the same Swiss, PROD and WN3 inputs. The compile proxy is
the 3-hour WN3 A3 cold model wall minus B1 warm model wall.

| [M] Version | A3 cold | B1 warm | Cold minus warm |
|---|---:|---:|---:|
| v0.5.1 | 522.110 s | 36.005 s | 486.106 s |
| v0.5.2 | 518.046 s | 36.168 s | 481.878 s |

The release comparison ratio is 0.991303. The earlier cross-session
comparison was 620.059 versus 522.576 s, or 1.18654×. The matched control
cleared that stop. The earlier runs differed in host load and autotune
payloads, and the individual causes of the elapsed difference were not
isolated. In the matched control the sampled foreign compute peak was
0% SM. Desktop peaks included 11% for the compositor and 10% for the shell.

### Desktop load during RW3 timing

[M] The pooled d03 stepping-median ratio was 0.9984× on the full
three-pair cohort. Desktop load samples of 11–13% SM affected N2, O2, O3
and the separate N72 arm. Removing affected 24-hour arms leaves two
candidate arms and one control. Its descriptive ratio is 1.00009×. The
clean subset falls short of the preregistered two-per-side requirement,
so the timing disposition carries that disclosure. N72 remains part of
the CPU-WRF fidelity comparison.

### Final-frame graupel trace

[M] On d03 at lead 72 h, GPU QGRAUP is zero and original CPU-WRF ranges
from zero to 6.5775e−12 kg/kg. The same trace class was disclosed in
v0.5.0 and v0.5.1. The cause remains open. The six floor-limited RAINNC
rows are a separate finding, with CPU-WRF twin error divided by the GPU
difference ranging from 0.783 to 0.950.

## Known issue with separate namelists in nested runs

This issue is confirmed in v0.5.0 through v0.5.2 (earlier releases not yet
checked). The nested model reads case settings from
`<input-dir>/namelist.input`. The CLI validates a separate `--namelist`.
The nested model ignores that file for physics, FDDA, radiation
cadence, history cadence and the model clock. Some settings resolved
by the CLI, such as forecast duration, can still take effect. Put all
namelist settings in the case file. `--runtime-parameters` is applied
separately. A fix is planned for v0.5.3.

## Upgrading

- Use v0.5.2 compile caches. Bundle keys are versioned.
- When an auxiliary file is refused, check its labels and per-domain
  timing against the WRF run's actual alarm times. An active delayed
  auxinput4 begin currently receives an explicit setup refusal.
- Keep opt-in nudging and restart results within their checked scope.
  Production Nightly adoption is a separate qualification.
