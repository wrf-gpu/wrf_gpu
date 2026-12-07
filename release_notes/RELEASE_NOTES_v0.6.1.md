# v0.6.1 — Warm-cache reuse for shorter scheduled inputs

v0.6.1 fixes a startup compile triggered by the number of records in a
scheduled lower-boundary input file. It carries forward the pressure and
first-call cloud fixes, nested namelist selection and updated kernels
from the [v0.6.0 candidate](RELEASE_NOTES_v0.6.0.md).

## Scheduled surface input and warm replays

The auxinput4 reader creates its activation steps on the host as an
`int32` NumPy array and transfers it directly to the GPU with
`jax.device_put(np.asarray(steps, dtype=np.int32))`. The shape-specific
JAX conversion is removed from startup. Input timestamps, selected
records and activation values stay the same.

The v0.6.0 release replay on the real 48-hour three-domain
Tenerife input used nine auxinput4 records per domain. The warm process
compiled one new `jit_convert_element_type` program for a nine-element
`int32` array. The counted release replay failed both the cross-date warm
check (RW2) and the multi-case replay check (RW4). Publication of v0.6.0
was held. That finding prompted the v0.6.1 fix. Both checks still require
zero new compiles on the counted replay.

## Verification status

**72-hour CPU-WRF comparison: FAIL.** v0.6.1 missed the preset limit and was accepted by the project owner for this release. The cause of the larger errors remains open.

In CPU loader checks on the real 9- and 13-record inputs, each original
case compiled one conversion and each fixed case compiled zero. The
activation arrays and loaded fields matched byte for byte. The v0.6.0
candidate benchmark numbers describe that candidate.

- **Result: GPU rehearsal.** The uncounted rehearsal passed. Cold compilation, strict compiled-program inspection and the Joint Sealer passed. All three warm replays used the expected executables and compiled zero new programs. The warm replay on the cold-run input produced byte-identical history files.
- **Earlier rehearsal.** Bundle sealing failed. Cold compilation and strict compiled-program inspection passed. The stock sealer rejected the sibling autotune directory, so the warm replays did not run.
- **Result: qualification chain.** The counted qualification passed the cold-program checks, both prime stages, joint bundle sealing and strict warm startup checks.
- **RW1.** The warm replay reproduced the cold-run history files byte for byte on the production, Tenerife and Swiss cases.
- **Result: RW2 (48-hour Tenerife input).** The 48-hour Tenerife input used nine records and reused the sealed programs with zero new compiles.
- **Result: RW4 (three Tenerife issues).** The three Tenerife issues used 9, 13 and 13 records. All three reused the sealed programs with zero new compiles.
- **Result: Swiss comparison (24 hours).** The counted 24-hour forecast passed the D6 field comparison against CPU-WRF and the output integrity check.
- **Production qualification: K1 (Way B).** K1 Way B on NVIDIA driver 595.112 remains open. This release does not claim qualification for ALISIOS Nightly. That service continues to use its existing kernel. The nine-domain cold, warm and twin production checks will be reported separately.

### 72-hour Tenerife qualification (RW3)

After the failed CPU-WRF comparison was reported to the project owner, the release team recorded the owner's decision to proceed with the available evidence. The release rule changed after the
timing and scientific results available at the time had been seen. The
original plan called for a complete old, new, old, new block of 72-hour
warm runs. All five attempts were invalid as complete blocks. The unpublished
v0.6.0 candidate had no completed RW3 run.

| Attempt | Why the block stopped |
|---|---|
| 1 | The integrity check flagged a known trace of graupel. The scoring workflow lacked the disclosure path for that case. |
| 2 | The process guard stopped on an unrelated process with an oversized command line. Before the run, one assigned CPU core was only 42% idle, and the run continued by explicit decision. |
| 3 | The output readback used an outdated 13:30 UTC cutoff. The outer launcher differed from the reviewed setup. The model still ran in its expected guarded scope. |
| 4 | The output readback used the same outdated cutoff. Storage remained above its limits. |
| 5 | The host entered hibernation during the output checks. The network filesystem reported changed file identifiers after it resumed, and the output check stopped. |

Attempts 3 and 5 produced complete scientific evaluations of the new version.
The [historical v0.6.0 speed and memory table](RELEASE_NOTES_v0.6.0.md#speed-memory-and-compile-time)
comes from a separate three-hour warm-cache benchmark on an RTX 5090.

#### Time and memory on the recorded runs

O is v0.5.2 and N is v0.6.1. All ten model runs covered 72 hours on an RTX
5090 with warm caches and no new compiles. The host was under variable
load and wrote forecast files to network storage. Times include
synchronization and I/O waiting. The archived timers cannot isolate pure
stepping time. Peak GPU memory is for the model process and peak host
memory is its resident set size (RSS).

| Attempt | Run | Time to recorded model end (s) | Time to last outer-domain file (s) | Peak GPU memory (MiB) | Peak host RSS (GiB) |
|---|---|---:|---:|---:|---:|
| 1 | O1 | 651.8 | 650.7 | 5,330 | 6.251 |
| 1 | N1 | 612.5 | 611.1 | 4,494 | 6.530 |
| 2 | O1 | 630.6 | 629.7 | 5,362 | 6.249 |
| 2 | N1 | 713.2 | 712.3 | 4,462 | 6.538 |
| 3 | O1 | 619.3 | 618.1 | 5,426 | 6.236 |
| 3 | N1 | 689.5 | 688.5 | 4,462 | 6.539 |
| 3 | O2 | 712.5 | 711.7 | 5,554 | 6.255 |
| 4 | O1 | 690.9 | 690.1 | 5,458 | 6.155 |
| 5 | O1 | 772.9 | 771.3 | 5,394 | 6.244 |
| 5 | N1 | 769.6 | 768.5 | 4,462 | 6.689 |

| Attempt | N1/O1 at recorded model end | N1/O1 at last outer-domain file |
|---|---:|---:|
| 1 | 0.940 | 0.939 |
| 2 | 1.131 | 1.131 |
| 3 | 1.113 | 1.114 |
| 5 | 0.996 | 0.996 |

Across the six old-version runs and four new-version runs, the arithmetic
mean time to the recorded model end rose **2.44%** (9.440 to 9.670 seconds per forecast
hour). The pooled median rose **4.47%** (9.324 to 9.741 seconds). These are
descriptive summaries of the available runs. The timer ends before sampler
shutdown, telemetry writes and process exit. The median forecast-loop time
rose **4.08%**, from **8.898 to 9.261** seconds per forecast hour, including
I/O and synchronization. These measurements establish no speed gain.
Median peak GPU memory fell **17.52%** (5,410 to 4,462 MiB) and median peak
host RSS rose **4.68%** (6.246 to 6.538 GiB) for the same six old and four
new runs. The shared-host conditions limit comparisons beyond this sample.

#### Comparison with CPU-WRF over 72 hours

The release decision uses one pair from attempt 3 on one three-domain
Tenerife case, with identical inputs and the same original CPU-WRF reference.
The rule was set before the old-version errors were opened, with the
new-version results already known. It compares pooled root-mean-square
error on the same finite cells and 73 hourly outputs per domain, including
the initial output. The geometric mean of the nine error ratios in each
domain must be at most 1.05 and every individual ratio at most 1.15.
These are practical tolerances for one pair. This comparison cannot
establish statistical equivalence or unchanged errors in every field.
The new run must also meet the existing field and output integrity rules,
including the documented hour-72 graupel exception. Attempt 5 is separate
supporting evidence.

The measured comparison used the prespecified fields and tolerance limits.

Geometric mean error ratios were **1.042** in d01, **1.160** in d02 and **1.136** in d03. The preset limit was 1.05 per domain. **27 of 27 ratios were above 1.00** and eight exceeded the individual limit of 1.15. The largest was **1.291** for 10 m grid-relative U-wind component (U10) in d02.

| Domain | Field | Units | v0.5.2 RMSE | v0.6.1 RMSE | N/O |
|---|---|---|---:|---:|---:|
| d01 | T2 | K | 0.0464579138 | 0.0497099479 | 1.069999572 |
| d01 | Q2 | kg kg-1 | 2.37560735e-05 | 2.41740839e-05 | 1.017595941 |
| d01 | U10 | m s-1 | 0.0350567394 | 0.0381710785 | 1.088837100 |
| d01 | V10 | m s-1 | 0.0477260701 | 0.0503970426 | 1.055964645 |
| d01 | PSFC | Pa | 0.599521233 | 0.604875796 | 1.008931398 |
| d01 | T | K | 0.0138453918 | 0.0141507464 | 1.022054605 |
| d01 | QVAPOR | kg kg-1 | 1.70258209e-05 | 1.72658353e-05 | 1.014097084 |
| d01 | U | m s-1 | 0.0194471744 | 0.0203900521 | 1.048484043 |
| d01 | V | m s-1 | 0.0207811381 | 0.0218556026 | 1.051703835 |
| d02 | T2 | K | 0.0459018408 | 0.0482635522 | 1.051451343 |
| d02 | Q2 | kg kg-1 | 4.46505652e-05 | 4.86127909e-05 | 1.088738534 |
| d02 | U10 | m s-1 | 0.242477691 | 0.313092667 | 1.291222569 |
| d02 | V10 | m s-1 | 0.215526784 | 0.258971637 | 1.201575192 |
| d02 | PSFC | Pa | 1.62242496 | 1.97361621 | 1.216460708 |
| d02 | T | K | 0.0363878806 | 0.0404103697 | 1.110544746 |
| d02 | QVAPOR | kg kg-1 | 4.2673377e-05 | 4.7369747e-05 | 1.110053864 |
| d02 | U | m s-1 | 0.120184154 | 0.1476945 | 1.228901603 |
| d02 | V | m s-1 | 0.115090913 | 0.133768552 | 1.162285954 |
| d03 | T2 | K | 0.114692588 | 0.126970229 | 1.107048251 |
| d03 | Q2 | kg kg-1 | 9.63140593e-05 | 0.000110608872 | 1.148418751 |
| d03 | U10 | m s-1 | 0.405445546 | 0.511043074 | 1.260448116 |
| d03 | V10 | m s-1 | 0.449649785 | 0.532248052 | 1.183694666 |
| d03 | PSFC | Pa | 4.85141989 | 5.35933376 | 1.104693859 |
| d03 | T | K | 0.0854922559 | 0.0911444658 | 1.066113706 |
| d03 | QVAPOR | kg kg-1 | 7.79499414e-05 | 8.26044253e-05 | 1.059711191 |
| d03 | U | m s-1 | 0.214552538 | 0.252639902 | 1.177519988 |
| d03 | V | m s-1 | 0.247240589 | 0.280213211 | 1.133362493 |

Time bands use pooled errors per field on the same cells and leads. Each range covers the nine decision fields for that domain.

| Domain | Forecast hours | N/O range | Largest ratio |
|---|---|---:|---|
| d01 | 1–24 | 0.968–1.022 | PSFC (1.022) |
| d01 | 25–48 | 0.962–1.120 | U10 (1.120) |
| d01 | 49–72 | 1.004–1.101 | T2 (1.101) |
| d02 | 1–24 | 0.980–1.100 | U10 (1.100) |
| d02 | 25–48 | 1.005–1.125 | U10 (1.125) |
| d02 | 49–72 | 1.064–1.415 | U10 (1.415) |
| d03 | 1–24 | 0.954–1.034 | U10 (1.034) |
| d03 | 25–48 | 0.945–1.028 | V10 (1.028) |
| d03 | 49–72 | 1.085–1.294 | U10 (1.294) |

The A3 field comparison passed for both runs. Both runs had raw D6 and output integrity failures. The disclosed graupel exception for the new run is described below. The error ratios describe one case and one pair. Late divergence is visible in the time bands. Its cause remains unknown.

**Follow-up context from a CPU-WRF twin.** After seeing the result, we compared the errors with those between two 72-hour CPU-WRF forecasts of the same case, one with an initial temperature perturbation of one floating-point unit. Across eight available fields, the v0.6.1 errors were 0.95–0.99 times the CPU-WRF twin differences on d02 and 0.94–1.01 times on d03. The v0.5.2 errors were smaller than those twin differences on both domains. On d01, several errors from both GPU builds exceeded the twin differences. The twin archive contains no comparison for 2 m humidity. This single-pair follow-up describes trajectory variability. The preset comparison still failed, and the cause of the increased error remains open.

The archived GPU runs from v0.4.4 through v0.5.2 used the same 219
original CPU-WRF reference files. v0.6.1 exceeded the highest archived
error in **16 of 27** field and domain comparisons: **0 in d01, 7 in d02
and 9 in d03**. That range includes changes between versions. The two
available 72-hour runs of the same v0.5.2 build agreed in all 27 values,
and both had lower errors than v0.6.1 across those comparisons. An
independent 72-hour cold-compilation comparison is unavailable.

#### Graupel on the innermost domain

In attempt 3, CPU-WRF produced trace graupel at hours 67, 69, 70, 71 and 72.
Both CPU-WRF and the v0.6.1 GPU run had traces at hours 69 and 70.
At hours 67 and 71, CPU-WRF had one and nine positive cells,
respectively, with maxima of 3.03 × 10⁻¹² and 1.31 × 10⁻¹¹ kg/kg.
At hour 72, CPU-WRF had three positive cells with a maximum of
6.58 × 10⁻¹² kg/kg. The GPU result was zero at all three hours.
The new run's raw output-integrity result was FAIL. Its output-integrity
result is recorded as `PASS_DISCLOSED` for d03 QGRAUP at hour 72.
The new run's A3 field score was PASS. The frozen O/N comparison was FAIL.

## Known issues

**What the bundle check covers.** K0 checks how a forecast starts from a
prepared bundle. The v0.6.1 K0 check uses the bundle loader shipped with
the product for the first time. The v0.6.0 candidate used a separately installed test loader, so its
K0 evidence covered the normal product launch indirectly.

**Opt-in pre-dispatch inspection on a cold cache.** With
`WRF_K1_PRESTEP_DIR` enabled, startup can stop before the first forecast
step. The gate compares the executable's in-memory serialization with
the file written by the export path. Those bytes can differ because the
file uses another serialization format.

The attempted cold-start attestation fix was reverted. In a targeted
GPU diagnostic, the production export and reload of the longwave and
shortwave radiation initialization programs preserved result bytes and
kernel identities. The optimized program text differed only in the order
of JSON keys in backend configuration. The strict text comparison
rejected that equivalent representation. The revert restores the
v0.6.0 candidate's pre-dispatch and executable loading code.

The qualification workflow (Way B) uses the normal path for the cold
case and its comparison, inspects the stored GPU programs after the run
and then uses the strict in-process inspection on the warm replay.
See [Known issues](../KNOWN_ISSUES.md#v061).

**Stock bundle sealer.** The in-tree sealer rejects the standard layout
with per-fusion autotune files beside the executable cache. The v0.6.1
release build uses the Joint Sealer to include both directories.
Integrating joint sealing into the in-tree tool is planned for v0.6.2.

The v0.6.0 candidate notes anticipated fixes for cold pre-dispatch
inspection and the RRTMG shortwave `kmodts` path. Both issues remain
open in v0.6.1. The default uses PIFM (`kmodts=2`). Legacy or diagnostic
paths can use Eddington two-stream (`kmodts=1`) with shortwave
reflectance or a radiation fusion flag switched off.

**Public repository and tests.** This release uses a smaller public repository. The public tree omits internal validation records and 24 test modules that could not be loaded without private reference files or a private-only test interface. The omitted modules remain in the private repository. Older public tags retain their original contents. Some remaining tests need reference files or a WRF checkout that are not part of the public tree and will skip or fail without them. Static inspection identified 31 retained test modules with references to missing inputs or an omitted test helper.

**Test coverage across the two source trees.** The qualification assigns 11 modules to the public tree and 15 to the private tree with its reference files. One of the 11 public modules, the Goddard microphysics parity test, is skipped entirely because its reference data is in neither tree. One private module checks the setup of a historical internal run and cannot run in the public tree. The private and public source trees differ in comments, documentation strings, some path and schema strings, and the configuration of the observation-data access guard. The private test results apply to the private code and fixtures.

## Portability

The RTX 5090 qualification host moved from NVIDIA driver 595.99 to
595.112.07. The RW3 comparison uses the same kernel driver and user-space
libraries for both versions. The earlier K1 cold-smoke result used
595.99.

Compiled caches are specific to the model version, GPU architecture
and software environment.

## Upgrading

Rebuild saved executables for v0.6.1. The AOT cache key includes the
model version. Existing WRF input and history formats still apply.
