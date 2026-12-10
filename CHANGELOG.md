# Changelog

All notable changes to wrf_gpu are recorded here. This file is a concise index;
each release has full, honest release notes in `RELEASE_NOTES_v<version>.md`.
Versions follow a 0.x pre-1.0 line (the v1.0.0 target is a complete, validated
WRF v4 GPU port — see `PROJECT_PLAN.md`).

The format is loosely based on [Keep a Changelog](https://keepachangelog.com/).

## [0.6.2] — 2026-12-10

- Align outer-domain boundary stepping and pressure updates with CPU-WRF: stage-consistent initial pressure/density, substep-walked outer-domain boundary clock, coupled outer-domain boundary relaxation and end-of-step pinning, and interior post-microphysics pressure refresh.
- Improve 72-hour match against CPU-WRF relative to v0.6.1 on 2 of 3 Tenerife cases (`0227` and `0502`, inner-domain errors down ~10%) with the third mixed (`0614`: 1.4% lower overall on 3+1 km, 2.1% higher on 1 km; pooled inner-nest cloud water <= 1.039 vs. 1.05 guard; GPU-vs-CPU-WRF only, no station-skill claim).
- Migrate repository, documentation, GitHub Pages, and runtime asset URLs to `science-to-gpu/wrf_gpu`, and bump `requires-python` to `>=3.11`.
- Reduce the uncompressed checked-out working tree below 442 MB (measured: `440.16` MB vs. `750.87 MB` in v0.6.1) by archiving 1,463 historical v0.3.3 evidence gallery files (`302.68 MB` uncompressed) to a pinned GitHub Release tarball (`239.53` MB) and removing 19 unreferenced/retired PNGs without rewriting git history.
- Fix the public CPU reproducibility script (`scripts/verify_reproducibility.sh`, incomplete in earlier public versions): restore the missing Tier-2 drivers and 21 vendored WRF savepoints (6 WRF-oracle CPU proofs plus 2 Thompson moist-column checks, all exiting non-zero on numerical failure), unify `pip install -e ".[dev]"` and checkout-tied `PYTHONPATH="$PWD/src" python3 -m gpuwrf.assets fetch` for the three pinned Thompson tables, remove broken `scripts/community_validation.sh`, and note classic RRTM LW requires a pristine WRF checkout. The Thompson closure check keeps its `0.1%` limit on the column where pristine WRF 4.7.1 closes (`7.85e-5` vs. WRF `7.79e-5`), while the original extreme mixed-phase column compares total water residual against pristine WRF 4.7.1 (`2.626%`, because WRF's own Thompson rain limiter creates the same water there).
- Release GPU qualification on RTX 5090 (final sealed `0.6.2` bundle): compiled-kernel check, sealed-bundle replay, warm-cache replays, and Swiss 24-hour check passed; 72-hour Tenerife release check (with same-session v0.6.1 control run first): `PASS` (strict raw field limits `FAIL`: 7 exceedances on 1 km in hours 67–72 — rain 6 hours `1.09–2.51 mm` vs. `1.0 mm`, vertical wind 1 hour `0.306 m/s` vs. `0.3 m/s`; binding noise-floor check, frame output-integrity check, and v0.5.2 accuracy limits [9/3/1 km geometric mean `0.89`/`0.79`/`0.89`] all passed; full 219-output scan found 14 trace field-hours vs. 24 in v0.6.1 control, incl. `QGRAUP` 1 km hour 67 [1 cell, `3.03e-12 kg/kg`], passed under the preset rule; no speed gain: steady-state `5.74` vs. `5.65` s per forecast hour, `1.7%` slower [71 steps; v0.6.1 control compiled 4 GPU programs in `12.7 s` before frame 0, not subtracted]; end-to-end `6.57` vs. `6.34` s per forecast hour; peak VRAM `4,494` MiB; peak RSS `6.46` GiB); 9-nest operational check: a 3-hour 9-nest check passed; multi-day 9-nest runs are not requalified. Saved v0.6.1 AOT caches must be rebuilt.
- Disclose open 72-hour diagnostic findings: `0227` 1 km rain (hours 67–72) and vertical-wind (hour 69) limit exceedances, `0502` 9 km hour-36 zero graupel (being analysed), historical `0227` 1 km hour-72 trace graupel, and cloud-water altitude bands above 1.05 (notably `1.72` on `0502` 3 km `900–1300 m` and `2.41` on `0614` 9 km `>= 1300 m`).
- Disclose remaining physics, runtime, and tooling limits: Thompson rain/snow/graupel fall speeds use post-condensation temperature and density whereas WRF uses pre-condensation values (`+0.6%` surface rain, up to `2.3%` snow difference on an extreme 60 s column; real-forecast effect unmeasured; deferred to next release), four-nest checkpoint and resume remain unqualified (OOM at 12 GiB host RAM), post-microphysics pressure refresh uses `mub + mu` rather than carried `muts`, and cold-start pre-dispatch attestation plus in-tree joint bundle sealing remain open.
- Qualification note: A first 72-hour run was stopped by our own cleanup command and not counted.
- [Release notes and verification status](release_notes/RELEASE_NOTES_v0.6.2.md)

## [0.6.1]

- Transfer the scheduled auxinput4 activation steps with
  `jax.device_put(np.asarray(steps, dtype=np.int32))`. This removes the
  shape-specific startup compile on the nine-record input that failed
  v0.6.0's counted RW2 and RW4 release replay.
- The GPU rehearsal passed cold compilation, strict compiled-program
  inspection, Joint Seal and three warm replays with zero new compiles.
  The counted warm replays and the 24-hour Swiss comparison passed. The
  release notes describe the separate 72-hour evidence.
- Revert the attempted cold-start executable-attestation change. The opt-in
  pre-dispatch gate can still stop on a cold start. The qualification
  workflow uses cold runs with post-run inspection (Way B).
- Use the Joint Sealer for the release bundle. The stock sealer rejected
  the sibling autotune directory in the earlier rehearsal. Integrating
  joint sealing into the in-tree tool is planned for v0.6.2.
- [Release notes and verification status](release_notes/RELEASE_NOTES_v0.6.1.md)

## [0.6.0] (unpublished candidate)

- Acoustic pressure now uses the selected WRF hypsometric option. The first
  RRTMG call uses WRF cloud fraction for supported inputs with hydrometeors.
- Native nests use the selected `--namelist` for initialization and stepping.
- Selected boundary, scalar, Thompson and radiation paths use revised GPU kernels.
- The counted warm replay on the real 48-hour input failed RW2 and RW4.
  A new auxinput4 startup compile violated the zero-new-compile criterion.
  Publication was held.
- [Release notes](release_notes/RELEASE_NOTES_v0.6.0.md)

## [0.5.2] — 2026-11-21

- Scheduled SST and nudging files now follow the WRF domain clock for
  auxinput4, auxinput9 and auxinput10. Missing scheduled timestamps fail at
  setup. Per-domain timing defaults, exact nest clocks and forward record
  selection preserve WRF's input choice on aligned cases.
- Opt-in research controls add masked root grid nudging and supported
  MYNN subgrid restart import, preservation and neutralization. The
  supported standalone restart import also restores held ozone.
- [M] RW1, RW2 and RW4 pass with zero new compiles on warm replays.
  Swiss 24 h passes on 25 paired frames. The WN3 72 h floor check has six
  floor-limited rows and zero real failures. The d03 lead-72 QGRAUP trace
  remains disclosed.
- [M] RW3 timing is PASS_DISCLOSED. The pooled d03 stepping ratio is
  0.9984×, and desktop load leaves a clean subset with two candidate
  arms and one control. The descriptive ratio for that subset is 1.00009×.
  The cold-minus-warm compile control passes at 0.99130×, with 481.878 s
  for v0.5.2 and 486.106 s for v0.5.1 in the same session.
- **Known issue, confirmed in v0.5.0 through v0.5.2 (earlier releases
  not yet checked).** Nested runs read model settings from
  `<input-dir>/namelist.input`. A separate `--namelist` is ignored by the
  nested model. Put your settings in the case file. A fix is planned for v0.5.3.
- [Release notes](release_notes/RELEASE_NOTES_v0.5.2.md)

## [0.5.1] — 2026-11-17

- New experimental, off-by-default `z0bare` surface control: bare-ground roughness per nest as a traced input
  (`--surface-controls`), not WRF-faithful by design. Static control files are built per grid with
  `scripts/z0bare_grid_controls.py`; a file whose grid lock does not match the input is refused at the command line and at the
  runtime boundary. New output option `--history-znt` (carried ZNT in history, B=1, no program or cache-key change).
- Default forecast programs identical to v0.5.0: PROD root/force-down/nest step and all six programs of the WN3 three-nest
  72-hour case (lowered programs incl. constants and GPU kernels). RW1/RW2/RW4, Swiss 24 h and the compiled-resource gate pass.
  Speed and memory within 2 % of v0.5.0 in the same session.
- RW3 72-hour check passes with two disclosed items: the known d03 graupel trace at hour 72 (cause open), and d03 accumulated
  rain at hours 67–72 that differs from CPU-WRF +3.8 to +19.1 % more than v0.5.0 did. The programs are the same and the
  difference comes from a fresh compile; it was seen in one pair of compiles, so it is not an upper bound.
  All rows stay within the floor rule.
- Nine-nest qualification against the operated nightly (two cases, 72 h): undecided (56 of 60 cells green, nothing red; `z0bare` switch
  60 of 60 green). The nightly stays on v0.3.3; dew point at elevation and the winter case are not cleared for serving.
- Release notes: `release_notes/RELEASE_NOTES_v0.5.1.md`. Entries for v0.4.4 to v0.5.0 are in their release notes.

## [0.4.3] — 2026-10-21

- Forecast model unchanged from v0.4.2: model source identical except the version line (519-file compile-key closure,
  only `__init__.py` differs; Swiss `b977712fe325`, Canary `321aa651067f`). The v0.4.3 compile bundle reuses the v0.4.2
  kernel tuning results; all 21 compiled programs (optimised HLO, native GPU binary) and all 716 release-check wrfout files
  are byte-identical to v0.4.2 (bundle `bfa2dc90` -> `d2f4f197`).
- Run receipts: `host_suspend = {suspended_s, timing_valid}` in `nested_pipeline_run.json`, a warning when the host was
  suspended during a run, and a resume hint in the failure message (host code only; no compiled program changes).
- Three-nest 72 h qualification table (Tenerife 9/3/1 km, WN3 and ERA5 forcing) against CPU-WRF runs from the same inputs
  and a CPU-WRF decomposition twin: 8 forecasts (6 WN3, 2 ERA5); D6 (62 bounded fields) 23 of 24 case-domains PASS + 1 FLOOR-LIMITED (0227 d03, own
  twin, k = 4/3, strict 0–24 h); 4 qualified, 4 not qualified on file integrity only (GPU exactly 0 where CPU-WRF holds trace amounts; cause open); 10 m wind after hour 40 held.
- Status of the operational user's fix list: nine-domain differences (#148) inconclusive, heavy-rain cells (#149) open, coastal wind and the 31 May 2025
  stop not model bugs, host suspend now recorded, requested features deferred (release notes table).

## [0.4.2] — 2026-10-19

- Default model program unchanged from v0.4.1 (Swiss `b977712fe325`, Canary `321aa651067f`).
  History `COSZEN` is now WRF's held radiation-call value (evaluated at call + radt/2) instead of
  the output-time value: within 2.4e-7 of CPU-WRF (was up to 0.057). New cache keys (writer change);
  the new compile makes other fields differ from v0.4.1 at round-off level, growing with lead time
  as between two compiles of one version; fidelity re-checked against CPU-WRF (D6).
- `SWDDIR` follow-up: the v0.4.1 direct-beam fix was traced against the WRF 4.7.1 caller path
  (radiation driver, held diffuse fraction, slope/shading adjustment, surface-driver swap) and
  matches; the 20 April Tenerife slope deficit came from the cloud realisation of that run and was
  not repeated by a second v0.4.1 run (pre-registered rule inconclusive; land afternoon 2 m
  temperature residual of 0.01–0.03 K tracked). Fix stays default. New opt-out
  `GPUWRF_SWDDIR_V040_SPLIT=1` (v0.4.0 split; shortwave kernel machine code identical to v0.4.0;
  own compiled program; refused with `aer_opt=1/3`).
- New opt-in `icloud=0` (WRF cloud-free radiation, `CLDFRA=0`, physics unchanged): pristine
  radiation-driver oracle on 16 real columns; Tenerife 9/3/1 km 24 h comparison with an original
  CPU-WRF `icloud=0` run passes on all domains.
- YSU, Shin-Hong, ACM2 and EEPS validated inside nested domains (Tenerife 9/3/1 km, 7 July 2026,
  `sf_sfclay_physics=1`, 24 h, each against its own CPU-WRF 4.7.1 run; one date).
- WDM6 (`mp_physics=16`) about 3× faster (rain fall-out loop ends at WRF's sub-step count;
  remap search without host synchronisation): Swiss Alps WDM6 case 18.3 → 6.0 s per forecast hour
  of stepping, history byte-identical to v0.4.1; WDM5/WDM7 share the code (not timed).
- `gpuwrf aot-key` computes keys in a private temporary cache deleted on exit or signal, warns on a
  sealed-bundle environment; keys equal to v0.4.1.
- `scripts/wn3_score.py`: one history-file pair open at a time (72 h three-domain score about
  2.4 GB instead of 15–17 GB, byte-identical results); non-finite CPU-WRF reference values fail
  the comparison.
- Benchmark harness: the measured process now uses the production memory pool (the old harness
  fell back to on-demand allocation); stepping 6 % faster than previously reported; v0.4.1
  re-baseline disclosed in the release notes.
- Known issues: heavy-rain cell deficit (≥ 10 mm) on the 1 km Tenerife domain at 48/72 h in one
  case; CPU-WRF against itself exceeds the 1 mm rain limit from 17 h on that day; WDM fall-out
  sub-step cap (pre-existing); two CPU tests failing identically on v0.4.1.
- The v0.4.1 release notes gained an addendum with the clean RW3 speed re-measurement (v0.4.1 not
  slower than v0.4.0 near the 10 % limit in the counted 24-hour runs).
- [Release notes](release_notes/RELEASE_NOTES_v0.4.2.md) ·
  [Support matrix](docs/release/SUPPORT_MATRIX_v0.4.2.md) ·
  [Known issues](KNOWN_ISSUES.md).

## [0.4.1] — 2026-10-18

- New opt-in options: `topo_wind=1/2` (YSU/Shin-Hong surface-wind terrain correction),
  `aer_opt=1/3` (Tegen climatology and Thompson aerosol-aware aerosol in RRTMG shortwave),
  `icloud=2/3` (WRF `cal_cldfra2`/`cal_cldfra3` radiation cloud fraction). 24-hour GPU comparisons
  with original CPU-WRF pass for `topo_wind=1/2`, `aer_opt=1/3` and `icloud=2/3` in the tested set-ups.
- New experimental tools: `gpuwrf da` (offline LETKF analysis and one-process ensemble cycling,
  outer domain only; no skill claim; ensemble options overdispersive), `gpuwrf surface-params`
  with `gpuwrf run --surface-controls` (Noah-MP parameters without recompiling; EKI scaffold on
  synthetic tests only), `gpuwrf optimize released` and GPU-run regional studies with pause/resume,
  `gpuwrf ens prepare --mode stochastic|multiphysics`.
- Stochastic SKEBS/SPPT/SPP: single-domain 24 h GPU comparison with CPU-WRF using the same seeds;
  exact parallel random-number generator.
- WDM5/WDM7 `Nn` small-grid compiler barrier (CPU component outputs byte-identical; GPU 200-step
  smoke finite; v0.4.0 24 h comparisons not re-run); repository files > 10 MiB
  moved to SHA-pinned release attachments; sealed compile-bundle consumers.
- Nested runs: the fused inner-nest program takes its namelists (and with them case data such as
  Noah-MP `TMN`) as run-time arguments, so one program and one cache key serve every date of a
  grid (v0.4.0 compiled the nested program again for each date); 3-date regression test; three
  Tenerife forecast dates share one nested program and pass 24 h comparisons with original
  CPU-WRF on all domains. Date-blind v0.4.1 compiled bundle (sealed; replayed on three dates, a
  48-hour input case and the Swiss/Canary cases without compiling).
- New CPU tool `gpuwrf aot-key`: per-program cache keys of a nested case, and which programs two
  cases share, without a GPU or a compile.
- Disclosure for v0.3.0–v0.3.4: a compile cache shared across dates could load another date's
  nested program; measured on v0.3.3 Tenerife three-domain 24 h: 72/72 history files
  byte-identical (the baked `TMN` differs only over water, where it is masked); for other grids
  set `GPUWRF_AOT_VERIFY=1`.
- CPU test suite: 40 of the 41 tests that already failed on v0.4.0 repaired; the remaining one
  is the README approval digest, re-sealed on the final README text.
- Default program: boundary/lower-boundary record counts leave the compiled program (48/72 h
  inputs reuse the 24 h program; outputs byte-identical); fix of the direct-beam surface
  shortwave `SWDDIR`/`SWDDIF`, which used the delta-scaled cloud optical depth since the SW port
  and affected slope radiation on cloudy terrain. Both requalified together: 24 h comparisons
  with original CPU-WRF pass on the Swiss, Canary and Tenerife cases. New identities Swiss
  `b977712fe325`, Canary `321aa651067f`.
- Benchmark (release program, RTX 5090): three Tenerife 24 h forecasts in parallel 6.1 s per
  case-hour (20× CPU-WRF 3 × 4 cores); Canary Islands 24 h 4.4 s per forecast hour (21× 12-core
  CPU-WRF); stepping equal to v0.4.0 within 1.7 %, whole run 2.5–3.3 % longer.
- Real-world release checks RW1–RW4 (warm cache, new date, 72 h Tenerife against CPU-WRF,
  bundle replay) in the release notes appendix. Not in this release: nested qualification of
  YSU, Shin-Hong, ACM2 and EEPS (still running at the source freeze).
- Resuming a v0.4.0 `gpuwrf run` checkpoint is refused (source identity).
- [Release notes](release_notes/RELEASE_NOTES_v0.4.1.md) ·
  [Support matrix](docs/release/SUPPORT_MATRIX_v0.4.1.md) ·
  [Known issues](KNOWN_ISSUES.md).

## [0.4.0] — 2026-10-17

- Expanded WRF4.7.1 physics menu and optional DFI/nudging/urban/lake/ocean,
  stochastic, turbine, tracer, diagnostic and nesting workflows; exact
  combinations retain their documented restrictions.
- Forecast/application products, observation verification, ensemble statistics,
  doctor/provenance, onboarding, export, radar and regional optimisation/cycling.
- Corrected species transport, dry/moist theta handoffs, precipitation
  accounting, WSM/WDM radiation mediation, glacier physics and held diagnostics.
- Smagorinsky km3 and mosaic are refused. CAM-MG11 uses merged
  stock Triton3.6.x with offline STACK1240B FAIL disclosed; c89 scientific PASS/native E41 UNKNOWN. c05 has a paid source-specific D6 successor; c87 scientific PASS/E41FAIL; c88 full24h scientific PASS/E41FAIL; c11 full24h PASS/E41-disclosed. Default-program E41 remains hard; opt-in strict D6/inventory/NF0 with E41 failures disclosed, F2,
  REPORT_ONLY fields and raw missing-field/precision failures remain disclosed.
- Caller-audit class-A and F20/C5′ repairs integrated through batches38–62,
  including Tiedtke ROOT1–3, SSiB SWDOWN and MYNN passive-number lowering.
  Frozen defaults: Swiss3356e249 / PROD196aed9f; five F20 24h cases plus
  C5′ Swiss/PROD/WN3-0227 D6/E413/3 and equal host-transfer counts.
  Matched nsys −1.4% is profiling evidence, not S1/ABAB.
- FINAL ledger00:26Z17October:66/66 accepted-scope scientific D6 PASS (65 full24h + c45 accepted6h). Source-bound E41
  failures/unknown scans remain disclosed; no new S1/energy claim.
  [Fixes](docs/release/FIXES_v0.4.0.md) · [FINAL rows](docs/release/FINAL_COMPOSITES_v0.4.0.md).
- [Release notes](release_notes/RELEASE_NOTES_v0.4.0.md) ·
  [Support matrix](docs/release/SUPPORT_MATRIX_v0.4.0.md) ·
  [Upgrade](docs/release/UPGRADE_v0.4.0.md) ·
  [Source/receipt inventory](proofs/evidence_de26a73ba4/EVIDENCE_SNAPSHOT.json).

## [0.3.4] - 2026-10-10

- **Fix:** ≤0.3.3 `gpuwrf run` silently ignored non-default `mp_physics`, `bl_pbl_physics`, `sf_sfclay_physics`, `ra_lw/sw_physics` and the `&dynamics` damping/filter keys, running the release suite instead. v0.3.4 binds every option per domain or refuses it before compute. Re-run affected forecasts. Catalog MP/PBL/SW codes that crashed under the fp32 carry now run in explicit fp64 islands; `mp_physics` 24/26/28/40 are refused (root boundary species not carried). Omitted `&dynamics` keys now take WRF Registry defaults (epssm 0.1, w_damping 0, diff_6th_opt 0) instead of the old hard-wired 0.5/1/2; `diff_opt=2`/`km_opt=1,2,5` refused.
- Fix: CPU-backend tridiagonal solves no longer deadlock XLA's thread pool; GPU lowering byte-identical.
- Standalone single-domain checkpoint/resume and `--extend-run` (SIGKILL + resume byte-identical to the uninterrupted run on GPU release defaults and on CPU [M]; checkpoint overhead unmeasured). Native runs past the `wrfbdy` coverage are refused up front.
- Experimental opt-in schemes (oracle-matched on CPU, most GPU-smoked; not forecast-validated; see the support matrix): CAM-UW PBL (`bl_pbl_physics=9`), Grell-3D/Grell–Devenyi (`cu_physics=5/93`), 3-D Smagorinsky (`km_opt=3`), CAM radiation (`ra_lw/sw_physics=3`), RUC LSM (`sf_surface_physics=3`) and scale-aware SAS (`cu_physics=4`), both API only; NSSL two-moment (`mp_physics=18`, CPU only).
- Default program unchanged from v0.3.3; its validation is reused. The version-keyed cache recompiles once per installation. [Release notes](release_notes/RELEASE_NOTES_v0.3.4.md) · [Support matrix](docs/release/SUPPORT_MATRIX_v0.3.4.md).

## [0.3.3] - 2026-10-09

- Faster native fp32 Noah-MP radiation, corrected GPU compiler layouts and Thompson snow fall speeds matched to WRF.
- Small-grid stability firewall: about +12% kernels/~8% ordinary-root time on ≤4096-column grids only; larger WN3/Monica programs unaffected by that delta.
- Seven 72 h forecasts plus Swiss24 compared with original CPU-WRF at every paired hour; per-variable error bands, raw D6/integrity failures and scoped annexes published.
- Disclosed near-threshold 0115 rain, late coastal wind and cirrus lifetime differences, trace0408 graupel and WRF-order transient negative moisture. 0115 station WS10 RMSE +1.8%; T2/RH2/WD improve.
- `GPUWRF_LAYOUT_PIN` defaults to `ac_carry_cols_cum`. Dated v0.3.2 speed/energy measurements remain dated. [Release notes](release_notes/RELEASE_NOTES_v0.3.3.md) · [Technical validation](docs/release/TECHNICAL_VALIDATION_APPENDIX_v0.3.3.md).

## [0.3.2] - 2026-10-05

- Stable nested layout pin and momentum fusion enabled; lazy dormant-scheme
  initialization and path-independent Pallas cache configurations.
- Matched whole-process 24 h Canary B/A 0.901 (−9.9%); absolute 3.305 s/hour
  conservative under host contention. The first unpaired noisy S1 is excluded.
- WN3 four-case 24 h aggregate 5.507 s/case-hour (22.4× CPU), steady 4.857
  (25.4×); board energy 0.678 Wh/case-hour, host share inferred separately.
- PROD 48/48 files bitwise vs v0.3.1; three-nest d01 bitwise, child d02/d03
  round-off differences within original-CPU D6; registered R2/R5 retained.
- Best-case 72 h ensemble/giant-domain scenarios are [I], not measured hardware
  runs. EOS pruning remains off. [Release notes](release_notes/RELEASE_NOTES_v0.3.2.md).

## [0.3.1] - 2026-10-05

All registered release gates pass, including the Swiss January 24-hour
original CPU-WRF comparison and direct RC3 strict integrity (25/25 frames per
domain). See [full release notes](release_notes/RELEASE_NOTES_v0.3.1.md).

- **WRF-order fixes:** honor the open-top namelist default; decouple each root
  boundary record with its own dry mass; remove duplicate normal-wind relaxation;
  initialize the nested lead-zero blend state in WRF order.
- **Snow and microphysics:** Andreas heat/moisture roughness over snow; WRF thin-film
  reset and actual ground rain/snow diagnostics (NF12); exclude Thompson's
  cold-block ice processes above freezing (NF13).
- **History:** prescribed-SST water layers and initialization statics; glacier
  vegetation undefined sentinels (32 fields plus Q2V), without a glacier solver claim.
- **Measured performance:** cached Canary 24 h whole-process rate 3.604 s/forecast
  hour vs v0.3.0 4.126, 12.6% lower wall time; defaults A1-SL and Noah-MP column
  kernels; warm launcher admission, resolved-control attestation, three-nest C-auto.
- **Disclosed limits:** R2/R4/R5 integrity classes, nested-domain layout variability,
  three path-keyed auxiliary recompiles, EOS pruning default off, glacier runtime
  unported. The measured six-hour parallel sweep reaches 15.9× CPU throughput
  at N=4, including start-up, without compression; no new 72 h/162 h result is claimed.

## [0.3.0] - 2026-10-04

- **GPU rewrite:** fused fp32 dynamics, acoustics and column-physics kernels are
  enabled by default, while WRF's DOUBLE precision islands remain in double
  precision. JAX/Pallas executables are cached for subsequent runs. The previous
  public release was v0.23.4.
- **WRF-order fixes:** snow-temperature write-back, snow/soil-water coupling,
  canopy rain and freezing, glacier initialization, nighttime albedo retention,
  initial albedo seeding and one snow-aging update per step.
- **Outputs and examples:** full WRF history is the default; the bundled Swiss
  single-domain example uses the current CLI and has its own original CPU-WRF
  reference, identity plots and four-core CPU versus GPU benchmark.
- **Release evidence:** the validation plan covers six Tenerife cases through
  24 h, with separate 72 h drift reports and a 162 h Canary numerical comparison.
  Timing includes startup and output; parallel timing also includes compression
  and launcher completion. GPU board and CPU package energy have separate
  provenance. See [methods](docs/release/METHODS.md),
  [validation](docs/release/VALIDATION.md) and [known issues](KNOWN_ISSUES.md).

## [0.23.4] - UNRELEASED

**Correctness release, prepared but NOT tagged.** Gated on this project's standing release rule:
no tag until every known issue is solved-green, proven unsolvable, or proven irrelevant. Full
notes: `RELEASE_NOTES_v0.23.4.md`.

- **Fixed (correctness, all GREEN, 3× independent Opus review):** the nine-nest (`max_dom=9`)
  correctness chain closes end to end. **V10** wake-displacement — the nested GPU path silently
  ran `moist_adv_opt`/`scalar_adv_opt=0/0` against a `1/1` namelist; fix restores WRF-faithful
  scalar transport (`V`/`V10` RMSE 0.9308/1.9509, both inside gate). **Late-Ni** — Thompson ice
  sedimentation allowed an unphysical fall velocity up to 856.956 m/s (WRF-faithful: 0.63917 m/s);
  fixed via a missing pre-sedimentation ice mass/number balance. **Not baseline-neutral**: changes
  ice fall speed in 98.1% of ice-bearing cells — prior ice-carrying evidence needs re-baselining.
  **Nine-nest replay** — full all-seven-island `max_dom=9` real-fixture replay: 27/27 outputs
  exact, 177,497,511 values finite, zero tolerance failures across all nine domains.
- **Fixed (performance, partial, validated):** the V10 fix made 8-species scalar transport
  genuinely active where it was previously a silent no-op — expensive under d03's subcycling. An
  early short-call canary measured a 2.12× `maxdom3` regression, but that measurement was later
  superseded by a production-faithful methodology fix (see below); the definitive figure is 51.67%.
  A size-thresholded `jax.vmap` species batch (limited/final-RK-stage path only) fixes this **for
  2-domain (d01+d02) configurations**: MEASURED ratio 0.960–1.018 vs v0.23.3, no regression.
  Long-horizon WRF-fidelity gate PASS (d01/d02 bit-exact; worst d03 field 9.17e-12 of its envelope).
- **KNOWN, UNFIXED (performance — investigation closed, regression not fixed):** 3-domain
  (`maxdom3`) and 9-domain configurations that engage d03 have a real, measured **51.67%
  regression** vs v0.23.3 (definitive production-faithful methodology; 79.95% of the added cost is
  inside the FCT flux-limiter's flux-renormalization computation). Every quick-fix candidate
  (barrier, scan/map, register-pressure/fusion-disable, B1/B2/B3 scheduling, roll substitution) was
  falsified or rejected with evidence — roll substitution specifically failed the production
  exact-output gate and still measured 38.9% slower than v0.23.3. A Nsight Compute hardware
  measurement of the isolated dominant kernel then confirmed it is **occupancy/latency-bound, not
  bandwidth-bound** (DRAM 20.3% of peak, occupancy 15.6%), ruling out a reduced-precision fix and
  identifying concurrent sibling-domain scheduling as the mechanistically-mapped next lever
  (design-scoped, not implemented). **This regression ships as a known, understood limitation.**

## [0.23.3] - 2026-07-08

Reliability point-release: fix a false-negative in the nested-GPU VRAM preflight
under the default `cuda_async` allocator. **No dynamics, no physics, no numerical
change** — results are identical to v0.23.2.

- **Fixed:** `cuda_async` reserves its device memory pool during XLA backend init,
  *before* the preflight reads free VRAM via `nvidia-smi`, so the preflight saw its
  own pool as "used" and killed nested runs with `rc=75 "free VRAM below threshold"`
  on an otherwise-empty card (production incident 20260707_18z: 5/5 chunks). Under a
  verifiably-held `with_gpu_lock` (exclusive + pre-launch VRAM-checked), a low
  reading is now an **advisory**, not a failure; the hard gate is unchanged when no
  lock is held, and a genuinely-oversized pool still OOMs honestly at allocation.
  Restores the faster `cuda_async` allocator for locked production runs. Full notes:
  `RELEASE_NOTES_v0.23.3.md`.

## [0.23.2] - 2026-07-04

Operational ergonomics fix for the F1 batched-ensemble distinct-init path. **No
dynamics, no physics, no default numerical change** (the batched math is unchanged).

- `GPUWRF_BATCH_INPUT_DIRS` now accepts a **comma** (or newline, or `:`) between the `B`
  distinct-init dirs; the old `:`-only contract mis-parsed a natural comma list as one dir
  and failed with a confusing error (forced an operational fallback to sequential segments).
  The count-mismatch error is now actionable (names the separators + example).
- Documents + verifies the distinct-init CLI contract (nested one-way, exactly `B`
  same-geometry dirs, only the day differs). New CPU unit tests.

Full notes: [`RELEASE_NOTES_v0.23.2.md`](release_notes/RELEASE_NOTES_v0.23.2.md).

## [0.23.1] - 2026-07-04

Usability + AI-native onboarding release on top of `v0.23.0`. **No dynamics, no
physics, no default numerical change** — the default forecast is numerically
identical to v0.23.0 (the compute/dispatch path is untouched).

- **Full HTML User's Guide** in `docs/` (static, searchable, GitHub-Pages-ready),
  patterned after the WRF Users' Guide.
- **AI-native onboarding**: an `AI_OPERATOR.md` operator runbook + a Claude Code
  skill (`.claude/skills/run-wrf-gpu/`) + an auto-load banner on `AGENTS.md`/`CLAUDE.md`,
  so an agent can clone -> set up -> run a user's case, narrating each step.
- **WRF-parity CLI ergonomics** (backward-compatible; explicit flags always win):
  `--hours`/`--domain` default from `namelist.input` (root domain `d01`, forecast
  length from `&time_control`); new `--domains-from-namelist`, `gpuwrf namelist-support`,
  `--dry-run`; clearer `GPUWRF_WRF_ROOT` errors; effective-values in the run payload.
- **Doc-accuracy fixes**: init = `wrfinput`/`wrfbdy` (no `real.exe`/CPU-WRF dependency);
  training subset = 39 variables; `*=0` disabled slots marked accepted.

Full notes: [`RELEASE_NOTES_v0.23.1.md`](release_notes/RELEASE_NOTES_v0.23.1.md).
Parity plan: [`docs/WRF_PARITY_ROADMAP.md`](docs/WRF_PARITY_ROADMAP.md).

## [0.23.0] - 2026-07-04

Performance + capability release on top of `v0.22.2`. The default forecast is
**numerically equivalent to v0.22.2** (see "Default numerics" in
`RELEASE_NOTES_v0.23.0.md`): the default-on P0/P3 work-reductions are value-preserving
(CPU bit-identical) and the GPU default matches v0.22.2 within the XLA autotune floor —
self-control-verified (v0.23-vs-v0.22.2 field diffs are indistinguishable from v0.22.2
differing from its own second cold compile). No masking / clamps / `nan_to_num`.

### Added
- **F1 batched-ensemble** (`GPUWRF_BATCH_ENSEMBLE=B`, opt-in): B same-geometry forecasts
  under one outer `jax.vmap`; fills the launch-bound small-grid GPU. Measured Tenerife
  3/1 km 2-nest: 4.51→5.63 M cells/s (B=1→4) = 97 % of the 5.81 M large-grid ceiling;
  B_max=5 VRAM-capped on the 5090. Default (`unset`/`=1`) byte-identical.
- **F2** New-Tiedtke cumulus (`cu=16`) + Morrison-aerosol MP (`mp=40`) ported to machine
  precision vs pristine-WRF oracles; RUC-LSM integrated; NSSL 2-moment (`mp=18`)
  reference-only (verified oracle; faithful port = milestone).
- **G2** operational moving-nest driver + adaptive-Δt (opt-in; static path byte-identical).

### Changed (default path, value-preserving)
- **P0** M9 radiation flux-slice reduction (compute only the flux slices the writer
  consumes; CPU bit-identical 17/17; forecast radiation untouched).
- **P3** flat 2-domain root fusion (3→1 entry programs; fail-closed for all other
  topologies; CPU sha256 fused==eager).
- **P1/P2/P4/P6/P7b** launch/compile-count reductions (default-inert / opt-in).

### Reference-only / fail-closed (default untouched)
- **F3** CAM-UW moist PBL (`bl_pbl_physics=9`) — scaffold proved RED vs a WRF-Fortran
  CAM-UW column oracle; walled off, faithful port = milestone. Default MYNN untouched.
- **G3** urban BEP/BEM (`sf_urban=2/3`) + WRF lake (`sf_lake=1`) — inventory staged;
  numerical oracle + port = milestone. Default `sf_urban/sf_lake=0`.

### Notes
- **M1 fp32-operational** foundation laid (the 3-version "compile pathology" proven a
  measurement artifact; 24 h Swiss real-case proof ≤ 1.003× vs CPU-WRF truth, −14…−19 %
  VRAM) but **NOT enabled in the v0.23 default** — full rollout is its own milestone
  (ADR-031). fp64 default byte-identical.
- Canary benchmark (mandatory): 3-dom `canary_all7` 1 h warm — 407 s / 11619 MiB vs
  v0.22.2 411 s / 11566 MiB (no regression).
- Deferred post-tag credibility follow-ups: 24–120 h skill gate; GPU perf confirmations of
  the P-bundle launch/compile-count wins.

## [0.22.2] - 2026-06-28

Nested host-bound GPU-idle reduction point release on top of `v0.22.1`. The
default path keeps full wrfout semantics and byte-identical output while cutting
host work at nested output boundaries; the larger overlap levers remain opt-in
until the manager-scheduled 0:2 GPU idle / VRAM validation run. Full notes:
[`RELEASE_NOTES_v0.22.2.md`](release_notes/RELEASE_NOTES_v0.22.2.md).

### Changed
- **Default-on byte-identical host-work cuts.** Nested output no longer performs
  the redundant second full-state `finite_summary`; wrfout payload preparation
  batches device-to-host materialization; the finite guard uses a one-shot
  batched device-side check; and training-subset preparation materializes only
  requested variables when `GPUWRF_TRAINING_OUTPUT_SUBSET` is enabled.
- **M9-only RRTMG radiation tile cap tightened.** The per-output M9 radiation
  diagnostic re-solve now uses a 512-column scoped override to cap the
  output-boundary VRAM transient while preserving the existing bit-identical
  tiled-solver contract. The main forecast radiation default stays at the #123
  1024-column cap, and `GPUWRF_RRTMG_COLUMN_TILE_COLS` plus per-physics overrides
  remain authoritative for non-M9 calls.

### Added
- **Env-gated output-boundary timers.** `GPUWRF_NEST_PERF_TIMERS=1` emits
  finite-guard / M9 / prepare / queue / write / join timing records; default is
  off.
- **Opt-in structural output pipeline.** `GPUWRF_NEST_OUTPUT_PIPELINE=1` moves
  finite guard, M9 diagnostics, payload materialization, and writer handoff onto
  a bounded materialize stage so they can overlap the next GPU segment. Default
  off pending the 0:2 GPU validation.
- **Opt-in radiation-from-carry output source.**
  `GPUWRF_NESTED_M9_RADIATION_FROM_CARRY=1` skips the per-output RRTMG
  diagnostic re-solve for nested Noah-MP output and emits only carry-backed
  surface diagnostics. Default off because the carry does not hold all
  output-time upwelling / TOA radiation flux slices.

### Validation
- CPU byte-identity gates cover async wrfout, nested output pipeline, training
  subset env behavior, root-sync orchestration, and the S2 Noah-MP radiation
  source default/opt-in split.
- GPU idle reduction, warm full-run default byte identity, and overlapped VRAM
  high-water validation are explicitly pending the manager-scheduled 0:2 run;
  no GPU run was launched for this release-prep commit.

## [0.22.1] - 2026-06-27

Pod-data-quality point release on top of `v0.22.0`. Default behavior remains
bit-identical / convention-preserving: no numerics, masking, clamp, or schema
change; WRF-standard wrfout names with `HH:MM:SS` remain the default. Full
notes: [`RELEASE_NOTES_v0.22.1.md`](release_notes/RELEASE_NOTES_v0.22.1.md).

### Fixed
- **Nested d02 output cadence.** Leaf-domain advance now splits at history
  alarms, and the default fused flat-leaf path routes non-parent-ratio-aligned
  leaf cadence cases to that eager split path. A child domain honors its own
  `history_interval` even when that cadence is not divisible by the parent-ratio
  chunk. The B200 two-domain `history_interval=20,20` path now writes d02 at
  20-minute cadence instead of collapsing to hourly output.
- **Opt-in colon-free wrfout names.** `GPUWRF_COLONFREE_OUTPUT=1` writes the
  time portion as `HH-MM-SS` for RunPod-S3 / network-volume drains. The default
  stays WRF-standard `HH:MM:SS`.

### Validation
- GPU NetCDF cadence gate: d01 and d02 both wrote the expected three frames at
  20-minute cadence over the smoke window, with finite floating-point fields.
- CPU colon-free naming unit: default colon and opt-in dash modes both covered.
- Canary-vs-leaf diagnostic: the max_dom=9 canary exercises the nested cascade
  path, while the B200 max_dom=2 failure was localized to the leaf-domain
  cadence split.

## [0.22.0] - 2026-06-27

Default-safe hygiene, opt-in validated features, and fail-closed scaffolds on
top of `v0.21.1`. The default forecast path remains bit-identical to v0.21.1;
all new runtime behavior is opt-in or validation-only. Full notes:
[`RELEASE_NOTES_v0.22.0.md`](release_notes/RELEASE_NOTES_v0.22.0.md).

### Added
- **Authoritative v0.22 feature-push table.** LANDED, validated, opt-in rows:
  G0 two-way nesting feedback; F1 3-D TKE / Smagorinsky; G2 375-variable output;
  G1 data assimilation; E validation harness; plus the base release line (K2
  opt-in, ADRs, compile-wall correction, corrected paired-baseline gate).
- **#136 AOT signature hardening, opt-in strict mode.** The v0.21.1-compatible
  default fused-call signature remains leaf-aval-only for release bit identity.
  Operators and tests can opt into treedef/leaf-count structural splitting with
  `GPUWRF_AOT_STRICT_AVAL_SIGNATURE=1` when investigating structurally distinct
  pytree cache risks.
- **#115 portable physics data roots.** Physics `.F` / `.TBL` / oracle lookups
  honor `GPUWRF_WRF_ROOT` when set and fall back to the existing bundled/default
  roots when unset.
- **#101 async wrfout history output.** History writes can overlap with the next
  compute step while preserving byte-identical output content versus the
  synchronous path.
- **K2 dt / n_sound opt-in lever.** The normal namelist `time_step` / `n_sound`
  configuration is documented as a CFL-gated single-domain lever. The measured
  Switzerland-128 short gate found `18 s / 7` at `19.25 s/fc-h` versus `34.67
  s/fc-h` for `10 s / 10` (1.80x), finite/bounded and within the short operational
  band. Defaults are unchanged; no nested speedup is claimed.

### Changed
- **Fail-closed v0.22 scaffolds are explicit.** F2 cumulus+microphysics+LSM
  targets, F3 CAM-UW PBL, G2 moving-nests/adaptive/global nesting, and G3
  urban/lake are recognized as partial/experimental scaffolds. They are
  default-off and not claimed WRF-faithful; unsupported operational selections
  fail closed with named reasons pending v0.22.x follow-up.
- **Compile-wall correction.** v0.22 documents that the compile wall is compile
  time, not a 60 GB memory premise: the sound 3-domain harness measured about
  22.32 GiB peak RSS, while AOT warm-start remains the practical answer and was
  validated at about 39x on that harness.
- **Operational-relaxed ADR ratified.** `ADR-OPERATIONAL-RELAXED-TIER.md` §9 is
  ratified for the non-lossless opt-in tier, including the
  1 km Alpine surface-wind case and the rule that `BOUNDED_GROWTH` is a hard
  reject, not a pass.
- **K4 fp32-operational plan included.** `ADR-031-FP32-OPERATIONAL-EXECUTION-PLAN.md`
  remains planning/inventory only; v0.22 ships no fp32 default or partial precision
  change.

### Validation
- CPU hygiene tests cover the #136 default legacy signature plus opt-in
  structure-token signature split, #115 relocated `GPUWRF_WRF_ROOT` lookup, and
  #101 wrfout byte-identity.
- Corrected release canary gate: fresh matched v0.21.1 digest
  `9709039c...` equals v0.22.0 default digest `9709039c...`; the old hardcoded
  `519cd3e5...` reference is documented as a stale cold-compile/autotune artifact,
  not a source regression. See
  `proofs/v022/release_prep/V0220_CORRECTED_CANARY_GATE.md`.
- Feature integration verdict: `proofs/v022/feature_push/V022_INTEGRATION_VERDICT.md`.

## [0.21.1] - 2026-06-27

Point release off `v0.21.0` for the Mont-Blanc-class extreme-terrain stability
blocker. Full notes: [`RELEASE_NOTES_v0.21.1.md`](release_notes/RELEASE_NOTES_v0.21.1.md).

### Fixed
- **Mont-Blanc-class specified-boundary vertical-velocity runaway.** The native-dt
  two-domain Mont-Blanc fixture previously stayed finite while d01 physical `W`
  diverged at the outer lateral-boundary corner (`44 -> 288 -> 2066 -> 14531 ->
  99325 m/s` over the 2 h proof window). v0.21.1 restores WRF-specified boundary
  behavior for standalone `wrfbdy` roots: specified-boundary cadence and edge
  advection degradation, optional hydrometeor/number scalar `wrfbdy` leaves when
  present, and WRF-faithful `zero_grad_bdy(W)` on the reconstructed physical `W`
  with the correct corner source-index behavior. The fix is a boundary copy /
  work-array representation correction, **not** a `W` mask, `nan_to_num`, finite
  guard, or value clamp.

### Validation
- Mont-Blanc native-dt max-dom2 release gate: d01 max `|W|` remains bounded
  below 5 m/s across the short release gate, with no exponential boundary-corner
  growth.
- Canary native-dt max-dom3 release no-regression gate is `PIPELINE_GREEN`;
  20250121 max-dom3 remains manager-verified on the source branch.
- CPU boundary/state contract tests cover the added optional scalar boundary
  leaves and physical-`W` zero-gradient reconstruction.

## [0.21.0] - 2026-06-26

Stability + compile-cache-speed release. Priority order: **STABILITY > IDENTITY >
SPEED > MEMORY**. The fp64 default path stays byte-identical and warm forecast
throughput is unchanged from v0.20; the speed win is **compile / warm-start time**.
Full notes: [`RELEASE_NOTES_v0.21.0.md`](release_notes/RELEASE_NOTES_v0.21.0.md).

### Added
- **AOT cheap-key cross-process warm-start of the FUSED cascade (default on).** After a
  one-time cold compile, a fresh process loads the compiled GPU executable from disk via
  a cheap metadata key (computed **without lowering**, scoped to the trace-import closure
  of the traced body, with the fused cascade's **edge geometry** — child
  weights/ratios/cadences/bdy-widths/count/order + namelist aux — folded into the key) and
  **skips the multi-tens-of-minutes re-lower** the old persistent cache still paid. MEASURED
  3-domain fused+AOT cold→warm gate (RTX 5090, 20240901): the **fused** `d01` + `fused/d02`
  blobs load `loaded=true source=aot_blob` cross-process with **0 re-lower** of `jit_fused`,
  **warm output byte-identical to cold** (`REF_COMPARE` equal, max_abs_diff 0), **steady
  s/step 1.20 ≤ the fused baseline ⇒ NO runtime regression**, warm peak host RSS **~10 GB**
  (vs ~21 GB cold), load in seconds, finite. **9-nest fused stress re-confirm (MEASURED,
  RTX 5090, 20240901):** both fused phases (`ed303`+`1db7`, ~1.7 GB each) load
  `source=aot_blob` cross-process with **0 `jit_fused` re-lower**, a **bounded K=2** phase
  set (no cached-call thrash, 0 cached-call-error), all nine domains finite; the warm-vs-jit
  bit-identity rides the **same fused executable path** the 3-dom `REF_COMPARE` already proved
  byte-identical. A fresh load is numerically inert (the key only
  *locates* the blob; the loaded executable is byte-identical to a cold compile);
  `GPUWRF_AOT_VERIFY=1` is a fail-closed lower-once + HLO-digest backstop (default off,
  quarantine on mismatch). Opt out of AOT with `GPUWRF_NESTED_AOT=0`.
- **Stability: dycore boundary mechanism fix.** An acoustic dry-mass-drain limiter
  plus positive `c2a`/`alt` conditioning fix the diagnosed steep-terrain failure
  mechanism. Identity-preserving on the integrated CPU baseline; the 9-nest Canary
  gate-case (max_dom=9) is now **finite past its step-67 divergence window (all nine
  domains, MEASURED)**.
- **Stability: default-on fail-fast finite detector.** `GPUWRF_FINITE_CHECK` guards
  the nested forecast path and reports the first non-finite prognostic
  `{domain, field, level, step, sim_time_s, index}`. Observational on finite states
  (does not mutate values); opt out with `GPUWRF_FINITE_CHECK=0`.
- **Stability: steep-terrain GPU regression gate.** Opt-in two-domain nested gate via
  `tests/test_v021_steep_terrain_stability_gate.py` (real `execute_nested_pipeline`
  path, both domains required finite).
- **Compile-cache safety.** Default persistent JAX cache directories are now
  version/backend-keyed; `GPUWRF_CACHE` roots get `jit/<version-tag>`, so a stale
  older-release cache is never mistaken for a warm one.
- **Autotune cache.** XLA autotune cache is default-on when the compile cache is on,
  with fail-open subprocess flag probing; prewarm `info`/`pack`/`unpack` is available.
- **Operational hardening.** Nested namelist scalar coercion is more robust;
  grid-scaled `GPUWRF_MIN_FREE_VRAM_GIB` preflight guidance; the next large-GPU
  activation path uses the Python nested API runner, `cuda_async`, no preallocation,
  version-keyed cache/prewarm, and read-back-before-delete output hygiene.

### Changed
- **Nest runtime default stays FUSED; AOT warm-start bolted onto the fused executable.**
  The fused single-module cascade remains the runtime (byte-identical to v0.20, **zero
  throughput change**); AOT now serializes/loads that fused executable for warm-start.
  **De-fuse** (per-domain compile — the same bit-identical eager code path,
  `GPUWRF_NESTED_DEFUSE_COMPILE=1` / `GPUWRF_NESTED_FUSE=0`) remains an **opt-in
  low-host-RAM compile lever** (9-nest ~20–27 GB VmHWM vs ~60 GB fused) **with a documented
  runtime cost**: it was briefly trialed as the default and **reverted** after the canary
  benchmark measured **+18.8 % s/step** (the 9-nest de-fuse was host-bound, GPU ~0 %).
  De-fuse cold (~70–75 min) is also slower than fused — a RAM-for-WALL trade, not a faster
  cold compile. Optional parallel prewarm for the de-fuse path via
  `GPUWRF_NESTED_PARALLEL_COMPILE=N` (`=0` opts out).
- Release framing is **STABILITY > IDENTITY > SPEED > MEMORY**; the speed win is
  compile/warm-start time, not warm forecast throughput.
- Full CPU suite A/B (per-file-isolated, baseline vs edited): **zero new failures** vs
  the v0.20.2 known-red baseline. 3-domain de-fuse CPU tol-match worst T2 2.96 K /
  1.03%.

### Historical limitations at release
- **Most-extreme 1 km Mont-Blanc (~1042 m/cell) terrain needed the v0.21.1
  point release.** The v0.21.0 dycore fix stabilized the standard 9-nest Canary
  gate-case but relocated the failure on the extreme case; v0.21.1 fixed the
  standalone-root specified-boundary `W` representation without masking or clamps.
- **#123 long-horizon 9-nest GPU-VRAM OOM mitigated-not-eliminated.** In de-fuse mode
  the single-card 32 GB run can still OOM around the ~90 min integration horizon
  (mitigated by the RRTMG-transient cap + fail-closed preflight). For VRAM-bound long
  integration use `GPUWRF_NESTED_FUSE=1`. B200 / fp32 / VRAM work remains future
  milestone work.
- The ≥1 h-finite + all-fields CPU-match Canary gate is a **local** gate, not a default
  v0.21.0 claim. No new physics features (per `proofs/v021/WRF_V4_FEATURE_AUDIT.md`).

### Follow-ups (carried, non-blocking)
- AOT cheap-key hardening: `_walk`-repr robustness and an import-time env scanner.

## [0.20.2]

### Added
- **#122 training subset — cloud-validation fields** (output-only, opt-in, default byte-identical,
  cache-neutral): `MINIMAL_TRAINING_SET` gains **OLR** (TOA outgoing LW = cloud-top, MSG-observable),
  **RAINC** (convective precip; completes `RAINNC` for the 3 km cumulus parent), **SWDNB** (RRTMG
  surface downwelling SW). Subset is now 39 vars (was 36). No HLO/compile change. `tests/
  test_v0201_training_output_subset.py` 10/10 incl. default-byte-identity.

## [0.20.1] — reliability + I/O readiness + honesty refresh (default path byte-identical)

A **bit-identical-safe** patch release on top of v0.20.0: it hardens the nested
GPU path against the OOM class (co-resident headroom solved; solo fragmentation
mitigated and carried), makes the nested compile cache hit across forecast dates,
adds an opt-in compact training-output mode, lands the paid-B200 I/O readiness
tooling, and applies a no-fabrication honesty refresh to the public claims. The
fp64 default path stays byte-for-byte unchanged. Full notes:
[`RELEASE_NOTES_v0.20.1.md`](release_notes/RELEASE_NOTES_v0.20.1.md).

- **#114 — cross-date warm NEST compile cache (bit-identical). CONFIRMED.** The
  nested path carried a residual baked date scalar in the pytree treedef; it is now
  wrapped in a `_DateClockAux` holder so the **treedef is date-invariant** and a
  new/leap-year date no longer re-traces or re-lowers the fused nest, removing the
  **~50-min per-date nested recompile**. Bit-identical on the default nested path.
  **GPU gate PASSED:** cold `DATE_A` GREEN (cache_delta ≈ 6497, 26 `wrfout`) → warm
  different-date `DATE_B` GREEN (cache_delta = 2, 26 `wrfout`); CPU treedef
  date-invariance tests 9/9 (`tests/test_operational_namelist_cache_key.py`).
  **Honest:** warm removes the recompile but still pays a fused-module load+link
  (~19 min × 2 ≈ 38 min) → ~30 min net saving per new date, **not "instant"**.
  *[Gate driver `scripts/gate_n114_n122.py`; CPU tests
  `tests/test_operational_namelist_cache_key.py` (9/9); cache_delta verdict
  in the v0.20.1 release-prep acceptance matrix.]*
- **#122 — opt-in compact training-ready nest output.** `GPUWRF_TRAINING_OUTPUT_SUBSET`
  (opt-in) writes a **36-variable MINIMAL** training set (+ mandatory coords, 44 names
  total) with **zlib-lossless** compression. **Default OFF → output byte-identical to
  the legacy writer.** Validated on a real GPU nest run; CPU 10/10
  (`tests/test_v0201_training_output_subset.py`).
  *[CPU tests `tests/test_v0201_training_output_subset.py` (10/10).]*
- **#123 — GPU OOM hardening (nested path); two modes, one solved + one mitigated.**
  (a) **Co-resident headroom → SOLVED.** Launch-time nested **preflight** fail-closes
  with **exit 75 before** the ~50-min compile when the GPU lock or **card-relative
  free VRAM** gate fails (`max(GPUWRF_MIN_FREE_VRAM_GIB=24,
  GPUWRF_MIN_FREE_VRAM_FRACTION×total)`, default fraction 0.50; multi-GPU select via
  `CUDA_VISIBLE_DEVICES`; `--force-gpu-run` bypass; launch-time-only guard).
  GPU-validated fail-closed + happy-path; CPU 9/9.
  (b) **Solo cuda_async fragmentation → MITIGATED, not fixed.** RRTMG column-tile cap
  default **2048 → 1024, bit-identical** (column-local; CPU proof `max_abs = 0.0`);
  GPU-measured largest allocation **0.432 → 0.271 GiB (−37 %)** + a shipped RRTMG
  transient reproducer. **Carried limitation:** solo fragmentation can still OOM the
  full fp64 nest — **no OOM-proof / fp32-nest / 24 h large-nest claim.**
  *[Commits `b1c44524`, `4c9588db`; `proofs/v013/rrtmg_column_tile.json`
  (`max_abs = 0.0`), `proofs/v020/oom_hardening/rrtmg_transient_cpu_smoke.json`,
  reproducer `scripts/rrtmg_transient_reproducer.py`; GPU A/B largest-alloc
  (0.432→0.271 GiB) in the v0.20.1 release-prep acceptance matrix.]*
- **S2 — paid-B200 I/O-readiness tooling (CPU-only).** Manifest + WRF-dimension
  validator (rejects 897 / old 181 mini-nest, accepts 898/369 @ ratio 3, streamed
  SHA-256) + block drain/backpressure/resume/stop-pull with **S3
  read-back-verify-before-delete**. 22/22 CPU tests green, zero GPU imports.
  **Carried:** tested on synthetic/local dry-runs only — the **real S3 path is not
  yet exercised**, so the next paid pod needs a pre-pod read-back/delete dry-run
  against a disposable prefix.
  *[Commits `56fb28b1`, `3c0933b2`; `tests/test_b200_manifest_validator.py`,
  `tests/test_b200_drain.py`.]*
- **Honesty refresh (no fabricated numbers; S3 pass).** Identity **TH2 step-1
  divergence is a metric artifact, not a bug** (I1: recomputed TH2 reproduces the
  stored field to ~10⁻³ K on both runs; its absolute error equals T2's; the
  collapse is low-variance Pearson over the shared near-surface T2 offset, not a
  TH2 defect). Report **nRMSE alongside r** (I2). Annotate the **d01 mean-r
  2-short-lead coverage** caveat (~+0.018 surface-wind inflation, I3). **#119
  closed:** "Switzerland worse than Canary" is a presentation/metric artifact — two
  hash-verified analyses converged that Swiss surface fields are comparable/better
  and no model/port bug or paper claim is falsified (paper-figure provenance fix is
  paper-track, not this release).
  *[Source: S3 release-prep honesty pass + the v0.20.1 release-prep Pearson
  consolidation (two hash-verified analyses); numbers recomputed from the paired
  GPU/CPU `wrfout` trees.]*

## [0.20.0] — correctness + stability + capability + reliability (modest measured nest speedup)

A **bit-identical-safe** release: the fp64 default path is byte-for-byte unchanged,
and v0.20 adds a modest measured nest speedup, an opt-in fp32 capability mode, and a
compile cache that just works across runs and across forecast dates. v0.20.0
branches off **0.19.1** (0.19.2 was never shipped). This release:

- **Makes the all-7 nested fast path faster than v0.19 and CPU — byte-identically.**
  The default fused all-7-island, 9-domain run measures **~668 s/forecast-hour warm**
  (range 645–680) on the reference GPU against **713 s/forecast-hour for v0.19** and
  the canonical **12-rank CPU-WRF baseline at 1020 s/forecast-hour** — **~1.07× faster
  than v0.19** and **~1.53× faster than CPU**. The output is **byte-identical to
  v0.19 (1926/1926 vars, maxΔ=0.000e+00)**: the gain comes entirely from a
  **numerics-free CUDA stream-ordered allocator** (`cuda_async`, now the default),
  which carries essentially the whole improvement (~+44 s/forecast-hour); the
  async-output and host-RAM-event-tail-guard levers are stability/neutral by design.
  Peak VRAM is **122 MiB leaner** than v0.19 and stays flat over 12 output groups
  (1 km fit, no OOM). The nest is host-bound (~7–8% GPU duty) and the headline is a
  **range, not a point** (measured under live CPU contention, ±2–3% noise); the
  identity / fit / VRAM gates are robust regardless. Larger structural multipliers
  (acoustic-substep config, fused megakernel, fp32-relaxed) are an explicit
  **future wave, not in v0.20**.
  *[MEASURED: `proofs/v020/lowhang/COMBINED_SPEEDUP.md` §4–§8.]*

- **Keeps the fp64 default byte-identical and same-speed.** The fp64_default GPU
  all-7 9-domain output is **963/963 vars maxΔ=0.000e+00, byte-identical** across
  all 9 domain files; warm fp64 forecast-only time is **HEAD ≈ baseline** (within
  noise). v0.20 adds no numerics risk on the default path.
  *[MEASURED: `proofs/v020/fp32_integration/FP32_INTEGRATION_REPORT.md` §4.1/§4.1b.]*

- **Adds an opt-in fp32 mixed-precision mode for capability + VRAM (not speed).**
  `GPUWRF_ACOUSTIC_PRECISION_MODE=mixed_perturb_fp32_v020` runs a
  perturbation-authoritative fp32 acoustic path (fp64 totals). It cuts whole-run
  VRAM **−14.4%** (aggressive) and extends full-physics cell capability **~1.16×**
  (fits 700² where fp64 caps 650²; in a dynamics-only stress fp64 OOMs at 1M
  columns where fp32 fits). On the single RTX 5090 it is **NOT a speedup** —
  fp32/fp64 throughput-ceiling ratio **≈0.91 (≈1, not ≈2)**, and there is no
  peak-VRAM win on small single domains (radiation-transient-bounded below ~384²).
  **Honest scope:** fp32 tolerance is checked at the **1 h lead** (19/19 fields
  green) — real but **not stringent**; the **24–120 h skill gate is future work,
  out of v0.20 scope**. fp32 is strictly opt-in; `fp64_default` remains the default.
  *[MEASURED VRAM/capability + 1h tolerance: FP32_INTEGRATION_REPORT.md §4.2.
  INCONCLUSIVE single-card speed: `proofs/v020/benchmark/T2T3_REPORT.md` R∞
  ratio ≈0.91.]*

- **Makes the compile cache hit across forecast dates (#91), zero config.** The
  persistent per-user on-disk JIT cache (default on since v0.12.0) previously baked
  the forecast date into the radiation/solar HLO, so every new date missed the cache
  and recompiled. The date is now a **runtime argument** (`clock_base`), so the
  **lowered HLO is identical across dates** (sha256 identical across 3 dates,
  including a leap year) and re-running on a new or leap-year date is a **warm cache
  hit with 0 new cache entries**. The **default RRTMG path stays bit-identical**
  (traced vs baked clock: **64/64 State leaves byte-identical**, 3 steps, RRTMG
  SW+LW). One documented non-default residual: GSFC SW (`ra_sw=2`) keeps a seasonal
  ozone-band index, so its HLO still date-varies.
  *[MEASURED: `proofs/v020/julday_cache/JULDAY_CACHE_FIX_REPORT.md`.]*

- **Re-certifies single-domain scaling honestly.** A parametrized single-domain
  scaling study (Swiss base, tiled, dt=10s) shows throughput saturating at a ceiling
  of **~9.6e6 cells/s (fp32) / ~1.06e7 cells/s (fp64)** by ~384²; fp32 **fits 512²
  (11.5 M cells) at 16.2 GB where fp64 OOMs** (capability), with **no single-domain
  speed win** from fp32 (t-ratio 0.86–1.07). On a tiny single-domain 129² grid the
  GPU is **~2.3× slower** than 24-rank CPU-WRF (host/launch-bound); GPU vs CPU
  identity at 1 h is tight (T2 RMSE 0.79 K, U10 0.56 m/s, PSFC corr 0.999996). The
  harness is parametrized to lift to H200/GB300 (those results are **PROJECTED**).
  *[MEASURED: `proofs/v020/benchmark/T2T3_REPORT.md` G-series + Swiss-CPU-match +
  identity.]*

- **All-7 24 h GPU-vs-CPU identity (fp64 vs CPU-WRF, 9 domains):** the
  dynamics/thermo **core is EXCELLENT** — **T corr 0.9999 (RMSE 0.69 K), PH and
  PSFC corr 0.9997, U 0.991, V 0.968, QVAPOR 0.964** (mean correlation across the 9
  domains). The **surface diagnostics are looser** (the most
  parameterization-sensitive fields): **T2 0.944 (RMSE 0.78 K), TH2 0.878, U10
  0.855, V10 0.852** (mean corr); on the **inner 1 km Alpine nests d06/d07 the 10 m
  winds spread to corr ~0.48–0.65 / RMSE ~4–5 m/s** — honestly the expected
  most-sensitive field on complex terrain, **byte-identical to the validated v0.19
  output (this is NOT a v0.20 regression)**, with divergence growing with lead time.
  Logged as a v0.20.1 characterization item (#119).
  *[MEASURED: `proofs/v020/validation/identity/identity_metrics.json` — 24 h,
  init 2026-02-14 18Z, fp64 GPU vs CPU-WRF, 9 domains, 10 fields.]*

- **Keeps opt-outs explicit.** `GPUWRF_BITWISE=1` or `GPUWRF_NESTED_FUSE=0` selects
  the eager non-fused bitwise/debug path; `GPUWRF_ALLOCATOR=platform` restores the
  pre-v0.20 synchronous allocator; `fp64_default` (default) is the byte-identical
  precision mode. See the v0.20.0 release notes (archived at tag v0.20.0).

## v0.19.1 — 24-hour VRAM-stability fix (nested fast path)

- Fix a GPU memory leak in the default fused nested cascade that blocked sustained
  24-hour all-7-island `max_dom=9` runs. A self-referential recursive closure
  (`integrate` in `runtime/domain_tree.py`) pinned one per-domain carry set per
  output group via a reference cycle that the cyclic GC does not reclaim during
  the device-bound loop, so VRAM grew ~1 GB/output group → CUDA OOM at ~9.7 h.
  Break the closure cycle (memory-only; no kernel/numerics/throughput change).
  Validated on the canonical all-7 `max_dom=9` real case: VRAM flat over 9 output
  groups, warm 721 s/forecast-hour (= v0.19.0, no regression), all 9 domains
  tolerance-green. See `RELEASE_NOTES_v0.19.1.md`.

## [0.19.0] — fast all-7 nested fusion + terrain-blend fidelity

Performance and fidelity release for the all-7-island `max_dom=9` nested path.
This release ships the tested tree `7a84e519`:

- **Makes fused nested cascade the default fast path.** The all-7-island,
  9-domain case now measures **713 s/forecast-hour warm** on the reference GPU
  against the canonical **12-rank CPU-WRF baseline at 1020 s/forecast-hour** —
  **1.43x faster than CPU**. The best warm segment measured **683
  s/forecast-hour**. The first fused run still pays the one-time XLA megacompile
  (cold segment **7348 s/forecast-hour**, about **41 min wall**) and is cached
  after that.
- **Restores the fast `_advance_chunk` body.** The v0.18.0 `fori_loop` to `scan`
  rewrite made the warm leaf body much slower; v0.19.0 returns to the traced-count
  `fori_loop` form while preserving the v0.18.3 `max_dom=9` compile-bounded fix.
- **Fixes live-nest terrain/base-state initialization.** Nested runtime
  initialization now matches WRF's `blend_terrain` ordering for terrain and base
  state, eliminating the d02-d09 HGT/MUB/PB/PHB red-field class that blocked the
  speed gate.
- **Ships the all-fields release gate green.** The GPU run writes all expected
  `wrfout` files for all 9 domains, all fields are finite, and the established
  grid-delta atlas comparator reports **PASS on all 9 domains** against the
  frozen v0.14 tolerance manifest (**102 compared numeric fields/domain, 0
  tolerance failures**).
- **Keeps opt-outs explicit.** `GPUWRF_BITWISE=1` or `GPUWRF_NESTED_FUSE=0`
  selects the eager non-fused path for bit-identical/debug comparisons. Fused
  mode is tolerance-green vs CPU-WRF, not bitwise-identical to the eager path.

## [0.18.3] — max_dom=9 compile fix + nested history_interval cadence fix (bit-identical)

Two bugfixes; default forecast numerics unchanged (bit-identical: 26/26 `wrfout`
fields exact, `max_abs_diff 0.0`). This release:

- **Fixes the `--max-dom 9` (all-7-island nest) compile blowup.** Thompson
  sedimentation/fall-speed scans materialized static `s64[nz]` vertical-index
  arrays (`jnp.arange(nz)`); across the 9 distinct domain shapes XLA folded them
  unbounded, so `jit__advance_chunk` compiled forever and never integrated
  (HLO-confirmed: `proofs/v018/maxdom9_fix/report.md`). The scans now thread a
  scalar `int32` counter in the carry (`scan(..., None, length=nz)`) — identical
  iteration order/values, no static index vector. All 9 domain-shape compiles now
  complete **bounded** (≤409 s cold, ≤22 s warm cache-hit), reach stable
  integration (~85 % GPU util), and write output.
- **Fixes nested output ignoring `history_interval`.** The nested pipeline was
  hardcoded to hourly output; it now honors the per-domain namelist
  `history_interval` (valid time / `XTIME` from `own_step·dt`). Hourly gates are
  unchanged (`ceil(3600/dt)` equals the old `round(3600/dt)` for the v0.18.2
  timesteps). Proven: a d03 `wrfout` at forecast **+5 min** (`XTIME=5.0`, 106
  fields finite) under `history_interval=5`.

## [0.18.2] — 1 km nested VRAM-efficiency fix (bit-identical)

Memory-efficiency patch over 0.18.1. Default numerics are unchanged and the
validated outputs are bit-identical on the default path. This release:

- **Makes the AC1_FIT 9/3/1 nested 1 km all-island case fit one RTX 5090**:
  the prior path OOMed on the 32 GiB card; the fixed warm-cache 1-forecast-hour
  run passes at **18.1 GiB peak VRAM**.
- **Realizes the algorithmic VRAM lever bit-identically** via RRTMG radiation
  column-tile defaults **16384→2048** plus tiled MYNN cold-start BouLac
  initialization; 26/26 `wrfout` fields compare exact (`max_abs_diff=0.0`) and
  MYNN cold-start `qke`/`pblh` diffs are 0.0.
- **Clarifies utilization honestly**: warm steady-state nested 1 km execution is
  ~85–88% GPU utilization; the lower full-run aggregate is the one-time
  load/cold-JIT prefix, not steady-state idleness.
- **Restores `data/fixtures` runtime tables** for Thompson aerosol and cold
  collection so Thompson cases import from a source-only tree.

## [0.18.1] — Quickstart usability patch

Documentation/usability patch over 0.18.0 (no model-code change; default numerics
unchanged). A naive-user acceptance test of the public quickstart found the
advertised Switzerland case was not runnable from a fresh clone. This release:

- **Ships a bundled real-data example** at `examples/switzerland_d01/` (GFS-
  initialized, public domain, ~13 MB) so a fresh clone runs an end-to-end GPU
  forecast with no external download.
- **Rewrites the Quickstart** (`README.md`, `docs/quickstart.md`) to use the
  bundled case with a concrete, copy-pasteable command (`--input-dir
  examples/switzerland_d01 --domain d01`), the required `GPUWRF_WRF_ROOT`,
  calibrated cold-compile guidance, and a unified JIT-cache env-var name.
- **Refreshes `docs/equivalence-switzerland.md`** (stale v0.13.0 status → v0.18)
  and links the example + equivalence test from the README.

## [0.15.0] – [0.18.0]

Per-release history for 0.15 → 0.18 is maintained in the README **"Release line"**
table and the per-version proof archives (`proofs/v01{5,7,8}/`); standalone
`RELEASE_NOTES_*` files cover releases up to 0.15.0. 0.18.0 is the
**feature-complete** release — every WRF v4 scheme classified and tested,
experimental K2 multi-GPU, perf-neutral vs 0.17.

## [0.14.0] — Memory + WRF-identity release

> **Both 72 h field-parity gates closed on the final code.** Switzerland d01 and
> Canary L2 d02 each ran stable to h72 GPU-vs-CPU-WRF, with **9/10 prognostic
> fields within frozen tolerance** and the full dynamics/thermodynamics core
> cell-for-cell identical. The one out-of-envelope field per region is a bounded
> diagnostic — `RAINNC` precipitation sensitivity (Switzerland, 5.19 mm RMSE vs a
> 1.0 mm bound) and `QVAPOR` moisture margin (Canary, 1.45×10⁻³ vs 1.0×10⁻³ kg/kg,
> +45%); on Canary the static `MUB`/`PB` nest-frame-seam base-state artifact is
> also bounded. These four bounded misses are pre-existing/physical diagnostics
> carried to v0.15, **not** identity failures. Warm throughput is roughly on par
> (~1.05× Switzerland, ~1.06× Canary); performance is the v0.15 focus.

**Theme: memory headroom + a reproducible WRF-identity proof system.** v0.14 is
not a performance release (warm throughput is roughly on par, ~1.05×, with
v0.13.0 — performance is the v0.15 focus). What v0.14 adds:

- **GPU↔CPU identity-proof visualization system** — a reusable, CPU-only,
  publication-quality visual proof (per-variable RMSE/bias time series with the
  tolerance line, variable×lead scoreboard, 1:1 cell scatter, signed spatial
  difference maps, and a README-embeddable dashboard) over all cells, all 72
  leads, and all core internal variables, for both Canary L2 d02 and Switzerland
  d01. Reproducible via `scripts/build_identity_proof_plots.py`. See
  [`docs/IDENTITY_PROOF.md`](docs/IDENTITY_PROOF.md).
- **72 h field-parity gates** (Canary + Switzerland) vs CPU-WRF truth, with a
  pre-declared tolerance manifest and the grid-delta atlas.
- **Release hygiene**: portable defaults (no hard-coded personal paths in
  user-facing instructions), standard release files, and a curated, clearly
  framed development-log archive in the source tree.

Carry-overs and bounded acceptances are in [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md).

## [0.13.0] — Validate & Accelerate

Lifted the single-GPU VRAM ceiling via a three-part RRTMG chunking (SW −88.6 % /
LW −43.6 %, numerically inert); turned gravity-wave drag on by default on the
nested 1 km path; re-landed GPU-validated compile-speed infra; wired MYJ PBL +
Janjic-Eta surface layer to operational; added clear-sky radiation diagnostics,
moisture flux-advection into RK3 (opt-in), and `shard_map` fake-mesh multi-GPU
sharding; hardened reproducibility + community validation. Full notes:
[`RELEASE_NOTES_v0.13.0.md`](release_notes/RELEASE_NOTES_v0.13.0.md).

## [0.12.0] — Standalone out-of-box CLI

Made wrf_gpu a true out-of-the-box standalone GPU forecast system: standalone
native-init + live-nested `--max-dom` CLI (no CPU-WRF `wrfout` dependency),
persistent JIT cache (on by default), fail-closed scheme catalog, WRF-faithful
PSFC fix, and a runnable GPU-vs-CPU equivalence demo. Full notes:
[`RELEASE_NOTES_v0.12.0.md`](release_notes/RELEASE_NOTES_v0.12.0.md).

## [0.11.0] — Live nesting, restart, conservation

Live multi-domain nesting (d01→d02→d03, one-way), bit-identical WRF restart,
closed conservation budgets, MYNN-EDMF mass flux, topographic/slope radiation,
terrain-slope diffusion, and KF/BMJ/Tiedtke/Grell-Freitas cumulus. Full notes:
[`RELEASE_NOTES_v0.11.0.md`](release_notes/RELEASE_NOTES_v0.11.0.md).

## [0.10.0]

Removed one faithful Thompson sedimentation inefficiency. Full notes:
[`RELEASE_NOTES_v0.10.0.md`](release_notes/RELEASE_NOTES_v0.10.0.md).

## [0.9.0] — Standalone forecast system

Consolidated native real-init + the operational physics menu into a standalone
forecast system. Full notes: [`RELEASE_NOTES_v0.9.0.md`](release_notes/RELEASE_NOTES_v0.9.0.md).

## [0.4.0-realinit] — legacy pre-0.9 numbering (no tag)

Native real-init (assembles `wrfinput`/`wrfbdy` from met_em-stage forcing,
proven equivalent to `real.exe` at t=0). This milestone is not the 2026-10
v0.4.0 release, and no `v0.4.0` tag marks it.

## [0.3.0-metgrid] — legacy pre-0.9 numbering (no tag)

Native metgrid. The `v0.3.0` tag marks the 2026-10-04 release listed above,
not this milestone.

## [0.2.0] — Paper baseline (legacy numbering, no tag)

The stable paper-claims baseline.

## [0.1.0] — First validated release

Single-domain replay path consuming CPU-WRF/Gen2 artifacts for initialization;
Coriolis-corrected 3 km d02 validated against nightly CPU-WRF over real days.
Full notes: [`RELEASE_NOTES_v0.1.0.md`](release_notes/RELEASE_NOTES_v0.1.0.md).
