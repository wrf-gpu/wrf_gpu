# WRF `namelist.input` compatibility

**Bring your existing WRF `namelist.input`.** The GPU port reads a standard
Fortran WRF v4 ARW `namelist.input` (all the usual groups: `&time_control`,
`&domains`, `&physics`, `&dynamics`, `&bdy_control`, ...) and, *before any
expensive JAX import or compile*, validates the physics/dynamics scheme
selections fail-closed. You never get a silent wrong answer from selecting a
scheme the port has not implemented. This is the **no-silent-gaps** contract:
every WRF v4 option is either implemented, or loudly fail-closed with a named
reason, or a documented out-of-scope decision.

## What this port is (and is not)

This is a **fast, GPU-native, GPU-scalable, WRF-compatible** atmospheric model
(JAX/XLA, fp64). It reuses WRF's physics formulations and reads WRF inputs, but
it is **not** a bit-for-bit Fortran port: **bit-identity with CPU-WRF is not
claimed**. The validation target is operational fidelity (savepoint / oracle
parity on isolated schemes; RMSE-class equivalence on the integrated forecast),
not per-cell byte equality. For the open 24 h forecast-skill equivalence gap and
all shipped carry-overs see [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md).

### OPERATIONAL vs REFERENCE-ONLY — the distinction that matters

Two of the statuses below carry a load-bearing distinction that a gate-keeper
must not blur:

* **OPERATIONAL** (`implemented`) — the scheme is **wired into the operational
  GPU forecast scan** and runs end-to-end under `gpuwrf run`. This is the only
  status that runs an actual forecast.
* **REFERENCE-ONLY** (`reference_only`) — the scheme has an **oracle-backed
  reference path** (GREEN parity where claimed, or an explicitly measured RED
  gap), and is *accepted by the namelist validator* so you can run a reference /
  single-column comparison — but it is **NOT wired into the operational scan**.
  `gpuwrf run` **refuses it loudly** (it would otherwise silently substitute a
  different scheme). A REFERENCE-ONLY scheme is **never** part of an operational
  forecast.

The tables below tag every option `[OPERATIONAL]` or `[REFERENCE-ONLY]`. The
classification is derived directly from `scheme_catalog._IMPLEMENTED` (which
mirrors `runtime.operational_mode._SCAN_WIRED_OPTIONS` + the
`coupling.scan_adapters` registries) and the `scheme_catalog._REFERENCE_ONLY`
set — not hand-maintained. `assert_catalog_consistent()` enforces
`accepted = OPERATIONAL ∪ REFERENCE-ONLY` per parameter, so the catalog can
never over-claim a reference-only scheme as operational or silently drop an
accepted one.

## The support catalog: five honest statuses

A machine-readable catalog (`src/gpuwrf/io/scheme_catalog.py`) classifies
*every* WRF v4 code of the gated namelist parameters — `mp_physics`,
`cu_physics`, `bl_pbl_physics`, `sf_sfclay_physics`, `sf_surface_physics`,
`ra_lw_physics`, `ra_sw_physics`, the dynamics options `diff_opt`, `km_opt`,
`damp_opt`, `diff_6th_opt`, `rk_ord` (port alias `rk_order`), `w_damping`, and `sf_urban_physics` —
against the **full WRF v4 enumeration** (`src/gpuwrf/io/wrf_scheme_catalog.py`,
transcribed from `WRF/run/README.namelist`). Each selection resolves to exactly
one status:

1. **`implemented` (OPERATIONAL) -> runs.** Operationally GPU-scan-wired and
   consumed normally by the forecast.

2. **`reference_only` (REFERENCE-ONLY) -> accepted at the validation layer,
   REFUSED by the operational `gpuwrf run` path.** A recognized WRF scheme with
   an oracle-backed reference path (GREEN parity where claimed, or an
   explicitly measured RED gap) that is *not yet* threaded into the operational
   GPU scan. The base namelist validator (`validate_namelist`) accepts it so you
   can run a single-column / reference comparison against it. But the
   **operational forecast** (`gpuwrf run`, via `validate_operational_namelist`)
   **refuses it loudly, before any JAX import**, with a named reason — because
   the operational scan cannot actually select it and would otherwise *silently
   run a different scheme* than you requested (or route through a missing
   kernel). Refusing is the honest behavior: never a silent wrong-scheme result.
   Today (v0.17 wave-1) the `reference_only` schemes are:
   SAS family (`cu_physics=94/95/96`, RED vs pristine-WRF oracles; `cu_physics=4` is refused like WRF ARW's check_a_mundo, its faithful kernel is Python-API only),
   Grell-3D ensemble (`cu_physics=5`), KIM SAS (`cu_physics=14`), New Tiedtke
   (`cu_physics=16`), Grell-Devenyi ensemble (`cu_physics=93`), previous
   Kain-Fritsch (`cu_physics=99`), SSiB
   (`sf_surface_physics=8`) land-surface, Shin-Hong (`bl_pbl_physics=11`) and
   GBM (`bl_pbl_physics=12`) PBL, GSFC/Goddard NUWRF longwave
   (`ra_lw_physics=5`), new Goddard shortwave (`ra_sw_physics=5`), and GFDL-Eta
   radiation (`ra_lw_physics=99` / `ra_sw_physics=99`).

   Example (`gpuwrf run` with `ra_lw_physics=5`):

   ```
   physics.ra_lw_physics=5 (GSFC/Goddard NUWRF longwave): WRF v4
   longwave-radiation scheme accepted only for reference/oracle work, but NOT
   operationally wired into the GPU forecast scan. Running it would SILENTLY
   use a DIFFERENT scheme than requested or route through a missing kernel --
   refusing rather than producing a silent wrong-scheme run.
   Operationally-wired ra_lw_physics values: 0, 1, 4. Action: Use
   ra_lw_physics=4 (RRTMG, GPU-operational default) or 1 (classic RRTM).
   ```

3. **`recognized_approximated` -> runs, with a warning.** A recognized WRF
   *cadence* control (`cudt`/`bldt`) whose requested value the port does not
   honor exactly but whose effect is a documented **conservative
   approximation** rather than a wrong scheme: the port calls cumulus/PBL
   **every dynamics step** (more frequent than the requested N-minute
   sub-stepping). The run **proceeds** and a non-fatal warning names the
   approximation. Never used for a genuine wrong-substitution.

4. **`recognized_fail_closed` -> fail closed, specific message.** A valid WRF v4
   option the port does not implement. Example:

   ```
   physics.mp_physics=28 (aerosol-aware Thompson (water/ice-friendly)):
   recognized WRF v4 microphysics scheme, NOT YET IMPLEMENTED in the GPU port.
   Supported mp_physics values: 0, 1, 2, 3, 4, 6, 8, 10, 14, 16. ...
   ```

   (A value that is not a WRF option at all — e.g. `mp_physics=99` — fails closed
   with a `not a recognized WRF v4 ...` message.)

5. **`out_of_scope` -> fail closed, named scope decision.** A WRF capability the
   port deliberately does not port (see the out-of-scope list below). Example:

   ```
   chem.chem_opt=401 (WRF-Chem coupled chemistry/aerosols): OUT OF SCOPE:
   ... -- a documented out-of-scope decision for this GPU port, NOT silently
   ignored. Action: Run a meteorology-only configuration (chem_opt=0); ...
   ```

The validator **never silently accepts** an unimplemented scheme or an
out-of-scope feature. Multi-domain columns (`mp_physics = 8, 28`) and the
Fortran repeat-count syntax (`mp_physics = 3*8` = three domains of `8`) are both
handled.

## Operational default suite

When a namelist does not pin a physics option, the dispatcher
(`coupling.physics_dispatch`) resolves to the v0.2.0-validated baseline:

| Parameter            | Default | Scheme                         |
|----------------------|---------|--------------------------------|
| `mp_physics`         | 8       | Thompson                       |
| `bl_pbl_physics`     | 5       | MYNN                           |
| `sf_sfclay_physics`  | 5       | MYNN surface layer             |
| `cu_physics`         | 0       | no cumulus (grid-scale only)   |
| `sf_surface_physics` | 4       | Noah-MP (`use_noahmp=True`)    |

Radiation has no dispatcher default; the operational radiation slot runs the
selected SW + LW independently (default `ra_sw_physics=4` / `ra_lw_physics=4`,
RRTMG). `sf_surface_physics` is also resolvable from the legacy `use_noahmp`
toggle (`True` -> 4 Noah-MP, `False` -> 2 Noah classic).

## Per-parameter scheme tables

Each row is one accepted namelist option: code -> WRF scheme name -> status ->
one-line note. `[OPERATIONAL]` runs under `gpuwrf run`; `[REFERENCE-ONLY]` is
accepted for a single-column / reference comparison but **refused operationally**
(it would silently run a different scheme). Codes not listed for a parameter are
`recognized_fail_closed` (valid WRF options the port does not implement).
`sf_urban_physics=2/3` and `sf_lake_physics=1` are G3 `reference_only`
selections; see `proofs/v023/feature_sprints/G3_REPORT.md`.

### Microphysics — `mp_physics`

| Code | Scheme | Status | Note |
|------|--------|--------|------|
| 0  | disabled / passive qv | OPERATIONAL | qv-only, no condensate physics |
| 1  | Kessler warm rain | OPERATIONAL | qv/qc/qr; savepoint-parity |
| 2  | Purdue-Lin | OPERATIONAL | qv/qc/qr/qi/qs/qg single-moment; savepoint-parity |
| 3  | WSM3 simple ice | OPERATIONAL | qv/qc/qr + re_* diagnostics; savepoint-parity |
| 4  | WSM5 | OPERATIONAL | qv/qc/qr/qi/qs; savepoint-parity |
| 6  | WSM6 | OPERATIONAL | qv..qg; savepoint-parity |
| 8  | Thompson | OPERATIONAL | **default**; +qni/qnr; Tier-4 RMSE vs CPU-WRF corpus |
| 10 | Morrison two-moment | OPERATIONAL | +qni/qns/qnr/qng; savepoint-parity |
| 14 | WDM5 | OPERATIONAL | double-moment 5-class (WDM warm-rain + WSM5 ice, no graupel/hail); reuses WDM6 Nn/Nc/Nr leaves; 6/6 pristine-WRF fp64 oracle |
| 16 | WDM6 | OPERATIONAL | +qnn/qnc/qnr (additive State leaves Nc/Nn); savepoint-parity |

**v0.3.4 CLI probe (release defaults, REAL32 carry):** the column kernels of
`mp=1/2/3/4/6/10/13/14/16/97` (and PBL `bl=7/8/12`, GSFC shortwave `ra_sw=2`) could not be
traced under the release carry (f32/f64 scan-carry mismatch; hidden ≤ v0.3.3 because the CLI
never bound the key). They now run as an explicit **fp64 island**: the State is widened to f64
for the scheme call (the precision of their fp64 WRF savepoint parity) and stored back REAL —
not WRF REAL arithmetic, CPU-traced only, GPU speed/fidelity not qualified. `mp=24` (WSM7),
`mp=26` (WDM7), `mp=28` (aerosol-aware Thompson) and `mp=40` (Morrison-aerosol) are **refused**
under the release defaults: the root lateral moist/scalar boundary (`GPUWRF_ROOT_SCALAR_BDY_RK1`)
has no `qh` / `nwfa,nifa` / `Ns,Ng,Nc` record. See [What `gpuwrf run` binds](#cli-binding-v034).

### Cumulus — `cu_physics`

| Code | Scheme | Status | Note |
|------|--------|--------|------|
| 0  | disabled | OPERATIONAL | **default** (grid-scale convection only) |
| 1  | Kain-Fritsch | OPERATIONAL | scan-wired; carries NCA/W0AVG; savepoint-parity |
| 2  | Betts-Miller-Janjic | OPERATIONAL | adjustment scheme; carries CLDEFI; fp64 savepoint-parity |
| 3  | Grell-Freitas | OPERATIONAL | v0.9.0 GPU-batched jit/vmap scale-aware adapter; savepoint-parity |
| 4  | Scale-aware GFS SAS | REFERENCE-ONLY (Python API) | WRF ARW rejects cu_physics=4 (`share/module_check_a_mundo.F:671`, FATAL; WRF suggests 95), so the CLI refuses it pre-JAX and no CPU-WRF reference exists. v0.3.4 faithful JAX port of `module_cu_scalesas.F` (ARW: deep `mfdeepcnv` only), bitwise vs the pristine WRF REAL build (`proofs/v034/scalesas`), with WRF `cudt`/STEPCU held-rate scan wiring reachable from the Python API (`gpuwrf.physics.cumulus_scalesas`, `gpuwrf.coupling.scalesas_adapter`); GPU/coupled qualification pending |
| 5  | Grell-3D ensemble | REFERENCE-ONLY | fp64 single-column oracle staged; JAX kernel is a v0.13 carry-over |
| 6  | Tiedtke | OPERATIONAL | GPU-batched (`cumulus_tiedtke_jax`); savepoint-parity; requires active flux-form moisture advection (`use_flux_advection=True`, `moist_adv_opt=1/2`) so WRF `RQVFTEN` is available |
| 14 | KIM Simplified Arakawa-Schubert | REFERENCE-ONLY | fp64 single-column oracle staged; JAX kernel is a v0.13 carry-over |
| 16 | New Tiedtke | REFERENCE-ONLY | shares Tiedtke kernel but NOT separately source-gated; fail-closed |
| 94 | 2015 GFS SAS / HWRF | REFERENCE-ONLY | v0.17 fp64 pristine-WRF savepoints staged; shared JAX endpoint RED vs oracle; not operationally scan-wired |
| 95 | Previous GFS SAS / HWRF OSAS | REFERENCE-ONLY | v0.17 fp64 pristine-WRF savepoints staged; shared JAX endpoint RED vs oracle; not operationally scan-wired |
| 96 | Previous new GFS SAS / YSU NSAS | REFERENCE-ONLY | v0.17 fp64 pristine-WRF savepoints staged; shared JAX endpoint RED vs oracle; not operationally scan-wired |

### PBL — `bl_pbl_physics`

| Code | Scheme | Status | Note |
|------|--------|--------|------|
| 0  | disabled | OPERATIONAL | no PBL mixing |
| 1  | YSU | OPERATIONAL | jit/vmap-traceable; savepoint-parity (pair with sfclay=1) |
| 2  | MYJ | OPERATIONAL | v0.13 traceable; **mandatorily paired with `sf_sfclay_physics=2`**; savepoint-parity |
| 5  | MYNN | OPERATIONAL | **default**; Tier-4 RMSE vs CPU-WRF corpus (pair with sfclay=5) |
| 7  | ACM2 | OPERATIONAL | jit/vmap-traceable; savepoint-parity (pair with sfclay=7 or 1) |
| 8  | BouLac | OPERATIONAL | reuses qke TKE leaf; savepoint-parity |
| 99 | MRF | OPERATIONAL | v0.13 jit/vmap port of `module_bl_mrf.F`; savepoint-parity (consumes sfclay=1) |

### Surface layer — `sf_sfclay_physics`

| Code | Scheme | Status | Note |
|------|--------|--------|------|
| 0  | disabled | OPERATIONAL | no surface-layer fluxes |
| 1  | revised-MM5 (`sfclayrev`) | OPERATIONAL | savepoint-parity |
| 2  | Janjic Eta surface layer | OPERATIONAL | v0.13 traceable; **mandatorily paired with `bl_pbl_physics=2`**; savepoint-parity |
| 3  | NCEP-GFS surface layer | OPERATIONAL | v0.13 Tier-3; fp64 pristine-WRF oracle; land/soil blocks bypassed |
| 5  | MYNN surface layer | OPERATIONAL | **default**; Tier-4 RMSE vs CPU-WRF corpus |
| 7  | Pleim-Xiu surface layer | OPERATIONAL | savepoint-parity |
| 91 | old MM5 surface layer | OPERATIONAL | v0.13 Tier-3; classic 4-regime Monin-Obukhov; fp64 oracle |

### Land surface — `sf_surface_physics`

| Code | Scheme | Status | Note |
|------|--------|--------|------|
| 0  | disabled | OPERATIONAL | no land-surface model |
| 1  | thermal-diffusion slab LSM | REFERENCE-ONLY | JAX-ported + fp64 oracle, but needs a TSLB land carry + GSW/GLW forcing + TMN/THC/EMISS statics; LSM hook deferred |
| 2  | Noah classic | OPERATIONAL | 4-layer land carry; savepoint-parity |
| 3  | RUC LSM | SCAN-WIRED via explicit bundles (API only) | v0.3.4: faithful JAX LSMRUC port (snow, frozen soil, mosaic); explicit `ruc_static`/`ruc_land` via the scan API with MYNN-SL + Thompson -- `gpuwrf run`/nested pipeline still reject sf=3 (`_SUPPORTED_NESTED_LAND_OPTIONS=(0,4)`); CPU-oracle-qualified (fp64 ≤1.3e-10 vs pristine WRF, 48 regimes x 12 steps); WRF `SFCDIAGS_RUCLSM` 2-m diagnostics not ported; GPU/coupled-forecast qualification pending; sea ice fails closed |
| 4  | Noah-MP | OPERATIONAL | **default**; set `use_noahmp=True`; savepoint-parity |

### Shortwave radiation — `ra_sw_physics`

| Code | Scheme | Status | Note |
|------|--------|--------|------|
| 0  | disabled | OPERATIONAL | no SW radiation |
| 1  | Dudhia shortwave | OPERATIONAL | Stephens-1984 broadband; held-rate RTHRATEN; scan-wired with RRTMG/RRTM LW |
| 2  | GSFC (Chou-Suarez) shortwave | OPERATIONAL | v0.13 Tier-3; fp64 pristine-WRF oracle (~1e-12); held-rate RTHRATEN |
| 4  | RRTMG shortwave | OPERATIONAL | **default**; operational radiation slot runs RRTMG SW+LW |
| 5  | Goddard shortwave (new) | REFERENCE-ONLY | v0.17 RED; WRF source and `BROADBAND_CLOUD_GODDARD.bin` located, but no full `goddardrad('sw')` oracle or JAX kernel yet |
| 99 | GFDL (Eta) shortwave | REFERENCE-ONLY | v0.17 RED; ETARA source/tables located, but no standalone ETARA oracle or JAX kernel yet |

### Longwave radiation — `ra_lw_physics`

| Code | Scheme | Status | Note |
|------|--------|--------|------|
| 0  | disabled | OPERATIONAL | no LW radiation |
| 1  | classic RRTM longwave | OPERATIONAL | AER 16-band; JAX-traceable `ra_lw_rrtm_jax`; held-rate RTHRATEN |
| 4  | RRTMG longwave | OPERATIONAL | **default** |
| 5  | GSFC/Goddard NUWRF longwave | REFERENCE-ONLY | fp64 single-column oracle staged (`module_ra_goddard.F:lwrad`); JAX kernel a v0.13 carry-over (~12.5k-LOC NUWRF SW+LW module, ~11.8k LW coefficients) |
| 99 | GFDL (Eta) longwave | REFERENCE-ONLY | v0.17 RED; ETARA source/tables located, but no standalone ETARA oracle or JAX kernel yet |

SW and LW are selected and dispatched **independently**. Whatever SW scheme is
chosen is composed with the chosen LW scheme as the held-rate RTHRATEN θ
tendency. The surface SWDOWN / GSW / GLW **history diagnostics** remain
RRTMG-derived regardless of which SW/LW θ-tendency scheme is active.

### Status counts (derived, v0.17)

| Parameter            | OPERATIONAL | REFERENCE-ONLY |
|----------------------|-------------|----------------|
| `mp_physics`         | 10 | 0 |
| `cu_physics`         | 5 | 7 |
| `bl_pbl_physics`     | 7 | 0 |
| `sf_sfclay_physics`  | 7 | 0 |
| `sf_surface_physics` | 3 | 1 |
| `ra_sw_physics`      | 4 | 2 |
| `ra_lw_physics`      | 3 | 2 |
| `sf_urban_physics`   | 2 | 2 |
| `sf_lake_physics`    | 1 | 1 |

(Counts include the `0`/disabled option, which is operationally wired.)

### Dynamics / numerics

`rk_ord=3` (WRF name; the port also accepts `rk_order`; RK3 only); `diff_opt` 0/1/2; `km_opt` 0/1/4; `diff_6th_opt` 0/2
(2 = monotonic 6th-order filter, no up-gradient flux); `damp_opt` 0/3 (3 =
upper-level w-Rayleigh); `w_damping` 0/1. Urban/lake defaults remain
`sf_urban_physics=0` and `sf_lake_physics=0`. `sf_urban_physics=1` (single-layer
urban canopy model, v0.4.0) runs under `gpuwrf run` with `sf_surface_physics=4`
(Noah-MP) only: CPU-oracle-qualified step-by-step against pristine WRF
(`proofs/v040/urban_slucm`), GPU/coupled-forecast qualification pending; the
CPU-history replay driver refuses it, and URBPARM.TBL `CH_SCHEME=1`, `GROPTION=1`,
`IRI_SCHEME=1`, `AHOPTION`/`ALHOPTION=1`, NUDAPT morphology (`MH_URB2D>0`),
WUDAPT/LCZ and `slucm_distributed_drag` are refused. BEP/BEM (`sf_urban_physics=2/3`)
and Lake (`sf_lake_physics=1`) are accepted only as G3 reference-only
selections and are rejected operationally. BEP/BEM now has [pristine numerical
column fixtures and qualified component kernels](../proofs/v040/urban_bep_bem/README.md);
full canopy/building energy and the urban YSU/MYJURB/BouLac PBL consumers remain
unported. The 3-D closures `km_opt=2/3/5` fail
closed (transition: constant-K `diff_opt=2`/`km_opt=1`).

### Mandatory WRF pairing enforced

MYJ PBL (`bl_pbl_physics=2`) <-> Janjic Eta surface layer
(`sf_sfclay_physics=2`) must be selected together (or neither as 2). Selecting
exactly one as 2 fails closed both at validation and in the dispatcher.

## Environment knobs that change operational behaviour

* **`GPUWRF_GWD_NESTED`** (default `1` = ON). Orographic gravity-wave drag +
  flow blocking (`gwd_opt=1`, Kim-GWDO of Choi & Hong 2015) on the **nested**
  pipeline. In v0.12.0 this was gated OFF by default because the 24 h
  nested-1 km + GWD run exceeded the single-GPU fp64 VRAM ceiling (~28 GB) at
  ~sim-hr 7. v0.13's RRTMG g-point + optics/taumol VRAM chunking (SW −88.6 % /
  LW −43.6 %) gave enough headroom that the run now passes `PIPELINE_GREEN`, so
  GWD is **ENABLED by default**; set `GPUWRF_GWD_NESTED=0` to force it off for a
  memory-tighter config. `gwd_opt=1` requires the sub-grid orography statics
  (VAR/CON/OA1-4/OL1-4) in `wrfinput`. `gwd_opt=3` (GSL drag suite) is not wired.
* **`GPUWRF_FINITE_CHECK`** (default `1` = ON). Fail-fast NaN/Inf detector for
  prognostic forecast state at chunk/output boundaries. On first non-finite value
  it raises `NonFiniteStateError` with domain, field, vertical level, step, and
  sim-time before `wrfout` writing. Set `GPUWRF_FINITE_CHECK=0` only for explicit
  max-performance experiments; it does not modify state values.

## Recognized non-enumerated controls (advection, GWD, MYNN-EDMF, cadence)

These real WRF keys are recognized and gated to their operationally-wired
value(s); any other value fails closed (or, for the cadence keys, warns and
runs):

* **Advection orders** frozen to `h=5 / v=3` (5th-order horizontal, 3rd-order
  vertical — the WRF real-data default). `moist_adv_opt` / `scalar_adv_opt`
  accept 0 (standard, WRF `ORIGINAL`: plain transport, no limiter), 1
  (positive-definite, the Registry default), 2 (monotonic); the WENO variants
  (3/4) are not wired. ≤ v0.3.4 ran option 0 — and an omitted `moist_adv_opt` —
  without any dycore moisture transport (see `KNOWN_ISSUES.md`).
* **`gwd_opt`** 0/1 (see `GPUWRF_GWD_NESTED` above); 3 not wired.
* **`slope_rad`** 0/1 and **`topo_shading`** 0/1 (with `shadlen`) are bound per
  domain (RRTMG SW slope radiation / topographic shadowing).
* **`topo_wind`** 0/1/2 (v0.4.1, per domain): WRF's `start_em` surface-wind
  correction fields CTOPO/CTOPO2 (1 = Jiménez & Dudhia 2012 from `VAR_SSO` and the
  terrain Laplacian, 2 = Mass & Ovens from the geogrid `VAR`). As in WRF 4.7.1 they
  are read only by YSU (`bl_pbl_physics=1`) and Shin-Hong (11): extra surface drag in
  the momentum solve and, for option 1 in valleys, the CTOPO2 blend of U10/V10 toward
  the lowest model wind. With MYNN or any other PBL the option changes nothing (WRF
  behaves the same) and the port warns. `topo_wind=1` refuses a `wrfinput` without
  `VAR_SSO` (`GOT_VAR_SSO=0`), like WRF's `start_em.F:222`; WPS writes `VAR_SSO` only
  when the `varsso` dataset named in `GEOGRID.TBL` is present (for `lowres` it is
  `varsso_10m`). Two-way feedback (`feedback=1`) feeds the nest CTOPO/CTOPO2 back to
  the parent after its first step, as WRF does (CPU-tested only). Qualification:
  24 h GPU runs match original CPU-WRF (D6) for `topo_wind=1` on Swiss YSU and
  Shin-Hong and on the Tenerife 3/1 km YSU nests, and for `topo_wind=2` only on
  the Tenerife 9 km YSU domain. The `topo_wind=1` YSU programs carry a compiled-kernel stack flag
  (400–496 B in the surface-layer kernel), disclosed in the support matrix.
* **MYNN-EDMF sub-options** gated to the WRF default sub-config that the port runs:
  `bl_mynn_edmf=1`, `edmf_mom=1`, `edmf_tke=0`, `mixscalars=1`, `mixqt=0`,
  `edmf_dd=0`, `mixlength=1`, `icloud_bl=1` (the MYNN sub-grid clouds feed RRTMG).
  `icloud_bl=0`, `bl_mynn_mixlength=0/2` and `bl_mynn_tkeadvect=.true.` are not
  bound and fail closed (≤ v0.3.3 wrongly accepted `icloud_bl=0`/`mixlength=2` and
  refused `icloud_bl=1`).
* **`icloud`** 1 (default), 2 (`cal_cldfra2`), 3 (`cal_cldfra3`) and 0 (cloud-free radiation,
  v0.4.2) are bound, experimental; 0/2/3 replace WRF's whole `icloud=1` block including the
  `icloud_bl` merge, RRTMG 4/4 only, `icloud=3` refuses `mp_physics=0/1/3`. See
  [radiation-cloud-fraction.md](radiation-cloud-fraction.md).
* **`aer_opt`** 0 (default), 1 (Tegen climatology) and 3 (Thompson `mp_physics=28` aerosol) are bound
  (v0.4.1, one value for all domains): RRTMG shortwave (`ra_sw_physics=4`) on every domain; `aer_opt=3`
  also needs `mp_physics=28`, a single domain and `wif_input_opt=1`; `aer_opt=2` is refused. Longwave
  carries no aerosol. See [AEROSOL.md](AEROSOL.md).
* **`radt`** and **`cudt`** are bound per domain (radiation cadence; KF STEPCU).
  An **omitted `radt`** warns: WRF's default `radt = 0` calls radiation every step,
  the port runs its driver cadence (30 min native/nested) — set `radt` explicitly.
  Omitted-key audit: every other bound key's omitted value equals the
  WRF Registry default, except the already-documented substitutions: omitted scheme
  selectors (`mp/bl_pbl/sf_sfclay/ra_lw/ra_sw_physics`) run the release suite with a
  warning, an omitted `sf_surface_physics` runs 0 (WRF -1; `physics_suite` fills it),
  the replay driver's fixed harness values (`time_step_sound`, `sf_surface_physics`,
  `sst_update`, warned), and `diff_opt`/`km_opt` (WRF fatal when omitted; the port
  warns and runs 0/0).
  **`bldt`** — the port runs PBL **every dynamics step**; a positive interval is a
  non-fatal approximation warning (the run proceeds), not a rejection.

<a id="cli-binding-v034"></a>

## What `gpuwrf run` binds from `namelist.input` (v0.3.4)

**≤ v0.3.3 silently ignored non-default physics** (see `KNOWN_ISSUES.md`): the CLI
never read `mp_physics`, `bl_pbl_physics`, `sf_sfclay_physics`, `ra_lw_physics`,
`ra_sw_physics` or the `&dynamics` damping/filter knobs, and ran the release suite.
From v0.3.4 (`src/gpuwrf/io/namelist_binding.py`):

* **Bound per domain** (native single-root / live-nested driver and the replay
  driver): `mp_physics`, `bl_pbl_physics`, `sf_sfclay_physics`, `ra_lw_physics`,
  `ra_sw_physics`, `cu_physics`, `sf_urban_physics`, `sf_lake_physics`,
  `moist_adv_opt`, `scalar_adv_opt` (omitted → Registry default 1; ≤ v0.3.4 bound 0), `epssm`,
  `damp_opt`, `zdamp`, `dampcoef`, `w_damping`, `diff_6th_opt`, `diff_6th_factor`,
  `khdif`, `kvdif`, `c_s`, `c_k`, `mix_isotropic`, `mix_upper_bound`,
  `tke_upper_bound`, `shadlen`, `cam_abs_freq_s` (CAM `ra_lw_physics=3` absorptivity refresh,
  single value for all domains). These keys were already bound: `radt`, `cudt`,
  `use_mp_re`, `gwd_opt`, `topo_shading`, `slope_rad`, `diff_opt`, `km_opt`,
  `h_sca_adv_order`, `time_step_sound`,
  `top_lid`, `sf_surface_physics` (native: 0 or 4), `sst_update`. `physics_suite =
  'CONUS'/'tropical'` fills omitted (or `-1`) scheme keys exactly like WRF.
* An **omitted `&dynamics` knob runs the WRF Registry default** (epssm 0.1, w_damping 0,
  diff_6th_opt 0, damp_opt 3, zdamp 5000, dampcoef 0.2, diff_6th_factor 0.12; ≤ v0.3.3
  hard-wired 0.5 / 1 / 2 regardless). An **omitted scheme key** runs the release suite
  (Thompson / MYNN / MYNN-SL / RRTMG) with a warning — WRF itself leaves it at -1 unless a
  `physics_suite` fills it. The release namelists set every one of these keys explicitly, so
  they produce the byte-identical program.
* **Refused before any compute** (`NamelistNotHonouredError`): any explicit
  `&physics`/`&dynamics`/`&noah_mp` value of a key the port does not bind that
  differs from the WRF Registry default it runs (e.g. `smdiv`, `rk_ord`,
  `non_hydrostatic=.false.`, any Noah-MP `dveg`/`opt_*`), unknown keys, native land
  options other than 0/4, `hypsometric_opt` ≠ 2, `(diff_opt, km_opt)` pairs without an operational
  diffusion path (only diff_opt 0, 1/4 and 2/3 run; constant-K `km_opt=1` is not CLI-bound and
  traced as *no* diffusion; `km_opt=2`/`5` are unqualified v0.22 scaffolds that give NaN under the
  release REAL carry — refused in v0.3.4), PBL schemes that need the revised-MM5 surface layer
  (`bl_pbl_physics=1/7/8/11/12/99` require `sf_sfclay_physics=1`), and per-domain selections that WRF
  itself refuses or overrides (`share/module_check_a_mundo.F`: `sf_surface`,
  `sf_sfclay`, `ra_lw`, `ra_sw` equal on all domains; `bl_pbl`, `cu`, `gwd_opt` equal
  or 0; WRF runs the innermost domain's `mp_physics` everywhere).
* **Warnings (the run proceeds)**: the CPU-history replay / single non-d01 domain
  driver integrates at its fixed 10 s step with 10 sound steps and hourly CPU-WRF land
  replay, so `time_step`, `time_step_sound`, `sf_surface_physics` and `sst_update` are
  not honoured there; output-only `do_radar_ref` / `prec_acc_dt` fields are not
  written; `fractional_seaice` is exact only on ice-free domains.

### Per-code CLI support matrix (measured)

<!-- O1NLBIND_MATRIX -->

Measured by tracing the production step (`_advance_chunk_fori`, one step) through the real CLI loader on the bundled Swiss case with the release defaults (CPU, `proofs/evidence_d69ca80d5b/probe.py`; raw data `proofs/evidence_d69ca80d5b/cli_support_matrix.json`). *traces* = the namelist value reaches the bound `OperationalNamelist` and the program builds; it is **not** a forecast or GPU qualification. *refused/crash* rows show what the pipeline did before the v0.3.4 CLI refusals (the CLI now stops these before compute). The `diff_opt=2, km_opt=2/5` rows trace, but executing them under the release defaults gives NaN (evidence-b768c9c41e, 2026-10-10): the CLI refuses both in v0.3.4.

| namelist edit (bundled Swiss case d01, release defaults) | bound | program changes | result | evidence |
|---|---|---|---|---|
| `bl_pbl_physics=1, sf_sfclay_physics=1` | True | True | traces | pre-rebase (main 643416607) |
| `cu_physics=1` | True | True | traces | pre-rebase (main 643416607) |
| `cu_physics=2` | True | True | traces | pre-rebase (main 643416607) |
| `cu_physics=3` | True | True | traces | pre-rebase (main 643416607) |
| `cu_physics=6` | True | True | traces | pre-rebase (main 643416607) |
| `cu_physics=16` | True | True | traces | pre-rebase (main 643416607) |
| `diff_opt=0, km_opt=0` | True | True | traces | pre-rebase (main 643416607) |
| `diff_opt=2, km_opt=1` | True | True | traces | pre-rebase (main 643416607) |
| `diff_opt=2, km_opt=2` | True | True | traces | pre-rebase (main 643416607) |
| `diff_opt=2, km_opt=3` | True | True | traces | pre-rebase (main 643416607) |
| `diff_opt=2, km_opt=5` | True | True | traces | pre-rebase (main 643416607) |
| `damp_opt=0` | True | True | traces | pre-rebase (main 643416607) |
| `w_damping=0` | True | True | traces | pre-rebase (main 643416607) |
| `diff_6th_opt=0` | True | True | traces | pre-rebase (main 643416607) |
| `epssm=0.1` | True | True | traces | pre-rebase (main 643416607) |
| `sf_surface_physics=0` | True | True | traces | pre-rebase (main 643416607) |
| `sf_surface_physics=1` | None | None | refused/crash: ValueError: d01: sf_surface_physics=1 is not wired in the standalone nested pipeline (supported: 0 = prescribed bulk surface, 4 = Noah-MP). Refusing t | pre-rebase (main 643416607) |
| `mp_physics=0` | True | True | traces | pre-rebase (main 643416607) |
| `mp_physics=1` | True | True | traces | final (main dee37ef2a) |
| `mp_physics=2` | True | True | traces | final (main dee37ef2a) |
| `mp_physics=3` | True | True | traces | final (main dee37ef2a) |
| `mp_physics=4` | True | True | traces | final (main dee37ef2a) |
| `mp_physics=6` | True | True | traces | final (main dee37ef2a) |
| `mp_physics=10` | True | True | traces | final (main dee37ef2a) |
| `mp_physics=13` | True | True | traces | final (main dee37ef2a) |
| `mp_physics=14` | True | True | traces | final (main dee37ef2a) |
| `mp_physics=16` | True | True | traces | final (main dee37ef2a) |
| `mp_physics=24` | True | None | refused/crash: NotImplementedError: GPUWRF_ROOT_SCALAR_BDY_RK1 covers ('qv', 'qc', 'qr', 'qi', 'qs', 'qg', 'Ni', 'Nr'); 'qh' is not represented | pre-rebase (main 643416607) |
| `mp_physics=26` | True | None | refused/crash: NotImplementedError: GPUWRF_ROOT_SCALAR_BDY_RK1 covers ('qv', 'qc', 'qr', 'qi', 'qs', 'qg', 'Ni', 'Nr'); 'qh' is not represented | pre-rebase (main 643416607) |
| `mp_physics=28` | True | None | refused/crash: NotImplementedError: GPUWRF_ROOT_SCALAR_BDY_RK1 covers ('qv', 'qc', 'qr', 'qi', 'qs', 'qg', 'Ni', 'Nr'); 'nwfa' is not represented | pre-rebase (main 643416607) |
| `mp_physics=97` | True | True | traces | final (main dee37ef2a) |
| `bl_pbl_physics=0, sf_sfclay_physics=0` | True | True | traces | pre-rebase (main 643416607) |
| `bl_pbl_physics=2, sf_sfclay_physics=2` | True | True | traces | pre-rebase (main 643416607) |
| `bl_pbl_physics=3, sf_sfclay_physics=3` | True | True | traces | pre-rebase (main 643416607) |
| `bl_pbl_physics=7, sf_sfclay_physics=7` | True | None | refused/crash: UnsupportedSchemeSelection: surface-layer/PBL pairing violation: bl_pbl_physics=7 (YSU/ACM2/BouLac/Shin-Hong/GBM/MRF) re-derives its surface-layer for | pre-rebase (main 643416607) |
| `bl_pbl_physics=8, sf_sfclay_physics=1` | True | True | traces | final (main dee37ef2a) |
| `bl_pbl_physics=11, sf_sfclay_physics=1` | True | True | traces | pre-rebase (main 643416607) |
| `bl_pbl_physics=12, sf_sfclay_physics=1` | True | True | traces | final (main dee37ef2a) |
| `bl_pbl_physics=99, sf_sfclay_physics=1` | True | True | traces | pre-rebase (main 643416607) |
| `bl_pbl_physics=1, sf_sfclay_physics=91` | True | None | refused/crash: UnsupportedSchemeSelection: surface-layer/PBL pairing violation: bl_pbl_physics=1 (YSU/ACM2/BouLac/Shin-Hong/GBM/MRF) re-derives its surface-layer for | pre-rebase (main 643416607) |
| `ra_lw_physics=0` | True | True | traces | pre-rebase (main 643416607) |
| `ra_lw_physics=1` | True | True | traces | pre-rebase (main 643416607) |
| `ra_lw_physics=31, ra_sw_physics=0` | True | True | traces | pre-rebase (main 643416607) |
| `ra_sw_physics=0` | True | True | traces | pre-rebase (main 643416607) |
| `ra_sw_physics=1` | True | True | traces | pre-rebase (main 643416607) |
| `ra_sw_physics=2` | True | True | traces | HEAD e90c1d4f4 (main dee37ef2a) |
| `mp_physics=40` | True | None | refused/crash: NotImplementedError: GPUWRF_ROOT_SCALAR_BDY_RK1 covers ('qv', 'qc', 'qr', 'qi', 'qs', 'qg', 'Ni', 'Nr'); 'Ns' is not represented | final v1 (candidate c82b9b75b; island arms superseded) |
| `bl_pbl_physics=9` | True | True | traces | final v1 (candidate c82b9b75b; island arms superseded) |
| `diff_opt=2, km_opt=1, khdif=100, kvdif=1` | True | True | traces | final v1 (candidate c82b9b75b; island arms superseded) |
| `bl_pbl_physics=7, sf_sfclay_physics=1` | True | True | traces | HEAD e90c1d4f4 (main dee37ef2a) |
| `sf_sfclay_physics=1` | True | True | traces | final (main dee37ef2a) |
| `sf_sfclay_physics=7` | True | True | traces | final (main dee37ef2a) |
| `sf_sfclay_physics=91` | True | True | traces | final (main dee37ef2a) |
| `cu_physics=5` | True | True | traces | rebased 1188aba98 (main b5100f705) |
| `cu_physics=93` | True | True | traces | rebased 1188aba98 (main b5100f705) |
| `ra_lw_physics=3, ra_sw_physics=3` | True | True | traces | rebased 2f9004938 (main 14253f8ca, +CAM radiation change) |
| `ra_lw_physics=3, ra_sw_physics=3, cam_abs_freq_s=10800` | True | True | traces | rebased 2f9004938 (main 14253f8ca, +CAM radiation change) |

| release identity | base sha | candidate sha | identical |
|---|---|---|---|
| pre-rebase (main 643416607) :: cpu | `2bf12cb8374d` | `2bf12cb8374d` | True |
| final v1 (candidate c82b9b75b; island arms superseded) :: cpu | `2bf12cb8374d` | `2bf12cb8374d` | True |
| final (main dee37ef2a) :: cpu | `2bf12cb8374d` | `2bf12cb8374d` | True |
| final Canary d01 (main dee37ef2a) :: s0_case_20260725 | `6fc715a2bd63` | `6fc715a2bd63` | True |
| HEAD e90c1d4f4 (main dee37ef2a) :: cpu | `2bf12cb8374d` | `2bf12cb8374d` | True |
| HEAD e90c1d4f4 Canary d01 (main dee37ef2a) :: s0_case_20260725 | `6fc715a2bd63` | `6fc715a2bd63` | True |
| rebased 1188aba98 (main b5100f705) :: cpu | `2bf12cb8374d` | `2bf12cb8374d` | True |
| rebased 1188aba98 Canary d01 (main b5100f705) :: s0_case_20260725 | `6fc715a2bd63` | `6fc715a2bd63` | True |
| rebased 2f9004938 (main 14253f8ca, +CAM radiation change) :: cpu | `2bf12cb8374d` | `2bf12cb8374d` | True |
| rebased 2f9004938 Canary d01 (main 14253f8ca) :: s0_case_20260725 | `6fc715a2bd63` | `6fc715a2bd63` | True |

## Opt-in stochastic controls

| Controls | Operational scope | Qualification |
|---|---|---|
| `skebs`, `stoch_force_opt`, `sppt`, `spp`, `spp_conv`, `spp_pbl`, `spp_lsm`, `rand_perturb` = 1 in `&stoch` | Native WRF patterns/RNG, RK forcing, MYNN SPP, parent SINT and exact restart. SPPT: PBL0/5, CU0/1, GWDO with MYNN; SPP-GSL GWDO3 refused. Original convection/LSM SPP physical no-ops and diagnostic `rand_perturb` preserved. | CPU-oracle-qualified; GPU/coupled-forecast qualification pending. Compiler profile, controls and limits: [stochastic.md](stochastic.md). Defaults remain OFF. |

## Out-of-scope features (documented decisions, fail closed)

These WRF capabilities are deliberately **not ported**. Selecting a truthy
(non-zero / `.true.`) value for the corresponding switch fails closed with a
scope decision and the disable/alternative recipe — it is never silently
ignored:

| Feature                                    | Switch(es)                          | Disable with |
|--------------------------------------------|-------------------------------------|--------------|
| WRF-Chem coupled chemistry/aerosols        | `chem_opt`                          | `chem_opt=0` |
| WRF-Fire (SFIRE) wildfire spread           | `ifire`                             | `ifire=0`    |
| WRF-Hydro hydrological coupling            | `wrf_hydro`                         | disable coupler |
| FDDA spectral/obs/surface nudging          | `grid_fdda=2`, `obs_nudge_opt`, `grid_sfdda` | `=0` (or `grid_fdda=1`) |
| Moving / vortex-following nests            | `vortex_interval`, `num_moves`      | static nest only |
| Wind-farm / turbine-drag parameterization  | `windfarm_opt`                      | `windfarm_opt=0` |
| 3-D ocean (PWP; 1-D OML is experimental) | `sf_ocean_physics=2` | `sf_ocean_physics=1` (Noah-MP, no SST forcing) or 0 |
| Time-varying SST lower-boundary update     | `sst_update`                        | `sst_update=0` |

## Bring-your-WRF-namelist transition recipe

To run an existing real-data WRF `namelist.input` on the port today:

* Physics suite: pick from the **`[OPERATIONAL]`** entries in the tables above
  (the operational default is `mp_physics=8` Thompson, `bl_pbl_physics=5` MYNN,
  `sf_sfclay_physics=5` MYNN-SL, `cu_physics=0` no-cumulus, `sf_surface_physics=4`
  Noah-MP + `use_noahmp`, `ra_lw_physics=4` / `ra_sw_physics=4` RRTMG). A
  **`[REFERENCE-ONLY]`** scheme (SAS `cu=4/94/95/96`, Grell-3D `cu=5`, KSAS
  `cu=14`, New-Tiedtke `cu=16`, Grell-Devenyi `cu=93`, previous-KF `cu=99`,
  SSiB `sf_surface=8`, Shin-Hong `bl=11`, GBM `bl=12`,
  GSFC/Goddard LW `ra_lw=5`, Goddard SW `ra_sw=5`, GFDL-Eta `ra_lw=99` /
  `ra_sw=99`, BEP/BEM `sf_urban_physics=2/3`, Lake `sf_lake_physics=1`) is **rejected by
  `gpuwrf run`** — it is for reference comparisons only; the error names the
  operational swap.
* Turbulence/diffusion: WRF's recommended real-data defaults `diff_opt=1`,
  `km_opt=4` (2-D Smagorinsky) **run as-is** (see the honesty note below). If you
  use a 3-D closure (`km_opt=2/3/5`), switch to **constant-K: `diff_opt=2`,
  `km_opt=1`** (or `diff_opt=0`).
* Turn off any out-of-scope switch in the table above (`chem_opt=0`,
  `grid_fdda=0`, `sppt=0`, `sf_ocean_physics=0`, ...). For operational runs,
  also keep G3 reference-only Urban/Lake disabled (`sf_urban_physics=0`,
  `sf_lake_physics=0`).

## Known compatibility limitations (honest)

* **No bit-identity claim.** This is a WRF-compatible reimplementation, not a
  bit-true Fortran port; expect operational (RMSE-class) agreement, not byte
  equality. The dominant open fidelity gap is the **24 h forecast-skill
  equivalence (T2/U10/V10) vs CPU-WRF** (KNOWN_ISSUES KI-9); see that file for
  the full carry-over list.
* **2-D Smagorinsky vs 3-D closures.** WRF's recommended real-data turbulence
  settings `diff_opt=1` (2nd-order on coordinate surfaces) + `km_opt=4`
  (horizontal Smagorinsky) **are implemented and operationally wired** (WRF
  `smag2d_km`, parity in `proofs/v090/diffopt1_smagorinsky_parity.json`), and
  `diff_opt=2`/`km_opt=3` runs the literal 3-D Smagorinsky; `km_opt=2/5` are refused in v0.3.4. The
  constant-K path `diff_opt=2`/`km_opt=1` exists only for programmatic idealized
  runs (`const_nu_m2_s`); `gpuwrf run` refuses it (v0.3.4: it does not bind
  `khdif`/`kvdif`). The Smagorinsky parity scope is
  the documented idealized-slab reduction (unit map factors, flat-eta
  `zx=zy=0`); the slope-correction branch is gated on `diff_opt==2`. The 3-D
  closures `km_opt=2` (3-D TKE), `km_opt=3` (3-D Smagorinsky) and `km_opt=5`
  (SMS-3DTKE) are **not** implemented and fail closed — transition recipe:
  **switch to constant-K `diff_opt=2 / km_opt=1`** (vertical mixing then comes
  from the PBL scheme).
* The scheme catalog reflects **WRF v4** option codes
  (`WRF/run/README.namelist`); re-audit on a WRF version bump using the
  per-entry `source_lines` references in `wrf_scheme_catalog.py`.
* The validator checks *selected* options, not namelist completeness. It does
  not (yet) validate non-physics consistency (timestep CFL, domain ratios, IO
  intervals); those remain the user's responsibility / a downstream concern.

## Where this lives

* `src/gpuwrf/io/wrf_scheme_catalog.py` — full WRF v4 code->name enumeration.
* `src/gpuwrf/io/scheme_catalog.py` — the machine-readable five-status support
  catalog (`implemented` / `reference_only` / `recognized_approximated` /
  `recognized_fail_closed` / `out_of_scope`), the public honesty contract.
  `_IMPLEMENTED` is the OPERATIONAL ground truth (mirrors
  `operational_mode._SCAN_WIRED_OPTIONS`); `_REFERENCE_ONLY` is the
  accepted-but-not-operational set. `classify_scheme()`,
  `classify_feature_switch()`, `classify_control()`, `iter_full_catalog()`,
  `status_counts()`, and `assert_catalog_consistent()` (the anti-over-claim
  invariants vs the frozen accept-matrix and the operational scan-wired set).
* `src/gpuwrf/io/namelist_check.py` — fail-closed entrypoints:
  `validate_namelist()` (the validation layer: scheme support + out-of-scope
  features; **accepts** `reference_only` schemes so reference comparisons can run)
  and `validate_operational_namelist()` (the **operational** layer: runs
  `validate_namelist()` then *additionally* rejects `reference_only` selections
  via `classify_scheme`/`SupportStatus` — raising `NotOperationallyWiredError`).
  The `gpuwrf run` CLI calls `validate_operational_namelist()` before any heavy
  import, so an operational forecast can never silently substitute a different
  scheme. `validate_supported_namelist()` remains the scheme-only checker they
  compose; `collect_namelist_warnings()` surfaces the `cudt`/`bldt`
  every-step approximation warnings.
* `src/gpuwrf/coupling/physics_dispatch.py` — the operational dispatcher:
  `resolve_physics_suite()` (fail-closed `(family, option) -> scheme` routing,
  MYJ-pairing enforcement) and `dispatch_matrix()` (one row per routable option,
  each carrying `gpu_runnable`). Some reference-only options carry a routable row
  flagged `gpu_runnable=False` (SAS `cu=4/94/95/96`, New-Tiedtke `cu=16`, slab
  `sf_surface=1`); others have no routable entry at all (Grell-3D `cu=5`, KSAS
  `cu=14`). Either way the authoritative OPERATIONAL discriminator is
  `scheme_catalog._IMPLEMENTED`, not dispatch-matrix presence.
* `src/gpuwrf/contracts/physics_registry.py` — the authoritative
  accepted matrix (`ACCEPTED_*`) and the per-scheme field/carry registry.
* `src/gpuwrf/contracts/physics_interfaces.py` — the frozen per-scheme
  `PhysicsStepSpec` adapter contracts (`SCHEME_STEP_SPECS`); note these specs
  exist for *every accepted* option (including reference-only), so spec presence
  is **not** the operational discriminator — `scheme_catalog._IMPLEMENTED` is.
* `tests/test_namelist_check.py`, `tests/test_scheme_catalog_fail_closed.py` —
  the compatibility test suites.
* [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) — the open issues and deferred
  carry-overs (24 h skill gap, scheme long-tail, VRAM limits).

## Grid analysis nudging (`grid_fdda=1`, added in v0.4.0)

`grid_fdda=1` runs WRF's PSU grid analysis nudging (`phys/module_fdda_psufddagd.F` `fddagd`) toward the
real.exe analysis file `wrffdda_d0N` (auxinput10, `gfdda_inname`, NetCDF `io_form_gfdda=2`) in both CLI
pipelines. Bound `&fdda` keys: `gfdda_interval_m` (or `gfdda_interval`), `gfdda_end_h`, `fgdt`
(`STEPFG = max(nint(fgdt*60/dt),1)`), `fgdtzero`, `guv`/`gt`/`gq`, `if_no_pbl_nudging_uv/t/q` (needs
`bl_pbl_physics=5`, the PBLH carrier), `if_zfac_uv/t/q` + `k_zfac_*`, `if_ramping`, `dtramp_min`. Per-domain
`&fdda` entries that are not written take the WRF Registry default like a Fortran namelist read (`grid_fdda = 1,`
nudges d01 only; `guv = 3e-4,` leaves the other domains at 0). Records are read
at a WRF auxinput10 alarm, including an alarm at `gfdda_end_h` when the run steps past it.
The record's `Times` must match the actual step-entry clock exactly. For example, with a 54 s step,
hourly records fail at the first hourly read (01:00:18 relative to the start), while 3 h and 6 h
records align. A missing match is a setup error. The first-interval OLD
analysis is the model state at step 1 (WRF `fddagd_driver`). The coupled tendencies follow WRF's
`calculate_phy_tend` → `phy_fg_ten` (`add_a2a`/`add_c2c_*`, specified ring excluded) → `conv_t_tendf_to_moist`
→ RK, and the held rates are decoupled with the end-of-step mass (`phy_prep_part2`); the analysis pair and the
held rates are restart fields. Refused: `grid_fdda=2` (spectral), `grid_sfdda` (surface/FASDAS),
`obs_nudge_opt`, WRF-fatal `gfdda_begin_*`/`gfdda_end_{y,d,m,s}`/`gfdda_interval_{y,d,h,s}`, `gfdda_interval_m<=0`,
negative coefficients, unknown `&fdda` keys. Spectral/surface/observation-only keys are ignored as WRF's
`fddagd` does. Status: CPU-oracle-qualified (pristine-WRF oracle, `proofs/evidence_d72b560b65/`); GPU/coupled-forecast
qualification pending.
