"""Corpus -> prognostic Noah-MP land warm-start (Sprint S6b ACTIVATION).

Builds the FROZEN ``NoahMPLandState`` + ``NoahMPStatic`` (contracts.noahmp_state)
from a Gen2 corpus ``wrfinput_<domain>`` snapshot at t=0, so the operational
forecast can ACTIVATE prognostic Noah-MP over land instead of the prescribed-land
bulk path.

This is a WARM-START, not a synthetic cold-init: the Gen2 corpus wrfinput written
by the same WRF/Noah-MP that produced the CPU truth already carries the full
prognostic Noah-MP land state (TSLB/SMOIS/SH2O soil; TSNO/SNICE/SNLIQ/ZSNSO snow;
TV/TG/TAH/EAH/CANLIQ/CANICE/FWET canopy; LAI/XSAI phenology; SNOWH/SNEQVO/ALBOLD/
ISNOW snow-bulk; CM/CH drag). The handful of fields WRF does not persist to
wrfinput (SMCWTD deep below-bottom soil moisture, TAUSS snow age, QSFC surface
mixing ratio, ZNT roughness) are cold-initialised from their standard WRF/Noah-MP
``noahmplsm`` initial defaults (module_sf_noahmpdrv.F NOAHMP_INIT) -- NOT masked or
faked. Provenance for each field is recorded in the returned ``meta``.

The land tile is the only tile Noah-MP owns; ocean/water columns keep the
prescribed-SST sfclay bulk path verbatim (the coupler's where(is_land,...) switch).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from gpuwrf.config.paths import wrf_run_dir
from gpuwrf.contracts.noahmp_state import NSNOW, NSOIL, NoahMPLandState, NoahMPStatic
from gpuwrf.io.gen2_accessor import Gen2Run
from gpuwrf.physics.noahmp.tables import load_noahmp_parameters
from gpuwrf.physics.noahmp.precision import native_real_enabled, real_tree


# Standard WRF MPTABLE / Noah-MP table directory (pristine WRF run/).
# Env-overridable via GPUWRF_WRF_ROOT (config.paths.wrf_run_dir); the explicit
# ``table_dir=`` argument to build_noahmp_land_state still takes precedence.
DEFAULT_TABLE_DIR = wrf_run_dir()

# Input fields WRF's non-restart NOAHMP_INIT overwrites or zeroes before use
# (module_sf_noahmpdrv.F:2109-2182: tvxy/tgxy/tahxy=TSK, eahxy=2000,
# CANWAT=0 -> canliqxy, canicexy/fwetxy/qsnowxy=0, xsaixy from LAI).
NOAHMP_INIT_OVERWRITES = ("TV", "TG", "TAH", "EAH", "CANLIQ", "CANICE", "FWET",
                          "CANWAT", "XSAI", "SAI", "QSNOWXY")


def cold_initialize_input_lai(land, static, *, sf_urban_physics=0):
    """NOAHMP_INIT:2163–2182 for newly admitted input-LAI modes, once at load.

    The default monthly-LAI path and evolving/restarted values do not call this.
    NumPy work stays in initialization; no new timestep operations or carries.
    """
    veg=np.asarray(static.ivgtyp,np.int32)
    p=static.parameters
    no_veg=np.isin(veg,(p.iswater,p.isbarren,p.isice))
    if sf_urban_physics==0:
        no_veg|=(veg==p.isurban)|((veg>=51)&(veg<=61))
    r=np.float32
    lai=np.where(no_veg,r(0),np.maximum(np.asarray(land.lai,r),r(.05)))
    sai=np.where(no_veg,r(0),np.maximum(r(.1)*lai,r(.05)))
    return land.replace(lai=jnp.asarray(lai),sai=jnp.asarray(sai))


def _i32(field) -> jnp.ndarray:
    return jnp.asarray(np.asarray(field).astype(np.int32), dtype=jnp.int32)


def _surface_2d(field) -> jnp.ndarray:
    """Squeeze a corpus field to surface (ny, nx) fp64."""
    a = np.squeeze(np.asarray(field, dtype=np.float64))
    return jnp.asarray(a, dtype=jnp.float64)


def _layered(field, nlayers: int) -> jnp.ndarray:
    """Squeeze a corpus field to (nlayers, ny, nx) fp64."""
    a = np.squeeze(np.asarray(field, dtype=np.float64))
    if a.ndim != 3 or a.shape[0] != nlayers:
        raise ValueError(f"expected ({nlayers}, ny, nx) layered field; got shape {a.shape}")
    return jnp.asarray(a, dtype=jnp.float64)


def build_noahmp_land_state(
    run_dir: str | Path,
    domain: str = "d02",
    *,
    table_dir: str | Path | None = None,
    field_overrides: dict[str, Any] | None = None,
    namelist_input=None,
) -> tuple[NoahMPLandState, NoahMPStatic, dict[str, Any]]:
    """Warm-start land with one read-only wrfinput handle during init."""
    run = Gen2Run(run_dir) if namelist_input is None else Gen2Run(run_dir, namelist_input=namelist_input)
    with run.input_read_scope(domain):
        return _build_noahmp_land_state(run_dir, domain, table_dir=table_dir, _run=run,
                                        field_overrides=field_overrides)


def _build_noahmp_land_state(
    run_dir: str | Path,
    domain: str = "d02",
    *,
    table_dir: str | Path | None = None,
    _run: Gen2Run | None = None,
    field_overrides: dict[str, Any] | None = None,
) -> tuple[NoahMPLandState, NoahMPStatic, dict[str, Any]]:
    """Warm-start the prognostic Noah-MP land carry from a corpus wrfinput.

    Returns ``(land_state, static, meta)``. ``meta`` records per-field provenance
    (wrfinput-loaded vs cold-init default) for the activation proof.
    """

    run = _run if _run is not None else Gen2Run(Path(run_dir))
    # WRF NOAHMP_INIT selects MPTABLE using MMINLU (noahmpdrv:1999).
    # This coupled path still has MODIS-only phenology/TMIN and category
    # assumptions; selecting the USGS table alone would silently mix datasets.
    # Refuse before reading fields or allocating any land/device arrays.
    with run._read_dataset(run.wrfinput_file(domain)) as ds:
        dataset = str(getattr(ds, "MMINLU", "")).strip()
        if dataset != "MODIFIED_IGBP_MODIS_NOAH":
            raise ValueError(
                f"{run.wrfinput_file(domain)}: Noah-MP requires "
                "MMINLU='MODIFIED_IGBP_MODIS_NOAH'; "
                f"got MMINLU={dataset!r}, NUM_LAND_CAT={getattr(ds, 'NUM_LAND_CAT', None)}. "
                "Other land-use datasets (including USGS) are not supported by "
                "the coupled Noah-MP path; their category indices and phenology "
                "must not use MODIS parameters."
            )
    present = set(run.wrfinput_variables(domain))
    # Precedence: explicit arg > GPUWRF_WRF_ROOT env (re-read here so a late
    # os.environ set still wins) > checkout-relative default.
    tdir = Path(table_dir) if table_dir is not None else wrf_run_dir()

    def L(name):
        if field_overrides is not None and name in field_overrides:
            return field_overrides[name]
        return run.load_wrfinput(domain, name, lazy=False)

    def has(name: str) -> bool:
        if name in noahmp_init_overwrites:
            return False
        return name in present or (field_overrides is not None and name in field_overrides)

    # Public source boundary: QNSE on sea-ice input (any present alias, overrides
    # included) is refused before the land state is built.
    from gpuwrf.io.qnse_admission import SEA_ICE_ALIASES, check_qnse_sea_ice_fields, domain_bl_pbl_physics
    try:
        namelist = run.namelist
    except FileNotFoundError:
        namelist = None
    # WRF cycling=.true. is a NON-restart start: NOAHMP_INIT's IF(.NOT.restart)
    # branch (module_sf_noahmpdrv.F:2008-2190) overwrites the canopy state,
    # stem area and snow-rate memory and zeroes CANWAT, whatever the cycled
    # input holds. Those input values are never read; the land-only cycle
    # (cycling=.false.) keeps its restart-branch analogue below.
    wrf_cycling = False
    if namelist is not None and (namelist.get("time_control") or {}).get("cycling", False):
        from gpuwrf.io.cycling_init import cycling_enabled
        wrf_cycling = cycling_enabled(namelist)
    noahmp_init_overwrites = frozenset(NOAHMP_INIT_OVERWRITES) if wrf_cycling else frozenset()
    check_qnse_sea_ice_fields(domain, domain_bl_pbl_physics(namelist, domain),
                              {key: L(key) for key in SEA_ICE_ALIASES if has(key)})

    provenance: dict[str, str] = {}

    # ---- geometry / categories (static) ----
    xland = _surface_2d(L("XLAND"))
    ny, nx = xland.shape
    is_land = xland < 1.5

    landmask = _surface_2d(L("LANDMASK")) if has("LANDMASK") else jnp.where(is_land, 1.0, 0.0)
    lakemask = _surface_2d(L("LAKEMASK")) if has("LAKEMASK") else jnp.zeros((ny, nx), dtype=jnp.float64)
    ivgtyp = _i32(_surface_2d(L("IVGTYP")))
    isltyp = _i32(_surface_2d(L("ISLTYP")))
    lu_index = _i32(_surface_2d(L("LU_INDEX")))
    # deep-soil lower BC temperature: WRF TMN (module_sf_noahmpdrv.F TBOT). Fall back
    # to the bottom soil layer if a corpus lacks TMN.
    if has("TMN"):
        tbot = _surface_2d(L("TMN"))
        provenance["tbot"] = "wrfinput TMN"
    else:
        tbot = _layered(L("TSLB"), NSOIL)[-1]
        provenance["tbot"] = "cold-init: bottom TSLB layer (no TMN in corpus)"

    # soil-layer geometry. The wrfinput ``ZS`` field is the depth to soil-layer
    # CENTERS (e.g. [0.05, 0.25, 0.70, 1.50]); ``DZS`` is the layer THICKNESSES
    # ([0.10, 0.30, 0.60, 1.00]). Noah-MP's ZSOIL is the depth to soil-layer
    # INTERFACES (bottoms), built from the cumulative thicknesses exactly as WRF
    # does in module_sf_noahmpdrv.F:689-692:
    #     ZSOIL(1) = -DZS(1);  ZSOIL(K) = ZSOIL(K-1) - DZS(K)
    # -> ZSOIL = [-0.10, -0.40, -1.00, -2.00]. The previous code mapped the ZS
    # CENTERS straight onto ``zsoil`` ([-0.05, -0.25, -0.70, -1.50]), which made
    # every soil DZSNSO half-too-thin -- in particular the top soil thickness was
    # 0.05 m instead of 0.10 m. That doubled the surface ground conductance
    # CGH = 2*DF/DZSNSO(1) (energy.py BARE_FLUX/VEGE_FLUX) and inflated overnight
    # GRDFLX, driving the residual land cold bias. Build ZSOIL from DZS, WRF-faithful.
    dzs_arr = np.squeeze(np.asarray(L("DZS"), dtype=np.float64)) if has("DZS") else np.array([0.10, 0.30, 0.60, 1.00])
    dzs_np = np.abs(dzs_arr).reshape(NSOIL)
    zsoil_np = -np.cumsum(dzs_np)                     # WRF noahmpdrv:689-692
    zsoil = jnp.asarray(zsoil_np, dtype=jnp.float64)
    dzs = jnp.asarray(dzs_np, dtype=jnp.float64)

    lat = _surface_2d(L("XLAT"))
    dx_m = float(run.grid(domain).dx_m)

    # green-vegetation fractions (FVEG source; dveg=4 uses SHDMAX)
    shdmax = (_surface_2d(L("SHDMAX")) / 100.0) if has("SHDMAX") else None
    shdfac = (_surface_2d(L("VEGFRA")) / 100.0) if has("VEGFRA") else shdmax
    if shdmax is None and shdfac is not None:
        shdmax = shdfac

    parameters = load_noahmp_parameters(tdir)

    static = NoahMPStatic(
        ivgtyp=ivgtyp, isltyp=isltyp, xland=xland, landmask=landmask,
        lakemask=lakemask, lu_index=lu_index, tbot=tbot, dzs=dzs, zsoil=zsoil,
        lat=lat, dx_m=dx_m, parameters=parameters, shdmax=shdmax, shdfac=shdfac,
    )

    # ---- prognostic land carry ----
    tslb = _layered(L("TSLB"), NSOIL)
    smois = _layered(L("SMOIS"), NSOIL)
    # Preserve the existing seed for the inactive OPT_RUN=3 groundwater leaf;
    # the soil initializer must not change unrelated carried diagnostics.
    groundwater_seed = smois[-1]
    seaice = _surface_2d(L("SEAICE")) if has("SEAICE") else jnp.zeros((ny, nx))
    glacier = (ivgtyp == int(parameters.isice)) & (seaice <= 0)
    # NOAHMP_INIT:2073-2089 changes the prognostic input, before SH2O and
    # SNOW_INIT. This is the model initial state, not an output-only correction.
    tslb = jnp.where(glacier[None, ...], jnp.minimum(tslb, 263.15), tslb)
    maxsoil = jnp.asarray(parameters.smcmax)[isltyp]
    smois = jnp.where(glacier[None, ...], 1.0, jnp.minimum(smois, maxsoil[None, ...]))
    provenance["tslb"] = "NOAHMP_INIT: glacier TSLB=min(wrfinput,263.15)"
    provenance["smois"] = "NOAHMP_INIT: glacier SMOIS=1; other columns capped at porosity"

    # WRF NOAHMP_INIT initialises the liquid soil water SH2O from SMOIS + TSLB
    # (module_sf_noahmpdrv.F:2069-2106): SH2O = SMOIS where TSLB >= 273.149 K
    # (all liquid above freezing), else the FK frozen-water cap. The Gen2 corpus
    # wrfinput is the PRE-NOAHMP_INIT state -- its SH2O over land is written as 0
    # (so sice = SMOIS - SH2O = SMOIS => the column reads as ALL-ICE even at
    # 290-297 K). Loading that raw zero makes the first PHASECHANGE step "melt"
    # phantom ice, dumping a latent-heat sink that craters TSLB toward TFRZ and
    # drives the overnight cold-start transient. We therefore reconstruct SH2O
    # via the faithful NOAHMP_INIT relation -- the SAME liquid-water state WRF
    # integrates from (see wrfout t=0: SH2O == SMOIS over the warm Canary soil).
    sh2o = _noahmp_init_sh2o(smois, tslb, isltyp, ivgtyp, parameters, glacier_mask=glacier)
    provenance["sh2o"] = (
        "NOAHMP_INIT reconstruction from SMOIS/TSLB (module_sf_noahmpdrv.F:2088-2106); "
        "corpus wrfinput SH2O is pre-init zero"
    )

    # --- WRF NOAHMP_INIT (module_sf_noahmpdrv.F:1827-2334) ---
    # The Gen2 corpus wrfinput is the PRE-NOAHMP_INIT state: TSLB/SMOIS/SH2O/TSK/
    # TMN/LAI/SHDMAX + categories are real, but the prognostic canopy/snow XY
    # fields (TV/TG/TAH/EAH/CANLIQ/CANICE/FWET/ISNOW/TSNO/SNICE/SNLIQ/ZSNSO/
    # SNEQVO/ALBOLD/CM/CH) are written as ZERO over land. This is exactly what
    # WRF's real.exe sees: NOAHMP_INIT then fills them from TSK/CANWAT/SNOW/SNOWH
    # before the first timestep. We replicate NOAHMP_INIT faithfully here so the
    # warm-start is the SAME initial land carry WRF integrates from -- NOT a
    # masked/faked seed. Fields are taken from the corpus when nonzero over land
    # (a spun-up wrfinput/restart), else cold-init per NOAHMP_INIT.
    tsk = _surface_2d(L("TSK"))
    canwat = _surface_2d(L("CANWAT")) if has("CANWAT") else jnp.zeros((ny, nx), dtype=jnp.float64)
    snowh = _surface_2d(L("SNOWH")) if has("SNOWH") else jnp.zeros((ny, nx), dtype=jnp.float64)
    sneqv = _surface_2d(L("SNOW")) if has("SNOW") else jnp.zeros((ny, nx), dtype=jnp.float64)
    # WRF's same glacier branch initializes snow mass/depth before SNOW_INIT.
    sneqv = jnp.where(glacier, jnp.maximum(sneqv, 10.0), sneqv)
    snowh = jnp.where(glacier, sneqv * 0.01, snowh)

    def _init_over_land(corpus_name, default, *, is_temp=False):
        """Use the corpus field on land where it is plausibly initialised; else
        the NOAHMP_INIT default. A 0-K temperature / all-zero canopy field is the
        pre-init signature -> use the default. ``default`` is a (ny,nx) array."""
        if has(corpus_name):
            c = _surface_2d(L(corpus_name))
            valid = (c > 150.0) if is_temp else (jnp.abs(c) > 0.0)
            return jnp.where(valid, c, default)
        return default

    # canopy big-leaf (NOAHMP_INIT:2105-2122). tvxy=tgxy=tahxy=TSK; eahxy=2000;
    # canliqxy=CANWAT; canicexy=0; fwetxy=0. (snow-cap 273.15 branch is inert here
    # — Canary domain is snow-free, but we apply it for faithfulness.)
    snow_cap = (sneqv > 0.0) & (tsk > 273.15)
    tsk_capped = jnp.where(snow_cap, 273.15, tsk)
    tv = _init_over_land("TV", tsk_capped, is_temp=True)
    tg = _init_over_land("TG", tsk_capped, is_temp=True)
    tah = _init_over_land("TAH", tsk_capped, is_temp=True)
    eah = _init_over_land("EAH", jnp.full((ny, nx), 2000.0, dtype=jnp.float64))
    canliq = _init_over_land("CANLIQ", canwat)
    canice = _init_over_land("CANICE", jnp.zeros((ny, nx), dtype=jnp.float64))
    fwet = _init_over_land("FWET", jnp.zeros((ny, nx), dtype=jnp.float64))
    provenance["canopy_tv_tg_tah"] = "NOAHMP_INIT: =TSK (corpus wrfinput pre-init over land)"
    provenance["eah"] = "NOAHMP_INIT: 2000 Pa (corpus pre-init)"

    lai = _surface_2d(L("LAI")) if has("LAI") else jnp.zeros((ny, nx), dtype=jnp.float64)
    sai_name = "XSAI" if has("XSAI") else ("SAI" if has("SAI") else None)
    sai = _surface_2d(L(sai_name)) if sai_name else jnp.zeros((ny, nx), dtype=jnp.float64)
    provenance["sai"] = f"wrfinput {sai_name}" if sai_name else "cold-init: 0"

    # snow column via WRF SNOW_INIT (module_sf_noahmpdrv.F:2339-2439). For the
    # snow-free case (SNODEP<0.025) ISNOW=0, snow ZSNSO=0, soil ZSNSO=cumsum(zsoil).
    isnow, tsno, snice, snliq, zsnso = _wrf_snow_init(sneqv, snowh, tg, zsoil, ny, nx)
    provenance["snow"] = "WRF SNOW_INIT from SNOW/SNOWH/TG/ZSOIL (corpus pre-init over land)"

    sneqvo = jnp.zeros((ny, nx), dtype=jnp.float64)   # NOAHMP_INIT:2147
    albold = jnp.full((ny, nx), 0.65, dtype=jnp.float64)  # NOAHMP_INIT:2148
    tauss = jnp.zeros((ny, nx), dtype=jnp.float64)        # NOAHMP_INIT (TAUSSXY=0)
    provenance["sneqvo_albold_tauss"] = "NOAHMP_INIT: 0 / 0.65 / 0"

    # SMCWTD is not initialized by NOAHMP_INIT unless OPT_RUN=5. Retain the
    # compatibility seed for the unused OPT_RUN=3 leaf (SOILWATER ignores it).
    smcwtd = groundwater_seed
    provenance["smcwtd"] = "unchanged compatibility seed; groundwater inactive for OPT_RUN=3"

    # exchange coeffs: NOAHMP_INIT seeds CMXY=CHXY=0 (the driver overwrites them
    # with the sfclay-supplied CH/CM each step via the coupler seed). Use a small
    # positive floor so the very first step is well-posed before sfclay seeds.
    cm = jnp.full((ny, nx), 1.0e-4, dtype=jnp.float64)
    ch = jnp.full((ny, nx), 1.0e-4, dtype=jnp.float64)
    provenance["cm_ch"] = "NOAHMP_INIT: ~0 (sfclay seeds each step); 1e-4 floor at t=0"

    # surface diagnostics carried for coupler/writer
    t_skin = tsk
    qsfc = jnp.zeros((ny, nx), dtype=jnp.float64)   # OUTPUT diagnostic; recomputed each step
    znt = jnp.full((ny, nx), 0.05, dtype=jnp.float64)
    # WRF's ALBEDO entering the first step (landuse_init, physics_init.F:1958-1965), which the driver
    # keeps until NOAHMP_SFLX returns a valid SALB (module_sf_noahmpdrv.F:1230-1232); not ALBOLD.
    # EMISS likewise: landuse_init SFEM (physics_init.F:1970-1971) is what the first radiation call
    # sees (it precedes the first Noah-MP call); a uniform 0.97 seed made step-1 RTHRATEN differ.
    from gpuwrf.io.land_history import wrf_initial_albedo, wrf_initial_emissivity
    with run._read_dataset(run.wrfinput_file(domain)) as ds:
        albedo = jnp.asarray(wrf_initial_albedo(ds, tdir, field_overrides=field_overrides), dtype=jnp.float64)
        emiss = jnp.asarray(wrf_initial_emissivity(ds, tdir, field_overrides=field_overrides), dtype=jnp.float64)
        cycled = "GPUWRF_LAND_CYCLE" in ds.ncattrs()
    provenance["albedo"] = "WRF landuse_init ALBEDO (LANDUSE.TBL season, SNOWC>0.5 x (1+SCFX))"
    provenance["emiss"] = "WRF landuse_init EMISS = SFEM (LANDUSE.TBL season)"
    sfcrunoff = jnp.zeros((ny, nx), dtype=jnp.float64)
    udrunoff = jnp.zeros((ny, nx), dtype=jnp.float64)

    land_state = NoahMPLandState(
        tslb=tslb, smois=smois, sh2o=sh2o, smcwtd=smcwtd,
        isnow=isnow, tsno=tsno, snice=snice, snliq=snliq, zsnso=zsnso,
        snowh=snowh, sneqv=sneqv, sneqvo=sneqvo, tauss=tauss, albold=albold,
        tv=tv, tg=tg, tah=tah, eah=eah, canliq=canliq, canice=canice,
        fwet=fwet, lai=lai, sai=sai, cm=cm, ch=ch,
        t_skin=t_skin, qsfc=qsfc, znt=znt, emiss=emiss, albedo=albedo,
        sfcrunoff=sfcrunoff, udrunoff=udrunoff,
    )

    # Glacier timestep routing uses VEGTYP==ISICE, independently of the init
    # XICE predicate above (pristine module_sf_noahmpdrv.F:1049).
    from gpuwrf.io.noahmp_glacier_options import GlacierStatic, glacier_options
    ice_points = np.flatnonzero(np.asarray(ivgtyp).reshape(-1) == int(parameters.isice))
    if ice_points.size:
        options = glacier_options(run.namelist)
        if options['opt_snf'] not in (1,2,3,4):
            raise ValueError('WRF glacier OPT_SNF has branches 1/2/3/4 only; opt_snf=5 is undefined at glacier points')
        static = static.replace(glacier=GlacierStatic(tuple(map(int,ice_points)),
            tuple(map(int,np.flatnonzero(np.asarray(ivgtyp).reshape(-1) != int(parameters.isice)))), (ny,nx), **options))
        glacier_qsnow = _surface_2d(L('QSNOWXY')) if has('QSNOWXY') else jnp.zeros((ny,nx),jnp.float64)
        land_state = land_state.replace(glacier_qsnow=jnp.asarray(glacier_qsnow,jnp.float32))
        provenance['glacier_qsnow'] = 'QSNOWXY previous-call rate (Noah-MP driver:822/1258); cold zero'

    meta = {
        "source": "warm-start from corpus wrfinput",
        "run_dir": str(run_dir),
        "domain": domain,
        "wrfinput_file": str(run.wrfinput_file(domain)),
        "grid_shape_yx": [int(ny), int(nx)],
        "n_land_cells": int(np.sum(np.asarray(is_land))),
        "table_dir": str(tdir),
        "prognostic_state_real_from_corpus": sorted(
            v for v in (
                "TSLB", "SMOIS", "SH2O", "SNOW", "SNOWH", "CANWAT", "LAI", "XSAI",
                "TSK", "TMN", "SHDMAX", "VEGFRA", "ISLTYP", "IVGTYP", "LU_INDEX",
            ) if has(v)
        ),
        "init_note": (
            "corpus wrfinput is the PRE-NOAHMP_INIT state; canopy/snow prognostic "
            "XY fields are 0 over land, so they are built via a faithful "
            "module_sf_noahmpdrv.F NOAHMP_INIT replica (TV/TG/TAH=TSK, EAH=2000, "
            "CANLIQ=CANWAT, SNOW_INIT for ZSNSO/ISNOW/TSNO). This is the SAME "
            "land carry WRF integrates from."
        ),
        "cold_init_provenance": provenance,
    }
    # Explicit soil/snow cycling is analogous to WRF NOAHMP_INIT's restart
    # branch (module_sf_noahmpdrv.F:2008): retain spun-up state, including zero
    # liquid/canopy values, rather than reconstructing it as cold real.exe data.
    if wrf_cycling:
        meta["land_cycle"] = {
            "policy": "cycling=.true.: WRF non-restart NOAHMP_INIT from the cycled input "
                      "(TSK/SNOW/SNOWH/TSLB/SMOIS/LAI read; warm Noah-MP state not restored)",
            "not_read": sorted(NOAHMP_INIT_OVERWRITES),
            "land_cycle_marker_present": bool(cycled),
        }
        meta["source"] = "WRF cycling non-restart NOAHMP_INIT"
    elif cycled:
        with run._read_dataset(run.wrfinput_file(domain)) as ds:
            from gpuwrf.cycling.core import restore_land_state
            meta["land_cycle"] = restore_land_state(ds, land_state)
            meta["source"] = "soil/snow cycle from previous forecast"
            meta["init_note"] = (
                "Provenance-bound active land fields retained from the prior forecast; "
                "cold_init_provenance describes fallback values on untransferred cells only."
            )
    if native_real_enabled():
        land_state, static = real_tree((land_state, static))
    return land_state, static, meta


def _wrf_snow_init(swe, snodep, tg, zsoil, ny: int, nx: int):
    """Vectorised WRF SNOW_INIT (module_sf_noahmpdrv.F:2339-2439).

    Returns ``(isnow, tsno, snice, snliq, zsnso)`` with snow layers (NSNOW) and
    soil layers (NSOIL). For SNODEP<0.025 m (the Canary snow-free case) ISNOW=0,
    snow layers are empty, and ZSNSO over soil is the cumulative ZSOIL interface
    depth. The deeper-snow branches are implemented faithfully for completeness.
    """
    swe = jnp.asarray(swe, dtype=jnp.float64)
    snodep = jnp.asarray(snodep, dtype=jnp.float64)
    tg = jnp.asarray(tg, dtype=jnp.float64)

    # ISNOW from SNODEP thresholds (note ISNOW is the NEGATIVE top-layer index).
    isnow = jnp.where(
        snodep < 0.025, 0,
        jnp.where(snodep <= 0.05, -1,
        jnp.where(snodep <= 0.10, -2,
        jnp.where(snodep <= 0.25, -2,
        jnp.where(snodep <= 0.45, -3, -3)))),
    ).astype(jnp.int32)

    # Per-layer snow thicknesses DZSNO for layers index 0 (top), -1, -2 (deepest).
    # Map WRF's [-2,-1,0] to array rows [0,1,2] = layers [-2,-1,0].
    z0 = jnp.where(snodep <= 0.05, snodep,
         jnp.where(snodep <= 0.10, snodep / 2.0,
         jnp.where(snodep <= 0.25, snodep - 0.05,
         jnp.where(snodep <= 0.45, 0.5 * (snodep - 0.05), snodep - 0.20 - 0.05))))
    zm1 = jnp.where(snodep <= 0.05, 0.0,
          jnp.where(snodep <= 0.10, snodep / 2.0,
          jnp.where(snodep <= 0.25, 0.05,
          jnp.where(snodep <= 0.45, 0.5 * (snodep - 0.05), 0.20))))
    zm2 = jnp.where(snodep <= 0.25, 0.0, 0.05)
    no_snow = snodep < 0.025
    z0 = jnp.where(no_snow, 0.0, z0)
    zm1 = jnp.where(no_snow, 0.0, zm1)
    zm2 = jnp.where(no_snow, 0.0, zm2)
    dzsno = jnp.stack([zm2, zm1, z0], axis=0)  # rows = layers [-2,-1,0]

    # active mask per layer row: row r (layer L=r-2) is active iff L > ISNOW-1
    # i.e. L >= ISNOW+1.  layer index for row r is (r - 2).
    layer_idx = jnp.arange(NSNOW)[:, None, None] - 2  # [-2,-1,0]
    active = layer_idx >= (isnow[None] + 1)
    safe_snodep = jnp.where(snodep > 0.0, snodep, 1.0)
    snice_rate = swe / safe_snodep
    snice = jnp.where(active, dzsno * snice_rate[None], 0.0)
    snliq = jnp.zeros((NSNOW, ny, nx), dtype=jnp.float64)
    tsno = jnp.where(active, jnp.broadcast_to(tg[None], (NSNOW, ny, nx)), 0.0)

    # DZSNSO: snow layers = -dzsno (active only); soil layers from zsoil.
    dzsnso_snow = jnp.where(active, -dzsno, 0.0)  # (NSNOW, ny, nx)
    dz_soil = jnp.empty((NSOIL,), dtype=jnp.float64)
    dz_soil = dz_soil.at[0].set(zsoil[0])
    for iz in range(1, NSOIL):
        dz_soil = dz_soil.at[iz].set(zsoil[iz] - zsoil[iz - 1])
    dzsnso_soil = jnp.broadcast_to(dz_soil[:, None, None], (NSOIL, ny, nx))
    dzsnso = jnp.concatenate([dzsnso_snow, dzsnso_soil], axis=0)  # (NSNOW+NSOIL, ny, nx)

    # ZSNSO = cumulative sum of DZSNSO over inactive-masked snow + soil. WRF starts
    # the cumulative sum at the topmost ACTIVE layer (ISNOW+1); inactive snow rows
    # contribute 0, so a plain cumsum of the masked dzsnso yields the same soil
    # interface depths and leaves inactive snow rows at 0.
    zsnso = jnp.cumsum(dzsnso, axis=0)
    # zero out the inactive (empty) snow rows so they read 0, matching WRF.
    snow_inactive = jnp.concatenate(
        [~active, jnp.zeros((NSOIL, ny, nx), dtype=bool)], axis=0)
    zsnso = jnp.where(snow_inactive, 0.0, zsnso)
    return isnow, tsno, snice, snliq, zsnso


# WRF NOAHMP_INIT soil-ice constants (module_sf_noahmpdrv.F:1988-1990).
_HLICE = 3.335e5   # latent heat of fusion [J/kg]
_GRAV_INIT = 9.81  # gravity used in the NOAHMP_INIT FK expression [m/s2]
_T0 = 273.15       # triple point [K]


def _noahmp_init_sh2o(smois, tslb, isltyp, ivgtyp, parameters, *, glacier_mask=None):
    """Liquid soil water SH2O per WRF NOAHMP_INIT (module_sf_noahmpdrv.F:2069-2106).

    For each soil layer:
      * glacier veg tile (IVGTYP==ISICE): SH2O = 0 (all frozen);
      * TSLB >= 273.149 K: SH2O = SMOIS (all liquid);
      * TSLB <  273.149 K: SH2O = min(FK, SMOIS) with the explicit frozen-water
        cap ``FK = ((HLICE/(GRAV*(-PSISAT)))*((TSLB-T0)/TSLB))**(-1/BEXP) * SMCMAX``,
        floored at 0.02 (WRF :2096).
    Returns SH2O shaped like ``smois`` (NSOIL, ny, nx). Per-soil-type BEXP/SMCMAX/
    PSISAT are gathered from the (1-based) parameter tables by ISLTYP; PSISAT is
    the positive matric-potential magnitude (WRF uses ``-PSISAT``).
    """
    smois = jnp.asarray(smois, dtype=jnp.float64)
    tslb = jnp.asarray(tslb, dtype=jnp.float64)
    st = jnp.clip(jnp.asarray(isltyp, dtype=jnp.int32), 0, None)

    def _g(name):
        tab = jnp.asarray(getattr(parameters, name), dtype=jnp.float64)
        idx = jnp.clip(st, 0, tab.shape[0] - 1)
        return tab[idx]            # (ny, nx)

    bexp = _g("bexp")
    smcmax = _g("smcmax")
    psisat = _g("psisat")          # positive magnitude

    # clamp SMOIS to porosity (WRF :2089) and broadcast soil params over layers
    smois = jnp.minimum(smois, smcmax[None, ...])
    bexp_l = jnp.broadcast_to(bexp[None, ...], smois.shape)
    smcmax_l = jnp.broadcast_to(smcmax[None, ...], smois.shape)
    psisat_l = jnp.broadcast_to(psisat[None, ...], smois.shape)

    valid = (bexp_l > 0.0) & (smcmax_l > 0.0) & (psisat_l > 0.0)
    frozen = tslb < 273.149
    safe_bexp = jnp.where(bexp_l > 0.0, bexp_l, 1.0)
    safe_tslb = jnp.where(tslb > 1.0, tslb, 1.0)
    # FK base = (HLICE/(GRAV*(-PSISAT))) * ((TSLB-T0)/TSLB). For frozen soil both
    # factors are negative so the product is positive; the warm branch never reads
    # FK, so floor the base to keep the fractional power NaN-safe everywhere.
    fk_base = (_HLICE / (_GRAV_INIT * (-psisat_l))) * ((safe_tslb - _T0) / safe_tslb)
    fk_base = jnp.maximum(fk_base, 1.0e-30)
    fk = (fk_base ** (-1.0 / safe_bexp)) * smcmax_l
    fk = jnp.maximum(fk, 0.02)
    sh2o_frozen = jnp.minimum(fk, smois)
    sh2o = jnp.where(valid & frozen, sh2o_frozen, smois)

    # glacier (ISICE) tile: SMOIS=1 / SH2O=0 over land. ISICE from parameters.
    isice = int(getattr(parameters, "isice", 15))
    is_glacier = (jnp.asarray(ivgtyp, dtype=jnp.int32) == isice
                  if glacier_mask is None else glacier_mask)
    sh2o = jnp.where(is_glacier[None, ...], 0.0, sh2o)
    return sh2o


def build_noahmp_params(static: NoahMPStatic):
    """Pre-build the per-run Noah-MP energy/radiation parameter bundles ONCE.

    Returns ``(energy_params, rad_params, nroot)``. ``nroot`` is the CONCRETE static
    root-depth slice bound (the energy kernel uses ``range(nroot)``); it is carried
    separately so the operational scan can reattach it to the (otherwise-traced)
    pre-built energy params without re-running the frozen ``build_energy_params``
    inside jit. Must be called EAGERLY (outside jit) with concrete ``static``.
    """
    from gpuwrf.physics.noahmp.noahmp_driver import build_energy_params
    scalar_shape = jnp.asarray(static.xland, dtype=jnp.float64).shape
    energy, rad = build_energy_params(static, scalar_shape)
    return energy, rad, int(energy.nroot)


__all__ = ["build_noahmp_land_state", "build_noahmp_params", "DEFAULT_TABLE_DIR"]
