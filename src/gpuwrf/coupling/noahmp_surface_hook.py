"""Operational surface-coupling hook for prognostic Noah-MP (Sprint S6b ACTIVATE).

Thin operational wrapper around ``physics.noahmp_coupler.noahmp_surface_adapter``.
It is the drop-in REPLACEMENT for ``coupling.physics_couplers.surface_adapter`` on
the land tile: it runs the land-masked Noah-MP / sfclay blend for one physics step
and writes the blended kinematic flux HANDLES (theta_flux/qv_flux/tau_u/tau_v/
rhosfc/fltv) into ``State`` -- the SAME contract MYNN reads back via
``_surface_fluxes_from_state`` -- plus the blended t_skin / roughness_m / qsfc.

The land state EVOLVES prognostically: this hook returns ``(state', land_state')``;
the operational driver threads ``land_state'`` into the next step's carry. Ocean /
water columns keep the prescribed-SST sfclay bulk path byte-for-byte (the coupler's
``where(is_land,...)`` is the sole land/water switch).

LAYOUT BRIDGE. The operational ``State`` is leading-z ``(z, ny, nx)`` for column
fields and 2-D ``(ny, nx)`` for surface fields; the Noah-MP coupler + the revised
surface layer expect a TRAILING-z column view (the ``physics_couplers``
convention, where ``field[..., 0]`` is the lowest level). This hook builds that
trailing-z view (identical to ``physics_couplers._surface_column_view`` plus the
extra forcing fields Noah-MP reads) from the operational State, runs the coupler,
and maps the 2-D surface results back onto the State surface slots.

Radiation forcing (SOLDN/LWDN/COSZ) for Noah-MP is supplied by the operational
RRTMG diagnostics held in the carry; the land surface diagnostics (HFX/LH/TSK) are
read back from the prognostic Noah-MP fluxes by ``overlay_noahmp_land_diagnostics``
so the M9 map / gates see the prognostic land flux, not the bulk path.
"""

from __future__ import annotations

from typing import Any, NamedTuple
from gpuwrf.kernels.layout_pin import surface_plane_layout

import jax.numpy as jnp

from gpuwrf.contracts.noahmp_state import NoahMPLandState, NoahMPStatic
from gpuwrf.physics.noahmp_coupler import assemble_noahmp_forcing, noahmp_surface_adapter
from gpuwrf.physics.noahmp.noahmp_driver import noah_mp_step
from gpuwrf.physics.noahmp.precision import real_dtype as noahmp_real_dtype
from gpuwrf.physics.noahmp.types import NoahMPForcing
from gpuwrf.coupling.physics_couplers import (
    _wrf_phy_rv_over_rd,
    _column_dz_from_state,
    _mynn_column_uses_wrf_phy_prep,
    _mynn_env_bool,
    _mynn_exner_from_pressure,
    _surface_dz_from_state,
    _temperature_from_theta,
    _to_columns,
    _u_mass,
    _v_mass,
    _wrf_hydrostatic_pressure_from_state,
    _wrf_phy_prep_rho_from_state,
)


class _NoahMPColumnView(NamedTuple):
    """Trailing-z column view of the operational State for the Noah-MP coupler.

    Surface fields are 2-D ``(ny, nx)``; column fields are ``(ny, nx, nz)`` (last
    axis vertical) so the coupler's ``_surface(f)=f[...,0]`` reads the lowest
    level. Carries the union of fields the revised surface layer and the Noah-MP
    forcing assembler read.
    """

    # column fields (trailing-z)
    u: Any
    v: Any
    theta: Any
    qv: Any
    qc: Any
    p: Any
    dz: Any
    # surface fields (2-D)
    t_skin: Any
    soil_moisture: Any
    xland: Any
    lakemask: Any
    mavail: Any
    roughness_m: Any
    ustar: Any
    # WRF ``phy_prep`` surface-layer inputs (supplied when a grid with metrics is
    # threaded; ``None`` keeps the legacy fallback). t_air = lowest-level DRY air
    # temperature t_phy = theta_dry*(p/p0)^kappa; psfc = true surface pressure
    # (distinct from lowest-level air pressure); rho = phy_prep density (1+qv)/alt.
    # Mirrors coupling.physics_couplers._surface_column_view so the water/sfclay bulk
    # flux matches WRF instead of using the air-pressure / ideal-gas fallback.
    t_air: Any = None
    psfc: Any = None
    rho: Any = None
    # B39: previous-step WRF inputs surface_driver hands to SFCLAY_mynn
    # (grid%MOL/HFX/QFX/QSFC/PBLH and the domain DX). ``None`` = not carried.
    mol: Any = None
    hfx: Any = None
    qfx: Any = None
    qsfc: Any = None
    pblh: Any = None
    dx_m: Any = None
    prcpconv: Any = None
    prcpnonc: Any = None
    prcpsnow: Any = None
    prcpgrpl: Any = None
    prcphail: Any = None
    # Transient physics input only; persistent State/restart layouts are unchanged.
    exner: Any = None
    sms_br: Any = None
    sms_rmol: Any = None
    sms_wspd: Any = None
    sms_ustm: Any = None

    def replace(self, **updates) -> "_NoahMPColumnView":
        d = self._asdict()
        d.update(updates)
        return _NoahMPColumnView(**d)


def _build_column_view(state: Any, grid: Any = None) -> _NoahMPColumnView:
    """Build the trailing-z Noah-MP column view from the operational State.

    WRF feeds the revised surface layer and noahmplsm the DRY sensible temperature
    t_phy = theta_dry*(p/p0)^kappa (module_sf_noahmpdrv.F:755), plus the ``phy_prep``
    hydrostatic pressure, true surface pressure, and density. The operational
    State.theta is the WRF MOIST potential temperature theta_m = theta_dry*(1 +
    R_v/R_d*qv) (use_theta_m=1, the dycore prognostic). Decouple theta_m -> theta_dry
    and -- when a grid with metrics is available -- supply the same phy_prep
    psfc/rho/hydrostatic-p the grid-backed ``physics_couplers._surface_column_view``
    uses, so the WATER/sfclay bulk flux (retained where Noah-MP does not run) matches
    WRF instead of using the +~4 K moist-theta air temperature and the air-pressure /
    ideal-gas fallback.
    """
    qv = _to_columns(state.qv)
    # WRF phy_prep th_phy/t_phy are REAL: under GPUWRF_CARRY_REAL_ALL or the Noah-MP native
    # REAL path (either flag); float64 with both off.
    from gpuwrf.kernels.dyn_carry_fp32 import real_dtype
    phy_dtype = real_dtype(noahmp_real_dtype())
    theta_dry = jnp.asarray(state.theta, phy_dtype) / (
        1.0 + _wrf_phy_rv_over_rd(phy_dtype) * jnp.asarray(state.qv, phy_dtype)
    )
    # t_air uses the nonhydrostatic state pressure (WRF t_phy is from p+pb), matching
    # the grid-backed view; the column ``p`` handed to the surface layer is hydrostatic.
    t_air = _to_columns(_temperature_from_theta(theta_dry, jnp.asarray(state.p, phy_dtype)))
    if _mynn_column_uses_wrf_phy_prep(grid):
        p_hyd, psfc = _wrf_hydrostatic_pressure_from_state(state, grid.metrics)
        rho = _wrf_phy_prep_rho_from_state(state, grid.metrics)
        theta = _to_columns(theta_dry)
        p = _to_columns(p_hyd)
        dz = _surface_dz_from_state(state)
        psfc_col = psfc
        rho_col = _to_columns(rho)
    else:
        # legacy fallback (no grid metrics): keep nonhydrostatic p and let the surface
        # layer derive rho; still hand it the dry t_air. psfc defaults to the
        # lowest-level air pressure -- the SAME value the prior no-psfc path used (the
        # surface layer's psfc fallback and assemble_noahmp_forcing's ``sfcprs``
        # default) -- so the grid-less proof/test callers are unchanged.
        theta = _to_columns(theta_dry)
        p = _to_columns(state.p)
        dz = _column_dz_from_state(state, None)
        psfc_col = jnp.asarray(p, jnp.float64)[..., 0]
        rho_col = None
    return _NoahMPColumnView(
        u=_to_columns(_u_mass(state)),
        v=_to_columns(_v_mass(state)),
        theta=theta,
        qv=qv,
        qc=_to_columns(state.qc),
        p=p,
        dz=dz,
        t_skin=state.t_skin,
        soil_moisture=state.soil_moisture,
        xland=state.xland,
        lakemask=state.lakemask,
        mavail=state.mavail,
        roughness_m=state.roughness_m,
        ustar=state.ustar,
        t_air=t_air,
        psfc=psfc_col,
        rho=rho_col,
        mol=getattr(state, "mol", None),
        hfx=getattr(state, "hfx", None),
        qfx=getattr(state, "qfx", None),
        qsfc=getattr(state, "qsfc", None),
        pblh=getattr(state, "pblh", None),
        sms_br=getattr(state,"sms_br",None),
        sms_rmol=getattr(state,"sms_rmol",None),
        sms_wspd=getattr(state,"sms_wspd",None),
        sms_ustm=getattr(state,"sms_ustm",None),
        dx_m=_grid_dx_m(grid),
        exner=((_mynn_exner_from_pressure(jnp.asarray(state.p, phy_dtype))[0] if surface_plane_layout(state.p.shape)
                else _to_columns(_mynn_exner_from_pressure(jnp.asarray(state.p, phy_dtype))))
               if _mynn_env_bool("GPUWRF_MYNN_PHY_EXNER", False)
               and _mynn_column_uses_wrf_phy_prep(grid) else None),
    )


def _grid_dx_m(grid: Any):
    """Domain DX (m) WRF passes to SFCLAY_mynn (VSGD); ``None`` without a grid."""

    projection = getattr(grid, "projection", None) if grid is not None else None
    dx_m = getattr(projection, "dx_m", None)
    return None if dx_m is None else float(dx_m)


def _output_dtype(state: Any, field: str):
    """Write at the LIVE state field dtype (fp32-defeat fix; mirrors physics_couplers)."""
    return getattr(state, field).dtype


def _to_state_surface(state: Any, field: str, value):
    """Cast a 2-D blended field to the State surface slot's dtype/shape."""
    cur = getattr(state, field)
    v = jnp.asarray(value).astype(cur.dtype)
    return v.reshape(cur.shape) if v.shape != cur.shape and v.size == cur.size else v


def noahmp_surface_step(
    state: Any,
    land_state: NoahMPLandState,
    static: NoahMPStatic,
    dt: float,
    *,
    radiation: Any = None,
    clock: Any = None,
    energy_params: Any = None,
    rad_params: Any = None,
    first_timestep: Any = False,
    grid: Any = None,
    root_noah_seam: bool = False,
    history: bool = False,
    land_history: bool = False,
    precipitation: Any = None,
    urban: Any = None,
    lake_bundle: Any = None,
    observation_aux: bool = False,
    return_cumulus_inputs: bool = False,
    surface_diagnostics: Any = None,
    spp_pattern: Any = None,
    urban_lead_seconds: Any = None,
    surface_is_mynn: bool = False,
    surface_cpm_factor: float = 0.0,
    mmf: Any = None,
    itimestep: Any = None,
    options: Any = None,
    irrigation: Any = None,
    carbon: Any = None,
    groundwater: Any = None,
    tile_drain: Any = None,
) -> tuple[Any, NoahMPLandState]:
    """Run the Noah-MP/sfclay blend and write the blended flux handles into State.

    Returns ``(state', land_state')``. ``state'`` carries the blended kinematic
    surface-flux handles MYNN consumes, plus t_skin/roughness_m/qsfc. ``land_state'``
    is the prognostically advanced Noah-MP land carry for the next step.
    ``history=True`` appends this step's WRF history surface fields (incl. the
    step-start hydrostatic PSFC, module_surface_driver.F:1988).

    ``energy_params``/``rad_params`` are the PRE-BUILT (concrete-``nroot``) parameter
    bundles; passing them avoids re-running the frozen ``build_energy_params``
    (which concretizes ``nroot``) inside the jitted scan.

    ``urban=(UrbanBundle, UrbanCarry)`` (sf_urban_physics=1) applies WRF
    ``noahmp_urban`` inside the adapter and appends the advanced UrbanCarry as the
    LAST return element.
    """
    view = _build_column_view(state, grid)
    if precipitation is not None:
        # The optional SR channel is Noah-classic's (FFROZP); Noah-MP reads the five PRCP* slots.
        view = view.replace(**{k: v for k, v in precipitation._asdict().items() if k != "sr"})
    out = noahmp_surface_adapter(
        view, land_state, static, radiation=radiation, clock=clock, dt=float(dt),
        energy_params=energy_params, rad_params=rad_params,
        first_timestep=first_timestep, history=history,
        **({"land_history": True} if land_history else {}),
        **({"root_noah_seam": True} if root_noah_seam else {}),
        **({"urban": urban} if urban is not None else {}),
        **({"lake_bundle": lake_bundle} if lake_bundle is not None else {}),
        **({"observation_aux": True} if observation_aux else {}),
        **({"return_cumulus_inputs": True} if return_cumulus_inputs else {}),
        **({'surface_diagnostics':surface_diagnostics} if surface_diagnostics is not None else {}),
        **({"spp_pattern": spp_pattern} if spp_pattern is not None else {}),
        **({"urban_lead_seconds":urban_lead_seconds} if urban is not None
           and getattr(urban[0],"requires_inputs",False) else {}),
        **({'surface_is_mynn':surface_is_mynn,'surface_cpm_factor':surface_cpm_factor} if surface_is_mynn or surface_cpm_factor else {}),
        **({'mmf': mmf, 'itimestep': itimestep} if mmf is not None else {}),
        **({"options": options} if options is not None else {}),
        **({"irrigation": irrigation} if irrigation is not None else {}),
        **({"carbon":carbon} if carbon is not None else {}),
        **({"groundwater":groundwater} if groundwater is not None else {}),
        **({"tile_drain":tile_drain} if tile_drain is not None else {}),
    )
    cumulus_aux = ()
    if return_cumulus_inputs:
        *out, zol = out
        cumulus_aux = (zol,)
    obs_aux = ()
    if observation_aux:
        *out, aux = out
        obs_aux = (aux,)
    mmf_aux = ()
    if mmf is not None:
        *out, mmf_out = out
        mmf_aux = (mmf_out,)
    irrigation_aux=()
    tile_aux=()
    if tile_drain is not None:
        *out,tile_out=out
        tile_aux=(tile_out,)
    groundwater_aux=()
    if groundwater is not None:
        *out,groundwater_out=out
        groundwater_aux=(groundwater_out,)
    carbon_aux=()
    if carbon is not None:
        *out,carbon_out=out
        carbon_aux=(carbon_out,)
    if irrigation is not None:
        *out, irrigation_out=out
        irrigation_aux=(irrigation_out,)
    urban_out = None
    if urban is not None:
        *out, urban_out = out
    view_wb, land_out, blended, *fields = out
    # ``view_wb`` carries the blended 2-D t_skin/roughness_m/qsfc; the blended
    # kinematic flux handles come from ``blended``. Map both back onto the State.
    updates = {
        "ustar": _to_state_surface(state, "ustar", blended.ustar),
        "theta_flux": _to_state_surface(state, "theta_flux", blended.theta_flux),
        "qv_flux": _to_state_surface(state, "qv_flux", blended.qv_flux),
        "tau_u": _to_state_surface(state, "tau_u", blended.tau_u),
        "tau_v": _to_state_surface(state, "tau_v", blended.tau_v),
        "rhosfc": _to_state_surface(state, "rhosfc", blended.rhosfc),
        "fltv": _to_state_surface(state, "fltv", blended.fltv),
        "t_skin": _to_state_surface(state, "t_skin", view_wb.t_skin),
        "roughness_m": _to_state_surface(state, "roughness_m", view_wb.roughness_m),
    }
    # B39: carry the WRF grid%MOL/HFX/QFX/QSFC the next SFCLAY_mynn call reads.
    if blended.wspd is not None and getattr(state,"sfc_wspd",None) is not None:
        updates["sfc_wspd"] = _to_state_surface(state, "sfc_wspd", blended.wspd)
    if getattr(state,"sms_br",None) is not None:
        updates.update({n:_to_state_surface(state,n,getattr(view_wb,n)) for n in ('sms_br','sms_rmol','sms_wspd','sms_ustm')})
    for name in ("mol", "hfx", "qfx", "qsfc"):
        if getattr(state, name, None) is not None and getattr(view_wb, name) is not None:
            updates[name] = _to_state_surface(state, name, getattr(view_wb, name))
    state_out = state.replace(**updates)
    if history or land_history:
        result = (state_out, land_out, dict(fields[0], psfc=view.psfc))
    else:
        result = (state_out, land_out)
    return (result if urban is None else result + (urban_out,)) + irrigation_aux + carbon_aux + groundwater_aux + tile_aux + mmf_aux + obs_aux + cumulus_aux


def _surface_2d(field):
    a = jnp.asarray(field, dtype=jnp.float64)
    return a[..., 0] if a.ndim >= 3 else a


def overlay_noahmp_land_diagnostics(
    state: Any,
    land_state: NoahMPLandState,
    static: NoahMPStatic,
    bulk_hfx,
    bulk_lh,
    bulk_tsk,
    dt: float,
    *,
    bulk_t2=None,
    radiation: Any = None,
    clock: Any = None,
    energy_params: Any = None,
    rad_params: Any = None,
    grid: Any = None,
):
    """Overlay prognostic Noah-MP land HFX/LH/TSK (+ the LSM 2-m T2) onto the bulk.

    The M9 surface map (gates / TOST) is recomputed post-step from ``State`` via
    the bulk surface layer; over LAND it must instead report the prognostic
    Noah-MP fluxes (the standalone-replacement contract). This evaluates the same Noah-MP
    ENERGY diagnostics on the CURRENT (post-step) land carry to read back HFX/LH/TSK and
    selects them where ``is_land``; ocean/water keeps the bulk diagnostic value.

    LAND T2 (v0.9.0): real WRF OVERWRITES the surface-layer (MYNN/sfclay) 2-m
    temperature with the Noah-MP LSM diagnostic ``T2 = FVEG*T2MV + (1-FVEG)*T2MB``
    over every land point (module_surface_driver.F:3469-3473). When ``bulk_t2`` is
    supplied this routes the faithful ``nm_t2`` over land (water keeps ``bulk_t2``)
    and returns a 4-tuple ``(hfx, lh, tsk, t2)``; with ``bulk_t2=None`` it returns
    the legacy ``(hfx, lh, tsk)`` (callers that have not yet wired the T2 overwrite).
    """
    view = _build_column_view(state, grid)
    forcing: NoahMPForcing = assemble_noahmp_forcing(view, static, radiation, clock, float(dt))
    nm_hfx, nm_lh, nm_tsk, nm_t2 = noah_mp_step(
        land_state, forcing, static, float(dt),
        energy_params=energy_params, rad_params=rad_params, output_only=True,
    )

    xland = _surface_2d(getattr(state, "xland", jnp.ones_like(jnp.asarray(bulk_hfx, dtype=jnp.float64))))
    is_land = (xland - 1.5) < 0.0

    hfx = jnp.where(is_land, jnp.asarray(nm_hfx, dtype=jnp.float64), jnp.asarray(bulk_hfx, dtype=jnp.float64))
    lh = jnp.where(is_land, jnp.asarray(nm_lh, dtype=jnp.float64), jnp.asarray(bulk_lh, dtype=jnp.float64))
    tsk = jnp.where(is_land, jnp.asarray(nm_tsk, dtype=jnp.float64), jnp.asarray(bulk_tsk, dtype=jnp.float64))
    if bulk_t2 is None:
        return hfx, lh, tsk
    # LSM 2-m air temperature overwrite over land (the faithful resolution of the
    # operational land-T2 the MYNN-SL empirical stand-in was patching).
    t2 = jnp.where(is_land, jnp.asarray(nm_t2, dtype=jnp.float64), jnp.asarray(bulk_t2, dtype=jnp.float64))
    return hfx, lh, tsk, t2


__all__ = ["noahmp_surface_step", "overlay_noahmp_land_diagnostics"]
