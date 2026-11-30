"""Operational timestep carry for promoted M6b scratch families.

The M6b real-Gen2 first-step blocker promoted the WRF small-step scratch
families from operational-undecided to operational-required. This module keeps
that production carry separate from validation savepoint modules.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from gpuwrf.contracts.state import BaseState, State


PROMOTED_CARRY_EVIDENCE = {
    "t_2ave": "M6b proof_bounds.json: all three strict-subset operational runs breached theta bounds after one 10 s step.",
    "ww": "M6b proof_bounds.json: all three runs developed extreme vertical velocity with strict-subset carry.",
    "mudf": "M6b real-IC bisection: advance_mu_t MUDF was computed but not committed with MU/theta.",
    "muave": "M6b failure-critic reviewer-report §1: mass running average absent from operational carry.",
    "muts": "M6b failure-critic reviewer-report §1: substep total mass absent from operational carry.",
    "ph_tend": "M6b failure-critic reviewer-report §1: geopotential tendency scratch absent from operational carry.",
    "_save": "M6b failure-critic reviewer-report §1: RK/acoustic transition save family absent from operational carry.",
}


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class OperationalCarry:
    """Production scan carry: prognostic ``State`` plus promoted WRF scratch.

    Field rationale:
    - ``t_2ave`` follows WRF ``module_small_step_em.F`` theta half-step
      averaging used by the small-step vertical recurrence.
    - ``ww``, ``muave`` and ``muts`` follow WRF ``advance_mu_t`` scratch
      updates in ``module_small_step_em.F:1066-1175``.
    - ``mudf`` follows WRF ``module_small_step_em.F:1102-1108`` where
      ``advance_mu_t`` updates the divergence-damping mass tendency in place.
    - ``ph_tend`` follows the WRF small-step geopotential tendency accumulator.
    - ``*_save`` fields keep the RK/acoustic transition state consumed across
      WRF small-step stages.
    - ``rthraten`` is the resident WRF radiative potential-temperature tendency
      (K/s, ``module_radiation_driver.F`` ``RTHRATEN``).  WRF refreshes it only
      once per ``radt`` interval and ADDS ``dt*RTHRATEN`` into theta at EVERY
      dynamics step over that interval (``phy_ra_ten`` in
      ``module_physics_addtendc.F``).  Carrying it here (instead of lumping the
      whole interval at one step) makes the radiation cadence WRF-faithful while
      keeping the held rate resident on device (no host transfer in the loop).
      Mass-grid (nz, ny, nx); starts at zero.
    """

    state: State
    t_2ave: jax.Array
    ww: jax.Array
    mudf: jax.Array
    muave: jax.Array
    muts: jax.Array
    ph_tend: jax.Array
    u_save: jax.Array
    v_save: jax.Array
    w_save: jax.Array
    t_save: jax.Array
    ph_save: jax.Array
    mu_save: jax.Array
    ww_save: jax.Array
    rthraten: jax.Array
    # --- v0.2.0 S6b: prognostic Noah-MP land carry threaded through the scan ---
    # ``noahmp_land`` is the prognostic NoahMPLandState (a registered pytree), or
    # ``None`` when Noah-MP is not activated (the carry pytree then has the same
    # structure as the pre-S6b carry; None is a consistent empty subtree). It
    # EVOLVES each physics step -- the standalone-replacement land fix.
    # ``noahmp_rad`` is the HELD surface radiation forcing for Noah-MP
    # (SOLDN/LWDN/COSZ as a 3-tuple of (ny,nx) device arrays), refreshed at the
    # radiation cadence and held between calls (WRF-faithful), resident on device;
    # ``None`` when Noah-MP is off.
    noahmp_land: Any = field(default=None)
    noahmp_rad: Any = field(default=None)
    # --- v0.6.0 scan-wire: persistent KF (cu=1) cumulus carry ----------------
    # ``cumulus_carry`` is the Kain-Fritsch ``(w0avg, nca)`` persistent state: the
    # running mean of vertical velocity (nz, ny, nx) feeding the KF trigger and the
    # ``nca`` cloud-relaxation countdown (ny, nx). ``None`` when no GPU-scan cumulus
    # scheme is active (the carry pytree is then structurally identical to the
    # pre-v0.6.0 carry). Appended LAST so the prefix of the existing carry leaves
    # keeps its pytree position; ``coupling.scan_adapters.initial_kf_carry`` seeds it.
    cumulus_carry: Any = field(default=None)
    # --- v0.6.0 Noah-classic operational land coupler -----------------------
    # ``noahclassic_land`` is the 4-layer Noah-classic land carry plus last land
    # flux diagnostics. ``noahclassic_rad`` is the held SOLDN/LWDN/COSZ tuple used
    # by the SFLX forcing assembler. Both are ``None`` unless an explicit
    # sf_surface_physics=2 run supplies a WRF-derived NoahClassicStatic/land bundle.
    noahclassic_land: Any = field(default=None)
    noahclassic_rad: Any = field(default=None)
    # --- v0.17 thermal-diffusion slab LSM (sf_surface_physics=1) coupler -------
    # ``slab_land`` is the 5-layer slab land carry (TSLB soil temperatures + last
    # land flux diagnostics, a SlabLandState pytree). ``slab_rad`` is the held
    # GSW/GLW down-radiation forcing the slab energy budget reads. Both are
    # ``None`` unless an explicit sf_surface_physics=1 run supplies a WRF-derived
    # SlabStaticBundle (TMN/THC/EMISS + soil ZS/DZS). Appended LAST so the prefix
    # of the existing carry leaves keeps its pytree position.
    slab_land: Any = field(default=None)
    slab_rad: Any = field(default=None)
    # --- v0.17 Pleim-Xiu (sf_surface_physics=7) 2-layer ISBA LSM coupler --------
    # ``px_land`` is the 2-layer ISBA land carry (TG/T2/WG/W2/WR + last land flux
    # diagnostics, a PleimXiuLandState pytree). ``px_rad`` is the held GSW/GLW
    # down-radiation. Both ``None`` unless an explicit sf_surface_physics=7 run
    # supplies a WRF-derived PleimXiuStaticBundle. Appended LAST.
    px_land: Any = field(default=None)
    px_rad: Any = field(default=None)
    # Explicit fp64 WRF base fields for opt-in perturbation-authoritative mixed
    # precision. Appended last so fp64_default carry prefixes stay unchanged.
    base_state: BaseState | None = field(default=None)
    # WRF radiation driver holds its flux diagnostics between calls. Seeded
    # to concrete arrays before scanning, read only by the output boundary.
    radiation_diagnostics: Any = field(default=None)
    cumulus_tendencies: Any = field(default=None)
    # Optional resident pre-repair/work telemetry; None has no device leaves.
    census: Any = field(default=None)
    # WRF ``h_diabatic`` (K/s): the previous post-RK microphysics theta_m heating
    # (moist_physics_finish_em) that rk_addtend_dry adds at every RK stage and the
    # final small_step_finish removes.  Seeded only under WRF-order microphysics;
    # None keeps the released carry structure.
    h_diabatic: Any = field(default=None)
    # WRF history surface fields from the last step's in-step physics
    # (:class:`HistoryDiagnostics`); None unless GPUWRF_HISTORY_INSTEP_DIAG=1.
    history_diagnostics: Any = field(default=None)
    # Full WRF history only: last Noah-MP outputs and per-DT J/m2 sums.
    # Optional leaves are seeded before scanning, kept on device and restarted.
    land_history: Any = field(default=None)
    energy_accumulators: Any = field(default=None)
    noahmp_precipitation: Any = field(default=None)  # previous-step WRF MP/KF rates, mm/s
    # WRF radiation ozone o3rad (VMR, z,y,x), held between radiation calls: the root refreshes it from the CAM
    # climatology at its radiation calls, nests receive the parent's field at every force-down (Registry
    # rdf=(p2c)).  Seeded only for nested runs under GPUWRF_NEST_O3_FROM_PARENT=1 (nesting/nest_o3.py).
    o3rad: Any = field(default=None)
    # bl_pbl_physics=9 CAM-UW carry (WRF KVM3D/KVH3D/TAURESX2D/TAURESY2D/TKE_PBL, REAL); None for
    # every other PBL, so released configurations keep their carry leaves unchanged.
    camuw_pbl: Any = field(default=None)
    # --- v0.3.4 RUC LSM (sf_surface_physics=3) coupler (lane evidence-bf4f97b13d) ---------------
    # ``ruc_land`` is the LSMRUC INOUT grid carry (a RucLandState pytree: TSK/SOILT1/
    # TSLB/SMOIS/SH2O/SMFR3D/KEEPFR3DFLAG/SNOW/SNOWH/SNOWC/CANWAT/QVG/QSG/QCG/...);
    # ``ruc_rad`` the held legacy downward radiation. ``None`` unless an explicit
    # sf_surface_physics=3 run supplies a RucStaticBundle. Appended LAST.
    ruc_land: Any = field(default=None)
    ruc_rad: Any = field(default=None)
    # ra_lw_physics=3 CAM held absorptivities (WRF state abstot_3d/absnxt_3d/emstot_3d, REAL, flat columns, a
    # physics.ra_cam.CamHeld) recomputed only every cam_abs_freq_s; None for every other LW scheme.
    cam_abs: Any = field(default=None)
    # grid_fdda=1 analysis nudging (lane evidence-d72b560b65): the auxinput10 analysis pair + held R*NDGDTEN
    # (WRF restart fields fdda3d / RUNDGDTEN..RQVNDGDTEN; assimilation.fdda_grid.GridFddaCarry).
    # None unless the domain selects grid_fdda=1, so every other configuration keeps its carry.
    fdda: Any = field(default=None)
    # --- v0.4.0 single-layer urban canopy model (sf_urban_physics=1, lane evidence-3166974836) ---
    # ``urban_slucm`` is the coupling.urban_slucm_hook.UrbanCarry (WRF TR/TB/TG/TC/QC/UC/
    # XXX*/TRL/TBL/TGL/DREL*/FLXHUM* urban state + C{M,H}{R,C}_SFCDIF + FRC_URB2D/UTYPE),
    # REAL; ``None`` unless an explicit sf_urban_physics=1 Noah-MP run seeds it. Appended LAST.
    urban_slucm: Any = field(default=None)
    # WRF lake snow/water/soil and held surface diagnostics, compact lake tiles.
    lake: Any = field(default=None)
    # Opt-in WRF tslist station samples; None has no device leaves or step work.
    timeseries: Any = field(default=None)
    # QNSE surface INOUT memory, MF condensate and interface exchange (WRF REAL).
    # obs_nudge_opt=1 rolling VAROBS/RKO frame + held SAVWT; None has no leaves.
    obs: Any = field(default=None)
    # Opt-in compact regional windows and completed frames; no leaves when OFF.
    regional_streams: Any = field(default=None)
    # WRF prec_acc_dt: three REAL surface buckets, absent when disabled.
    precipitation_buckets: Any = field(default=None)
    # nwp_diagnostics=1 resident maxima/UH; do_radar_ref=1 held REFL_10CM.
    nwp_diagnostics: Any = field(default=None)
    radar_reflectivity: Any = field(default=None)
    # WRF swint_opt=1: seven interpolation parameters and five held REAL fluxes.
    solar_interpolation: Any = field(default=None)
    # WRF TEMF (bl=10/sfclay=10), resident REAL Registry profiles + surface holds.
    temf: Any = field(default=None)
    # Compact BEP/BEM building/material state and Noah-MP multilayer PBL sources.
    urban_bep: Any = field(default=None)
    # Original WRF stochastic spectra, RNG seed words and held patterns; absent
    # unless explicitly selected in &stoch. No default device leaves/work.
    stochastic: Any = field(default=None)
    # Opt-in WRF up-feedback diagnostics whose forcing/history aliases differ.
    # Packed REAL mass planes; None preserves the released carry leaves.
    feedback_history: Any = field(default=None)
    # windfarm_opt=1: last PBL-call POWER (W); QKE lives on State.
    windfarm_power: Any = field(default=None)
    # WRF tracer_tend: held uncoupled PBL rates, absent when tracers are off.
    tracer_tendencies: Any = field(default=None)
    # OML1D Registry fields and MYNN hurricane nongusty friction velocity (REAL).
    ocean: Any = field(default=None)
    hurricane_ustm: Any = field(default=None)
    ssib_land: Any = field(default=None)
    ssib_rad: Any = field(default=None)
    qnse: Any = field(default=None)
    # cu=95 fixed-seed/domain uint32[2] keys; counters derive from persisted clock.
    osas_rng_key: Any = field(default=None)
    # cu=7/10/11: complete uncoupled WRF driver outputs and W0AVG lifetime.
    cuplus: Any = field(default=None)
    # opt_run=5: complete REAL groundwater/river/recharge and immutable MMF geometry.
    noahmp_mmf: Any = field(default=None)
    # GFDL ETARA native cloud counters/interval convection and held LW/SW rates.
    gfdl_radiation: Any = field(default=None)
    sst_skin: Any = field(default=None)  # WRF SST, SSTSK and DTW, absent when sst_skin=0
    noahmp_irrigation: Any = field(default=None)  # WRF irrigation event amounts/counters/accumulators
    noahmp_carbon: Any = field(default=None)  # six WRF dynamic vegetation carbon pools
    noahmp_groundwater: Any = field(default=None)  # opt_run1 positive-depth ZWT/WA/WT
    noahmp_tile_drain: Any = field(default=None)  # exact accumulated QTDRAIN [mm]
    # WRF RTHFTEN/RQVFTEN (cu 3/5/6/16/93): last-RK-stage theta/qv advection, decoupled by the
    # end-of-step mass and made dry in phy_prep_part2; uncoupled REAL (theta, qv) pair held for the
    # next cumulus call. None for every other scheme (no leaves, no work).
    cu_forcing: Any = field(default=None)
    # WRF aer_opt=1 held aerod (per-layer AOD of the six Tegen types, REAL (6, z, y, x)) on NESTED runs: the
    # root refreshes it at its radiation calls, every nest receives the parent's field at each force-down
    # (Registry aerod df=(p2c), nesting/nest_aerosol.py).  None otherwise (no leaves).
    aerod: Any = field(default=None)
    # WRF aer_opt=3 (mp28) TAOD5502D, REAL (y, x): column 550 nm AOD of gt_aod at the last radiation call (history
    # 'h' field, held between calls).  None otherwise (no leaves).
    taod5502d: Any = field(default=None)
    # Optional MYNN history only; no physical kernel ever reads these arrays.
    mynn_budget: Any = field(default=None)
    # &afwa afwa_severe_opt=1: resident WSPD10MAX maximum (diagnostics.afwa); None has no leaves.
    afwa_diagnostics: Any = field(default=None)


    # SSiB WRF soil/canopy + complete multilayer snow and held radiation.

    def replace(self, **updates) -> "OperationalCarry":
        values = {name: getattr(self, name) for name in self.__dataclass_fields__}
        values.update(updates)
        return type(self)(**values)

    def tree_flatten(self):
        values = tuple(getattr(self, name) for name in self.__dataclass_fields__)
        # Drop only trailing inactive appended groups, preserving the main prefix.
        for name in ('afwa_diagnostics','mynn_budget','taod5502d','aerod','cu_forcing','noahmp_tile_drain','noahmp_groundwater','noahmp_carbon',
                     'noahmp_irrigation','sst_skin','gfdl_radiation','noahmp_mmf'):
            if getattr(self,name) is not None:
                break
            values = values[:-1]
        return values, None

    @classmethod
    def tree_unflatten(cls, aux, children):
        del aux
        return cls(*children)


class HistoryDiagnostics(NamedTuple):
    """WRF history surface fields produced by the last step's in-step physics.

    WRF writes history BEFORE ``solve`` (module_integrate.F:375 vs :393), so the
    surface fields of a frame at time t are the previous step's ``surface_driver``
    values on its step-start state (``PSFC = p8w(kts)``, module_surface_driver.F:1988;
    Noah-MP land T2 overwrite :3469-3473), not a re-solve on the post-step state.
    Leaves are 2-D WRF REAL, seeded once and cast explicitly on every write.
    ``hfx`` is ``None`` when ``State`` itself carries HFX.
    """

    t2: Any
    q2: Any
    u10: Any
    v10: Any
    lh: Any
    psfc: Any
    hfx: Any = None
    # MYJSFC/QNSESFC equivalent-roughness winds; None adds no other-scheme leaves.
    u10e: Any = None
    v10e: Any = None

    def write(self, values: dict[str, Any]) -> "HistoryDiagnostics":
        """Return the container with ``values`` cast to the seeded leaf dtype/shape."""

        def put(old, new):
            if old is None:
                return None
            return jnp.asarray(new, dtype=old.dtype).reshape(old.shape)

        return HistoryDiagnostics(*(put(getattr(self, name),
            values.get(name, getattr(self, name)) if name in ('u10e', 'v10e') else values[name])
            for name in self._fields))


def history_instep_diag_enabled() -> bool:
    """``GPUWRF_HISTORY_INSTEP_DIAG=1`` writes history surface fields from in-step physics."""

    return os.environ.get("GPUWRF_HISTORY_INSTEP_DIAG", "0").strip().lower() in {"1", "true", "yes", "on"}


def seed_history_diagnostics(state: State, *, myjsfc: bool = False,
                             qnsesfc: bool = False) -> HistoryDiagnostics:
    """Zero WRF REAL container shaped like ``state.t_skin`` (filled by the first step)."""

    zero = jnp.zeros(jnp.shape(state.t_skin), dtype=jnp.float32)
    hfx = None if "hfx" in getattr(type(state), "__slots__", ()) else zero
    return HistoryDiagnostics(t2=zero, q2=zero, u10=zero, v10=zero, lh=zero, psfc=zero, hfx=hfx,
                              u10e=zero if myjsfc or qnsesfc else None,
                              v10e=zero if myjsfc or qnsesfc else None)


def _base_mu(state: State, base_state: BaseState | None = None) -> jax.Array:
    """Return resident WRF ``MUB`` from explicit total/perturbation fields."""

    if base_state is not None:
        return jnp.asarray(base_state.mub)
    return jnp.asarray(state.mu_total) - jnp.asarray(state.mu_perturbation)


def initial_operational_carry(
    state: State,
    *,
    noahmp_land: Any = None,
    noahmp_rad: Any = None,
    cumulus_carry: Any = None,
    noahclassic_land: Any = None,
    noahclassic_rad: Any = None,
    slab_land: Any = None,
    slab_rad: Any = None,
    px_land: Any = None,
    px_rad: Any = None,
    base_state: BaseState | None = None,
    ruc_land: Any = None,
    ruc_rad: Any = None,
    noahmp_mmf: Any = None,
) -> OperationalCarry:
    """Build promoted carry from the initialized operational ``State``.

    WRF history output does not expose all small-step scratch directly, so the
    production initial condition mirrors the M6B3 savepoint extractor: ``ww``
    and ``ph_tend`` start at zero, ``muave`` starts from perturbation ``MU``,
    and ``muts`` starts from ``MUB + MU``.

    ``noahmp_land``/``noahmp_rad`` (v0.2.0 S6b) seed the prognostic Noah-MP land
    carry + held surface-radiation forcing when Noah-MP is activated; both default
    to ``None`` (Noah-MP off; the carry is structurally identical to pre-S6b).
    """

    mu_base = _base_mu(state, base_state)
    muts = jnp.asarray(mu_base, dtype=jnp.float64) + jnp.asarray(state.mu_perturbation, dtype=jnp.float64)
    ww = jnp.zeros_like(state.w, dtype=jnp.float64)
    mudf = jnp.zeros_like(state.mu_perturbation, dtype=jnp.float64)
    ph_tend = jnp.zeros_like(state.ph_perturbation, dtype=jnp.float64)
    return OperationalCarry(
        state=state,
        base_state=base_state,
        # F7G: ``t_2ave`` is the WRF small-step WORK-theta running average
        # (module_small_step_em.F:1341-1344), NOT the full initialized theta.  At a
        # fresh RK stage on a fixed-mass rest thermal the coupled work theta ``t_2``
        # is zero, so ``t_2ave`` must start at ZERO; seeding it with the full
        # initialized theta double-counts the thermal as a spurious advance_w term-B
        # buoyancy source (gpt-council-findings.md §3.5).
        t_2ave=jnp.zeros_like(state.theta, dtype=jnp.float64),
        ww=ww,
        mudf=mudf,
        # F7G: ``muave`` is the small-step mass-WORK running average
        # (module_small_step_em.F:1102-1108).  For a fixed-mass thermal with mu'=0
        # and no mass tendency it is zero; it becomes nonzero only from actual
        # small-step mass evolution, so seed it at zero rather than the full mu'.
        muave=jnp.zeros_like(state.mu_perturbation, dtype=jnp.float64),
        muts=muts,
        ph_tend=ph_tend,
        u_save=jnp.asarray(state.u),
        v_save=jnp.asarray(state.v),
        w_save=jnp.asarray(state.w),
        t_save=jnp.asarray(state.theta),
        ph_save=jnp.asarray(state.ph, dtype=jnp.float64),
        mu_save=jnp.asarray(state.mu_perturbation, dtype=jnp.float64),
        ww_save=ww,
        # Held WRF radiative theta tendency (K/s). Zero until the first radiation
        # call refreshes it; theta += dt*rthraten is applied every dynamics step.
        # Match theta dtype so force_fp64 keeps the held rate fp64.
        rthraten=jnp.zeros_like(state.theta),
        noahmp_land=noahmp_land,
        noahmp_rad=noahmp_rad,
        cumulus_carry=cumulus_carry,
        noahclassic_land=noahclassic_land,
        noahclassic_rad=noahclassic_rad,
        slab_land=slab_land,
        slab_rad=slab_rad,
        px_land=px_land,
        px_rad=px_rad,
        ruc_land=ruc_land,
        ruc_rad=ruc_rad,
        noahmp_mmf=noahmp_mmf,
    )


__all__ = [
    "HistoryDiagnostics",
    "OperationalCarry",
    "PROMOTED_CARRY_EVIDENCE",
    "history_instep_diag_enabled",
    "initial_operational_carry",
    "seed_history_diagnostics",
]
