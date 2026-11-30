"""JAX MYNN2.5 PBL column kernel for M5-S2."""

from __future__ import annotations

from gpuwrf._x64_config import configure_jax_x64

import os
from functools import partial
from typing import Iterable

import jax
from jax import config, lax
import jax.numpy as jnp
import numpy as np

from gpuwrf.contracts.real_constfold import R4, real_constant
from gpuwrf.debug.asserts import assert_finite, assert_physical_bounds
from gpuwrf.physics.mynn_constants import (
    mynn_constant as _typed_mynn_constant,
    A1,
    A2,
    B1,
    B2,
    C1,
    C2,
    C5,
    CKMOD,
    CPHM_UNST,
    CTAU,
    E1C,
    E2C,
    E3C,
    E4C,
    E5C,
    G1,
    G2,
    GRAV,
    GTR,
    KARMAN,
    LOCAL_ALP1,
    LOCAL_ALP2,
    LOCAL_ALP3,
    LOCAL_ALP4,
    LOCAL_CNS,
    LOCAL_ELF_SOFT_MAX,
    LOCAL_ELT_MAX,
    LOCAL_ELT_MIN,
    MAX_PBLH_TRANSITION,
    MIN_PBLH,
    NL_ALP1,
    NL_ALP2,
    NL_ALP3,
    NL_ALP4,
    NL_ALP5,
    NL_BOULAC_LMAX,
    NL_CNS,
    NL_ELT_MAX,
    NL_ELT_MAX_WATER,
    NL_ELT_MIN,
    NL_QKW_ELB_MIN,
    NL_UONSET,
    P608,
    QKEMIN,
    QMIN,
    SQFAC,
    TKE_EPS,
    ZMAX,
)
from gpuwrf.physics.mynn_sgs_cloud import (
    CLOUDPDF_OPTIONS,
    dmp_shallow_cu_overwrite,
    mym_condensation_cloudpdf01,
    mym_condensation_cloudpdf2,
    sgs_cloud_enabled,
)
from gpuwrf.physics.mynn_surface_stub import surface_layer
from gpuwrf.physics.tridiagonal_solver import solve_tridiagonal


configure_jax_x64()


def mynn_constant(name, dtype):
    return _typed_mynn_constant(name, dtype, globals()[name])


# WRF REAL fold of (one-c2) in mym_level2 f1/f2 (module_bl_mynnedmf.F90:1555/1557), evidence-59c80ecaa4.
_ONE_M_C2_REAL = R4(1.0) - R4(C2)


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return int(value.strip())
    except ValueError:
        return default


# Leading-column tiling over the flattened batch axis (the RRTMG pattern,
# proofs/v013/rrtmg_column_tile.json).  The default BouLac free-atmosphere
# length (`_boulac_length_dense`) materialises dense ``(B, nz, nz)`` PE matrices:
# at 641x321x50 fp64 ONE such matrix is ~3.8 GiB and several are live at once, so
# a whole-domain batch dominates the non-radiation physics peak.  (The O(nz)
# `_boulac_length_onz` drops these but is default-OFF on an XLA compile
# pathology; see `_MYNN_BOULAC_ONZ`.)  Every MYNN op is per-column (reductions
# run over the level axis; the EDMF plume sum runs inside a per-column vmap).
# Tile-vs-untiled is
# proven bit-identical on GPU including ragged tiles at the production tile
# width; on the CPU backend the implicit tridiagonal solves can differ by
# 1-2 ulp on scattered columns from batch-width-dependent SIMD codegen (all
# turbulence/diagnostic fields stay bit-exact) -- see
# proofs/v014/mythos_memory_fixes_260609.json.  CPU test/savepoint batches are
# below the default tile width, so they take the structurally untiled path.
# Set `GPUWRF_MYNN_COLUMN_TILING=0` or `GPUWRF_MYNN_COLUMN_TILE_COLS=0` for the
# whole-batch reference path used by proofs.
_MYNN_COLUMN_TILING = _env_bool("GPUWRF_MYNN_COLUMN_TILING", True)
_MYNN_COLUMN_TILE_COLS = max(0, _env_int("GPUWRF_MYNN_COLUMN_TILE_COLS", 16384))

# v0.15 perf lever (default OFF, proven opt-in): run the dense (B, nz, nz)
# BouLac free-atmosphere length-scale parcel search (`_boulac_length_dense`) in
# fp32 and cast the (lb1, lb2) lengths back to the caller dtype.  The BouLac
# matrices are the measured non-radiation hot spot (NVTX: MYNN_PBL(EDMF) ~88
# ms/step on d01, ~87% of the step; one fp64 (16384,44,44) array = 254 MB and
# ~20 live).
# The length scale is a capped/blended diagnostic mixing length, so fp32 on it is
# an operational-impact question (NOT bitwise).  CORRECTNESS PROVEN: 1-step
# injection theta rel 1.9e-10 (proofs/perf/v015/mynn_fp32_boulac_ab.json) and the
# short-forecast frozen-tolerance field gate PASSES at 0.06% of the manifest
# limits (proofs/perf/v015/tiered_gate_combined.json).
#
# Why DEFAULT OFF despite being correctness-safe and ~8 ms faster on the MYNN
# step: turning it ON in the FULL operational pipeline triggers an XLA "Very slow
# compile" pathology -- the mixed fp32/fp64 BouLac fusion makes the operational
# forecast jit compile crawl (>4 min, then stalls), reproduced on this branch
# across BFC/cuda_async allocators and with autotuning on/off.  The SAME pipeline
# with this knob OFF compiles cleanly in ~80 s (0 slow-compile warnings).  The
# DOMINANT v0.15 wall win (GPUWRF_MYNN_COND_NITER=16, -70 ms/step) is independent
# of this and stays default-ON.  Set GPUWRF_MYNN_BOULAC_FP32=1 to opt in where the
# one-time compile cost is acceptable (it is a validated, field-gate-passing win).
_MYNN_BOULAC_FP32 = _env_bool("GPUWRF_MYNN_BOULAC_FP32", False)

# v0.15 BouLac O(nz) memory lever (default OFF -- BLOCKED by an XLA pathology).
# The production `_boulac_length` materialises dense (B, nz, nz) PE-accumulation
# matrices to find the parcel up/down length scale; `_boulac_length_onz` is a
# WRF-faithful O(nz)-memory reformulation (the inner izz parcel search runs as a
# straight-line unrolled loop over the search axis, carrying only O(B, nz)
# accumulators).  It is PROVEN correct (proofs/perf/v015/boulac_nz_oracle.json:
# max_rel 2.4e-16 vs a loop-for-loop WRF NumPy transcription across 8
# stratification regimes) and PROVEN faster + lighter IN ISOLATION
# (proofs/perf/v015/boulac_nz_perf_ab.json: 1.30x / -387 MB on the d01 16384x44
# step, step-output theta identical to 1.9e-16).  BUT when fused into the FULL
# operational forecast jit it triggers the SAME XLA "Very slow compile" pathology
# as GPUWRF_MYNN_BOULAC_FP32 (>7 min, no completion; reproduced for both a
# lax.scan and a Python-unrolled form, BFC + cuda_async, autotune on/off): the
# data-dependent O(nz) search defeats the fusion that the pure-cumsum dense form
# enjoys.  So the dense form stays the DEFAULT (it compiles in ~80 s and is the
# v0.14-frozen-gate-passing path).  Set GPUWRF_MYNN_BOULAC_ONZ=1 to opt in once
# the XLA compile pathology is resolved (Fable escalation: fusion-boundary work).
_MYNN_BOULAC_ONZ = _env_bool("GPUWRF_MYNN_BOULAC_ONZ", False)
_MYNN_PSIG_CLAMP = _env_bool("GPUWRF_MYNN_PSIG_CLAMP", False)

# v0.15 IDENTITY fix (default ON): the WRF MYNN-EDMF subgrid-cloud chain --
# mym_condensation CASE(2) (bl_mynn_cloudpdf=2, the WRF Registry default the
# CPU truth runs with), the closure-2.6 prognostic total-water variance qsq,
# the DMP shallow-cu cldfra/qc_bl overwrite, and the SGS-cloud-aware thlv
# buoyancy. Without it the cloud-topped marine boundary layer under-entrains
# (no cloud buoyancy + no cloud for radiation) -> the Canary L2 d02 QVAPOR
# inversion-height miss (rmse 1.45e-3 vs the 1.0e-3 frozen limit).
# GPUWRF_MYNN_SGS_CLOUD=0 restores the pre-v0.15 dry-buoyancy path (shared
# gate with the icloud_bl radiation merge; see mynn_sgs_cloud.sgs_cloud_enabled).
_MYNN_SGS_CLOUD = sgs_cloud_enabled()
_MYNN_ELB_MF = _env_bool("GPUWRF_MYNN_ELB_MF", False)

CP_MYNN = 7.0 * 287.0 / 2.0
RCP_MYNN = 287.0 / CP_MYNN
XLVCP_MYNN = 2.5e6 / CP_MYNN
XLSCP_MYNN = 2.85e6 / CP_MYNN


@jax.tree_util.register_pytree_node_class
class MynnPBLColumnState:
    """Pytree for a batch of independent MYNN PBL columns on mass levels."""

    __slots__ = (
        "u",
        "v",
        "w",
        "theta",
        "qv",
        "tke",
        "p",
        "rho",
        "dz",
        "km",
        "kh",
        "el",
        "qc",
        "qi",
        # --- v0.15 SGS-cloud leaves (append-only so old flattens reconstruct) ---
        # qs: resolved snow (feeds the WRF thlv rebuild + rh_hack);
        # qsq: PROGNOSED total-water variance <q'w q'w> (closure 2.6);
        # qc_bl/qi_bl/cldfra_bl: mym_condensation CASE(2) SGS cloud outputs.
        "qs",
        "qsq",
        "qc_bl",
        "qi_bl",
        "cldfra_bl",
        "maxmf",
        "maxwidth",
        "ztop_plume",
        # WRF passes pi_phy independently of the hydrostatic pressure p1.
        "exner",
        "ni",
        "spp_pattern",
        # WRF MYNN passive number scalars beyond QNI (QNC, QNWFA, QNIFA; dict keyed
        # by State leaf name, None when the MP carries none of them).
        "passive",
        # Opt-in bl_mynn_cloudpdf=0 (tsq/cov) and 1/-1 (sh3d) previous-step MYNN
        # state; None (no leaves) for the Registry default cloudpdf=2.
        "tsq",
        "cov",
        "sh3d",
    )

    def __init__(self, u, v, w, theta, qv, tke, p, rho, dz, km, kh, el, qc=None, qi=None,
                 qs=None, qsq=None, qc_bl=None, qi_bl=None, cldfra_bl=None,
                 maxmf=None, maxwidth=None, ztop_plume=None, exner=None, ni=None, spp_pattern=None,
                 passive=None, tsq=None, cov=None, sh3d=None) -> None:
        self.u = u
        self.v = v
        self.w = w
        self.theta = theta
        self.qv = qv
        self.tke = tke
        self.p = p
        self.rho = rho
        self.dz = dz
        self.km = km
        self.kh = kh
        self.el = el
        self.qc = jnp.zeros_like(qv) if qc is None else qc
        self.qi = jnp.zeros_like(qv) if qi is None else qi
        self.qs = jnp.zeros_like(qv) if qs is None else qs
        self.qsq = jnp.zeros_like(qv) if qsq is None else qsq
        self.qc_bl = jnp.zeros_like(qv) if qc_bl is None else qc_bl
        self.qi_bl = jnp.zeros_like(qv) if qi_bl is None else qi_bl
        self.cldfra_bl = jnp.zeros_like(qv) if cldfra_bl is None else cldfra_bl
        self.exner = exner
        self.ni = ni
        self.spp_pattern = spp_pattern
        self.passive = passive
        self.tsq = tsq
        self.cov = cov
        self.sh3d = sh3d
        for name, value in (("maxmf", maxmf), ("maxwidth", maxwidth), ("ztop_plume", ztop_plume)):
            setattr(self, name, jnp.zeros_like(qv[..., 0]) if value is None else value)

    def replace(self, **updates) -> "MynnPBLColumnState":
        """Returns a same-layout pytree with named fields replaced."""

        values = {name: getattr(self, name) for name in self.__slots__}
        values.update(updates)
        return type(self)(**values)

    def tree_flatten(self):
        """Presents all column arrays as JAX leaves."""

        return tuple(getattr(self, name) for name in self.__slots__), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        """Rebuilds the state after a JAX transform."""

        del aux
        return cls(*children)

    def __eq__(self, other: object) -> bool:
        """Implements array-aware equality outside JIT for cache/debug tests."""

        if not isinstance(other, MynnPBLColumnState):
            return NotImplemented
        return all(
            (left is right if left is None or right is None else
             left.shape == right.shape
             and left.dtype == right.dtype
             and np.array_equal(np.asarray(left), np.asarray(right)))
            for left, right in zip(_leaves(self), _leaves(other), strict=True)
        )

    def __hash__(self) -> int:
        """Hashes small column states outside the physics hot path."""

        parts = []
        for leaf in _leaves(self):
            if leaf is None:
                parts.append(None)
                continue
            host = np.asarray(leaf)
            parts.append((tuple(host.shape), str(host.dtype), host.tobytes()))
        return hash(tuple(parts))


def _leaves(state: MynnPBLColumnState) -> Iterable[jax.Array]:
    """Centralizes leaf iteration for equality, hashing, and byte accounting."""

    return (getattr(state, name) for name in MynnPBLColumnState.__slots__)


def _clip_state(state: MynnPBLColumnState) -> MynnPBLColumnState:
    """Applies WRF-like lower bounds before column physics."""

    return state.replace(
        qv=jnp.maximum(state.qv, 0.0),
        qc=jnp.maximum(state.qc, 0.0),
        qi=jnp.maximum(state.qi, 0.0),
        qs=jnp.maximum(state.qs, 0.0),
        qsq=jnp.maximum(state.qsq, 0.0),
        tke=jnp.maximum(state.tke, TKE_EPS),
        rho=jnp.maximum(state.rho, 1.0e-4),
        dz=jnp.maximum(state.dz, 1.0),
    )


def _zero_like(x):
    return x * 0.0


def _zero_edge_like(x):
    """Returns one zero edge column matching the batch dimensions of `x`."""

    return x[..., :1] * 0.0


def _edge_heights(dz):
    """Builds WRF-style interface heights with `zw(kts)=0`."""

    return jnp.concatenate((_zero_edge_like(dz), jnp.cumsum(dz, axis=-1)), axis=-1)


def _wrf_zw(dz):
    """Returns the WRF `zw(kts:kte)` subset used by MYNN internals."""

    return _edge_heights(dz)[..., :-1]


def _interface_dz(dz):
    """Returns `0.5*(dz(k)+dz(k-1))` with the surface slot unused."""

    interior = 0.5 * (dz[..., 1:] + dz[..., :-1])
    return jnp.concatenate((dz[..., :1], interior), axis=-1)


def _virtual_potential(theta, qv):
    """WRF virtual potential temperature ``thv = theta*(1+p608*sqv)``.

    WRF MYNN forms the buoyancy variable from the SPECIFIC humidity
    ``sqv = qv/(1+qv)`` (``module_bl_mynnedmf.F:673`` ``thv1(k)=th1(k)*(1+p608*sqv1(k))``
    and the ``thlv1`` build at :1006-1008), NOT the mixing ratio. The kernel
    previously used the mixing ratio ``qv`` directly; at the well-mixed-layer top
    the buoyancy gradient ``dthv/dz`` is a knife-edge near zero, and the ~1%
    ``qv`` vs ``qv/(1+qv)`` difference is enough to flip its sign — which decides
    whether the level-2.5 Sh treats the entrainment cell as (un)stable. Using the
    faithful specific humidity suppresses the spurious entrainment-zone over-mixing
    (the dominant clear-sky exch_h miss). qc/qi liquid-water (thl) and the SGS
    cloud-PDF condensate that WRF also folds into ``thlv1`` are zero in the dry
    unsaturated column and remain out of scope (see report)."""

    sqv = qv / (1.0 + jnp.maximum(qv, 0.0))
    return theta * (1.0 + mynn_constant("P608", theta.dtype) * sqv)


def _exner_from_pressure(p):
    return (p / 100000.0) ** RCP_MYNN


def _column_exner(state):
    """WRF pi_phy when supplied; preserve the retained pressure-derived path."""
    return _exner_from_pressure(state.p) if state.exner is None else state.exner


def _ni_plume_kwargs(state):
    return {**({} if state.ni is None else {'qni':state.ni}),
            **({} if not state.passive else {'passive':state.passive})}


def _specific_moisture_components(state: MynnPBLColumnState):
    """Return WRF MYNN specific contents from WRF-style mixing ratios.

    WRF ``mynnedmf_pre_run`` converts vapor and cloud mixing ratios to specific
    contents before MYNN (`sqv=qv/(1+qv)`, and the cloud species use the same
    denominator).  The column state stores the prognostic WRF mixing ratios, so
    the cloud-aware thermodynamic closure has to do that conversion explicitly.
    """

    qv = jnp.maximum(state.qv, 0.0)
    denom = 1.0 + qv
    sqv = qv / denom
    sqc = jnp.maximum(state.qc, 0.0) / denom
    sqi = jnp.maximum(state.qi, 0.0) / denom
    sqw = sqv + sqc + sqi
    return sqv, sqc, sqi, sqw


def _specific_snow_content(state: MynnPBLColumnState):
    """WRF ``sqs`` (snow specific content); excluded from ``sqw`` (driver :675)."""

    qv = jnp.maximum(state.qv, 0.0)
    return jnp.maximum(state.qs, 0.0) / (1.0 + qv)


def _liquid_potential_temperature(state: MynnPBLColumnState):
    """WRF ``thl`` from theta plus cloud liquid/ice specific contents."""

    _sqv, sqc, sqi, _sqw = _specific_moisture_components(state)
    exner = _column_exner(state)
    return state.theta - XLVCP_MYNN / exner * sqc - XLSCP_MYNN / exner * sqi


def _moist_virtual_potential(state: MynnPBLColumnState, sgs_cloud: bool = False):
    """WRF ``thv`` and cloud-aware ``thlv`` used by MYNN level-2 closure.

    ``sgs_cloud=True`` applies the WRF driver ``thlv1`` rebuild AFTER
    ``mym_condensation``/``DMP_mf`` (module_bl_mynnedmf.F:1005-1009):

        thlv1(k) = (th1 - xlvcp/ex*max(qc_bl1, sqc1)
                        - xlscp/ex*max(qi_bl1, sqi1+sqs1)) * (1+p608*sqv1)

    i.e. the SGS cloud condensate (``state.qc_bl``/``state.qi_bl``) enters the
    buoyancy variable wherever it exceeds the resolved condensate. This is the
    load-bearing SGS-cloud buoyancy coupling (``use_buoy=.false.`` makes the
    vt/vq route dead); without it a cloud-topped marine boundary layer sees a
    spuriously stable cloud layer and under-entrains (the Canary QVAPOR
    inversion-height miss). ``sgs_cloud=False`` keeps the resolved-only form
    used at the driver entry and by the cold-start ``mym_initialize`` path.
    """

    sqv, sqc, sqi, _sqw = _specific_moisture_components(state)
    exner = _column_exner(state)
    thv = state.theta * (1.0 + mynn_constant("P608", state.theta.dtype) * sqv)
    if sgs_cloud:
        liq = jnp.maximum(state.qc_bl, sqc)
        ice = jnp.maximum(state.qi_bl, sqi + _specific_snow_content(state))
    else:
        liq = sqc
        ice = sqi
    thlv = (
        state.theta
        - XLVCP_MYNN / exner * liq
        - XLSCP_MYNN / exner * ice
    ) * (1.0 + mynn_constant("P608", state.theta.dtype) * sqv)
    return thv, thlv


def _surface_terms(state: MynnPBLColumnState, surface=None):
    """Builds the surface fluxes used by the column kernel.

    When ``surface`` (a :class:`mynn_surface_stub.SurfaceFluxes`) is provided —
    the operational coupling path, where the real WRF revised surface layer
    (``physics.surface_layer.surface_layer``) ran first in ``surface_adapter`` —
    the kernel consumes those fluxes directly. When it is ``None`` (the analytic
    Tier-1/Tier-2 MYNN fixture path) the legacy neutral-bulk stub is used so the
    standalone MYNN fixture stays a pure PBL test. The surface→MYNN order and
    flux hand-off are the FROZEN Gate-1 coupling (coupler_interface.md §3)."""

    flux = surface_layer(state) if surface is None else surface
    if os.environ.get("GPUWRF_MYNN_SFC_WSPD", "0") == "1" and surface is not None:
        if flux.wspd is None:
            raise ValueError("MYNN surface WSPD is missing; run SFCLAY_mynn before MYNN")
        wind = flux.wspd
    else:
        wind = jnp.maximum(jnp.sqrt(state.u[..., 0] * state.u[..., 0] + state.v[..., 0] * state.v[..., 0]), 0.2)
    rhosfc = flux.rhosfc
    if _env_bool("GPUWRF_MYNN_RHOSFC_WRF", False) and getattr(flux, "psfc", None) is not None:
        dtype = state.theta.dtype
        one = jnp.asarray(1.0, dtype)
        ep1 = jnp.asarray(461.6, dtype) / jnp.asarray(287.0, dtype) - one
        tk0 = state.theta[..., 0] * _column_exner(state)[..., 0]
        # module_bl_mynnedmf.F90:3964: additive qv term is intentional.
        rhosfc = flux.psfc / (jnp.asarray(287.0, dtype) * (tk0 + ep1 * state.qv[..., 0]))
    return flux, wind, flux.fltv, rhosfc


def _mynn_dheat_kwargs(qke_new, el, pressure):
    """Original MYNN driver dissipative heating, after mym_predict (REAL).

    Pristine module_bl_mynnedmf.F:340 hardcodes dheat_opt=1. Its :1044-1051
    source heats kts:kte-1 in K/s, with top zero. This flag preserves the
    previous program when OFF; no namelist switch exists in that WRF path.
    """
    if os.environ.get("GPUWRF_MYNN_DHEAT", "0") != "1":
        return {}
    mean_el = 0.5 * (el[..., :-1] + el[..., 1:])
    rate = qke_new[..., :-1] ** 1.5 / (B1 * jnp.maximum(mean_el, 1.0)) / CP_MYNN
    rate = jnp.minimum(jnp.maximum(rate, 0.0), 0.002)
    rate = rate * jnp.exp(-10000.0 / jnp.maximum(pressure[..., :-1], 1.0))
    return {"diss_heat": jnp.concatenate((rate, jnp.zeros_like(qke_new[..., -1:])), axis=-1)}


def _flux_richardson(ri, ri1, ri2, ri3, ri4, rfc):
    """WRF-faithful flux Richardson formula with an unguarded SQRT radicand."""

    radicand = ri * ri - ri3 * ri + ri4
    return jnp.minimum(ri1 * (ri + ri2 - jnp.sqrt(radicand)), rfc)


def _mym_level2(state: MynnPBLColumnState, *, thlv_override=None):
    """WRF MYNN `mym_level2`: level-2 gradients and stability functions.

    The buoyancy gradient uses the SGS-cloud-aware ``thlv`` (the WRF driver
    thlv1 rebuild with ``max(qc_bl, sqc)``); for states whose ``qc_bl``/``qi_bl``
    leaves are zero (cold start, analytic fixtures, pre-condensation callers)
    this reduces EXACTLY to the previous resolved-only form.
    """

    if thlv_override is None:
        _thv, thlv = _moist_virtual_potential(state, sgs_cloud=True)
    else:
        thlv = thlv_override
    thl = _liquid_potential_temperature(state)
    _sqv, _sqc, _sqi, sqw = _specific_moisture_components(state)
    dzk = _interface_dz(state.dz)[..., 1:]
    duz = ((state.u[..., 1:] - state.u[..., :-1]) ** 2 + (state.v[..., 1:] - state.v[..., :-1]) ** 2) / (dzk * dzk)
    dtl_i = (thl[..., 1:] - thl[..., :-1]) / dzk
    dqw_i = (sqw[..., 1:] - sqw[..., :-1]) / dzk
    dtv_i = (thlv[..., 1:] - thlv[..., :-1]) / dzk
    gm_i = duz
    gh_i = -dtv_i * mynn_constant("GTR", state.theta.dtype)

    ri = -gh_i / jnp.maximum(duz, 1.0e-10)
    a2fac = jnp.where(CKMOD == 1.0, 1.0 / (1.0 + jnp.maximum(ri, 0.0)), 1.0)
    rfc = G1 / (G1 + mynn_constant("G2", state.theta.dtype))
    # (one-c2) is a REAL PARAMETER fold in WRF (module_bl_mynnedmf.F90:1555/1557), evidence-59c80ecaa4.
    one_m_c2 = real_constant(_ONE_M_C2_REAL, 1.0 - C2, state.theta.dtype)
    f1 = B1 * (G1 - mynn_constant("C1", state.theta.dtype)) + 3.0 * mynn_constant("A2", state.theta.dtype) * a2fac * one_m_c2 * (1.0 - C5) + 2.0 * mynn_constant("A1", state.theta.dtype) * (3.0 - 2.0 * C2)
    f2 = B1 * (G1 + mynn_constant("G2", state.theta.dtype)) - 3.0 * mynn_constant("A1", state.theta.dtype) * one_m_c2
    rf1 = B1 * (G1 - mynn_constant("C1", state.theta.dtype)) / f1
    rf2 = B1 * G1 / f2
    smc = mynn_constant("A1", state.theta.dtype) / (mynn_constant("A2", state.theta.dtype) * a2fac) * f1 / f2
    shc = 3.0 * (mynn_constant("A2", state.theta.dtype) * a2fac) * (G1 + mynn_constant("G2", state.theta.dtype))

    ri1 = 0.5 / smc
    ri2 = rf1 * smc
    ri3 = 4.0 * rf2 * smc - 2.0 * ri2
    ri4 = ri2 * ri2
    rf = _flux_richardson(ri, ri1, ri2, ri3, ri4, rfc)
    sh_i = shc * (rfc - rf) / (1.0 - rf)
    sm_i = smc * (rf1 - rf) / (rf2 - rf) * sh_i

    z = _zero_edge_like(state.theta)
    dtv = jnp.concatenate((z, dtv_i), axis=-1)
    dtl = jnp.concatenate((z, dtl_i), axis=-1)
    dqw = jnp.concatenate((z, dqw_i), axis=-1)
    gm = jnp.concatenate((z, gm_i), axis=-1)
    gh = jnp.concatenate((z, gh_i), axis=-1)
    sm = jnp.concatenate((z, sm_i), axis=-1)
    sh = jnp.concatenate((z, sh_i), axis=-1)
    return dtl, dqw, dtv, gm, gh, sm, sh


def _first_or_fallback(candidates, fallback):
    """Returns the lowest-height finite candidate along the column."""

    value = jnp.min(candidates, axis=-1)
    return jnp.where(jnp.isfinite(value), value, fallback)


def _get_pblh(state: MynnPBLColumnState, qke, xland=1.0):
    """Dry JAX transcription of WRF `GET_PBLH` for MYNN length-scale input."""

    thv, _thlv = _moist_virtual_potential(state)
    zw = _wrf_zw(state.dz)
    nz = state.dz.shape[-1]
    idx = jnp.arange(nz)
    lowest_200 = (idx >= 1) & (zw <= 200.0)
    minthv = jnp.min(jnp.where(lowest_200, thv, jnp.inf), axis=-1)
    minthv = jnp.where(jnp.isfinite(minthv), minthv, thv[..., 0])
    delt_thv = 1.0
    from gpuwrf.kernels.phys_mynn_cloudmix import cloudmix_enabled
    if cloudmix_enabled():
        landsea = jnp.broadcast_to(jnp.asarray(xland, state.theta.dtype), thv.shape[:-1])
        delt_thv = jnp.where(landsea >= 1.5, 1.0, 1.25)[..., None]
    theta_hit = (idx >= 1) & (idx <= nz - 2) & (thv >= (minthv[..., None] + delt_thv))
    prev_thv = jnp.concatenate((thv[..., :1], thv[..., :-1]), axis=-1)
    prev_dz = jnp.concatenate((state.dz[..., :1], state.dz[..., :-1]), axis=-1)
    theta_candidate = zw - prev_dz * jnp.minimum((thv - (minthv[..., None] + delt_thv)) / jnp.maximum(thv - prev_thv, 1.0e-6), 1.0)
    theta_pblh = _first_or_fallback(jnp.where(theta_hit, theta_candidate, jnp.inf), zw[..., 1])

    maxqke = jnp.maximum(qke[..., 0], 0.0)
    tke_eps = jnp.maximum(maxqke / 40.0, 0.01)
    qtke = jnp.maximum(0.5 * qke, 0.0)
    qtkem1 = jnp.concatenate((qtke[..., :1], qtke[..., :-1]), axis=-1)
    tke_hit = (idx >= 1) & (idx <= nz - 2) & (qtke <= tke_eps[..., None])
    tke_candidate = zw - prev_dz * jnp.minimum((tke_eps[..., None] - qtke) / jnp.maximum(qtkem1 - qtke, 1.0e-6), 1.0)
    tke_pblh = jnp.maximum(_first_or_fallback(jnp.where(tke_hit, tke_candidate, jnp.inf), zw[..., 1]), zw[..., 1])
    tke_pblh = jnp.minimum(tke_pblh, theta_pblh + 350.0)
    tke_pblh = jnp.maximum(tke_pblh, jnp.maximum(theta_pblh - 350.0, 10.0))
    wt = 0.5 * jnp.tanh((theta_pblh - 200.0) / 400.0) + 0.5
    return jnp.where(maxqke <= tke_eps, theta_pblh, tke_pblh * (1.0 - wt) + theta_pblh * wt)


def _scale_aware_psig_bl(dx, pblh):
    """WRF ``SCALE_AWARE`` Psig_bl (``module_bl_mynnedmf.F:7487-7512``).

    Honnert-et-al taper that keeps parameterized PBL mixing on coarse grids
    (Psig_bl~1 when dx >> PBLH) and reduces it as the grid begins to resolve the
    boundary-layer eddies. ``dx`` is the grid spacing (m); ``pblh`` per column."""

    pblh_pos = jnp.maximum(pblh, MIN_PBLH)
    dxdh = jnp.maximum(2.5 * dx, 10.0) / jnp.minimum(pblh_pos, 3000.0)
    dxdh2 = dxdh * dxdh
    dxdh23 = dxdh ** 0.667
    psig_bl = (dxdh2 + 0.106 * dxdh23) / (dxdh2 + 0.066 * dxdh23 + 0.071)
    if _MYNN_PSIG_CLAMP:
        # WRF SCALE_AWARE explicitly bounds its diagnosed fraction to [0,1].
        psig_bl = jnp.minimum(jnp.maximum(psig_bl, 0.0), 1.0)
    return psig_bl


def _boulac_length_onz(zw, dz, qtke, theta):
    """WRF ``boulac_length`` (``module_bl_mynnedmf.F:2192-2338``), O(nz) memory.

    DEFAULT-OFF (``GPUWRF_MYNN_BOULAC_ONZ``): proven correct + faster/lighter in
    ISOLATION but BLOCKED by an XLA "Very slow compile" pathology in the full
    operational forecast jit -- see the ``_MYNN_BOULAC_ONZ`` note above and the
    dispatcher :func:`_boulac_length`.

    For each level ``iz`` it integrates the buoyant displacement a parcel with
    TKE ``qtke(iz)`` can travel up (``dlu``) and down (``dld``) before its TKE is
    consumed by potential energy, then returns ``lb1=min(dlu,dld)`` and
    ``lb2=sqrt(dlu*dld)``.  ``beta = gtr`` is the buoyancy coefficient.

    WRF runs two nested data-dependent ``DO WHILE`` loops per source level
    ``iz`` (the inner search over ``izz``).  This is a faithful structural
    transcription: the inner ``izz`` search is a Python-unrolled loop over the
    search axis, with the *source level* carried as a batched ``(..., nz)``
    vector so every column AND every source level advances its own
    ``zup``/``zup_inf``/``zzz``/``found`` accumulators in lock-step.  At search
    position ``izz`` (a scalar level), source ``iz`` is active iff ``iz <= izz``
    (upward) / ``iz >= izz`` (downward); that single conditional reproduces
    WRF's "start the search at ``izz=iz``" semantics.  Only O(B, nz) state is
    live -- the dense ``_boulac_length_dense`` materialises ``(B, nz, nz)`` PE
    matrices.  The per-crossing arithmetic is the verbatim Fortran formula; this
    is an algorithmic/memory change, NOT a numerics change.

    Arrays are last-axis (``..., nz``); ``zw`` is the WRF ``zw(kts:kte)`` subset
    (length nz).  WRF references ``zw(kte+1)`` (the top interface) and
    ``zw(iz+1)``; we reconstruct those from the cumulative layer depths so no
    extra interface array is threaded through.
    """

    # v0.15 optional fp32 island (default OFF): the parcel search is
    # bandwidth-bound; computing it in fp32 halves the transient HBM traffic.
    # Cast inputs in, cast (lb1, lb2) back to caller dtype at the return.
    # Engaged via GPUWRF_MYNN_BOULAC_FP32=1; proven by the frozen
    # field-tolerance gate, not assumed bit-identical.
    _out_dtype = jnp.result_type(zw, dz, qtke, theta)
    work_dtype = _out_dtype
    if _MYNN_BOULAC_FP32 and _out_dtype == jnp.float64:
        work_dtype = jnp.float32
        zw = zw.astype(work_dtype)
        dz = dz.astype(work_dtype)
        qtke = qtke.astype(work_dtype)
        theta = theta.astype(work_dtype)

    beta = jnp.asarray(mynn_constant("GTR", theta.dtype), dtype=work_dtype)
    nz = dz.shape[-1]
    batch_shape = jnp.broadcast_shapes(
        zw.shape[:-1], dz.shape[:-1], qtke.shape[:-1], theta.shape[:-1]
    )
    col_shape = batch_shape + (nz,)
    zw = jnp.broadcast_to(zw, col_shape)
    dz = jnp.broadcast_to(dz, col_shape)
    qtke = jnp.broadcast_to(qtke, col_shape)
    theta = jnp.broadcast_to(theta, col_shape)

    # Full interface heights zwf(kts:kte+1), length nz+1: zwf[k]=sum(dz[:k]).
    zwf = _edge_heights(dz)                 # (..., nz+1); zwf[...,0]=0
    zw_top = zwf[..., -1:]                   # zw(kte+1)
    zw_kp1 = zwf[..., 1:]                     # zw(k+1) for k=0..nz-1, length nz

    i_idx = jnp.arange(nz)
    src_is_top = i_idx == (nz - 1)           # iz==kte: no upward integration
    src_is_bot = i_idx == 0                  # iz==kts: no downward integration

    zero_cols = jnp.zeros(col_shape, dtype=work_dtype)
    false_cols = jnp.zeros(col_shape, dtype=bool)

    # The inner ``izz`` search is a Python-unrolled loop over the search axis,
    # NOT a lax.scan: the loop body is the same per-step accumulator update, but
    # unrolling keeps the working set at O(B, nz) (no dense (B,nz,nz)) while
    # producing a STRAIGHT-LINE elementwise graph that XLA fuses quickly.  A
    # lax.scan here lowers to an XLA ``while`` whose body, nested inside the full
    # operational forecast jit, tripped a "Very slow compile" pathology; the
    # unrolled form has identical numerics (verified by the column oracle) and
    # compiles cleanly.  The accumulators are (..., nz) over the SOURCE level.

    th_jp1 = jnp.concatenate((theta[..., 1:], theta[..., -1:]), axis=-1)  # theta(k+1)
    th_jm1 = jnp.concatenate((theta[..., :1], theta[..., :-1]), axis=-1)  # theta(k-1)
    dz_jm1 = jnp.concatenate((dz[..., :1], dz[..., :-1]), axis=-1)        # dz(k-1)

    def _bcast(arr, izz):
        # broadcast the scalar-level-izz slice (a (...,) leaf) over (..., nz).
        return arr[..., izz][..., None]

    # ---------------- UPWARD search (dlu) ----------------
    # WRF default (no crossing found): dlu(iz)=zw(kte+1)-zw(iz)-dz(iz)*0.5.
    dlu = zw_top - zw - dz * 0.5
    zup, zup_inf, zzz, found = zero_cols, zero_cols, zero_cols, false_cols
    for izz in range(nz - 1):                     # izz = 0 .. nz-2 (upward)
        th_j = _bcast(theta, izz)
        th_jp = _bcast(th_jp1, izz)               # theta(izz+1)
        dzt = _bcast(dz, izz)
        active = (i_idx <= izz) & (~src_is_top)   # source iz<=izz can integrate up
        zup_new = zup + beta * (th_jp + th_j) * dzt * 0.5 - beta * theta * dzt
        zzz_new = zzz + dzt
        cross = active & (~found) & (qtke < zup_new) & (qtke >= zup_inf)
        bbb = jnp.where(jnp.abs(th_jp - th_j) > 0.0, (th_jp - th_j) / dzt, 0.0)
        rad = jnp.maximum(
            (beta * (th_j - theta)) ** 2 + 2.0 * bbb * beta * (qtke - zup_inf), 0.0
        )
        tl_b = (-beta * (th_j - theta) + jnp.sqrt(rad)) / jnp.where(
            bbb != 0.0, bbb * beta, 1.0
        )
        tl_lin = jnp.where(
            th_j != theta,
            (qtke - zup_inf) / (beta * jnp.where(th_j != theta, th_j - theta, 1.0)),
            0.0,
        )
        tl = jnp.where(bbb != 0.0, tl_b, tl_lin)
        dlu = jnp.where(cross, zzz_new - dzt + tl, dlu)
        found = found | cross
        # accumulators only advance on active source levels (WRF's zup/zzz/
        # zup_inf move only while the search runs).
        zup = jnp.where(active, zup_new, zup)
        zzz = jnp.where(active, zzz_new, zzz)
        zup_inf = jnp.where(active, zup_new, zup_inf)

    # ---------------- DOWNWARD search (dld) ----------------
    # WRF default (no crossing found): dld(iz)=zw(iz).
    dld = zw
    zdo, zdo_sup, zzz, found = zero_cols, zero_cols, zero_cols, false_cols
    for izz in range(nz - 1, 0, -1):              # izz = nz-1 .. 1 (downward)
        th_j = _bcast(theta, izz)
        th_jm = _bcast(th_jm1, izz)               # theta(izz-1)
        dzt = _bcast(dz_jm1, izz)                  # dz(izz-1)
        active = (i_idx >= izz) & (~src_is_bot)   # source iz>=izz can integrate down
        zdo_new = zdo + beta * theta * dzt - beta * (th_jm + th_j) * dzt * 0.5
        zzz_new = zzz + dzt
        cross = active & (~found) & (qtke < zdo_new) & (qtke >= zdo_sup)
        bbb = jnp.where(jnp.abs(th_j - th_jm) > 0.0, (th_j - th_jm) / dzt, 0.0)
        rad = jnp.maximum(
            (beta * (th_j - theta)) ** 2 + 2.0 * bbb * beta * (qtke - zdo_sup), 0.0
        )
        tl_b = (beta * (th_j - theta) + jnp.sqrt(rad)) / jnp.where(
            bbb != 0.0, bbb * beta, 1.0
        )
        tl_lin = jnp.where(
            th_j != theta,
            (qtke - zdo_sup) / (beta * jnp.where(th_j != theta, th_j - theta, 1.0)),
            0.0,
        )
        tl = jnp.where(bbb != 0.0, tl_b, tl_lin)
        dld = jnp.where(cross, zzz_new - dzt + tl, dld)
        found = found | cross
        zdo = jnp.where(active, zdo_new, zdo)
        zzz = jnp.where(active, zzz_new, zzz)
        zdo_sup = jnp.where(active, zdo_new, zdo_sup)

    # dld(iz) = min(dld(iz), zw(iz+1)); soft Lmax limit on both.
    dld = jnp.minimum(dld, zw_kp1)
    dlu = jnp.maximum(0.1, dlu / (1.0 + dlu / NL_BOULAC_LMAX))
    dld = jnp.maximum(0.1, dld / (1.0 + dld / NL_BOULAC_LMAX))

    lb1 = jnp.minimum(dlu, dld)
    lb2 = jnp.sqrt(dlu * dld)
    # WRF copies the top level from kte-1.
    lb1 = jnp.concatenate((lb1[..., :-1], lb1[..., -2:-1]), axis=-1)
    lb2 = jnp.concatenate((lb2[..., :-1], lb2[..., -2:-1]), axis=-1)
    if _MYNN_BOULAC_FP32 and _out_dtype == jnp.float64:
        lb1 = lb1.astype(_out_dtype)
        lb2 = lb2.astype(_out_dtype)
    return lb1, lb2


def _boulac_length_dense(zw, dz, qtke, theta):
    """Vectorized WRF ``boulac_length`` (``module_bl_mynnedmf.F:2192-2338``).

    PRODUCTION DEFAULT.  For each level ``iz`` it integrates the buoyant
    displacement a parcel with TKE ``qtke(iz)`` can travel up (``dlu``) and down
    (``dld``) before its TKE is consumed by potential energy, then returns
    ``lb1=min(dlu,dld)`` and ``lb2=sqrt(dlu*dld)``. The Fortran does this with
    two nested data-dependent while loops per ``iz``; here the inner search is
    unrolled into the dense (nz x nz) PE-accumulation matrices and the first
    TKE-crossing is selected with a cumulative-OR mask. ``beta = gtr`` is the
    buoyancy coefficient.

    This O(nz^2)-memory form is the DEFAULT because it compiles in ~80 s in the
    full operational forecast jit; the O(nz) :func:`_boulac_length_onz` is
    correct and lighter in isolation but trips an XLA slow-compile pathology in
    that jit (see the ``_MYNN_BOULAC_ONZ`` note).

    Arrays are last-axis (``..., nz``); ``zw`` is the WRF ``zw(kts:kte)`` subset
    (length nz). WRF references ``zw(kte+1)`` (the top interface) and
    ``zw(iz+1)``; we reconstruct those from the cumulative layer depths so no
    extra interface array is threaded through.
    """

    # v0.15 optional fp32 island (default OFF): the dense (B, nz, nz) parcel
    # search below is bandwidth-bound; computing it in fp32 halves the transient
    # HBM traffic.  Cast inputs in, cast (lb1, lb2) back to caller dtype at the
    # return.  Engaged via GPUWRF_MYNN_BOULAC_FP32=1; proven by the frozen
    # field-tolerance gate, not assumed bit-identical.
    _out_dtype = jnp.result_type(zw, dz, qtke, theta)
    if _MYNN_BOULAC_FP32 and _out_dtype == jnp.float64:
        zw = zw.astype(jnp.float32)
        dz = dz.astype(jnp.float32)
        qtke = qtke.astype(jnp.float32)
        theta = theta.astype(jnp.float32)

    beta = mynn_constant("GTR", _out_dtype)
    nz = dz.shape[-1]
    # Full interface heights zwf(kts:kte+1), length nz+1: zwf[k]=sum(dz[:k]).
    zwf = _edge_heights(dz)                 # (..., nz+1); zwf[...,0]=0
    zw_top = zwf[..., -1:]                   # zw(kte+1)
    zw_kp1 = zwf[..., 1:]                     # zw(k+1) for k=0..nz-1, length nz

    i_idx = jnp.arange(nz)                    # source level iz
    j_idx = jnp.arange(nz)                    # target level izz
    src = i_idx[:, None]                      # (nz_src, 1)
    tgt = j_idx[None, :]                      # (1, nz_tgt)

    theta_i = theta[..., :, None]             # theta(iz) broadcast over izz
    theta_j = theta[..., None, :]             # theta(izz)
    dz_j = dz[..., None, :]                   # dz(izz)
    # theta(izz+1): shift; top level uses theta(nz-1) (only used where j<=nz-2).
    theta_jp1 = jnp.concatenate((theta[..., 1:], theta[..., -1:]), axis=-1)[..., None, :]
    theta_jm1 = jnp.concatenate((theta[..., :1], theta[..., :-1]), axis=-1)[..., None, :]
    dz_jm1 = jnp.concatenate((dz[..., :1], dz[..., :-1]), axis=-1)[..., None, :]

    # ---------------- UPWARD search (dlu) ----------------
    # zup increment at level izz (valid for iz<=izz<=nz-2):
    #   d_zup = beta*(theta(izz+1)+theta(izz))*dz(izz)*0.5 - beta*theta(iz)*dz(izz)
    up_incr = (beta * (theta_jp1 + theta_j) * dz_j * 0.5
               - beta * theta_i * dz_j)
    up_valid = (tgt >= src) & (tgt <= nz - 2)
    up_incr = jnp.where(up_valid, up_incr, 0.0)
    zup = jnp.cumsum(up_incr, axis=-1)        # zup after processing level izz
    zup_inf = jnp.concatenate((jnp.zeros_like(zup[..., :1]), zup[..., :-1]), axis=-1)
    zzz_up = jnp.cumsum(jnp.where(up_valid, dz_j, 0.0), axis=-1)  # depth iz..izz

    qtke_i = qtke[..., :, None]
    bbb_up = jnp.where(jnp.abs(theta_jp1 - theta_j) > 0.0,
                       (theta_jp1 - theta_j) / dz_j, 0.0)
    rad_up = jnp.maximum((beta * (theta_j - theta_i)) ** 2
                         + 2.0 * bbb_up * beta * (qtke_i - zup_inf), 0.0)
    tl_up_b = jnp.where(bbb_up != 0.0,
                        (-beta * (theta_j - theta_i) + jnp.sqrt(rad_up))
                        / jnp.where(bbb_up != 0.0, bbb_up * beta, 1.0),
                        0.0)
    tl_up_lin = jnp.where(theta_j != theta_i,
                          (qtke_i - zup_inf) / (beta * jnp.where(theta_j != theta_i, theta_j - theta_i, 1.0)),
                          0.0)
    tl_up = jnp.where(bbb_up != 0.0, tl_up_b, tl_up_lin)
    dlu_cand = zzz_up - dz_j + tl_up
    # WRF crossing: qtke(iz) < zup .and. qtke(iz) >= zup_inf, scanning izz upward.
    up_cross = up_valid & (qtke_i < zup) & (qtke_i >= zup_inf)
    # First crossing scanning upward = FIRST True.  argmax on the bool mask
    # returns the first maximal (True) index; all-False rows return 0, where
    # up_cross is False, so the selected mask is value-identical to the
    # cumsum(astype(int32)) == 1 rank without materialising the (B, nz, nz)
    # int32 counter grid (bool->int32 convert + cumsum buffer).  Integer/bool
    # machinery only: no fp operand changes (physconv C1).
    up_first = up_cross & (j_idx[None, None, :] == jnp.argmax(up_cross, axis=-1, keepdims=True))
    dlu_default = zw_top[..., None] - zw[..., :, None] - dz[..., :, None] * 0.5
    dlu = jnp.where(jnp.any(up_first, axis=-1, keepdims=True),
                    jnp.sum(jnp.where(up_first, dlu_cand, 0.0), axis=-1, keepdims=True),
                    dlu_default)[..., 0]
    # iz==kte (top) cannot integrate upward -> keeps default (handled by mask).
    dlu = jnp.where(i_idx < nz - 1, dlu, dlu_default[..., 0])

    # ---------------- DOWNWARD search (dld) ----------------
    # at level izz (valid for kts+1<=izz<=iz, scanning izz downward from iz):
    #   d_zdo = beta*theta(iz)*dz(izz-1) - beta*(theta(izz-1)+theta(izz))*dz(izz-1)*0.5
    do_incr = (beta * theta_i * dz_jm1
               - beta * (theta_jm1 + theta_j) * dz_jm1 * 0.5)
    do_valid = (tgt <= src) & (tgt >= 1)
    do_incr = jnp.where(do_valid, do_incr, 0.0)
    # cumulative scanning DOWNWARD (decreasing izz) -> reverse-cumsum from izz=iz.
    zdo = jnp.cumsum(do_incr[..., ::-1], axis=-1)[..., ::-1]
    zdo_sup = jnp.concatenate((zdo[..., 1:], jnp.zeros_like(zdo[..., :1])), axis=-1)
    zzz_do = jnp.cumsum(jnp.where(do_valid, dz_jm1, 0.0)[..., ::-1], axis=-1)[..., ::-1]

    bbb_do = jnp.where(jnp.abs(theta_j - theta_jm1) > 0.0,
                       (theta_j - theta_jm1) / dz_jm1, 0.0)
    rad_do = jnp.maximum((beta * (theta_j - theta_i)) ** 2
                         + 2.0 * bbb_do * beta * (qtke_i - zdo_sup), 0.0)
    tl_do_b = jnp.where(bbb_do != 0.0,
                        (beta * (theta_j - theta_i) + jnp.sqrt(rad_do))
                        / jnp.where(bbb_do != 0.0, bbb_do * beta, 1.0),
                        0.0)
    tl_do_lin = jnp.where(theta_j != theta_i,
                          (qtke_i - zdo_sup) / (beta * jnp.where(theta_j != theta_i, theta_j - theta_i, 1.0)),
                          0.0)
    tl_do = jnp.where(bbb_do != 0.0, tl_do_b, tl_do_lin)
    dld_cand = zzz_do - dz_jm1 + tl_do
    do_cross = do_valid & (qtke_i < zdo) & (qtke_i >= zdo_sup)
    # First crossing scanning DOWNWARD = LAST True in natural order; via the
    # reversed mask argmax (first True scanning downward), natural index
    # nz-1-argmax_rev.  All-False rows: argmax_rev 0 -> index nz-1, but
    # do_cross there is False, so the selected mask is value-identical to the
    # reversed cumsum(astype(int32)) == 1 rank, again without the (B, nz, nz)
    # int32 counter grid (physconv C1).
    do_first = do_cross & (
        j_idx[None, None, :] == (nz - 1 - jnp.argmax(do_cross[..., ::-1], axis=-1, keepdims=True))
    )
    dld_default = zw[..., :, None]
    dld = jnp.where(jnp.any(do_first, axis=-1, keepdims=True),
                    jnp.sum(jnp.where(do_first, dld_cand, 0.0), axis=-1, keepdims=True),
                    dld_default)[..., 0]
    dld = jnp.where(i_idx > 0, dld, dld_default[..., 0])

    # dld(iz) = min(dld(iz), zw(iz+1)); soft Lmax limit on both.
    dld = jnp.minimum(dld, zw_kp1)
    dlu = jnp.maximum(0.1, dlu / (1.0 + dlu / NL_BOULAC_LMAX))
    dld = jnp.maximum(0.1, dld / (1.0 + dld / NL_BOULAC_LMAX))

    lb1 = jnp.minimum(dlu, dld)
    lb2 = jnp.sqrt(dlu * dld)
    # WRF copies the top level from kte-1.
    lb1 = jnp.concatenate((lb1[..., :-1], lb1[..., -2:-1]), axis=-1)
    lb2 = jnp.concatenate((lb2[..., :-1], lb2[..., -2:-1]), axis=-1)
    if _MYNN_BOULAC_FP32 and _out_dtype == jnp.float64:
        lb1 = lb1.astype(_out_dtype)
        lb2 = lb2.astype(_out_dtype)
    return lb1, lb2


def _boulac_length(zw, dz, qtke, theta):
    """Dispatch the BouLac length scale: dense (default) or O(nz) (opt-in).

    Both forms produce the same WRF lengths (oracle: identical to ~machine eps;
    proofs/perf/v015/boulac_nz_oracle.json + boulac_nz_perf_ab.json).  The dense
    form is the DEFAULT: it compiles fast in the full operational forecast jit.
    The O(nz) form (``GPUWRF_MYNN_BOULAC_ONZ=1``) is correct and lighter but is
    BLOCKED on an XLA slow-compile pathology in that jit -- see
    ``_MYNN_BOULAC_ONZ``.
    """

    if (_env_bool("GPUWRF_MYNN_FP32_BOULAC", False)
            or _env_bool("GPUWRF_MYNN_FP32_COLUMNS", False)):
        from gpuwrf.kernels.phys_mynn_boulac import boulac_length_native
        a, b = boulac_length_native(zw, dz, qtke, theta)
        return a.astype(dz.dtype), b.astype(dz.dtype)
    if _MYNN_BOULAC_ONZ:
        return _boulac_length_onz(zw, dz, qtke, theta)
    return _boulac_length_dense(zw, dz, qtke, theta)


def _mym_length_option1(state: MynnPBLColumnState, qke, dtv, fltv, ustar, dx, xland=1.0,
                       *, qkw_mf=None, alp1=None):
    """WRF NONLOCAL master length scale (``bl_mynn_mixlength==1``).

    Faithful transcription of the ``CASE (1)`` branch of WRF
    ``module_bl_mynnedmf.F:mym_length`` (lines 1753-1870). This is the WRF v4.7.1
    default and the option the v0.9.0 oracle run used (namelist.output
    ``BL_MYNN_MIXLENGTH=1``). Current-step updraft volume flux supplies the
    stable-layer mass-flux length enhancement when ``qkw_mf`` is provided.
    Downdrafts remain inactive in the operational configuration.

    The blend differs from option 2 in two load-bearing ways that drove the
    ~0.37x el_pbl / ~0.33x Kh under-mixing when option 2 was used by mistake:

    * the in-PBL master length is ``el = min( sqrt(els^2/(1+els^2/elt^2)),
      elb, elf )`` (buoyancy-limited via ``elb``/``elf``, not the option-2
      ``els^2/(1+els^2/elt^2+els^2/elb_mf^2)`` harmonic form), and
    * the free atmosphere uses the **BouLac** length:
      ``el = el*(1-wt) + alp5*elBLavg*wt`` — so el stays finite (~2 m) aloft
      instead of collapsing toward zero.

    ``els`` uses the same stability-dependent (rmol) surface-layer form as
    option 2, with ``rmol`` recomputed exactly as the MYNN driver does (line 879)
    from ``fltv``/``ust``. ``dx`` feeds the scale-aware ``Psig_bl`` taper.
    """

    pblh = _get_pblh(state, qke, xland)
    rmol = -KARMAN * mynn_constant("GTR", state.theta.dtype) * fltv / jnp.maximum(ustar ** 3, 1.0e-6)
    psig_bl = _scale_aware_psig_bl(dx, pblh)
    return _mym_length_option1_with(
        state, qke, dtv, fltv, ustar, dx, xland, pblh=pblh, psig_bl=psig_bl, rmol=rmol,
        qkw_mf=qkw_mf, **({} if alp1 is None else {"alp1": alp1}),
    )


def _mym_length_option1_with(
    state: MynnPBLColumnState, qke, dtv, fltv, ustar, dx, xland, *, pblh, psig_bl, rmol,
    qkw_mf=None, alp1=None,
):
    """``mym_length`` CASE(1) body with caller-supplied ``zi``/``Psig_bl``/``rmol``.

    WRF passes ``zi`` (PBLH) and ``Psig_bl`` INTO ``mym_length`` rather than
    recomputing them per call; on the regular step they come from the same
    current-qke ``GET_PBLH``/``SCALE_AWARE`` so :func:`_mym_length_option1`
    computing them inline is equivalent. ``mym_initialize`` however calls
    ``mym_length`` inside its 5-pass fixed-point iteration with ``zi``/``Psig_bl``
    FROZEN from the pre-iteration taper-seed qke and with the local
    ``flt=fltv=flq=0`` surface terms, so the cold-start path needs this split
    entry to stay faithful.
    """

    dz = state.dz
    zw = _wrf_zw(dz)
    dzk = _interface_dz(dz)
    nz = dz.shape[-1]
    idx = jnp.arange(nz)

    afk_i = dz[..., 1:] / (dz[..., 1:] + dz[..., :-1])
    abk_i = 1.0 - afk_i
    qkw_i = jnp.sqrt(jnp.maximum(qke[..., 1:] * abk_i + qke[..., :-1] * afk_i, QKEMIN))
    qkw = jnp.concatenate((jnp.sqrt(jnp.maximum(qke[..., :1], QKEMIN)), qkw_i), axis=-1)
    # CASE(1) qtke: max(0.5*qkw^2, 0.005) for k>=1; surface = max(0.5*qke, 0.5*qkemin)
    qtke = jnp.concatenate(
        (jnp.maximum(0.5 * qke[..., :1], 0.5 * QKEMIN),
         jnp.maximum(0.5 * qkw_i * qkw_i, 0.005)),
        axis=-1,
    )
    # thetaw: theta at full-sigma levels (theta(k)*abk + theta(k-1)*afk).
    thetaw_i = state.theta[..., 1:] * abk_i + state.theta[..., :-1] * afk_i
    thetaw = jnp.concatenate((state.theta[..., :1], thetaw_i), axis=-1)

    # hurricane-shear tapers (wt_u1/wt_u2); =1.0/=1.0 below the 20 m/s onset.
    # WRF lines 1758-1759: wt_u2 always scales alp3 (buoyancy enhancement) on
    # land AND water; wt_u1 only tapers el(k) over water (lines 1859-1861).
    ugrid = jnp.sqrt(state.u[..., 0] ** 2 + state.v[..., 0] ** 2)
    over_onset = jnp.minimum(1.0, jnp.maximum(0.0, ugrid - NL_UONSET) / 50.0)
    wt_u1 = 1.0 - 0.2 * over_onset
    wt_u2 = 1.0 - 0.4 * over_onset
    alp3 = NL_ALP3 * wt_u2
    # WRF land/sea branch (xland 1=land, 2=water). is_water = (xland-1.5)>=0.
    xland_col = jnp.broadcast_to(jnp.asarray(xland, dtype=qke.dtype), ugrid.shape)
    is_water = (xland_col - 1.5) >= 0.0

    pblh2 = jnp.maximum(pblh, MIN_PBLH)
    h1 = jnp.minimum(jnp.maximum(0.3 * pblh2, 300.0), MAX_PBLH_TRANSITION)
    h2 = 0.5 * h1

    # elt: qkw-weighted PBL-depth length integral (note alp1=0.23, floor qdz=0.01).
    integrate_mask = (idx >= 1) & (zw <= (pblh2 + h1)[..., None])
    qdz = jnp.minimum(jnp.maximum(qkw - QMIN, 0.01), 30.0) * dzk
    elt_num = 1.0e-5 + jnp.sum(jnp.where(integrate_mask, qdz * zw, 0.0), axis=-1)
    elt_den = 1.0e-5 + jnp.sum(jnp.where(integrate_mask, qdz, 0.0), axis=-1)
    # WRF lines 1801-1805: elt_max is land/water-dependent. Over WATER (the
    # dominant Canary/marine surface) WRF caps the PBL-depth length integral at
    # 350 m (+ a hurricane ugrid>50 m/s enhancement to <=450 m); over LAND at
    # 400 m. The previous land-only 400 m cap left el ~14% too long over water,
    # the dominant clear-sky entrainment-zone exch_h miss.
    elt_max_water = NL_ELT_MAX_WATER + 100.0 * jnp.minimum(
        1.0, jnp.maximum(0.0, ugrid - 50.0) / 25.0
    )
    elt_max = jnp.where(is_water, elt_max_water, NL_ELT_MAX)
    elt = jnp.minimum(jnp.maximum((NL_ALP1 if alp1 is None else alp1) * elt_num / elt_den, NL_ELT_MIN), elt_max)
    vsc = (mynn_constant("GTR", state.theta.dtype) * elt * jnp.maximum(fltv, 0.0)) ** (1.0 / 3.0)

    # BouLac free-atmosphere length (elBLavg = lb2).
    _lb1, elblavg = _boulac_length(zw, dz, qtke, thetaw)

    bv = jnp.sqrt(jnp.maximum(mynn_constant("GTR", state.theta.dtype) * dtv, 0.0))
    bv = jnp.maximum(bv, 0.001)
    stable = dtv > 0.0
    qkw_elb = jnp.maximum(qkw, NL_QKW_ELB_MIN)
    elb_stable = jnp.minimum(
        (NL_ALP2 * qkw_elb / bv) * (1.0 + alp3[..., None] * jnp.sqrt(vsc[..., None] / jnp.maximum(bv * elt[..., None], 1.0e-12))),
        zw,
    )
    elf_stable = qkw_elb / bv  # one*max(qkw,qkw_elb_min)/bv ; elb_mf=0
    if qkw_mf is not None:
        # WRF mym_length CASE(1): stable plume mixing can exceed the local
        # buoyancy limit. The same bounded enhancement also raises BouLac's
        # free-atmosphere length before the existing blend.
        elb_mf = 50.0 * qkw_mf / bv
        elb_mf = elb_mf / (1.0 + elb_mf / 100.0)
        elb_stable = jnp.minimum(jnp.maximum(elb_stable, elb_mf), zw)
        elf_stable = jnp.maximum(elf_stable, elb_mf)
        elblavg = jnp.where(stable, jnp.maximum(elblavg, elb_mf), elblavg)
    # unstable -> elb=elf=1e10 so the min() picks els-based length.
    elb = jnp.where(stable, elb_stable, 1.0e10)
    elf = jnp.where(stable, elf_stable, 1.0e10)

    # surface-layer length els (rmol-dependent, WRF lines 1842-1846).
    zwrmol = zw * rmol[..., None]
    els_stable = KARMAN * zw / (1.0 + NL_CNS * jnp.minimum(zwrmol, ZMAX))
    els_unstable = KARMAN * zw * jnp.maximum(1.0 - NL_ALP4 * zwrmol, 0.0) ** 0.2
    els = jnp.where(rmol[..., None] > 0.0, els_stable, els_unstable)

    wt = 0.5 * jnp.tanh((zw - (pblh2 + h1)[..., None]) / h2[..., None]) + 0.5
    el = jnp.sqrt((els * els) / (1.0 + (els * els) / (elt[..., None] * elt[..., None])))
    el = jnp.minimum(el, elb)
    el = jnp.minimum(el, elf)
    # WRF lines 1859-1861: the wt_u1 hurricane taper on el(k) is applied OVER
    # WATER ONLY. Over land WRF leaves el untouched here. (For U<=20 m/s wt_u1=1
    # so this is a no-op at the validation step, but the branch is now faithful.)
    el = jnp.where(is_water[..., None], el * wt_u1[..., None], el)
    el = el * (1.0 - wt) + NL_ALP5 * elblavg * wt

    # scale-aware Psig_bl taper (WRF lines 2008-2011; ~1 on coarse grids).
    el_les = 0.25 * dzk
    el = el * psig_bl[..., None] + (1.0 - psig_bl[..., None]) * jnp.minimum(el_les, el)

    el = jnp.where(idx == 0, 0.0, el)
    return qkw, el, pblh


def mynn_coldstart_init_columns(
    state: MynnPBLColumnState, ustar, dx, xland, rmol_init=None,
    *, initialize_qke=None, return_moments: bool = False, alp1=None,
    return_cloudpdf_moments: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """WRF MYNN first-call turbulence-state initialization (cold start).

    Faithful transcription of the ``initflag>0 .and. .not.restart`` /
    ``INITIALIZE_QKE=.TRUE.`` path of ``module_bl_mynnedmf.F`` (driver block
    lines 618-747 plus ``mym_initialize`` lines 1281-1430):

    1. driver pre-seed ``qke(k)=5*ust*MAX((ust*700-zw(k))/(MAX(ust,0.01)*700),
       0.01)`` (kts..kte) — used ONLY for the initial ``GET_PBLH``;
    2. ``zi=GET_PBLH(thv, qke_seed)`` and ``Psig_bl=SCALE_AWARE(dx, zi)``, both
       FROZEN through the iteration;
    3. ``mym_level2`` stability functions from the initial profiles (frozen);
    4. pre-iteration ``qke(kts)=1.5*ust^2*(b1*pmz)^(2/3)`` (``pmz=1``), tapered
       above with the same ``MAX(...,0.01)`` form;
    5. ``lmax=5`` fixed-point passes: ``mym_length`` (with the local
       ``flt=fltv=flq=0`` and the WRF-effective ``rmol=0``; see note) ->
       ``pdk=el*qkw*(sm*gm+sh*gh)`` -> level-2 equilibrium
       ``qke(k)=MIN(MAX(b1l*(pdk(k+1)+pdk(k)),qkemin),125)^(2/3)`` for
       kts+1..kte-1 and ``qke(kts)=MAX(ust,0.02)^2*(b1*elv)^(2/3)``;
    6. final ``qke(kts)=0.5*(qke(kts)+qke(kts+1))``; ``qke(kte)=qke(kte-1)``.

    In statically unstable initial layers (``sh*gh>0`` large) the level-2
    equilibrium produces O(0.1-10 m^2/s^2) qke — orders of magnitude above the
    old taper-only seed — which is what lets WRF's step-1 MYNN mix out unstable
    nest-interpolated profiles. ``rmol`` note: WRF's ``mynnedmf`` computes its
    local ``rmol`` only AFTER the init block (line 879), so ``mym_initialize``
    receives the never-assigned local; with gfortran's zeroed first-touch stack
    this is 0.0 (neutral ``els``), verified against the v014 WRF driver hook.

    ``state`` is the MYNN column view ``(..., nz)``; ``ustar``/``xland`` are
    ``(...)`` per-column scalars; ``dx`` is the scalar grid spacing (m).
    ``rmol_init`` overrides the per-column ``rmol`` seen by the iteration's
    ``mym_length`` calls (proof/oracle use only — reproducing an emitted WRF
    stack value); production leaves it ``None`` (0.0).
    Returns ``(qke, pblh)`` by default. ``return_moments=True`` additionally
    returns the final ``el`` and ``qsq``; ``initialize_qke`` selects the WRF
    cycling column branch after the driver's non-restart clear.
    """

    ust = jnp.asarray(ustar, dtype=state.theta.dtype)
    zw = _wrf_zw(state.dz)
    taper = jnp.maximum(
        (ust[..., None] * 700.0 - zw) / (jnp.maximum(ust[..., None], 0.01) * 700.0), 0.01
    )
    qke = 5.0 * ust[..., None] * taper
    if initialize_qke is not None:
        qke = jnp.where(jnp.asarray(initialize_qke, dtype=bool)[..., None], qke, jnp.zeros_like(qke))
    pblh = _get_pblh(state, qke, xland)
    psig_bl = _scale_aware_psig_bl(dx, pblh)
    if return_moments:
        # The driver :675-686 constructs resolved-only thlv before init;
        # snow is explicitly excluded. The ordinary post-condensation level-2
        # path still includes the SGS-cloud/snow buoyancy field.
        _thv, init_thlv = _moist_virtual_potential(state)
        level2 = _mym_level2(state, thlv_override=init_thlv)
    else:
        level2 = _mym_level2(state)
    _dtl, _dqw, dtv, gm, gh, sm, sh = level2
    if return_moments:
        # Driver :713 passes SQV (not SQW) as mym_initialize's qw operand.
        # The ordinary level-2 helper intentionally uses total water. Its
        # buoyancy/stability outputs are unchanged; init QSQ needs vapor dqw.
        sqv = _specific_moisture_components(state)[0]
        vapor_gradient = (sqv[..., 1:] - sqv[..., :-1]) / _interface_dz(state.dz)[..., 1:]
        init_dqw = jnp.concatenate((jnp.zeros_like(sqv[..., :1]), vapor_gradient), axis=-1)

    # mym_initialize preliminary qke (overwrites the driver pre-seed; NO ust
    # floor on the surface value here — WRF uses raw ust^2 at this point).
    qke0 = 1.5 * ust * ust * (B1 * 1.0) ** (2.0 / 3.0)
    qke = jnp.concatenate((qke0[..., None], qke0[..., None] * taper[..., 1:]), axis=-1)
    if initialize_qke is not None:
        qke = jnp.where(jnp.asarray(initialize_qke, dtype=bool)[..., None], qke, jnp.zeros_like(qke))

    fltv0 = jnp.zeros_like(ust)
    rmol0 = jnp.zeros_like(ust) if rmol_init is None else jnp.asarray(rmol_init, dtype=ust.dtype)
    vkz = KARMAN * 0.5 * state.dz[..., 0]
    for _ in range(5):  # WRF lmax = 5
        qkw, el, _pblh_unused = _mym_length_option1_with(
            state, qke, dtv, fltv0, ust, dx, xland,
            pblh=pblh, psig_bl=psig_bl, rmol=rmol0,
            **({} if alp1 is None else {"alp1": alp1}),
        )
        pdk = el * qkw * (sm * gm + sh * gh)
        elv = 0.5 * (el[..., 1] + el[..., 0]) / vkz
        qke_sfc = jnp.maximum(ust, 0.02) ** 2 * (B1 * 1.0 * elv) ** (2.0 / 3.0)
        b1l = B1 * 0.25 * (el[..., 2:] + el[..., 1:-1])
        tmpq = jnp.clip(b1l * (pdk[..., 2:] + pdk[..., 1:-1]), QKEMIN, 125.0)
        qke = jnp.concatenate(
            (qke_sfc[..., None], tmpq ** (2.0 / 3.0), qke[..., -1:]), axis=-1
        )
        if initialize_qke is not None:
            qke = jnp.where(jnp.asarray(initialize_qke, dtype=bool)[..., None], qke, jnp.zeros_like(qke))
        if return_moments:
            # Original mym_initialize:1350-1411. Moisture variance is diagnosed
            # after that pass's QKE update, using the same length/production.
            pdq = el * qkw * sh * (init_dqw ** 2)
            safe_qke = jnp.where(qke[..., 1:-1] > 0, qke[..., 1:-1], jnp.ones_like(qke[..., 1:-1]))
            b2l = jnp.where(qke[..., 1:-1] > 0,
                            B2 * (b1l / B1) / jnp.sqrt(safe_qke), jnp.zeros_like(safe_qke))
            qsq_inner = b2l * (pdq[..., 2:] + pdq[..., 1:-1])
            qsq_top = qsq_inner[..., -1:] if state.theta.shape[-1] > 2 else jnp.zeros_like(ust)[..., None]
            qsq = jnp.concatenate((jnp.zeros_like(ust)[..., None], qsq_inner, qsq_top), axis=-1)
    qke_kts = 0.5 * (qke[..., 0] + qke[..., 1])
    qke = jnp.concatenate((qke_kts[..., None], qke[..., 1:-1], qke[..., -2:-1]), axis=-1)
    if return_moments:
        if return_cloudpdf_moments:
            # mym_initialize:1380-1411, last pass before the boundary QKE copy.
            # TSQ/COV use THL and SQV gradients, exactly like initialized QSQ.
            elq = el * qkw
            profiles = []
            for production in (elq * sh * (_dtl ** 2), elq * sh * _dtl * init_dqw):
                inner = b2l * (production[..., 2:] + production[..., 1:-1])
                profiles.append(jnp.concatenate((_zero_edge_like(inner), inner, inner[..., -1:]), axis=-1))
            return qke, pblh, el, qsq, *profiles, sh
        return qke, pblh, el, qsq
    return qke, pblh


def _mym_length_option2(state: MynnPBLColumnState, qke, dtv, fltv, ustar, dx, xland=1.0):
    """WRF option-2 MYNN master length scale (``bl_mynn_mixlength==2``).

    Faithful transcription of the ``CASE (2)`` branch of WRF
    ``module_bl_mynnedmf.F:mym_length`` (lines 1872-2011), EDMF/cloud terms off
    (``qkw_mf=0`` -> ``alp6*qkw_mf`` drops out of every ``max``/``min``). The
    master length blends three scales:

    * ``els`` - surface-layer length, **stability-dependent via the inverse
      Monin-Obukhov length** ``rmol`` (WRF lines 1990-1994). WRF recomputes
      ``rmol = -karman*gtr*fltv/max(ust**3,1e-6)`` (line 879) inside the driver
      from the same ``fltv``/``ust`` the surface layer hands MYNN, so we do too.
      In an unstable (daytime) PBL ``rmol<0`` and ``els`` is *larger* than the
      neutral ``karman*z`` — the previously-missing enhancement that drove the
      ~0.37x mixing-length / ~0.33x Kh under-mixing.
    * ``elt`` - PBL-depth length from the qke-weighted height integral.
    * ``elb_mf`` - buoyancy-limited length.

    The squared harmonic blend ``el = sqrt(els^2/(1 + els^2/elt^2 +
    els^2/elb_mf^2))`` then transitions to the free-atmosphere ``elf`` via the
    ``wt`` tanh weight, and finally the scale-aware ``Psig_bl`` taper (WRF
    lines 2008-2011, SCALE_AWARE line 7512) limits ``el`` toward ``0.25*dzk`` on
    grids fine enough to resolve the eddies. ``dx`` is the grid spacing (m).
    """

    dz = state.dz
    zw = _wrf_zw(dz)
    dzk = _interface_dz(dz)
    nz = dz.shape[-1]
    idx = jnp.arange(nz)
    afk_i = dz[..., 1:] / (dz[..., 1:] + dz[..., :-1])
    abk_i = 1.0 - afk_i
    qkw_i = jnp.sqrt(jnp.maximum(qke[..., 1:] * abk_i + qke[..., :-1] * afk_i, QKEMIN))
    qkw = jnp.concatenate((jnp.sqrt(jnp.maximum(qke[..., :1], QKEMIN)), qkw_i), axis=-1)
    qtke = jnp.concatenate((jnp.maximum(0.5 * qke[..., :1], 0.5 * QKEMIN), 0.5 * qkw_i * qkw_i), axis=-1)

    pblh = _get_pblh(state, qke, xland)
    pblh2 = jnp.maximum(pblh, MIN_PBLH)
    h1 = jnp.minimum(jnp.maximum(0.3 * pblh2, 300.0), MAX_PBLH_TRANSITION)
    h2 = 0.5 * h1
    pblh_plus_ent = jnp.maximum(pblh + h1, 100.0)

    integrate_mask = (idx >= 1) & (zw <= pblh_plus_ent[..., None])
    qdz = jnp.minimum(jnp.maximum(qkw - QMIN, 0.03), 30.0) * dzk
    elt_num = 1.0e-5 + jnp.sum(jnp.where(integrate_mask, qdz * zw, 0.0), axis=-1)
    elt_den = 1.0e-5 + jnp.sum(jnp.where(integrate_mask, qdz, 0.0), axis=-1)
    elt = jnp.minimum(jnp.maximum(LOCAL_ALP1 * elt_num / elt_den, LOCAL_ELT_MIN), LOCAL_ELT_MAX)
    vsc = (mynn_constant("GTR", state.theta.dtype) * elt * jnp.maximum(fltv, 0.0)) ** (1.0 / 3.0)

    bv = jnp.maximum(jnp.sqrt(jnp.maximum(mynn_constant("GTR", state.theta.dtype) * dtv, 0.0)), 0.001)
    stable = dtv > 0.0
    elb_mf_stable = (LOCAL_ALP2 * qkw / bv) * (1.0 + LOCAL_ALP3 * jnp.sqrt(vsc[..., None] / jnp.maximum(bv * elt[..., None], 1.0e-12)))
    wstar_stable = 1.25 * (mynn_constant("GTR", state.theta.dtype) * pblh[..., None] * jnp.maximum(fltv[..., None], 1.0e-4)) ** (1.0 / 3.0)
    wt = 0.5 * jnp.tanh((zw - (pblh2 + h1)[..., None]) / h2[..., None]) + 0.5
    tau_stable = jnp.minimum(jnp.maximum(CTAU * wstar_stable / GRAV, 30.0), 150.0)
    tau_stable = tau_stable * (1.0 - wt) + 50.0 * wt
    elf_stable = jnp.minimum(tau_stable * jnp.sqrt(jnp.minimum(qtke, 40.0)), zw)

    wstar_unstable = wstar_stable
    tau_unstable = jnp.minimum(jnp.maximum(CTAU * wstar_unstable / GRAV, 50.0), 200.0)
    tau_unstable = tau_unstable * (1.0 - wt) + jnp.maximum(100.0, 0.25 * dzk) * wt
    elb_unstable = jnp.minimum(tau_unstable * jnp.sqrt(jnp.minimum(qtke, 40.0)), zw)
    elf_unstable = elb_unstable

    elb_mf = jnp.maximum(jnp.where(stable, elb_mf_stable, elb_unstable), 0.01)
    elf = jnp.where(stable, elf_stable, elf_unstable)
    elf = elf / (1.0 + elf / LOCAL_ELF_SOFT_MAX)

    # Surface-layer length (WRF lines 1990-1994). rmol is recomputed exactly as
    # the MYNN driver does (line 879) from the surface buoyancy flux + ustar.
    rmol = -KARMAN * mynn_constant("GTR", state.theta.dtype) * fltv / jnp.maximum(ustar ** 3, 1.0e-6)
    zwrmol = zw * rmol[..., None]
    els_stable = KARMAN * zw / (1.0 + LOCAL_CNS * jnp.minimum(zwrmol, ZMAX))
    # unstable: karman*z*(1 - alp4*z*rmol)**0.2 ; rmol<0 -> base>1 -> els grows
    els_unstable = KARMAN * zw * jnp.maximum(1.0 - LOCAL_ALP4 * zwrmol, 0.0) ** 0.2
    els = jnp.where(rmol[..., None] > 0.0, els_stable, els_unstable)

    el = jnp.sqrt((els * els) / (1.0 + (els * els) / (elt[..., None] * elt[..., None]) + (els * els) / (elb_mf * elb_mf)))
    el = el * (1.0 - wt) + elf * wt

    # Scale-aware taper (WRF SCALE_AWARE + lines 2008-2011). Psig_bl~1 on coarse
    # grids; on fine grids it limits el toward the LES sub-grid scale 0.25*dzk.
    psig_bl = _scale_aware_psig_bl(dx, pblh)
    el_les = 0.25 * dzk
    el = el * psig_bl[..., None] + (1.0 - psig_bl[..., None]) * jnp.minimum(el_les, el)

    el = jnp.where(idx == 0, 0.0, el)
    return qkw, el, pblh


def _mynn_length_mf_kwargs(state, mf):
    """Previous-interface EDMF area × velocity from the existing mass flux.

    WRF uses edmf_a(k-1)*edmf_w(k-1). Native DMP already holds the identical
    density-weighted flux as s_aw(k); its interface density recovers the volume
    flux without a new plume solve or a new State diagnostic.
    """
    if not _MYNN_ELB_MF or mf is None:
        return {}
    dz = state.dz
    rhoz = (state.rho[..., :-1] * dz[..., 1:]
            + state.rho[..., 1:] * dz[..., :-1]) / (dz[..., 1:] + dz[..., :-1])
    rhoz_below = jnp.concatenate((state.rho[..., :1], rhoz), axis=-1)
    return {"qkw_mf": mf["s_aw"][..., :-1] / rhoz_below}


def _mym_turbulence(state: MynnPBLColumnState, qke, fltv, ustar, dx, xland=1.0,
                    *, qkw_mf=None, mf_aw=None, tkeprod_up=None, alp1=None):
    """WRF MYNN `mym_turbulence` dry level-2.5 path.

    Uses the WRF-default NONLOCAL mixing length (``bl_mynn_mixlength=1``,
    :func:`_mym_length_option1`) — the option the validation oracle ran. The
    local option-2 form (:func:`_mym_length_option2`) is retained for reference
    but is NOT the operational/validated path. ``xland`` (1=land, 2=water) feeds
    the WRF land/water branch of the mixing length."""

    dtl, dqw, dtv, gm, gh, sm20_raw, sh20_raw = _mym_level2(state)
    qkw, el, pblh = _mym_length_option1(state, qke, dtv, fltv, ustar, dx, xland,
                                      qkw_mf=qkw_mf, **({} if alp1 is None else {"alp1": alp1}))
    dzk = _interface_dz(state.dz)
    elsq = el * el
    q3sq_initial = qkw * qkw
    q2sq = B1 * elsq * (sm20_raw * gm + sh20_raw * gh)
    sh = jnp.maximum(sh20_raw, 1.0e-5)
    sm = sm20_raw

    ri = -gh / jnp.maximum(gm, 1.0e-10)
    a2fac = jnp.where(CKMOD == 1.0, 1.0 / (1.0 + jnp.maximum(ri, 0.0)), 1.0)
    prlim = jnp.where(
        ri >= 1.0,
        7.0 * ri,
        jnp.where((ri >= 0.01) & (ri <= 1.0), 6.873 * ri + 1.0 / (6.873 * ri), 5.0),
    )
    gmel = gm * elsq
    ghel = gh * elsq
    q3sq = jnp.where((elsq > 0.0) & ((q3sq_initial / jnp.maximum(elsq, 1.0e-20)) < -gh), -elsq * gh, q3sq_initial)
    q3sq = jnp.maximum(q3sq, QKEMIN)

    qdiv = jnp.sqrt(jnp.maximum(q3sq / jnp.maximum(q2sq, 1.0e-20), 0.0))
    helfand = (q2sq > 0.0) & (q3sq < q2sq)
    sh_hl = sh * qdiv
    sm_hl = sm * qdiv

    e1_hl = q3sq - mynn_constant("E1C", state.theta.dtype) * ghel * a2fac * qdiv * qdiv
    e2_hl = q3sq - mynn_constant("E2C", state.theta.dtype) * ghel * a2fac * qdiv * qdiv
    e3_hl = e1_hl + mynn_constant("E3C", state.theta.dtype) * ghel * a2fac * a2fac * qdiv * qdiv
    e4_hl = e1_hl - mynn_constant("E4C", state.theta.dtype) * ghel * a2fac * qdiv * qdiv
    eden_hl = jnp.maximum(e2_hl * e4_hl + e3_hl * mynn_constant("E5C", state.theta.dtype) * gmel * qdiv * qdiv, 1.0e-20)
    del e1_hl, e2_hl, e3_hl, e4_hl, eden_hl

    e1 = q3sq - mynn_constant("E1C", state.theta.dtype) * ghel * a2fac
    e2 = q3sq - mynn_constant("E2C", state.theta.dtype) * ghel * a2fac
    e3 = e1 + mynn_constant("E3C", state.theta.dtype) * ghel * a2fac * a2fac
    e4 = e1 - mynn_constant("E4C", state.theta.dtype) * ghel * a2fac
    eden = jnp.maximum(e2 * e4 + e3 * mynn_constant("E5C", state.theta.dtype) * gmel, 1.0e-20)
    sm25 = q3sq * mynn_constant("A1", state.theta.dtype) * (e3 - 3.0 * mynn_constant("C1", state.theta.dtype) * e4) / eden
    sh25 = q3sq * (mynn_constant("A2", state.theta.dtype) * a2fac) * (e2 + 3.0 * mynn_constant("C1", state.theta.dtype) * mynn_constant("E5C", state.theta.dtype) * gmel) / eden
    sm = jnp.where(helfand, sm_hl, sm25)
    sh = jnp.where(helfand, sh_hl, sh25)
    sh = jnp.minimum(jnp.maximum(sh, 0.0), 4.0)
    sm = jnp.minimum(sm, prlim * jnp.maximum(sh, 0.02))
    sm = jnp.maximum(sm, 0.0)

    if _env_bool("GPUWRF_MYNN_SHSM_FLOORS", False):
        previous_cf = jnp.concatenate((state.cldfra_bl[..., :1], state.cldfra_bl[..., :-1]), axis=-1)
        cldavg = 0.5 * (previous_cf + state.cldfra_bl)
        mfmax = jnp.zeros_like(sm) if mf_aw is None else mf_aw
        # WRF mym_turbulence:2817-2822, MF floor followed by cloud floor.
        sm = jnp.maximum(sm, 0.04 * jnp.minimum(10.0 * mfmax, 1.0))
        sh = jnp.maximum(sh, 0.04 * jnp.minimum(10.0 * mfmax, 1.0))
        sm = jnp.maximum(sm, 0.04 * jnp.minimum(cldavg, 1.0))
        sh = jnp.maximum(sh, 0.04 * jnp.minimum(cldavg, 1.0))

    elq = el * qkw
    pdk = elq * (sm * gm + sh * gh)
    if _env_bool("GPUWRF_MYNN_TKEPROD_UP", False) and tkeprod_up is not None:
        pdk = pdk + 0.5 * tkeprod_up
    elh = elq
    if _env_bool("GPUWRF_MYNN_ELH_BUDGET", False):
        # Closure 2.6 retains qdiv only in the Helfand branch; otherwise qdiv=1.
        elh = elq * jnp.where(helfand, qdiv, 1.0)
    pdt = elh * sh * dtl * dtl
    pdq = elh * sh * dqw * dqw
    pdc = elh * sh * dtl * dqw
    if _env_bool("GPUWRF_MYNN_ELH_BUDGET", False):
        pdt = elh * (sh * dtl) * dtl
        pdq = elh * (sh * dqw) * dqw
        pdc = elh * (sh * dtl) * dqw * 0.5 + elh * (sh * dqw) * dtl * 0.5
    tcd = _zero_like(pdk)
    qcd = _zero_like(pdk)
    dfm = jnp.where(dzk > 0.0, elq * sm / dzk, 0.0)
    dfh = jnp.where(dzk > 0.0, elq * sh / dzk, 0.0)
    dfq = dfm
    qshear = elq * sm * gm
    qbuoy = elq * sh * gh
    zeros = _zero_edge_like(state.tke)
    dfm = jnp.concatenate((zeros, dfm[..., 1:]), axis=-1)
    dfh = jnp.concatenate((zeros, dfh[..., 1:]), axis=-1)
    dfq = jnp.concatenate((zeros, dfq[..., 1:]), axis=-1)
    if state.spp_pattern is not None:
        from gpuwrf.physics.stochastic_spp import diffusion
        dfm,dfh = diffusion(dfm,dfh,state.spp_pattern,_wrf_zw(state.dz))
    pdk = jnp.concatenate((zeros, pdk[..., 1:]), axis=-1)
    qshear = jnp.concatenate((zeros, qshear[..., 1:]), axis=-1)
    qbuoy = jnp.concatenate((zeros, qbuoy[..., 1:]), axis=-1)
    return {
        "qkw": qkw,
        "el": el,
        "pblh": pblh,
        "dfm": dfm,
        "dfh": dfh,
        "dfq": dfq,
        "pdk": pdk,
        "pdt": pdt,
        "pdq": pdq,
        "pdc": pdc,
        "tcd": tcd,
        "qcd": qcd,
        "qshear": qshear,
        "qbuoy": qbuoy,
        # Final mym_turbulence sh (incl. floors) for the opt-in cloudpdf=1 sh3d carry; a
        # reference only, so the default trace gains no equation (_cloudpdf_state_updates).
        "sh": sh,
    }


def _mynn_wrf_turbulence_kwargs(state, mf):
    """Transient plume diagnostics feed the WRF closure, never State leaves."""
    result = {}
    if mf is None:
        return result
    if _env_bool("GPUWRF_MYNN_SHSM_FLOORS", False):
        result["mf_aw"] = mf["edmf_a"] * mf["edmf_w"]
    if _env_bool("GPUWRF_MYNN_TKEPROD_UP", False):
        result["tkeprod_up"] = jnp.abs(mf["edmf_w"]) ** 3 * mf["edmf_a"] / (B1 * jnp.maximum(state.el, 0.1))
    return result


def _rho_interfaces(state: MynnPBLColumnState, diffusivity):
    """Builds WRF rho-weighted interface diffusion factors."""

    dz = state.dz
    rho = state.rho
    rhoz_i = (rho[..., 1:] * dz[..., :-1] + rho[..., :-1] * dz[..., 1:]) / (dz[..., :-1] + dz[..., 1:])
    rhoz_i = jnp.maximum(rhoz_i, 1.0e-4)
    rhoz = jnp.concatenate((rho[..., :1], rhoz_i, rhoz_i[..., -1:]), axis=-1)
    diff_ext = jnp.concatenate((diffusivity, diffusivity[..., -1:]), axis=-1)
    return rhoz * diff_ext


def _solve_tridiagonal(a, b, c, d):
    """Uses XLA's tridiagonal primitive for the production vertical solves.

    BP56: REAL solves take the literal WRF ``tridiag2`` Pallas sweep under
    GPUWRF_MYNN_TRIDIAG_REAL=1 (default off)."""

    from gpuwrf.kernels import phys_mynn_tridiag

    if (phys_mynn_tridiag.enabled() and jnp.asarray(d).dtype == jnp.float32
            and jnp.ndim(d) == jnp.ndim(b)):
        return phys_mynn_tridiag.solve_tridiagonal_real(a, b, c, d)
    return solve_tridiagonal(a, b, c, d)


def _wrf_qke_minmax(value):
    """WRF ``qke=max(x,qkemin); qke=min(qke,150)`` post-solve bounds.

    WRF applies Fortran ``MAX``/``MIN`` immediately after the MYNN ``tridiag2``
    solve (``module_bl_mynnedmf.F:3106-3107`` in the local pristine v4 source).
    Under the common Fortran comparison semantics used by WRF builds, a NaN
    solver element compares false and the finite qkemin/upper bound is selected.
    ``jnp.maximum`` propagates NaN, so use IEEE fmax/fmin to match the WRF
    intrinsic behavior while leaving every finite value's bounds unchanged.
    """

    return jnp.fmin(jnp.fmax(value, QKEMIN), 150.0)


def _phim_puhales(zet, *, cphm_unst=None, am_st=None):
    """WRF Puhales-2020 momentum stability function ``phim(zet)`` (default
    ``bl_mynn_stfunc=1``, ``module_bl_mynnedmf.F:7701-7750``).

    Stable (``zet>=0``): Cheng & Brutsaert (2005) form valid to very stable z/L.
    Unstable (``zet<0``): Grachev-et-al-2000 convective blend. ``phim`` returns
    ``phi_m`` (the ``-zet`` subtraction is applied by the caller as ``pmz``)."""

    am_st = 6.1 if am_st is None else am_st
    bm_st = 2.5
    rbm_st = 1.0 / bm_st
    am_unst = 10.0
    # ---- stable branch (zet>=0) ----
    zet_s = jnp.maximum(zet, 0.0)
    d0_s = 1.0 + zet_s ** bm_st
    d1_s = zet_s + d0_s ** rbm_st
    d11_s = 1.0 + d0_s ** (rbm_st - 1.0) * zet_s ** (bm_st - 1.0)
    d2_s = (-am_st / d1_s) * d11_s
    phi_m_st = 1.0 - zet_s * d2_s
    # ---- unstable branch (zet<0) ----
    zet_u = jnp.minimum(zet, -1.0e-12)  # keep strictly negative for the 1/zet terms
    dum0 = (1.0 - (CPHM_UNST if cphm_unst is None else cphm_unst) * zet_u) ** 0.25
    phi_m0 = 1.0 / dum0
    dpsi = (2.0 * jnp.log(0.5 * (1.0 + dum0)) + jnp.log(0.5 * (1.0 + dum0 * dum0))
            - 2.0 * jnp.arctan(dum0) + 1.570796)
    a0 = 1.0 - am_unst * zet_u
    y = a0 ** 0.333333
    dydz = -0.33333 * am_unst * a0 ** (-0.6666667)
    f = 0.33333 * (y * y + y + 1.0)
    dfdz = 0.3333 * dydz * (2.0 * y + 1.0)
    g = 0.57735 * (2.0 * y + 1.0)
    dgdz = 1.1547 * dydz
    psic = 1.5 * jnp.log(f) - 1.73205 * jnp.arctan(g) + 1.813799364
    dpsic = (1.5 / f) * dfdz - 1.73205 * dgdz / (1.0 + g * g)
    z2 = zet_u * zet_u
    denon = 1.0 / (1.0 + z2)
    ddenon = 2.0 * zet_u
    term1 = ((1.0 - phi_m0) / zet_u + ddenon * psic + z2 * dpsic) * denon
    term2 = -ddenon * (dpsi + z2 * psic) * denon * denon
    phi_m_unst = 1.0 - zet_u * (term1 + term2)
    return jnp.where(zet >= 0.0, phi_m_st, phi_m_unst)


def _pmz_surface(fltv, ustar, dz0, *, cphm_unst=None, am_st=None):
    """WRF surface non-dimensional shear ``pmz`` for the TKE surface production
    (``module_bl_mynnedmf.F:879-897``, ``bl_mynn_stfunc=1`` default).

    ``rmol = -karman*gtr*fltv/max(ust**3,1e-6)`` (line 879); ``zet=0.5*dz1*rmol``
    clamped to [-20,20]; ``pmz = phim(zet) - zet``. In stable surface layers
    (``fltv<0`` -> ``zet>0``) ``pmz>1`` enhances the surface TKE source — the
    factor the previous kernel dropped (it assumed ``pmz=1``), which collapsed the
    surface qke over the stable nighttime/evening land columns."""

    rmol = -KARMAN * mynn_constant("GTR", jnp.result_type(fltv, ustar, dz0)) * fltv / jnp.maximum(ustar ** 3, 1.0e-6)
    zet = jnp.clip(0.5 * dz0 * rmol, -20.0, 20.0)
    return _phim_puhales(zet, **{name: value for name, value in
        (("cphm_unst", cphm_unst), ("am_st", am_st)) if value is not None}) - zet


def _mym_predict_mf_kwargs(mf):
    """WRF applies plume diffusion floors even with edmf_tke=0."""
    if _env_bool("GPUWRF_MYNN_PREDICT_SAW_FLOOR", False) and mf is not None:
        return {"s_aw": mf["s_aw"]}
    return {}


def _apply_predict_saw_floor(kdz, s_aw):
    """Original mym_predict kts+1:kte-1 faces; keep both top faces unchanged."""
    interior = jnp.maximum(jnp.maximum(kdz[..., 1:-2], 0.5 * s_aw[..., 1:-2]),
                           -0.5 * (s_aw[..., 1:-2] - s_aw[..., 2:-1]))
    return jnp.concatenate((kdz[..., :1], interior, kdz[..., -2:]), axis=-1)


def _mym_predict_qke(state: MynnPBLColumnState, qke, turb, dt, ustar, flux, *, s_aw=None, sqfac=None, cphm_unst=None, am_st=None):
    """WRF `mym_predict` dry level-2.5 qke equation."""

    dz = state.dz
    rho = state.rho
    dtz = dt / dz
    rhoinv = 1.0 / jnp.maximum(rho, 1.0e-4)
    qkw_mass = jnp.sqrt(jnp.maximum(qke, 0.0))
    df3q = (SQFAC if sqfac is None else sqfac) * turb["dfq"]
    kqdz = _rho_interfaces(state, df3q)
    if _env_bool("GPUWRF_MYNN_PREDICT_SAW_FLOOR", False) and s_aw is not None:
        kqdz = _apply_predict_saw_floor(kqdz, s_aw)
    vkz = KARMAN * 0.5 * dz[..., 0]
    # WRF line 3072: pdk1 = 2*ust**3*pmz/vkz. pmz is the surface non-dimensional
    # shear from the (Puhales-2020) stability function; pmz>1 in stable layers.
    pmz = _pmz_surface(flux.fltv, ustar, dz[..., 0], **{name: value for name, value in
        (("cphm_unst", cphm_unst), ("am_st", am_st)) if value is not None})
    pdk1 = 2.0 * ustar * ustar * ustar * pmz / jnp.maximum(vkz, 1.0e-6)
    pdk = jnp.concatenate(((pdk1 - turb["pdk"][..., 1])[..., None], turb["pdk"][..., 1:]), axis=-1)

    el_pair = 0.5 * (turb["el"][..., 1:] + turb["el"][..., :-1])
    b1l = jnp.maximum(B1 * el_pair, 1.0e-6)
    bp_i = 2.0 * qkw_mass[..., :-1] / b1l
    rp_i = pdk[..., 1:] + pdk[..., :-1]
    lower = -dtz[..., :-1] * kqdz[..., :-2] * rhoinv[..., :-1]
    diag = 1.0 + dtz[..., :-1] * (kqdz[..., :-2] + kqdz[..., 1:-1]) * rhoinv[..., :-1] + bp_i * dt
    upper = -dtz[..., :-1] * kqdz[..., 1:-1] * rhoinv[..., :-1]
    rhs = rp_i * dt + qke[..., :-1]

    a = jnp.concatenate((lower, _zero_edge_like(qke)), axis=-1)
    b = jnp.concatenate((diag, jnp.ones_like(qke[..., -1:])), axis=-1)
    c = jnp.concatenate((upper, _zero_edge_like(qke)), axis=-1)
    d = jnp.concatenate((rhs, qke[..., -1:]), axis=-1)
    qke_new = _wrf_qke_minmax(_solve_tridiagonal(a, b, c, d))

    tke_up = 0.5 * qke_new
    qwt_bottom = (kqdz[..., 1] * (tke_up[..., 1] - tke_up[..., 0]) - kqdz[..., 0] * tke_up[..., 0]) / dz[..., 0]
    qwt_mid = (
        kqdz[..., 2:-1] * (tke_up[..., 2:] - tke_up[..., 1:-1])
        - kqdz[..., 1:-2] * (tke_up[..., 1:-1] - tke_up[..., :-2])
    ) / dz[..., 1:-1]
    qwt_top = (-kqdz[..., -2] * (tke_up[..., -1] - tke_up[..., -2])) / dz[..., -1]
    qwt = jnp.concatenate((qwt_bottom[..., None], qwt_mid, qwt_top[..., None]), axis=-1)
    bp = jnp.concatenate((bp_i, _zero_edge_like(qke)), axis=-1)
    qdiss = bp * tke_up
    return qke_new, qwt, qdiss, pdk


def _mym_predict_qsq(state: MynnPBLColumnState, qsq, turb, dt, s_aw=None):
    """WRF ``mym_predict`` closure-2.6 prognostic total-water variance ``qsq``.

    Transcribes module_bl_mynnedmf.F mym_predict ``IF (closure > 2.5)``
    (lines ~3185-3220 of the subroutine): implicit vertical diffusion with
    ``kmdz = rhoz*dfq`` (incl. the JOE conservation/MF stability floors when the
    EDMF ``s_aw`` is active), production ``rp = pdq(k+1)+pdq(k)`` with the WRF
    surface row ``pdq(kts)=pdq(kts+1)``, dissipation ``bp = 2*qkw/(b2*0.5*
    (el(k+1)+el(k)))``, zero-gradient top (``a(kte)=-1``), and the post-solve
    ``qsq = MAX(x, 1e-17)`` floor.  ``qsq`` feeds the mym_condensation CASE(2)
    sigma at the NEXT step (WRF call order: condensation before predict).
    """

    dz = state.dz
    dtz = dt / dz
    rhoinv = 1.0 / jnp.maximum(state.rho, 1.0e-4)
    qkw_mass = jnp.sqrt(jnp.maximum(2.0 * state.tke, 0.0))
    kmdz = _rho_interfaces(state, turb["dfq"])
    if s_aw is not None:
        kmdz = (_apply_predict_saw_floor(kmdz, s_aw)
                if _env_bool("GPUWRF_MYNN_PREDICT_SAW_FLOOR", False)
                else _apply_s_aw_stability_floor(kmdz, s_aw))

    # WRF pdq(kts) = pdq(kts+1) before rp (mym_predict lines 151-153).
    pdq = turb["pdq"]
    pdq = jnp.concatenate((pdq[..., 1:2], pdq[..., 1:]), axis=-1)

    el_pair = 0.5 * (turb["el"][..., 1:] + turb["el"][..., :-1])
    b2l = jnp.maximum(B2 * el_pair, 1.0e-6)
    bp_i = 2.0 * qkw_mass[..., :-1] / b2l
    rp_i = pdq[..., 1:] + pdq[..., :-1]
    lower = -dtz[..., :-1] * kmdz[..., :-2] * rhoinv[..., :-1]
    diag = 1.0 + dtz[..., :-1] * (kmdz[..., :-2] + kmdz[..., 1:-1]) * rhoinv[..., :-1] + bp_i * dt
    upper = -dtz[..., :-1] * kmdz[..., 1:-1] * rhoinv[..., :-1]
    rhs = rp_i * dt + qsq[..., :-1]

    # zero-gradient top row: a(kte)=-1, b=1, c=0, d=0 -> x(kte)=x(kte-1)
    a = jnp.concatenate((lower, -jnp.ones_like(qsq[..., -1:])), axis=-1)
    b = jnp.concatenate((diag, jnp.ones_like(qsq[..., -1:])), axis=-1)
    c = jnp.concatenate((upper, _zero_edge_like(qsq)), axis=-1)
    d = jnp.concatenate((rhs, _zero_edge_like(qsq)), axis=-1)
    return jnp.maximum(_solve_tridiagonal(a, b, c, d), 1.0e-17)


def _apply_s_aw_stability_floor(kdz, s_aw):
    """WRF MYNN-EDMF stability floor on interface K*dz arrays."""

    if (_env_bool("GPUWRF_MYNN_SOURCE_PARITY2", False)
            and jnp.result_type(kdz) == jnp.float32):
        interior = jnp.maximum(jnp.maximum(kdz[..., 1:-2], 0.5 * s_aw[..., 1:-2]),
                               -0.5 * (s_aw[..., 1:-2] - s_aw[..., 2:-1]))
        return jnp.concatenate((kdz[..., :1], interior, kdz[..., -2:]), axis=-1)
    kdz_int = jnp.maximum(
        jnp.maximum(kdz[..., 1:-1], 0.5 * s_aw[..., 1:-1]),
        -0.5 * (s_aw[..., 1:-1] - s_aw[..., 2:]),
    )
    return jnp.concatenate((kdz[..., :1], kdz_int, kdz[..., -1:]), axis=-1)


def _diffusion_solve_with_surface(x, diffusivity, state, dt, bottom_rhs, bottom_drag=0.0,
                                  s_aw_floor=None, column_rhs=None):
    """WRF `mynn_tendencies` tridiagonal coefficients for one dry scalar."""

    dz = state.dz
    dtz = dt / dz
    rhoinv = 1.0 / jnp.maximum(state.rho, 1.0e-4)
    kdz = _rho_interfaces(state, diffusivity)
    if s_aw_floor is not None:
        kdz = _apply_s_aw_stability_floor(kdz, s_aw_floor)
    bottom_drag = jnp.zeros_like(bottom_rhs) + bottom_drag
    lower0 = -dtz[..., :1] * kdz[..., :1] * rhoinv[..., :1]
    diag0 = 1.0 + dtz[..., :1] * (kdz[..., 1:2] + kdz[..., :1] + bottom_drag[..., None]) * rhoinv[..., :1]
    upper0 = -dtz[..., :1] * kdz[..., 1:2] * rhoinv[..., :1]
    rhs0 = x[..., :1] + bottom_rhs[..., None]

    lower_i = -dtz[..., 1:-1] * kdz[..., 1:-2] * rhoinv[..., 1:-1]
    diag_i = 1.0 + dtz[..., 1:-1] * (kdz[..., 1:-2] + kdz[..., 2:-1]) * rhoinv[..., 1:-1]
    upper_i = -dtz[..., 1:-1] * kdz[..., 2:-1] * rhoinv[..., 1:-1]
    rhs_i = x[..., 1:-1]
    if column_rhs is not None:
        rhs0 = rhs0 + column_rhs[..., :1]
        rhs_i = rhs_i + column_rhs[..., 1:-1]

    a = jnp.concatenate((lower0, lower_i, _zero_edge_like(x)), axis=-1)
    b = jnp.concatenate((diag0, diag_i, jnp.ones_like(x[..., -1:])), axis=-1)
    c = jnp.concatenate((upper0, upper_i, _zero_edge_like(x)), axis=-1)
    d = jnp.concatenate((rhs0, rhs_i, x[..., -1:]), axis=-1)
    return _solve_tridiagonal(a, b, c, d)


def _diffusion_solve_with_mf(x, diffusivity, state, dt, bottom_rhs, s_aw, s_awx,
                             bottom_drag=0.0, column_rhs=None):
    """WRF `mynn_tendencies` scalar solve WITH the MYNN-EDMF mass-flux terms.

    Faithful to the qv/thl blocks of WRF ``module_bl_mynnedmf.F:4316-4382`` for the
    operational config (no downdraft -> sd_*=0; env_subs=.false. -> sub_*=det_*=0;
    bl_mynn_mixqt=0 -> mix qv separately). The mass-flux additions to the implicit
    tridiagonal (s_aw on the diagonal/off-diagonals) and the explicit
    flux-divergence source (s_awx) are added to the pure-ED coefficients.

    ``s_aw`` and ``s_awx`` are interface-staggered (length nz+1), index k+1.
    They equal the WRF ``s_aw1``/``s_awphi1`` arrays already scaled by Psig_w and
    the flux limiter (see :func:`mynn_edmf.dmp_mf_columns`).
    """
    dz = state.dz
    dtz = dt / dz
    rhoinv = 1.0 / jnp.maximum(state.rho, 1.0e-4)
    kdz = _rho_interfaces(state, diffusivity)  # length nz+1 (khdz on interfaces)

    # WRF stability floor on khdz from the mass flux (lines 3990-3997), sd_aw=0:
    #   khdz(k) = max(khdz(k), 0.5*s_aw(k)); max(khdz(k), -0.5*(s_aw(k)-s_aw(k+1)))
    # for k=kts+1..kte-1. kdz here is indexed as interface k (0..nz). s_aw index k.
    kdz = _apply_s_aw_stability_floor(kdz, s_aw)

    bottom_drag = jnp.zeros_like(bottom_rhs) + bottom_drag

    # ---- k = kts (0-based 0) : WRF lines 4326-4336 (sd/sub/det = 0) ----
    half_dtz0 = 0.5 * dtz[..., :1] * rhoinv[..., :1]
    lower0 = -dtz[..., :1] * kdz[..., :1] * rhoinv[..., :1]
    diag0 = (1.0 + dtz[..., :1] * (kdz[..., 1:2] + kdz[..., :1] + bottom_drag[..., None]) * rhoinv[..., :1]
             - half_dtz0 * s_aw[..., 1:2])
    upper0 = (-dtz[..., :1] * kdz[..., 1:2] * rhoinv[..., :1]
              - half_dtz0 * s_aw[..., 1:2])
    rhs0 = (x[..., :1] + bottom_rhs[..., None]
            - dtz[..., :1] * rhoinv[..., :1] * s_awx[..., 1:2])

    # ---- interior k = kts+1..kte-1 : WRF lines 4338-4352 ----
    dtzi = dtz[..., 1:-1]
    rhoinvi = rhoinv[..., 1:-1]
    half_i = 0.5 * dtzi * rhoinvi
    s_aw_k = s_aw[..., 1:-2]      # s_aw(k)   for interior k -> interface k
    s_aw_kp1 = s_aw[..., 2:-1]    # s_aw(k+1)
    s_awx_k = s_awx[..., 1:-2]
    s_awx_kp1 = s_awx[..., 2:-1]
    lower_i = (-dtzi * kdz[..., 1:-2] * rhoinvi + half_i * s_aw_k)
    diag_i = (1.0 + dtzi * (kdz[..., 1:-2] + kdz[..., 2:-1]) * rhoinvi
              + half_i * (s_aw_k - s_aw_kp1))
    upper_i = (-dtzi * kdz[..., 2:-1] * rhoinvi - half_i * s_aw_kp1)
    rhs_i = x[..., 1:-1] + dtzi * rhoinvi * (s_awx_k - s_awx_kp1)
    if column_rhs is not None:
        rhs0 = rhs0 + column_rhs[..., :1]
        rhs_i = rhs_i + column_rhs[..., 1:-1]

    a = jnp.concatenate((lower0, lower_i, _zero_edge_like(x)), axis=-1)
    b = jnp.concatenate((diag0, diag_i, jnp.ones_like(x[..., -1:])), axis=-1)
    c = jnp.concatenate((upper0, upper_i, _zero_edge_like(x)), axis=-1)
    d = jnp.concatenate((rhs0, rhs_i, x[..., -1:]), axis=-1)
    return _solve_tridiagonal(a, b, c, d)


def _apply_mean_tendencies_legacy(state: MynnPBLColumnState, turb, dt, flux, wind, rhosfc,
                           mf=None, diss_heat=None):
    """Applies WRF-style U/V/theta/qv implicit tendency solves.

    When ``mf`` (the MYNN-EDMF solver arrays from :func:`mynn_edmf.dmp_mf_columns`)
    is provided, U/V, theta(thl), and qv include the mass-flux nonlocal transport
    (``s_aw`` plus ``s_awu``/``s_awv``/``s_awthl``/``s_awqv``). WRF also applies
    the ``s_aw`` stability floor to ``kmdz``/``khdz`` before the implicit solves.
    """

    rhoinv0 = 1.0 / jnp.maximum(state.rho[..., 0], 1.0e-4)
    dtz0 = dt / state.dz[..., 0]
    bottom_drag = rhosfc * flux.ustar * flux.ustar / wind
    theta_rhs = dtz0 * rhosfc * flux.theta_flux * rhoinv0
    qv_flux = jnp.maximum(flux.qv_flux, jnp.minimum(0.9 * state.qv[..., 0] - 1.0e-8, 0.0) / jnp.maximum(dtz0, 1.0e-12))
    qv_rhs = dtz0 * rhosfc * qv_flux * rhoinv0
    thl0 = _liquid_potential_temperature(state)
    # WRF adds dissipative heating after the surface/MF flux terms, directly
    # to the THL RHS (no Exner factor), before its implicit solve.
    heat_rhs = {} if diss_heat is None else {"column_rhs": dt * diss_heat}
    exner = _column_exner(state)
    _sqv, sqc, sqi, _sqw = _specific_moisture_components(state)
    if mf is None:
        u = _diffusion_solve_with_surface(
            state.u, turb["dfm"], state, dt, jnp.zeros_like(wind), bottom_drag)
        v = _diffusion_solve_with_surface(
            state.v, turb["dfm"], state, dt, jnp.zeros_like(wind), bottom_drag)
        thl = _diffusion_solve_with_surface(thl0, turb["dfh"], state, dt, theta_rhs, **heat_rhs)
        qv = _diffusion_solve_with_surface(state.qv, turb["dfh"], state, dt, qv_rhs)
    else:
        zero_wind_rhs = jnp.zeros_like(wind)
        u = _diffusion_solve_with_mf(
            state.u, turb["dfm"], state, dt, zero_wind_rhs,
            mf["s_aw"], mf["s_awu"], bottom_drag=bottom_drag)
        v = _diffusion_solve_with_mf(
            state.v, turb["dfm"], state, dt, zero_wind_rhs,
            mf["s_aw"], mf["s_awv"], bottom_drag=bottom_drag)
        # WRF solves liquid-water potential temperature (thl) with s_awthl, then
        # converts back to theta after the moisture/cloud solve. This port keeps
        # qc/qi read-only under the frozen B2 write contract, so the conversion
        # uses the input condensate specific contents.
        thl = _diffusion_solve_with_mf(
            thl0, turb["dfh"], state, dt, theta_rhs,
            mf["s_aw"], mf["s_awthl"], **heat_rhs)
        qv = _diffusion_solve_with_mf(
            state.qv, turb["dfh"], state, dt, qv_rhs,
            mf["s_aw"], mf["s_awqv"])
    theta = thl + XLVCP_MYNN / exner * sqc + XLSCP_MYNN / exner * sqi
    return u, v, theta, jnp.maximum(qv, 0.0)



def _apply_mean_tendencies_with_clouds(state, turb, dt, flux, wind, rhosfc, mf=None, diss_heat=None):
    from gpuwrf.kernels.phys_mynn_cloudmix import cloudmix_enabled
    if cloudmix_enabled():
        from gpuwrf.kernels.phys_mynn_cloudmix import apply_mean_cloudmix
        return apply_mean_cloudmix(state, turb, dt, flux, wind, rhosfc, mf, diss_heat=diss_heat)
    u, v, theta, qv = _apply_mean_tendencies_legacy(state, turb, dt, flux, wind, rhosfc, mf, diss_heat=diss_heat)
    result = (u, v, theta, qv, state.qc, state.qi)
    result = result if state.ni is None else result + (state.ni,)
    # bl_mynn_cloudmix=0: WRF keeps qnc2=qnc etc. (no number mixing).
    return result if not state.passive else result + (state.passive,)


def _apply_mean_tendencies(state, turb, dt, flux, wind, rhosfc, mf=None, diss_heat=None):
    return _apply_mean_tendencies_with_clouds(state, turb, dt, flux, wind, rhosfc, mf, diss_heat=diss_heat)[:4]


def _edmf_arrays_from_state(state, flux, fltv, pblh, dt, dx, *, qc_bl=None, cldfra_bl=None):
    """Build the MYNN-EDMF mass-flux solver arrays from the column state.

    Calls the WRF-faithful :func:`mynn_edmf.dmp_mf_columns` (verified against the
    pristine WRF ``DMP_mf`` to <0.5% rel error, see ``proofs/mynn_edmf``). The
    standalone MYNN column can carry ``qv``/``qc``/``qi``/``theta``; the liquid
    potential temperature and total water arrays passed here mirror WRF's
    moisture-aware MYNN path. The surface flux struct supplies the kinematic
    fluxes WRF's main MYNN derives as
    ``flqv=qfx/rho`` (=qv_flux), ``flt=hfx/(rho*cpm)`` (=theta_flux), ``flq=flqv``.

    WRF computes ``th_sfc = ts/ex1(kts)`` in the MYNN driver and passes that
    potential temperature as DMP_mf's misleadingly named ``ts`` argument.  The
    operational surface contract supplies real ``State.t_skin``; standalone
    analytic fixtures retain the ``ts<=0`` fallback implemented by callers that
    do not provide a skin temperature. ``dx`` is the grid spacing (m).
    """
    from gpuwrf.physics import mynn_edmf as _edmf

    sqv, sqc, sqi, sqw = _specific_moisture_components(state)
    theta = state.theta
    thl = _liquid_potential_temperature(state)
    thv = theta * (1.0 + mynn_constant("P608", state.theta.dtype) * sqv)
    exner = (state.p / 100000.0) ** (287.0 / (3.5 * 287.0)) if state.exner is None else state.exner

    # kinematic surface fluxes (already in flux struct)
    flqv = flux.qv_flux
    flq = flqv
    flt = flux.theta_flux
    ts = jnp.asarray(flux.t_skin, dtype=fltv.dtype)
    ts = jnp.broadcast_to(ts, fltv.shape) / exner[..., 0]

    zw = jnp.concatenate(
        (_zero_edge_like(state.dz), jnp.cumsum(state.dz, axis=-1)), axis=-1
    )
    xland = jnp.broadcast_to(
        jnp.asarray(flux.xland, dtype=state.theta.dtype), fltv.shape
    )

    return _edmf.dmp_mf_columns(
        sqw, sqv, sqc, state.u, state.v, state.w, theta, thl, thv, state.theta * 0.0,
        2.0 * state.tke, state.p, exner, state.rho, state.dz, zw,
        ust=flux.ustar, flt=flt, fltv=fltv, flq=flq, flqv=flqv,
        pblh=pblh, ts=ts, dx=dx, xland=xland, dt=dt,
        psig_shcu=_edmf_scale_aware_psig(dx, pblh),
        **_edmf_cloud_base_kwargs(state, pblh, qc_bl, cldfra_bl),
        **_ni_plume_kwargs(state),
        **({} if state.spp_pattern is None else {"spp_pattern":state.spp_pattern}),
    )


def _retrieve_exchange_coeffs(state: MynnPBLColumnState, turb):
    """WRF `retrieve_exchange_coeffs`: converts `dfm/dfh` back to K units."""

    dzk = _interface_dz(state.dz)
    km = turb["dfm"] * dzk
    kh = turb["dfh"] * dzk
    km = jnp.concatenate((_zero_edge_like(km), km[..., 1:]), axis=-1)
    kh = jnp.concatenate((_zero_edge_like(kh), kh[..., 1:]), axis=-1)
    return km, kh


def _check_cloudpdf(state: MynnPBLColumnState, cloudpdf: int) -> None:
    """Static bl_mynn_cloudpdf contract: options and the carried previous-step inputs."""

    if cloudpdf not in CLOUDPDF_OPTIONS:
        raise ValueError(f"bl_mynn_cloudpdf={cloudpdf!r} unsupported; WRF options {sorted(CLOUDPDF_OPTIONS)}")
    if cloudpdf != 2 and not _MYNN_SGS_CLOUD:
        raise ValueError("bl_mynn_cloudpdf != 2 requires the MYNN SGS-cloud chain (GPUWRF_MYNN_SGS_CLOUD)")
    if cloudpdf == 0 and (state.tsq is None or state.cov is None):
        raise ValueError("bl_mynn_cloudpdf=0 needs the previous-step tsq/cov columns")
    if cloudpdf in (1, -1) and state.sh3d is None:
        raise ValueError("bl_mynn_cloudpdf=1/-1 needs the previous-step sh3d column")


def _mym_condensation_option(state: MynnPBLColumnState, cloudpdf: int, *, exner, sqw, sqc, sqi, pblh):
    """WRF mym_condensation for the opt-in bl_mynn_cloudpdf in {-2, -1, 0, 1}.

    The Registry default 2 stays on the callers' original CASE(2) call.  -2
    evaluates CASE(2) and then zeroes the SGS cloud (:3807-3814).
    """

    if cloudpdf == -2:
        qc_bl, _qi_bl, _cf = mym_condensation_cloudpdf2(
            theta=state.theta, p=state.p, exner=exner, dz=state.dz, qw=sqw, qc=sqc, qi=sqi,
            qs=_specific_snow_content(state), qsq=state.qsq, pblh=pblh,
            **({} if state.spp_pattern is None else {"spp_pattern": state.spp_pattern}),
        )
        zeros = jnp.zeros_like(qc_bl)
        return zeros, zeros, zeros
    return mym_condensation_cloudpdf01(
        cloudpdf, theta=state.theta, p=state.p, exner=exner, dz=state.dz,
        thl=_liquid_potential_temperature(state), qw=sqw,
        tsq=state.tsq, qsq=state.qsq, cov=state.cov, el=state.el, sh=state.sh3d,
    )


def _mym_predict_tsq_cov(state: MynnPBLColumnState, turb):
    """WRF mym_predict level-2 diagnostic TSQ/COV for closure < 3 (:3324-3337).

    ``qkw`` is the predict-entry sqrt(qke) (:3046), ``el`` the mym_turbulence
    length, and ``pdt/pdc(kts) = pdt/pdc(kts+1)`` (:3079-3081); tsq/cov(kte)
    copy kte-1.  Consumed only by the next step's cloudpdf=0 condensation.
    """

    qkw = jnp.sqrt(jnp.maximum(2.0 * state.tke, 0.0))[..., :-1]
    el = turb["el"]
    b2l = jnp.where(qkw <= 0.0, 0.0,
                    B2 * 0.25 * (el[..., 1:] + el[..., :-1]) / jnp.where(qkw <= 0.0, 1.0, qkw))
    out = []
    for name in ("pdt", "pdc"):
        prod = turb[name]
        prod = jnp.concatenate((prod[..., 1:2], prod[..., 1:]), axis=-1)
        inner = b2l * (prod[..., 1:] + prod[..., :-1])
        out.append(jnp.concatenate((inner, inner[..., -1:]), axis=-1))
    return tuple(out)


def _cloudpdf_state_updates(state: MynnPBLColumnState, turb, cloudpdf: int) -> dict:
    """Previous-step MYNN state the next call's opt-in condensation reads."""

    if cloudpdf == 0:
        tsq, cov = _mym_predict_tsq_cov(state, turb)
        return {"tsq": tsq.astype(state.tsq.dtype), "cov": cov.astype(state.cov.dtype)}
    if cloudpdf in (1, -1):
        # WRF sh1 -> sh3d after mym_turbulence; sh(kts)=0 from mym_level2 (:1517)
        # because the closure loop starts at kts+1.
        sh3d = jnp.concatenate((_zero_edge_like(state.tke), turb["sh"][..., 1:]), axis=-1)
        return {"sh3d": sh3d.astype(state.sh3d.dtype)}
    return {}


def _step_mynn_pbl_impl_with_pblh(state: MynnPBLColumnState, dt: float, debug: bool,
                                  surface=None, edmf: bool = False, dx: float = 1000.0,
                                  cloudpdf: int = 2, sqfac=None):
    """Unjitted implementation; returns the advanced state and the MYNN PBLH.

    ``edmf`` activates the MYNN-EDMF mass-flux nonlocal scalar transport (the
    ``s_awqv``/``s_awthl`` updraft flux) in the theta/qv solves. ``dx`` is the
    horizontal grid spacing (m) the mass-flux plume sizing needs.

    v0.15 SGS-cloud chain (WRF driver order, module_bl_mynnedmf.F:900-1100):
    GET_PBLH -> mym_condensation(CASE 2, sigma from the prognosed ``qsq``) ->
    DMP_mf (+ shallow-cu cldfra/qc_bl overwrite) -> SGS-aware ``thlv`` ->
    mym_turbulence -> mym_predict (qke + closure-2.6 ``qsq``) -> tendencies.
    ``GPUWRF_MYNN_SGS_CLOUD=0`` rolls back to the pre-v0.15 dry-buoyancy path.
    ``cloudpdf`` is the static WRF ``bl_mynn_cloudpdf`` (Registry default 2).
    """

    _check_cloudpdf(state, cloudpdf)
    state = _clip_state(state)
    flux, wind, fltv, rhosfc = _surface_terms(state, surface)
    qke = 2.0 * state.tke
    sgs_cloud = _MYNN_SGS_CLOUD
    mf = None
    if sgs_cloud:
        # WRF GET_PBLH runs before mym_condensation; the same value feeds
        # DMP_mf (bitwise-identical to the previous turb["pblh"] EDMF input).
        pblh0 = _get_pblh(state, qke, flux.xland)
        sqv, sqc, sqi, sqw = _specific_moisture_components(state)
        exner = _column_exner(state)
        if cloudpdf == 2:
            qc_bl, qi_bl, cldfra_bl = mym_condensation_cloudpdf2(
                theta=state.theta,
                p=state.p,
                exner=exner,
                dz=state.dz,
                qw=sqw,
                qc=sqc,
                qi=sqi,
                qs=_specific_snow_content(state),
                qsq=state.qsq,
                pblh=pblh0,
                **({} if state.spp_pattern is None else {"spp_pattern":state.spp_pattern}),
            )
        else:
            qc_bl, qi_bl, cldfra_bl = _mym_condensation_option(
                state, cloudpdf, exner=exner, sqw=sqw, sqc=sqc, sqi=sqi, pblh=pblh0)
        if edmf:
            mf = _edmf_arrays_from_state(state, flux, fltv, pblh0, dt, dx,
                **_edmf_fresh_cloud_kwargs(qc_bl, cldfra_bl))
            qc_bl, cldfra_bl = dmp_shallow_cu_overwrite(
                qc_bl=qc_bl,
                cldfra_bl=cldfra_bl,
                edmf_a=mf["edmf_a"],
                edmf_qc=mf["edmf_qc"],
                edmf_qt=mf["edmf_qt"],
                theta=state.theta,
                thl=_liquid_potential_temperature(state),
                qw=sqw,
                p=state.p,
                exner=exner,
                dz=state.dz,
                xland=jnp.broadcast_to(
                    jnp.asarray(flux.xland, dtype=state.theta.dtype), fltv.shape
                ),
            )
        # The freshly diagnosed SGS cloud enters the buoyancy (thlv) used by
        # mym_level2/mym_turbulence below (the WRF thlv1 rebuild).
        state = state.replace(qc_bl=qc_bl, qi_bl=qi_bl, cldfra_bl=cldfra_bl)
    if _MYNN_ELB_MF and edmf and mf is None:
        mf = _edmf_arrays_from_state(
            state, flux, fltv, _get_pblh(state, qke, flux.xland), dt, dx
        )
    turb = _mym_turbulence(state, qke, fltv, flux.ustar, dx, flux.xland,
                           **_mynn_length_mf_kwargs(state, mf),
                           **_mynn_wrf_turbulence_kwargs(state, mf))
    qke_new, _qwt, qdiss, _pdk = _mym_predict_qke(state, qke, turb, dt, flux.ustar, flux,
                                               **_mym_predict_mf_kwargs(mf), **_sqfac_kwargs(sqfac))
    if sgs_cloud:
        qsq_new = _mym_predict_qsq(
            state, state.qsq, turb, dt, s_aw=mf["s_aw"] if mf is not None else None
        )
    else:
        qsq_new = state.qsq
    if edmf and mf is None:
        mf = _edmf_arrays_from_state(state, flux, fltv, turb["pblh"], dt, dx)
    means = _apply_mean_tendencies_with_clouds(state, turb, dt, flux, wind, rhosfc, mf=mf,
        **_mynn_dheat_kwargs(qke_new, turb["el"], state.p))
    u, v, theta, qv, qc, qi = means[:6]
    ni_update = {} if state.ni is None else {'ni':means[6]}
    if state.passive:
        ni_update['passive'] = means[-1]
    km, kh = _retrieve_exchange_coeffs(state, turb)
    tke = 0.5 * qke_new

    u = assert_finite(u, "mynn_u", enabled=debug)
    v = assert_finite(v, "mynn_v", enabled=debug)
    theta = assert_finite(theta, "mynn_theta", enabled=debug)
    qv = assert_physical_bounds(qv, 0.0, 0.1, "mynn_qv", enabled=debug)
    tke = assert_physical_bounds(tke, TKE_EPS, 200.0, "mynn_tke", enabled=debug)
    km = assert_finite(km, "mynn_km", enabled=debug)
    kh = assert_finite(kh, "mynn_kh", enabled=debug)
    el = assert_finite(turb["el"], "mynn_el", enabled=debug)
    del qdiss
    return (
        state.replace(u=u, v=v, theta=theta, qv=qv, tke=tke, km=km, kh=kh, el=el, qsq=qsq_new, qc=qc, qi=qi,
                      **ni_update,
                      **_mynn_plume_diagnostics(state, mf),
                      **_cloudpdf_state_updates(state, turb, cloudpdf)),
        turb["pblh"],
    )


def _mynn_plume_diagnostics(state, mf):
    """Hold outputs of the existing DMP_mf call; zero when EDMF is off."""
    zero = jnp.zeros_like(state.qv[..., 0])
    return {name: zero if mf is None else mf[name]
            for name in ("maxmf", "maxwidth", "ztop_plume")}


def _step_mynn_pbl_impl(state: MynnPBLColumnState, dt: float, debug: bool, surface=None,
                        edmf: bool = False, dx: float = 1000.0, sqfac=None) -> MynnPBLColumnState:
    """Unjitted implementation shared by production and stripped entry points."""

    next_state, _pblh = _step_mynn_pbl_impl_with_pblh(state, dt, debug, surface, edmf, dx, **_sqfac_kwargs(sqfac))
    return next_state


def _mynn_budget_diagnostics(state: MynnPBLColumnState, dt: float, surface=None,
                             dx: float = 1000.0):
    """Returns one-step budget diagnostics for Tier-2 validation."""

    state = _clip_state(state)
    flux, wind, fltv, rhosfc = _surface_terms(state, surface)
    qke = 2.0 * state.tke
    turb = _mym_turbulence(state, qke, fltv, flux.ustar, dx, flux.xland)
    qke_new, qwt, qdiss, pdk = _mym_predict_qke(state, qke, turb, dt, flux.ustar, flux)
    u, v, theta, qv = _apply_mean_tendencies(state, turb, dt, flux, wind, rhosfc,
        **_mynn_dheat_kwargs(qke_new, turb["el"], state.p))
    km, kh = _retrieve_exchange_coeffs(state, turb)
    next_state = state.replace(u=u, v=v, theta=theta, qv=qv, tke=0.5 * qke_new, km=km, kh=kh, el=turb["el"])
    drag = rhosfc * flux.ustar * flux.ustar / wind
    kmdz = _rho_interfaces(state, turb["dfm"])
    khdz = _rho_interfaces(state, turb["dfh"])
    prod_mass = jnp.concatenate((0.5 * (pdk[..., :-1] + pdk[..., 1:]), _zero_edge_like(pdk)), axis=-1)
    return next_state, {
        "surface_u": -drag * u[..., 0],
        "surface_v": -drag * v[..., 0],
        "surface_theta": rhosfc * flux.theta_flux,
        "surface_qv": rhosfc * flux.qv_flux,
        "top_u": kmdz[..., -2] * (u[..., -1] - u[..., -2]),
        "top_v": kmdz[..., -2] * (v[..., -1] - v[..., -2]),
        "top_theta": khdz[..., -2] * (theta[..., -1] - theta[..., -2]),
        "top_qv": khdz[..., -2] * (qv[..., -1] - qv[..., -2]),
        "tke_production": prod_mass,
        "tke_transport": qwt,
        "tke_dissipation": qdiss,
    }


def _pad_columns_leaf(arr, ncol: int, padded_ncol: int):
    """Pads a flattened leading column axis by repeating the last real column."""

    arr = jnp.asarray(arr)
    if arr.ndim == 0 or arr.shape[0] != ncol or padded_ncol == ncol:
        return arr
    tail = jnp.broadcast_to(arr[-1:], (padded_ncol - ncol,) + arr.shape[1:])
    return jnp.concatenate((arr, tail), axis=0)


def _slice_columns_leaf(arr, start, tile_cols: int, padded_ncol: int):
    """Slices one fixed-size column tile from a padded leading axis."""

    arr = jnp.asarray(arr)
    if arr.ndim == 0 or arr.shape[0] != padded_ncol:
        return arr
    starts = [jnp.zeros((), dtype=start.dtype)] * arr.ndim
    starts[0] = start
    sizes = list(arr.shape)
    sizes[0] = tile_cols
    return lax.dynamic_slice(arr, starts, sizes)


def _scatter_columns_leaf(carry, tile, start):
    """Writes one result tile back into the padded accumulator."""

    starts = [jnp.zeros((), dtype=start.dtype)] * carry.ndim
    starts[0] = start
    return lax.dynamic_update_slice(carry, tile.astype(carry.dtype), starts)


def _tiled_mynn_step(state: MynnPBLColumnState, dt: float, debug: bool, surface,
                     edmf: bool, dx: float, cloudpdf: int = 2, sqfac=None):
    """Runs the MYNN column step over fixed-size leading-column tiles.

    Engages only for a flat ``(B, nz)`` batch larger than the tile width; the
    whole-batch path is unchanged otherwise.  No MYNN op couples columns, so
    the tiled result is value-identical per column (GPU bit-identical; CPU
    tridiagonal solves may differ by ~1 ulp from batch-width SIMD codegen --
    see the module-level tiling note); the peak live set of the dense BouLac
    ``(B, nz, nz)`` intermediates shrinks to one tile.
    """

    profile = jnp.asarray(state.theta)
    tiling_active = (
        _MYNN_COLUMN_TILING
        and _MYNN_COLUMN_TILE_COLS > 0
        and profile.ndim == 2
        and int(profile.shape[0]) > _MYNN_COLUMN_TILE_COLS
    )
    if not tiling_active:
        return _step_mynn_pbl_impl_with_pblh(state, dt, debug, surface, edmf, dx, cloudpdf, **_sqfac_kwargs(sqfac))

    ncol = int(profile.shape[0])
    tile_cols = int(_MYNN_COLUMN_TILE_COLS)
    n_tiles = (ncol + tile_cols - 1) // tile_cols
    padded_ncol = n_tiles * tile_cols

    pad = partial(_pad_columns_leaf, ncol=ncol, padded_ncol=padded_ncol)
    padded_state = jax.tree_util.tree_map(pad, state)
    padded_surface = jax.tree_util.tree_map(pad, surface) if surface is not None else None
    init_state = jax.tree_util.tree_map(jnp.zeros_like, padded_state)
    init_pblh = jnp.zeros((padded_ncol,), dtype=profile.dtype)

    def body(carry, tile_index):
        start = tile_index * tile_cols
        tile_state = jax.tree_util.tree_map(
            lambda a: _slice_columns_leaf(a, start, tile_cols, padded_ncol), padded_state
        )
        tile_surface = (
            jax.tree_util.tree_map(
                lambda a: _slice_columns_leaf(a, start, tile_cols, padded_ncol),
                padded_surface,
            )
            if padded_surface is not None
            else None
        )
        out_state, out_pblh = _step_mynn_pbl_impl_with_pblh(
            tile_state, dt, debug, tile_surface, edmf, dx, cloudpdf, **_sqfac_kwargs(sqfac)
        )
        carry_state, carry_pblh = carry
        next_state = jax.tree_util.tree_map(
            lambda c, t: _scatter_columns_leaf(c, t, start), carry_state, out_state
        )
        next_pblh = _scatter_columns_leaf(carry_pblh, out_pblh, start)
        return (next_state, next_pblh), None

    (out_state, out_pblh), _ = lax.scan(
        body, (init_state, init_pblh), jnp.arange(n_tiles, dtype=jnp.int32)
    )
    unpad = lambda a: a[:ncol] if a.ndim >= 1 and a.shape[0] == padded_ncol else a
    return jax.tree_util.tree_map(unpad, out_state), out_pblh[:ncol]


@partial(jax.jit, static_argnames=("dt", "debug", "edmf", "dx", "cloudpdf"))
def step_mynn_pbl_column(
    state: MynnPBLColumnState, dt: float, *, debug: bool = False, surface=None,
    edmf: bool = False, dx: float = 1000.0, cloudpdf: int = 2, sqfac=None, mynn_coefficients=None,
) -> MynnPBLColumnState:
    """Advances one fused MYNN2.5 column step.

    ``surface`` (a :class:`SurfaceFluxes` pytree) is the operational coupling
    hand-off from the WRF revised surface layer; ``None`` uses the standalone
    neutral-bulk stub for the analytic MYNN fixture. ``edmf=True`` activates the
    MYNN-EDMF mass-flux nonlocal scalar transport (``s_awqv``/``s_awthl``); ``dx``
    is the horizontal grid spacing (m) used by the plume sizing."""

    if _env_bool("GPUWRF_MYNN_FP32_COLUMNS", False):
        from gpuwrf.kernels.phys_mynn_columns import step_mynn_columns_native
        return step_mynn_columns_native(state, dt, debug=debug, surface=surface,
                                        edmf=edmf, dx=dx, cloudpdf=cloudpdf, **_sqfac_kwargs(sqfac),
                                        **({} if mynn_coefficients is None else {"mynn_coefficients": mynn_coefficients}))[0]
    if mynn_coefficients is not None:
        raise ValueError("runtime MYNN coefficients require native FP32 columns")
    next_state, _pblh = _tiled_mynn_step(state, dt, debug, surface, edmf, dx, cloudpdf, **_sqfac_kwargs(sqfac))
    return next_state


@partial(jax.jit, static_argnames=("dt", "debug", "edmf", "dx", "cloudpdf"))
def step_mynn_pbl_column_with_pblh(
    state: MynnPBLColumnState, dt: float, *, debug: bool = False, surface=None,
    edmf: bool = False, dx: float = 1000.0, cloudpdf: int = 2, sqfac=None, mynn_coefficients=None,
):
    """Advance one MYNN column step and also return the diagnosed PBL height.

    Used by the operational ``mynn_adapter`` to emit the PBLH operational
    diagnostic (coupler_interface.md §4) without adding a prognostic State leaf.
    ``edmf``/``dx`` enable + size the EDMF mass-flux transport (see
    :func:`step_mynn_pbl_column`)."""

    if _env_bool("GPUWRF_MYNN_FP32_COLUMNS", False):
        from gpuwrf.kernels.phys_mynn_columns import step_mynn_columns_native
        return step_mynn_columns_native(state, dt, debug=debug, surface=surface,
                                        edmf=edmf, dx=dx, cloudpdf=cloudpdf, **_sqfac_kwargs(sqfac),
                                        **({} if mynn_coefficients is None else {"mynn_coefficients": mynn_coefficients}))
    if mynn_coefficients is not None:
        raise ValueError("runtime MYNN coefficients require native FP32 columns")
    return _tiled_mynn_step(state, dt, debug, surface, edmf, dx, cloudpdf, **_sqfac_kwargs(sqfac))


@partial(jax.jit, static_argnames=("dt",))
def step_mynn_pbl_column_debug_stripped(state: MynnPBLColumnState, dt: float) -> MynnPBLColumnState:
    """Hand-stripped sibling used for the debug-vs-production HLO identity proof."""

    return _step_mynn_pbl_impl(state, dt, False)


def _edmf_scale_aware_psig(dx, pblh):
    """WRF SCALE_AWARE nonlocal factor passed to DMP_mf (MYNN :851/:7542)."""
    if not _env_bool("GPUWRF_MYNN_SCALE_AWARE", False):
        return None
    dxdh = jnp.maximum(2.5 * dx, 10.0) / jnp.minimum(pblh + 500.0, 3500.0)
    d2, dp = dxdh ** 2, dxdh ** 0.667
    return (d2 + 0.145 * dp) / (d2 + 0.172 * dp + 0.170)


def _edmf_fresh_cloud_kwargs(qc_bl, cldfra_bl):
    """Forward this call's condensation output before DMP overwrites clouds."""
    if os.environ.get("GPUWRF_MYNN_PLUME_CLOUD_BASE", "0") != "1":
        return {}
    return {"qc_bl": qc_bl, "cldfra_bl": cldfra_bl}


def _edmf_cloud_base_kwargs(state, pblh, qc_bl, cldfra_bl):
    """WRF DMP_mf cloud-deck width limit (module_bl_mynnedmf.F:5857-5875).

    The driver has just run mym_condensation. Its current QC_BL/CLDFRA_BL,
    together with resolved specific cloud water, locate the first cloud below
    PBLH+500 m. The interface below that mass level bounds plume diameter.
    """
    if (os.environ.get("GPUWRF_MYNN_PLUME_CLOUD_BASE", "0") != "1"
            or qc_bl is None or cldfra_bl is None):
        return {}
    _sqv, sqc, _sqi, _sqw = _specific_moisture_components(state)
    zw = jnp.concatenate((_zero_edge_like(state.dz), jnp.cumsum(state.dz, axis=-1)), axis=-1)
    height = zw[..., :-1]
    zagl = height + 0.5 * state.dz
    cloud = ((jnp.maximum(sqc, qc_bl) > 1.0e-5) & (cldfra_bl >= 0.5)
             & (zagl <= pblh[..., None] + 500.0)
             & (jnp.arange(state.dz.shape[-1]) < state.dz.shape[-1] - 1))
    first = jnp.argmax(cloud, axis=-1)
    found_height = jnp.take_along_axis(height, first[..., None], axis=-1)[..., 0]
    return {"cloud_base": jnp.where(jnp.any(cloud, axis=-1), found_height, 9000.0)}


def _sqfac_kwargs(sqfac):
    """Keep OFF call signatures unchanged; SQFAC is a traced scalar when selected."""
    return {} if sqfac is None else {"sqfac": sqfac}


def _mynn_coefficient_kwargs(coefficients, *names):
    """Select only enabled scalar operands; OFF leaves the original calls intact."""
    return {} if coefficients is None else {name: coefficients[name] for name in names if name in coefficients}
