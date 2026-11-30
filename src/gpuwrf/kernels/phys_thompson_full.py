"""Full Thompson source/sink call in one column-resident Pallas kernel.

The current retained function code is reused in a private trace namespace.
Runtime table refs replace only lookup operations; column reductions use the
physical level count and explicit sedimentation remains in registers. Keeping
current code objects also keeps the frozen oracle's source mutations live.
The native mixed-phase entry includes mp_gt_driver's vapor copyback after the
inner mp_thompson call, including its original returned-negative repair.
"""
from __future__ import annotations

import inspect
import math
import os
from types import FunctionType

import jax
import jax.numpy as jnp
from gpuwrf.backends import pallas as pl
from jax.experimental.pallas import triton as plt

from gpuwrf.kernels.phys_thompson_prep import _fill_registers, _sed_registers
from gpuwrf.kernels.phys_thompson_sedimentation import _gather, _load, _store

# WRF mp_thompson's `if (no_micro) return` (module_mp_thompson.F:1646, :2020) as kernel control flow:
# columns without hydrometeors above R1 and without ice supersaturation leave before any rate, adjustment or
# sedimentation work. Default ON (GPUWRF_THOMPSON_NO_MICRO_EXIT=0 keeps the retained body alone, which
# returns the same values through its value selects).
_NO_MICRO_EXIT = os.environ.get("GPUWRF_THOMPSON_NO_MICRO_EXIT", "1") == "1"


def _any(values, axis=None, keepdims=False):
    # Installed Triton lowering supports integer max/min, not reduce_or/and.
    return jnp.max((values != 0).astype(jnp.int32), axis=axis, keepdims=keepdims) != 0


def _driver_vapor_copyback(qv_input, qv_output, nz):
    """mp_gt_driver :1350/:1435-1445 copyback and returned-negative repair.

    The bottom-to-top copyback loop sees the already updated lower neighbor
    and the original input upper neighbor. The inner no_micro RETURN leaves
    raw qv1d alone; only this enclosing driver repairs its negative outputs.
    """
    width = qv_output.shape[-1]
    k = jnp.arange(width, dtype=jnp.int32)

    def copyback():
        def level(index, live):
            live = jnp.where(k == index, qv_output, live)
            below = _gather.bind(live, (k - 1) % width)
            above = _gather.bind(live, (k + 1) % width)
            interior = (k > 1) & (k < nz - 3)  # WRF k>kts+1, k<kte-2.
            replacement = jnp.where(interior, jnp.maximum(1.0e-7, 0.5 * (below + above)), 1.0e-7)
            return jnp.where((k == index) & (qv_output < 0.0), replacement, live)

        return jax.lax.fori_loop(0, nz, level, qv_input)

    return jax.lax.cond(_any((k < nz) & (qv_output < 0.0)), copyback, lambda: qv_output)


class _RegisterNumpy:
    any = staticmethod(_any)

    @staticmethod
    def all(values, axis=None, keepdims=False):
        return jnp.min((values != 0).astype(jnp.int32), axis=axis, keepdims=keepdims) != 0

    def __getattr__(self, name):
        return getattr(jnp, name)


class _Channels:
    def __init__(self, table, prefix):
        self.table, self.prefix = table, prefix

    def __getitem__(self, key):
        if not isinstance(key, tuple) or key[0] is not Ellipsis:
            raise ValueError("channel lookup requires [..., constant channel]")
        return self.table.read(self.prefix + (key[-1],))


class _Table:
    def __init__(self, ref, valid, dtype=None):
        self.ref, self.valid, self.dtype = ref, valid, dtype
        self.shape = ref.shape

    def read(self, index):
        value = _load(self.ref, index, mask=self.valid, other=0.)
        return value if self.dtype is None else value.astype(self.dtype)

    def __getitem__(self, index):
        value = _load(self.ref, (index,))
        return value if self.dtype is None else value.astype(self.dtype)

    def astype(self, dtype):
        return _Table(self.ref, self.valid, dtype)


def _namespace(tc, tables, cold, nz, width):
    """Reuse original equations without mutating module bindings or JIT caches."""
    env = dict(vars(tc))
    register_numpy = _RegisterNumpy()
    env["jnp"] = register_numpy

    def replace_default(value):
        if value is tc.THOMPSON_TABLES:
            return tables
        if value is tc.COLD_COLLECTION_TABLES:
            return cold
        return value

    for name, fn in list(env.items()):
        foreign_hook = name in ("_wrf_l_qc_any", "_wrf_cloud_sed_band", "_cloud_sed_rho_stages")
        if inspect.isfunction(fn) and (fn.__module__ == tc.__name__ or foreign_hook):
            defaults = tuple(replace_default(x) for x in fn.__defaults__) if fn.__defaults__ else None
            globals_ = env if fn.__module__ == tc.__name__ else dict(fn.__globals__)
            if globals_ is not env and globals_.get("jnp") is jnp:
                globals_["jnp"] = register_numpy
            closure = fn.__closure__
            if closure:
                def cell(value):
                    return (lambda: value).__closure__[0]
                closure = tuple(cell(register_numpy) if c.cell_contents is jnp else c for c in closure)
            copy = FunctionType(fn.__code__, globals_, fn.__name__, defaults, closure)
            copy.__kwdefaults__ = ({key: replace_default(value) for key, value in fn.__kwdefaults__.items()}
                                   if fn.__kwdefaults__ else None)
            env[name] = copy
    env["THOMPSON_TABLES"], env["COLD_COLLECTION_TABLES"] = tables, cold
    env["_full_column_enabled"] = lambda: False
    env["_sed_prep_fused_enabled"] = lambda: False
    env["_fill_down"] = lambda vt, active: _fill_registers(vt, active, nz)
    env["_sed_one_species"] = lambda q, num, vm, vn, dz, rho, dt, steps: _sed_registers(
        q, num, vm, vn, dz, rho, jnp.asarray(dt, jnp.float32), steps,
        jnp.asarray(tc.RR_SURF_THRESHOLD, jnp.float32), nz)
    env["_take2"] = lambda table, i, j: table.read((i, j))
    env["_take3_last"] = lambda table, i, j: _Channels(table, (i, j))
    env["_take4"] = lambda table, i, j, k, m: table.read((i, j, k, m))
    env["_take_qrfz"] = lambda table, i, j, k: _Channels(
        table, ((i.astype(jnp.int32) * tc.N_R1_TABLE + j.astype(jnp.int32)) * tc.N_TC_TABLE
                 + k.astype(jnp.int32),))
    k = jnp.arange(width, dtype=jnp.int32)
    valid = k < nz

    # All production L_qc reductions are ANY. The frozen ALL mutant needs true
    # padding (its neutral element) so it still operates on physical levels.
    lqc = env["_wrf_l_qc_any"]
    pad_qc = 2. * tc.R1 if "all" in tc._wrf_l_qc_any.__code__.co_names else 0.
    env["_wrf_l_qc_any"] = lambda qp, rp, qo, br: lqc(
        jnp.where(valid, qp, pad_qc), jnp.where(valid, rp, 1.),
        jnp.where(valid, qo, pad_qc), jnp.where(valid, br, False))
    if tc._wrf_cloud_sed_band.__name__ == "_wrf_cloud_sed_band":
        def band(rc, dz):
            below = jnp.cumsum(dz) - dz
            visited = (below <= 500.) & (k <= nz - 2)
            ksed = jnp.max(jnp.where(visited & (rc > tc.R2), k, 0))
            return k <= ksed
        env["_wrf_cloud_sed_band"] = band
    env["_mixed_phase_cold_tables"] = lambda: cold
    env["_wrf_melting_band"] = lambda tempc: k <= jnp.max(jnp.where(valid & (tempc > 0.), k, -1))

    def cloud(state, dt, cloud_sed_on=None, cloud_rho=None):
        rho_rc, rho_f, rho_o = (state.rho,) * 3 if cloud_rho is None else cloud_rho
        dtype = jnp.result_type(state.qc, rho_rc, state.dz)
        rho = jnp.maximum(rho_rc, tc.R1).astype(dtype)
        rho_update = jnp.maximum(rho_o, tc.R1).astype(dtype)
        dz = jnp.maximum(state.dz, 1.).astype(dtype)
        qc = state.qc.astype(dtype)
        vt = env["_cloud_water_fall_speed"](state, rho_rc, rho_f).astype(dtype)
        if cloud_sed_on is not None:
            vt = jnp.where(cloud_sed_on, vt, 0.)
        active_band = env["_wrf_cloud_sed_band"](jnp.maximum(qc * rho, tc.R1), dz)
        flux = jnp.where(active_band, vt * jnp.maximum(qc * rho, 0.), 0.)
        above = jnp.where(k + 1 < nz, _gather.bind(flux, (k + 1) % width), 0.)
        out = jnp.where(active_band, jnp.maximum(qc + (above - flux) / dz / rho_update * dt, 0.), qc)
        surface = jnp.sum(jnp.where(k == 0, flux, 0.)) * dt
        return out.astype(state.qc.dtype), surface.astype(jnp.float64)

    env["_sed_cloud_water"] = cloud
    early_exit = os.environ.get("GPUWRF_THOMPSON_FULL_COLUMN_EARLY_EXIT", "0")
    if early_exit == "1":
        _inactive_source_branches(env, tc, valid)
    # Bitwise-exact like the ice/cold exit, so they follow it unless set explicitly (A/B).
    if os.environ.get("GPUWRF_THOMPSON_FULL_COLUMN_WARM_EXIT", early_exit) == "1":
        _inactive_warm_branches(env, tc, valid)
    if os.environ.get("GPUWRF_THOMPSON_FULL_COLUMN_SED_EXIT", early_exit) == "1":
        _inactive_sedimentation(env, tc, valid)
    return env


def _inactive_sedimentation(env, tc, valid):
    """Skip fall speeds in columns without rain/ice/snow/graupel above R1.

    Each speed is masked by its species' > R1 test, so all are exactly zero
    there; the retained sediment/number/precip code runs with zero speeds.
    """
    sed_fn, sediment = env["_sedimentation"], env["_sediment_with_speeds"]

    def sedimentation(state, dt, vts_boost=None, cloud_sed_on=None, cloud_rho=None, **kwargs):
        active = _any(valid & ((state.qr > tc.R1) | (state.qi > tc.R1)
                               | (state.qs > tc.R1) | (state.qg > tc.R1)))
        zero = jnp.zeros_like(state.qr, dtype=jnp.float64)
        return jax.lax.cond(
            active, lambda: sed_fn(state, dt, vts_boost, cloud_sed_on, cloud_rho, **kwargs),
            lambda: sediment(state, dt, (zero,) * 7, cloud_sed_on, cloud_rho))

    env["_sedimentation"] = sedimentation


def _inactive_warm_branches(env, tc, valid):
    """Skip warm-rain and evaporation rates in columns without cloud/rain above R1.

    Every rate is exactly zero there (prr_wau needs qc > R1, the others rain
    > R1), so the inactive branch applies exact zeros through the retained
    update code: the rain-number cap/floor still run, values are bitwise equal.
    """
    warm_fn, evap_fn = env["_warm_rain_collection"], env["_rain_evaporation"]
    apply_warm, apply_evap = env["_apply_warm_rain_rates"], env["_apply_rain_evaporation"]
    air = env["_air_properties"]

    def warm(state, dt, tables=env["THOMPSON_TABLES"]):
        active = _any(valid & ((state.qc > tc.R1) | (state.qr > tc.R1)))
        zero64 = jnp.zeros_like(state.qc, dtype=jnp.float64)
        return jax.lax.cond(active, lambda: warm_fn(state, dt, tables),
                            lambda: apply_warm(state, dt, zero64, zero64, zero64,
                                               jnp.zeros_like(state.qc, dtype=jnp.float32)))

    def evaporation(state, dt, skip_evaporation=False, graupel_melt=0.0, *, vapor=None):
        active = _any(valid & (state.qr > tc.R1))

        def inactive():
            _tempc, _diffu, _visco, _tcond, lvap, ocp, *_ = air(state)
            zero = jnp.zeros_like(state.qr, dtype=jnp.float64)
            if vapor is not None:
                return apply_evap(state, zero, lvap, ocp, vapor=vapor, vapor_rate=zero, dt=dt)
            return apply_evap(state, zero, lvap, ocp)

        return jax.lax.cond(active, lambda: evap_fn(state, dt, skip_evaporation, graupel_melt, vapor=vapor), inactive)

    env["_warm_rain_collection"], env["_rain_evaporation"] = warm, evaporation


def _inactive_source_branches(env, tc, valid):
    """Skip only families whose retained process gates all exclude transfer."""
    cold_fn = env["_cold_collection_rates"]
    ice_fn = env["_ice_sources_with_process_flags"]

    def cold(state, dt, tables):
        active = _any(valid & ((state.qs > tc.R1) | (state.qg > tc.R1)))
        return jax.lax.cond(active,
                            lambda: tuple(x.astype(jnp.float64) for x in cold_fn(state, dt, tables)),
                            lambda: tuple(jnp.zeros_like(state.qv, dtype=jnp.float64) for _ in range(8)))

    def ice(state, dt, tables=env["THOMPSON_TABLES"], cold_collection_rates=None):
        rates = (tuple(jnp.zeros_like(state.qv, dtype=jnp.float64) for _ in range(8))
                 if cold_collection_rates is None else cold_collection_rates)
        # The retained helper rounds every per-process increment to REAL (WRF REAL
        # tendencies), so an inactive column keeps REAL T/qv and only gets the REAL
        # density recompute and number caps below; the gate is evaluated in REAL as
        # the helper's own nucleation test (RSLF/RSIF are REAL functions).
        temp, vapor = state.T, state.qv
        rho = tc.density_from_pressure_temperature(state.p, temp, vapor)
        ssati = vapor / tc.saturation_mixing_ratio_ice(state.p, temp) - 1.
        ssatw = vapor / tc.saturation_mixing_ratio_liquid(state.p, temp) - 1.
        cold_cell = temp < tc.T_0
        nucleation = cold_cell & ((ssati >= .25) | ((ssatw > tc.EPS) & (temp < 253.15)))
        freezing = cold_cell & ((state.qc > tc.R1) | (state.qr > tc.R1))
        existing = (state.qi > tc.R1) | (state.qs > tc.R1) | (state.qg > tc.R1)
        active = _any(valid & (existing | freezing | nucleation))
        for rate in rates:
            active = active | _any(valid & (rate != 0.))

        def full():
            out, melt, boost, scaled = ice_fn(state, dt, tables, rates)
            return (env["_real_state"](out), melt.astype(jnp.float32), boost.astype(jnp.float32),
                    tuple(x.astype(jnp.float64) for x in scaled))

        def inactive():
            rr = jnp.maximum(state.qr * rho, tc.R1)
            nr_max = tc.CRG2 * tc.ORG3 * rr * ((3. + .672) / (tc.D0R * .75)) ** 3. / tc._am_r() / rho
            ni = jnp.minimum(state.Ni, 999.e3 / state.rho)            # freeze-stage ceiling (entry rho)
            ni = jnp.minimum(jnp.maximum(0., ni), 999.e3 / rho)        # final ceiling (recomputed rho)
            out = state.replace(rho=rho, Ni=ni, Nr=jnp.maximum(0., jnp.minimum(state.Nr, nr_max)))
            return (env["_real_state"](out), jnp.zeros_like(vapor, dtype=jnp.float32),
                    jnp.ones_like(vapor, dtype=jnp.float32), tuple(x.astype(jnp.float64) for x in rates))

        return jax.lax.cond(active, full, inactive)

    env["_cold_collection_rates"], env["_ice_sources_with_process_flags"] = cold, ice

    # GPUWRF_THOMPSON_MIXED_PHASE_WRF single pass: skip the cold/mixed-phase block (and the warm rates) in columns
    # where _wrf_mixed_phase_activity proves every such rate is exactly zero; the shared tail runs in every branch.
    mixed_fn, activity = env["_wrf_mixed_phase_sources"], env["_wrf_mixed_phase_activity"]

    def mixed_phase(state, dt, tables, cold_tables, *, vapor=None):
        warm, cold_cells = activity(state)
        warm_any, cold_any = _any(valid & warm), _any(valid & cold_cells)
        return jax.lax.cond(
            cold_any, lambda: mixed_fn(state, dt, tables, cold_tables, vapor=vapor),
            lambda: jax.lax.cond(warm_any, lambda: mixed_fn(state, dt, tables, cold_tables, cold_rates=False, vapor=vapor),
                                 lambda: mixed_fn(state, dt, tables, cold_tables, warm_rates=False, cold_rates=False,
                                                  vapor=vapor)))

    env["_wrf_mixed_phase_sources"] = mixed_phase


def full_column(state, dt, *, interpret=False, return_events=False, return_radar_context=False, parameters=None):
    """Retained return contract, or optional device counters for validation.

    Diagnostic counters count physical cells before the retained fallback
    selection and never modify equations, masks or returned state.
    """
    from gpuwrf.physics import thompson_column as tc

    shape = state.qv.shape
    nz, ncol = shape[-1], math.prod(shape[:-1])
    width = 1 << (nz - 1).bit_length()
    keys = tc.ThompsonColumnState.__slots__
    arrays = [getattr(state, key).reshape(ncol, nz) for key in keys]
    operands = _active_table_operands()  # GPUWRF_THOMPSON_TABLE_ARGS: traced operands, else the baked constants
    table_arrays, cold_src = (list(operands.tables), operands.cold) if operands is not None else (list(tc.THOMPSON_TABLES), tc._mixed_phase_cold_tables() if tc._mixed_phase_wrf_enabled() else tc.COLD_COLLECTION_TABLES)
    cold_arrays = _parameter_cold_arrays(cold_src, parameters)
    ntables, ncold = len(table_arrays), len(cold_arrays)
    precip_keys = ("rain", "snow", "graupel", "ice", "cloudw")
    defaults = dict(T=280., p=100000., rho=1., dz=250.)
    parameter_names, parameter_arrays = _parameter_operands(parameters)
    def kernel(*refs):
        col = pl.program_id(0)
        k = jnp.arange(width, dtype=jnp.int32)
        valid = k < nz
        source = tc.ThompsonColumnState(**{
            key: _load(ref, (col, k), mask=valid, other=defaults.get(key, 0.))
            for key, ref in zip(keys, refs[:len(keys)])})
        offset = len(keys) + len(parameter_names)
        tables = tc.ThompsonTableBundle(*[_Table(ref, valid) for ref in refs[offset:offset+ntables]])
        offset += ntables
        cold = type(cold_src)(*[_Table(ref, valid) for ref in refs[offset:offset+ncold]])
        offset += ncold
        env = _namespace(tc, tables, cold, nz, width) if not parameter_names else _parameter_namespace(tc, tables, cold, nz, width, parameter_names, refs[len(keys):len(keys)+len(parameter_names)])
        # Only the native REAL mixed-phase body carries WRF's no_micro select; event counters live inside its
        # final select. Every other configuration keeps the retained body alone.
        if _NO_MICRO_EXIT and not return_events and tc._mixed_phase_wrf_enabled() and tc._native_real_enabled():
            _no_micro_column_exit(env, tc, valid)
        events = {}
        if return_events:
            select = env["_select_state"]

            def counted_select(mask, good, fallback):
                finite = jnp.ones_like(valid)
                for key in keys:
                    finite = finite & jnp.isfinite(getattr(good, key))
                events["inadmissible"] = jnp.sum(valid & ~mask, dtype=jnp.int32)
                events["pre_mask_nonfinite"] = jnp.sum(valid & ~finite, dtype=jnp.int32)
                return select(mask, good, fallback)

            env["_select_state"] = counted_select
            input_finite = jnp.ones_like(valid)
            for key in keys:
                input_finite = input_finite & jnp.isfinite(getattr(source, key))
            events["input_nonfinite"] = jnp.sum(valid & ~input_finite, dtype=jnp.int32)
        raw_vapor = tc._mixed_phase_wrf_enabled() and tc._native_real_enabled()
        if return_radar_context:
            out, ppt, radar = env["_thompson_source_sink_body"](source, dt, False, sediment=True,
                                                               raw_vapor=raw_vapor, return_radar_context=True)
        else:
            out, ppt = env["_thompson_source_sink_body"](source, dt, False, sediment=True,
                                                       raw_vapor=raw_vapor)
        if raw_vapor:
            out = out.replace(qv=_driver_vapor_copyback(source.qv, out.qv, nz))
        for key, ref in zip(keys, refs[offset:offset+len(keys)]):
            _store(ref, (col, k), getattr(out, key), mask=valid)
        offset += len(keys)
        for key, ref in zip(precip_keys, refs[offset:offset+len(precip_keys)]):
            _store(ref, (col,), ppt[key])
        offset += len(precip_keys)
        if return_radar_context:
            for value, ref in zip(radar, refs[offset:offset+2]):
                _store(ref, (col, k), value, mask=valid)
        if return_events:
            for index, key in enumerate(("input_nonfinite", "inadmissible", "pre_mask_nonfinite")):
                _store(refs[-1], (col, jnp.asarray(index, jnp.int32)), events[key])

    output_shapes = [jax.ShapeDtypeStruct((ncol, nz), array.dtype) for array in arrays]
    output_shapes += [jax.ShapeDtypeStruct((ncol,), jnp.float64) for _ in precip_keys]
    if return_radar_context:
        output_shapes += [jax.ShapeDtypeStruct((ncol, nz), jnp.float32) for _ in range(2)]
    if return_events:
        output_shapes += [jax.ShapeDtypeStruct((ncol, 3), jnp.int32)]
    outputs = pl.pallas_call(kernel, grid=(ncol,), out_shape=output_shapes,
                            interpret=interpret, compiler_params=plt.CompilerParams(num_warps=2),
                            name="thompson_full_column")(*arrays, *parameter_arrays, *table_arrays, *cold_arrays)
    out = state.replace(**{key: value.reshape(shape) for key, value in zip(keys, outputs[:len(keys)])})
    ppt = {key: value.reshape(shape[:-1]) for key, value in zip(precip_keys, outputs[len(keys):len(keys)+len(precip_keys)])}
    if return_radar_context:
        start = len(keys) + len(precip_keys)
        radar = tuple(value.reshape(shape) for value in outputs[start:start+2])
        if return_events:
            return out, ppt, radar, outputs[-1]
        return out, ppt, radar
    if return_events:
        return out, ppt, outputs[-1]
    return out, ppt


def _parameter_operands(parameters):
    """Optional WRF REAL scalars, loaded inside the existing column kernel.

    Names choose the program; values are explicit operands. The empty OFF
    tuple preserves the existing Pallas signature and equation namespace.
    Host validation lives in physics.thompson_parameters, outside tracing.
    """
    if parameters is None:
        return (), ()
    from gpuwrf.physics.thompson_parameters import PARAMETERS, require_native
    require_native()
    names = tuple(sorted(parameters))
    if not names or set(names) - PARAMETERS.keys():
        raise ValueError("unsupported Thompson parameter names")
    arrays = tuple(parameters[name] for name in names)
    if any(value.shape != () or value.dtype != jnp.float32 for value in arrays):
        raise ValueError("Thompson parameters must be scalar REAL32 operands")
    if "av_r" in names:
        from gpuwrf.physics.thompson_rain_parameters import rain_parameters
        names += ("__av_r_init",)
        arrays += (rain_parameters(parameters["av_r"]),)
    if "nt_c" in names:
        from gpuwrf.physics.thompson_nt_c import cloud_parameters
        names += ("__nt_c_cloud",)
        arrays += (cloud_parameters(parameters["nt_c"]),)
    return names, arrays


def _parameter_namespace(tc, tables, cold, nz, width, names, refs):
    # The caller's OFF branch retains its original frame/line metadata (E134).
    cloud = None
    if names[-1] == "__nt_c_cloud":
        cloud = tuple(_load(refs[-1], (jnp.int32(i),)) for i in range(7))
        index = cloud[1].astype(jnp.int32)
        cold = cold._replace(tpi_qcfz=_CloudNumberTable(cold.tpi_qcfz.ref, cold.tpi_qcfz.valid, index),
                             tni_qcfz=_CloudNumberTable(cold.tni_qcfz.ref, cold.tni_qcfz.valid, index))
        names, refs = names[:-1], refs[:-1]
    rain = None
    if names[-1] == "__av_r_init":
        rain = tuple(_load(refs[-1], (jnp.int32(i),)) for i in range(3))
        names, refs = names[:-1], refs[:-1]
    env = _namespace(tc, tables, cold, nz, width)
    for name, ref in zip(names, refs):
        env[{"autoconversion_rate": "AU_RT", "autoconversion_threshold": "AU_THR0"}.get(name, name.upper())] = _load(ref, ())
    if cloud is not None:
        env["NU_C_MP8"] = cloud[0]
        env["WRF_REAL_CONSTANTS"] = {**tc.WRF_REAL_CONSTANTS, "LAMC_PREFIX": cloud[2],
            "DC_G_PREFIX": cloud[3], "PNR_WAU_DEN": cloud[4], "CCG5_NU12": cloud[5], "OCG2_NU12": cloud[6]}
        original_distribution = env["_cloud_distribution"]

        def cloud_distribution(qc, rho):
            rc, lamc, xdc, mvd, active = original_distribution(qc, rho)
            # Original :2168-2176 leaves mvd_c=D0c when L_qc is false.
            # Fixed Nt=100e6 made the clipped expression equal that value;
            # arbitrary small Nt must not create a ghost cloud collector.
            return rc, lamc, xdc, jnp.where(active, mvd, jnp.asarray(tc.D0C, mvd.dtype)), active

        env["_cloud_distribution"] = cloud_distribution
    if rain is not None:
        env["WRF_REAL_CONSTANTS"] = {**env["WRF_REAL_CONSTANTS"],
            "T1_QR_QC": rain[0], "T1_QR_QI": rain[0], "T2_QR_QI": rain[1]}
        env["T1_QR_QC"], env["T1_QR_QI"], env["T2_QR_QI"], env["T2_QR_EV"] = rain[0], rain[0], rain[1], rain[2]
    return env


def _parameter_cold_arrays(cold, parameters):
    if parameters is None or "nt_c" not in parameters:
        return list(cold)
    from gpuwrf.physics.thompson_nt_c import freezing_tables
    return freezing_tables(cold)


class _CloudNumberTable(_Table):
    """Runtime Nc plane of the original fixed-IN cloud freezing table."""
    def __init__(self, ref, valid, index, dtype=None):
        super().__init__(ref, valid, dtype)
        self.index = index

    def read(self, index):
        return super().read((index[0], self.index, index[1]))

    def astype(self, dtype):
        return _CloudNumberTable(self.ref, self.valid, self.index, dtype)


def _no_micro_terms(tc, raw_entry, entry):
    """Per-level terms that clear WRF's no_micro, plus the levels the retained body hands to its fallback.

    The first six are mp_thompson :1828/:1852/:1879/:1907/:1916 and :1988-1990, written as in the retained
    body (thompson_column._thompson_source_sink_body). The last is not WRF: a thermodynamically inadmissible
    level keeps the body's clipped fallback state, so such a column stays on the retained path.
    """
    qvsi = jnp.where(entry.T <= tc.T_0, tc.saturation_mixing_ratio_ice(entry.p, entry.T),
                     tc.saturation_mixing_ratio_liquid(entry.p, entry.T))
    ssati = entry.qv / qvsi - 1.0
    rho = tc.density_from_pressure_temperature(entry.p, entry.T, entry.qv)
    checked = entry.replace(rho=jnp.where(raw_entry.qv < 1.0e-10, rho, entry.rho))   # body rho at its mask
    return (entry.qc > tc.R1, entry.qr > tc.R1, entry.qi > tc.R1, entry.qs > tc.R1, entry.qg > tc.R1,
            (ssati > 0.0) & (jnp.abs(ssati) >= tc.EPS), ~tc._thermodynamically_admissible(checked))


def _no_micro_column_exit(env, tc, valid):
    """Leave a no_micro column before the retained body; values equal the body's on such a column.

    WRF has already zeroed every species at or below R1 and its number when it returns (:1843-1936), leaves
    qv1d and t1d alone, and adds no precipitation. The retained body reaches the same state through zero
    rates: species, Ni, Nr and the mp8 diagnostic Ng end at +0, Ns passes one zero-speed fall step
    (MAX(Ns + 0, 0)), T/p/dz/w and the entry rho are returned unchanged and qv is the raw qv1d. The driver's
    returned-negative vapor repair stays with the caller for both branches.
    """
    body, real_state, clip = env["_thompson_source_sink_body"], env["_real_state"], env["_clip_species"]
    slots = tc.ThompsonColumnState.__slots__

    def source_sink(state, dt, debug, *, sediment, raw_vapor=False, return_radar_context=False):
        if debug or not (sediment and raw_vapor):
            raise ValueError("the no_micro exit wraps only the native REAL mixed-phase full column")
        storage = {name: getattr(state, name).dtype for name in slots}
        work = tc._cast_state(state, env["_work_dtype"]())
        raw_entry = real_state(work)
        micro = jnp.zeros_like(valid)
        for term in _no_micro_terms(tc, raw_entry, real_state(clip(work))):
            micro = micro | term

        # A branch result must be an SSA value in the Triton lowering (a literal is not), and the interpreter
        # resolves the block id only outside branches: the zero precipitation is formed here.
        none = (pl.program_id(0) * 0).astype(jnp.float64)

        def skipped():
            zero = jnp.zeros_like(raw_entry.qc)
            out = tc._restore_state(raw_entry.replace(
                qc=zero, qr=zero, qi=zero, qs=zero, qg=zero, Ni=zero, Nr=zero, Ng=zero,
                Ns=jnp.where(raw_entry.Ns > 0.0, raw_entry.Ns, 0.0)), storage)
            ppt = {key: none for key in ("rain", "snow", "graupel", "ice", "cloudw")}
            if return_radar_context:
                return out, ppt, (out.qv, jnp.zeros_like(raw_entry.qg, dtype=jnp.float32))
            return out, ppt

        return jax.lax.cond(_any(valid & micro), lambda: body(
            state, dt, debug, sediment=sediment, raw_vapor=raw_vapor,
            return_radar_context=return_radar_context), skipped)

    env["_thompson_source_sink_body"] = source_sink


def _active_table_operands():
    """GPUWRF_THOMPSON_TABLE_ARGS scope (physics.thompson_table_operands); None with the flag off."""
    from gpuwrf.physics.thompson_table_operands import active_operands, expected_cold_type
    operands = active_operands()
    if operands is not None and type(operands.cold) is not expected_cold_type():
        raise ValueError("Thompson table operands were bound for another GPUWRF_THOMPSON_MIXED_PHASE_WRF mode")
    return operands
