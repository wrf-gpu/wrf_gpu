"""Host-side namelist locks: refuse namelists the GPU port would run differently from WRF.

Fidelity audit evidence-433e1dd668 (findings EVIDENCE-433E1DD668-03..08, v0.6.0 release notes).  Each rule below is a case where
the port either silently substituted a different value for an omitted key, or
silently ignored an explicit value it does not bind.  The locks refuse those
namelists before any JAX work, with a message that names the WRF behaviour.

Host admission only: this module is imported by ``cli.py`` and
``integration/nested_pipeline.py`` (both outside the AOT trace closure,
``runtime/aot_cheap_key._trace_reachable_source_files``) and must NOT be imported
by any traced module, so it never changes a program or an AOT key.  Pure Python,
no JAX, no file IO: it reads the already parsed namelist mapping (CLI one-item
lists and Gen2Run scalars are both accepted).
"""
from __future__ import annotations

from typing import Any, Mapping

#: Explicit keys the port does not bind and runs at one fixed value (EVIDENCE-433E1DD668-05/06/07).
#: (group, key) -> (value the port runs, port behaviour, WRF reference)
FIXED_KEYS: dict[tuple[str, str], tuple[Any, str]] = {
    ("domains", "interp_method_type"): (
        2, "the port interpolates nests with SINT only (nesting/interp.py; WRF share/interp_fcn.F:14-120)"),
    ("bdy_control", "spec_exp"): (
        0.0, "the port's lateral relaxation has no exponential ramp (coupling/boundary_apply.py "
             "BoundaryConfig.spec_exp=0; WRF start_em.F:351 lbc_fcx_gcx)"),
    ("bdy_control", "spec_bdy_width"): (
        5, "the port's root boundary zone is 5 rows (coupling/boundary_apply.py BoundaryConfig; "
           "WRF module_first_rk_step_part1.F:251 reads the namelist width)"),
    ("domains", "use_adaptive_time_step"): (
        False, "the port integrates with the fixed namelist time_step only (WRF adapt_timestep_em.F)"),
}

#: Characters ignored in Fortran logical text (dot and blank).
_LOGICAL_PUNCT = str.maketrans("", "", ". ")


def _values(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _group(namelist: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    group = namelist.get(name)
    return group if isinstance(group, Mapping) else {}


def _has(namelist: Mapping[str, Any], group: str, key: str) -> bool:
    return any(str(k).lower() == key for k in _group(namelist, group))


def _get(namelist: Mapping[str, Any], group: str, key: str) -> Any:
    for k, v in _group(namelist, group).items():
        if str(k).lower() == key:
            return v
    return None


def _same(value: Any, fixed: Any) -> bool:
    if isinstance(fixed, bool) or isinstance(value, bool):
        if isinstance(value, str):
            # Fortran logical text (.true./T/.false./F): drop dots and blanks, then compare.
            return value.translate(_LOGICAL_PUNCT).lower() in (("true", "t") if fixed else ("false", "f"))
        return bool(value) == bool(fixed)
    try:
        return float(value) == float(fixed)
    except (TypeError, ValueError):
        return False


def namelist_lock_refusals(
    namelist: Mapping[str, Any], domains: tuple[str, ...], *, feedback: bool | None = None
) -> list[str]:
    """Return one message per refused setting (empty list = admitted).

    ``domains`` are the domains of this run (``d01``..).  ``feedback`` is an explicit
    run-level choice (CLI ``--feedback`` or ``NestedPipelineConfig.feedback``); ``None``
    means the run takes it from the namelist.
    """

    errors: list[str] = []
    nested = len(domains) > 1

    # EVIDENCE-433E1DD668-03: omitted feedback. WRF Registry default feedback=1 (two-way); the port would run one-way.
    if nested and feedback is None and not _has(namelist, "domains", "feedback"):
        errors.append(
            "&domains feedback is omitted: WRF's default is feedback=1 (two-way nesting), but the GPU port "
            "would run one-way (feedback=0). Set feedback explicitly in &domains (0 = one-way, 1 = two-way).")

    # EVIDENCE-433E1DD668-04: WRF fills unset children from d01 and treats an unset d01 as fatal.
    for key in ("diff_opt", "km_opt"):
        given = _values(_get(namelist, "dynamics", key))
        root = given[0] if given else None
        if root in (None, -1):
            errors.append(
                f"&dynamics {key} is omitted or unset for d01: WRF stops with 'Both km_opt and diff_opt need to be set' "
                f"(share/module_check_a_mundo.F:316-325), the GPU port would run without explicit diffusion. "
                f"Set diff_opt and km_opt for every domain.")
            continue
        for index, value in enumerate(given[1:len(domains)], start=2):
            if value in (None, -1):
                port_value = 0 if value is None else value
                if not _same(port_value, root):
                    errors.append(
                        f"&dynamics {key} is unset for d{index:02d}: WRF inherits the d01 value {root!r} "
                        f"(module_check_a_mundo.F:291-311), the GPU port would use {port_value!r}. "
                        f"Give one value per domain.")
                    break
        else:
            # For a short list the port repeats the last slot (a null slot leaves its default of 0).
            last = 0 if given[-1] is None else given[-1]
            if len(given) < len(domains) and not _same(last, root):
                errors.append(
                    f"&dynamics {key} lists {len(given)} value(s) for {len(domains)} domains: WRF fills the "
                    f"missing domains with the d01 value {root!r} (module_check_a_mundo.F:291-311), the "
                    f"GPU port would use {last!r} from the last slot. Give one value per domain.")

    # EVIDENCE-433E1DD668-04 (same class): omitted interval_seconds. (An omitted num_soil_layers is NOT refused: WRF
    # sets it from sf_surface_physics in module_check_a_mundo.F:3566-3594, as the port takes it from the input.)
    if not _has(namelist, "time_control", "interval_seconds"):
        errors.append(
            "&time_control interval_seconds is omitted: WRF's default is 10800 s, the GPU port would assume "
            "21600 s for the wrfbdy tendencies. Set interval_seconds to the wrfbdy record interval.")
    # EVIDENCE-433E1DD668-05/06/07: explicit values of keys the port does not bind.
    for (group, key), (runs, why) in FIXED_KEYS.items():
        if not _has(namelist, group, key):
            continue
        bad = [v for v in _values(_get(namelist, group, key)) if not _same(v, runs)]
        if bad:
            errors.append(f"&{group} {key}={bad[0]!r}: not honoured -- {why}. Remove the key or set {runs!r} instead")

    # EVIDENCE-433E1DD668-08: hypsometric_opt belongs to &domains (WRF fails to read it from &dynamics). The general
    # honour report already refuses a non-2 &domains value and an unknown &dynamics key; this lock makes
    # the feedback path independent of nesting_options.admit_feedback's &dynamics lookup.
    if _has(namelist, "dynamics", "hypsometric_opt"):
        errors.append(
            "&dynamics hypsometric_opt: WRF reads hypsometric_opt from &domains only (a &dynamics entry is a "
            "namelist read error in WRF). Move it to &domains.")
    if _has(namelist, "domains", "hypsometric_opt"):
        bad = [v for v in _values(_get(namelist, "domains", "hypsometric_opt")) if not _same(v, 2)]
        if bad:
            errors.append(
                f"&domains hypsometric_opt={bad[0]!r}: the GPU port runs hypsometric_opt=2 only "
                "(also on the two-way feedback path).")
    return errors


def require_namelist_locks(
    namelist: Mapping[str, Any], domains: tuple[str, ...], *, feedback: bool | None = None
) -> None:
    """Raise ``ValueError`` listing every refused setting (pre-JAX)."""

    errors = namelist_lock_refusals(namelist, domains, feedback=feedback)
    if errors:
        raise ValueError(
            "namelist.input selects settings the GPU port would run differently from WRF (evidence-433e1dd668 locks):\n  - "
            + "\n  - ".join(errors))
