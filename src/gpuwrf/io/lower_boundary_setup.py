"""Host reader for native auxinput4 SST and its WRF alarm schedule."""

from datetime import timedelta
from fractions import Fraction
from pathlib import Path

import numpy as np

from gpuwrf.io.auxiliary_time import match_alarm_records, parse_auxiliary_times, record_selection


def _aux4_time_value(controls, key, index):
    """Auxinput4 timing arrays keep the WRF Registry zero for unwritten domains."""
    value = controls.get(key)
    if isinstance(value, (tuple, list)):
        value = value[index] if index < len(value) else None
    elif index != 0:
        value = None
    return 0 if value is None else int(value)


def _aux4_offset(controls, name, index):
    key = f"auxinput4_{name}"
    minutes = _aux4_time_value(controls, f"{key}_m", index) or _aux4_time_value(controls, key, index)
    return 60 * minutes + sum(
        factor * _aux4_time_value(controls, f"{key}_{unit}", index)
        for unit, factor in (("d", 86400), ("h", 3600), ("s", 1))
    )


def load_checked_lower_boundary(run_dir, namelist, domain, *, run_start, dt_s, shape, run_seconds):
    """Bind the selected aux4 fields to the exact alarm entries before stepping."""
    from gpuwrf.io.lower_boundary import Dataset, LowerBoundary, _domain_value
    import jax.numpy as jnp

    index = int(domain[1:]) - 1
    physics = namelist.get("physics", {})
    enabled = int(_domain_value(physics, "sst_update", index, 0))
    if enabled == 0:
        return None
    if enabled != 1:
        raise ValueError(f"{domain}: sst_update must be 0 or 1")
    controls = namelist.get("time_control", {})
    if int(_domain_value(controls, "io_form_auxinput4", index, 0)) != 2:
        raise ValueError(f"{domain}: sst_update=1 requires io_form_auxinput4=2 (NetCDF)")
    if int(_domain_value(physics, "sf_lake_physics", index, 0)):
        raise ValueError(f"{domain}: aux4 SST with lake physics is not wired")
    if _aux4_offset(controls, "begin", index) or _aux4_time_value(controls, "auxinput4_begin_y", index):
        raise ValueError(f"{domain}: delayed auxinput4_begin is unsupported by SST setup, which requires a step 0 read")
    if _aux4_time_value(controls, "auxinput4_end_y", index):
        raise ValueError(f"{domain}: auxinput4_end_y is unsupported by SST setup")
    interval = _aux4_offset(controls, "interval", index)
    if interval == 0 and index > 0:
        # WRF uses a padding interval for an unspecified nest cadence.
        return None
    if interval <= 0:
        raise ValueError(f"{domain}: sst_update=1 requires a positive auxinput4 interval")
    cutoff = _aux4_offset(controls, "end", index) or None
    template = str(_domain_value(controls, "auxinput4_inname", 0, "wrflowinp_d<domain>"))
    filename = template.replace("<domain>", f"{index + 1:02d}")
    if "<" in filename:
        raise ValueError(f"{domain}: unresolved auxinput4 filename {filename!r}")
    path = Path(run_dir) / filename
    start = run_start.replace(tzinfo=None)
    dt = dt_s if isinstance(dt_s, Fraction) else Fraction(str(dt_s))
    horizon = Fraction(str(run_seconds)) if run_seconds is not None else None
    with Dataset(path, "r") as ds:
        times = parse_auxiliary_times(ds)
        if cutoff is None and horizon is not None and times and dt > 0 and interval % dt == 0 and all(
            stamp == start + timedelta(seconds=i * interval) for i, stamp in enumerate(times)
        ):
            # Preserve resident operands for regular unbounded WN3 files,
            # including the validated terminal row outside the solve horizon.
            horizon = max(horizon, (len(times) - 1) * interval + dt)
        steps, indices = match_alarm_records(
            path, "auxinput4", times, run_start=start, dt_s=dt,
            interval_s=interval, end_s=cutoff, run_seconds=horizon,
        )
        if not steps:
            raise ValueError(f"{path}: run reads no auxinput4 records")
        selection = record_selection(indices)
        fields = []
        expected_shape = (len(indices), *shape)
        for key in ("SST", "SEAICE", "VEGFRA", "ALBBCK"):
            raw = np.ma.asarray(ds[key][selection])
            if np.ma.getmaskarray(raw).any():
                raise ValueError(f"{path}: {key} contains missing data")
            with np.errstate(over="ignore", invalid="ignore"):
                array = np.asarray(raw, dtype=np.float32)
            if array.shape != expected_shape or not np.isfinite(array).all():
                raise ValueError(f"{path}: {key} must be finite {expected_shape}, got {array.shape}")
            if key == "SEAICE" and np.any(array != 0):
                raise ValueError(f"{path}: nonzero SEAICE needs the unimplemented prognostic ice tile")
            fields.append(jnp.asarray(array))
    return LowerBoundary(jnp.asarray(steps, dtype=jnp.int32), *fields)
