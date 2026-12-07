"""Host reader for native auxinput4 SST and its WRF alarm schedule."""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from fractions import Fraction
import hashlib
import os
from pathlib import Path

import numpy as np

from gpuwrf.io.auxiliary_time import match_alarm_records, parse_auxiliary_times, record_selection


def _file_stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True)
class LowerBoundarySource:
    """Read-time content and file identity for a checkpointed surface input."""

    path: Path
    stamp: tuple[int, ...] | None
    sha256: str | None

    def verify(self):
        try:
            stamp = _file_stamp(self.path.stat())
        except FileNotFoundError:
            stamp = None
        if stamp != self.stamp:
            raise ValueError(f"{self.path}: surface input changed after its checkpoint binding")


@contextmanager
def _checkpoint_input(path, sources, key, *, optional=False):
    """Keep the hashed descriptor open until the decoder closes."""
    if sources is None:
        yield path
        return
    try:
        stream = path.open("rb")
    except FileNotFoundError:
        if not optional:
            raise
        sources[key] = LowerBoundarySource(path, None, None)
        yield path
        return
    with stream:
        fd = stream.fileno()
        stamp = _file_stamp(os.fstat(fd))
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        if not optional:
            stream.seek(0)
            # Keep the descriptor alive through NetCDF close, even if an
            # ancestor of the configured path is renamed during the open.
            fd_path = Path(f"/proc/self/fd/{fd}")
            if not fd_path.exists():
                fd_path = Path(f"/dev/fd/{fd}")
            yield fd_path
        else:
            yield path
        if stamp != _file_stamp(os.fstat(fd)):
            raise ValueError(f"{path}: surface input changed while reading for checkpoint")
    sources[key] = LowerBoundarySource(path, stamp, digest.hexdigest())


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


def lower_boundary_path(run_dir, namelist, domain):
    controls = namelist.get("time_control", {})
    template = str(_value(controls, "auxinput4_inname", 0, "wrflowinp_d<domain>"))
    filename = template.replace("<domain>", domain[1:])
    if "<" in filename:
        raise ValueError(f"{domain}: unresolved auxinput4 filename {filename!r}")
    return Path(run_dir) / filename


def _read_fields(ds, path, keys, selection, expected_shape):
    fields = []
    for key in keys:
        raw = np.ma.asarray(ds[key][selection])
        if np.ma.getmaskarray(raw).any():
            raise ValueError(f"{path}: {key} contains missing data")
        with np.errstate(over="ignore", invalid="ignore"):
            array = np.asarray(raw, dtype=np.float32)
        if array.shape != expected_shape or not np.isfinite(array).all():
            raise ValueError(f"{path}: {key} must be finite {expected_shape}, got {array.shape}")
        if key == "SEAICE" and np.any(array != 0):
            raise ValueError(f"{path}: nonzero SEAICE needs the unimplemented prognostic ice tile")
        fields.append(array)
    return fields


# WRF reads LAI (Registry i0124) at every auxinput4 alarm into the Noah-MP in/out
# XLAIXY. Dynamic vegetation (dveg 2/5/6, module_sf_noahmplsm.F:1016) carries that
# value through the LSM call until CARBON recomputes it; the port does not apply
# the overwrite yet (v0.5.4 fidelity backlog), so these cases are refused.
# The crop model does the same on cropland under every dveg: PHENOLOGY is skipped
# there (:1295) and CARBON_CROP recomputes the LAI after the call (:1032).
PROGNOSTIC_LAI_DVEG = (2, 5, 6)


def _prognostic_lai(namelist, dveg):
    """The Noah-MP setting that keeps an aux4-read LAI through the LSM call, or None."""
    if dveg in PROGNOSTIC_LAI_DVEG:
        return f"dveg={dveg} (dynamic vegetation)"
    if int(_value(namelist.get("noah_mp") or {}, "opt_crop", 0, 0)) > 0:
        return "opt_crop=1 (crop model, on cropland)"
    return None


def _prognostic_lai_refusal(domain, filename, setting):
    return (f"{domain}: {filename} carries LAI and Noah-MP {setting} would take it "
            "at every auxinput4 read in WRF. This release does not apply that overwrite (planned for "
            "v0.5.4), so the case is refused instead of running differently from WRF. Run it with "
            f"CPU-WRF, or remove LAI from {filename} so that no read overwrites the dynamic LAI")


def _seam_refusal(domain, reasons):
    return (f"{domain}: {' and '.join(reasons)} needs the aux4-active program, which v0.5.3 qualified "
            "under strict E41 only on a 9 km specified root with the root Noah seam active "
            "(GPUWRF_ROOT_NOAH_SEAM, more than 4096 columns). This domain does not qualify, so the case "
            "is refused instead of running unqualified. Run it with CPU-WRF.")


def _dveg(namelist):
    return int(_value(namelist.get("noah_mp") or {}, "dveg", 0, 4))


def _value(values, name, index, default=None):
    """JAX-free lower_boundary._domain_value for the pre-JAX admission."""
    value = values.get(name, default)
    if isinstance(value, (tuple, list)):
        value = value[min(index, len(value) - 1)] if value else default
    return default if value is None else value


def root_seam_admissible(namelist, native_root):
    """Pre-JAX image of operational_mode._use_root_noah_seam for the root.

    Conservative: the loader re-checks the real predicate on the built
    OperationalNamelist, so a mismatch can only refuse, never admit.
    """
    try:
        from gpuwrf.kernels import layout_pin
    except ImportError:
        return False
    if not native_root or not getattr(layout_pin, "ROOT_NOAH_SEAM", False):
        return False
    domains = namelist.get("domains", {})
    try:
        dx, dy = float(_value(domains, "dx", 0)), float(_value(domains, "dy", 0))
        columns = (int(_value(domains, "e_we", 0)) - 1) * (int(_value(domains, "e_sn", 0)) - 1)
    except (TypeError, ValueError):
        return False
    return dx == dy == 9000.0 and columns > layout_pin.SMALL_GRID_COLUMNS


def aux4_seam_preflight(run_dir, namelist, domains, *, root_seam):
    """Host-only pre-JAX admission of the aux4-active path (rnd 28.11, option a, condition 3).

    Delayed auxinput4_begin and prescribed aux4 LAI (Noah-MP dveg 7/8/9 with LAI
    in the file) run only on the root with the root Noah seam active; every
    other domain stays fail-closed. sst_update=0 and nests without an aux4
    interval read no auxinput4 file, as in WRF; a missing file is left to the loader.
    """
    from gpuwrf.io.netcdf_lock import Dataset

    physics = namelist.get("physics", {})
    controls = namelist.get("time_control", {})
    for domain in domains:
        index = int(domain[1:]) - 1
        if int(_value(physics, "sst_update", index, 0)) != 1:
            continue
        reasons = []
        if _aux4_offset(controls, "begin", index) or _aux4_time_value(controls, "auxinput4_begin_y", index):
            reasons.append("delayed auxinput4_begin")
        elif _aux4_offset(controls, "interval", index) == 0 and index > 0:
            continue
        dveg = _dveg(namelist)
        prognostic = _prognostic_lai(namelist, dveg)
        if int(_value(physics, "sf_surface_physics", index, 0)) == 4 and (prognostic or dveg in (7, 8, 9)):
            path = lower_boundary_path(run_dir, namelist, domain)
            if path.is_file():
                with Dataset(path, "r") as ds:
                    lai = "LAI" in ds.variables
                if lai and prognostic:
                    raise ValueError(_prognostic_lai_refusal(domain, path.name, prognostic))
                if lai:
                    reasons.append("prescribed aux4 LAI (Noah-MP dveg 7/8/9)")
        if reasons and not (index == 0 and root_seam):
            raise ValueError(_seam_refusal(domain, reasons))


def load_checked_lower_boundary(run_dir, namelist, domain, *, run_start, dt_s, shape, run_seconds,
                                checkpoint_sources=None, seam_active=False):
    """Bind the selected aux4 fields to the exact alarm entries before stepping.

    The aux4-active path (delayed begin or prescribed LAI) is admitted only when
    the caller proves the root Noah seam is active for this domain
    (operational_mode._use_root_noah_seam); otherwise it is refused (fail-closed).
    """
    from gpuwrf.io.lower_boundary import (
        AUX4_FIELDS, Dataset, DelayedLowerBoundary, DelayedLowerBoundaryWithLAI,
        LowerBoundary, LowerBoundaryWithLAI, _domain_value,
    )
    import jax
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
    begin = _aux4_offset(controls, "begin", index)
    if begin < 0 or _aux4_time_value(controls, "auxinput4_begin_y", index):
        raise ValueError(f"{domain}: auxinput4_begin must be a nonnegative offset in days or smaller units")
    if _aux4_time_value(controls, "auxinput4_end_y", index):
        raise ValueError(f"{domain}: auxinput4_end_y is unsupported by SST setup")
    interval = _aux4_offset(controls, "interval", index)
    if interval == 0 and index > 0:
        # WRF uses a padding interval for an unspecified nest cadence.
        return None
    if interval <= 0:
        raise ValueError(f"{domain}: sst_update=1 requires a positive auxinput4 interval")
    cutoff = _aux4_offset(controls, "end", index) or None
    path = lower_boundary_path(run_dir, namelist, domain)
    start = run_start.replace(tzinfo=None)
    dt = dt_s if isinstance(dt_s, Fraction) else Fraction(str(dt_s))
    horizon = Fraction(str(run_seconds)) if run_seconds is not None else None
    if dt <= 0:
        raise ValueError(f"{domain}: auxinput4 timestep must be positive")
    first_entry = -(-begin // dt) * dt
    no_read = begin > 0 and ((horizon is not None and first_entry >= horizon)
                             or (cutoff is not None and first_entry > cutoff))
    # A prefix that ends before the first alarm binds the same forcing content
    # as its extension. Only checkpointed runs need this whole-file identity.
    sources = {} if checkpoint_sources is not None else None
    keys = AUX4_FIELDS
    steps, fields = (), ()
    with _checkpoint_input(path, sources, f"auxinput4:{domain}", optional=no_read) as read_path:
        if not no_read:
            with Dataset(read_path, "r") as ds:
                times = parse_auxiliary_times(ds)
                if begin == 0 and cutoff is None and horizon is not None and times and interval % dt == 0 and all(
                    stamp == start + timedelta(seconds=i * interval) for i, stamp in enumerate(times)
                ):
                    # Preserve resident operands for regular unbounded WN3 files,
                    # including the validated terminal row outside the solve horizon.
                    horizon = max(horizon, (len(times) - 1) * interval + dt)
                steps, indices = match_alarm_records(
                    path, "auxinput4", times, run_start=start, dt_s=dt, interval_s=interval,
                    begin_s=begin, end_s=cutoff, run_seconds=horizon,
                )
                if not steps:
                    raise ValueError(f"{path}: run reads no auxinput4 records")
                dveg = int(_domain_value(namelist.get("noah_mp") or {}, "dveg", 0, 4))
                noahmp = int(_domain_value(physics, "sf_surface_physics", index, 0)) == 4
                prognostic = _prognostic_lai(namelist, dveg)
                if noahmp and prognostic and "LAI" in ds.variables:
                    raise ValueError(_prognostic_lai_refusal(domain, path.name, prognostic))
                if noahmp and dveg in (7, 8, 9) and "LAI" in ds.variables:
                    keys = (*keys, "LAI")
                fields = _read_fields(ds, path, keys, record_selection(indices), (len(indices), *shape))
    if begin:
        initial_path = Path(run_dir) / f"wrfinput_{domain}"
        with _checkpoint_input(initial_path, sources, initial_path.name) as read_path, Dataset(read_path, "r") as ds:
            initial = _read_fields(ds, initial_path, AUX4_FIELDS[:3], slice(0, 1), (1, *shape))
        # No aux read on the prelude row. The time marker keeps the existing
        # window ABI and excludes the placeholders from history and LAI updates.
        initial.extend(np.zeros((1, *shape), np.float32) for _ in keys[3:])
        fields = ([np.concatenate((seed, forced), axis=0) for seed, forced in zip(initial, fields, strict=True)]
                  if steps else initial)
        steps = (-1, *steps)
    if begin:
        kind = DelayedLowerBoundaryWithLAI if "LAI" in keys else DelayedLowerBoundary
    else:
        kind = LowerBoundaryWithLAI if "LAI" in keys else LowerBoundary
    if kind is not LowerBoundary and not seam_active:
        raise ValueError(_seam_refusal(domain, [r for r, on in (
            ("delayed auxinput4_begin", bool(begin)),
            ("prescribed aux4 LAI (Noah-MP dveg 7/8/9)", "LAI" in keys)) if on]))
    if checkpoint_sources is not None:
        for source in sources.values():
            source.verify()
        checkpoint_sources.update(sources)
    # The record count varies with the input horizon. A Python tuple passed to
    # jnp.asarray traces a separate identity conversion for each record count.
    activation_steps = jax.device_put(np.asarray(steps, dtype=np.int32))
    return kind(activation_steps, *(jnp.asarray(a) for a in fields))
