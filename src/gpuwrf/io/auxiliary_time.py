"""Host-side WRF fixed-step auxiliary alarm and exact record matching."""

from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Sequence


def parse_auxiliary_times(dataset) -> list[datetime]:
    from netCDF4 import chartostring

    return [datetime.strptime(str(t), "%Y-%m-%d_%H:%M:%S") for t in chartostring(dataset["Times"][:])]


def match_alarm_records(
    path: Path, stream: str, times: Sequence[datetime], *, run_start: datetime,
    dt_s: Fraction | int, interval_s: int, run_seconds: Fraction | int | None,
    end_s: int | None = None,
    begin_s: int = 0,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return zero-based solve entries and file indices in WRF read order.

    set_timekeeping starts a zero-begin alarm ringing. ESMF_ClockAdvance
    advances the repeating alarm by its interval and tests StopTime against
    the actual clock. input_wrf then walks forward to the exact Times match.
    With no run length or cutoff, validate through the file's last label.
    """
    if not isinstance(dt_s, (int, Fraction)):
        raise TypeError(f"{stream}: the alarm matcher requires an exact timestep")
    if dt_s <= 0 or interval_s <= 0:
        raise ValueError(f"{stream}: timestep and interval must be positive")
    start = run_start.replace(tzinfo=None)
    microsecond = timedelta(microseconds=1)
    offsets = [Fraction((time - start) // microsecond, 1_000_000) for time in times]
    last_label = max(begin_s, max(offsets, default=begin_s))

    steps = []
    indices = []
    cursor = 0
    step = -1
    alarm = Fraction(begin_s)
    while run_seconds is not None or end_s is not None or alarm <= last_label:
        step = max(step + 1, -(-alarm // dt_s))
        entry = step * dt_s
        if (end_s is not None and entry > end_s) or (run_seconds is not None and entry >= run_seconds):
            break
        while cursor < len(offsets) and offsets[cursor] != entry:
            cursor += 1
        if cursor == len(offsets):
            domain_time = start + timedelta(seconds=float(entry))
            raise ValueError(
                f"WRF FATAL: Could not find matching time in input file {path} ({stream}). "
                f"Time on domain: {domain_time.isoformat(sep='_')} "
                f"(step {step}, {entry} s from start, scheduled alarm {alarm} s)"
            )
        # A delayed first ring anchors repeats at the time it actually rang.
        # Repeating rings themselves always advance by the configured interval.
        alarm = (entry if not steps else alarm) + interval_s
        steps.append(step)
        indices.append(cursor)
        cursor += 1
    return tuple(steps), tuple(indices)


def record_selection(indices: tuple[int, ...]) -> slice | list[int]:
    """Use a contiguous NetCDF read for an ordinary file and gather after skips."""
    first = indices[0]
    stop = first + len(indices)
    return slice(first, stop) if indices[-1] == stop - 1 else list(indices)
