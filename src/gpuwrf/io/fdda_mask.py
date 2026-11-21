"""Host admission for an issue-bound, root-grid FDDA support asset."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np


_SCHEMA = "gpuwrf.fdda_mask.v1"
_FIELDS = {
    "schema", "run_start_utc", "issue_utc", "available_utc", "source",
    "inflow_weight", "zi_msl_m", "taper_depth_m", "nest_buffer_root_cells",
}


def _grid_value(section, key, index=0, default=None):
    value = section.get(key, default)
    if isinstance(value, (list, tuple)):
        return value[index] if index < len(value) else default
    return value if index == 0 else default


def _exclude_edges(weight, namelist, buffer):
    """Apply the root outer ring and every declared descendant's projected edge buffer."""

    ny, nx = weight.shape
    bdy = namelist.get("bdy_control", {})
    ring = max(1, int(_grid_value(bdy, "spec_bdy_width", default=5)),
               int(_grid_value(bdy, "spec_zone", default=1)) + int(_grid_value(bdy, "relax_zone", default=4)))
    weight[:ring] = weight[-ring:] = 0
    weight[:, :ring] = weight[:, -ring:] = 0

    domains = namelist.get("domains", {})
    n = int(domains.get("max_dom", 1))
    grids = {1: (0.0, 0.0, 1.0, nx, ny)}
    x = np.arange(nx)[None, :] + 0.5
    y = np.arange(ny)[:, None] + 0.5
    # Include every root mass cell that touches the buffer around a nest edge.
    padding = buffer + 0.5
    for domain in range(2, n + 1):
        try:
            index = domain - 1
            parent, ratio, i, j, e_we, e_sn = (
                int(_grid_value(domains, key, index)) for key in
                ("parent_id", "parent_grid_ratio", "i_parent_start", "j_parent_start", "e_we", "e_sn")
            )
            px, py, step, pnx, pny = grids[parent]
            if (min(ratio, i, j, e_we - 1, e_sn - 1) < 1 or (e_we - 1) % ratio
                    or (e_sn - 1) % ratio or i - 1 + (e_we - 1) // ratio > pnx
                    or j - 1 + (e_sn - 1) // ratio > pny):
                raise ValueError("nest footprint must lie inside its parent grid")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"masked grid FDDA needs valid nest geometry for d{domain:02d}") from exc
        left, bottom, child_step = px + (i - 1) * step, py + (j - 1) * step, step / ratio
        right, top = left + (e_we - 1) * child_step, bottom + (e_sn - 1) * child_step
        grids[domain] = (left, bottom, child_step, e_we - 1, e_sn - 1)

        within = ((left - padding <= x) & (x <= right + padding)
                  & (bottom - padding <= y) & (y <= top + padding))
        interior = ((left + padding < x) & (x < right - padding)
                    & (bottom + padding < y) & (y < top - padding))
        weight[within & ~interior] = 0


def ne_inflow_support(namelist, shape):
    """Root north/east 12-cell belt, tapered across its innermost four cells."""

    ny, nx = shape
    north = np.arange(ny - 1, -1, -1)[:, None]
    east = np.arange(nx - 1, -1, -1)[None, :]
    distance = np.minimum(north, east)
    support = np.clip((12 - distance) * 0.25, 0.0, 1.0).astype(np.float32)
    _exclude_edges(support, namelist, buffer=1)
    return support


def _utc(value):
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def read_mask(run_dir, filename, namelist, run_start, shape):
    """Return resolved FP32 host arrays for one run. All case I/O stays at admission."""

    path = Path(run_dir) / filename
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or set(data) != _FIELDS or data["schema"] != _SCHEMA:
            raise ValueError(f"expected exactly the {_SCHEMA} fields")
        start = run_start.replace(tzinfo=timezone.utc) if run_start.tzinfo is None else run_start
        if _utc(data["run_start_utc"]) != start or not (
                _utc(data["available_utc"]) <= _utc(data["issue_utc"]) <= start):
            raise ValueError("case start or issue/availability chronology differs")
        if not isinstance(data["source"], str) or not data["source"].strip():
            raise ValueError("source must identify the issue-available mask inputs")

        support = np.asarray(data["inflow_weight"])
        zi = np.asarray(data["zi_msl_m"])
        for name, value in (("inflow_weight", support), ("zi_msl_m", zi)):
            if value.shape != shape or value.dtype.kind not in "iuf" or not np.isfinite(value).all():
                raise ValueError(f"{name} must be a finite numeric array with root mass shape {shape}")
        if np.any((support < 0) | (support > 1)):
            raise ValueError("inflow_weight must be in [0, 1]")
        if np.any(np.abs(zi) > np.finfo(np.float32).max):
            raise ValueError("zi_msl_m must be representable in REAL4")
        depth = data["taper_depth_m"]
        if type(depth) not in (int, float) or not np.finfo(np.float32).tiny <= depth <= np.finfo(np.float32).max:
            raise ValueError("taper_depth_m must be positive and representable in REAL4")
        buffer = data["nest_buffer_root_cells"]
        if type(buffer) is not int or buffer < 1:
            raise ValueError("nest_buffer_root_cells must be a positive integer")

        support = support.astype(np.float32)
        _exclude_edges(support, namelist, buffer)
        return support, zi.astype(np.float32), np.float32(1.0 / depth)
    except (OSError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"d01: invalid masked grid FDDA asset {path}: {exc}") from exc
