"""v0.6.2 Fix D1: post-microphysics pressure re-diagnosis (WRF solve_em.F:4185-4204).

Default ON (GPUWRF_POST_MP_PRESSURE_REFRESH unset or != "0"); =0 restores v0.6.1.
Excludes spec_zone on specified or nested domains (periodic_x leaves x unclipped),
refreshes relax zone 1..4 and interior, and accepts carry.muts for H1 coordination.
"""
from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

REPO = Path(__file__).resolve().parents[2]


def test_d1_flag_registered_and_on_by_default() -> None:
    from gpuwrf.runtime import aot_cheap_key
    from gpuwrf.runtime import operational_mode as om

    assert ("gpuwrf.runtime.operational_mode", "_POST_MP_PRESSURE_REFRESH") in aot_cheap_key.IMPORT_TIME_ENV_CONSTANTS
    value = os.environ.get("GPUWRF_POST_MP_PRESSURE_REFRESH")
    assert om._POST_MP_PRESSURE_REFRESH is (value != "0")
    assert 'os.environ.get("GPUWRF_POST_MP_PRESSURE_REFRESH", "1") != "0"' in inspect.getsource(om)
    src = inspect.getsource(om._physics_boundary_step_in_window)
    assert "_refresh_grid_p_after_microphysics(" in src
    assert "muts=carry.muts" in src
    # Must sit after _apply_post_rk_microphysics and before apply_lateral_boundaries.
    assert src.index("_apply_post_rk_microphysics(") < src.index("_refresh_grid_p_after_microphysics(") < src.index("apply_lateral_boundaries(")


def test_d1_interior_mask_matches_solve_em_f_for_all_bdy_modes() -> None:
    from gpuwrf.runtime import operational_mode as om

    def _nl(bc_type: str, *, specified: bool = False, nested: bool = False, sz: int = 1, periodic_x: bool = False):
        bc = SimpleNamespace(
            source="wrfbdy" if specified else ("nested" if nested else None),
            type=bc_type,
            periodic_x=periodic_x,
        )
        bcfg = SimpleNamespace(
            spec_zone=sz,
            spec_bdy_width=5,
            nested_frozen_wrf_boundary_bundle=nested,
            force_geopotential=specified,
        )
        return SimpleNamespace(
            grid=SimpleNamespace(bc=bc),
            boundary_config=bcfg,
            run_boundary=specified or nested,
            specified_bdy_cadence=specified,
        )

    ny, nx = 10, 12
    # 1. Specified root d01 (sz=1, periodic_x=False): excludes ring 0 only; relax rings 1..4 are True.
    m_spec = np.asarray(om._post_mp_pressure_interior_mask(_nl("specified", specified=True, sz=1), ny, nx))
    assert m_spec.shape == (ny, nx)
    assert not m_spec[0, :].any() and not m_spec[-1, :].any() and not m_spec[:, 0].any() and not m_spec[:, -1].any()
    assert m_spec[1:-1, 1:-1].all()
    assert m_spec[1, 1] and m_spec[4, 4]  # relax zone 1..4 IS refreshed (WRF solve_em.F:4189-4193)

    # 2. Nested child d02/d03 (sz=1, periodic_x=False): same WRF spec_zone=1 exclusion.
    m_nest = np.asarray(om._post_mp_pressure_interior_mask(_nl("nested", nested=True, sz=1), ny, nx))
    assert np.array_equal(m_nest, m_spec)

    # 3. Specified + periodic_x=True (sz=1): x unclipped (0..nx-1), y excludes ring 0.
    m_px = np.asarray(om._post_mp_pressure_interior_mask(_nl("specified", specified=True, sz=1, periodic_x=True), ny, nx))
    assert not m_px[0, :].any() and not m_px[-1, :].any()
    assert m_px[1:-1, :].all()
    assert m_px[1:-1, 0].all() and m_px[1:-1, -1].all()

    # 4. Non-specified / non-nested (periodic/open, sz=0): None (full domain).
    assert om._post_mp_pressure_interior_mask(_nl("periodic"), ny, nx) is None


def test_d1_opt_out_and_default_on_subprocesses() -> None:
    def _probe(flag: str | None) -> bool:
        env = {k: v for k, v in os.environ.items() if k != "GPUWRF_POST_MP_PRESSURE_REFRESH"}
        env.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO / "src"))
        if flag is not None:
            env["GPUWRF_POST_MP_PRESSURE_REFRESH"] = flag
        cp = subprocess.run(
            [sys.executable, "-B", "-c", "import json; from gpuwrf.runtime import operational_mode as om; print(json.dumps(bool(om._POST_MP_PRESSURE_REFRESH)))"],
            env=env, check=True, capture_output=True, text=True, timeout=120,
        )
        return bool(json.loads(cp.stdout.strip().splitlines()[-1]))

    assert _probe(None) is True
    assert _probe("1") is True
    assert _probe("0") is False
