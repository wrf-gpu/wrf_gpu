"""evidence-ff4d3e6456 #1: GPUWRF_MCICA_FUSED_MASK — McICA draws + icld=2 chain + threshold in one lane kernel.

CPU interpret mode (shapes with ncol*ng % 128 == 0: the released lane kernel's interpret mode aliases masked
tail lanes, see rad_mcica._random_values). Gates: mask bytes equal to the released chain on the same draws
for LW (ng 140, first 151) and SW (ng 112, first 2), icld=1 and icld=2, including the released public
functions with the lane kernel forced on; a chain mutant (no maximum overlap) is detected.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gpuwrf.kernels import rad_mcica as mc


def _inputs(ncol, nlay, seed=0):
    rng = np.random.default_rng(seed)
    base = np.linspace(100000.0, 5000.0, nlay, dtype=np.float32)
    p = (base[None, :] + rng.uniform(-300, 300, (ncol, nlay))).astype(np.float32)
    cf = rng.uniform(0.0, 1.0, (ncol, nlay)).astype(np.float32)
    cf[rng.uniform(size=cf.shape) < 0.35] = 0.0
    cf[rng.uniform(size=cf.shape) < 0.05] = 1.0
    cf[rng.uniform(size=cf.shape) < 0.03] = 1.0e-25  # below the cldmin floor
    return jnp.asarray(p), jnp.asarray(cf)


def _released_mask(p, cf, *, first, ng, maxrand, floor=True):
    random = mc.kiss_random_lanes(mc._pressure_seeds(p), first=first, ng=ng, nlay=p.shape[-1])
    cldf = jnp.where(cf < jnp.float32(1e-20), jnp.float32(0.0), cf) if floor else cf
    if maxrand:
        random = mc.max_random_cdf(random, cldf)
    return random >= (1.0 - cldf[..., :, None])


@pytest.mark.parametrize("maxrand", [True, False])
@pytest.mark.parametrize("first,ng,ncol", [(151, 140, 32), (2, 112, 8)])
def test_fused_mask_equals_released_chain(first, ng, ncol, maxrand):
    p, cf = _inputs(ncol, 45, seed=first + ng)
    cldf = jnp.where(cf < jnp.float32(1e-20), jnp.float32(0.0), cf)
    fused = mc.kiss_mask_lanes(mc._pressure_seeds(p), jnp.float32(1.0) - cldf, first=first, ng=ng,
                               nlay=p.shape[-1], maxrand=maxrand)
    released = _released_mask(p, cf, first=first, ng=ng, maxrand=maxrand)
    assert fused.dtype == jnp.int8 and fused.shape == released.shape
    assert np.array_equal(np.asarray(fused) != 0, np.asarray(released))
    assert 0.05 < float(np.mean(np.asarray(released))) < 0.95  # both classes present


def test_chain_mutant_is_detected():
    p, cf = _inputs(32, 45, seed=7)
    cldf = jnp.where(cf < jnp.float32(1e-20), jnp.float32(0.0), cf)
    fused = mc.kiss_mask_lanes(mc._pressure_seeds(p), jnp.float32(1.0) - cldf, first=151, ng=140,
                               nlay=45, maxrand=True)
    random_overlap = _released_mask(p, cf, first=151, ng=140, maxrand=False)
    assert not np.array_equal(np.asarray(fused) != 0, np.asarray(random_overlap))


@pytest.fixture
def lane_kernel_forced(monkeypatch):
    monkeypatch.setenv("GPUWRF_MCICA_KISS_KERNEL", "1")
    monkeypatch.setattr(mc, "pl_cuda_native", lambda: True)
    yield


@pytest.mark.parametrize("maxrand", [True, False])
def test_public_lw_mask_bytes(lane_kernel_forced, maxrand):
    p, cf = _inputs(32, 57, seed=11)
    released = mc._released_lw_cloud_mask(p, cf, output_dtype=jnp.float32, legacy_fp64=False, maxrand=maxrand)
    fused = mc._fused_lw_cloud_mask(p, cf, output_dtype=jnp.float32, legacy_fp64=False, maxrand=maxrand)
    assert fused.dtype == released.dtype and np.asarray(fused).tobytes() == np.asarray(released).tobytes()


@pytest.mark.parametrize("maxrand", [True, False])
def test_public_sw_mask_bytes(lane_kernel_forced, maxrand):
    from gpuwrf.physics.rrtmg_sw import _SW_GLOBAL_GPOINT_INDEX
    p, cf = _inputs(8, 45, seed=13)
    rng = np.random.default_rng(3)
    gmask = jnp.asarray(rng.uniform(size=(8, 45) + tuple(_SW_GLOBAL_GPOINT_INDEX.shape)) < 0.9, jnp.float32)
    released = mc._released_sw_cloud_mask(p, cf, gmask, legacy_fp64=False, maxrand=maxrand)
    fused = mc._fused_sw_cloud_mask(p, cf, gmask, legacy_fp64=False, maxrand=maxrand)
    assert fused.dtype == released.dtype and np.asarray(fused).tobytes() == np.asarray(released).tobytes()


def test_fused_path_falls_back_off_native(monkeypatch):
    monkeypatch.setattr(mc, "pl_cuda_native", lambda: False)
    p, cf = _inputs(4, 12, seed=5)
    fused = mc._fused_lw_cloud_mask(p, cf, legacy_fp64=False, maxrand=True)
    released = mc._released_lw_cloud_mask(p, cf, legacy_fp64=False, maxrand=True)
    assert np.asarray(fused).tobytes() == np.asarray(released).tobytes()


def test_flag_validated_and_rebinding_follows_the_flag():
    # Default on / =0 rollback is checked in a fresh process (test_thompson_table_operands).
    fused = (mc.lw_cloud_mask is mc._fused_lw_cloud_mask, mc.sw_cloud_mask is mc._fused_sw_cloud_mask)
    assert fused == (mc._FUSED_MASK, mc._FUSED_MASK)
    for bad in ("", "on", "2"):
        with pytest.raises(ValueError):
            mc._fused_mask_flag(bad)


def _sw_band_inputs(ncol=8, nlay=10, seed=21):
    from gpuwrf.physics.rrtmg_tables import load_rrtmg_tables
    rng = np.random.default_rng(seed)
    f = lambda *s, lo=0.0, hi=1.0: jnp.asarray(rng.uniform(lo, hi, s), jnp.float32)  # noqa: E731
    gmask = jnp.asarray(load_rrtmg_tables().sw_gpoint_mask, jnp.float32)
    cloudy = jnp.asarray(rng.uniform(size=(ncol, nlay, 14, 12)) < 0.4, jnp.float32) * gmask
    return dict(tau_gas=f(ncol, nlay, 12, hi=2.0), tau_ray=f(ncol, nlay, 12, hi=0.3), cloud=cloudy,
                incloud=f(ncol, nlay, 3, hi=50.0), cloud_coeffs=f(12, 14, lo=0.01, hi=0.9), gmask=gmask,
                sfluxzen=f(ncol, 14, 12, hi=50.0), coszen=f(ncol, lo=0.2, hi=0.9), albedo=f(ncol, hi=0.3),
                scale=f(ncol, lo=0.9, hi=1.1))


@pytest.mark.parametrize("band", [0, 5, 13])
def test_sw_band_kernel_int8_operand_bytes(band):
    """The band-sum kernel reads the McICA amount as int8 (cast at the load) with byte-identical fluxes."""
    from gpuwrf.kernels import rad_sw_band_sums as sb
    x = _sw_band_inputs()
    assert set(np.unique(np.asarray(x["cloud"]))) <= {0.0, 1.0}

    def run(cloud):
        return sb.sw_band_flux_sums(x["tau_gas"], x["tau_ray"], cloud, x["incloud"], x["cloud_coeffs"], x["gmask"],
                                    x["sfluxzen"], x["coszen"], x["albedo"], x["scale"], jnp.int32(band),
                                    interpret=True)
    released, packed = run(x["cloud"]), run(x["cloud"].astype(jnp.int8))
    assert [np.asarray(a).tobytes() for a in packed] == [np.asarray(a).tobytes() for a in released]
    assert any(float(np.abs(np.asarray(a)).max()) > 0 for a in released)


def test_sw_mask_operand_contract(monkeypatch):
    from gpuwrf.physics import rrtmg_sw
    from gpuwrf.physics.rrtmg_tables import load_rrtmg_tables
    assert set(np.unique(np.asarray(load_rrtmg_tables().sw_gpoint_mask))) == {0.0, 1.0}  # exactness premise
    amount = jnp.asarray([[0.0, 1.0], [1.0, 0.0]], jnp.float32)
    monkeypatch.setattr(mc, "_FUSED_MASK", False)  # =0 rollback arm, explicit (default is on)
    assert rrtmg_sw._sw_mask_operand(amount) is amount
    monkeypatch.setattr(mc, "_FUSED_MASK", True)
    packed = rrtmg_sw._sw_mask_operand(amount)
    assert packed.dtype == jnp.int8 and np.array_equal(np.asarray(packed, np.float32), np.asarray(amount))
