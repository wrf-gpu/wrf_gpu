# Switzerland 3 km demo

This bundled Alpine forecast covers one 42 × 42 × 44 domain at 3 km,
initialized on 15 January 2023 at 00 UTC. It uses Thompson, RRTMG,
Noah-MP and MYNN physics. The repository provides a 24-hour boundary window.

The frozen v0.6.0 executable produced finite lead-zero and first-hour
NetCDF history files on an RTX 5090. The comparison with CPU-WRF will
follow. Status as of 1 December 2026.

## Run

Install CUDA-enabled JAX and the package as in the [main README](../../README.md).
Set the original WRF v4 runtime-table root, then use the normal public CLI:

```bash
export GPUWRF_WRF_ROOT=/path/to/WRF
python -m gpuwrf.cli run \
  --input-dir examples/switzerland_d01 \
  --output-dir runs/switzerland_d01 \
  --domain d01 --hours 24 \
  --scratch-dir runs/switzerland_scratch
```

Release defaults apply; no flag file or force override is required. The first
run compiles this geometry. A new version changes the cache namespace; cached
performance assumes those programs already exist. Use a fresh output directory.
The example writes hourly NetCDF files in the output directory. You can
inspect the history with xarray or any NetCDF viewer.
