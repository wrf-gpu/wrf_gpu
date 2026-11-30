"""Opt-in ensemble data assimilation (LETKF) for wrf_gpu — lane letkf probe.

Offline analysis step between forecasts. Never imported by the forecast
program (runtime/evidence-bb0526046305). See
``proofs/letkf/DESIGN.md``. Modules: ``core`` (LETKF algebra), ``grid``
(analysis grid, localisation tables), ``obs`` (observation ingest/QC),
``operators`` (H(x)), ``state_io`` (member frames, rebalance, wrfinput),
``analysis`` / ``cli`` (orchestration).
"""
