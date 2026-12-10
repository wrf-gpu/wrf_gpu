---
name: run-wrf-gpu
description: Run or set up an existing WRF forecast case with wrf_gpu, including prepared inputs, GPU checks, output and restart. Use the operator runbook; not for developing the model.
---

# Run wrf_gpu for an end user

Read [AI_OPERATOR.md](../../../AI_OPERATOR.md) first. It is the authoritative
runbook. Always match the documentation and release notes of the installed
version ([v0.6.2 release notes](../../../release_notes/RELEASE_NOTES_v0.6.2.md)).
Explain installs, cold compilation and long integrations, then report actual
source, inputs, resolved options and output paths.

## Run the requested case

Identify `namelist.input`, prepared `wrfinput_d0*`, `wrfbdy_d01` and required
runtime tables/auxiliary files. Raw GRIB or `met_em` requires upstream
WPS/`real.exe`. Distinguish native initialization from CPU-history replay.
Resolve duration, domain count and products. Preserve requested physics; use
single-domain `--domain` or `--domains-from-namelist`/`--max-dom` as documented.
Use fresh output and disk-backed scratch. Explain unsupported selections;
do not drop required options, replace physics or bypass preflight to get a run.

Use the runbook's pinned Python/CUDA-JAX recipe, set `GPUWRF_WRF_ROOT`, and
confirm JAX reports a GPU. CPU imports or Pallas interpretation are not GPU
checks. A short Swiss smoke proves toolchain readiness, not forecast fidelity.

Compilation is expected for a new source, target, geometry or selected
constants. Report compile versus integration progress and actual memory
admission failures. Keep default fp32 WRF REAL carry, explicit WRF DOUBLE
islands, cadence and cache compatibility checks. Do not promise a cache hit,
fixed VRAM requirement or extrapolated speedup.

## Selection and qualification limits

Consult the [support matrix](../../../docs/release/SUPPORT_MATRIX_v0.4.4.md)
and [known issues](../../../KNOWN_ISSUES.md):

- Smagorinsky `km_opt=3` is GPU-refused. CAM-MG11 requires `triton==3.6.*`;
  see the support matrix and release notes for option-specific qualification
  limits and historical disclosures.
- `sf_surface_mosaic=1` is refused. Crop/irrigation branches need geographically
  valid maps; a column check does not qualify absent inputs.
- Digital filter initialization (`dfi_opt=1/2/3`) runs in supported
  single-domain native cases; nested DFI remains refused. Preserve forcing and
  filter restrictions documented in the runbook.
- Where single-domain-only options remain admitted in nests, report **nested
  not validated**. Actual combination refusals still apply.
- Bounded field checks, variable inventory, compiled-kernel checks and station
  verification are separate. Missing fields are not passes, and finite output
  does not justify intermediate unphysical repairs.

New optional state and version-keyed caches can require rebuilding caches or
restarting fresh across releases; never edit authenticated checkpoints to
bypass refusal.

## Deliver useful output

Prefer built-in CLI tools (`doctor`, `run`, `quickstart`, `post`, `export`,
`tslist-export`, `stream-check`, provenance, station verification, ensemble
statistics and regional tools) over ad-hoc scripts. Resolve only missing
preferences affecting the requested output; do not add unrequested runs.

Inspect completion, dimensions/variables and finiteness; retain source/input
hashes and deliver actual file paths. Original Fortran CPU-WRF is fidelity
truth; older GPU output is regression evidence only. Report failed or
incomplete checks plainly. Consult the
[user guide](../../../docs/release/USER_GUIDE_v0.4.3.md) and
[online documentation](https://science-to-gpu.github.io/wrf_gpu/).
