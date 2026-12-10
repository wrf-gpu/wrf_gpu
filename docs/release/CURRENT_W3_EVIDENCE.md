# Current W3 evidence — local candidate, release HOLD

Eight original scientific arms have completed. This packet creates only missing
plots from existing outputs; no model, frozen comparator, station method or
bootstrap was rerun. Original CPU-WRF supplies every primary deviation.

The six Tenerife arms executed `cf873d2152906e429a34e48ab5d850716c2bcb3d`
(`src/` `93fe7545eefa3c58fa8509f6fa574509b1f0d5fd`, package tree
`9371f511e70ca92c95e80ba822dbb83d62d2d130`). Monica and Swiss executed
`b6b69175d916fdeff5833fc71c425d0ef5069514` (`src/`
`c196ce89ba7624d01831d871a716c3fe8d1a0b3e`, package tree
`e7b639e8d1df037fa1fb9da9ae0a9a6fda520e6d`). Numerical basis is
`168fcdb9107bc408153b26c40179d13bad4b8cd0`. The accepted b6 bridge
uses proof SHA `7a167497bcf5e644a396eb55e249fd0bdca97fcf3723d75e003373edfafbec20`
and sole critic SHA `389caff4964a154142774d61fe36c88403d95b42bc127c1ca23225973806a7ed`.
Carry is explicit; CF executions are never renamed b6 executions.

[All eight case galleries and primary-only summary](https://github.com/science-to-gpu/wrf_gpu/releases/download/v0.6.2/v0.3.3-evidence-gallery-from-v0.6.1.tar.gz)
provide PNG and HTML. Six × 73 × 3 + 73 × 2 + 25 × 1 = **1,485 domain-hours**.
Variables: T2, PSFC, U10, V10, accumulated RAINNC and hourly increment,
T, U, V, W, QVAPOR. Every native cell is used; complete operands must be
finite before reductions. Bands are spatial |GPU−CPU| p25–75/p5–95,
not confidence intervals. Lead-zero hourly rain is undefined. Hourly rain
shows the accumulated D6 limit only as an informational reference.

The 0227 grey curve reuses original CPU R−P IC spread. The 0115 grey curve
is frozen older-source GPU Tb2−Tb4 spread, context only; truncated T/U/V/QVAPOR
pair fields stay unavailable. Neither curve is fidelity truth. IC-P errors
use the original CPU R references in the exact six-CF admission, with IC
differences disclosed; no original CPU P0115 exists. Fresh R0115 is genuinely
STEP0-distinct, not a best-of-N replacement. No pair is invented for 0408,
Monica or Swiss. Ratios1/2 are empirical guides; frozen rules remain separate.

## Current binding failures and disclosed replica readings

- 0115 primary strict 24 h: d03 RAINNC h21–24, maximum
  **1.0138139080676207 mm > 1 mm**. Its 72 h all-variable A3 counts are 52 FLOOR-LIMITED rows and zero
  REAL FAILs, including rain. This does not clear the strict 24 h rain failure.
- 0408 primary: strict24 passes, but hard72 d02 RAINNC h39–72
  **34 failures**, maximum approximately **1.09735 mm**. There is no frozen
  0408 pair/annex. Two d02 QGRAUP integrity events have CPU maxima
  **2.462e−10 / 2.218e−10 kg/kg > 1e−10**, GPU zero; these remain REAL FAIL.
- Current CF stations: 0227 **8/8 CLEAR**. On 0115 **2/16 SYSTEMATIC**
  (WS10 A/B DAMAGE+REPLICATED); other14 CLEAR. Primary RMSE excesses
  **+0.033529/+0.026038 m/s**, fresh-R **+0.035257/+0.031135**, versus
  frozen spread **0.023981/0.022350**; CI95 lower bounds positive.
  This actual terminal receipt is distinct from historical W2's3SYSTEMATIC.
- IC-P0115 retains raw d02 CANICE and d03 SNOWENERGY flags; fresh R retains
  raw SNOWENERGY flags. They are disclosed replica readings under A9,
  not substituted primaries or newly invented direct release gates.
- Monica72 and Swiss24: complete D6 and all-frame integrity annex PASS;
  strict24 is projected from the same existing comparison. Swiss setup
  refusal before any model step and the sole pool8GiB retry are disclosed:
  measured8874MiB GPU/6023320KiB host, not a minimum-memory or R1PASS claim.
- Swiss hard STACK passes, but10 conservative runtime items remain OPEN.
  Original d01 runtime coverage27/30 leaves3UNKNOWN. No fullE41 inference
  follows from STACK alone. Runtime/count observations remain separate.

No release acceptance, tag, push, training GO or public publication is claimed.
The dated v0.3.2 benchmark figures remain unchanged; these scientific runs are
not new quiet-host throughput headlines. Existing779 images and prior guide QA
are reused. Only new plot completeness/source labels/new links are checked.
