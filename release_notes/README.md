# Release notes

- [v0.6.2 — coupled root boundaries, post-microphysics pressure refresh & science-to-gpu migration](RELEASE_NOTES_v0.6.2.md)
- [v0.6.1 — warm-cache reuse for shorter scheduled inputs](RELEASE_NOTES_v0.6.1.md)
- [v0.6.0 candidate — acoustic pressure, first-call clouds and faster kernel paths](RELEASE_NOTES_v0.6.0.md)
- [v0.5.2 — WRF-clock inputs and restart controls](RELEASE_NOTES_v0.5.2.md)
- [v0.5.1 — experimental bare-ground roughness](RELEASE_NOTES_v0.5.1.md)
- [v0.5.0 — experiment toolkit](RELEASE_NOTES_v0.5.0.md)
- [v0.4.6 — emissivity initialization and graupel entry mass](RELEASE_NOTES_v0.4.6.md)
- [v0.4.5 — release notes](RELEASE_NOTES_v0.4.5.md)
- [v0.4.4 — release notes](RELEASE_NOTES_v0.4.4.md)

**v0.4.3 — 21 October 2026** keeps the v0.4.2 forecast model (compiled programs checked against
v0.4.2), adds a three-nest 72-hour qualification table against CPU-WRF, a status for every item
an operational user reported, and a host-suspend record in the run receipt.

- [v0.4.3 release notes](RELEASE_NOTES_v0.4.3.md)
- [v0.4.3 per-option matrix](../docs/release/SUPPORT_MATRIX_v0.4.3.md)
- [v0.4.3 command guide](../docs/release/USER_GUIDE_v0.4.3.md)

**v0.4.2 released — 19 October 2026** keeps the v0.4.1 default model program, confirms the v0.4.1
shortwave fix against WRF's code path (with an opt-out for v0.4.0 continuity), makes WDM6
microphysics about three times faster, validates four more boundary layers inside nested
domains and adds the cloud-free radiation switch `icloud=0`.

- [v0.4.2 release notes](RELEASE_NOTES_v0.4.2.md)
- [v0.4.2 per-option matrix](../docs/release/SUPPORT_MATRIX_v0.4.2.md)
- [v0.4.2 command guide](../docs/release/USER_GUIDE_v0.4.2.md)

**v0.4.1 released — 2026-10-18** adds opt-in data assimilation, terrain-corrected surface
winds, shortwave aerosol, radiation cloud-fraction options, Noah-MP surface-parameter controls,
GPU regional optimisation and validated stochastic physics. The default physics is that of
v0.4.0 apart from the fixes listed in the release notes.

- [v0.4.1 release notes](RELEASE_NOTES_v0.4.1.md) (with the 19 October RW3 speed addendum)
- [v0.4.1 per-option matrix](../docs/release/SUPPORT_MATRIX_v0.4.1.md)
- [v0.4.1 command guide](../docs/release/USER_GUIDE_v0.4.1.md)

**v0.4.0 released — 2026-10-17.** Source, tags and the GitHub release with its runtime-table
assets are published.

- [v0.4.0 release notes](RELEASE_NOTES_v0.4.0.md)
- [v0.4.0 per-option matrix](../docs/release/SUPPORT_MATRIX_v0.4.0.md)
- [v0.4.0 upgrade](../docs/release/UPGRADE_v0.4.0.md)


**v0.3.4** (2026-10-10) is a fix release: the CLI binds or refuses every namelist physics option. The default program and its v0.3.3 validation are unchanged.

- [v0.3.4: namelist binding fix, experimental schemes](RELEASE_NOTES_v0.3.4.md)
- [v0.3.4 scheme support matrix](../docs/release/SUPPORT_MATRIX_v0.3.4.md)
- [v0.3.3: WRF-order corrections and eight-arm original-CPU validation](RELEASE_NOTES_v0.3.3.md)
- [v0.3.3 technical validation appendix](../docs/release/TECHNICAL_VALIDATION_APPENDIX_v0.3.3.md)
- [v0.3.2: layout/startup, long-run throughput and disclosures](RELEASE_NOTES_v0.3.2.md)
- [v0.3.2 evidence](../docs/release/V0.3.2.md)
- [v0.3.1: historical fixes, performance and limits](RELEASE_NOTES_v0.3.1.md)
- [v0.3.1 completed evidence](../docs/release/V0.3.1.md)
- [v0.3.0 validation and historical measurements](../docs/release/VALIDATION.md)
- [Changelog](../CHANGELOG.md)

Versioned `RELEASE_NOTES_v*.md` files retain older release records. Their numbers
and limitations describe those versions, not current measurements.
