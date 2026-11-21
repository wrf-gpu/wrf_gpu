# v0.5.2 decisions and evidence

The measured candidate is model pin `0eb7087db1825524ddced0a8238f8f2edb6b6be2`
with RC package seal `32d7822f0c0109596fe56d2f90d8d2a26479429a15059c097faf946fcc6ef2cc`
and runtime bundle `5cf5769506e749ae9b376740b00eb4b40f6ad9512b3f9f27f8311c85f1fa342a`.

- **RW1, RW2 and RW4 [M].** Warm replays and short-run prefix checks pass.
  The D21 short verdict SHA-256 is
  `c10a2dec3ef216e6a1ec24515f446d11e82e33ec8d1bb45fb8809ee003acf3c0`.
- **RW3 [M].** The sealed comparison SHA-256 is
  `a5e753e754412e52997699437e617344cf72ae58a452d7152bc9360aa6301d84`.
  The dated ruling
  `1967c086f67792a8f22b693877e61cfb0f175702f8aa312b7a79f09840473fc8`
  records fidelity and speed as PASS_DISCLOSED. Fidelity has the final-frame
  d03 QGRAUP trace and six floor-limited RAINNC rows with zero real failures.
  Timing has a 0.9984× pooled ratio and a 1.00009× clean descriptive ratio
  with two candidate arms and one control. The RW3 acceptance SHA-256 is
  `4ecadd3cd8dc746558e54624dd5c664ade4531c5781f0e8cfa09911f7c795cba`.
- **Compile [M].** The same-session control measured 481.878071 s vs
  486.105667 s, ratio 0.99130313 against the 1.10 limit. Both B1 arms
  matched their own A3 history bytes with no new compiles. Result SHA-256
  `2d74550d90f7083a243948c2b9a1b88fd416b4a5dba32da2388ee25f2a644554`.
- **Resources [M].** The warm-replay bundle's accepted E41 compact AOT
  metadata decision SHA-256 is
  `297070e7b4c7d34118a3465c0c1948d8a6137bccdad17ffc10941e060f34a4d6`.
  Both compile-control caches pass the hard E41 checks. The raw scanner
  state remains INCOMPLETE in the compact AOT metadata class.

[Release notes](../../../../release_notes/RELEASE_NOTES_v0.5.2.md)
