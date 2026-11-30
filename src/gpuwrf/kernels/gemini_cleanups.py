"""GPUWRF_GEMINI_CLEANUPS (evidence-ddfc4e317d; default ON since v0.5.3, =0 rolls back): small cleanups of two Triton kernels.

Source: the Gemini review part B as verified by evidence-dc6d980a88 (VERIFY_GEMINI_B.md, 28.11.2026). Both parts skip memory
traffic WRF does not have either and keep every value, including non-finite ones (the loads they mask feed lanes whose
result the released kernel already discards). Evidence and the items that were tried and dropped (skip of ``x - x``
after physics, one 8-species limiter call, single div(k) in the acoustic mass kernel, boundary-rate hoist, z/L loop as
one kernel): proofs/evidence_ddfc4e317d/RESULT.md. Review item 12 turned out to be a fidelity error and is fixed separately
(GPUWRF_SMALL_STEP_HYPSOMETRIC_FIX in dynamics/core/small_step_prep.py).

Parts ("_"-separated; unset or "1" = all parts, "0" / "" = none, i.e. the released code paths):

  dpn      masked ``p`` loads in the dyn_uvtend_fp32 vertical pressure-gradient faces (exact)
  mcheck   moisture_check: sweeps 2 + 3 load and store only on columns with a surface deficit, WRF's own ``if`` (exact)
"""
import os

ALL_PARTS = ("dpn", "mcheck")


def parse_parts(value):
    """Flag value -> enabled parts as a SORTED tuple (hashed into the AOT cheap key: never a set)."""
    if value in ("", "0"):
        return ()
    if value == "1":
        return ALL_PARTS
    parts = tuple(sorted(set(value.split("_"))))
    unknown = [p for p in parts if p not in ALL_PARTS]
    if unknown:
        raise ValueError(f"GPUWRF_GEMINI_CLEANUPS: unknown part(s) {unknown}; known: {ALL_PARTS}")
    return parts


PARTS = parse_parts(os.environ.get("GPUWRF_GEMINI_CLEANUPS", "1"))


def on(part):
    """True when cleanup ``part`` is enabled (resolved at import; registered in the AOT cheap key)."""
    assert part in ALL_PARTS, part
    return part in PARTS
