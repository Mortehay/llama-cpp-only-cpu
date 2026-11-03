"""A quant that cannot fit resident must be placed with offload, by itself.

WHY THIS TEST EXISTS
--------------------
`quant` became a per-job field so a caller could pick Q6_K over HTTP. Q6_K is
15.70 GiB on a 12 GB card and needs block offload, and the flag that enables
it - QWEN_GROUP_OFFLOAD - was a module constant read from the worker's
environment, which nothing on the job path ever set. So every q6_k sheet job
loaded 16.8 GB resident and died ~3 minutes in with "CUDA driver error: device
not ready", three times in a row on 2026-11-03.

`engines.QUANTS["q6_k"]` DECLARED `needs_offload: True` the whole time. Nothing
read it. A declaration no code consults is a comment that lint cannot check, so
the rule now lives in `qwen_edit._offload_needed` (derived from the file, in
the one place placement happens) and this test asserts the declaration still
agrees with it. That agreement is the point: the declaration is what the API
echoes to a caller, the rule is what the GPU obeys, and they must not drift.

Run inside the worker, which is where torch lives:
    docker exec sprite_worker python3 /app/scripts/test-offload-placement.py
"""
import os
import sys
import tempfile

sys.path.insert(0, "/app")

import engines  # noqa: E402
import qwen_edit  # noqa: E402

FAILED = []
PASSED = 0


def check(label, got, want):
    global PASSED
    if got == want:
        PASSED += 1
        print(f"  ok    {label}")
    else:
        FAILED.append(f"{label}: got {got!r}, wanted {want!r}")
        print(f"  FAIL  {label}: got {got!r}, wanted {want!r}")


def sparse(path, size):
    """A file that reports `size` without occupying it - the rule stats only."""
    with open(path, "wb") as fh:
        fh.truncate(size)
    return path


class FakeTransformer:
    def __init__(self):
        self.offloaded = None

    def enable_group_offload(self, **kw):
        self.offloaded = kw


class FakeVae:
    def __init__(self):
        self.moved_to = None

    def to(self, dev):
        self.moved_to = dev


class FakePipe:
    def __init__(self):
        self.vae = FakeVae()
        self.moved_to = None

    def to(self, dev):
        self.moved_to = dev


def placed_with_offload(offload):
    """Did `_place` stream the transformer, or move the whole pipe to the card?

    Reading the stub rather than the log: "it offloaded" means
    enable_group_offload was called and the pipe was NOT moved wholesale,
    which is the distinction that actually matters on the card.
    """
    pipe, tf = FakePipe(), FakeTransformer()
    qwen_edit._place(pipe, tf, offload)
    return tf.offloaded is not None and pipe.moved_to is None


print(__doc__.strip().splitlines()[0])
print()

# --- the rule itself -------------------------------------------------------
print("the size rule:")
ceiling = qwen_edit.RESIDENT_CEILING_BYTES
with tempfile.TemporaryDirectory() as d:
    big = sparse(os.path.join(d, "big.gguf"), ceiling + 1)
    small = sparse(os.path.join(d, "small.gguf"), ceiling - 1)
    check("a file over the ceiling needs offload",
          qwen_edit._offload_needed(big), True)
    check("a file under the ceiling does not",
          qwen_edit._offload_needed(small), False)
    check("exactly at the ceiling stays resident (> not >=)",
          qwen_edit._offload_needed(
              sparse(os.path.join(d, "exact.gguf"), ceiling)), False)

check("a bare Hub name is unknowable -> no offload",
      qwen_edit._offload_needed("qwen-image-edit-2511-Q2_K.gguf"), False)
check("an absent absolute path -> no offload (load will raise its own error)",
      qwen_edit._offload_needed("/models/image-gguf/transformers/nope.gguf"),
      False)
check("None falls back to the module default, which is a bare name",
      qwen_edit._offload_needed(None), False)

# --- the one-way override -------------------------------------------------
print("\nthe one-way override:")
check("offload=True streams even with QWEN_GROUP_OFFLOAD unset",
      placed_with_offload(True), True)
check("offload=False with the env unset places resident",
      placed_with_offload(False), False)
check("offload=None with the env unset places resident",
      placed_with_offload(None), False)

_saved = qwen_edit.GROUP_OFFLOAD
try:
    qwen_edit.GROUP_OFFLOAD = True
    check("the env can force streaming on for a small quant",
          placed_with_offload(False), True)
finally:
    qwen_edit.GROUP_OFFLOAD = _saved

# --- the declaration must agree with the rule ------------------------------
# This is the drift guard. A quant whose file is on disk is checked against
# what it actually measures; one that is not downloaded is checked against its
# declared EXPECTED_BYTES, so an undownloaded quant is still covered.
print("\nengines.QUANTS declarations vs the rule:")
for name, spec in sorted(engines.QUANTS.items()):
    path = spec.get("diffusers")
    if not path:
        print(f"  skip  {name}: no diffusers entry (fp8 is ComfyUI-only)")
        continue
    declared = bool(spec.get("needs_offload"))
    if os.path.isabs(path) and os.path.exists(path):
        check(f"{name} (on disk, {os.path.getsize(path) / 1024 ** 3:.2f} GiB)",
              qwen_edit._offload_needed(path), declared)
        continue
    want_bytes = engines.EXPECTED_BYTES.get(os.path.basename(path))
    if want_bytes is None:
        # A bare name with no declared size: the rule cannot see it, so the
        # only honest assertion is that nothing claims it needs offload - a
        # quant that DOES would be silently broken exactly as q6_k was.
        check(f"{name} (bare name, no declared size) declares no offload",
              declared, False)
        continue
    with tempfile.TemporaryDirectory() as d:
        stub = sparse(os.path.join(d, os.path.basename(path)), want_bytes)
        check(f"{name} (not downloaded, declared "
              f"{want_bytes / 1024 ** 3:.2f} GiB)",
              qwen_edit._offload_needed(stub), declared)

print(f"\n{PASSED} passed, {len(FAILED)} failed")
for f in FAILED:
    print(f"  - {f}")
sys.exit(1 if FAILED else 0)
