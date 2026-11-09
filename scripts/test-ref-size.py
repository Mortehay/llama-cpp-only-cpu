#!/usr/bin/env python3
"""ref_size: the reference resolution, its default, and the estimate. CPU only.

WHY. The diffusers Qwen-Edit-Plus pipeline VAE-encodes every reference at
1024x1024 whatever the output size; at 512 px output that is ~80% of the
tokens per step. Spike 2026-11-09: 768 was 1.38x faster and cleaner, 512
flipped facing and lost props. This keeps the plumbing honest:

  1. engines: the allowed sizes, the default (768) and the cost factors.
  2. qwen_edit.reference_area sets diffusers' constant and RESTORES it, and
     leaves it alone for None.
  3. JobSpec refuses an unknown size; omitting the field is fine.
  4. build-sheet resolves a LEGACY work directory (no ref_size recorded) to
     1024 - the size it was drawn at - and a new one to what it recorded.
  5. The estimate is calibrated: job 6262e6b5 (72 cells + 3 refs, 4 steps,
     1024) measured 2549 s.

Run: make test-ref-size
"""

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/app")
sys.path.insert(0, os.path.join(HERE, "..", "src", "sprite_generator"))
os.environ.pop("QWEN_REF_SIZE", None)

import engines  # noqa: E402

failures = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f" - {detail}" if detail else ""))
    if not ok:
        failures.append(name)


# 1. engines
check("allowed sizes are 512/768/1024", tuple(engines.REF_SIZES) == (512, 768, 1024))
check("the default is 768", engines.REF_SIZE == 768, str(engines.REF_SIZE))
check("1024 costs 1.0, 768 less, 512 least",
      engines.REF_COST[1024] == 1.0
      and engines.REF_COST[512] < engines.REF_COST[768] < 1.0)

# 2. the patch
import diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus as plus  # noqa: E402
import qwen_edit  # noqa: E402

orig = plus.VAE_IMAGE_SIZE
check("diffusers' own default is 1024^2", orig == 1024 * 1024, str(orig))
with qwen_edit.reference_area(768):
    check("inside reference_area(768) the constant is 768^2",
          plus.VAE_IMAGE_SIZE == 768 * 768)
check("...and it is restored on exit", plus.VAE_IMAGE_SIZE == orig)
try:
    with qwen_edit.reference_area(512):
        raise RuntimeError("boom")
except RuntimeError:
    pass
check("...even when the block raises", plus.VAE_IMAGE_SIZE == orig)
with qwen_edit.reference_area(None):
    check("reference_area(None) leaves diffusers' default alone",
          plus.VAE_IMAGE_SIZE == orig)

# 3. JobSpec
import jobs  # noqa: E402
from pydantic import ValidationError  # noqa: E402

try:
    jobs.JobSpec(ref_size=640)
    check("ref_size=640 is refused", False)
except ValidationError:
    check("ref_size=640 is refused", True)
check("no ref_size is accepted (old callers)", jobs.JobSpec().ref_size is None)
check("ref_size=768 is accepted", jobs.JobSpec(ref_size=768).ref_size == 768)

# 4. legacy work directories
spec = importlib.util.spec_from_file_location(
    "build_sheet", os.path.join(HERE, "build-sheet.py"))
bs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bs)
check("a work dir with no ref_size recorded resolves to 1024 (legacy)",
      bs._ref_size({"seed": 1}) == 1024)
check("a recorded ref_size wins", bs._ref_size({"ref_size": 768}) == 768)

# 5. the estimate
acc = jobs.JobSpec(actions=["idle", "walk", "attack", "cast", "damage", "use"],
                   directions=["s", "e", "n"], frames=4, ref_size=1024)
est = acc.estimated_seconds()
check("calibration: job 6262e6b5 (measured 2549 s) within 3%",
      abs(est - 2549) / 2549 < 0.03, f"{est} s")
d768 = jobs.JobSpec(actions=acc.actions, directions=["s", "e", "n"], frames=4)
check("no ref_size estimates at the 768 default, faster than 1024",
      d768.estimated_seconds() < est, f"{d768.estimated_seconds()} s")
withw = jobs.JobSpec(actions=acc.actions, directions=["s", "e", "n", "w"],
                     frames=4, ref_size=1024)
extra = withw.estimated_seconds() - est
check("a mirrored w adds a reference, not a row of cells",
      0 < extra < 60, f"+{extra} s")
eight = jobs.JobSpec(actions=acc.actions, directions=["s", "e", "n"],
                     frames=4, ref_size=1024, steps=8)
check("8 steps costs ~2x the cells (measured 58-62 s/cell)",
      1.8 < (eight.estimated_seconds() - 270) / (est - 270) < 2.1)

print()
if failures:
    print(f"{len(failures)} FAILED")
    sys.exit(1)
print("ALL OK")
