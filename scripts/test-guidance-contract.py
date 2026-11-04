"""Guidance and its scale travel together, or the job is refused.

WHY THIS EXISTS

`cfg` was a per-job field for weeks while doing nothing: guidance needs a
negative embedding to subtract with, QWEN_NEGATIVE was unset, and the renderer
clamped to 1.0 in silence. Two real jobs asked for cfg 4.0 and encoded 0
negative embeddings - and the atlas echoed 4.0 anyway. A caller A/B-ing those
presets was comparing a difference that did not exist.

So the contract is now explicit in BOTH directions, and this asserts it:
guidance without a scale is refused, a scale without guidance is refused, and
a negative prompt without guidance is refused. Every refusal is 422 +
X-Error-Kind: invalid_guidance, which something2's dispatcher exempts from
its "bad concept, delete it and redraw" rule - so the header value is part of
the contract, not a detail.

It calls `validate_guidance` directly rather than going through HTTP. The
refusals would be safe over the wire, but the ACCEPTED cases are not: proving
a validator says yes is not worth hours of GPU.

    docker exec sprite_worker python3 /app/scripts/test-guidance-contract.py
"""
import os
import sys

sys.path.insert(0, "/app")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src", "sprite_generator"))

import jobs  # noqa: E402

FAILED = []
PASSED = 0


def check(label, ok, detail=""):
    global PASSED
    if ok:
        PASSED += 1
        print(f"  ok    {label}")
    else:
        FAILED.append(f"{label}{(': ' + detail) if detail else ''}")
        print(f"  FAIL  {label}{(': ' + detail) if detail else ''}")


def spec(**kw):
    return jobs.JobSpec(**kw)


def refuses(label, **kw):
    """The call must 422 AND carry the agreed error-kind header."""
    try:
        jobs.validate_guidance(spec(**kw))
    except Exception as e:  # noqa: BLE001
        code = getattr(e, "status_code", None)
        hdr = (getattr(e, "headers", None) or {}).get("X-Error-Kind")
        check(f"{label} -> 422 {jobs.GUIDANCE_ERROR_KIND}",
              code == 422 and hdr == jobs.GUIDANCE_ERROR_KIND,
              f"got status={code} header={hdr!r}")
        # The caller's retry logic keys on this: a refused job consumed no
        # concept, so it must not be retried as if the concept were bad.
        check(f"{label} says the job was not queued",
              "NOT queued" in str(getattr(e, "detail", "")))
        return
    check(f"{label} -> 422 {jobs.GUIDANCE_ERROR_KIND}", False, "it was allowed")


def allows(label, **kw):
    try:
        jobs.validate_guidance(spec(**kw))
    except Exception as e:  # noqa: BLE001
        check(label, False, f"refused with {getattr(e, 'detail', e)}")
        return
    check(label, True)


print(__doc__.strip().splitlines()[0])
print()

print("the field exists and defaults to OFF (every existing job is unchanged):")
d = spec(prompt="x").model_dump()
check("`guidance` is declared", "guidance" in d)
check("`negative_prompt` is declared", "negative_prompt" in d)
check("guidance defaults to False", d.get("guidance") is False,
      repr(d.get("guidance")))
check("negative_prompt defaults to None", d.get("negative_prompt") is None)

print("\nrefusals on the diffusers lane:")
refuses("guidance=true with no cfg", prompt="x", guidance=True)
refuses("guidance=true with cfg 1.0", prompt="x", guidance=True, cfg=1.0)
refuses("cfg 4.0 with guidance unset", prompt="x", cfg=4.0)
refuses("negative_prompt with guidance unset", prompt="x",
        negative_prompt="blurry")

print("\nout-of-range cfg is rejected EARLIER, and carries no error-kind:")
# `JobSpec._sane_cfg` bounds cfg to 1.0-15.0, so 0.5 never reaches
# validate_guidance. FastAPI still answers 422, but from pydantic and WITHOUT
# the X-Error-Kind header - which matters to a dispatcher that exempts
# `invalid_guidance` and treats other non-retryable 4xx as a bad concept.
# Asserted so the difference is a decision on record, not a surprise.
try:
    spec(prompt="x", guidance=True, cfg=0.5)
    check("cfg 0.5 is rejected by the model", False, "it was accepted")
except Exception as e:  # noqa: BLE001
    check("cfg 0.5 is rejected by the model, not by validate_guidance",
          getattr(e, "status_code", None) is None)

print("\nwhat must still be allowed:")
allows("a bare job (no guidance fields at all)", prompt="x")
allows("cfg 1.0 with guidance unset (today's default path)",
       prompt="x", cfg=1.0)
allows("steps alone, which has nothing to do with guidance",
       prompt="x", steps=8)

# WHILE THE RENDERER HALF IS MISSING, a well-formed guidance request must be
# REFUSED, not accepted - accepting it would render unguided and report
# success. Both halves are asserted here so the flag and the branch cannot be
# changed in one place and forgotten in the other.
if not jobs.GUIDANCE_IMPLEMENTED:
    print("\nguidance renderer not built yet - well-formed requests refused:")
    for label, kw in (
        ("guidance=true with cfg 4.0",
         dict(prompt="x", guidance=True, cfg=4.0)),
        ("guidance=true with cfg 2.5 and a negative prompt",
         dict(prompt="x", guidance=True, cfg=2.5,
              negative_prompt="extra limbs")),
    ):
        try:
            jobs.validate_guidance(spec(**kw))
            check(f"{label} -> 422 {jobs.GUIDANCE_PENDING_KIND}", False,
                  "it was allowed while the renderer does not exist")
        except Exception as e:  # noqa: BLE001
            hdr = (getattr(e, "headers", None) or {}).get("X-Error-Kind")
            check(f"{label} -> 422 {jobs.GUIDANCE_PENDING_KIND}",
                  getattr(e, "status_code", None) == 422
                  and hdr == jobs.GUIDANCE_PENDING_KIND,
                  f"got header={hdr!r}")
    # The specific message must still win over the blanket one, or a caller
    # fixing a malformed request gets no clue what was wrong.
    refuses("a MALFORMED guidance request still gets the specific error",
            prompt="x", guidance=True, cfg=1.0)
else:
    print("\nguidance renderer is built - well-formed requests allowed:")
    allows("guidance=true with cfg 4.0", prompt="x", guidance=True, cfg=4.0)
    allows("guidance=true with cfg 2.5 and a negative prompt", prompt="x",
           guidance=True, cfg=2.5, negative_prompt="extra limbs")

print("\nthe comfyui-hq lane must NOT be caught by this:")
# That lane is unconditionally guided - real negative prompt, no distillation -
# so its parked rows send cfg 4 with no `guidance` field and are correct.
allows("comfyui-hq with cfg 4.0 and no guidance field",
       prompt="x", engine="comfyui-hq", cfg=4.0)
allows("comfyui-hq with a negative prompt and no guidance field",
       prompt="x", engine="comfyui-hq", cfg=4.0, negative_prompt="blurry")

print(f"\n{PASSED} passed, {len(FAILED)} failed")
for f in FAILED:
    print(f"  - {f}")
sys.exit(1 if FAILED else 0)
