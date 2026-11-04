"""A four-legged creature must never be drawn from human pose text.

WHY THIS EXISTS

`action_prompts.json` is written in human anatomy - "arms at sides", "fingers
open", "weight centred on both feet". The editor obeys it, so a four-legged
beast came back as an upright bipedal beast-man - and **QA passed every
frame**, because `identity` is a colour histogram and a biped and a quadruped
of the same creature share one. Nothing in the box could see it.

So the guarantees asserted here are:
  - a quadruped job never reaches humanoid pose text, and `frames()` RAISES
    rather than falling back, because a silent fallback is the defect itself
  - `cast` and `use` are refused, and refused by ABSENCE of pose text rather
    than by a hand-maintained list that could drift from the JSON
  - the body survives into config.json, so a REDRAW - which takes no arguments
    and reads only the config - cannot revert to humanoid poses and mix two
    bodies inside one sheet
  - the atlas echo reports the body that actually drew the pixels
  - nothing changes at all when no body_plan is sent

    docker exec sprite_generator python3 /app/scripts/test-body-plan.py
"""
import json
import os
import sys

sys.path.insert(0, "/app")

import actions as action_lib  # noqa: E402
import engines  # noqa: E402
import jobs  # noqa: E402

FAILED = []
PASSED = 0
HUMAN_WORDS = ("arm", "hand", "finger", "shoulder", "heel", "both feet",
               "upright", "fist", "knee raised")


def check(label, ok, detail=""):
    global PASSED
    if ok:
        PASSED += 1
        print(f"  ok    {label}")
    else:
        FAILED.append(f"{label}{(': ' + detail) if detail else ''}")
        print(f"  FAIL  {label}{(': ' + detail) if detail else ''}")


print(__doc__.strip().splitlines()[0])
print()

print("the pose vocabulary is actually non-human:")
quad_actions = [a for a in ("idle", "sway", "walk", "attack", "damage")]
for act in quad_actions:
    bad = []
    for d in ("s", "e", "n"):
        for pose in action_lib.frames(act, d, body_plan="quadruped"):
            low = pose.lower()
            bad += [w for w in HUMAN_WORDS if w in low]
    check(f"{act}: no human anatomy in any quadruped pose",
          not bad, f"found {sorted(set(bad))}")

print("\nno repeated pose inside a list (a repeat freezes frames):")
for act in quad_actions:
    for d in ("s", "e", "n"):
        f = action_lib.frames(act, d, body_plan="quadruped")
        check(f"{act}/{d}: {len(f)} poses, all distinct",
              len(set(f)) == len(f))

print("\nback is not front (the torso occludes what is in front of it):")
for act in ("walk", "attack", "damage"):
    front = action_lib.frames(act, "s", body_plan="quadruped")
    back = action_lib.frames(act, "n", body_plan="quadruped")
    check(f"{act}: back list differs from front", front != back)

print("\nunsupported actions are refused BY ABSENCE, not by a list:")
check("cast is unsupported for quadruped",
      not action_lib.supports("cast", "quadruped"))
check("use is unsupported for quadruped",
      not action_lib.supports("use", "quadruped"))
check("cast IS supported for humanoid",
      action_lib.supports("cast", "humanoid"))
check("unsupported() names exactly the two",
      sorted(action_lib.unsupported(
          ["idle", "cast", "walk", "use"], "quadruped")) == ["cast", "use"])

print("\nframes() RAISES for an unsupported body - it must not fall back:")
try:
    action_lib.frames("cast", "s", body_plan="quadruped")
    check("cast/quadruped raises", False, "it returned humanoid poses")
except KeyError:
    check("cast/quadruped raises instead of returning humanoid poses", True)

print("\nthe API refuses at submit, with the agreed error kind:")


def spec(**kw):
    return jobs.JobSpec(**kw)


try:
    jobs.validate_body_plan(spec(prompt="x", body_plan="quadruped",
                                 actions=["idle", "cast"]))
    check("quadruped + cast -> 422", False, "it was allowed")
except Exception as e:  # noqa: BLE001
    hdr = (getattr(e, "headers", None) or {}).get("X-Error-Kind")
    check(f"quadruped + cast -> 422 {jobs.BODY_PLAN_ERROR_KIND}",
          getattr(e, "status_code", None) == 422
          and hdr == jobs.BODY_PLAN_ERROR_KIND, f"header={hdr!r}")
    check("the refusal says the job was not queued",
          "NOT queued" in str(getattr(e, "detail", "")))
    check("the refusal names the offending action",
          "cast" in str(getattr(e, "detail", "")))

for kw in (dict(prompt="x", body_plan="quadruped", actions=["idle", "walk"]),
           dict(prompt="x", actions=["idle", "cast"]),
           dict(prompt="x", body_plan="humanoid", actions=["cast", "use"])):
    try:
        jobs.validate_body_plan(spec(**kw))
        check(f"allowed: {kw.get('body_plan')} + {kw['actions']}", True)
    except Exception as e:  # noqa: BLE001
        check(f"allowed: {kw.get('body_plan')} + {kw['actions']}", False,
              str(getattr(e, "detail", e)))

print("\nan unknown body is rejected by the model, not drawn:")
for bad in ("spider", "serpent", "slime", "winged"):
    try:
        spec(prompt="x", body_plan=bad)
        check(f"body_plan={bad!r} rejected", False, "it was accepted")
    except Exception:  # noqa: BLE001
        check(f"body_plan={bad!r} rejected", True)

print("\nnothing changes when no body_plan is sent:")
d = spec(prompt="x").model_dump()
check("body_plan defaults to None", d.get("body_plan") is None)
check("humanoid poses are untouched by the new key",
      "arms at sides" in " ".join(action_lib.frames("idle", "e")).lower())
check("the atlas omits body_plan entirely when unset",
      "body_plan" not in engines.provenance("diffusers"))

print("\nthe atlas echoes the body that drew the pixels:")
p = engines.provenance("diffusers", body_plan="quadruped")
check("engine.body_plan.value is the body used",
      p.get("body_plan", {}).get("value") == "quadruped", repr(p.get("body_plan")))
check("engine.body_plan.source is 'requested' (detection was dropped)",
      p.get("body_plan", {}).get("source") == "requested")

print("\na REDRAW reads only config.json - the body must survive there:")
src = open("/app/scripts/build-sheet.py").read()
check("actions-encode writes body_plan into cfg",
      'cfg["body_plan"] = a.body_plan' in src)
check("_action_plan reads body_plan from cfg, not from an argument",
      'body_plan = cfg.get("body_plan")' in src)
# EVERY pose lookup must pass a body plan, not just the one in _action_plan.
# The first version of this test asserted there was a single call site; there
# were four, two of them in the REDRAW paths, and all three extra ones would
# have silently re-rendered a quadruped from humanoid poses. Counting calls
# was the wrong assertion - this checks the property that matters.
# Parsed with `ast`, not grepped: the first version used a regex and flagged
# two DOCSTRING lines that merely quote the call. A test that cannot tell code
# from prose will be silenced by whoever hits that false positive.
import ast  # noqa: E402

calls = [n for n in ast.walk(ast.parse(src))
         if isinstance(n, ast.Call)
         and isinstance(n.func, ast.Attribute)
         and n.func.attr == "frames"
         and isinstance(n.func.value, ast.Name)
         and n.func.value.id == "action_lib"]
missing = [n.lineno for n in calls
           if not any(k.arg == "body_plan" for k in n.keywords)]
check(f"all {len(calls)} real pose lookups pass a body_plan",
      not missing, f"missing at line(s) {missing}")

print(f"\n{PASSED} passed, {len(FAILED)} failed")
for f in FAILED:
    print(f"  - {f}")
sys.exit(1 if FAILED else 0)
