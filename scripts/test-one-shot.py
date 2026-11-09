#!/usr/bin/env python3
"""One-shot actions (death): selection, exemptions, catalog. CPU only.

`death` is played once and held on its last frame, so unlike a loop it must
END on its last pose whatever frame count is asked for, and two QA checks that
assume a standing body (`facing`, `close_up`) do not apply once it falls.
`border` stays enforced - a held frame cut at the cell edge is the defect.

Run: make test-one-shot
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/app")
sys.path.insert(0, os.path.join(HERE, "..", "src", "sprite_generator"))

import actions as A  # noqa: E402
import sheet_qc  # noqa: E402

failures = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f" - {detail}" if detail else ""))
    if not ok:
        failures.append(name)


full = A.frames("death", "e")
check("death has 6 side poses", len(full) == 6, str(len(full)))
four = A.frames("death", "e", 4)
check("4 frames = poses 0,2,3,5 (ends lying)",
      four == [full[0], full[2], full[3], full[5]])
check("1 frame = the held pose alone", A.frames("death", "e", 1) == [full[5]])
check("6 frames = all of them", A.frames("death", "e", 6) == full)
check("a LOOP is still cut short, not spread",
      A.frames("walk", "e", 4) == A.frames("walk", "e")[:4])
q4 = A.frames("death", "e", 4, body_plan="quadruped")
check("the quadruped death also ends lying down",
      "lying" in q4[-1], q4[-1])
check("death is one-shot; walk is not",
      A.one_shot("death") and not A.one_shot("walk"))

check("frame 0 (still upright) is judged on everything",
      A.qc_exempt("death", 0) == ())
check("from frame 1, facing and close_up are exempt",
      set(A.qc_exempt("death", 2)) == {"facing", "close_up"})
check("walk has no exemptions", A.qc_exempt("walk", 3) == ())

m = {"figure_ratio": 2.0, "border_frac": 0.5, "lean": 0.3, "view_lean": -0.3,
     "backdrop_frac": 0.0, "identity": 0.0}
bad = sheet_qc.failures(m)
check("unexempted, the lying-body metrics fail close_up/border/facing",
      {"close_up", "border", "facing"} <= set(bad), str(bad))
bad = sheet_qc.failures(m, exempt=A.qc_exempt("death", 3))
check("exempted: facing and close_up dropped, BORDER still fails",
      bad == ["border"], str(bad))

cat = {a["id"]: a for a in A.catalog()["actions"]}
check("the catalog lists death", "death" in cat)
check("...as one_shot, max_frames 6, both body plans",
      cat.get("death", {}).get("one_shot") is True
      and cat["death"]["max_frames"] == 6
      and cat["death"]["body_plans"] == ["humanoid", "quadruped"],
      str(cat.get("death")))
seven = ["idle", "walk", "attack", "cast", "damage", "death", "use"]
check("7 actions incl. death still allow 6 frames (death does not cap)",
      A.max_frames(seven, ["s", "e", "n", "w"]) == 6,
      str(A.max_frames(seven, ["s", "e", "n", "w"])))
check("a quadruped can be asked for death",
      A.supports("death", "quadruped"))

print()
if failures:
    print(f"{len(failures)} FAILED")
    sys.exit(1)
print("ALL OK")
