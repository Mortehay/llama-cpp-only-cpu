#!/usr/bin/env python3
"""Effect sprites (vfx.py, /api/vfx): keying, orientation, loops, limits. CPU only.

Synthetic keyframes stand in for the model, so every property is checked on
an input whose truth is known:

  1. keying: black -> alpha 0 and a bright pixel -> alpha ~1 (additive); white
     -> alpha 0 and dark colour recovered (alpha, for dark effects);
  2. a projectile drawn diagonally with its head bottom-LEFT comes out
     horizontal with the head on the RIGHT;
  3. loops are seamless: frame n of a period-n loop equals frame 0;
  4. a burst ends near-empty and is not a loop;
  5. strip size, atlas fields, the PNG cap, and the API's 422s.

Run: make test-vfx
"""

import io
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/app")
sys.path.insert(0, os.path.join(HERE, "..", "src", "sprite_generator"))

import vfx  # noqa: E402

failures = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f" - {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def canvas(bg):
    return Image.new("RGB", (512, 512), bg)


# --- 1. keying ---------------------------------------------------------------
im = canvas((0, 0, 0))
d = ImageDraw.Draw(im)
d.ellipse((200, 200, 312, 312), fill=(255, 140, 20))
k = np.asarray(vfx.key(im, "additive"))
check("additive: black background keys to alpha 0", k[5, 5, 3] == 0)
check("additive: a bright orange pixel keys to alpha ~1", k[256, 256, 3] > 240,
      str(k[256, 256]))

im = canvas((255, 255, 255))
d = ImageDraw.Draw(im)
d.ellipse((200, 200, 312, 312), fill=(60, 20, 90))
k = np.asarray(vfx.key(im, "alpha"))
check("alpha: white background keys to alpha 0", k[5, 5, 3] == 0)
check("alpha: a dark purple pixel keys to high alpha", k[256, 256, 3] > 180,
      str(k[256, 256]))
check("alpha: the dark colour is recovered (not washed out)",
      int(k[256, 256, :3].max()) < 140, str(k[256, 256, :3]))

# --- 2. orientation ------------------------------------------------------------
im = canvas((0, 0, 0))
d = ImageDraw.Draw(im)
d.line((380, 130, 120, 390), fill=(120, 40, 10), width=26)       # dim tail
d.ellipse((90, 360, 150, 420), fill=(255, 230, 120))             # bright head
o = vfx.orient_right(vfx.crop(vfx.key(im, "additive")))
ang = vfx.principal_angle(o)
check("projectile axis is horizontal after orient_right",
      min(abs(ang), abs(abs(ang) - 180)) < 8, f"{ang:.1f} deg")
arr = np.asarray(o).astype(np.float32) / 255
a = arr[..., 3]
# Ground truth by HUE, not brightness: the head was drawn pale yellow (high
# green), the tail dark red (green ~0.33 of red after un-premultiplying).
head = (a > 0.3) & (arr[..., 1] > 0.7 * np.maximum(arr[..., 0], 1e-3))
hx = np.nonzero(head)[1]
check("...with the yellow head on the RIGHT half",
      len(hx) > 0 and hx.mean() > o.width / 2,
      f"head at x={hx.mean():.0f} of {o.width}" if len(hx) else "no head")

# --- 3/4. animators ------------------------------------------------------------
ring = canvas((0, 0, 0))
ImageDraw.Draw(ring).ellipse((120, 120, 392, 392), outline=(80, 160, 255),
                             width=28)
base = vfx.fit(vfx.crop(vfx.key(ring, "additive")), 64, 64, 0.8)
for kind in ("aura", "projectile", "beam"):
    b = base if kind != "beam" else vfx.fit(vfx.crop(vfx.key(ring, "additive")),
                                            256, 64, 0.9)
    fr = vfx.animate(b, kind, 8, seed=3, count=9)
    same = np.array_equal(np.asarray(fr[0]), np.asarray(fr[8]))
    check(f"{kind}: frame 8 of a period-8 loop equals frame 0 (seamless)", same)
fr = vfx.animate(base, "burst", 8, seed=3)
first = max(np.asarray(f)[..., 3].sum() for f in fr)
last = np.asarray(fr[-1])[..., 3].sum()
check("burst: the last frame is near-empty", last < 0.05 * first,
      f"{last / max(first, 1):.3f} of the fullest")

# --- 5. build ------------------------------------------------------------------
for kind, size, frames in (("aura", 64, 8), ("projectile", 48, 6),
                           ("burst", 64, 10), ("beam", 32, 8),
                           ("shell", 96, 8), ("slash", 64, 6)):
    strip, atlas, png = vfx.build(ring, kind=kind, frames=frames, size=size,
                                  blend="additive", colors=16, seed=7)
    cw, ch = vfx.cell_size(kind, size)
    check(f"{kind}: strip is {frames * cw}x{ch}",
          strip.size == (frames * cw, ch), str(strip.size))
    check(f"{kind}: atlas has frames/fps_hint/loop/blend/pivot/cell",
          {"frames", "fps_hint", "loop", "blend", "pivot", "cell"} <= set(atlas)
          and atlas["cell"] == {"w": cw, "h": ch} and atlas["frames"] == frames)
    want_loop = kind not in vfx.ONE_SHOT
    check(f"{kind}: loop flag is {want_loop}", atlas["loop"] is want_loop)
    check(f"{kind}: PNG under the cap and decodable",
          len(png) <= vfx.MAX_PNG_BYTES
          and Image.open(io.BytesIO(png)).size == strip.size, f"{len(png)} B")
    if kind in vfx.ORIENTED:
        check(f"{kind}: pivot is the tail (left), orientation right",
              atlas["pivot"]["x"] < 0.5 and atlas["orientation"] == "right",
              str(atlas["pivot"]))

    if kind == "shell":
        check("shell: the cell is 2:3, size is the height",
              (cw, ch) == (64, 96), f"{cw}x{ch}")
        check("shell: pivot is the centre",
              atlas["pivot"] == {"x": 0.5, "y": 0.5}, str(atlas["pivot"]))

# --- shell: upright, hollow, outline fixed --------------------------------------
oval = canvas((0, 0, 0))
ImageDraw.Draw(oval).ellipse((150, 60, 362, 452), outline=(90, 170, 255),
                             width=26)
# A translucent veil across the middle, as "a barrier of shield plates" may
# come back: allowed (under the guard), but thinned so the body shows through.
ImageDraw.Draw(oval).ellipse((190, 110, 322, 402), fill=(40, 70, 110))
sframes = vfx.animate(vfx._hollow(vfx.fit_shell(vfx.crop(vfx.key(oval, "additive")),
                                                64, 96, 0.94)),
                      "shell", 8, seed=5, count=9)
check("shell: frame 8 of a period-8 loop equals frame 0 (seamless)",
      np.array_equal(np.asarray(sframes[0]), np.asarray(sframes[8])))
masks = [np.asarray(f)[..., 3] > 0 for f in sframes[:8]]
check("shell: the outline does not move (same opaque pixels every frame)",
      all(np.array_equal(masks[0], m) for m in masks[1:]))
strip, atlas, _ = vfx.build(oval, kind="shell", frames=8, size=96,
                            blend="additive", colors=16, seed=5)
sa = np.asarray(strip)[..., 3].astype(np.float32)[:, :64]
centre = sa[38:58, 24:40].mean()
rim = sa.max()
check("shell: the middle is see-through (<= 25% of the rim's alpha)",
      centre <= 0.25 * rim, f"centre {centre:.0f} vs rim {rim:.0f}")
check("shell: atlas reports the raw centre alpha",
      0 < atlas.get("centre_alpha_raw", -1) <= vfx.SHELL_FILLED_MAX,
      str(atlas.get("centre_alpha_raw")))
solid = canvas((0, 0, 0))
ImageDraw.Draw(solid).ellipse((150, 60, 362, 452), fill=(200, 160, 90))
try:
    vfx.build(solid, kind="shell", frames=4, size=96, blend="additive",
              colors=16, seed=1)
    check("shell: a solid-middle keyframe (a painted figure) is refused", False)
except vfx.FilledShellError as e:
    check("shell: a solid-middle keyframe (a painted figure) is refused",
          isinstance(e, vfx.BackgroundError), str(e)[:70])

# --- slash: crescent turned to bulge right, one swing, ends empty ---------------
cres = canvas((0, 0, 0))
# A crescent bulging to the upper-LEFT: arc of a circle centred bottom-right.
ImageDraw.Draw(cres).arc((60, 60, 452, 452), start=150, end=300,
                         fill=(255, 240, 200), width=30)
o = vfx.orient_crescent(vfx.crop(vfx.key(cres, "additive")))
ang = vfx.principal_angle(o)
check("slash: the chord is vertical after orient_crescent",
      abs(abs(ang) - 90) < 10, f"{ang:.1f} deg")
oa = np.asarray(o)[..., 3] > 12
check("slash: the arc bulges RIGHT (shape centroid right of the box centre)",
      np.nonzero(oa)[1].mean() > o.width / 2,
      f"{np.nonzero(oa)[1].mean():.0f} of {o.width}")
sbase = vfx.fit(o, 64, 64, 0.9)
sl = [np.asarray(f)[..., 3].sum() for f in vfx.animate(sbase, "slash", 8, 2)]
full = np.asarray(sbase)[..., 3].sum()
check("slash: the swing ends empty", sl[-1] < 0.02 * full,
      f"{sl[-1] / full:.3f}")
check("slash: mid-swing shows most of the arc", max(sl) > 0.6 * full,
      f"{max(sl) / full:.2f}")
top_first = np.asarray(vfx.animate(sbase, "slash", 8, 2)[0])[..., 3]
check("slash: it sweeps top to bottom (frame 0 has more top than bottom)",
      top_first[:32].sum() > top_first[32:].sum())
one = vfx.animate(sbase, "slash", 1, 2)
check("slash: a 1-frame slash is the whole arc",
      np.array_equal(np.asarray(one[0]), np.asarray(sbase)))

# Noise INSIDE a black border: the border keeps the background guard happy,
# so this exercises the PNG cap rather than the guard.
noise = canvas((0, 0, 0))
noise.paste(Image.fromarray(np.random.default_rng(0).integers(
    0, 255, (440, 440, 3), dtype=np.uint8), "RGB"), (36, 36))
try:
    _, atlas, png = vfx.build(noise, kind="aura", frames=64, size=128,
                              blend="additive", colors=64, seed=1)
    check("a worst-case noise strip is brought under the PNG cap",
          len(png) <= vfx.MAX_PNG_BYTES,
          f"{len(png)} B at {atlas['colors']} colours")
except ValueError as e:
    check("a worst-case noise strip fails with the cap named",
          "cap" in str(e), str(e))

# --- the background guard --------------------------------------------------------
# The SDXL failure, reproduced: an effect on a mid-grey backdrop when black
# was asked for. Keying it would keep the grey square as part of the effect.
grey = Image.new("RGB", (512, 512), (128, 128, 132))
ImageDraw.Draw(grey).ellipse((150, 150, 362, 362), outline=(255, 120, 20),
                             width=30)
try:
    vfx.build(grey, kind="aura", frames=4, size=64, blend="additive",
              colors=16, seed=1)
    check("a grey-background keyframe is refused, not shipped", False)
except vfx.BackgroundError as e:
    check("a grey-background keyframe is refused, not shipped", True, str(e)[:70])
check("a white background passes for blend=alpha",
      vfx.background_ok(canvas((255, 255, 255)), "alpha")[0])
check("...and fails for blend=additive",
      not vfx.background_ok(canvas((255, 255, 255)), "additive")[0])

# Beam ends: a rendered beam fades out at both tips; after trimming, the
# segment must be as solid at its ends as in its middle, or every tiled
# segment shows a seam.
bm = canvas((0, 0, 0))
dd = ImageDraw.Draw(bm)
for x in range(40, 472):
    edge = min(x - 40, 471 - x) / 60.0          # fades over 60 px at each tip
    v = int(255 * max(0.15, min(1.0, edge)))
    dd.line((x, 236, x, 276), fill=(v // 2, 0, v))
_, _, bpng = vfx.build(bm, kind="beam", frames=1, size=32, blend="additive",
                       colors=16, seed=1)
barr = np.asarray(Image.open(io.BytesIO(bpng)).convert("RGBA"))[..., 3]
mid = barr[:, barr.shape[1] // 2].max()
ends = min(barr[:, 2].max(), barr[:, -3].max())
check("beam: segment ends are >= 60% as solid as its middle (no seam)",
      ends >= 0.6 * mid, f"ends {ends} vs mid {mid}")

# --- API validation ------------------------------------------------------------
import vfx_api  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from pydantic import ValidationError  # noqa: E402

for bad, why in (({"prompt": "fire", "kind": "bolt"}, "unknown kind"),
                 ({"prompt": "fire", "kind": "aura", "frames": 65}, "65 frames"),
                 ({"prompt": "fire", "kind": "aura", "blend": "screen"},
                  "unknown blend")):
    try:
        vfx_api.VfxSpec(**bad)
        check(f"spec refuses {why}", False)
    except ValidationError:
        check(f"spec refuses {why}", True)
for spec, why in ((vfx_api.VfxSpec(prompt="arcane", kind="beam", size=128,
                                   frames=20), "a 10240 px wide strip"),
                  (vfx_api.VfxSpec(prompt="fire", kind="burst", loop=True),
                   "a looping burst"),
                  (vfx_api.VfxSpec(prompt="steel", kind="slash", loop=True),
                   "a looping slash"),
                  (vfx_api.VfxSpec(prompt="ice", kind="shell", loop=False),
                   "a one-shot shell")):
    try:
        vfx_api.validate(spec)
        check(f"422 for {why}", False)
    except HTTPException as e:
        check(f"422 for {why}", e.status_code == 422, e.detail[:60])
check("keyframe prompts carry no negation and no 'transparent'",
      all(" no " not in vfx.keyframe_prompt(k, "fire", b)
          and "transparent" not in vfx.keyframe_prompt(k, "fire", b)
          for k in vfx.KINDS for b in vfx.BLENDS))

print()
if failures:
    print(f"{len(failures)} FAILED")
    sys.exit(1)
print("ALL OK")
