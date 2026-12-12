#!/usr/bin/env python3
"""Does SHOWING the pose (a skeleton image) beat TELLING it (pose text)?

    # 1. CPU only, runs anywhere - draw the skeletons and eyeball the fit
    probe-pose-skeleton.py skeletons <concept.png> --direction e --out DIR

    # 2. GPU - the direction view the cells are conditioned on (or --view
    #    an existing job's dir_<d>.png and skip this)
    make gpu-run LABEL=pose-probe CMD="python /app/scripts/probe-pose-skeleton.py \
        view /app/images/<concept>.png --direction e"

    # 3. GPU - one variant per invocation (see below for why)
    for v in 0 1 2; do
      make gpu-run LABEL=pose-probe CMD="python /app/scripts/probe-pose-skeleton.py \
          render /app/images/<concept>.png --direction e --variant $v"
    done

    # 4. CPU - one contact sheet + a table of the numbers
    probe-pose-skeleton.py compare <concept.png> --direction e --out DIR

STANDALONE ON PURPOSE. Nothing in the conveyor imports this file and it
patches no module state; it calls the same `qwen_edit.encode_cells` /
`denoise_cells` that `build-sheet.py` calls, with the same angles scale
(0.4), reference size (engines.REF_SIZE) and seed handling, so variant 0 is
what production renders today. Outputs go to their own directory
(default /app/images/_pose_probe), never into a job's work dir.

THE HYPOTHESIS

Most action-cell failures on record are failures to READ POSE WORDS, not to
keep identity: the lateralised text ("right arm forward") sets the facing,
an arm direction with no height reads as pointing, left/right-swapped frames
collapse head-on, and the weapon vanishes because no pose names it. See
CLAUDE.md "Turnaround rows" and the pose-text entries under "Sheet cells".
Qwen-Image-Edit-2509+ takes several reference images and its model card
claims native keypoint-map understanding. If that survives the Q2_K quant
and the 4-step Lightning LoRA, a skeleton carries the pose with no words to
misread. Nobody has measured it here - that is what this is for.

VARIANTS

    0  text           production: [view], "<camera>, the character is <pose>"
    1  skeleton       [view, skeleton], "<camera>, the character from
                      Picture 1 in the exact pose of the skeleton in
                      Picture 2, ..." - NO pose words at all
    2  skeleton+text  both: the skeleton AND the production pose text
    3  overlay        ONE image: the skeleton drawn over the view, and
                      "redraw ... in the pose of the stick figure drawn over
                      it, then remove the stick figure" - no pose words

"Picture N" is the wording QwenImageEditPlusPipeline's own prompt template
uses to label each reference, which is why the prompt names them that way.

ONE VARIANT PER INVOCATION, same reason as try-quarter-hints.py: each is a
text-encoder load then a transformer load, and doing several in one process
fragments the allocator enough to fail a later load with GiB nominally free.

WHAT TO READ IN THE RESULT

  * the contact sheet first - open it. Every metric here is a proxy and
    this repo has a long record of proxies agreeing with each other while
    the picture said otherwise.
  * `facing`   head lean vs the view's lean (sheet_qc.head_lean). "dormant"
               when either is under LEAN_MIN, as in production.
  * `area`     figure area / the view's. Over QC_FIGURE_RATIO_MAX (1.40) is
               the close-up signature.
  * `top`      the figure touches the top edge (head cut, or a raised
               weapon - check which by eye).
  * `mean_step`, `min_pair`  row motion on 512 px cutouts, and the closest
               pair of ANY two frames (not only consecutive - `duplicates`
               in the atlas misses non-adjacent copies).

RESULTS, 2026-12-12, zombie core_8ba04b62db43, walk e, seed 1916017834,
Q2_K + Lightning 4 steps, ref 768. READ BY EYE - the metrics missed the
headline (v0's two right-facing frames scored "dormant", not "FLIPPED").

    run  variant         facing (eye)      copies     framing        s/cell
    r1   0 text          2/6 face RIGHT    f2 = f5    full body      22.6
    r1   1 skeleton      6/6 left          none       head cut 6/6   34.1
    r1   2 skel+text     6/6 left          none       head+feet cut  34.1
    r2   1 skeleton      6/6 left          none       head+feet cut  33.5
    r2   2 skel+text     6/6 left          none       head+feet cut  33.5
    r3   3 overlay       3/6 face RIGHT    f2 ~ f5    full body      22.6
    r4   1 skel, view .75 6/6 left (eye)    none       feet OK, hair  34.1
                                                      clipped 6/6
    r5   1 skel, view .60 6/6 left (eye)    none       FULL BODY,     ~34
                                                      top touch 0/6

  * The skeleton FIXES facing and frozen frames on this subject - the two
    things pose text is worst at. One subject, one seed: a hypothesis
    supported, not settled.
  * It BREAKS framing: every skeleton cell is zoomed in. Shrinking the
    skeleton to 0.85 (r2) did not widen the shot - the zoom does not follow
    the skeleton's size. Cause unknown; the second reference image itself
    is the prime suspect.
  * r1's clause invented weapons and bony limbs (see SKELETON_CLAUSE); r2's
    wording removed both, but r2 v1 frame 5 has a black stroke that looks
    like the pose map bleeding through.
  * +50% per cell for the second reference (22.6 -> ~34 s).
  * r3 (one image, stick figure drawn over the view): framing is perfect
    and the strokes are removed cleanly - but the POSE IS IGNORED. All six
    frames stand still, and three face the wrong way. The model treats the
    strokes as dirt to clean, not as an instruction. So the pose only takes
    when the map is a SEPARATE reference - the path that zooms.
  * r4/r5: shrinking the VIEW reference (--view-scale, white margin)
    shrinks the output figure - the zoom follows the CHARACTER reference,
    not the skeleton. At 0.60 every frame is a full body with the head
    clear, faces the view's way, and reads as a real contact / down /
    passing walk. That is the first configuration to beat production on
    every axis measured here except cost (+50%/cell).
    Residuals: figure size varies per frame (area 0.64-0.97 of the view;
    the passing frames come out smaller), and eye colour drifts
    (orange / yellow / white). `facing` scored two r4 frames FLIPPED that
    face correctly by eye - a stride leans the body - so do not gate on it.

THINGS THAT MAY CONFOUND IT (read before concluding "skeletons don't work")

  * Skeleton proportions are `poses.Y`: chibi, ~4 heads tall, tuned for the
    old SD1.5 cores. A taller Qwen-rendered figure gets a skeleton
    stretched to its bounding box with the head too big. The `skeletons`
    stage writes an overlay so the mismatch is visible before GPU is spent.
  * The skeleton is a black image, and the edit pipeline VAE-encodes every
    reference. Watch for black backdrops leaking into cells (`backdrop`).
  * A second reference is more vision tokens: expect each cell to be
    slower, and the encode to use more VRAM. The log carries both.
  * The walk is the only action with a skeleton cycle authored here to
    match the pose text frame for frame (WALK_E6). Other actions borrow
    `poses.cycle_for()`, which has 4 phases and its own ordering, so
    variant 2 can pair a skeleton with text describing a different frame.
"""

import argparse
import json
import os
import sys
import time

_here = os.path.dirname(os.path.abspath(__file__))
for _c in (os.path.join(_here, "..", "src", "sprite_generator"),
           os.path.dirname(_here), "/app"):
    if os.path.isfile(os.path.join(_c, "qwen_edit.py")):
        sys.path.insert(0, _c)
        break

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import actions as action_lib  # noqa: E402
import poses  # noqa: E402

SIZE = 512

VARIANTS = [
    {"name": "text", "skeleton": False, "pose_text": True},
    {"name": "skeleton", "skeleton": True, "pose_text": False},
    {"name": "skeleton+text", "skeleton": True, "pose_text": True},
    # ONE image: the stick figure drawn ON the view. Added after r1/r2: every
    # two-image cell came back zoomed in, and shrinking the skeleton did not
    # change that, so the second reference itself is the suspect. This also
    # drops the +50% cost of a second reference.
    {"name": "overlay", "skeleton": "overlay", "pose_text": False},
]

OVERLAY_CLAUSE = os.environ.get(
    "POSE_PROBE_OVERLAY_CLAUSE",
    "redraw the character in the pose of the coloured stick figure drawn "
    "over it, then remove the stick figure, same outfit, plain white "
    "background")


def pad_view(view: Image.Image, scale: float) -> Image.Image:
    """The view shrunk to `scale` and centred on a white canvas.

    Added after r1-r3: a separate skeleton reference is the only way the
    pose got through, and every such cell came back zoomed in. If the model
    takes its framing from the reference, a smaller figure there should give
    a smaller figure in the output, with margin above the head.
    """
    if scale == 1.0:
        return view
    im = view.convert("RGB").resize((SIZE, SIZE))
    n = int(round(SIZE * scale))
    small = im.resize((n, n), Image.LANCZOS)
    a = np.asarray(im, dtype=np.int16)
    bg = tuple(int(x) for x in np.median(
        np.stack([a[0, 0], a[0, -1], a[-1, 0], a[-1, -1]]), axis=0))
    out = Image.new("RGB", (SIZE, SIZE), bg)
    out.paste(small, ((SIZE - n) // 2, (SIZE - n) // 2))
    return out


def overlay(view: Image.Image, skel: Image.Image) -> Image.Image:
    """The skeleton's coloured strokes pasted over the view (black = clear)."""
    base = view.convert("RGB").resize((SIZE, SIZE))
    sk = skel.convert("RGB").resize((SIZE, SIZE))
    m = Image.fromarray(
        (np.asarray(sk).max(axis=2) > 40).astype(np.uint8) * 255, "L")
    base.paste(sk, (0, 0), m)
    return base

# Round 1 (2026-12-12, zombie core_8ba04b62db43) used
#   "the character from Picture 1 in the exact pose of the skeleton in
#    Picture 2, same outfit, same held weapon, plain white background"
# and BOTH nouns backfired: "same held weapon" made the model INVENT a gun
# or club for an unarmed zombie in most frames, and "skeleton" was read
# literally (bony ribs and limbs on v1 frame 1). Name a weapon only when the
# character actually carries one; do not call the map a skeleton.
SKELETON_CLAUSE = os.environ.get(
    "POSE_PROBE_CLAUSE",
    "the character from Picture 1, posed exactly like the stick figure "
    "pose map in Picture 2, same outfit, plain white background")

# A six-phase side walk, facing screen-right, authored to match the
# `walk` side-family pose TEXT frame for frame - so variant 2 never pairs a
# skeleton with words describing a different frame. Probe-local on purpose:
# poses.WALK_SIDE (4 phases) is what the old SD1.5 step-2 path uses, and
# changing it would change that path.
#
#   text frame 0  left leg forward heel down, right arm forward   contact
#   text frame 1  weight onto the left leg, body lowest           down
#   text frame 2  legs together, right leg passing, highest        passing
#   text frame 3  right leg forward heel down, left arm forward    contact
#   text frame 4  weight onto the right leg, body lowest           down
#   text frame 5  legs together, left leg passing, highest         passing
#
# _build takes (right, left) for wrists and ankles; facing right, forward
# is +x. `lift` is negative for the down poses (the body drops).
_b = poses._build
WALK_E6 = [
    _b(True, ((0.62, 0.55), (0.38, 0.56)), ((0.38, 0.93), (0.64, 0.92))),
    _b(True, ((0.56, 0.57), (0.42, 0.58)), ((0.40, 0.88), (0.56, 0.93)),
       lift=-0.02),
    _b(True, ((0.53, 0.58), (0.47, 0.60)), ((0.52, 0.82), (0.50, 0.95)),
       lift=0.025),
    _b(True, ((0.38, 0.56), (0.62, 0.55)), ((0.64, 0.92), (0.38, 0.93))),
    _b(True, ((0.42, 0.58), (0.56, 0.57)), ((0.56, 0.93), (0.40, 0.88)),
       lift=-0.02),
    _b(True, ((0.47, 0.60), (0.53, 0.58)), ((0.50, 0.95), (0.52, 0.82)),
       lift=0.025),
]

# Which directions this probe can drive. Production renders e/ne/se and
# s/n and mirrors the west; of those, a skeleton exists here only for a
# profile facing right (e) and head-on (s, se - se is the FRONT family and
# collapses onto the front view anyway, per CLAUDE.md). A back view needs a
# skeleton with no face keypoints, which poses.py does not author.
SUPPORTED = ("e", "s", "se")


def cycle(action: str, d: str):
    if action == "walk" and d == "e":
        return WALK_E6
    side = action_lib.family(d) == "side"
    # cycle_for matches on substrings ("walk right" -> WALK_SIDE), so ask
    # for the variant that matches the view family.
    c = poses.cycle_for(f"{action} right" if side else action)
    if c is None:
        raise SystemExit(f"poses.py has no cycle for {action!r}")
    if poses.is_side_view(c) != side:
        raise SystemExit(
            f"poses.py's {action!r} cycle is a "
            f"{'profile' if poses.is_side_view(c) else 'front'} skeleton, "
            f"which cannot drive the {d!r} ({action_lib.family(d)}) view")
    print(f"note: {action!r} uses poses.cycle_for's {len(c)}-phase cycle; "
          f"its order is NOT matched to the pose text", file=sys.stderr)
    return c


def figure_mask_cpu(img: Image.Image, tol: int = 40, min_run: int = 4):
    """Pixels that differ from the corner colour, with stray noise dropped.

    Cheap and CPU-only, so the skeleton stage needs no model. Rows/columns
    holding fewer than `min_run` figure pixels are treated as empty, as a
    guard against speckle. NOTE: a box spanning nearly the whole canvas
    vertically is NORMAL here - the angles LoRA frames edge to edge (the
    first real view measured rows 9-507), and square_box then widens it to
    that height. That is not noise; do not "fix" it.
    """
    a = np.asarray(img.convert("RGB").resize((SIZE, SIZE)), dtype=np.int16)
    corner = np.median(np.stack([a[0, 0], a[0, -1], a[-1, 0], a[-1, -1]]),
                       axis=0)
    m = np.abs(a - corner).max(axis=2) > tol
    m[m.sum(axis=1) < min_run, :] = False
    m[:, m.sum(axis=0) < min_run] = False
    return m


def figure_box(img: Image.Image):
    """Bounding box of the CPU figure mask. The overlay shows when it is off."""
    ys, xs = np.nonzero(figure_mask_cpu(img))
    if len(ys) < 50:
        return (0, 0, SIZE, SIZE)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1,
            int(ys.max()) + 1)


def square_box(box):
    """A square of the figure's height, centred on it horizontally.

    render_skeleton scales x by box WIDTH and y by box HEIGHT, while
    poses._solve_joint lays limbs out in one isotropic unit. Handing it a
    tall narrow figure box (a profile is ~0.2 as wide as it is tall) crushes
    every stride to a vertical line - measured on the first smoke run here.
    poses.py's coordinates assume a square box; give it one.
    """
    x0, y0, x1, y1 = box
    h = y1 - y0
    cx = (x0 + x1) / 2
    return (int(round(cx - h / 2)), y0, int(round(cx + h / 2)), y1)


def view_lean(view: Image.Image):
    """sheet_qc.head_lean on the CPU mask: + leans right, - left."""
    import sheet_qc
    return sheet_qc.head_lean(figure_mask_cpu(view))


def flip_x(kp):
    """Mirror the coordinates WITHOUT swapping left/right labels.

    poses._mirror swaps labels, which is right for "the same figure seen in
    a mirror" but wrong here: the pose text says "left leg forward", and a
    left-facing figure with its LEFT leg forward is what has to be drawn.
    So only x flips; the left leg stays the left leg.
    """
    return {i: (None if p is None else (1.0 - p[0], p[1]))
            for i, p in kp.items()}


def skeletons(view: Image.Image, action: str, d: str, frames: int,
              facing: str = "auto", scale: float = 1.0):
    """Skeletons fitted to the view, turned to face the way the VIEW faces.

    The `e` view is documented as facing screen-right, but the first real
    run of this probe (zombie core_8ba04b62db43, seed 1916017834) came back
    facing LEFT. A right-facing skeleton against a left-facing view would
    test the conflict, not the skeleton - so profile skeletons follow the
    view unless --skeleton-facing says otherwise.
    """
    box = square_box(figure_box(view))
    if scale != 1.0:
        # Shrink toward the FEET, so the ground line stays put. Exists
        # because round 1 came back zoomed in (head cut 6/6) and the
        # skeleton filled the canvas edge to edge - does the zoom follow it?
        x0, y0, x1, y1 = box
        side = (y1 - y0) * scale
        cx = (x0 + x1) / 2
        box = (int(round(cx - side / 2)), int(round(y1 - side)),
               int(round(cx + side / 2)), y1)
    c = cycle(action, d)
    if poses.is_side_view(c):
        if facing == "auto":
            lean = view_lean(view)
            facing = "left" if (lean is not None and lean < 0) else "right"
            print(f"view head lean {lean:+.3f} -> skeleton faces {facing}"
                  if lean is not None else "view lean unreadable -> right",
                  file=sys.stderr)
        if facing == "left" and not poses.faces_left(c):
            c = [flip_x(k) for k in c]
    return [poses.render_skeleton(c[f % len(c)], SIZE, box)
            for f in range(frames)], box


def pose_texts(action: str, d: str, frames: int):
    return action_lib.frames(action, d, frames)


def paths(a):
    tag = f"{a.action}_{a.direction}"
    return {
        "view": os.path.join(a.out, f"view_{a.direction}.png"),
        "skel": lambda f: os.path.join(a.out, f"skel_{tag}_{f}.png"),
        "cell": lambda v, f: os.path.join(a.out, f"v{v}_{tag}_{f}.png"),
        "cut": lambda v, f: os.path.join(a.out, f"v{v}_{tag}_{f}_cut.png"),
        "json": lambda v: os.path.join(a.out, f"v{v}_{tag}.json"),
        "overlay": os.path.join(a.out, f"skel_{tag}_overlay.png"),
        "sheet": os.path.join(a.out, f"compare_{tag}.png"),
    }


def load_view(a, p):
    if a.view:
        return Image.open(a.view).convert("RGB")
    if os.path.isfile(p["view"]):
        return Image.open(p["view"]).convert("RGB")
    return None


def strip(images, cell=192, label=None):
    w = cell * len(images)
    top = 22 if label else 0
    out = Image.new("RGB", (w, cell + top), (255, 255, 255))
    for i, im in enumerate(images):
        if im is None:
            continue
        im = im.convert("RGBA").resize((cell, cell))
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        out.paste(bg.convert("RGB"), (i * cell, top))
    if label:
        ImageDraw.Draw(out).text((6, 5), label, fill=(0, 0, 0))
    return out


# --- stages ---------------------------------------------------------------

def stage_skeletons(a, p):
    view = load_view(a, p)
    src = "view"
    if view is None:
        # No view yet: place against the concept. The box will move once a
        # real direction view exists; re-run this stage after `view`.
        view, src = Image.open(a.concept).convert("RGB"), "concept"
    skels, box = skeletons(view, a.action, a.direction, a.frames,
                            a.skeleton_facing, a.skeleton_scale)
    texts = pose_texts(a.action, a.direction, a.frames)
    for f, s in enumerate(skels):
        s.save(p["skel"](f))
    base = view.resize((SIZE, SIZE)).convert("RGB")
    over = [Image.blend(base, s, 0.55) for s in skels]
    strip(over, label=f"skeleton over {src}, box {box}").save(p["overlay"])
    print(f"{len(skels)} skeleton(s), box {box} from the {src}")
    for f, t in enumerate(texts):
        print(f"  frame {f}: {t}")
    print(f"overlay: {p['overlay']}")


CONCEPT_MODEL = "gguf:qwen-image-2512-Q2_K+lightning8"


def stage_concept(a, p):
    """Make a concept PNG at `a.concept` from --subject, the production way.

    Same model the UI preselects (Qwen-Image-2512 Q2_K + Lightning 8), same
    wrapper `tasks._core_prompt` puts round a subject (copied, not imported:
    tasks.py is the whole worker), same two-process encode/denoise split
    `tasks._qwen_image` runs, then BiRefNet like a real core. Exists because
    a validation run needs subjects and this box had exactly one.
    """
    import subprocess

    import core_models
    import cutout

    if not a.subject:
        raise SystemExit("concept stage needs --subject")
    prompt = (f"a single {a.subject}, one character alone, full body, "
              f"standing, centered, pixel art sprite, 16-bit, sharp focus, "
              f"plain white background")
    lora = core_models.gguf_lora(CONCEPT_MODEL)
    t2i = os.path.join(os.path.dirname(core_models.__file__), "qwen_t2i.py")
    embeds = os.path.join(a.out, "concept_embeds.pt")
    raw = os.path.join(a.out, "concept_raw.png")
    for argv in (["encode", "--prompt", prompt, "--out", embeds],
                 ["denoise", "--embeds", embeds,
                  "--gguf", core_models.gguf_file(CONCEPT_MODEL),
                  "--png", raw, "--seed", str(a.seed),
                  "--lora-repo", lora["repo"], "--lora-weight", lora["weight"],
                  "--steps", str(lora["steps"]), "--cfg", str(lora["cfg"])]):
        subprocess.run([sys.executable, t2i, *argv], check=True)
    os.remove(embeds)
    cutout.cut_out(Image.open(raw).convert("RGB")).save(a.concept)
    print(f"concept: {a.concept}  ({prompt})")


def stage_view(a, p):
    """The direction view, rendered the way turnaround-denoise renders it."""
    import engines
    import qwen_edit

    if a.direction in qwen_edit.MIRRORED_AZIMUTHS:
        raise SystemExit("west azimuths are mirrored in production; probe "
                         f"one of {SUPPORTED}")
    concept = Image.open(a.concept)
    cells = qwen_edit.turnaround_cells(concept, [a.direction])
    embeds = qwen_edit.encode_cells(cells, size=qwen_edit.ENCODE_SIZE)
    views = qwen_edit.denoise_cells(cells, embeds, seed=a.seed, size=SIZE,
                                    with_angles=True, angles_scale=1.0,
                                    ref_size=engines.REF_SIZE)
    view = qwen_edit.unmirror_views(views)[a.direction]
    view.save(p["view"])
    print(f"view: {p['view']}")


def stage_render(a, p):
    import engines
    import qwen_edit
    import sheet_qc

    v = VARIANTS[a.variant]
    view = load_view(a, p)
    if view is None:
        raise SystemExit("no direction view: run the `view` stage first or "
                         "pass --view <dir_<d>.png>")
    # `ref` is what the model is SHOWN; `view` stays the original so the
    # area/facing metrics remain comparable across rounds.
    ref = pad_view(view, a.view_scale)
    if a.view_scale != 1.0:
        ref.save(os.path.join(a.out, f"ref_{a.direction}_{a.view_scale}.png"))
    skels, box = skeletons(ref, a.action, a.direction, a.frames,
                            a.skeleton_facing, a.skeleton_scale)
    texts = pose_texts(a.action, a.direction, a.frames)
    camera = qwen_edit.angle_prompt(a.direction)

    cells = []
    for f in range(a.frames):
        if v["skeleton"] == "overlay":
            prompt = f"{camera}, {OVERLAY_CLAUSE}"
            image = overlay(ref, skels[f])
            image.save(os.path.join(
                a.out, f"v{a.variant}_{a.action}_{a.direction}_{f}_input.png"))
        elif v["skeleton"]:
            prompt = f"{camera}, {SKELETON_CLAUSE}"
            if v["pose_text"]:
                prompt += f", the character is {texts[f]}"
            image = [ref, skels[f]]
        else:
            prompt = f"{camera}, the character is {texts[f]}"
            image = ref
        cells.append({"key": f"{a.action}|{a.direction}|{f}",
                      "image": image, "prompt": prompt})
    print(f"variant {a.variant} ({v['name']}): {len(cells)} cell(s)")
    print(f"  prompt[0]: {cells[0]['prompt']}")

    t0 = time.time()
    embeds = qwen_edit.encode_cells(cells, size=qwen_edit.ENCODE_SIZE)
    t1 = time.time()
    out = qwen_edit.denoise_cells(cells, embeds, seed=a.seed, size=SIZE,
                                  with_angles=True,
                                  angles_scale=a.angles_scale,
                                  ref_size=engines.REF_SIZE)
    t2 = time.time()

    view_mask = sheet_qc.figure_mask(view.resize((SIZE, SIZE)))
    view_lean = sheet_qc.head_lean(view_mask)
    view_area = max(int(view_mask.sum()), 1)

    rows, greys = [], []
    for f in range(a.frames):
        im = out[cells[f]["key"]]
        im.save(p["cell"](a.variant, f))
        mask = sheet_qc.figure_mask(im)
        rgba = np.dstack([np.asarray(im.convert("RGB")),
                          np.where(mask, 255, 0).astype(np.uint8)])
        Image.fromarray(rgba, "RGBA").save(p["cut"](a.variant, f))
        # Cutout composited on white, so motion measures the figure and
        # not a background the model may or may not have repainted.
        g = np.asarray(im.convert("L"), dtype=np.float32).copy()
        g[~mask] = 255.0
        greys.append(g)

        lean = sheet_qc.head_lean(mask)
        if (lean is None or view_lean is None
                or abs(lean) < sheet_qc.LEAN_MIN
                or abs(view_lean) < sheet_qc.LEAN_MIN):
            facing = "dormant"
        else:
            facing = "ok" if (lean > 0) == (view_lean > 0) else "FLIPPED"
        area = float(mask.sum()) / view_area
        rows.append({
            "frame": f, "facing": facing,
            "lean": None if lean is None else round(lean, 4),
            "area": round(area, 3),
            "close_up": area > sheet_qc.FIGURE_RATIO_MAX,
            "top": bool(mask[0].any()),
            "pose_text": texts[f],
        })

    steps = [float(np.abs(greys[i] - greys[i + 1]).mean())
             for i in range(len(greys) - 1)]
    pairs = [(float(np.abs(greys[i] - greys[j]).mean()), i, j)
             for i in range(len(greys)) for j in range(i + 1, len(greys))]
    closest = min(pairs) if pairs else (0.0, 0, 0)
    res = {
        "variant": a.variant, "name": v["name"],
        "action": a.action, "direction": a.direction,
        "seed": a.seed, "angles_scale": a.angles_scale,
        "ref_size": engines.REF_SIZE, "skeleton_box": box,
        "skeleton_scale": a.skeleton_scale,
        "view_scale": a.view_scale,
        "clause": (OVERLAY_CLAUSE if v["skeleton"] == "overlay" else
                   SKELETON_CLAUSE if v["skeleton"] else None),
        "view_lean": None if view_lean is None else round(view_lean, 4),
        "prompt_example": cells[0]["prompt"],
        "encode_s": round(t1 - t0, 1),
        "denoise_s": round(t2 - t1, 1),
        "s_per_cell": round((t2 - t1) / len(cells), 1),
        "mean_step": round(float(np.mean(steps)) if steps else 0.0, 2),
        "min_pair": {"dist": round(closest[0], 2),
                     "frames": [closest[1], closest[2]]},
        "flipped": sum(r["facing"] == "FLIPPED" for r in rows),
        "dormant": sum(r["facing"] == "dormant" for r in rows),
        "close_ups": sum(r["close_up"] for r in rows),
        "top_touch": sum(r["top"] for r in rows),
        "frames": rows,
    }
    with open(p["json"](a.variant), "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps({k: res[k] for k in res if k != "frames"}))


def stage_compare(a, p):
    view = load_view(a, p)
    lines = [strip([view] + [Image.open(p["skel"](f))
                             if os.path.isfile(p["skel"](f)) else None
                             for f in range(a.frames)],
                   label="view | skeletons")]
    table = []
    for i, v in enumerate(VARIANTS):
        cuts = [p["cut"](i, f) for f in range(a.frames)]
        if not all(os.path.isfile(c) for c in cuts):
            continue
        r = {}
        if os.path.isfile(p["json"](i)):
            with open(p["json"](i)) as fh:
                r = json.load(fh)
        label = (f"v{i} {v['name']}: flipped {r.get('flipped')} "
                 f"dormant {r.get('dormant')} close-ups {r.get('close_ups')} "
                 f"top {r.get('top_touch')} step {r.get('mean_step')} "
                 f"min pair {r.get('min_pair', {}).get('dist')} "
                 f"{r.get('s_per_cell')} s/cell")
        lines.append(strip([view] + [Image.open(c) for c in cuts],
                           label=label))
        table.append(label)
    w = max(im.width for im in lines)
    sheet = Image.new("RGB", (w, sum(im.height for im in lines)),
                      (255, 255, 255))
    y = 0
    for im in lines:
        sheet.paste(im, (0, y))
        y += im.height
    sheet.save(p["sheet"])
    print("\n".join(table) or "no rendered variants yet")
    print(f"sheet: {p['sheet']}")


GPU_STAGES = {"concept": stage_concept, "view": stage_view,
              "render": stage_render}
CPU_STAGES = {"skeletons": stage_skeletons, "compare": stage_compare}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=[*CPU_STAGES, *GPU_STAGES])
    ap.add_argument("concept", help="concept/core PNG the character comes from")
    ap.add_argument("--direction", default="e", choices=SUPPORTED)
    ap.add_argument("--action", default="walk")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--variant", type=int, default=0,
                    choices=range(len(VARIANTS)))
    ap.add_argument("--seed", type=int, default=1916017834)
    # build-sheet's own default for the action stages.
    ap.add_argument("--angles-scale", type=float, default=0.4)
    ap.add_argument("--skeleton-facing", default="auto",
                    choices=("auto", "left", "right"),
                    help="profile skeletons follow the view's facing by "
                    "default")
    ap.add_argument("--skeleton-scale", type=float, default=1.0,
                    help="shrink the skeleton toward the feet (0.85 = 85%% "
                    "of the figure height)")
    ap.add_argument("--subject", help="concept stage: what to draw")
    ap.add_argument("--view-scale", type=float, default=1.0,
                    help="show the model the view shrunk to this size, "
                    "centred on white (0.75 = 75%%)")
    ap.add_argument("--view", help="use this dir_<d>.png instead of "
                    "rendering one (e.g. from an existing job)")
    ap.add_argument("--out", default="/app/images/_pose_probe")
    a = ap.parse_args()
    if a.action not in action_lib.ACTIONS:
        raise SystemExit(f"unknown action {a.action!r}; have "
                         f"{sorted(action_lib.ACTIONS)}")
    os.makedirs(a.out, exist_ok=True)
    p = paths(a)

    if a.stage in CPU_STAGES:
        return CPU_STAGES[a.stage](a, p) or 0

    # Registered GPU work: shows in Activity and holds the gateway, so a job
    # submitted meanwhile queues instead of sharing the card. A no-op when
    # launched through `make gpu-run`, which already holds the claim.
    sys.path.insert(0, "/app")
    import gpu_claim
    with gpu_claim.claim("probe-pose-skeleton", cmd=" ".join(sys.argv)):
        return GPU_STAGES[a.stage](a, p) or 0


if __name__ == "__main__":
    sys.exit(main())
