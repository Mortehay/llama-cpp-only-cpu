"""Effect sprites: one AI keyframe, animated procedurally into a strip.

WHY NOT THE SHEET CONVEYOR. It invents a body for a subject with no pose (a
tree came back as a humanoid, CLAUDE.md "Prop concepts"), and BiRefNet snaps
alpha to 0/255, which destroys exactly what an effect is made of: glow. So an
effect is ONE generated keyframe plus deterministic CPU animation:

  1. keyframe on a flat background - pure BLACK for additive effects (fire,
     ice, lightning, arcane), pure WHITE for dark ones (void, shade, curse);
  2. alpha from the background: luminance on black, distance-from-white on
     white, with the colour un-premultiplied so blending reproduces it. No
     BiRefNet;
  3. projectile and beam are rotated so their long axis points RIGHT (+x),
     brighter end (the head) to the right - the game rotates them to the aim,
     and a model asked for "pointing right" does not reliably obey. A slash
     is turned so its arc bulges right. A shell (drawn AROUND a standing
     character) is refused if its middle is solid and thinned there anyway;
  4. one animator per kind, seeded, with loops periodic in the frame count so
     frame N would equal frame 0 (seamless by construction). The shell
     animator moves no geometry - its outline stays on the character;
  5. one shared palette for the whole strip, alpha quantised to a few levels,
     and the PNG kept under the size cap something2 accepts.

Pure CPU and torch-free: the worker task does step 1 on the card and hands
the image here. Spec: .ai/specs/something2-provider/contract.md "/api/vfx".
"""

from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image

KINDS = ("projectile", "burst", "aura", "beam", "shell", "slash")
BLENDS = ("additive", "alpha")
# Kinds whose loop flag is fixed by what they ARE: a loop request that
# contradicts it is a 422 at the API, not a silent override.
ONE_SHOT = ("burst", "slash")
ALWAYS_LOOPS = ("shell",)
# Kinds turned to point RIGHT (+x) in code, pivot at their left end.
ORIENTED = ("projectile", "beam", "slash")
# something2's limits (2026-11-09).
MAX_FRAMES = 64
MAX_W, MAX_H = 8192, 2048
MAX_PNG_BYTES = 600 * 1024
# Alpha below this (of 1.0) is background noise from the keyframe - JPEG-ish
# dither and the model's near-black/near-white grain - not effect.
ALPHA_FLOOR = 0.06
# Soft alpha is kept (glows need it) but stepped, which keeps the PNG small
# and the look pixel-art rather than airbrushed.
ALPHA_LEVELS = 8
FPS_HINT = {"projectile": 12, "burst": 14, "aura": 10, "beam": 12,
            "shell": 10, "slash": 16}
LOOPS_BY_DEFAULT = {"projectile": True, "burst": False, "aura": True,
                    "beam": True, "shell": True, "slash": False}


class BackgroundError(ValueError):
    """The keyframe cannot be keyed into this kind as rendered.
    A property of the SEED, so the task re-rolls once before failing."""


class FilledShellError(BackgroundError):
    """A shell keyframe whose middle is solid - the model painted a figure
    (or a filled blob) where the character must show through. Subclasses
    BackgroundError so the worker's existing one-re-roll path covers it."""


def cell_size(kind: str, size: int) -> tuple[int, int]:
    """(w, h). Square, except a beam (a horizontal 4:1 segment) and a shell
    (an upright 2:3 cell drawn around a standing figure; `size` is its
    HEIGHT)."""
    if kind == "beam":
        return size * 4, size
    if kind == "shell":
        return max(1, round(size * 2 / 3)), size
    return size, size


def keyframe_prompt(kind: str, subject: str, blend: str) -> str:
    """The text the keyframe model gets. The caller sends the subject only.

    No negations: in a positive prompt "no X" asks for X (CLAUDE.md). And
    never "transparent": that paints a checkerboard. A flat background is
    what the keying below needs, so it is asked for by colour.
    """
    bg = ("on a solid pure black background" if blend == "additive"
          else "on a solid plain white background")
    subject = subject.strip()
    body = {
        "projectile": (f"a single {subject} projectile flying to the right, "
                       f"horizontal, bright glowing head and trailing tail, "
                       f"centered"),
        "beam": (f"a straight horizontal {subject} beam of energy running "
                 f"from the left edge to the right edge, centered"),
        "aura": (f"a circular {subject} aura, a glowing ring of energy around "
                 f"an empty center, seen from above, centered"),
        "burst": (f"a {subject} explosion burst radiating outward from the "
                  f"center, centered"),
        # "empty" and "hollow" rather than "no figure": a negation asks for
        # the thing it names. The hollow is also enforced in code (_hollow).
        # Subject first, shape as a clause: callers send whole phrases ("a
        # translucent blue barrier of overlapping shield plates").
        "shell": (f"{subject}, forming a tall upright oval shell of glowing "
                  f"energy, hollow, its outline enclosing an empty dark "
                  f"space, front view, centered"),
        "slash": (f"a single {subject} slash, a curved crescent swoosh arc "
                  f"of a sword swing, bulging to the right, centered"),
    }[kind]
    return f"{body}, pixel art game visual effect sprite, {bg}"


# --- keying ------------------------------------------------------------------

# The keyframe's border must actually BE the requested flat colour, or the
# key turns the background into effect. Measured 2026-11-09: SDXL painted a
# mid-grey backdrop for "on a solid pure black background", and the luminance
# key kept the whole grey square, which then rotated with the aura. Qwen
# obeyed on 5 of 5. A wrong background is refused, never shipped.
BORDER_TOL = 0.15


def background_ok(img: Image.Image, blend: str,
                  kind: str | None = None) -> tuple[bool, float]:
    """(ok, measured) - is the outer 4% frame the flat colour we keyed for?

    `measured` is the mean border luminance (additive wants ~0, alpha ~1).
    A BEAM is judged on its top and bottom bands only: it is asked to run
    edge to edge, so its own glow is in the left/right border by design
    (the first arcane beam read 0.148 against 0.15 with all four sides).
    """
    rgb = np.asarray(img.convert("RGB")).astype(np.float32) / 255.0
    h, w = rgb.shape[:2]
    m = max(2, int(0.04 * min(h, w)))
    sides = [rgb[:m].reshape(-1, 3), rgb[-m:].reshape(-1, 3)]
    if kind != "beam":
        sides += [rgb[:, :m].reshape(-1, 3), rgb[:, -m:].reshape(-1, 3)]
    border = np.concatenate(sides)
    if blend == "additive":
        v = float(border.max(axis=1).mean())
        return v <= BORDER_TOL, round(v, 3)
    v = float(border.min(axis=1).mean())
    return v >= 1.0 - BORDER_TOL, round(v, 3)

def key(img: Image.Image, blend: str) -> Image.Image:
    """RGBA from a flat-background keyframe, colour un-premultiplied.

    additive (black bg): alpha = max channel. A pixel observed as c over black
    with alpha a had colour c / a, so that is what is stored - alpha blending
    over black, or additive blending, reproduces the render.
    alpha (white bg): alpha = max channel distance from white; the colour is
    recovered from c = a*col + (1-a)*255.
    """
    rgb = np.asarray(img.convert("RGB")).astype(np.float32) / 255.0
    if blend == "additive":
        a = rgb.max(axis=2)
        col = rgb / np.maximum(a, 1e-3)[..., None]
    else:
        a = (1.0 - rgb).max(axis=2)
        col = 1.0 - (1.0 - rgb) / np.maximum(a, 1e-3)[..., None]
    a = np.clip((a - ALPHA_FLOOR) / (1.0 - ALPHA_FLOOR), 0.0, 1.0)
    col = np.clip(col, 0.0, 1.0)
    out = np.dstack([col, a])
    return Image.fromarray((out * 255).round().astype(np.uint8), "RGBA")


def _alpha(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGBA"))[..., 3].astype(np.float32) / 255.0


def crop(img: Image.Image, thresh: float = 0.05, pad: int = 2) -> Image.Image:
    a = _alpha(img) > thresh
    ys, xs = np.nonzero(a)
    if not len(xs):
        raise ValueError("the keyframe has no effect left after keying - it "
                         "came back as background only")
    return img.crop((max(0, xs.min() - pad), max(0, ys.min() - pad),
                     min(img.width, xs.max() + 1 + pad),
                     min(img.height, ys.max() + 1 + pad)))


# --- orientation ---------------------------------------------------------------

def principal_angle(img: Image.Image) -> float:
    """Degrees of the alpha-weighted principal axis (image coords, y down)."""
    a = _alpha(img)
    ys, xs = np.nonzero(a > 0.05)
    w = a[ys, xs]
    if len(xs) < 3:
        return 0.0
    cx, cy = np.average(xs, weights=w), np.average(ys, weights=w)
    cov = np.cov(np.vstack([xs - cx, ys - cy]), aweights=w)
    vals, vecs = np.linalg.eigh(cov)
    vx, vy = vecs[:, int(np.argmax(vals))]
    return math.degrees(math.atan2(vy, vx))


def orient_right(img: Image.Image) -> Image.Image:
    """Long axis horizontal, brighter end (the head) on the right.

    PIL rotates counter-clockwise for positive angles in a y-down image, so
    rotating by +angle undoes an axis at `angle` degrees.
    """
    ang = principal_angle(img)
    out = img.rotate(ang, resample=Image.BICUBIC, expand=True)
    out = crop(out)
    rgba = np.asarray(out).astype(np.float32) / 255.0
    a = rgba[..., 3]
    # After keying the colour is UN-premultiplied, so a dim tail and a bright
    # head carry the same full-strength colour - the brightness lives in
    # ALPHA. So compare the alpha-weighted centroid (pulled toward the dense,
    # bright head) with the plain shape centroid. Reading brightness off the
    # colour channels was measured to tie every time and never flip.
    shape = (a > 0.05).astype(np.float32)
    xs = np.arange(out.width)[None, :]
    if a.sum() > 0 and shape.sum() > 0:
        geo = (shape * xs).sum() / shape.sum()
        bright = (a * xs).sum() / a.sum()
        if bright < geo:
            out = out.transpose(Image.FLIP_LEFT_RIGHT)
    return out


def orient_crescent(img: Image.Image) -> Image.Image:
    """A slash: chord vertical, the arc bulging RIGHT (+x).

    A crescent's long principal axis is its chord (a half-circle arc has
    about 5x the variance along the chord), so that is turned vertical. The
    bulge side is where the mass is: an arc whose tips sit at the left of its
    box has its shape centroid right of the box centre (2/pi of the radius
    for a half circle), so a centroid left of centre means flip.
    """
    ang = principal_angle(img)
    out = crop(img.rotate(ang - 90.0, resample=Image.BICUBIC, expand=True))
    shape = (_alpha(out) > 0.05).astype(np.float32)
    if shape.sum() > 0:
        cx = (shape * np.arange(out.width)[None, :]).sum() / shape.sum()
        if cx < out.width / 2:
            out = out.transpose(Image.FLIP_LEFT_RIGHT)
    return out


# --- shells --------------------------------------------------------------------
# A shell is drawn around a standing character, so its middle must let the
# character through. The model is asked for a hollow, but that is a request,
# not a guarantee: the middle is measured (a solid middle is refused and
# re-rolled) and then thinned by a soft elliptical mask whatever came back.

SHELL_FILLED_MAX = 0.50   # raw mean alpha inside r < 0.5 that reads as solid
SHELL_CENTRE_KEEP = 0.15  # what the hollow mask leaves at the very centre
SHELL_INNER_R = 0.55      # mask is SHELL_CENTRE_KEEP inside this radius...
SHELL_OUTER_R = 0.95      # ...and 1.0 from this radius out (of the half-box)


def _ellipse_r(h: int, w: int, box=None) -> np.ndarray:
    """Normalised elliptical radius of every pixel: 1.0 on the ellipse
    inscribed in `box` (x0, y0, x1, y1; default the whole image)."""
    x0, y0, x1, y1 = box or (0, 0, w, h)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    rx, ry = max(1.0, (x1 - x0) / 2), max(1.0, (y1 - y0) / 2)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.sqrt(((xx + 0.5 - cx) / rx) ** 2 + ((yy + 0.5 - cy) / ry) ** 2)


def shell_centre_alpha(sprite: Image.Image) -> float:
    """Mean alpha inside half the radius of the cropped sprite's ellipse."""
    a = _alpha(sprite)
    r = _ellipse_r(*a.shape)
    inner = r < 0.5
    return float(a[inner].mean()) if inner.any() else 0.0


def _hollow(cell: Image.Image) -> Image.Image:
    """Thin the middle of a placed shell so the character shows through."""
    a = _alpha(cell)
    ys, xs = np.nonzero(a > 0.05)
    if not len(xs):
        return cell
    r = _ellipse_r(*a.shape, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    t = np.clip((r - SHELL_INNER_R) / (SHELL_OUTER_R - SHELL_INNER_R), 0, 1)
    t = t * t * (3 - 2 * t)                                   # smoothstep
    return _mul_alpha(cell, SHELL_CENTRE_KEEP + (1 - SHELL_CENTRE_KEEP) * t)


# Distortion allowed when a shell is stretched to the 2:3 cell. The game
# draws every shell around the same figure box, so it should fill the cell
# consistently - but a round keyframe stretched to an oval past this ratio
# starts to look squashed.
SHELL_MAX_STRETCH = 1.35


def fit_shell(img: Image.Image, cw: int, ch: int, fill: float) -> Image.Image:
    sx, sy = cw * fill / img.width, ch * fill / img.height
    sx = min(sx, sy * SHELL_MAX_STRETCH)
    sy = min(sy, sx * SHELL_MAX_STRETCH)
    w, h = max(1, round(img.width * sx)), max(1, round(img.height * sy))
    small = img.resize((min(w, cw), min(h, ch)), Image.LANCZOS)
    cell = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    cell.alpha_composite(small, ((cw - small.width) // 2,
                                 (ch - small.height) // 2))
    return cell


# --- placing -----------------------------------------------------------------

def fit(img: Image.Image, cw: int, ch: int, fill: float) -> Image.Image:
    """Scale `img` to fit `fill` of the cell, centred on a transparent cell."""
    s = min(cw * fill / img.width, ch * fill / img.height)
    w, h = max(1, round(img.width * s)), max(1, round(img.height * s))
    small = img.resize((w, h), Image.LANCZOS)
    cell = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    cell.alpha_composite(small, ((cw - w) // 2, (ch - h) // 2))
    return cell


def _scale_about_centre(img: Image.Image, s: float) -> Image.Image:
    cw, ch = img.size
    w, h = max(1, round(cw * s)), max(1, round(ch * s))
    small = img.resize((w, h), Image.LANCZOS)
    out = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    if w <= cw and h <= ch:
        out.alpha_composite(small, ((cw - w) // 2, (ch - h) // 2))
    else:
        # Grown past the cell (aura pulse, burst peak): keep the centre.
        left, top = (w - cw) // 2, (h - ch) // 2
        out.alpha_composite(small.crop((left, top, left + cw, top + ch)))
    return out


def _mul_alpha(img: Image.Image, m) -> Image.Image:
    arr = np.asarray(img).astype(np.float32)
    arr[..., 3] = np.clip(arr[..., 3] * m, 0, 255)
    return Image.fromarray(arr.round().astype(np.uint8), "RGBA")


def _mul_rgb(img: Image.Image, m: float) -> Image.Image:
    arr = np.asarray(img).astype(np.float32)
    arr[..., :3] = np.clip(arr[..., :3] * m, 0, 255)
    return Image.fromarray(arr.round().astype(np.uint8), "RGBA")


# --- animators -----------------------------------------------------------------
# Loops use only sin/cos of 2*pi*k*i/N with integer k, so frame i and frame
# i + N are identical: the strip wraps without a seam by construction.

def _phase(i, n, k=1, off=0.0):
    return math.sin(2 * math.pi * k * i / n + off)


def animate(base: Image.Image, kind: str, n: int, seed: int,
            count: int | None = None) -> list:
    """`n` frames from a placed base cell. Deterministic in `seed`.

    `count` renders more frames than the period `n` - only the tests use it,
    to show frame n of a loop is frame 0 again.
    """
    rng = np.random.default_rng(seed)
    offs = rng.uniform(0, 2 * math.pi, size=4)
    cw, ch = base.size
    count = n if count is None else count
    frames = []
    if kind == "aura":
        for i in range(count):
            f = base.rotate(360.0 * i / n, resample=Image.BICUBIC,
                            center=(cw / 2, ch / 2))
            f = _scale_about_centre(f, 1.0 + 0.06 * _phase(i, n, 1, offs[0]))
            f = _mul_alpha(f, 0.85 + 0.15 * (0.5 + 0.5 * _phase(i, n, 2,
                                                                offs[1])))
            frames.append(f)
    elif kind == "projectile":
        arr0 = np.asarray(base)
        cols = np.nonzero(arr0[..., 3].max(axis=0) > 0)[0]
        x0, x1 = (cols.min(), cols.max()) if len(cols) else (0, cw - 1)
        tail_end = x0 + (x1 - x0) // 3          # trailing third (left side)
        for i in range(count):
            arr = arr0.copy()
            for y in range(ch):
                dx = round(1.5 * _phase(i, n, 1, offs[0] + 0.7 * y))
                if dx:
                    seg = arr0[y, x0:tail_end + 1].copy()
                    arr[y, x0:tail_end + 1] = np.roll(seg, dx, axis=0)
            f = Image.fromarray(arr, "RGBA")
            f = _mul_rgb(f, 1.0 + 0.12 * _phase(i, n, 2, offs[1])
                         + 0.06 * _phase(i, n, 3, offs[2]))
            frames.append(f)
    elif kind == "beam":
        arr0 = np.asarray(base)
        for i in range(count):
            arr = np.zeros_like(arr0)
            for x in range(cw):
                dy = round(1.5 * _phase(i, n, 1, offs[0] + x / 6.0))
                arr[:, x] = np.roll(arr0[:, x], dy, axis=0)
            f = Image.fromarray(arr, "RGBA")
            f = _mul_rgb(f, 1.0 + 0.15 * _phase(i, n, 3, offs[1]))
            f = _mul_alpha(f, 0.9 + 0.1 * _phase(i, n, 2, offs[2]))
            frames.append(f)
    elif kind == "burst":
        noise = rng.random((ch, cw)).astype(np.float32)
        for i in range(count):
            t = i / max(1, n - 1)
            s = 0.25 + 0.9 * (1 - (1 - t) ** 2)       # ease-out expand
            f = _scale_about_centre(base, s)
            fade = 1.0 if t < 0.6 else max(0.0, 1 - (t - 0.6) / 0.4)
            keep = (noise >= max(0.0, (t - 0.5) / 0.5)).astype(np.float32)
            f = _mul_alpha(f, fade * keep)
            frames.append(f)
    elif kind == "shell":
        # NO geometry moves: the outline is fixed to the character it wraps.
        # A slow pulse, a bright band rising through it, a faint flicker.
        arr0 = np.asarray(base).astype(np.float32)
        yy = (np.arange(ch, dtype=np.float32)[:, None] + 0.5) / ch
        for i in range(count):
            # cos(2 pi (y + i/n)) peaks at y = -i/n (mod 1): it rises.
            band = (0.5 + 0.5 * np.cos(2 * math.pi * (yy + i / n))) ** 4
            pulse = 0.82 + 0.18 * (0.5 + 0.5 * _phase(i, n, 1, offs[0]))
            flick = 1.0 + 0.05 * _phase(i, n, 3, offs[1])
            arr = arr0.copy()
            arr[..., 3] = np.clip(arr0[..., 3] * pulse * flick
                                  * (0.85 + 0.35 * band), 0, 255)
            arr[..., :3] = np.clip(arr0[..., :3] * (1.0 + 0.18 * band)[..., None],
                                   0, 255)
            frames.append(Image.fromarray(arr.round().astype(np.uint8), "RGBA"))
    elif kind == "slash":
        # One swing, top to bottom, around the arc's centre of curvature
        # (the left middle of its box - the tips sit at the left): the arc is
        # revealed past a bright leading edge, then erased from where it
        # started, and the last frame is empty.
        arr0 = np.asarray(base).astype(np.float32)
        a0 = arr0[..., 3]
        cols = np.nonzero(a0.max(axis=0) > 0)[0]
        cx = float(cols.min()) if len(cols) else 0.0
        yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
        theta = np.arctan2(yy + 0.5 - ch / 2, np.maximum(xx + 0.5 - cx, 0.5))
        u = (theta + math.pi / 2) / math.pi            # 0 at top, 1 at bottom
        for i in range(count):
            if n == 1:
                frames.append(base.copy())
                continue
            t = min(1.0, (i + 1) / n)
            head = 1.15 * (1 - (1 - min(1.0, t / 0.5)) ** 2)  # ease-out
            tail = 1.2 * max(0.0, (t - 0.45) / 0.55)
            if tail <= 0:
                shown = np.clip((head - u) / 0.12, 0, 1)
            else:
                shown = np.clip((head - u) / 0.12, 0, 1) * np.clip(
                    (u - tail) / 0.12, 0, 1)
            edge = np.exp(-((head - u) / 0.07) ** 2) if t < 0.55 else 0.0
            arr = arr0.copy()
            arr[..., 3] = np.clip(a0 * shown, 0, 255)
            arr[..., :3] = np.clip(arr0[..., :3] * (1.0 + 0.5 * edge)[..., None]
                                   if t < 0.55 else arr0[..., :3], 0, 255)
            frames.append(Image.fromarray(arr.round().astype(np.uint8), "RGBA"))
    else:
        raise ValueError(f"unknown kind {kind!r}")
    return frames


# --- strip -------------------------------------------------------------------

def _quantise(strip: Image.Image, colors: int) -> tuple[Image.Image, list]:
    """One palette for every frame (median cut of the visible pixels), alpha
    stepped to ALPHA_LEVELS. A per-frame palette would make the effect
    shimmer in colour on top of the animation."""
    import pixelate
    arr = np.asarray(strip).copy()
    a = arr[..., 3].astype(np.float32) / 255.0
    step = np.round(a * (ALPHA_LEVELS - 1)) / (ALPHA_LEVELS - 1)
    arr[..., 3] = (step * 255).round().astype(np.uint8)
    visible = arr[..., 3] > 0
    if not visible.any():
        raise ValueError("every frame is empty after quantising")
    palette = pixelate.extract_palette(Image.fromarray(arr, "RGBA"), colors,
                                       alpha_threshold=1)
    arr[..., :3] = pixelate.snap_to_palette(arr[..., :3], palette)
    arr[~visible] = 0
    return (Image.fromarray(arr, "RGBA"),
            [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in palette])


def build(keyframe: Image.Image, *, kind: str, frames: int, size: int,
          blend: str, colors: int, seed: int, loop: bool | None = None
          ) -> tuple[Image.Image, dict, bytes]:
    """keyframe -> (strip image, atlas dict, png bytes). Raises ValueError."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    cw, ch = cell_size(kind, size)
    if frames < 1 or frames > MAX_FRAMES:
        raise ValueError(f"frames must be 1-{MAX_FRAMES}")
    if frames * cw > MAX_W or ch > MAX_H:
        raise ValueError(f"strip {frames * cw}x{ch} exceeds {MAX_W}x{MAX_H}")
    loop = LOOPS_BY_DEFAULT[kind] if loop is None else bool(loop)
    if loop and kind in ONE_SHOT:
        raise ValueError(f"a {kind} is one-shot; it cannot loop")
    if not loop and kind in ALWAYS_LOOPS:
        raise ValueError(f"a {kind} is a held loop; it cannot be one-shot")

    ok, measured = background_ok(keyframe, blend, kind)
    if not ok:
        want = "black" if blend == "additive" else "white"
        raise BackgroundError(
            f"the keyframe's background is not flat {want} (border "
            f"luminance {measured}); keying it would keep the backdrop as "
            f"part of the effect")

    sprite = crop(key(keyframe, blend))
    centre_alpha = None
    if kind == "shell":
        centre_alpha = shell_centre_alpha(sprite)
        if centre_alpha > SHELL_FILLED_MAX:
            raise FilledShellError(
                f"the shell keyframe is solid in the middle (mean alpha "
                f"{centre_alpha:.2f} > {SHELL_FILLED_MAX}); it would cover "
                f"the character")
    if kind in ("projectile", "beam"):
        sprite = orient_right(sprite)
    elif kind == "slash":
        sprite = orient_crescent(sprite)
    if kind == "beam":
        # A rendered beam fades out at both ends. Stretched across the cell
        # as-is, every segment starts and ends dim - a visible seam each time
        # the game tiles it (measured on the first arcane beam). Keep the
        # steady middle.
        trim = int(sprite.width * 0.10)
        if sprite.width - 2 * trim > 8:
            sprite = sprite.crop((trim, 0, sprite.width - trim, sprite.height))
    # A burst starts small and grows to ~1.15x, so it is placed at a size
    # whose largest frame still fits; an aura rotates, so it needs the
    # diagonal's room.
    fill = {"burst": 0.85, "aura": 0.80, "projectile": 0.90, "beam": 0.96,
            "shell": 0.94, "slash": 0.90}[kind]
    if kind == "beam":
        # Stretch-to-fill along x: a beam is a SEGMENT the game tiles or
        # scales, so it must span the cell, not float in the middle of it.
        sprite = sprite.resize((max(1, round(sprite.width * (ch * fill)
                                              / sprite.height)),
                                max(1, round(ch * fill))), Image.LANCZOS)
        base = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        span = sprite.resize((cw, sprite.height), Image.LANCZOS)
        base.alpha_composite(span, (0, (ch - span.height) // 2))
    elif kind == "shell":
        base = _hollow(fit_shell(sprite, cw, ch, fill))
    else:
        base = fit(sprite, cw, ch, fill)

    cells = animate(base, kind, frames, seed)
    strip = Image.new("RGBA", (frames * cw, ch), (0, 0, 0, 0))
    for i, f in enumerate(cells):
        strip.alpha_composite(f, (i * cw, 0))

    # Fit the PNG under the cap by spending fewer colours, never by
    # resizing - the cell size is the caller's contract.
    png, palette, used = None, None, colors
    while True:
        q, palette = _quantise(strip, used)
        buf = io.BytesIO()
        q.save(buf, format="PNG", optimize=True)
        png = buf.getvalue()
        if len(png) <= MAX_PNG_BYTES or used <= 4:
            break
        used = max(4, used // 2)
    if len(png) > MAX_PNG_BYTES:
        raise ValueError(f"PNG is {len(png)} bytes even at {used} colours, "
                         f"over the {MAX_PNG_BYTES} cap - ask for fewer "
                         f"frames or a smaller size")

    # Pivot: centre for burst, aura and shell; the LEFT end (vertical centre)
    # for projectile, beam and slash - the emitter, or the swinging body.
    if kind in ORIENTED:
        cols = np.nonzero(np.asarray(base)[..., 3].max(axis=0) > 0)[0]
        px = (int(cols.min()) if len(cols) else 0) / cw
        pivot = {"x": round(px, 4), "y": 0.5}
    else:
        pivot = {"x": 0.5, "y": 0.5}

    atlas = {
        "kind": kind,
        "frames": frames,
        "fps_hint": FPS_HINT[kind],
        "loop": loop,
        "blend": blend,
        "pivot": pivot,
        "cell": {"w": cw, "h": ch},
        "strip": {"columns": frames, "rows": 1},
        "orientation": "right" if kind in ORIENTED else None,
        "colors": used,
        "palette": palette,
        "png_bytes": len(png),
    }
    if centre_alpha is not None:
        # The raw keyframe's middle before the hollow mask - what the model
        # actually drew there, so a too-strict or too-loose guard shows up.
        atlas["centre_alpha_raw"] = round(centre_alpha, 3)
    return q, atlas, png
