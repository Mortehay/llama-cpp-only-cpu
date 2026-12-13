"""Opt-in renderers for the ACTION frames of a sheet: `pose-skeleton`,
`anypose` and `wan-animate` (JobSpec.engine). The turnaround, cutout, QA,
compose and atlas are the existing conveyor; only how an action cell's pixels
are made differs.

WHY THEY EXIST
--------------
The default lane tells Qwen-Image-Edit the pose in WORDS, and words are what
it is worst at: lateralised text sets the facing, "arm forward" reads as
pointing, left/right-swapped frames collapse head-on (CLAUDE.md "Sheet
cells"). scripts/probe-pose-skeleton.py measured the alternative on
2026-12-12: SHOW the pose as a stick-figure skeleton in a second reference
image. On a zombie walk e it fixed facing 6/6 and frozen frames, at +50% per
cell - but only once the character reference was shrunk to 60% with a white
margin, because the output framing follows the size of the CHARACTER in
picture 1 (at 100% every cell came back zoomed in, head cut 6/6).

  pose-skeleton  that skeleton route. Actions with no authored skeleton for a
                 view fall back to the default text cell, per cell, and say so.

  anypose        pose-skeleton plus the AnyPose LoRA pair (lilylilith/AnyPose,
                 Qwen-Image-Edit-2511 trained for "character in picture 1,
                 pose of picture 2"). MEASURED WORSE on pixel art, as its card
                 warns: identity median 0.099 vs 0.025 without it. Kept for
                 comparison.

  wan-animate    one image-to-video CLIP per (action, direction) with Wan2.2
                 I2V A14B + Lightning + styly-agents/Wan2-2-pixel-animate,
                 sampled down to the sheet's frame count. A video model draws a
                 row's frames TOGETHER, which targets the two defects the
                 skeleton route still has: figure size and colour drifting
                 between frames. A cell is part of a clip, so cells cannot be
                 redrawn one at a time.

All are EXPERIMENTAL and none is a fallback for another: an engine whose
weights are missing is refused at submit time (engines.py), never silently
swapped for the default lane.

MEMORY ON A 12 GB CARD
----------------------
The pose engines are the default lane plus a second (small) reference image
and, for anypose, two 0.3 GB LoRAs - same placement rules as
qwen_edit.denoise_cells.

wan-animate is two 14B experts. Both are GGUF Q4_K_S (8.75 GB each) streamed
from host RAM with block-level group offload, exactly the mechanism
qwen_edit._place uses for Q6_K. Measured: 10.8 GiB of the card free after
placement. The 11 GB umt5-xxl text encoder runs in its OWN stage
(actions-encode) and is split across GPU and CPU by accelerate, so it is gone
before a transformer loads - the same encode/denoise split every other Qwen
stage in build-sheet.py has, for the same reason.
"""

from __future__ import annotations

import logging
import math
import os

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

SIZE = 512


def _f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


# --- shared helpers ---------------------------------------------------------

def figure_mask_cpu(img: Image.Image, tol: int = 40,
                    min_run: int = 4) -> np.ndarray:
    """Pixels that differ from the corner colour; stray rows/cols dropped.

    CPU only, so the API process can call it. A box spanning nearly the whole
    canvas vertically is NORMAL here: the angles LoRA frames edge to edge.
    """
    a = np.asarray(img.convert("RGB").resize((SIZE, SIZE)), dtype=np.int16)
    corner = np.median(np.stack([a[0, 0], a[0, -1], a[-1, 0], a[-1, -1]]),
                       axis=0)
    m = np.abs(a - corner).max(axis=2) > tol
    m[m.sum(axis=1) < min_run, :] = False
    m[:, m.sum(axis=0) < min_run] = False
    return m


def pad_view(view: Image.Image, scale: float) -> Image.Image:
    """The view shrunk to `scale`, centred on its own background colour.

    The output figure follows the size of the character in the reference
    (probe r1-r5): 1.0 -> head cut 6/6, 0.75 -> hair clipped, 0.6 -> full
    body with margin. That is the whole reason this exists.
    """
    im = view.convert("RGB").resize((SIZE, SIZE))
    if scale >= 0.999:
        return im
    n = int(round(SIZE * scale))
    a = np.asarray(im, dtype=np.int16)
    bg = tuple(int(x) for x in np.median(
        np.stack([a[0, 0], a[0, -1], a[-1, 0], a[-1, -1]]), axis=0))
    out = Image.new("RGB", (SIZE, SIZE), bg)
    out.paste(im.resize((n, n), Image.LANCZOS),
              ((SIZE - n) // 2, (SIZE - n) // 2))
    return out


# --- pose engines (pose-skeleton, anypose) ----------------------------------

ANYPOSE_REPO = os.environ.get("ANYPOSE_REPO", "lilylilith/AnyPose")
ANYPOSE_WEIGHTS = ("2511-AnyPose-base-000006250.safetensors",
                   "2511-AnyPose-helper-00006000.safetensors")
# The card's recommended strength for BOTH LoRAs, used by engine=anypose.
# engine=pose-skeleton is the same cells with NO LoRA, and is the one to
# prefer - measured 2026-12-12 on an elf (walk+attack, e/s/n, 24 cells, same
# encodings and seed): identity median 0.099 WITH the LoRA (24/24 frames
# failing, visibly paler, grey background) against 0.025 WITHOUT (11/24).
# Exactly the 2D-art weakness its card warns about.
ANYPOSE_LORA_SCALE = _f("ANYPOSE_LORA_SCALE", 0.7)
# Every engine that builds its cells with anypose_cell.
POSE_ENGINES = ("anypose", "pose-skeleton")
# Measured, see the module docstring. Not a style knob.
ANYPOSE_VIEW_SCALE = _f("ANYPOSE_VIEW_SCALE", 0.6)
# AnyPose's own prompt, with "person" -> "character" and the pose source
# named as a stick figure. No pose WORDS: the probe found text and skeleton
# together no better than the skeleton alone, and the words are the part
# that misleads (left/right).
ANYPOSE_PROMPT = os.environ.get(
    "ANYPOSE_PROMPT",
    "Make the character in image 1 do the exact same pose as the stick "
    "figure in image 2. Do not change the style, outfit or colours of "
    "image 1. Plain white background.")


def anypose_loras(engine: str = "anypose") -> list[dict]:
    """Extra LoRAs for qwen_edit.denoise_cells; [] for pose-skeleton or when
    ANYPOSE_LORA_SCALE is 0."""
    if engine != "anypose" or ANYPOSE_LORA_SCALE <= 0:
        return []
    return [{"repo": ANYPOSE_REPO, "weight": w, "name": f"anypose{i}",
             "scale": ANYPOSE_LORA_SCALE}
            for i, w in enumerate(ANYPOSE_WEIGHTS)]


def _walk_side_6():
    """Six-phase profile walk facing screen-right, matched frame for frame
    to the `walk` side-family pose TEXT (contact, down, passing, x2).
    Authored in scripts/probe-pose-skeleton.py and checked by eye there."""
    import poses
    b = poses._build
    return [
        b(True, ((0.62, 0.55), (0.38, 0.56)), ((0.38, 0.93), (0.64, 0.92))),
        b(True, ((0.56, 0.57), (0.42, 0.58)), ((0.40, 0.88), (0.56, 0.93)),
          lift=-0.02),
        b(True, ((0.53, 0.58), (0.47, 0.60)), ((0.52, 0.82), (0.50, 0.95)),
          lift=0.025),
        b(True, ((0.38, 0.56), (0.62, 0.55)), ((0.64, 0.92), (0.38, 0.93))),
        b(True, ((0.42, 0.58), (0.56, 0.57)), ((0.56, 0.93), (0.40, 0.88)),
          lift=-0.02),
        b(True, ((0.47, 0.60), (0.53, 0.58)), ((0.50, 0.95), (0.52, 0.82)),
          lift=0.025),
    ]


def flip_x(kp: dict) -> dict:
    """Mirror x WITHOUT swapping left/right labels (the left leg stays the
    left leg - poses._mirror would relabel it)."""
    return {i: (None if p is None else (1.0 - p[0], p[1]))
            for i, p in kp.items()}


def _back_of(kp: dict) -> dict:
    """A back view from a front skeleton: no face, and the body's right on
    SCREEN right. OpenPose has no back convention beyond 'the face is not
    visible', so dropping nose and eyes is how a back reads. Measured
    2026-12-12: one of four back-view walk frames came back as a different
    character - with no face there is little to anchor identity on."""
    k = flip_x(kp)
    for i in (0, 14, 15):
        k[i] = None
    return k


# (action, view family) -> skeleton cycle. None = no skeleton authored; the
# cell falls back to the default text render. Front cycles also drive the
# back family via _back_of. Profile cycles face right and are turned to the
# view's facing at render time.
def pose_cycle(action: str, family: str):
    import poses
    side = {"walk": _walk_side_6, "attack": lambda: poses.ATTACK}
    front = {"walk": lambda: poses.WALK_FRONT, "idle": lambda: poses.IDLE,
             "cast": lambda: poses.MAGIC_FAR, "damage": lambda: poses.HURT}
    if family == "side":
        f = side.get(action)
        return f() if f else None
    f = front.get(action)
    if not f:
        return None
    cyc = f()
    return [_back_of(k) for k in cyc] if family == "back" else cyc


def _square_box(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(ys) < 50:
        return (0, 0, SIZE, SIZE)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    h = y1 - y0
    cx = (x0 + x1) / 2
    return (int(round(cx - h / 2)), int(y0), int(round(cx + h / 2)), int(y1))


def pose_image(ref: Image.Image, action: str, family: str, frame: int):
    """The skeleton for one cell, fitted to the (padded) reference, or None.

    Fitted to a SQUARE box of the figure's height: render_skeleton scales x
    by box width and y by height while the joint solver works in one
    isotropic unit, so a tall narrow profile box crushes the stride flat.
    """
    import poses
    import sheet_qc
    cyc = pose_cycle(action, family)
    if not cyc:
        return None
    mask = figure_mask_cpu(ref)
    kp = cyc[frame % len(cyc)]
    if family == "side":
        lean = sheet_qc.head_lean(mask)
        if lean is not None and lean < 0 and not poses.faces_left(cyc):
            kp = flip_x(kp)
    return poses.render_skeleton(kp, SIZE, _square_box(mask))


def anypose_cell(qwen_edit, views, act: str, d: str, f_i: int, pose: str,
                 fallback):
    """One action cell for the pose engines. `fallback` builds the default
    text cell, used when no skeleton exists for this (action, view)."""
    import actions as action_lib
    family = action_lib.family(d)
    ref = pad_view(views[d], ANYPOSE_VIEW_SCALE)
    skel = pose_image(ref, act, family, f_i)
    if skel is None:
        c = fallback(qwen_edit, views, act, d, f_i, pose)
        c["pose_source"] = "text"
        return c
    return {
        "key": f"{act}|{d}|{f_i}",
        "image": [ref, skel],
        "prompt": f"{qwen_edit.angle_prompt(d)}, {ANYPOSE_PROMPT}",
        "action": act, "direction": d, "frame": f_i,
        "pose_source": "skeleton",
    }


# --- wan-animate -------------------------------------------------------------

WAN_REPO = os.environ.get("WAN_REPO", "Wan-AI/Wan2.2-I2V-A14B-Diffusers")
WAN_GGUF_REPO = os.environ.get("WAN_GGUF_REPO",
                               "QuantStack/Wan2.2-I2V-A14B-GGUF")
WAN_HIGH_GGUF = os.environ.get(
    "WAN_HIGH_GGUF", "HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_S.gguf")
WAN_LOW_GGUF = os.environ.get(
    "WAN_LOW_GGUF", "LowNoise/Wan2.2-I2V-A14B-LowNoise-Q4_K_S.gguf")
WAN_LIGHTNING_REPO = os.environ.get("WAN_LIGHTNING_REPO",
                                    "lightx2v/Wan2.2-Lightning")
_LT = "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1"
WAN_LIGHTNING_HIGH = f"{_LT}/high_noise_model.safetensors"
WAN_LIGHTNING_LOW = f"{_LT}/low_noise_model.safetensors"
WAN_PIXEL_REPO = os.environ.get("WAN_PIXEL_REPO",
                                "styly-agents/Wan2-2-pixel-animate")
WAN_PIXEL_WEIGHT = os.environ.get("WAN_PIXEL_WEIGHT",
                                  "wan2.2_animate_adapter_model.safetensors")
# The card: strength 1.0. Which expert it belongs to is ambiguous there
# (it names both base files), so it goes on both unless told otherwise.
# Measured 2026-12-12: without it, 5 of 8 cells came back with a painted
# backdrop (variant C), so it stays on.
WAN_PIXEL_SCALE = _f("WAN_PIXEL_SCALE", 1.0)
WAN_PIXEL_ON = os.environ.get("WAN_PIXEL_ON", "both")   # both|high|low|none
# 8 steps instead of 4 added no motion (side 24.4, front 10.5 leg change
# per frame) at 1.8x the time - measured 2026-12-12, variant D.
WAN_STEPS = int(_f("WAN_STEPS", 4))
# 49, not 33: measured 2026-12-12 (elf walk e/s), together with the stronger
# wording below the front walk's leg motion went 3.42 -> 12.87 per frame and
# the side walk 14.8 -> 19.1, 0 cells flagged, for ~2.4 min/clip instead of
# ~1.8.
WAN_CLIP_FRAMES = int(_f("WAN_CLIP_FRAMES", 49))        # must be 4k+1
WAN_VIEW_SCALE = _f("WAN_VIEW_SCALE", 0.8)
WAN_OFFLOAD_BLOCKS = int(_f("WAN_OFFLOAD_BLOCKS", 4))

# The words for each action. The clip is conditioned on the view image, so
# the prompt only has to say WHAT MOVES. Only `walk` has been tuned against
# renders; the rest are first drafts.
ACTION_MOTION = {
    # "arms swinging WIDE" made the front view spread its arms like wings
    # (measured: the motion number rose, the picture stopped being a walk).
    # Keep arm motion forward-and-back and close to the body.
    "walk": "walking in place with big steps, knees lifting high, arms "
            "swinging forward and back close to the body",
    "idle": "standing idle, breathing gently",
    "sway": "swaying gently from side to side",
    "attack": "attacking with a strong strike, then returning to stance",
    # Body motion only. "casting a spell" drew rings and sparks floating
    # away from the figure on the full elf sheet (2026-12-12): the clip has
    # no negative prompt (guidance 1.0) and the cutout keeps whatever is
    # painted. Same rule as action_prompts.json
    # `_readme.sheet_frames.effects_stay_on_the_body` - never name the
    # effect, and never write "no glow" either, which asks for one.
    "cast": "drawing one hand back to the hip, then pushing the open palm "
            "forward at shoulder height and holding it there, then lowering "
            "the arm back to stance",
    "damage": "recoiling from a hit, then recovering",
    "use": "reaching out and using an object, then returning to stance",
    "death": "collapsing and falling down, lying still at the end",
}
# Actions whose clip should end where it started (first == last keyframe),
# so the sampled frames loop. `death` is one-shot and must not.
CYCLIC = {"walk", "idle", "sway"}
FAMILY_WORDS = {"side": "seen from the side", "front": "seen from the front",
                "back": "seen from behind"}

# Overridable for experiments: {motion} and {view} are filled in.
WAN_PROMPT_TEMPLATE = os.environ.get(
    "WAN_PROMPT_TEMPLATE",
    "pixel art sprite animation, the character {motion} with big clear "
    "movement, {view}, static camera, the character stays in the same place "
    "and size, plain white background")


def wan_prompt(action: str, family: str) -> str:
    motion = ACTION_MOTION.get(action, f"performing a {action} animation")
    return WAN_PROMPT_TEMPLATE.format(motion=motion,
                                      view=FAMILY_WORDS.get(family, ""))


def wan_weight_files() -> list[tuple[str, str]]:
    """(repo, filename) pairs that must be on disk, for engines.py."""
    return [(WAN_GGUF_REPO, WAN_HIGH_GGUF), (WAN_GGUF_REPO, WAN_LOW_GGUF),
            (WAN_LIGHTNING_REPO, WAN_LIGHTNING_HIGH),
            (WAN_LIGHTNING_REPO, WAN_LIGHTNING_LOW),
            (WAN_PIXEL_REPO, WAN_PIXEL_WEIGHT),
            (WAN_REPO, "model_index.json"),
            (WAN_REPO, "text_encoder/config.json"),
            (WAN_REPO, "vae/diffusion_pytorch_model.safetensors"),
            (WAN_REPO, "transformer/config.json"),
            (WAN_REPO, "transformer_2/config.json")]


def anypose_weight_files() -> list[tuple[str, str]]:
    return [(ANYPOSE_REPO, w) for w in ANYPOSE_WEIGHTS]


def active_window(frames, rel: float = 0.25):
    """(first, last) clip indices where the figure is clearly away from its
    starting pose, or None when the clip barely moves.

    Measured 2026-12-12 on a full elf sheet: attack, cast and use strike in
    the FIRST half of a 49-frame clip and spend the rest back in stance, so
    sampling the whole clip evenly put half of every row on the same
    standing pose. Deviation from frame 0 finds the part worth sampling.
    """
    g = [np.asarray(f.convert("L").resize((128, 128)), dtype=np.float32)
         for f in frames]
    dev = np.array([np.abs(x - g[0]).mean() for x in g])
    peak = float(dev.max())
    if peak < 1.0:
        return None
    on = np.nonzero(dev > rel * peak)[0]
    return int(on[0]), int(on[-1])


def pick_frames(n_clip: int, count: int, action: str, one_shot: bool,
                frames=None):
    """Indices into a clip for `count` sheet frames.

    Cyclic: the clip ends on its first frame, so sample [0, n) and drop the
    duplicate end. One-shot: end ON the last frame (the held pose). Other
    actions start and end in stance: given the clip's `frames`, sample the
    ACTIVE window (active_window) end to end; without them, skip both ends.
    """
    if one_shot:
        return [round(x) for x in np.linspace(0, n_clip - 1, count + 1)[1:]]
    if action in CYCLIC:
        return [round(x) for x in np.linspace(0, n_clip - 1, count + 1)[:-1]]
    win = active_window(frames) if frames is not None else None
    if win and win[1] - win[0] + 1 >= count:
        return [round(x) for x in np.linspace(win[0], win[1], count)]
    return [round(x) for x in np.linspace(0, n_clip - 1, count + 2)[1:-1]]


def wan_encode(prompts: dict, cache_dir: str = "/models") -> dict:
    """{key: prompt} -> {key: prompt_embeds on CPU}. Text encoder only.

    accelerate splits umt5-xxl (11 GB bf16) across the card and host RAM;
    no transformer exists in this process.
    """
    import torch
    from transformers import T5TokenizerFast, UMT5EncoderModel

    token = os.environ.get("HF_TOKEN") or None
    # The concrete class, NOT AutoTokenizer: Auto resolves the class through
    # a config.json this repo's tokenizer folder does not have, and offline
    # that surfaces as "couldn't find them in the cached files" - which reads
    # like a missing download. tokenizer_config.json says T5Tokenizer.
    tok = T5TokenizerFast.from_pretrained(WAN_REPO, subfolder="tokenizer",
                                          cache_dir=cache_dir, token=token)
    enc = UMT5EncoderModel.from_pretrained(
        WAN_REPO, subfolder="text_encoder", torch_dtype=torch.bfloat16,
        cache_dir=cache_dir, token=token, device_map="auto",
        max_memory={0: os.environ.get("WAN_ENCODER_GPU_MEM", "9GiB"),
                    "cpu": "40GiB"})
    out = {}
    first = next(enc.parameters()).device
    for key, text in prompts.items():
        ids = tok([text], padding="max_length", max_length=512,
                  truncation=True, add_special_tokens=True,
                  return_attention_mask=True, return_tensors="pt")
        with torch.no_grad():
            h = enc(ids.input_ids.to(first),
                    ids.attention_mask.to(first)).last_hidden_state
        # Same post-processing as WanPipeline._get_t5_prompt_embeds: keep the
        # real tokens, zero-pad back to max_sequence_length.
        n = int(ids.attention_mask.sum())
        e = torch.zeros_like(h)
        e[:, :n] = h[:, :n]
        out[key] = e.to(torch.bfloat16).cpu()
        logger.info("  wan encoded %s", key)
    del enc
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return out


def _gguf_url(repo: str, name: str) -> str:
    return f"https://huggingface.co/{repo}/blob/main/{name}"


def wan_render(clips: list, embeds: dict, size: int = SIZE,
               cache_dir: str = "/models") -> dict:
    """Render every clip with ONE load of both experts.

    `clips`: [{key, image (PIL view), seed, loop (bool)}].
    Returns {key: [PIL frames]}. Measured: ~60 s to load both experts,
    ~2.4 min per 49-frame 512 px clip at 4 steps.
    """
    import torch
    from diffusers import (GGUFQuantizationConfig, WanImageToVideoPipeline,
                           WanTransformer3DModel)

    token = os.environ.get("HF_TOKEN") or None
    dt = torch.bfloat16
    q = GGUFQuantizationConfig(compute_dtype=dt)

    def expert(name, sub):
        logger.info("loading Wan expert %s", name)
        return WanTransformer3DModel.from_single_file(
            _gguf_url(WAN_GGUF_REPO, name), quantization_config=q,
            config=WAN_REPO, subfolder=sub, torch_dtype=dt,
            cache_dir=cache_dir, token=token)

    high = expert(WAN_HIGH_GGUF, "transformer")
    low = expert(WAN_LOW_GGUF, "transformer_2")
    pipe = WanImageToVideoPipeline.from_pretrained(
        WAN_REPO, transformer=high, transformer_2=low, text_encoder=None,
        tokenizer=None, torch_dtype=dt, cache_dir=cache_dir, token=token)

    # Adapters per EXPERT, set on each model directly: the pipeline-level
    # set_adapters expects every name on every component, and these differ.
    pipe.load_lora_weights(WAN_LIGHTNING_REPO, weight_name=WAN_LIGHTNING_HIGH,
                           adapter_name="lightning", cache_dir=cache_dir)
    pipe.load_lora_weights(WAN_LIGHTNING_REPO, weight_name=WAN_LIGHTNING_LOW,
                           adapter_name="lightning", cache_dir=cache_dir,
                           load_into_transformer_2=True)
    names = {"high": ["lightning"], "low": ["lightning"]}
    scales = {"high": [1.0], "low": [1.0]}
    if WAN_PIXEL_ON != "none" and WAN_PIXEL_SCALE > 0:
        if WAN_PIXEL_ON in ("both", "high"):
            pipe.load_lora_weights(WAN_PIXEL_REPO, weight_name=WAN_PIXEL_WEIGHT,
                                   adapter_name="pixel", cache_dir=cache_dir)
            names["high"].append("pixel")
            scales["high"].append(WAN_PIXEL_SCALE)
        if WAN_PIXEL_ON in ("both", "low"):
            pipe.load_lora_weights(WAN_PIXEL_REPO, weight_name=WAN_PIXEL_WEIGHT,
                                   adapter_name="pixel", cache_dir=cache_dir,
                                   load_into_transformer_2=True)
            names["low"].append("pixel")
            scales["low"].append(WAN_PIXEL_SCALE)
    high.set_adapters(names["high"], scales["high"])
    low.set_adapters(names["low"], scales["low"])

    cuda = torch.device("cuda")
    for m in (high, low):
        m.enable_group_offload(onload_device=cuda,
                               offload_device=torch.device("cpu"),
                               offload_type="block_level",
                               num_blocks_per_group=WAN_OFFLOAD_BLOCKS)
    pipe.vae.to(cuda)
    try:
        pipe.vae.enable_tiling()
    except AttributeError:
        pass
    free, total = torch.cuda.mem_get_info()
    logger.info("Wan placed: VRAM %.1f/%.1f GiB free", free / 2 ** 30,
                total / 2 ** 30)

    n = WAN_CLIP_FRAMES
    if (n - 1) % 4:
        n = 4 * math.ceil((n - 1) / 4) + 1
    out = {}
    for i, c in enumerate(clips):
        img = c["image"].convert("RGB").resize((size, size))
        frames = pipe(
            image=img, last_image=(img if c.get("loop") else None),
            prompt_embeds=embeds[c["key"]].to(cuda),
            height=size, width=size, num_frames=n,
            num_inference_steps=WAN_STEPS, guidance_scale=1.0,
            guidance_scale_2=1.0,
            generator=torch.Generator(device="cpu").manual_seed(
                int(c["seed"])),
            output_type="pil").frames[0]
        out[c["key"]] = list(frames)
        # job_runner parses this line for the progress bar.
        logger.info("  denoised %d/%d  %s", i + 1, len(clips), c["key"])
    del pipe, high, low
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return out
