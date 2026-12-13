"""Which renderer draws a sheet, whether it can run, and what it actually did.

TWO LANES, ONE CONVEYOR
-----------------------
`diffusers` is the lane that has always existed: a GGUF-quantised
Qwen-Image-Edit transformer loaded through diffusers, with the 4-step
Lightning LoRA. `comfyui-hq` renders the same two stages - the turnaround and
the action frames - through a ComfyUI server at higher precision and without
the distillation.

EVERYTHING ELSE IS SHARED CODE. Cutout, the per-frame checks, the redraw
rounds, pixelate and the atlas do not know which engine drew the pixels, and
must not learn: the moment a check behaves differently per lane, a comparison
between the lanes stops meaning anything.

IT NEVER FALLS BACK
-------------------
If ComfyUI is down, an HQ job FAILS and says so. A lane that silently degrades
to diffusers is indistinguishable from the HQ lane not working - the caller
waits hours, gets a sheet that looks like today's, and has no way to tell
whether the quality lane ran at all. That is the one outcome the `engine`
field exists to prevent, so there is no fallback path in this module to find
later and "improve".

AVAILABILITY IS A RUNTIME QUESTION, NOT A VALIDATION ONE
--------------------------------------------------------
`JobSpec` rejects an unknown engine NAME. This module answers whether a known
engine can run on THIS box right now - is the server reachable, are the
weights on disk. The two give different errors on purpose: a typo and an
unprovisioned box are different problems and a caller can only act on one of
them.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)

COMFY_URL = os.environ.get("COMFYUI_URL", "http://comfyui:8188")
COMFY_TIMEOUT_S = float(os.environ.get("COMFYUI_PROBE_TIMEOUT_S", "4"))

# Where the HQ weights live. A separate tree from /models on purpose: it sits
# on D:, which has the room, while /models is on a C: that has run out twice.
HQ_MODELS = os.environ.get("COMFYUI_MODELS_DIR", "/models-hq")

# The transformer this lane draws with, and the settings it draws at. These
# are the values echoed to the caller, so they must be read from here and from
# the workflow actually submitted - never retyped into a response.
HQ_UNET = os.environ.get("COMFYUI_HQ_UNET",
                         "qwen_image_edit_2511_fp8mixed.safetensors")
HQ_PRECISION = os.environ.get("COMFYUI_HQ_PRECISION", "fp8mixed")
HQ_TEXT_ENCODER = os.environ.get(
    "COMFYUI_HQ_TEXT_ENCODER", "qwen_2.5_vl_7b_fp8_scaled.safetensors")
HQ_VAE = os.environ.get("COMFYUI_HQ_VAE", "qwen_image_vae.safetensors")
HQ_ANGLES_LORA = os.environ.get(
    "COMFYUI_HQ_ANGLES_LORA",
    "qwen-image-edit-2511-multiple-angles-lora.safetensors")

# No Lightning on this lane. That is the point of it: the 4-step distillation
# forces true_cfg_scale=1.0, and at CFG 1.0 there is no classifier-free
# guidance, so the conveyor has NO NEGATIVE PROMPT and cannot be given one -
# every "no extra limbs" instruction lands in the positive conditioning
# instead. Real steps and real CFG are what buy that back.
HQ_STEPS = int(os.environ.get("COMFYUI_HQ_STEPS", "20"))
HQ_CFG = float(os.environ.get("COMFYUI_HQ_CFG", "4.0"))
HQ_ANGLES_SCALE = float(os.environ.get("COMFYUI_HQ_ANGLES_SCALE", "1.0"))
HQ_NEGATIVE = os.environ.get(
    "COMFYUI_HQ_NEGATIVE",
    "extra limbs, extra legs, extra arms, deformed hands, melted face, "
    "blurry, duplicate character, contact sheet, multiple views, text, "
    "watermark, frame, border")


# THE QUANTS A JOB MAY ASK FOR, BY NAME.
#
# A NAME, not a path. A caller handing over an arbitrary file path would be
# choosing what this box loads off disk, and "the model is a request field" is
# only safe while the set of answers is fixed here. Each entry says where the
# file lives for BOTH lanes, because the two resolve it differently: diffusers
# takes an absolute path (a bare name goes to the Hub and fails offline with a
# message that reads like a missing download), ComfyUI takes a name relative
# to its models/unet directory.
#
# REFERENCE RESOLUTION for the diffusers lane, in px (JobSpec.ref_size).
# diffusers' Qwen-Edit-Plus pipeline VAE-encodes each reference at 1024x1024
# whatever the output size, so at 512 px output the reference is ~80% of the
# tokens per step. Measured 2026-11-09 on 288 cells (warrior + wolf x 2 seeds,
# sprite-speed-report-2026-11-09/refsize-spike/REPORT.md):
#   1024  7.21 s/step  30.0 s/cell  warrior 14/48 flagged, painted frames
#    768  5.28 s/step  21.8 s/cell  warrior  1/48 flagged, clean, most motion
#    512  4.01 s/step  16.4 s/cell  wolf faced the wrong way 8/8, props lost
# 768 is the default; 512 stays selectable only as an explicit experiment.
# QWEN_REF_SIZE overrides the default without a deploy.
REF_SIZES = (512, 768, 1024)
REF_SIZE = int(os.environ.get("QWEN_REF_SIZE", "768"))
if REF_SIZE not in REF_SIZES:
    REF_SIZE = 768
# Per-cell cost relative to 1024, measured on the PRODUCTION path after the
# deploy (gpu-run, 12 cells each, default 768): 23.5 s/cell at 4 steps and
# 46.5 at 8, against 30.4 / ~60 at 1024 - so 0.77, i.e. 1.29x faster. The
# spike's 0.73 (21.8 s) was ~6% optimistic; 512 is scaled by the same
# correction from its spike figure and has not been re-measured.
REF_COST = {1024: 1.0, 768: 0.77, 512: 0.58}

# `measured` is what this quant has actually been run at on this card, so a
# caller can see why a choice costs what it costs rather than discovering it
# from a progress bar.
QUANTS = {
    "q2_k": {
        "diffusers": "qwen-image-edit-2511-Q2_K.gguf",
        "comfyui": "gguf/qwen-image-edit-2511-Q2_K.gguf",
        "precision": "Q2_K",
        "measured": "~30 s/cell at 4 steps, CFG 1 - the box default, 3h07 "
                    "for a 210-cell sheet",
    },
    "q3_k_s": {
        "diffusers": "/models/image-gguf/transformers/"
                     "qwen-image-edit-2511-Q3_K_S.gguf",
        "comfyui": "gguf/qwen-image-edit-2511-Q3_K_S.gguf",
        "precision": "Q3_K_S",
        "measured": "sharper at 512 px but no better at 48x64; a full sheet "
                    "measured WORSE overall (27 -> 45 flagged)",
    },
    "q6_k": {
        "diffusers": "/models/image-gguf/transformers/"
                     "qwen-image-edit-2511-Q6_K.gguf",
        "comfyui": "gguf/qwen-image-edit-2511-Q6_K.gguf",
        "precision": "Q6_K",
        "measured": "~175 s/cell at 6 steps CFG 4 on diffusers, ~196 s on "
                    "ComfyUI; halves identity failures (22 -> 10)",
        # Needs block offload on a 12 GB card - the file is 15.70 GiB and
        # OOMs on load without it, which reads like a broken quant rather
        # than a missing flag.
        "needs_offload": True,
    },
    "fp8": {
        "comfyui": "qwen_image_edit_2511_fp8mixed.safetensors",
        "precision": "fp8mixed",
        "measured": "NOT VIABLE on this card: sm_86 has no FP8 tensor cores, "
                    "so ComfyUI logs 'manual cast' and dequantises every "
                    "weight per step. No cell finished in 30 minutes.",
    },
}

# The quant used when a job does not ask. None means "whatever the engine's
# env is configured for", which is how every sheet before this field was built.
DEFAULT_QUANT = None


def quant_file(name: str, engine: str) -> str | None:
    """The weight file for this quant on this engine, or None if unsupported.

    fp8 has no diffusers entry on purpose: that lane loads GGUF through
    `GGUFQuantizationConfig` and has no path for an fp8 safetensors.
    """
    spec = QUANTS.get(name) or {}
    return spec.get("comfyui" if engine == "comfyui-hq" else "diffusers")


# Every engine a job may name, with what a caller needs to choose between
# them. Served by GET /api/action-catalog (`engines`) so something2 and the
# web UI read ONE list instead of hardcoding names. jobs.ENGINES is built
# from these keys - add an engine here or nowhere.
#
# `turnaround` says which renderer draws the 8 direction views: the pose and
# video engines change only the ACTION frames, the views are the default
# lane's.
ENGINE_INFO = {
    "diffusers": {
        "label": "Qwen-Image-Edit (default)",
        "experimental": False, "turnaround": "diffusers",
        "summary": "Pose described in text. The measured default lane.",
    },
    "comfyui-hq": {
        "label": "Qwen-Image-Edit via ComfyUI (high quality)",
        "experimental": False, "turnaround": "comfyui-hq",
        "summary": "Higher precision, no distillation; hours per sheet.",
    },
    "pose-skeleton": {
        "label": "Qwen-Image-Edit + pose skeleton",
        "experimental": True, "turnaround": "diffusers",
        "summary": "Each frame's pose is SHOWN as a stick figure instead of "
                   "described. Fixed facing and frozen frames in the probe; "
                   "~1.5x the cost per cell. Actions without an authored "
                   "skeleton (death, sway, use; idle/cast/damage in profile; "
                   "attack head-on) fall back to text per cell. Back views "
                   "can lose identity (no face to anchor on).",
    },
    "anypose": {
        "label": "Qwen-Image-Edit + pose skeleton + AnyPose LoRA",
        "experimental": True, "turnaround": "diffusers",
        "summary": "pose-skeleton plus the AnyPose LoRA pair. MEASURED WORSE "
                   "on pixel art: colours drift (identity 0.099 vs 0.025 "
                   "without it, every frame flagged). Kept for comparison; "
                   "prefer pose-skeleton.",
    },
    "wan-animate": {
        "label": "Wan2.2 image-to-video + pixel-animate LoRA",
        "experimental": True, "turnaround": "diffusers",
        "summary": "One short video clip per action and direction, sampled "
                   "into frames, so a row's frames are drawn together: best "
                   "identity and size consistency. ~2.4 min per clip. "
                   "Frames cannot be redrawn individually.",
    },
}
# Engines whose ACTION cells are Qwen renders and can be redrawn per cell.
CELL_REDRAWABLE = ("diffusers", "comfyui-hq", "anypose", "pose-skeleton")


def _hf_missing(pairs) -> list[str]:
    """(repo, filename) pairs not in the local HF cache. No network."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception as e:  # noqa: BLE001
        return [f"huggingface_hub unavailable: {e}"]
    cache = os.environ.get("HF_HUB_CACHE") or "/models"
    out = []
    for repo, name in pairs:
        hit = try_to_load_from_cache(repo, name, cache_dir=cache)
        if not isinstance(hit, str) or not os.path.isfile(hit):
            out.append(f"{repo}/{name}")
    return out


def catalog() -> list[dict]:
    """Every engine with whether it can run here, for the catalog route."""
    return [{"name": k, **v, "available": unavailable_reason(k) is None,
             "unavailable_reason": unavailable_reason(k)}
            for k, v in ENGINE_INFO.items()]


def comfy_reachable() -> tuple[bool, str]:
    """Is the ComfyUI server answering? Returns (ok, detail)."""
    try:
        req = urllib.request.Request(f"{COMFY_URL}/system_stats")
        with urllib.request.urlopen(req, timeout=COMFY_TIMEOUT_S) as r:
            json.load(r)
        return True, ""
    except urllib.error.URLError as e:
        return False, f"ComfyUI at {COMFY_URL} is not answering ({e.reason})"
    except Exception as e:  # noqa: BLE001
        return False, f"ComfyUI at {COMFY_URL} is not answering ({e})"


# Smallest plausible size for each weight, in bytes. EXISTENCE IS NOT ENOUGH:
# a half-downloaded file exists, passes `os.path.exists`, and then fails at
# load with a corrupt-safetensors error - hours after the job was accepted,
# and looking nothing like "the download did not finish". Observed exactly
# that during this lane's own provisioning, with the transformer at 11.8 of
# 19.12 GiB reporting as present.
#
# Floors rather than exact sizes: a re-quantised or re-uploaded file may
# differ by metadata, and the job of this check is to catch a truncation, not
# to pin a build. The real sizes are 19.12 GiB, 8.74 GiB, 0.24 GiB, 0.27 GiB.
# A FLOOR PER KIND CANNOT WORK FOR THE TRANSFORMER, which is the one file this
# lane is meant to swap. The first version hard-coded 17 GiB from the fp8
# file's 19.12 GiB and then reported the 15.70 GiB Q6_K as truncated - a check
# calibrated to one model, in the slot whose whole purpose is holding
# different ones.
#
# So known transformers carry their own expected size, and anything
# unregistered falls back to a weak sanity floor. Registering a size is what
# buys real truncation detection; not registering one is not an error, it just
# means a half-downloaded unknown file is only caught if it is tiny.
EXPECTED_BYTES = {
    "qwen_image_edit_2511_fp8mixed.safetensors": 20_533_762_817,
    "qwen-image-edit-2511-Q6_K.gguf": 16_852_417_120,
    "qwen-image-edit-2511-Q3_K_S.gguf": 9_218_914_912,
    "qwen_2.5_vl_7b_fp8_scaled.safetensors": 9_384_670_680,
    "qwen_image_vae.safetensors": 253_806_246,
    "qwen-image-edit-2511-multiple-angles-lora.safetensors": 295_140_688,
}

# Used only when the file is not in EXPECTED_BYTES above.
MIN_BYTES = {
    "unet": 1 * 1024 ** 3,
    "text_encoders": 1 * 1024 ** 3,
    "vae": 50 * 1024 ** 2,
    "loras": 50 * 1024 ** 2,
}

# How far under its expected size a file may sit and still count as complete.
# Not zero: a re-upload or a different build of the same quant can differ by
# metadata, and this check exists to catch a truncation, not to pin a build.
SIZE_TOLERANCE = 0.98


def missing_weights() -> list[str]:
    """HQ weight files that are absent or obviously incomplete.

    Returns a description per problem, not just a name, so the 422 says
    whether a file is missing or truncated - two different operator actions.
    """
    want = [
        ("unet", HQ_UNET), ("text_encoders", HQ_TEXT_ENCODER),
        ("vae", HQ_VAE), ("loras", HQ_ANGLES_LORA),
    ]
    out = []
    for kind, name in want:
        path = os.path.join(HQ_MODELS, kind, name)
        if not os.path.exists(path):
            out.append(name)
            continue
        try:
            size = os.path.getsize(path)
        except OSError as e:  # noqa: PERF203
            out.append(f"{name} (unreadable: {e})")
            continue
        expected = EXPECTED_BYTES.get(os.path.basename(name))
        floor = (expected * SIZE_TOLERANCE if expected
                 else MIN_BYTES.get(kind, 0))
        if size < floor:
            detail = (f"expected ~{expected / 1024 ** 3:.2f} GiB"
                      if expected else
                      f"expected at least {floor / 1024 ** 3:.1f} GiB")
            out.append(f"{name} (incomplete: {size / 1024 ** 3:.2f} GiB, "
                       f"{detail} - a download still in progress looks "
                       f"exactly like this)")
    return out


def unavailable_reason(engine: str) -> str | None:
    """Why this engine cannot run here, or None when it can.

    Checks the WEIGHTS first and the server second, because a missing file is
    a definite, actionable answer while an unreachable server might be a
    container still starting - and naming the wrong one sends an operator to
    the wrong place.
    """
    if engine in ("diffusers", "pose-skeleton"):
        return None
    if engine in ("anypose", "wan-animate"):
        import pose_engines
        missing = _hf_missing(pose_engines.anypose_weight_files()
                              if engine == "anypose"
                              else pose_engines.wan_weight_files())
        if missing:
            return (f"{len(missing)} weight file(s) not in the model cache: "
                    f"{', '.join(missing)}. Fetch them with make provision "
                    f"tier=all only=" + ("anypose-lora" if engine == "anypose"
                    else "wan22-i2v-high-q4ks,wan22-i2v-low-q4ks,"
                         "wan22-i2v-companions,wan22-i2v-lightning,"
                         "wan22-pixel-animate"))
        return None
    if engine != "comfyui-hq":
        return f"unknown engine {engine!r}"

    missing = missing_weights()
    if missing:
        return (f"{len(missing)} HQ weight file(s) not on disk under "
                f"{HQ_MODELS}: {', '.join(missing)}")
    ok, detail = comfy_reachable()
    if not ok:
        return detail
    return None


def _body_plan_echo(body_plan: str | None) -> dict:
    """`body_plan` for the atlas, or nothing at all when none was asked for.

    OMITTED rather than reported as "humanoid" when unset, so an atlas written
    before this existed and an atlas from a job that never mentioned a body
    read identically. A consumer checking for a quadruped sheet tests for the
    key; it cannot be misled by a default that was never a caller's choice.

    `source` is always "requested": detection was measured and dropped (64%,
    with props confidently called humanoid), so a value here is ALWAYS one a
    caller sent. If detection is ever added, this is where "detected" and a
    confidence belong - and the key must keep meaning "what actually drew it".
    """
    if not body_plan:
        return {}
    return {"body_plan": {"value": body_plan, "source": "requested"}}


def provenance(engine: str, *, steps: int | None = None,
               cfg: float | None = None, loras: list | None = None,
               model_file: str | None = None,
               precision: str | None = None,
               body_plan: str | None = None,
               ref_size: int | None = None) -> dict:
    """What actually drew this sheet, for the atlas and the job record.

    The arguments exist so a caller passes the values IT used rather than the
    configured defaults. A job retried at different settings must echo the
    pixels that exist, not the settings a later reader happens to have.

    `loras` is a list of {name, scale}, never bare names: the scale is
    load-bearing here - `angles_scale` pins pose as well as camera - so a name
    alone discards the number most likely to explain a bad sheet.
    """
    if engine == "wan-animate":
        import pose_engines as pe
        return {
            "name": "wan-animate",
            "model_file": f"{pe.WAN_HIGH_GGUF} + {pe.WAN_LOW_GGUF}",
            "precision": "gguf",
            "steps": pe.WAN_STEPS, "cfg": 1.0,
            "clip_frames": pe.WAN_CLIP_FRAMES,
            "loras": [{"name": pe.WAN_LIGHTNING_HIGH, "scale": 1.0},
                      {"name": pe.WAN_LIGHTNING_LOW, "scale": 1.0},
                      {"name": pe.WAN_PIXEL_WEIGHT, "scale": pe.WAN_PIXEL_SCALE,
                       "on": pe.WAN_PIXEL_ON}],
            # The direction views are the default lane's renders.
            "turnaround": "diffusers",
            **_body_plan_echo(body_plan),
        }
    if engine in ("diffusers", "anypose", "pose-skeleton"):
        # Imported lazily: this module is imported by the API process, which
        # must not pull torch in at import time.
        import qwen_edit
        extra = []
        if engine in ("anypose", "pose-skeleton"):
            import pose_engines as pe
            extra = [{"name": lo["weight"], "scale": lo["scale"]}
                     for lo in pe.anypose_loras(engine)]
        return {
            "name": engine,
            **({"view_scale": pe.ANYPOSE_VIEW_SCALE}
               if engine != "diffusers" else {}),
            "model_file": os.path.basename(qwen_edit.GGUF_FILE),
            "precision": "gguf",
            "steps": steps if steps is not None else qwen_edit.LIGHTNING_STEPS,
            "cfg": cfg if cfg is not None else 1.0,
            "loras": (loras if loras is not None else [
                {"name": qwen_edit.ANGLES_WEIGHT, "scale": 1.0},
                {"name": qwen_edit.LIGHTNING_WEIGHT,
                 "scale": qwen_edit.LIGHTNING_SCALE},
            ]) + extra,
            # The reference resolution the cells were ACTUALLY rendered at
            # (config.json's resolved value; 1024 for a sheet built before
            # the field existed). Omitted only when a caller passes nothing.
            **({"ref_size": int(ref_size)} if ref_size else {}),
            **_body_plan_echo(body_plan),
        }
    return {
        "name": "comfyui-hq",
        "model_file": model_file or HQ_UNET,
        "precision": precision or HQ_PRECISION,
        "steps": steps if steps is not None else HQ_STEPS,
        "cfg": cfg if cfg is not None else HQ_CFG,
        "loras": loras if loras is not None else [
            {"name": HQ_ANGLES_LORA, "scale": HQ_ANGLES_SCALE},
        ],
        **_body_plan_echo(body_plan),
    }
