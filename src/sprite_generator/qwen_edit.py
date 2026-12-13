"""Qwen-Image-Edit-2511 on a 12 GB card, via GGUF.

This module exists to overturn one line in `tasks.py`:

    the two that were wanted - fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA
    ... - are trained against Qwen-Image-Edit, whose transformer does not fit
    this card.

That is true of the **bitsandbytes NF4** path `tasks.get_edit_pipeline` takes.
It is not true of GGUF. `unsloth/Qwen-Image-Edit-2511-GGUF` publishes the 20B
transformer at 7.47 GB (Q2_K), 9.92 GB (Q3_K_M) and 11.9 GB (Q4_0), and
diffusers loads those through `from_single_file` + `GGUFQuantizationConfig`.

Why this model and not a smaller one: it is the only open editor with a
purpose-built **8-azimuth camera LoRA**. Everything ADR 0003 and 0004 built to
fake directional consistency - derived view cores, 3/4-view skeletons, the
TripoSR to UniRig conveyor - collapses into one prompt token here. See ADR 0005.

STATUS: written against the published model cards and the diffusers GGUF docs;
NOT yet executed on this machine (no disk free at the time of writing). Run
`python qwen_edit.py --selftest` before trusting any of it.

--------------------------------------------------------------------------
The memory plan, which is the whole reason this is a separate module
--------------------------------------------------------------------------

Three components, and they do NOT fit simultaneously:

    transformer (GGUF Q3_K_M)         9.92 GB
    text encoder Qwen2.5-VL (NF4)      5.80 GB
    VAE                                ~0.25 GB
                                      ---------
                                       ~16 GB   against ~11.7 GB free

They do not need to. The text encoder runs ONCE per prompt and is then dead
weight for the entire denoising loop. So the batch structure is:

    pass 1   load TE, encode EVERY prompt for the sheet, cache, unload TE
    pass 2   load the transformer ONCE, denoise all ~150 cells, never reload
    pass 3   VAE decode + pixelate on the way out

Pass 2 is the one that matters. Reloading a 10 GB transformer per cell turns a
40-minute sheet into an overnight one, and that is the failure mode to watch
for - it does not error, it is just slow.

There is no GGUF for the text encoder: `GGUFQuantizationConfig` covers diffusion
transformers, not `transformers` text encoders. NF4 via bitsandbytes is the
supported route for that half, which is why both quantisation stacks are
required at once.

The API supports the split. Verified against diffusers 0.39.0 with
`scripts/inspect-qwen-api.py` (run it again after any upgrade):

    encode_prompt(prompt, image, device, num_images_per_prompt,
                  prompt_embeds, prompt_embeds_mask, max_sequence_length)
    __call__(..., prompt_embeds, prompt_embeds_mask,
             negative_prompt_embeds, negative_prompt_embeds_mask, ...)
    model_cpu_offload_seq = text_encoder->transformer->vae

**But note `encode_prompt` takes `image`.** Qwen-Image-Edit's text encoder is a
vision-language model, so an embedding is a function of the (prompt, image)
PAIR, not of the prompt alone. That bounds the batching: all 8 directions of one
turnaround share a single concept image and can be encoded together, but a later
stage whose input is the PREVIOUS stage's output cannot be encoded ahead of
time. The batch structure is therefore per-stage, not global - which is not what
ADR 0005 originally assumed.

MEASURED CONSTRAINT (2026-08-23): this WSL has 10 GiB of RAM, not the 11 GiB the
config requests, with ~7 GiB available. `enable_model_cpu_offload` keeps every
idle component in system RAM, so ~15 GiB of residency against 7 GiB free means
swapping. The simple path below still runs; it is just slow. Prove it works
first, then split into encode/denoise passes - in that order, because an
optimisation layered onto something unproven hides which half is broken.
"""

from __future__ import annotations

import logging
import os
import sys

import torch

logger = logging.getLogger(__name__)

# The pipeline is assembled from TWO publishers, because neither alone fits.
#
#   REPO         supplies the NF4 text encoder (5.09 GB), VAE, tokenizer and
#                scheduler. Its own transformer subfolder is 11.59 GB and is
#                deliberately NOT downloaded - see scripts/fetch-qwen-edit.py.
#   GGUF_REPO    supplies the transformer, smaller than the NF4 one.
#   CONFIG_REPO  supplies the transformer's architecture config only (a few KB).
#                Taken from the official repo rather than the 4bit one, whose
#                config carries an embedded bitsandbytes quantization_config
#                that contradicts the GGUF weights being loaded against it.
REPO = os.environ.get("QWEN_EDIT_REPO", "ovedrive/Qwen-Image-Edit-2511-4bit")
CONFIG_REPO = os.environ.get("QWEN_EDIT_CONFIG_REPO", "Qwen/Qwen-Image-Edit-2511")

# Which GGUF to pull. Q3_K_M is the default because it is the largest quant that
# leaves headroom for activations on an 11.7 GB budget:
#
#   Q2_K     7.47 GB   comfortable, visibly degraded
#   Q3_K_M   9.92 GB   default - fits with ~1.8 GB spare
#   Q4_0    11.9 GB    does NOT fit resident; needs offload, which costs the
#                      whole speed argument for keeping it resident
#
# Overridable because "fits" is a claim about this card and this image size, and
# the first thing to try when quality is short is a bigger quant at 384px.
#
# Mind the case: the repo is `Qwen-Image-Edit-2511-GGUF`, its files are
# `qwen-image-edit-2511-*.gguf`. A wrong-cased name here does not 404 loudly -
# it makes huggingface_hub match nothing and report success.
GGUF_REPO = os.environ.get("QWEN_EDIT_GGUF_REPO", "unsloth/Qwen-Image-Edit-2511-GGUF")
# Q3_K_S, upgraded from Q2_K on 2026-10-23. The quant has to leave room for
# activations and the VAE inside 11.7 GiB, because this module keeps the
# transformer RESIDENT rather than offloading it (see denoise_only for why):
#
#   Q2_K     7.47 GB   works. 2.7 GiB free, 7.9 s/step at 512px
#   Q3_K_S   9.22 GB   works. 1.0 GiB free, ~10% slower per cell
#   Q3_K_M   9.92 GB   does NOT fit resident - OOMs by ~24 MiB mid-denoise
#
# Q3_K_S sits between the two and had never been tried; the OOM on record is
# Q3_K_M's, a different and larger file. Measured 2026-10-23 on the armoured
# demon core_abac255e360e, masked colour distance from the concept:
#
#   Q2_K   raw 512  0.0336        Q3_K_S raw 512  0.0108   3x closer
#   Q2_K   @ 48x64  0.1322        Q3_K_S @ 48x64  0.1196
#
# **The gain is in the 512px render and is NOT visible at 48x64**, which the
# previous note here already said and which that measurement confirms: at the
# production cell size both quants land in the same place, because what is
# lost there is spatial structure and no quant restores it. The reason to run
# Q3_K_S anyway is that everything downstream reads the 512px cell - the
# cutout, the quality checks, and any larger cell a caller asks for.
#
# 1.0 GiB of headroom is thin. If a full sheet starts OOMing, set
# QWEN_EDIT_GGUF_FILE=qwen-image-edit-2511-Q2_K.gguf to go back; that name
# resolves from the unsloth cache repo and needs no download.
# Q3_K_S IS AVAILABLE AND IS NOT THE DEFAULT. Built a full 7-action sheet
# with it on 2026-10-23 (job d3083b62) against the identical Q2_K sheet
# (2ff8af36) - same concept, same seed, same 210 cells:
#
#                      Q2_K        Q3_K_S
#   flagged         27 (12.9%)   45 (21.4%)
#   identity fails      22           15      better, as predicted
#   identity median  0.0103       0.0069    33% better
#   facing fails         8           31      WORSE, and unexplained
#   build time        3h07         ~4h02     +29%
#   peak VRAM        ~9.6 GB      11.48 GB   806 MiB headroom left
#
# So it does what it was adopted for - the 512px render is measurably closer
# to the concept - and it costs more than it returns overall. The facing
# regression is NOT dismissable as a measurement artefact: the turnaround
# anchors got STRONGER under Q3_K_S (dir_ne lean -0.047 -> -0.105, dir_e
# -0.096 -> -0.128), so the check is more trustworthy, not less. But the two
# quants' views also differ a lot (|Q2-Q3| 19-42 mean grey), so whether the
# cells genuinely face worse is unresolved.
#
# Left as a one-variable switch rather than a default, because 806 MiB of
# headroom plus 29% more wall clock is a real operational cost for a trade
# that is not clearly positive:
#
#   QWEN_EDIT_GGUF_FILE=/models/image-gguf/transformers/qwen-image-edit-2511-Q3_K_S.gguf
#
# It MUST be the absolute path - that file is fetched to a destination, not
# into the HF cache, and `_gguf_url` only treats an absolute path as local.
# A bare name goes to the Hub and fails offline with a message about the repo
# not having the file, which reads like a missing download.
GGUF_FILE = os.environ.get("QWEN_EDIT_GGUF_FILE", "qwen-image-edit-2511-Q2_K.gguf")

# bfloat16, not float16, despite the 3060's weak bf16 throughput.
# Qwen-Image is a flow-matching model trained in bf16; fp16 has a much smaller
# exponent range and flow-matching sampling is where that shows up, as NaN
# latents that surface only as a black image. Losing some speed beats losing the
# frame. This is the opposite of the call `tasks.py` makes for SD1.5/SDXL, and
# deliberately so.
DTYPE = torch.bfloat16

# Where the text encoder runs during the encode pass. It is the only thing on
# the card at that point, so it goes on directly rather than through an offload
# hook - offloading a component that has the GPU to itself is pure overhead.
DEVICE_STR = "cuda" if torch.cuda.is_available() else "cpu"

# fal's LoRA. Trained on 3000+ Gaussian-Splatting renders; 96 poses.
ANGLES_LORA = os.environ.get("QWEN_ANGLES_LORA",
                             "fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA")
ANGLES_WEIGHT = "qwen-image-edit-2511-multiple-angles-lora.safetensors"

# Step distillation: 40 steps -> 4. The model card's own recommendation is to
# run the LoRA at strength 0.7 rather than 1.0.
#
# weight_name is REQUIRED for this one. The repo holds 4-step and 8-step LoRAs
# in both bf16 and fp32, plus a 20 GB fp8 full checkpoint - load_lora_weights
# cannot guess, and naming the file is also what keeps the fetch script from
# pulling a 107 GB repo.
LIGHTNING_LORA = os.environ.get("QWEN_LIGHTNING_LORA",
                                "lightx2v/Qwen-Image-Edit-2511-Lightning")
LIGHTNING_WEIGHT = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
LIGHTNING_SCALE = float(os.environ.get("QWEN_LIGHTNING_SCALE", "0.7"))
LIGHTNING_STEPS = int(os.environ.get("QWEN_LIGHTNING_STEPS", "4"))


# --- the angle vocabulary -----------------------------------------------
#
# These strings are not descriptive prose. They are the exact tokens the LoRA
# was trained on, and paraphrasing them ("from the left", "side-on") silently
# drops back to the base model's own interpretation - which is the failure this
# whole module exists to avoid. Copy them verbatim.

AZIMUTHS = {
    "s":  "front view",             #   0 deg - toward the camera
    "se": "front-right quarter",    #  45
    "e":  "right side",             #  90
    "ne": "back-right quarter",     # 135
    "n":  "back view",              # 180 - away from the camera
    "nw": "back-left quarter",      # 225
    "w":  "left side",              # 270
    "sw": "front-left quarter",     # 315
}

ELEVATIONS = {
    "low":      "low-angle shot",   # -30
    "eye":      "eye-level shot",   #   0
    "elevated": "elevated shot",    #  30
    "high":     "high-angle shot",  #  60
}

DISTANCES = {
    "close":  "close-up",   # x0.6
    "medium": "medium shot",  # x1.0
    "wide":   "wide shot",  # x1.8
}

# An isometric game wants a raised camera, not eye level. "elevated" (30 deg) is
# the closest trained elevation to the classic 30 deg isometric projection;
# "high" (60) looks top-down and reads as a different genre.
# eye-level, not elevated, and the reason is ground patches rather than taste.
#
# The angles LoRA was trained on Gaussian-Splatting captures of real scenes, so
# it renders a ground plane under the subject. `elevated shot` (30 deg) tilts
# the camera down and puts a large area of that plane in frame, which comes back
# as a dirt blob - and on front and back views the character's dark legs merge
# into it, so no keying or width rule can separate them (measured: the patch
# reaches 95% of the sprite's peak width).
#
# At eye level the ground is edge-on and collapses to a thin strip at the feet,
# clear of the legs, which strip_ground_patch removes cleanly. Verified over a
# full 8-direction turnaround: no patch anywhere, profiles still correct.
#
# The cost is the raised isometric angle. Distance was tested as a way to keep
# the tilt (a tighter crop might push the ground out of frame) and does not
# work - it crops the legs instead. Set QWEN_ISO_ELEVATION=elevated to go back.
ISO_ELEVATION = os.environ.get("QWEN_ISO_ELEVATION", "eye")

# Framing. Relevant to ground patches as well as to size: the LoRA renders a
# ground plane under the subject, and how much of it lands in frame depends on
# both the elevation AND the crop. A tighter shot can push it out entirely
# while keeping the elevated angle an isometric game wants.
#
# DEFAULTS TO `wide` SINCE 2026-11-03, AND THAT FIXES THE PROFILE CLOSE-UPS.
# At `medium` the two profile views come back cut off at the thigh with the
# head at the frame edge - reported on five jobs across two concepts, and the
# reason `figure_ratio` cannot see it is that every action cell is
# re-conditioned on that same cut reference, so the ratio cancels.
#
# The mechanism looks like frame-filling: a figure in profile is the NARROWEST
# of the eight views, so the model scales it up until the head and thighs leave
# the frame. That predicts e/w and not s/n, which is exactly what is measured.
#
# Measured on one concept, all 8 directions, same seed, medium -> wide:
#
#   s   0.97x area   se  0.98x   ne  0.94x   n  0.99x   nw  0.98x   sw  0.95x
#   e   0.55x area, aspect 0.762 -> 0.699, h_frac 1.000 -> 0.973
#   w   0.61x area, aspect 0.746 -> 0.551, h_frac 1.000 -> 0.988
#
# Six of eight are unchanged within a percent or two and only the profiles move,
# so this is targeted rather than a global zoom-out. IT COSTS NO RESOLUTION:
# the area falls because the silhouette becomes a slim whole body instead of a
# bulky torso, while h_frac stays ~0.97, so the figure is still nearly frame
# height and the sheet fit has as many pixels to work with as before.
#
# IT IS A REDUCTION, NOT A CURE. On a second concept the same change moved `e`
# from aspect 0.904 to 0.770 and the figure is STILL cut at the thigh. So the
# semantic reference check (SOMET-696, judging dir_<d>.png before any action
# cell is drawn) is still needed; this lowers how often it has to fire.
#
# Do NOT reach for `close` to control the ground plane - that was tried and it
# crops the legs, which is the same defect this setting now exists to avoid.
ISO_DISTANCE = os.environ.get("QWEN_ISO_DISTANCE", "wide")

# Per-azimuth prompt reinforcement. Measured, not decorative.
#
# The LoRA card says to use its trigger tokens alone. For the front/back axis
# that is true - `back view` returns a genuine back with no face. It is FALSE
# for the two 90-degree profiles: measured 2026-08-23, `right side` and
# `left side` both came back near-frontal with the face fully visible.
#
# Hypotheses tested and rejected before landing here:
#   - the Lightning LoRA diluting the angles LoRA (tried without it, 20 steps)
#   - the elevated camera flattening the rotation (tried at eye level)
#   - Q2_K quantisation being too coarse to steer (disproved by this fix -
#     the model produces clean profiles at Q2_K once asked properly)
#
# Only the sides get a hint. Do NOT apply this globally: telling the FRONT view
# that the character faces sideways is a direct contradiction, and the model
# resolves contradictions by picking one at random per seed.
#
# Kept SHORT deliberately. Prompt length is not free: stage 1's bitsandbytes
# dequant fallback allocates against sequence length, and the first working
# version of this hint ("strict profile view, the character faces exactly
# sideways, only one eye visible, nose in silhouette") reliably OOM'd on a
# 1.02 GiB buffer once more than one long-hinted direction was in a batch.
AZIMUTH_HINTS = {
    "e": ", exact side profile, one eye visible",
    "w": ", exact side profile, one eye visible",
}

# OPEN BUG: the hint above fixed `e`. It did NOT fix `w`, and on a humanoid the
# two come back as the SAME facing rather than mirrored.
#
# Measured 2026-10-21, `qwen_edit.py --selftest --directions s,e,w`, mean
# absolute pixel difference between the two rendered panels:
#
#   subject            |e - w|   |e - mirror(w)|   verdict
#   zombie, seed 0        4.70           24.55     w duplicates e
#   zombie, seed 7        6.14           21.26     w duplicates e
#   grey wolf, seed 0    52.01           33.81     mirrored, but see below
#
# A correct left profile would be far from `e` and CLOSE to `mirror(e)`. The
# humanoid is the opposite on both seeds, and 4.7 is near-identical - looked
# at, both panels put the feet toward screen-right. The quadruped does mirror,
# but its `w` is closer to the FRONT view (|s - w| 28.1) than to `e` (52.0),
# so it is a weak near-frontal profile rather than a clean left side. Neither
# subject produced a usable left profile.
#
# `s` is also not reliably a true front view: the wolf's came back holding the
# source's 3/4 pose (|s - e| 52.7 against |s - w| 28.1).
#
# Why this matters beyond aesthetics: an 8-direction sheet maps one row per
# facing, so a consumer that walks a character west gets the east sprite and
# the character moonwalks. something2 maps world facings onto these rows.
#
# PROMPT WORDING DOES NOT FIX IT. Three wordings, one encode, seed 0, same
# subject, scored right-against-left as above:
#
#   , exact side profile, one eye visible            4.70 vs 24.55  broken
#   , exact side profile facing left/right, ...     12.55 vs 24.28  broken
#   , facing left/right, one eye visible             9.44 vs 24.25  broken
#
# Spelling out the screen direction moves the pair apart a little and never
# makes it a mirror. Dropping the generic hint is worse than broken: both
# panels came back near-FRONTAL, which is the measurement behind this hint
# existing at all.
#
# MIRRORING THE OUTPUT IS NOT THE FIX EITHER, and not because it looks wrong -
# it swaps the hands of anything asymmetric, so a sword changes sides between
# rows. Rejected by the owner on those grounds, correctly.
#
# WHAT DOES WORK: mirror the SOURCE, ask for `right side`, mirror the result.
# Mirroring an image mirrors the whole scene, so
#
#     M(render(M(C), east)) == render(C, west)
#
# exactly. The model is only ever asked for the azimuth it can actually do,
# and the character it is shown genuinely has its left and right swapped, so
# the hand a sword is in is correct once the result is flipped back. That is
# the whole difference from mirroring the finished east render.
#
# Measured, same subject and seed, against the known-good east panel:
#
#   west via the `left side` prompt   |e-w| 4.70   |e-mirror(w)| 24.55  broken
#   west via mirrored source         |e-w| 25.56   |e-mirror(w)|  6.27  correct
#
# NOT wired in. It costs a second encode pass per stage, because an embedding
# is a function of the (prompt, IMAGE) pair and the mirrored source is a
# different image - so the four western azimuths cannot share the eastern
# encode. The denoise cell count is unchanged. See `_flipsrc` in the session
# that measured this, and decide before build-sheet.py grows a second pass.
#
# What IS established: `e` is a genuine right-side profile and the subject in
# it faces SCREEN-RIGHT. A viewer who sees your right side sees you facing
# their right, so "right side" is subject-relative and the compass keys are
# camera azimuths, which is what a caller mapping facings onto rows needs.
#
# QUADRUPEDS: ALL 8 DIRECTIONS MEASURED, AND THE BODY PLAN IS NOT THE CASUALTY
# (2026-11-04, Beast Skirmisher concept at its own seed 1315155516, baseline
# prompts, `_quad8`). This extends the grey-wolf note above from 3 directions
# to 8, on a second quadruped.
#
#   |e - w|   53.55   |e - mirror(w)|  82.77   NOT a mirrored pair
#   |ne - nw| 70.69   |ne - mirror(nw)| 31.12  correctly mirrored
#   |se - sw| 34.92   |se - mirror(sw)| 75.48  collapsed onto each other
#   |s - se|  21.11                            front quarter sits on the front
#
# Read that as: the quadruped inherits the SAME failures a humanoid has -
# front quarters collapse, `w` is not a mirror of `e` - plus one of its own,
# the wolf's symptom, `s` comes back as a three-quarter holding the concept's
# pose rather than a true front view. By eye, `e` faces screen-LEFT and `w`
# faces screen-RIGHT, i.e. the profile pair is swapped as well as unmirrored.
# `n` is a genuine back view. The back quarters are fine, exactly as on a
# humanoid.
#
# **ALL EIGHT KEPT FOUR LEGS.** That is the load-bearing part. The turnaround
# stage carries no pose text beyond the camera trigger, so it does not invent
# a body - the upright bipedal beast-man that something2 reported appears only
# in ACTION cells, where `action_prompts.json` supplies human anatomy ("arms
# at sides", "fingers open"). So the two defects live in different stages and
# have different fixes: pose text owns the body plan, this LoRA owns the
# directions. Do not conflate them, and do not expect a pose-text fix to
# straighten the turnaround.

# Global override, still available for experiments. Applied to every azimuth.
EXTRA_PROMPT = os.environ.get("QWEN_EXTRA_PROMPT", "")


def angle_prompt(azimuth: str,
                 elevation: str = ISO_ELEVATION,
                 distance: str = ISO_DISTANCE) -> str:
    """Build the LoRA's trigger string: `<sks> <azimuth> <elevation> <distance>`.

    Raises on an unknown key rather than falling through to a paraphrase. A
    silently wrong camera angle is the exact class of bug ADR 0003 spent a week
    on ("move up right" contained "move up"), and it is cheap to make loud.

    `distance` defaults to ISO_DISTANCE, not to a hardcoded "medium". It was
    hardcoded, and the turnaround path already read ISO_DISTANCE - so setting
    QWEN_ISO_DISTANCE widened the turnaround REFERENCES while every action
    cell stayed at a medium shot, which desynchronises the cells from the
    views they are scored against. Both ends now read one knob. The default
    is still "medium", so this changes nothing until the knob is turned.
    """
    for key, table, what in ((azimuth, AZIMUTHS, "azimuth"),
                             (elevation, ELEVATIONS, "elevation"),
                             (distance, DISTANCES, "distance")):
        if key not in table:
            raise KeyError(
                f"unknown {what} {key!r}; the LoRA only recognises "
                f"{sorted(table)} and a paraphrase silently does nothing"
            )
    base = f"<sks> {AZIMUTHS[azimuth]} {ELEVATIONS[elevation]} {DISTANCES[distance]}"
    return base + AZIMUTH_HINTS.get(azimuth, "") + EXTRA_PROMPT


# --- loading ------------------------------------------------------------

_pipe = None


def _parse_gib(spec: str) -> int:
    """'10.5GiB' / '10.5' / '11GB' -> bytes. A bare number is read as GiB."""
    s = str(spec).strip().lower().rstrip("b")
    if s.endswith("gi"):
        return int(float(s[:-2]) * 1024 ** 3)
    if s.endswith("g"):
        return int(float(s[:-1]) * 1000 ** 3)
    return int(float(s) * 1024 ** 3)


def _host_ram_available() -> int:
    """MemAvailable in bytes, or -1 if it cannot be read."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return -1


def _gguf_url(name: str | None = None) -> str:
    # An absolute QWEN_EDIT_GGUF_FILE is a local file (e.g. /models/image-gguf/transformers/...,
    # decisions/0012) and goes to from_single_file as-is. Building a Hub URL out
    # of it would produce a malformed "blob/main//models/..." path.
    #
    # `name` lets a single JOB pick its quant; None keeps the env-configured
    # one, so every existing caller is unaffected.
    f = name or GGUF_FILE
    if os.path.isabs(f):
        return f
    return f"https://huggingface.co/{GGUF_REPO}/blob/main/{f}"


def load_pipeline(with_angles: bool = True,
                  with_lightning: bool = True,
                  sequential: bool = False,
                  cache_dir: str = "/models"):
    """Build the editing pipeline. Cached; call repeatedly without cost.

    Deliberately does NOT call `.to('cuda')`. `enable_model_cpu_offload` moves
    each component on as it is needed and off afterwards, which is what lets the
    text encoder and the transformer share a card that cannot hold both.
    """
    global _pipe
    if _pipe is not None:
        return _pipe

    from diffusers import (GGUFQuantizationConfig, QwenImageEditPlusPipeline,
                           QwenImageTransformer2DModel)

    token = os.environ.get("HF_TOKEN") or None

    # Evict whatever else holds the card BEFORE touching the checkpoint.
    #
    # The worker keeps SD pipelines resident in `tasks.pipes`, and a warm
    # All-In-One sits on ~2.7 GB. A 9.92 GB transformer plus activations does
    # not fit alongside that, and the failure is not a clean OOM: GGUF weights
    # are placed as from_single_file walks the file, so a short card fills
    # part-way through and dies with a CUDA error that reads like a driver
    # fault. `tasks.get_edit_pipeline` learned this the same way.
    #
    # Checked via sys.modules rather than `import tasks`.
    #
    # If tasks is already imported we are inside the Celery worker and its
    # `pipes` dict is the thing holding VRAM. If it is not, we are running
    # standalone (--selftest) and there is nothing to evict - and IMPORTING it
    # would be actively harmful: tasks.py raises at import when
    # COMPUTE_DEVICE=cuda is set without a usable card, builds a Celery app,
    # and pulls in poses/psycopg2. None of that belongs in a self-test whose
    # entire purpose is to isolate whether this pipeline loads.
    tasks = sys.modules.get("tasks")
    if tasks is not None and getattr(tasks, "pipes", None):
        logger.info("Evicting %d resident pipeline(s) before loading the "
                    "editor: %s", len(tasks.pipes), sorted(tasks.pipes))
        tasks.pipes.clear()

    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        logger.info("VRAM after eviction: %.1f / %.1f GiB free",
                    free / 1024 ** 3, total / 1024 ** 3)
        need = _parse_gib(os.environ.get("QWEN_GPU_BUDGET", "10.5GiB"))
        if free < need:
            raise RuntimeError(
                f"Only {free / 1024 ** 3:.1f} GiB VRAM free, need about "
                f"{need / 1024 ** 3:.1f} GiB for {GGUF_FILE}. Something else "
                f"holds the card - llm-server keeps a chat model resident until "
                f"it has been idle for --sleep-idle-seconds. Loading anyway "
                f"fills the card mid-placement and poisons the CUDA context for "
                f"every later task. Use a smaller quant via QWEN_EDIT_GGUF_FILE "
                f"(Q2_K is 7.47 GB) or lower QWEN_GPU_BUDGET if you know better."
            )

    # Host RAM, which on this machine is tighter than VRAM and fails far less
    # legibly.
    #
    # enable_model_cpu_offload keeps every component that is not currently on
    # the GPU in system RAM: the 9.92 GB transformer plus the ~5 GB NF4 text
    # encoder is ~15 GB of residency, against a WSL cap of 11 GB
    # (`~/.wslconfig`, memory=11GB). There is 16 GB of swap behind that, so the
    # usual outcome is not a clean error - it is minutes of thrashing, or the
    # kernel OOM-killing the worker with no Python traceback at all, which
    # reads like the container crashing for no reason.
    #
    # Warn rather than refuse: swap makes it slow, not impossible, and on a
    # machine with a larger cap this is a non-issue. Raising memory= in
    # ~/.wslconfig needs `wsl --shutdown`, which stops every container.
    ram_free = _host_ram_available()
    ram_want = _parse_gib(os.environ.get("QWEN_HOST_RAM_WANTED", "14GiB"))
    if 0 <= ram_free < ram_want:
        logger.warning(
            "Only %.1f GiB host RAM available, and model offload wants about "
            "%.1f GiB. This will swap. If the worker dies with no traceback "
            "that is the OOM killer, not a bug in this module - raise "
            "memory= in ~/.wslconfig (needs `wsl --shutdown`) or use a smaller "
            "quant via QWEN_EDIT_GGUF_FILE.",
            ram_free / 1024 ** 3, ram_want / 1024 ** 3)

    logger.info("Loading Qwen-Image-Edit transformer from GGUF: %s", GGUF_FILE)
    # `config` and `subfolder` are REQUIRED for a diffusers-format GGUF. Without
    # them from_single_file cannot tell what architecture the tensors belong to
    # and raises something that reads like a corrupt file.
    transformer = QwenImageTransformer2DModel.from_single_file(
        _gguf_url(),
        quantization_config=GGUFQuantizationConfig(compute_dtype=DTYPE),
        config=CONFIG_REPO,
        subfolder="transformer",
        torch_dtype=DTYPE,
        cache_dir=cache_dir,
        token=token,
    )

    logger.info("Loading the rest of the pipeline from %s", REPO)
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        REPO,
        transformer=transformer,
        torch_dtype=DTYPE,
        cache_dir=cache_dir,
        token=token,
    )

    adapters, weights = [], []
    if with_angles:
        logger.info("Fusing the multiple-angles LoRA")
        pipe.load_lora_weights(ANGLES_LORA, weight_name=ANGLES_WEIGHT,
                               adapter_name="angles")
        adapters.append("angles")
        weights.append(1.0)
    if with_lightning:
        logger.info("Fusing the Lightning %d-step LoRA at %.2f",
                    LIGHTNING_STEPS, LIGHTNING_SCALE)
        pipe.load_lora_weights(LIGHTNING_LORA, weight_name=LIGHTNING_WEIGHT,
                               adapter_name="lightning")
        adapters.append("lightning")
        weights.append(LIGHTNING_SCALE)
    if adapters:
        # set_adapters, not fuse_lora. Fusing folds the delta into the base
        # weights, which is fine for one LoRA and wrong for two at different
        # strengths - and it cannot be undone without reloading 10 GB.
        pipe.set_adapters(adapters, adapter_weights=weights)

    # sequential offload moves weights a MODULE at a time instead of a
    # component at a time, so peak host residency is a fraction of the model
    # rather than all of it. It is markedly slower per step and it is the only
    # thing that fits both LoRAs on a 12GB-RAM box - measured 2026-08-23, where
    # model_cpu_offload got OOM-killed part-way through fusing the second LoRA,
    # with exit code 1 and no traceback.
    if sequential:
        logger.info("Using sequential CPU offload (low RAM, slower)")
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.enable_model_cpu_offload()
    _pipe = pipe
    return pipe


def unload_pipeline():
    """Drop the pipeline and give the card back."""
    global _pipe
    if _pipe is None:
        return
    _pipe = None
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --- generating ---------------------------------------------------------

def edit(image,
         prompt: str,
         seed: int = 0,
         steps: int | None = None,
         true_cfg_scale: float = 1.0,
         size: int = 512,
         pipe=None):
    """Run one edit. `image` is a PIL image; returns a PIL image.

    `true_cfg_scale` stays at 1.0 with the Lightning LoRA loaded - the same trap
    ADR 0002 records for SDXL-Turbo. A step-distilled model at cfg > 1 does not
    error, it produces over-guided, washed-out output that looks like a prompt
    problem.
    """
    pipe = pipe or load_pipeline()
    steps = steps if steps is not None else LIGHTNING_STEPS

    return pipe(
        image=image.convert("RGB").resize((size, size)),
        prompt=prompt,
        num_inference_steps=steps,
        true_cfg_scale=true_cfg_scale,
        generator=torch.Generator(device="cpu").manual_seed(seed),
    ).images[0]


def _free():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# Resolution the image is fed to the TEXT ENCODER at, independent of render size.
#
# The encoder is a VL model, so the image becomes vision tokens and dominates the
# sequence length. bitsandbytes warns
#     inner dimension (3420) is not aligned for fast kernel with blocksize=64,
#     falling back to slower implementation
# and that fallback dequantises 4-bit weights to bf16 to do a plain matmul -
# throwing away the NF4 saving and allocating over a gigabyte at a time.
# Measured 2026-08-23: at encode size 512 the stage sat at 8.8 GiB with ~2 GiB
# free, so adding even four words of prompt tipped it into OOM.
#
# Encoding smaller shortens the sequence and buys that headroom back. It costs
# little: these tokens only CONDITION the text embedding. Stage 2 still receives
# the image at full render resolution, and that is what the edit is applied to.
ENCODE_SIZE = int(os.environ.get("QWEN_ENCODE_SIZE", "384"))


def encode_only(image, prompts: list[str], size: int = ENCODE_SIZE,
                cache_dir: str = "/models") -> dict:
    """Stage 1: load ONLY the text encoder, embed every prompt, unload it.

    Returns {prompt: (prompt_embeds, prompt_embeds_mask)} with tensors parked on
    the CPU.

    `transformer=None` and `vae=None` keep from_pretrained from instantiating
    the 9.92 GB transformer, which is the entire point: this process must never
    hold the text encoder and the transformer at the same time. On a 12 GB VM
    holding both is not slow, it is fatal - measured 2026-08-23, the whole WSL
    VM went down during LoRA fusion, taking dockerd and every container with it,
    with no traceback anywhere.

    All the prompts share one image on purpose - see the module docstring on why
    embeddings are per (prompt, image) pair.
    """
    from diffusers import QwenImageEditPlusPipeline

    logger.info("Stage 1/2: loading text encoder only, to embed %d prompt(s)",
                len(prompts))
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        REPO, transformer=None, vae=None, dtype=DTYPE,
        cache_dir=cache_dir, token=os.environ.get("HF_TOKEN") or None,
    )
    pipe.to(DEVICE_STR)

    # Resize BEFORE encoding, to the same size stage 2 will render at.
    #
    # The text encoder is a VL model: the image becomes vision tokens, and their
    # count scales with resolution. Feeding a full-size core here inflates the
    # sequence, and bitsandbytes then reports
    #     inner dimension (N) is not aligned for fast kernel with blocksize=64,
    #     falling back to slower implementation
    # That fallback DEQUANTISES each 4-bit weight matrix to bf16 to do an
    # ordinary matmul, which throws away the entire memory saving of NF4 and
    # allocates a full-precision copy per layer. Measured 2026-08-23: the first
    # prompt encoded, the second died with "CUDA driver error: device not
    # ready" - which is bitsandbytes' way of saying out of VRAM, not a driver
    # fault. See the same note in tasks.get_edit_pipeline.
    src = image.convert("RGB").resize((size, size))
    out = {}
    for p in prompts:
        # no_grad is NOT optional here, and its absence does not look like a
        # memory bug - it looks like the text encoder being mysteriously huge.
        #
        # `pipe.__call__` carries @torch.no_grad(); `encode_prompt` called
        # directly does not. Without it every dequantised bf16 weight the
        # bitsandbytes fallback materialises is kept alive for a backward pass
        # that never comes. Measured 2026-08-23: a 5 GB NF4 encoder sat at
        # 8.77 GiB and OOM'd on a further 120 MiB.
        with torch.no_grad():
            embeds, mask = pipe.encode_prompt(prompt=[p], image=[src],
                                              device=torch.device(DEVICE_STR))
        # mask is legitimately None. encode_prompt ends with
        #     if prompt_embeds_mask.all(): prompt_embeds_mask = None
        # so a single unpadded prompt - which is every prompt here - returns no
        # mask at all. Calling .detach() on it raises an AttributeError that
        # reads as if the EMBEDDINGS failed, because both are on one line.
        out[p] = (embeds.detach().cpu(),
                  mask.detach().cpu() if mask is not None else None)
        # Embeddings go to the CPU immediately and the cache is dropped between
        # prompts. The dequantisation fallback leaves large transient buffers
        # behind, and without this the SECOND prompt is the one that dies.
        del embeds, mask
        _free()
        logger.info("  embedded: %s", p)

    del pipe
    _free()
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        logger.info("Text encoder unloaded. VRAM %.1f/%.1f GiB free",
                    free / 1024 ** 3, total / 1024 ** 3)
    return out


def denoise_only(image, embeds: dict, seed: int = 0, steps: int | None = None,
                 size: int = 512, with_angles: bool = True,
                 with_lightning: bool = True, sequential: bool = False,
                 angles_scale: float = 1.0,
                 cache_dir: str = "/models") -> dict:
    """Stage 2: load the transformer (no text encoder) and render every prompt.

    The transformer stays resident across all of them - reloading 9.92 GB per
    cell is the difference between a sheet taking under an hour and taking all
    night.
    """
    from diffusers import (GGUFQuantizationConfig, QwenImageEditPlusPipeline,
                           QwenImageTransformer2DModel)

    token = os.environ.get("HF_TOKEN") or None
    steps = steps if steps is not None else LIGHTNING_STEPS

    logger.info("Stage 2/2: loading transformer from GGUF: %s", GGUF_FILE)
    transformer = QwenImageTransformer2DModel.from_single_file(
        _gguf_url(),
        quantization_config=GGUFQuantizationConfig(compute_dtype=DTYPE),
        config=CONFIG_REPO, subfolder="transformer", dtype=DTYPE,
        cache_dir=cache_dir, token=token,
    )
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        REPO, transformer=transformer, text_encoder=None, dtype=DTYPE,
        cache_dir=cache_dir, token=token,
    )

    adapters, weights = [], []
    if with_angles:
        pipe.load_lora_weights(ANGLES_LORA, weight_name=ANGLES_WEIGHT,
                               adapter_name="angles")
        # angles_scale exists because this LoRA pins POSE as well as framing.
        # At 1.0 it is what you want for a turnaround - the body should not move
        # between directions. For ACTION frames it is the opposition: measured
        # 2026-08-23, camera prompt + pose instruction at scale 1.0 held the
        # framing perfectly and flattened the walk cycle to four near-identical
        # standing poses, while dropping the camera prompt freed the pose and
        # destroyed the framing. Lowering the weight is the dial between them.
        adapters.append("angles"); weights.append(angles_scale)
    if with_lightning:
        pipe.load_lora_weights(LIGHTNING_LORA, weight_name=LIGHTNING_WEIGHT,
                               adapter_name="lightning")
        adapters.append("lightning"); weights.append(LIGHTNING_SCALE)
    if adapters:
        pipe.set_adapters(adapters, adapter_weights=weights)

    if sequential:
        # Refused, not attempted. accelerate's sequential hook moves each
        # parameter to the "meta" device, and a GGUFParameter loses its
        # quant_type on the way, so diffusers dies with a bare `KeyError: None`
        # from GGML_QUANT_SIZES[quant_type] - which names neither offload nor
        # GGUF and sends you looking in the wrong place entirely.
        raise RuntimeError(
            "enable_sequential_cpu_offload is incompatible with a GGUF "
            "transformer (KeyError: None in diffusers/quantizers/gguf). Use a "
            "smaller quant via QWEN_EDIT_GGUF_FILE instead - Q2_K is 7.47 GB "
            "against Q3_K_M's 9.92 GB."
        )
    # Resident on the GPU, NOT offloaded - which is backwards from the usual
    # advice, and right on this machine.
    #
    # enable_model_cpu_offload parks idle components in system RAM. Here that is
    # the scarcer resource: 11.7 GiB of free VRAM against ~9 GiB of available
    # host RAM. Offload therefore trades the plentiful resource for the scarce
    # one, and the bill comes at the END of the forward pass, when accelerate
    # moves the 7.1 GB transformer back to RAM - measured 2026-08-23, denoising
    # finished in 64s and the container then died with "unexpected EOF", the
    # OOM killer, before a single line of the decode ran.
    #
    # Q2_K is 7.1 GB, so it sits on the card with ~4.6 GiB left for activations
    # and the VAE at 384px, and host RAM is never asked for anything.
    # Q3_K_M (9.92 GB) does NOT fit this way; that is what QWEN_EDIT_GGUF_FILE
    # is for.
    #
    # QWEN_GROUP_OFFLOAD is the way past that, and it goes through `_place`
    # here for the same reason it does in denoise_cells: a quant selected with
    # QWEN_EDIT_GGUF_FILE has to be loadable on BOTH paths, or /api/edit OOMs
    # on a file the sheet conveyor renders happily.
    if os.environ.get("QWEN_OFFLOAD", "0").lower() in ("1", "true", "yes"):
        logger.info("Using model CPU offload (needs ~10 GiB free host RAM)")
        pipe.enable_model_cpu_offload()
    else:
        # GGUF_FILE, not a per-job quant: this is the /api/edit path, where the
        # quant is chosen with QWEN_EDIT_GGUF_FILE. Same ceiling applies - a
        # Q6_K pointed at from the env OOMs here for the identical reason.
        _place(pipe, transformer, _offload_needed(GGUF_FILE))

    # The VAE decodes in tiles, so its peak is set by tile size rather than by
    # image size. Cheap insurance on a card this full.
    try:
        pipe.vae.enable_tiling()
        pipe.vae.enable_slicing()
    except AttributeError:
        pass

    src = image.convert("RGB").resize((size, size))

    # Pass 2a: denoise everything to LATENTS, holding no VAE work at all.
    #
    # output_type="latent" is the important part. Left to itself the pipeline
    # decodes each image immediately, which means the 7.1 GB transformer has to
    # be evicted from VRAM to system RAM so the VAE can take its place - and on
    # a box whose RAM is already full of that same transformer, that eviction is
    # a swap storm. Measured 2026-08-23: denoising finished in 50s and the
    # process then hung in VAE decode until WSL stopped responding to the
    # Windows side entirely. Decode once, at the end, after the transformer is
    # gone.
    latents = {}
    for prompt, (pe, mask) in embeds.items():
        latents[prompt] = pipe(
            image=src,
            # height/width are passed EXPLICITLY. Without them Qwen-Image-Edit
            # picks its own target from the input via an internal ~1-megapixel
            # heuristic, so a 384px input was being rendered at 1024px: 4x the
            # latent tokens, 4x the step time, and a latent that no longer
            # matches the size this code thought it asked for. That mismatch
            # surfaced as a shape error in _unpack_latents, which reads like a
            # bug in the unpacking rather than a silent upscale upstream.
            height=size,
            width=size,
            prompt_embeds=pe.to(DEVICE_STR),
            prompt_embeds_mask=(mask.to(DEVICE_STR)
                                if mask is not None else None),
            num_inference_steps=steps,
            true_cfg_scale=1.0,
            generator=torch.Generator(device="cpu").manual_seed(seed),
            output_type="latent",
        ).images
        logger.info("  denoised: %s", prompt)

    # Pass 2b: drop the transformer, THEN decode.
    #
    # Grab the pipeline's OWN scale factor and image processor before deleting
    # it - deriving them by hand from the VAE config is how the shape error
    # above happened.
    vae = pipe.vae
    vae_scale_factor = pipe.vae_scale_factor
    processor = pipe.image_processor
    height = width = size
    pipe.transformer = None
    del pipe, transformer
    _free()
    logger.info("Transformer released; decoding %d latent(s)", len(latents))

    vae.to(DEVICE_STR)
    out = {}
    for prompt, lat in latents.items():
        out[prompt] = _decode_latent(vae, lat, height, width,
                                     vae_scale_factor, processor)
        logger.info("  decoded: %s", prompt)

    vae.to("cpu")
    _free()
    return out


def _decode_latent(vae, latents, height: int, width: int,
                   vae_scale_factor: int, processor):
    """Unpack Qwen-Image latents and VAE-decode one image.

    `vae_scale_factor` and `processor` are the PIPELINE's own, passed in rather
    than re-derived here. Deriving them from the VAE config produced a factor
    twice too large and a `RuntimeError: shape ... is invalid for input of size
    262144` out of _unpack_latents - an error that points at the unpacking and
    says nothing about the wrong constant feeding it.
    """
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
        QwenImageEditPlusPipeline as _P)

    lat = latents.to(DEVICE_STR, dtype=vae.dtype)

    # Qwen-Image packs latents 2x2 into the channel dim; the pipeline's own
    # helper is the only thing that undoes it correctly.
    if lat.ndim == 3:
        lat = _P._unpack_latents(lat, height, width, vae_scale_factor)

    # The VAE is 3D (it also does video), so the statistics are 5D and the
    # decoded result carries a leading frame axis to drop.
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(
        lat.device, lat.dtype)
    std = 1.0 / torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(
        lat.device, lat.dtype)
    lat = lat / std + mean

    with torch.no_grad():
        image = vae.decode(lat, return_dict=False)[0][:, :, 0]
    return processor.postprocess(image, output_type="pil")[0]


import contextlib  # noqa: E402 - kept beside its only user


@contextlib.contextmanager
def reference_area(ref_size: int | None):
    """VAE-encode references at ref_size**2 px instead of diffusers' 1024**2.

    `QwenImageEditPlusPipeline` resizes every reference to the module
    constant VAE_IMAGE_SIZE (1024*1024) whatever the output size, so at the
    conveyor's 512 px output the reference is ~80% of the tokens per step.
    768 measured 1.38x faster and cleaner (engines.REF_SIZES). None leaves
    the constant alone, which is what every caller that does not pass a size
    gets - so this changes nothing unless asked.

    Process-local and restored on exit; every conveyor stage is its own
    process, so it cannot leak into another job. Raises if a diffusers
    upgrade renames the constant, rather than silently rendering at 1024
    while the atlas echoes something else.
    """
    if not ref_size:
        yield
        return
    import diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus as plus
    if not hasattr(plus, "VAE_IMAGE_SIZE"):
        raise RuntimeError(
            "diffusers no longer exposes pipeline_qwenimage_edit_plus."
            "VAE_IMAGE_SIZE; ref_size cannot be applied. Re-check "
            "qwen_edit.reference_area against the installed diffusers.")
    old = plus.VAE_IMAGE_SIZE
    plus.VAE_IMAGE_SIZE = int(ref_size) ** 2
    try:
        yield
    finally:
        plus.VAE_IMAGE_SIZE = old


def _as_sources(image, size: int) -> list:
    """A cell's conditioning image(s) as the list the pipeline wants.

    Qwen-Image-Edit-2511 takes SEVERAL reference images, which is how a cell
    can be conditioned on its direction view AND on the previous frame of its
    row at once. One image stays one image, so every existing caller is
    unaffected.

    Each extra image is extra vision tokens in the text encoder's sequence,
    and that sequence is what this module's OOM history is about - see
    `encode_only` on the bitsandbytes dequantisation fallback. Measure before
    adding a third.
    """
    imgs = image if isinstance(image, (list, tuple)) else [image]
    return [im.convert("RGB").resize((size, size)) for im in imgs]


# Stream the transformer in blocks from host RAM instead of keeping it
# resident. OFF by default; the quant that is resident today does not need it.
#
# This is what makes a quant larger than Q2_K reachable on a 12 GB card.
# Measured 2026-10-23 (scripts/probe-gguf-offload.py), Q2_K, 512px, 4 steps:
#
#   resident          peak 9408 MB, 2662 MB free, 30.1 s/cell
#   group blocks=4    peak 2028 MB, 10939 MB free, 47.1 s/cell
#
# So it trades 1.57x the denoise time for ~7.4 GB of VRAM - which is the
# whole budget a Q5/Q6 quant needs. The Lightning LoRA's 4 steps are what
# keep that affordable: the offloaded weights cross the bus four times per
# image, not fifty.
#
# NOT `enable_sequential_cpu_offload`, which this module refuses elsewhere for
# a real reason (accelerate's hook moves parameters to the meta device and a
# GGUFParameter loses its quant_type). Group offload moves parameters too and
# does NOT hit that wall - measured, valid latents at every block size. Do not
# "simplify" this back to the sequential call.
#
# `blocks` is a SPEED dial, not a memory dial: peak VRAM measured identical at
# 2, 4 and 8, because the resident set is activations + VAE + LoRAs rather
# than held blocks. It saturates at 4; 2 is 50% slower for nothing.
GROUP_OFFLOAD = os.environ.get("QWEN_GROUP_OFFLOAD", "0").strip().lower() in (
    "1", "true", "yes")
GROUP_OFFLOAD_BLOCKS = int(os.environ.get("QWEN_GROUP_OFFLOAD_BLOCKS", "4"))

# THE LARGEST TRANSFORMER THAT FITS RESIDENT ON THIS CARD, IN FILE BYTES.
#
# A QUANT THAT NEEDS OFFLOAD MUST NOT DEPEND ON AN ENV VAR BEING SET. That was
# the bug: `quant` became a per-job field so a caller could ask for Q6_K, while
# the flag Q6_K requires stayed a module constant read from the worker's
# environment - which nothing on the job path sets. All three q6_k sheet jobs
# on 2026-11-03 died ~3 min into turnaround-denoise with "CUDA driver error:
# device not ready / Failed to create GPU mapping" inside
# diffusers/quantizers/gguf, on a card that read 11,786 MiB free when quiet.
# `engines.QUANTS["q6_k"]` even DECLARED `needs_offload: True` - nothing read
# it. The placement decision has to be derived from the file, in one place, or
# it is a decision four call sites can forget.
#
# The ceiling is read off what has actually been run here, not computed:
#   Q2_K    7.33 GB  resident, fine (the box default)
#   Q3_K_S  9.22 GB  resident, fine - measured 806 MiB headroom over a sheet
#   Q3_K_M  9.69 GB  OOMs mid-denoise, ~24 MiB short
#   Q6_K   16.85 GB  cannot load resident at all
# So the boundary sits between 9.22 and 9.69 GB and the default splits them.
# Note this makes Q3_K_M loadable for the first time - it was never "a broken
# quant", it was 24 MiB over a line nothing was checking.
RESIDENT_CEILING_BYTES = int(os.environ.get(
    "QWEN_RESIDENT_CEILING_BYTES", "9400000000"))


def _offload_needed(name: str | None) -> bool:
    """Is this weight file too big to sit resident on the card?

    Answered from the file on disk, because that is the one fact that is true
    whoever chose the quant - a job field, an env var or the module default.

    UNKNOWABLE MEANS NO. A bare name is a Hub reference resolved inside the
    cache and is not stat-able here; returning False keeps the historical
    behaviour for it, and the only quants that need offload are the big ones
    opted into by absolute path, which do exist on disk. Guessing True instead
    would silently make the default path 1.57x slower for nothing.
    """
    want = name or GGUF_FILE
    if not want or not os.path.isabs(want):
        return False
    try:
        size = os.path.getsize(want)
    except OSError:
        return False
    if size > RESIDENT_CEILING_BYTES:
        logger.info("%s is %.2f GiB, over the %.2f GiB resident ceiling - "
                    "placing it with group offload",
                    os.path.basename(want), size / 1024 ** 3,
                    RESIDENT_CEILING_BYTES / 1024 ** 3)
        return True
    return False


def _place(pipe, transformer, offload: bool | None = None) -> None:
    """Put the pipeline where it runs: resident, or streaming from host RAM.

    The offload is applied to the TRANSFORMER and the VAE is placed
    separately, because `pipe.to(cuda)` after a group-offload hook would drag
    the whole transformer back onto the card and undo it.

    `offload` is a ONE-WAY override, like `LIGHTNING_ENABLED`: a quant that
    cannot fit forces streaming on, and QWEN_GROUP_OFFLOAD can still turn it
    on globally for an experiment, but neither can turn it OFF for a file that
    does not fit. The alternative is a 3-minute load ending in a driver error,
    which is strictly worse than being slow.
    """
    if GROUP_OFFLOAD or offload:
        logger.info("Group offload: streaming the transformer in blocks of "
                    "%d from host RAM", GROUP_OFFLOAD_BLOCKS)
        transformer.enable_group_offload(
            onload_device=torch.device(DEVICE_STR),
            offload_device=torch.device("cpu"),
            offload_type="block_level",
            num_blocks_per_group=GROUP_OFFLOAD_BLOCKS,
        )
        # Everything that is NOT the transformer still needs a home. The VAE
        # is small and is used after the transformer is released anyway.
        pipe.vae.to(DEVICE_STR)
    else:
        logger.info("Placing the pipeline on %s (no CPU offload)", DEVICE_STR)
        pipe.to(DEVICE_STR)
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        logger.info("VRAM after placement: %.1f/%.1f GiB free",
                    free / 1024 ** 3, total / 1024 ** 3)


# THE NEGATIVE PROMPT, AND THE GUIDANCE THAT MAKES IT MEAN ANYTHING.
#
# Both default to OFF, so the production path is byte-identical until someone
# turns them on. They are a PAIR and must move together: a negative prompt at
# QWEN_CFG=1.0 does nothing at all (no classifier-free guidance to subtract
# with), and CFG above 1.0 without Lightning disabled fights the distillation
# the LoRA trained for.
#
# Turning this on means: QWEN_LIGHTNING=0, QWEN_CFG=~2.5-4, QWEN_STEPS=~8-20,
# QWEN_NEGATIVE="...". Expect it to cost roughly steps/4 times the wall clock
# of the 4-step default, plus a second text encode per cell.
NEGATIVE_PROMPT = os.environ.get("QWEN_NEGATIVE", "").strip()
CFG_SCALE = float(os.environ.get("QWEN_CFG", "1.0"))

# A ONE-WAY override: this can only switch Lightning OFF, never on where a
# caller passed with_lightning=False. The asymmetry is deliberate - callers
# that disable it have a reason (denoise_only's probes), and an env var should
# not be able to re-enable it behind their back.
LIGHTNING_ENABLED = os.environ.get("QWEN_LIGHTNING", "1").strip().lower() \
    not in ("0", "false", "no")


def effective_cfg(want: float | None, has_negative: bool | None = None) -> float:
    """The guidance that will ACTUALLY be applied, which is not what was asked.

    `true_cfg_scale` above 1.0 makes the pipeline run a second, negative pass
    per step - and with no negative embedding there is nothing to put in it, so
    guidance above 1.0 is not merely useless, it has nothing to subtract. The
    renderer therefore clamps to 1.0, and this is that rule, named once.

    IT EXISTS BECAUSE THE CLAMP WAS INVISIBLE. `cfg` is a per-job field, so a
    caller could ask for CFG 4 - and with QWEN_NEGATIVE unset (the default)
    every such job rendered at 1.0 while the atlas echoed 4.0. Verified on two
    real jobs: 8 cells encoded, 0 negative embeddings. A sheet that reports
    settings it did not use is worse than one that reports a disappointing
    number, because the next person A/Bs against a difference that never
    existed.

    `has_negative` is the per-cell truth where the caller has it (an embeds
    file written before negatives existed has none, whatever the env says);
    None falls back to the configured prompt.
    """
    if want is None:
        want = CFG_SCALE
    if has_negative is None:
        has_negative = bool(NEGATIVE_PROMPT)
    return want if (has_negative and want > 1.0) else 1.0


def _neg_key(key: str) -> str:
    """Where a cell's negative embedding is stored in the embeds dict.

    A suffix on the same dict rather than a parallel structure, so the file
    `encode_cells` writes and `denoise_cells` loads stays one object and an
    older embeds file simply has no negative entries - which is exactly the
    behaviour wanted when the feature is off.
    """
    return f"{key}\x00neg"


def encode_cells(cells: list, size: int = ENCODE_SIZE,
                 cache_dir: str = "/models") -> dict:
    """Embed a whole sheet's worth of (image, prompt) pairs in ONE encoder load.

    `cells` is a list of dicts with at least `key`, `image` and `prompt`.
    Returns {key: (prompt_embeds, prompt_embeds_mask)} parked on the CPU.

    This exists because a sheet's cells do not share one source image - each
    direction is its own - and `encode_prompt` takes the image as well as the
    prompt. Encoding per direction would mean reloading the text encoder eight
    times, then the 7.1 GB transformer eight times after it. Load each exactly
    once instead: ~90 s of model loading for the whole character rather than
    ~12 minutes.
    """
    from diffusers import QwenImageEditPlusPipeline

    logger.info("Encode pass: %d cell(s), one text-encoder load", len(cells))
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        REPO, transformer=None, vae=None, dtype=DTYPE,
        cache_dir=cache_dir, token=os.environ.get("HF_TOKEN") or None,
    )
    pipe.to(DEVICE_STR)

    out = {}
    # Cache by (id of image, prompt): a sheet repeats the same prompt across
    # directions and the same image across a direction's frames, but the PAIR
    # is what an embedding belongs to.
    for i, c in enumerate(cells):
        src = _as_sources(c["image"], size)
        with torch.no_grad():
            embeds, mask = pipe.encode_prompt(
                prompt=[c["prompt"]], image=src,
                device=torch.device(DEVICE_STR))
        out[c["key"]] = (embeds.detach().cpu(),
                         mask.detach().cpu() if mask is not None else None)
        del embeds, mask
        # The NEGATIVE embedding for the same (image, size) pair, when a
        # negative prompt is in play. Encoded here because `encode_prompt`
        # takes the image as well as the text, so a negative embedding belongs
        # to its direction exactly as the positive one does - and because this
        # is the only place the text encoder is loaded. Skipped entirely when
        # there is no negative prompt, so the default path is unchanged.
        #
        # WHY THIS EXISTS AT ALL: the 4-step Lightning LoRA forces
        # true_cfg_scale=1.0, and at CFG 1.0 there is no classifier-free
        # guidance, so this conveyor has never been able to use a negative
        # prompt - every "no extra limbs" instruction landed in the POSITIVE
        # conditioning, which is the documented "no frame, no border" trap.
        if NEGATIVE_PROMPT:
            with torch.no_grad():
                nembeds, nmask = pipe.encode_prompt(
                    prompt=[NEGATIVE_PROMPT], image=src,
                    device=torch.device(DEVICE_STR))
            out[_neg_key(c["key"])] = (
                nembeds.detach().cpu(),
                nmask.detach().cpu() if nmask is not None else None)
            del nembeds, nmask
        _free()
        if (i + 1) % 10 == 0 or i + 1 == len(cells):
            logger.info("  encoded %d/%d", i + 1, len(cells))

    del pipe
    _free()
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        logger.info("Text encoder unloaded. VRAM %.1f/%.1f GiB free",
                    free / 1024 ** 3, total / 1024 ** 3)
    return out


def denoise_cells(cells: list, embeds: dict, seed: int = 0,
                  steps: int | None = None, size: int = 512,
                  with_angles: bool = True, with_lightning: bool = True,
                  angles_scale: float = 1.0, cache_dir: str = "/models",
                  cfg_scale: float | None = None,
                  gguf_file: str | None = None,
                  ref_size: int | None = None,
                  extra_loras: list | None = None) -> dict:
    """Render every cell with ONE transformer load. Returns {key: PIL image}.

    `extra_loras` is [{repo, weight, name, scale}] loaded beside the angles
    and Lightning adapters - how engine=anypose (pose_engines) adds its pair.
    None, the default, loads nothing extra, so every other caller is
    unchanged.

    `ref_size` is the reference resolution (see `reference_area`); None keeps
    diffusers' 1024. build-sheet passes the size recorded in config.json.

    `cfg_scale` overrides the module default so a single JOB can pick its own
    guidance, which is what lets a caller compare 4-step/CFG-1 against
    6-step/CFG-4 without an operator editing env vars and restarting
    containers. None keeps the env-configured value, so nothing changes for
    callers that do not pass it.
    """
    from diffusers import (GGUFQuantizationConfig, QwenImageEditPlusPipeline,
                           QwenImageTransformer2DModel)

    token = os.environ.get("HF_TOKEN") or None
    steps = steps if steps is not None else LIGHTNING_STEPS

    # A per-JOB quant, so a caller can A/B precisions without an operator
    # editing QWEN_EDIT_GGUF_FILE and recreating containers. `_gguf_url`
    # already treats an absolute path as local and a bare name as a Hub
    # reference, so both forms work here exactly as they do from the env.
    want_gguf = gguf_file or GGUF_FILE
    logger.info("Denoise pass: %d cell(s), loading %s", len(cells), want_gguf)
    transformer = QwenImageTransformer2DModel.from_single_file(
        _gguf_url(want_gguf),
        quantization_config=GGUFQuantizationConfig(compute_dtype=DTYPE),
        config=CONFIG_REPO, subfolder="transformer", dtype=DTYPE,
        cache_dir=cache_dir, token=token,
    )
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        REPO, transformer=transformer, text_encoder=None, dtype=DTYPE,
        cache_dir=cache_dir, token=token,
    )

    adapters, weights = [], []
    if with_angles:
        pipe.load_lora_weights(ANGLES_LORA, weight_name=ANGLES_WEIGHT,
                               adapter_name="angles")
        adapters.append("angles"); weights.append(angles_scale)
    for lo in extra_loras or ():
        pipe.load_lora_weights(lo["repo"], weight_name=lo["weight"],
                               adapter_name=lo["name"], cache_dir=cache_dir)
        adapters.append(lo["name"]); weights.append(lo["scale"])
        logger.info("extra LoRA %s/%s at %.2f", lo["repo"], lo["weight"],
                    lo["scale"])
    # `and LIGHTNING_ENABLED` is the one-way env override: it can switch
    # Lightning off for an experiment, never on where the caller said no.
    use_lightning = with_lightning and LIGHTNING_ENABLED
    if use_lightning:
        pipe.load_lora_weights(LIGHTNING_LORA, weight_name=LIGHTNING_WEIGHT,
                               adapter_name="lightning")
        adapters.append("lightning"); weights.append(LIGHTNING_SCALE)
    elif with_lightning:
        # Say it out loud: without the distillation, the 4-step default would
        # be badly undercooked, and the step count is the caller's to raise.
        logger.warning("Lightning DISABLED by QWEN_LIGHTNING; rendering %d "
                       "step(s) at CFG %.1f%s", steps, CFG_SCALE,
                       " with a negative prompt" if NEGATIVE_PROMPT
                       else " with NO negative prompt (CFG alone)")
    if adapters:
        pipe.set_adapters(adapters, adapter_weights=weights)

    _place(pipe, transformer, _offload_needed(want_gguf))
    try:
        pipe.vae.enable_tiling()
        pipe.vae.enable_slicing()
    except AttributeError:
        pass
    # `_place` already logged the VRAM; no second reading here, or the log
    # shows two different "after placement" numbers for one placement.

    # Latents first, transformer released, then decode - same reason as
    # denoise_only: the VAE cannot share the card with a resident transformer.
    latents = {}
    for i, c in enumerate(cells):
        pe, mask = embeds[c["key"]]
        # A per-cell seed, defaulting to the pass-wide one. A redraw re-rolls
        # ONE frame, and re-rolling the whole pass would change every cell
        # that already passed - including the neighbours the redrawn frame is
        # about to be checked for continuity against.
        cell_seed = int(c.get("seed", seed))
        # One image is passed as a bare image, not as a list of one. The
        # pipeline accepts both, but every sheet ever rendered went through
        # the bare form and this is not the place to find out they differ.
        srcs = _as_sources(c["image"], size)
        # CFG and the negative embedding travel together or not at all.
        #
        # `true_cfg_scale` was hardcoded to 1.0 here, which is correct for the
        # 4-step Lightning default and is ALSO why this conveyor has never had
        # a negative prompt. Above 1.0 the pipeline runs a second, negative
        # pass per step - so the cost is roughly double per step on top of
        # whatever step count is asked for.
        #
        # A negative embedding is used only if `encode_cells` actually made
        # one. An embeds file written before this existed has no negative
        # entries, so an old work directory re-denoises exactly as before
        # rather than failing on a missing key.
        neg = embeds.get(_neg_key(c["key"]))
        want = CFG_SCALE if cfg_scale is None else cfg_scale
        cfg = effective_cfg(want, has_negative=bool(neg))
        if want > 1.0 and cfg == 1.0 and i == 0:
            logger.warning(
                "CFG %.1f was requested but there is no negative embedding, "
                "so this pass renders at CFG 1.0. Set QWEN_NEGATIVE (and see "
                "QWEN_LIGHTNING) if real guidance is wanted - asking for CFG "
                "alone changes nothing.", want)
        kw = {}
        if cfg > 1.0:
            npe, nmask = neg
            kw["negative_prompt_embeds"] = npe.to(DEVICE_STR)
            if nmask is not None:
                kw["negative_prompt_embeds_mask"] = nmask.to(DEVICE_STR)
        with reference_area(ref_size):
            latents[c["key"]] = pipe(
                image=(srcs[0] if len(srcs) == 1 else srcs),
                height=size, width=size,
                prompt_embeds=pe.to(DEVICE_STR),
                prompt_embeds_mask=(mask.to(DEVICE_STR)
                                    if mask is not None else None),
                num_inference_steps=steps,
                true_cfg_scale=cfg,
                generator=torch.Generator(device="cpu").manual_seed(cell_seed),
                output_type="latent",
                **kw,
            ).images
        logger.info("  denoised %d/%d  %s", i + 1, len(cells), c["key"])

    vae = pipe.vae
    vae_scale_factor = pipe.vae_scale_factor
    processor = pipe.image_processor
    pipe.transformer = None
    del pipe, transformer
    _free()
    logger.info("Transformer released; decoding %d latent(s)", len(latents))

    vae.to(DEVICE_STR)
    out = {}
    for k in list(latents):
        out[k] = _decode_latent(vae, latents.pop(k), size, size,
                                vae_scale_factor, processor)
    vae.to("cpu")

    # Drop the VAE and every latent explicitly.
    #
    # Leaving them to go out of scope is not enough when this function is called
    # TWICE in one process - once for the turnaround, once for the action pass.
    # The second call then starts against an allocator still holding the first
    # call's arena, and fails on a 72 MiB request with 2.12 GiB nominally free:
    # fragmentation, not exhaustion. Measured 2026-08-23.
    del vae, processor, latents
    _free()
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        logger.info("Denoise pass done. VRAM %.1f/%.1f GiB free",
                    free / 1024 ** 3, total / 1024 ** 3)
    return out


def action_frames(image, frame_prompts: list[str], seed: int = 0,
                  size: int = 512, steps=None, with_angles: bool = False,
                  with_lightning: bool = True, angles_scale: float = 0.5):
    """One direction image -> one frame per prompt, as a plain instruction edit.

    Tried BEFORE reaching for a pose-transfer LoRA, on the grounds that
    Qwen-Image-Edit-2511 is already an instruction-following editor and this
    costs nothing: no extra download, no extra adapters, no pose reference
    images to source.

    The alternative, `lilylilith/AnyPose`, needs TWO input images (character +
    pose reference), two more 295 MB adapters stacked on the two already loaded,
    and a long instruction - and prompt length is VRAM-bound in stage 1 here.
    Its own card also warns it "struggles with 2D art styles", which is exactly
    what a pixel-art sprite is. Escalate to it only if this fails.

    `with_angles` defaults False: the `<sks>` trigger is not used for action
    prompts, and an untriggered adapter is dead weight on the card.

    Every frame is an edit of the SAME source image, never of the previous
    frame. ADR 0005's predecessor measured chaining and rejected it: it makes
    adjacent frames more alike by letting the strip walk away from where it
    started, so the cycle no longer closes.
    """
    embeds = encode_only(image, frame_prompts, size=ENCODE_SIZE)
    return denoise_only(image, embeds, seed=seed, steps=steps, size=size,
                        with_angles=with_angles, with_lightning=with_lightning,
                        angles_scale=angles_scale)


# Azimuths rendered from a MIRRORED source rather than asked for directly.
#
# `left side` does not work - it returns the same facing as `right side`, and
# no prompt wording fixes it. The measurements are by AZIMUTH_HINTS.
#
# Mirroring an image mirrors the whole scene, so
#
#     M(render(M(C), east)) == render(C, west)
#
# exactly. The model is only ever asked for an azimuth it can actually do, and
# the character it is shown genuinely has its left and right swapped, so a
# sword is in the right hand once the result is flipped back. That is the
# difference from mirroring the finished east render, which swaps the hands.
#
# The pairing is azimuth -> -azimuth: 270 <- 90, 225 <- 135, 315 <- 45. `s`
# (0) and `n` (180) are their own mirrors and are rendered directly.
MIRRORED_AZIMUTHS = {"w": "e", "nw": "ne", "sw": "se"}


def flip(im):
    """Mirror an image left-to-right."""
    from PIL import Image as _I
    return im.transpose(_I.FLIP_LEFT_RIGHT)


_LR = {"left": "right", "right": "left"}


def swap_lr(text: str) -> str:
    """Swap the words `left` and `right`. For POSE text only, never a camera.

    A mirrored scene swaps the character's own left and right, so asking the
    mirrored view to raise "its right knee" raises what is the ORIGINAL
    character's left knee once the result is flipped back. The pose library is
    lateralised - "right knee raised high", "left foot well off the ground" -
    so the words have to be swapped to cancel that out.

    Applied to the pose clause alone. The camera clause is built from
    MIRRORED_AZIMUTHS instead, and running this over it would turn `right
    side` back into `left side` and undo the whole thing.
    """
    import re
    return re.sub(r"\b(left|right)\b", lambda m: _LR[m.group(0).lower()],
                  text, flags=re.IGNORECASE)


def turnaround_cells(image, directions=None, elevation: str = ISO_ELEVATION,
                     distance: str = ISO_DISTANCE) -> list:
    """Turnaround cells, western azimuths sourced from a mirrored image.

    Costs nothing extra. `encode_cells` and `denoise_cells` already take a
    per-cell image, so the mirrored source rides along inside the same text
    encoder load and the same transformer load - the cell count is unchanged.

    Pass the rendered views through `unmirror_views` before using them.
    """
    flipped = None
    cells = []
    for d in (directions or list(AZIMUTHS)):
        src = image
        if d in MIRRORED_AZIMUTHS:
            if flipped is None:
                flipped = flip(image)
            src = flipped
        cells.append({
            "key": d,
            "image": src,
            "prompt": angle_prompt(MIRRORED_AZIMUTHS.get(d, d),
                                   elevation, distance),
        })
    return cells


def unmirror_views(views: dict) -> dict:
    """Flip the mirror-sourced directions back. The inverse of turnaround_cells.

    Must be applied to anything turnaround_cells produced, and exactly once.
    Applying it twice is silent - the images simply face the wrong way again.
    """
    return {d: (flip(im) if d in MIRRORED_AZIMUTHS else im)
            for d, im in views.items()}


def turnaround_split(image, elevation: str = ISO_ELEVATION, seed: int = 0,
                     distance: str = ISO_DISTANCE,
                     directions=None, size: int = 512, steps=None,
                     with_lightning: bool = True, sequential: bool = False):
    """One concept image -> one image per direction, in two memory-disjoint passes.

    This is the shape the whole conveyor has to take on this hardware.

    Uses the cells API rather than encode_only/denoise_only so that it renders
    exactly what build-sheet.py renders - including the mirrored western
    azimuths, which a per-image pass cannot express.
    """
    if sequential:
        # Same refusal denoise_only gives, made before an hour of work: the
        # sequential offload hook moves parameters to the meta device and a
        # GGUFParameter loses its quant_type on the way.
        raise RuntimeError(
            "enable_sequential_cpu_offload is incompatible with a GGUF "
            "transformer. Use a smaller quant via QWEN_EDIT_GGUF_FILE instead."
        )
    cells = turnaround_cells(image, directions, elevation, distance)
    # ENCODE_SIZE, not `size`. Encoding is memory-bound on sequence length;
    # rendering is not. They are deliberately decoupled.
    embeds = encode_cells(cells, size=ENCODE_SIZE)
    views = denoise_cells(cells, embeds, seed=seed, steps=steps, size=size,
                          with_lightning=with_lightning)
    return unmirror_views(views)


def turnaround(image, elevation: str = ISO_ELEVATION, seed: int = 0,
               directions=None, size: int = 512, pipe=None) -> dict:
    """One concept image -> one image per compass direction.

    This is the function ADR 0004 built a mesh-and-rig conveyor to approximate.
    The same seed is used for every direction on purpose: the LoRA is supposed
    to be re-rendering one subject, so varying the seed only adds drift.
    """
    pipe = pipe or load_pipeline()
    out = {}
    for d in (directions or list(AZIMUTHS)):
        out[d] = edit(image, angle_prompt(d, elevation), seed=seed,
                      size=size, pipe=pipe)
        logger.info("turnaround: %s done", d)
    return out


# --- one-shot instruction edit, the subprocess behind /api/edit -----------

def _edit_one(argv):
    """`python qwen_edit.py edit-one ...` -> one edited PNG on disk.

    A SUBPROCESS rather than an import, for the reason `tasks._run_qwen_stage`
    gives for qwen_t2i.py: process exit is the only VRAM release that is
    guaranteed complete, so the worker's own CUDA context stays clean for the
    next SDXL job. It matters more here than there, because this is the task
    `/api/edit` queues on demand and the worker is --pool=solo: a poisoned
    context would take plain sprite generation down with it.

    Two memory-disjoint passes, exactly as `turnaround_split` - see the module
    docstring for why the text encoder and the transformer must never share a
    process.

    `with_angles=False` is the one substantive difference from the turnaround
    path. The camera LoRA pins POSE as well as framing (see `denoise_only`),
    which is the opposition of what an instruction edit wants: asked to remove
    a figure from a prop concept it would hold the composition it was trained
    to hold and fight the instruction.
    """
    import argparse

    from PIL import Image

    p = argparse.ArgumentParser(prog="qwen_edit.py edit-one")
    p.add_argument("--image", required=True, help="source image path")
    p.add_argument("--instruction", required=True,
                   help="what to change, e.g. 'remove the shield'")
    p.add_argument("--out", required=True, help="where to write the PNG")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=None,
                   help="default 4 with Lightning, 20 without")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--no-lightning", action="store_true",
                   help="skip the 4-step LoRA; needs ~20 steps instead")
    a = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    # 4 steps on the UNDISTILLED model is not "a bit rough", it is noise -
    # the same pairing _selftest documents.
    steps = a.steps if a.steps else (20 if a.no_lightning else LIGHTNING_STEPS)

    # Preflight, before either checkpoint is touched.
    #
    # `denoise_only` has no gate of its own - `load_pipeline` is where the
    # turnaround path checks - and the failure it guards against is the
    # expensive one: GGUF weights are placed as from_single_file walks the
    # file, so a short card fills part-way through and dies with a CUDA error
    # that reads like a driver fault. The budget is the same constant the
    # single-pass loader uses, so the two paths cannot drift apart.
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"[edit] VRAM {free / 1024 ** 3:.1f}/{total / 1024 ** 3:.1f} "
              f"GiB free", flush=True)
        need = _parse_gib(os.environ.get("QWEN_GPU_BUDGET", "10.5GiB"))
        if free < need:
            print(f"ERROR: only {free / 1024 ** 3:.1f} GiB VRAM free, need "
                  f"about {need / 1024 ** 3:.1f} GiB for {GGUF_FILE}. "
                  f"Something else holds the card. Loading anyway fills it "
                  f"mid-placement and poisons the CUDA context for every "
                  f"later task.", flush=True)
            return 2
    else:
        print("ERROR: no CUDA device; this will not finish on CPU", flush=True)
        return 2

    src = Image.open(a.image)

    # STAGE lines are the parent's only progress signal (tasks._run_qwen_edit).
    print("STAGE encode", flush=True)
    embeds = encode_only(src, [a.instruction], size=ENCODE_SIZE)

    print("STAGE denoise", flush=True)
    rendered = denoise_only(src, embeds, seed=a.seed, steps=steps,
                            size=a.size, with_angles=False,
                            with_lightning=not a.no_lightning)

    out = rendered[a.instruction]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.save(a.out)
    print(f"DONE {a.out}", flush=True)
    return 0


# --- self-test ----------------------------------------------------------

def _selftest(argv):
    """Smallest thing that proves the claim: load, and render 8 directions."""
    import argparse

    from PIL import Image

    p = argparse.ArgumentParser()
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--image", help="concept image to turn; required")
    p.add_argument("--out", default="/app/images/_turnaround.png")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--elevation", default=ISO_ELEVATION, choices=sorted(ELEVATIONS))
    p.add_argument("--distance", default=ISO_DISTANCE, choices=sorted(DISTANCES),
                   help="framing. Worth trying against ground patches: a "
                        "tighter crop can push the ground plane out of frame "
                        "while keeping the elevated (isometric) angle")
    # Both of these exist to get UNDER the host-RAM ceiling, which is what
    # actually blocks this machine - not VRAM.
    p.add_argument("--no-lightning", action="store_true",
                   help="skip the 4-step LoRA. Costs speed (needs ~20 steps "
                        "instead of 4) but drops one full adapter injection, "
                        "which is where the OOM kill landed")
    p.add_argument("--sequential", action="store_true",
                   help="sequential CPU offload: much lower peak RAM, slower")
    p.add_argument("--steps", type=int, default=None,
                   help="override step count (default 4 with Lightning)")
    p.add_argument("--single-pass", action="store_true",
                   help="hold the text encoder and transformer in one pipeline. "
                        "Needs ~14 GiB of host RAM; on a 12 GiB VM this kills "
                        "the whole WSL VM. Default is the two-pass split")
    p.add_argument("--directions", default=None,
                   help="comma-separated subset, e.g. s,e,n,w - fewer images "
                        "is a cheaper first proof than all eight")
    a = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    if not a.image:
        p.error("--image is required; point it at any core_*.png")

    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        logger.info("VRAM %.1f/%.1f GiB free", free / 1024 ** 3, total / 1024 ** 3)
    else:
        logger.warning("no CUDA - this will not fit or finish on CPU")

    src = Image.open(a.image)

    # Without the distillation LoRA the model needs its full step budget. 4
    # steps on the undistilled model is not "a bit rough", it is noise.
    steps = a.steps if a.steps else (20 if a.no_lightning else LIGHTNING_STEPS)
    order = ([d.strip() for d in a.directions.split(",")]
             if a.directions else ["s", "se", "e", "ne", "n", "nw", "w", "sw"])
    logger.info("Rendering %d direction(s) at %d steps: %s",
                len(order), steps, " ".join(order))

    if a.single_pass:
        # The naive path: one pipeline holding everything. Kept because it is
        # the right shape on a machine with enough RAM, and because comparing
        # against it is how the split gets validated.
        pipe = load_pipeline(with_lightning=not a.no_lightning,
                             sequential=a.sequential)
        views = {d: edit(src, angle_prompt(d, a.elevation, a.distance), seed=a.seed,
                         steps=steps, size=a.size, pipe=pipe)
                 for d in order}
    else:
        views = turnaround_split(src, elevation=a.elevation, distance=a.distance, seed=a.seed,
                                 directions=order, size=a.size, steps=steps,
                                 with_lightning=not a.no_lightning,
                                 sequential=a.sequential)
    sheet = Image.new("RGB", (a.size * len(order), a.size), (255, 255, 255))
    for i, d in enumerate(order):
        sheet.paste(views[d], (i * a.size, 0))
    sheet.save(a.out)
    print(f"wrote {a.out} ({sheet.width}x{sheet.height}, order: {' '.join(order)})")


if __name__ == "__main__":
    # Subcommand first, bare flags otherwise: the self-test predates the
    # one-shot edit and existing invocations pass --image/--selftest directly.
    if sys.argv[1:2] == ["edit-one"]:
        sys.exit(_edit_one(sys.argv[2:]))
    _selftest(sys.argv[1:])
