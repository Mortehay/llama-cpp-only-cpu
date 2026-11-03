"""Render one cell through ComfyUI, for engine="comfyui-hq".

WHAT THIS LANE IS FOR
---------------------
The diffusers lane runs a Q2_K transformer with the 4-step Lightning LoRA, and
that distillation forces `true_cfg_scale=1.0`. At CFG 1.0 there is no
classifier-free guidance, so the sheet conveyor HAS NO NEGATIVE PROMPT and
cannot be given one - every "no extra limbs" instruction lands in the positive
conditioning instead, which is the trap `action_prompts.json` records for
"no frame, no border". This lane drops Lightning, which buys back real step
counts, real CFG, and a negative prompt - plus a far less aggressive quant.

THE GRAPH IS VALIDATED, NOT TRUSTED
------------------------------------
Node names and input names are a moving target across ComfyUI versions, and
getting one wrong fails at render time with a message about an unknown node.
The first pin chosen for this lane, v0.3.45, had no Qwen nodes AT ALL. So
`validate_graph` checks every node class and every input name against the
server's own `/object_info` before anything is submitted, and says exactly
which name is wrong. A wrong guess costs a clear error, not a failed sheet.

IT NEVER FALLS BACK to the diffusers lane. See engines.py.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
import uuid

import engines

logger = logging.getLogger(__name__)

URL = engines.COMFY_URL
POLL_S = float(os.environ.get("COMFYUI_POLL_S", "2"))
# A single HQ cell is minutes, not seconds: no 4-step distillation and a much
# larger transformer being streamed off host RAM. This bounds one CELL, not a
# sheet.
CELL_TIMEOUT_S = float(os.environ.get("COMFYUI_CELL_TIMEOUT_S", "1800"))

# The sampler. Deliberately conservative defaults: euler/simple is what the
# Qwen-Image reference workflows use, and this lane's purpose is quality per
# cell rather than novelty in the sampler.
SAMPLER = os.environ.get("COMFYUI_HQ_SAMPLER", "euler")
SCHEDULER = os.environ.get("COMFYUI_HQ_SCHEDULER", "simple")
# `fp8_e4m3fn` would quantise the weights a SECOND time on load. The file is
# already fp8mixed, so it is loaded as-is and the compute dtype is left to
# ComfyUI, which picks bf16 on this card - the same dtype the diffusers lane
# uses, and the one Qwen-Image was trained in.
WEIGHT_DTYPE = os.environ.get("COMFYUI_HQ_WEIGHT_DTYPE", "default")
LATENT_NODE = os.environ.get("COMFYUI_HQ_LATENT_NODE", "EmptySD3LatentImage")
# Default ON: the sheet path is an EDIT of an existing character, and starting
# the sampler from noise is what made it generate scenery instead.
LATENT_FROM_SOURCE = os.environ.get(
    "COMFYUI_HQ_LATENT_FROM", "source").strip().lower() != "empty"

# AT 1.0 THE INPUT LATENT IS DISCARDED, which is why switching the latent node
# from EmptySD3LatentImage to VAEEncode changed nothing: with denoise=1.0 the
# sampler replaces whatever it was given with pure noise, so the source could
# only ever reach the model as reference CONDITIONING, never as a starting
# point - and the model duly invented scenery around the character. Proved by
# the two renders coming back byte-identical at the same seed.
#
# Below 1.0 the source latent survives in proportion, which is what makes this
# an edit of a white-background figure rather than a generation. Too low and a
# camera rotation cannot happen at all; this is the dial between those.
# BACK TO 1.0, because 0.75 bought the background by freezing the POSE.
#
# At 0.75 the source latent survives - and whatever the source had, it keeps.
# The background came back clean, and `dir_e` came back FRONTAL instead of a
# profile, with a correct camera prompt and the angles LoRA at full strength.
# something2 caught that on the first HQ sheet; the per-frame `facing` check
# did not, because it compares a cell to its own turnaround reference and that
# reference was frontal too - the same reference-relative blindness
# `figure_ratio` has with close-ups.
#
# One mechanism, two symptoms. So the background is asked for in the prompt
# (PROMPT_SUFFIX) rather than preserved by holding the latent still, and the
# sampler gets its freedom back. Measured at 1.0 with the suffix: a true side
# profile facing right, clean white background, 85.6% transparent after the
# cutout with all four corners at alpha 0.
DENOISE = float(os.environ.get("COMFYUI_HQ_DENOISE", "1.0"))

# ASKING FOR THE BACKGROUND INSTEAD OF PRESERVING IT.
#
# denoise 0.75 fixed the invented scenery by keeping the source latent - and
# kept the source POSE with it, so `dir_e` came back frontal instead of a
# profile despite a correct camera prompt and the angles LoRA at full
# strength. One mechanism, two symptoms: whatever the source had, 0.75 keeps.
#
# So the background is requested in the prompt instead. "plain white
# background" is the wording this repo has already measured as working;
# "transparent background" is on record as making the model PAINT a
# transparency checkerboard, which the cutout cannot clear. Do not reach for
# that one.
PROMPT_SUFFIX = os.environ.get("COMFYUI_HQ_PROMPT_SUFFIX",
                               ", plain white background")


class ComfyError(RuntimeError):
    """A render could not be produced. Always names what went wrong."""


def _get(path: str, timeout: float = 10):
    with urllib.request.urlopen(f"{URL}{path}", timeout=timeout) as r:
        return json.load(r)


def _post(path: str, body: dict, timeout: float = 30):
    req = urllib.request.Request(
        f"{URL}{path}", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def upload_image(path: str) -> str:
    """Put a source image where ComfyUI can load it. Returns its served name.

    Uploaded through the API rather than written into a shared directory: the
    name ComfyUI returns is the one `LoadImage` wants, and letting the server
    own that mapping removes a whole class of "the file is there but the node
    cannot see it" problems.
    """
    name = f"hq_{uuid.uuid4().hex}_{os.path.basename(path)}"
    with open(path, "rb") as f:
        payload = f.read()
    boundary = f"----comfy{uuid.uuid4().hex}"
    parts = [
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="image"; filename="{name}"\r\n'
        f"Content-Type: image/png\r\n\r\n".encode(),
        payload, b"\r\n",
        f"--{boundary}\r\n".encode(),
        b'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n',
        f"--{boundary}--\r\n".encode(),
    ]
    req = urllib.request.Request(
        f"{URL}/upload/image", data=b"".join(parts),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            out = json.load(r)
    except urllib.error.URLError as e:
        raise ComfyError(f"could not upload {path} to ComfyUI: {e}") from e
    served = out.get("name") or name
    if out.get("subfolder"):
        served = f"{out['subfolder']}/{served}"
    return served


def build_graph(image_name: str, prompt: str, *, negative: str, seed: int,
                steps: int, cfg: float, width: int, height: int,
                unet: str, text_encoder: str, vae: str,
                lora: str | None, lora_scale: float) -> dict:
    """The API-format graph for one edit render.

    Positive AND negative conditioning both go through
    TextEncodeQwenImageEditPlus with the source image attached: that node
    contributes reference latents from the image, and giving the negative
    branch a different reference would be comparing the sample against
    something the positive branch never saw.
    """
    # A .gguf needs ComfyUI-GGUF's loader; a .safetensors needs the built-in
    # one, and they take different inputs. Chosen from the EXTENSION rather
    # than a flag, so the model file is the single source of truth and the two
    # cannot be set inconsistently.
    #
    # This matters more than it looks on this card. `UNETLoader` on the
    # fp8mixed file logs "manual cast: torch.bfloat16" - it dequantises every
    # weight on the fly, because sm_86 has no FP8 tensor cores - on top of
    # streaming a 19.58 GB staged model over PCIe every step. A GGUF
    # dequantises through ComfyUI-GGUF's own kernels instead, which is the
    # path the diffusers lane's Q6_K took to reach 68.8 s/cell.
    if unet.lower().endswith(".gguf"):
        loader = {"class_type": "UnetLoaderGGUF",
                  "inputs": {"unet_name": unet}}
    else:
        loader = {"class_type": "UNETLoader",
                  "inputs": {"unet_name": unet,
                             "weight_dtype": WEIGHT_DTYPE}}
    g = {
        "unet": loader,
        "clip": {"class_type": "CLIPLoader",
                 "inputs": {"clip_name": text_encoder, "type": "qwen_image"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "src": {"class_type": "LoadImage", "inputs": {"image": image_name}},
    }
    model_src = ["unet", 0]
    if lora:
        g["lora"] = {"class_type": "LoraLoaderModelOnly",
                     "inputs": {"model": model_src, "lora_name": lora,
                                "strength_model": lora_scale}}
        model_src = ["lora", 0]

    g["pos"] = {"class_type": "TextEncodeQwenImageEditPlus",
                "inputs": {"clip": ["clip", 0],
                           "prompt": prompt + PROMPT_SUFFIX,
                           "vae": ["vae", 0], "image1": ["src", 0]}}
    g["neg"] = {"class_type": "TextEncodeQwenImageEditPlus",
                "inputs": {"clip": ["clip", 0], "prompt": negative,
                           "vae": ["vae", 0], "image1": ["src", 0]}}
    # THE SAMPLER STARTS FROM THE SOURCE IMAGE, NOT FROM NOISE.
    #
    # This began as EmptySD3LatentImage and that was the bug behind the
    # scene-with-a-horizon backgrounds: an empty latent is pure noise, with
    # the source present only as reference conditioning, so the model
    # GENERATES a picture of the character rather than EDITING the one it was
    # given - and invents an environment to put him in. The diffusers lane
    # produces clean white backgrounds from the same model, prompt, seed and
    # CFG because its pipeline prepares latents from the input image.
    #
    # VAEEncode makes this an edit. It also fixes the output size for free:
    # the latent inherits the source's dimensions rather than needing width
    # and height restated, which is one fewer place for them to disagree.
    #
    # COMFYUI_HQ_LATENT_FROM=empty restores the old behaviour for anyone
    # testing generation rather than editing; it is not the sheet path.
    if LATENT_FROM_SOURCE:
        g["latent"] = {"class_type": "VAEEncode",
                       "inputs": {"pixels": ["src", 0], "vae": ["vae", 0]}}
    else:
        g["latent"] = {"class_type": LATENT_NODE,
                       "inputs": {"width": width, "height": height,
                                  "batch_size": 1}}
    g["sampler"] = {"class_type": "KSampler",
                    "inputs": {"model": model_src,
                               "positive": ["pos", 0], "negative": ["neg", 0],
                               "latent_image": ["latent", 0],
                               "seed": int(seed), "steps": int(steps),
                               "cfg": float(cfg), "sampler_name": SAMPLER,
                               "scheduler": SCHEDULER, "denoise": DENOISE}}
    g["decode"] = {"class_type": "VAEDecode",
                   "inputs": {"samples": ["sampler", 0], "vae": ["vae", 0]}}
    g["save"] = {"class_type": "SaveImage",
                 "inputs": {"images": ["decode", 0],
                            "filename_prefix": "hq"}}
    return g


def validate_graph(graph: dict) -> None:
    """Check every class and input name against the server's own schema.

    Raises ComfyError naming the first problem. This exists because a wrong
    node name is otherwise discovered at render time, and because the node set
    genuinely moves between versions - the first ComfyUI pin chosen for this
    lane had no Qwen nodes at all.
    """
    try:
        info = _get("/object_info", timeout=30)
    except Exception as e:  # noqa: BLE001
        raise ComfyError(f"could not read /object_info from {URL}: {e}") from e

    for key, node in graph.items():
        cls = node["class_type"]
        if cls not in info:
            raise ComfyError(
                f"node '{key}' uses class {cls!r}, which this ComfyUI does not "
                f"have. Qwen edit nodes need v0.42+; check COMFY_REF.")
        spec = info[cls].get("input", {})
        known = set(spec.get("required", {})) | set(spec.get("optional", {}))
        for name in node["inputs"]:
            if name not in known:
                raise ComfyError(
                    f"node '{key}' ({cls}) has no input {name!r}; it accepts "
                    f"{sorted(known)}")


def render(image_path: str, prompt: str, *, negative: str, seed: int,
           steps: int, cfg: float, size: int = 512,
           unet: str | None = None, text_encoder: str | None = None,
           vae: str | None = None, lora: str | None = None,
           lora_scale: float | None = None, validate: bool = True) -> str:
    """Render one cell. Returns the path of the produced PNG.

    Raises ComfyError on anything that stops a render. Never returns a
    diffusers result: this lane fails loudly rather than quietly becoming the
    fast lane, because a caller cannot tell those apart from the image.
    """
    name = upload_image(image_path)
    graph = build_graph(
        name, prompt, negative=negative, seed=seed, steps=steps, cfg=cfg,
        width=size, height=size,
        unet=unet or engines.HQ_UNET,
        text_encoder=text_encoder or engines.HQ_TEXT_ENCODER,
        vae=vae or engines.HQ_VAE,
        lora=lora if lora is not None else engines.HQ_ANGLES_LORA,
        lora_scale=(engines.HQ_ANGLES_SCALE if lora_scale is None
                    else lora_scale))
    if validate:
        validate_graph(graph)

    client_id = uuid.uuid4().hex
    try:
        res = _post("/prompt", {"prompt": graph, "client_id": client_id})
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:600]
        raise ComfyError(f"ComfyUI rejected the graph (HTTP {e.code}): "
                         f"{detail}") from e
    pid = res.get("prompt_id")
    if not pid:
        raise ComfyError(f"ComfyUI accepted no prompt id: {res}")

    started = time.time()
    while True:
        waited = time.time() - started
        if waited > CELL_TIMEOUT_S:
            raise ComfyError(
                f"ComfyUI did not finish a cell within {CELL_TIMEOUT_S:.0f}s "
                f"(prompt {pid}). This bounds ONE CELL, not a sheet.")
        try:
            hist = _get(f"/history/{pid}", timeout=20)
        except Exception as e:  # noqa: BLE001 - a poll may blip, a render may not
            logger.debug("comfy: history poll failed (%s)", e)
            time.sleep(POLL_S)
            continue
        entry = hist.get(pid)
        if entry:
            status = (entry.get("status") or {})
            if status.get("status_str") == "error" or status.get("completed") is False:
                raise ComfyError(
                    f"ComfyUI reported an error for prompt {pid}: "
                    f"{json.dumps(status)[:600]}")
            for out in (entry.get("outputs") or {}).values():
                for img in out.get("images", []):
                    p = os.path.join(engines.HQ_MODELS, "output",
                                     img.get("subfolder", ""),
                                     img["filename"])
                    if os.path.exists(p):
                        logger.info("comfy: cell rendered in %.1fs -> %s",
                                    waited, os.path.basename(p))
                        return p
            raise ComfyError(
                f"ComfyUI finished prompt {pid} but produced no readable "
                f"image under {engines.HQ_MODELS}/output")
        time.sleep(POLL_S)
