import os
import re
import io
import json
import time
import uuid
import torch
import diffusers.loaders.single_file_utils as sf_utils
import diffusers.loaders.single_file_model as sf_model
import sys

from diffusers import (
    StableDiffusionXLImg2ImgPipeline, 
    StableDiffusionXLPipeline, 
    FluxImg2ImgPipeline, 
    FluxPipeline, 
    StableDiffusionPipeline,
    FluxTransformer2DModel,
    GGUFQuantizationConfig,
    StableDiffusionPipeline, 
    StableDiffusionXLPipeline, 
    StableDiffusionXLImg2ImgPipeline,
    DPMSolverMultistepScheduler
)
import psycopg2
import psycopg2.extras
import random
import logging
import requests
from collections import namedtuple
from celery import Celery, Task, chord, group
from celery.signals import (worker_ready, task_prerun, task_postrun,
                            task_revoked, before_task_publish)

import model_gateway
import cutout

from PIL import Image, ImageDraw
import base64
import io
import multiprocessing

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Shared with the API process: the step-1 roster and the cache probes behind it.
# stdlib-only by design, so importing it here adds nothing to worker start.
from core_models import (unavailable_reason, local_weight_name,
                          local_lora_file, default_model, is_gguf, gguf_file,
                          gguf_lora, persistent_qwen)
# Module scope, not a lazy import inside the task: a lazy `import tiles` raised
# ModuleNotFoundError inside the Celery worker while the identical import
# succeeded from a shell in the same container with the same working directory.
# Module-scope local imports have always resolved here, so the geometry is
# imported the same way core_models is.
import tile_geometry
# Module scope, NOT lazy inside a task. `celery` lives at /usr/local/bin/celery,
# so sys.path[0] is /usr/local/bin - never /app. Celery puts the working
# directory on sys.path only WHILE it imports the app (import_from_cwd), then
# removes it again. So a module-level import here resolves and the identical
# import inside a running task raises ModuleNotFoundError. That silently broke
# the concept guard and the sheet pixelation pass.
import concept as concept_lib
import pixelate

# --- Compute device ------------------------------------------------------
# Set by compose: docker-compose.cuda.yml forces cuda on the worker and cpu on
# the API process (which imports this module but never runs inference).
# "auto" keeps bare-metal runs working without any env at all.
_requested_device = os.environ.get("COMPUTE_DEVICE", "auto").lower()
if _requested_device == "auto":
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
elif _requested_device == "cuda" and not torch.cuda.is_available():
    # Refuse to start. This used to warn and fall back to CPU, which was the
    # wrong call: the worker came up "healthy", accepted jobs, and produced the
    # same sprites two orders of magnitude slower, with one WARNING line buried
    # in a log nobody reads. A container that cannot do the one thing it exists
    # to do should not report itself ready.
    #
    # The usual cause is nvidia-container-toolkit missing or unconfigured on the
    # Docker host inside WSL, not a missing card. `make gpu-check` distinguishes
    # them: it runs nvidia-smi INSIDE a container.
    raise RuntimeError(
        "COMPUTE_DEVICE=cuda but torch.cuda.is_available() is False. This "
        "service is GPU-only. Check nvidia-container-toolkit on the Docker "
        "host with `make gpu-check`; set COMPUTE_DEVICE=cpu only for the API "
        "process, which never runs inference."
    )
else:
    DEVICE = _requested_device

# float16 on CUDA: the 3060 is Ampere consumer silicon with weak bf16 throughput,
# and fp16 halves both VRAM and memory bandwidth. On CPU fp16 is unusably slow,
# so the CPU path stays float32 (and bfloat16 for FLUX, see get_flux_pipeline).
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

if DEVICE == "cpu":
    # Thread pinning only matters on CPU; on CUDA these threads just spin.
    cpu_limit = multiprocessing.cpu_count()
    os.environ["OMP_NUM_THREADS"] = str(cpu_limit)
    os.environ["MKL_NUM_THREADS"] = str(cpu_limit)
    torch.set_num_threads(cpu_limit)
    logger.info(f"Compute device: CPU ({cpu_limit} inference threads).")
else:
    # Do NOT call torch.cuda.get_device_properties() at import.
    #
    # Property access initializes a CUDA context in whatever process imports
    # this module. Celery's prefork pool imports tasks here in the parent, then
    # forks children to run tasks — and a forked child of a CUDA-initialized
    # parent dies with "Cannot re-initialize CUDA in forked subprocess". That
    # breaks every GPU task, not just diagnostics.
    #
    # torch.cuda.is_available() above is fork-safe (it uses NVML and does not
    # create a context). Device details are logged lazily instead, from inside
    # whichever process actually loads a pipeline.
    logger.info(f"Compute device: CUDA (device details on first model load), dtype={DTYPE}.")

_cuda_details_logged = False


def log_cuda_details_once():
    """Log GPU name/VRAM from within the process that will actually use it."""
    global _cuda_details_logged
    if _cuda_details_logged or DEVICE != "cuda":
        return
    try:
        props = torch.cuda.get_device_properties(0)
        logger.info(f"CUDA device: {props.name} "
                    f"({props.total_memory / 1024**3:.1f} GiB VRAM)")
        _cuda_details_logged = True
    except Exception as e:
        logger.warning(f"Could not read CUDA device properties: {e}")

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
DB_URL = os.environ.get("DB_URL")
IMAGES_DIR = "/app/images"

class GatedTask(Task):
    """Every task's base. A task listed in model_gateway.GATED asks the gateway
    before its body runs: run, switch models first, or wait (a Celery retry of
    the same task id). See model_gateway.py and .ai/specs/model-gateway/."""

    def __call__(self, *args, **kwargs):
        if self.name in model_gateway.GATED and not self.request.called_directly:
            refusal = _gateway_admit(self, args, kwargs)
            if refusal is not None:
                return refusal
        return super().__call__(*args, **kwargs)


# `include` rather than an import: map_tasks imports this module for the app,
# so importing it back here at module scope would be circular. Celery loads it
# after the app exists, which is exactly when it is safe.
celery_app = Celery("sprite_tasks", broker=REDIS_URL, backend=REDIS_URL,
                    include=["map_tasks"], task_cls=GatedTask)

# A SHEET BUILD OUTLIVES REDIS'S DEFAULT VISIBILITY TIMEOUT, AND THAT IS A BUG
# IN THE CURRENT LANE, not only a future concern for a slower one.
#
# Celery's Redis transport redelivers any message still unacknowledged after
# `visibility_timeout`, default 3600 s. Measured sheet builds on this box:
# 3h07 for a 210-cell Q2_K sheet, 4h02 for Q3_K_S, 6h51 for Q6_K. Every one of
# those exceeds an hour several times over, so Redis hands the same
# build_sheet_job back to the broker while it is still drawing cells. The
# worker is `--pool=solo`, so the duplicate does not run concurrently - it
# queues and then REBUILDS THE WHOLE SHEET once the first pass finishes, which
# looks like a job that ran twice for no reason rather than like a timeout.
#
# 24 h covers the slowest build measured with a wide margin. The cost of
# raising it is that a genuinely lost task waits longer to be redelivered;
# with one solo worker and multi-hour tasks that is the right trade, and the
# stranded-job reaper in `job_runner` is what actually recovers those.
celery_app.conf.broker_transport_options = {
    "visibility_timeout": int(os.environ.get("CELERY_VISIBILITY_TIMEOUT_S",
                                            str(24 * 3600))),
}

# Redis client for cooperative cancellation flags
import redis as _redis
_redis_client = _redis.from_url(REDIS_URL, decode_responses=True)

def set_cancel_flag(task_id: str):
    """Mark a task for cooperative cancellation (expires in 10 min)."""
    _redis_client.setex(f"cancel:{task_id}", 600, "1")

def is_cancelled(task_id: str) -> bool:
    """Check if a task has been flagged for cancellation."""
    return _redis_client.exists(f"cancel:{task_id}") > 0

def clear_cancel_flag(task_id: str):
    """Remove the cancellation flag."""
    _redis_client.delete(f"cancel:{task_id}")


# ---------------------------------------------------------------------------
# The CUDA-fault circuit breaker
#
# WHAT IT IS FOR, measured rather than assumed
#
# On 2026-09-10 this box logged 46 failed entity generations. 42 of them were
# the faulted-context signature, and they did not arrive spread out - they
# arrived in bursts, TEN IN ONE MINUTE, each returning in ~91ms. A healthy
# generation on this card takes 20-45s. So a 91ms "failure" is not a generation
# that went wrong; it is a request that reached an already-dead context,
# bounced instantly, and told the caller to try again straight away.
#
# That is the retry storm named in CLAUDE.md, and the storm is not merely noise
# downstream of the fault - it is what PREVENTS the recovery. The same file
# records the other half of the measurement: on 2026-09-04 a faulted context
# cleared ON ITS OWN in under two minutes once traffic stopped. The ledger here
# shows it from the other side - after the 11:56 burst of ten, generations from
# 17:52 onward succeeded at ~44s with no worker restart in between.
#
# (`scripts/check-gpu-health.py` still prints "a faulted context does not
# recover on its own". That line predates both measurements and is now known to
# be too strong. It is left alone because this change does not touch the probe,
# but do not read it as a reason to skip the cooldown.)
#
# So the fix is not to retry better. It is to STOP TOUCHING THE CARD and let
# the quiet window happen - which is exactly what the tripwire prescribes by
# hand: "Stop sending traffic and re-probe before restarting."
#
# WHY THE STATE LIVES IN REDIS
#
# The fault is process-local to the worker's main process - that is the trap
# `gpu_probe` exists to document, and nothing here changes it. Only the worker
# may DECIDE whether the context is alive. But the API is where a storm is
# absorbed most cheaply, before a task is ever queued, and the API is pinned to
# COMPUTE_DEVICE=cpu so it cannot ask CUDA anything at all. Redis is how the
# one process that knows tells the one process being shouted at.
#
# Hence the split, and it matters:
#   gpu_fault_block_reason()  reads the flag only. Safe in ANY process.
#   _gpu_breaker_admit()      may probe the context. Worker-only.
_CUDA_FAULT_KEY = "gpu:cuda_fault"

# How long to refuse work after a fault before re-probing. 90s because the one
# measured self-recovery took "under two minutes" - long enough to be a real
# quiet window, short enough that a card which did recover is not held out of
# service much longer than it needed.
GPU_FAULT_COOLDOWN_S = int(os.environ.get("GPU_FAULT_COOLDOWN_S", "90"))

# Substrings of the faulted-context symptoms, which are ONE cause wearing
# several costumes - see the `gpu_probe` docstring and CLAUDE.md. Matching on
# text is unlovely, but the exception TYPES are no help (a RuntimeError from
# the allocator and a RuntimeError from a bad argument are the same class), and
# these strings come from the C++ layer, not from user input.
_CUDA_FAULT_MARKERS = (
    "cudacachingallocator",      # !handles_.at(i) INTERNAL ASSERT FAILED
    "handles_.at",
    "device not ready",          # CUDA driver error: an OOM in driver clothing
    "cuda error",
    "cuda driver error",
    "meta tensor",               # the third-request symptom after a fault
    "cublas",
)


# "no frame, no border, no card" in a POSITIVE prompt asks for a frame.
#
# A CLIP text encoder has no operator for negation. The codebase already
# learned this once, in generate_core_task: "A text encoder cannot apply 'no';
# the token 'duplicates' simply lands in the conditioning." something2's entity
# prompts are built from its own rows and arrive carrying exactly that - "no
# frame, no border, no picture frame, no card, no ground, no floor, no shadow,
# no scenery, no other objects" - so every one of those nouns is being fed to
# the model as something to draw, on the request that can least afford it.
#
# Classifier-free guidance is the mechanism that CAN subtract, and it is live
# on this path: the entity route runs SDXL base at guidance 7, not a distilled
# checkpoint at 0. So the terms work if they are moved to where subtraction
# happens - which the caller cannot do, because their template has one prompt
# field.
#
# MEASURED, same 12 subjects on fixed seeds 1001-1012, share of opaque pixels
# surviving `_isolate_largest_sprite` (a proxy for "the model drew one thing"):
#
#   prompt as-is              3/12 multi-object   worst cases 15.0 / 88.3 / 8.0 %
#   negations moved           2/12 multi-object   same cases  26.3 / 100  / 35.1 %
#
# Every affected case improved, which is the part worth trusting - a 3-to-2
# count on twelve samples would not be. It REDUCES the problem, it does not
# solve it: two subjects still come back as item sheets, and no prompt wording
# tried here fixes those. See the note in generate_raw_task.
#
# Two other levers were measured and rejected. Adding NEGATIVE_SINGLE on top
# changed 3/12 to 3/12. Dropping lora_scale to 0.7 made it markedly WORSE,
# 2/12 to 5/12 - the pixel-art adapter at full strength is holding the subject
# together, not imposing the grid, so do not reach for that dial.
_NEGATION_PHRASE = re.compile(r"\b(?:no|without)\s+([^,]+)", re.IGNORECASE)

# A captured phrase runs to the next comma, so a caller writing "no ground
# tiles and a golden sword" would move the sword into the negative and delete
# the subject. Anything longer than a short noun phrase is left alone: the
# terms this exists for ("no frame", "no other objects") are one to three
# words, and a silent subject deletion is far worse than a missed exclusion.
_NEGATION_MAX_WORDS = 4


def split_negations(prompt: str, negative: str = ""):
    """Move "no X" / "without X" out of the positive prompt into the negative.

    Returns (positive, negative). A prompt with no such phrases comes back
    unchanged, so this is inert for callers who already word things correctly.
    """
    moved = []

    def take(m):
        phrase = m.group(1).strip()
        if not phrase or len(phrase.split()) > _NEGATION_MAX_WORDS:
            return m.group(0)          # too long to be safe - leave it in place
        moved.append(phrase)
        return ""

    cleaned = _NEGATION_PHRASE.sub(take, prompt)
    if not moved:
        return prompt, negative

    # Tidy the commas the excisions left behind.
    cleaned = re.sub(r",\s*(?=,)", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip().strip(",").strip()

    merged = ", ".join([t for t in [negative.strip().strip(",")] if t] + moved)
    logger.info("moved %d negation(s) from the positive prompt to the "
                "negative: %s", len(moved), ", ".join(moved))
    return cleaned, merged


# "Transparent background" in a POSITIVE prompt makes the model PAINT the
# transparency checkerboard into the pixels - it is how every image editor
# draws "empty", so that is what the words look like. The flood fill that cuts
# the object out keys ONE corner colour and cannot clear a two-tone grid.
#
# MEASURED 2026-09-29 (.ai/specs/transparent-cutouts/), fast Qwen, production
# cutout path, 1024px:
#
#   "... with transparent background ..."  9/9 checkered, 3.4-17.9% transparent
#   "... plain white background ..."      12/12 clean,   41.4-64.4% transparent
#
# Same model, same remover; only the phrase differs. So the phrase is swapped
# for the one the remover can key. The request still COUNTS as asking for a
# cutout (generate_raw_task) - the caller said the background must be empty.
# Qwen-Image-2.1 renders real alpha but was far cruder in the same bench, so
# the fix is here rather than in a model switch.
_TRANSPARENCY_PHRASE = re.compile(
    r"(?:\b(?:with|on|in|over|against|and|has|having)\s+(?:an?\s+|the\s+)?)?"
    r"(?:\b(?:solid|fully|full|clean|pure|plain|empty)\s+)?"
    r"(?:\btransparent|\btransparency|\balpha|\bclear|\bempty|\bno)\s+"
    r"(?:\bpng\s+)?(?:background|backdrop|bg)\b"
    r"|\b(?:png\s+)?with\s+(?:transparency|alpha(?:\s+channel)?)\b"
    r"|\btransparent\s+png\b",
    re.IGNORECASE)
TRANSPARENCY_REPLACEMENT = "isolated on a plain white background"
TRANSPARENCY_NEGATIVE = "checkerboard, checkered background, transparency grid"


def rewrite_transparency(prompt: str, negative: str = ""):
    """Swap "transparent background" (and kin) for a keyable plain backdrop.

    Returns (positive, negative, asked): `asked` is True when the prompt
    asked for transparency, so the caller must treat the request as a cutout.
    A prompt that did not ask comes back unchanged with asked=False.
    """
    hits = _TRANSPARENCY_PHRASE.findall(prompt or "")
    if not hits:
        return prompt, negative, False
    first = [True]

    def swap(_m):
        # One replacement, even when the caller said it three ways.
        if first[0]:
            first[0] = False
            return TRANSPARENCY_REPLACEMENT
        return ""

    cleaned = _TRANSPARENCY_PHRASE.sub(swap, prompt)
    cleaned = re.sub(r"\s*,(\s*,)+", ",", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip().strip(",").strip()
    merged = ", ".join(t for t in [(negative or "").strip().strip(","),
                                   TRANSPARENCY_NEGATIVE] if t)
    logger.info("transparency asked for (%d phrase(s)); asking for a plain "
                "white background instead, which the cutout can key", len(hits))
    return cleaned, merged, True


def release_vram_cache(reason: str = "", floor_mb: int = 1024) -> int:
    """Hand torch's unused cached VRAM back to the driver. Returns MB released.

    WHY A GENERATION MUST NOT LEAVE THE CARD FULL

    PyTorch's caching allocator keeps every block it has ever grown into, so
    after a generation the worker holds far more of the card than it is using.
    Measured 2026-09-10, worker idle with one SDXL pipeline resident: reserved
    11,590 MB of a 12,287 MB card, allocated only ~6,928 MB. **4,662 MB of pure
    cache**, and driver-visible free memory of 0 MB.

    CLAUDE.md records that state as normal-for-a-warm-worker, and it is - but it
    is also, in the same breath, the documented hazard: "this card has no spare
    VRAM in normal operation ... any extra residency demand faults it." Both
    halves are true, and nothing was closing the gap. `empty_cache` was called
    only when a pipeline was EVICTED, so a run of same-model requests - exactly
    what a bulk entity batch is - never released anything between images.

    That is the residency squeeze behind "CUDA driver error: device not ready"
    arriving 18s INTO an inference rather than at load: under WDDM the driver
    has to make allocations resident as it goes, and with ~640 MB left for the
    rest of the machine there is nothing to make them resident into.

    Cheap because of `expandable_segments:True` (set in
    docker-compose.cuda.yml): segments are unmapped rather than abandoned, so
    what is given back is genuinely given back, and re-growing costs a page
    walk rather than a reload. The weights are untouched either way - this
    frees CACHE, not the resident pipeline, so the next request does not reload
    the model.

    `floor_mb` keeps it from being pointless churn: below ~1GB of reusable
    cache there is nothing worth reclaiming and the call is skipped.
    """
    if DEVICE != "cuda":
        return 0
    try:
        reusable_mb = round((torch.cuda.memory_reserved()
                             - torch.cuda.memory_allocated()) / 1024 / 1024)
        if reusable_mb < floor_mb:
            return 0
        torch.cuda.empty_cache()
        after_mb = round((torch.cuda.memory_reserved()
                          - torch.cuda.memory_allocated()) / 1024 / 1024)
        freed = reusable_mb - after_mb
        logger.info("released %d MB of cached VRAM back to the driver%s "
                    "(reserved-unused %d MB -> %d MB)",
                    freed, f" after {reason}" if reason else "",
                    reusable_mb, after_mb)
        return freed
    except Exception as e:
        # Never allow a housekeeping call to fail a generation that worked.
        logger.warning("could not release cached VRAM: %s", e)
        return 0


def is_cuda_fault(exc: BaseException) -> bool:
    """Is this the faulted-context signature, rather than one bad job?

    Deliberately NOT a catch-all for "something went wrong on the GPU". A
    genuine OOM on one oversized request is a per-request failure and the next
    request may well succeed; tripping the breaker on it would take the card
    out of service for 90s for no reason. Only signatures that mean the CONTEXT
    itself is unusable belong here.
    """
    text = f"{exc.__class__.__name__}: {exc}".lower()
    # `c10::Half` is a fault symptom only in the dtype-mismatch form, and a
    # bare "half" shows up in innocent messages, so it is matched in context.
    if "c10::half" in text and "expected" in text:
        return True
    return any(m in text for m in _CUDA_FAULT_MARKERS)


def trip_gpu_breaker(exc: BaseException) -> None:
    """Record that the worker's CUDA context faulted, and when."""
    try:
        _redis_client.setex(
            _CUDA_FAULT_KEY,
            # Outlives the cooldown, so a fault stays legible while it is being
            # investigated - but expires, so it cannot wedge the box shut
            # forever if the worker that set it never comes back.
            max(GPU_FAULT_COOLDOWN_S * 10, 600),
            json.dumps({"at": time.time(),
                        "error": f"{exc.__class__.__name__}: {exc}"[:500]}),
        )
    except Exception as e:  # bookkeeping must never mask the real failure
        logger.error("could not record CUDA fault: %s", e)


def _read_gpu_fault():
    try:
        raw = _redis_client.get(_CUDA_FAULT_KEY)
        return json.loads(raw) if raw else None
    except Exception:
        return None


def gpu_fault_block_reason():
    """Why new GPU work should be refused right now, or None to proceed.

    READ-ONLY and CUDA-free, so the API may call it. Returns the seconds still
    to wait, which the caller turns into `Retry-After`: a bulk runner that is
    told when to come back stops hammering, and that quiet is the thing the
    card actually needs.
    """
    fault = _read_gpu_fault()
    if not fault:
        return None
    waited = time.time() - float(fault.get("at", 0))
    remaining = GPU_FAULT_COOLDOWN_S - waited
    if remaining <= 0:
        # Cooldown served. The API does not get to declare the card healthy -
        # only the worker can prove that - so it stops blocking here and lets
        # the task through to `_gpu_breaker_admit`, which probes in the right
        # process.
        return None
    return {"retry_after_s": int(remaining) + 1,
            "faulted_for_s": int(waited),
            "error": fault.get("error", "")}


# A long single-image job holding the one worker (decisions/0012).
#
# The queue is one chain: --pool=solo, one card. A Qwen-Image core holds it for
# ~3.5-4 minutes, and a something2 request queued behind it spends that wait
# out of its own budget - the facade gives up at A1111_GENERATE_TIMEOUT_S and
# something2 at 300s - and then also pays an SDXL cold reload, because the Qwen
# job evicted it. It cannot succeed; it can only fail late and silently.
#
# So the worker announces the job here, with the time it expects to finish,
# and the facade answers 503 + Retry-After up front instead of queueing. Same
# shape and same split as the CUDA breaker above: the worker writes, anything
# may read. Advisory, not a lock - see a1111._long_job_ahead for why that is
# the right trade on this box. The TTL is the safety net: a worker that dies
# mid-job cannot leave the facade refusing forever.
_LONG_JOB_KEY = "gpu:long_job"


def mark_long_job(kind: str, expected_s: float) -> None:
    try:
        _redis_client.setex(
            _LONG_JOB_KEY, int(expected_s * 2) + 60,
            json.dumps({"kind": kind, "started": time.time(),
                        "expected_s": float(expected_s)}))
    except Exception as e:  # bookkeeping must never fail the job itself
        logger.warning("could not mark long job: %s", e)


def clear_long_job() -> None:
    try:
        _redis_client.delete(_LONG_JOB_KEY)
    except Exception as e:
        logger.warning("could not clear long job: %s", e)


def long_job_block_reason():
    """A long job holds the worker: {retry_after_s, kind, running_for_s}, or None.

    READ-ONLY and CUDA-free, like gpu_fault_block_reason, so the API may call
    it. Retry-After is the job's remaining expected time plus a margin for the
    SDXL reload the caller will need afterwards.
    """
    try:
        raw = _redis_client.get(_LONG_JOB_KEY)
        job = json.loads(raw) if raw else None
    except Exception:
        return None
    if not job:
        return None
    running = time.time() - float(job.get("started", 0))
    remaining = max(float(job.get("expected_s", 0)) - running, 0)
    return {"retry_after_s": int(remaining) + 30,
            "kind": job.get("kind", "long job"),
            "running_for_s": int(running)}


def worker_busy_reason(exclude_kinds: tuple = ()) -> dict | None:
    """Is a long job holding the one worker? {detail, retry_after_s} or None.

    The ONE place every synchronous facade asks. There used to be two
    registries and each facade read only one: txt2img saw the Redis flag a Qwen
    core sets but not a running sheet, while the tile and audio facades saw the
    `jobs` table but not a Qwen core - so a tile queued behind a 4-minute core
    and timed out (2026-09-28 branch review). Both sources, every caller.

    `exclude_kinds` names job kinds that do not block this caller (the tile
    facade does not refuse because another tile is building). Advisory, not a
    lock - see a1111's tile facade for why that trade is right here. CUDA-free
    and read-only, so the API process may call it.
    """
    core = long_job_block_reason()
    if core:
        return {"detail": "a %s has been running for %ds"
                          % (core["kind"], core["running_for_s"]),
                "retry_after_s": core["retry_after_s"]}
    conn = get_db()
    if not conn:
        return None
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                "SELECT kind, started_at FROM jobs "
                "WHERE status = 'running' AND deleted = false "
                "AND NOT (kind = ANY(%s)) ORDER BY started_at LIMIT 1",
                (list(exclude_kinds),))
            row = cur.fetchone()
    except Exception as e:
        # Never refuse work because the ADVISORY check could not run.
        logger.warning("could not check the jobs table: %s", e)
        return None
    finally:
        conn.close()
    if not row:
        return None
    # A job's end is unknown (a sheet is minutes to hours), so no estimate -
    # callers fall back to their own Retry-After.
    return {"detail": "a %s job has been running since %s" % (row[0], row[1]),
            "retry_after_s": None}


def _evict_pipelines(reason: str) -> None:
    """Drop every cached pipeline off the card - the same four lines
    get_sd_pipeline runs before a model switch. release_vram_cache() is NOT
    this: it returns allocator cache but leaves resident pipelines resident.

    Also stops the brain's llama-server child: whatever is being evicted for
    is about to load, and the brain must never share the card (0013)."""
    import brain_engine
    brain_engine.stop(f"evicting for {reason}")
    if DEVICE == "cuda" and pipes:
        logger.info("Evicting %d pipeline(s) for %s: %s", len(pipes), reason,
                    sorted(pipes.keys()))
        pipes.clear()
        import gc
        gc.collect()
        torch.cuda.empty_cache()


def _gpu_breaker_admit():
    """Worker-side gate. Returns an error dict to refuse with, or None to run.

    Half-open by PROBE, not by hope. When the cooldown has elapsed this does
    not assume the card came back - it runs the same in-process matmul
    `gpu_probe` uses, in the process that owns the context, and clears the flag
    only if that answers. A failed probe re-arms the cooldown, so a card that
    is genuinely dead keeps refusing in about a millisecond instead of failing
    ten generations a minute at 91ms each.
    """
    if not _read_gpu_fault():
        return None

    blocked = gpu_fault_block_reason()
    if blocked:
        return {"error": (
                    "GPU context faulted %ds ago and is cooling down; retry in "
                    "%ds. Sending more work now is what stops it recovering."
                    % (blocked["faulted_for_s"], blocked["retry_after_s"])),
                "error_kind": "gpu_faulted",
                "retry_after_s": blocked["retry_after_s"]}

    probe = gpu_probe()
    if probe.get("ok"):
        logger.info("CUDA context recovered after fault; resuming work.")
        try:
            _redis_client.delete(_CUDA_FAULT_KEY)
        except Exception:
            pass
        return None

    logger.warning("CUDA context still faulted after cooldown: %s",
                   probe.get("error") or probe.get("why"))
    trip_gpu_breaker(RuntimeError(probe.get("error")
                                  or probe.get("why") or "probe failed"))
    return {"error": ("GPU context is still faulted after a %ds cooldown. It "
                      "needs a worker restart; see `make gpu-health`."
                      % GPU_FAULT_COOLDOWN_S),
            "error_kind": "gpu_faulted",
            "retry_after_s": GPU_FAULT_COOLDOWN_S}


pipes = {}
PipelineOutput = namedtuple("PipelineOutput", ["images"])

# Checkpoints distilled for few-step sampling. They are trained to run at 1-4
# steps with classifier-free guidance switched off; conventional settings
# (20 steps / cfg 7) do not error, they just produce over-guided, washed-out
# images — which is worse, because it looks like a prompt problem.
import poses
# Geometric cleanup shared with the 2D conveyor. pixelate depends only on PIL
# and numpy, so the dependency runs this way round and never back.
from pixelate import strip_ground_patch  # noqa: F401  (re-exported for callers)

# Sampling for pose-conditioned frames. Kept as constants because they are the
# two knobs worth sweeping when output quality drifts:
#   POSED_STRENGTH   how much of the core img2img may overwrite. Higher than
#                    the unposed 0.55 because ControlNet, not the init image,
#                    is holding the pose now.
#   CONTROLNET_SCALE how hard the skeleton is enforced. Near 1.0 follows the
#                    pose closely at the cost of style; too low and the pose
#                    is a suggestion the model ignores.
# Swept on a clean core, 4-frame walk. mean inter-frame difference /
# max difference from frame 0 / mean difference from the core (0-255):
#   0.50  1.3 / 1.5 / 14.2   barely moves
#   0.60  3.6 / 3.9 / 16.6   moves, character intact      <- chosen
#   0.70  9.1 / 9.7 / 20.2   silhouette starts breaking up
# 0.75 was a guess and it was wrong: it returned a different character in
# different clothes. Conditioning scale 1.0 beat 0.6 at every strength.
#
# The constant then sat at 0.75 anyway - the value this very comment records as
# measured and rejected - and produced exactly the failure it predicts. A white
# shirted zombie came back in a dark outfit holding a pole, with the OpenPose
# limb palette (magenta head, orange shoulders, yellow arms, cyan legs) printed
# onto the sprite itself. At 0.75 so little of the init image survives that the
# skeleton is the strongest signal left in the frame, and the model reproduces
# its COLOURS and not just its geometry. Use the value the sweep chose.
# 0.60 was chosen by the sweep above, and that sweep asked the wrong question.
# It scored MOTION and DRIFT, and never scored whether the frame came back
# looking like pixel art at all. At 0.60 only ~60% of the denoising steps run,
# so the output is the ORIGINAL core lightly modified - and the core is soft and
# painterly, so the sprite inherits that and is never re-rendered in the
# checkpoint's own crisp style. Idle at 0.60 came out mushy and blotchy: an
# unreadable face and a torso of green camouflage smear. The walk rows looked
# better not because they move but because they are re-drawn at high strength.
#
# 0.75 redraws. What makes it affordable is the IP-Adapter holding identity,
# which is also why this could not have been the answer before it was wired up:
# 0.75 without an identity anchor is where the character starts changing
# clothes. Actions that need to ADD an effect still override this downward or
# upward per action in action_prompts.json.
POSED_STRENGTH = 0.75
CONTROLNET_SCALE = 1.0

# --- pixelation (ADR 0005) ----------------------------------------------
# Applied to the finished sheet, after every frame is composed. Deterministic,
# no GPU. Off only for debugging what the model actually produced - the
# pre-pixelation sheet is saved as <name>_raw.png either way.
#
# PIXEL_CELL deliberately does NOT default to the requested frame_width /
# frame_height. Those come from the UI and are typically 256, and pixel art is
# not a 256px render with flat colours - it is a small grid. 48x64 matches the
# supplied reference sheets (taller than wide, because characters are).
PIXELATE_SHEETS = os.environ.get("PIXELATE_SHEETS", "1").lower() not in (
    "0", "false", "no", "off")
PIXEL_COLORS = int(os.environ.get("PIXEL_COLORS", "24"))


def _parse_cell(spec: str, default=(48, 64)):
    try:
        w, h = spec.lower().split("x")
        return int(w), int(h)
    except Exception:
        logger.warning("PIXEL_CELL=%r is not WxH; using %dx%d",
                       spec, *default)
        return default


PIXEL_CELL = _parse_cell(os.environ.get("PIXEL_CELL", "48x64"))

# IP-ADAPTER WAS TRIED HERE AND REJECTED. Do not reach for it again without
# reading this.
#
# The reasoning that leads to it is sound, and it is the same reasoning that
# put ControlNet in poses.py. img2img injects the core image exactly ONCE: it
# noises the core to `strength` and denoises from there, after which the model
# has no reference to the original at all. So `strength` is a single number
# deciding two things - how much identity survives, and how much freedom the
# prompt has - which is why no value satisfies both. IP-Adapter should fix that
# by re-injecting the reference through cross-attention at every step, giving
# identity its own channel exactly as ControlNet gave pose one.
#
# It does preserve identity. It also suppresses the effect completely, which
# makes it useless for the actions that actually need help. Measured on burning
# at strength 0.85, fraction of the sprite that is flame-coloured:
#   no adapter        15.57%   real flames
#   scale 0.15         7.98%   NO flames - detector counting orange clothing
#   scale 0.25         6.28%   NO flames - same false positive
#   scale 0.35         0.27%   no flames
#   scale 0.50         0.00%   no flames
#   scale 0.80         0.00%   no flames
# ip-adapter-plus_sd15 was worse than the base adapter at every scale.
#
# The mechanism is why there is no scale to tune to: the adapter anchors
# appearance to a reference that contains no fire, so every step pulls back
# toward not-on-fire. For any action whose whole purpose is to ADD something
# the core does not have - flames, a bow, a spell - the adapter is pulling
# against the prompt by construction. It would help the actions that add
# nothing (idle, walks, melee), and those already work at 0.60.
#
# Weights are cached at /models/models--h94--IP-Adapter (2.6GB); the image
# encoder is the bulk of it.
#
# It is now wired up, OPT-IN PER ACTION via "ip_adapter_scale" in
# action_prompts.json, and off everywhere by default. The measurements above
# are why it is off rather than why it is absent: they say it is wrong for
# actions that ADD something, not that it is wrong for everything. An action
# that only changes pose has no effect to suppress, so there is nothing for the
# adapter to fight and its identity anchoring is free. Whether that is worth
# ~1.2GB of resident image encoder is a judgement call, so it is a switch.
IP_ADAPTER_REPO = "h94/IP-Adapter"
IP_ADAPTER_SUBFOLDER = "models"
# The base adapter, not -plus. Plus encodes finer detail and was worse here at
# every scale tested - it copies the reference harder, which is precisely the
# behaviour that suppresses whatever the prompt is trying to add.
IP_ADAPTER_WEIGHT = "ip-adapter_sd15.bin"


def ensure_ip_adapter(pipe):
    """Load the IP-Adapter onto `pipe` once, returning whether it is available.

    Pipelines are cached and reused across sheets, so this attaches to whatever
    came back from get_sd_pipeline rather than being part of the cache key -
    otherwise turning the adapter on for one action would evict the pipeline
    and force a full checkpoint reload.

    A failure here is not fatal. The adapter is an enhancement to identity, and
    a sheet rendered without it is still a sheet; refusing to generate because
    an optional 2.6GB download is missing would be the wrong trade.
    """
    if getattr(pipe, "_ipa_loaded", False):
        return True
    if not hasattr(pipe, "load_ip_adapter"):
        logger.warning(f"{type(pipe).__name__} has no load_ip_adapter; "
                       "ip_adapter_scale will be ignored.")
        return False
    try:
        pipe.load_ip_adapter(IP_ADAPTER_REPO, subfolder=IP_ADAPTER_SUBFOLDER,
                             weight_name=IP_ADAPTER_WEIGHT, cache_dir="/models")
        pipe._ipa_loaded = True
        logger.info(f"IP-Adapter loaded ({IP_ADAPTER_WEIGHT}).")
        return True
    except Exception as e:
        logger.warning(f"Could not load IP-Adapter ({e}); continuing without "
                       "it. Frames will render, identity anchoring is just off.")
        return False

# Per-checkpoint trigger tokens for STEP 1 (one character, not a sheet).
#
# A DreamBooth finetune only activates its trained style when its own trigger
# appears in the prompt, so running one of these without its trigger gets you
# the base model wearing a thin coat of prompt wording. Measured 2026-08-21 with
# identical subject and seed: All-In-One with "pixelsprite" produced the only
# genuine pixel art of four candidates - hard grid, bounded palette, one
# character, 3.0s - where the generic prompt gives soft continuous-tone output.
#
# A trigger belonging to a DIFFERENT checkpoint is inert at best. PixelartFSS is
# worse than inert: it expands to "Front Sprite Sheet", and on Onodofthenorth it
# returned FOUR characters in a row even at guidance 7.5 with "multiple
# characters, group, crowd, twins, clones" in the negative prompt. Training
# beats guidance. That checkpoint therefore has no usable step-1 trigger at all
# - every trigger it ships (FSS/RSS/LSS/BSS) asks for a sheet, and step 1 wants
# exactly one character - so it is deliberately absent from this map.
#
# Keys are lowercased repo ids; look-ups lowercase the incoming name.
CORE_TRIGGERS = {
    "publicprompts/all-in-one-pixel-model": "pixelsprite",
    "kohbanye/pixel-art-style": "pixelartstyle",
}

# STEP 2 view triggers. Different job from CORE_TRIGGERS above, which activates
# a checkpoint's art style; these select which way the character FACES.
#
# Onodofthenorth ships four trained directional views. That is the capability
# nothing else here has: All-In-One has never seen a character from behind, so
# `move up` renders a face no matter what the prompt says, while `PixelartBSS`
# returns a genuine faceless back.
#
# Why this is safe in step 2 when the same triggers were banned from step 1:
# CORE_TRIGGERS records that FSS in txt2img returns four characters in a row
# even at guidance 7.5 with duplicate-suppression negatives. Step 2 is different
# in kind - img2img from a single-character core AND a single ControlNet
# skeleton both pin the composition - and rendering FSS/BSS/RSS through that
# path returned single characters every time. The trigger asks for a sheet and
# the init image plus skeleton overrule it.
#
# Keys are lowercased repo ids. A checkpoint absent from this map simply gets no
# view trigger, and falls back to derive_side_core for profile actions.
VIEW_TRIGGERS = {
    "onodofthenorth/sd_pixelart_spritesheet_generator": {
        "front": "PixelartFSS",
        "back": "PixelartBSS",
        "left": "PixelartLSS",
        "right": "PixelartRSS",
    },
}


def view_trigger(llm_name: str, view: str):
    """The trigger token selecting `view` on this checkpoint, or None."""
    if not view:
        return None
    return VIEW_TRIGGERS.get((llm_name or "").strip().lower(), {}).get(view)


DISTILLED_MARKERS = ("turbo", "schnell", "lightning", "lcm")

# Shared quality exclusions. Applies to both generation steps.
_NEGATIVE_QUALITY = (
    "blurry, deformed, extra limbs, cropped, low quality, watermark, text, "
    "noise, messy pixels, artifacting, gradient, shadows on background"
)

# Step 1 (core): exactly ONE character. Duplicate-suppression belongs here only.
# Ground terms come FIRST, ahead of the duplicate-character clause.
#
# They were absent entirely, and that is where the brown patch under every
# sprite came from. Step 1 was never asked for a character standing on nothing,
# so it drew one standing on dirt with grass tufts - and because that patch is
# fused to the feet it is neither background-coloured nor a separate blob, so
# neither remove_background nor _isolate_largest_sprite can touch it. Step 2
# then inherits it through img2img: NEGATIVE_FRAME does list the ground terms,
# but at strength 0.60 there is nothing it can do about pixels that are already
# in the init image. The only place this is fixable by prompting is here.
#
# Terse on purpose. NEGATIVE_SINGLE was 59 tokens and the limit is 77, so the
# obvious wording ("ground, floor, dirt, soil, grass, ground shadow, drop
# shadow, base, platform") measured 79 and would have silently lost its tail -
# the exact failure check_prompt_length exists to catch. This lands at 72.
NEGATIVE_SINGLE = (
    "ground, floor, dirt, grass, ground shadow, base, "
    "multiple characters, two characters, group, horde, crowd, twins, clones, "
    "split screen, collage, grid, set, " + _NEGATIVE_QUALITY
)

# Step 2 (spritesheet): each FRAME is generated on its own and the strip is
# composed in PIL, so a frame wants exactly one character - same rules as step
# 1 - plus terms against the design drifting between frames. The old
# NEGATIVE_SHEET deliberately allowed grids, because step 2 used to ask the
# model for a whole row; it no longer does.
# MUST fit in 77 CLIP tokens. Everything past that is silently discarded -
# no error, no warning from diffusers, just a shorter prompt than written.
# This list reached 89 tokens and the dropped tail was the ENTIRE ground-shadow
# clause plus the end of the quality terms, so an earlier "fix" for the shadow
# under every sprite had literally never been applied. Keep it terse, keep the
# most important terms first, and check with check_prompt_length().
#
# Ordered by what actually goes wrong here: duplicates, then layout, then the
# ground shadow (connected to the feet, so it survives both the background key
# and _isolate_largest_sprite), then generic quality.
# The ground clause is longer than the rest suggests it needs to be, because
# there are two different ground problems and only one of them is fixed here.
# The patch INHERITED from the core is handled geometrically by
# strip_ground_patch - no prompt can remove pixels that are already in the init
# image. What is left after that is a smaller shadow step 2 draws fresh under
# the feet, and that one is a prompting problem. At 43 tokens there was room to
# say so properly, so it now names the shape ("dark patch under feet") rather
# than relying on "ground shadow" alone. Lands at 64 of 77.
NEGATIVE_FRAME = (
    "multiple characters, crowd, clones, sprite sheet, grid, collage, "
    "ground shadow, drop shadow, floor, grass, ground, dirt, soil, "
    "standing on ground, pedestal, dark patch under feet, contact shadow, "
    "blurry, deformed, extra limbs, cropped, low quality, watermark, text"
)

# Per-frame phase hints for a walk/action cycle. Each frame of a strip is
# generated from the same core image, so the seed and this hint are the only
# things that differ — they are what turns four copies into an animation
# rather than four identical stills.
PHASE_HINTS = (
    "contact pose, weight forward, leading leg extended",
    "passing pose, legs together, body at highest point",
    "contact pose mirrored, opposite leg extended",
    "passing pose mirrored, body settling down",
)


# What each UI action means, spelled out for the text encoder.
#
# The UI sends the checkbox value verbatim - "idle", "burning", "got damage" -
# and those went to the model almost unexpanded. Four tokens of "idle standing"
# is not a description of anything; the model fell back on whatever the core
# image and the checkpoint's own bias suggested, which is why several actions
# came back looking like the same neutral standing pose.
#
# WHAT BELONGS HERE, AND WHAT DOES NOT
#
# ControlNet owns geometry now. The skeleton states where every limb is, far
# more precisely than words can, and prompt text that argues with it makes both
# signals worse - the same reason PHASE_HINTS is suppressed on posed frames
# just below. So these do NOT describe limb positions.
#
# They describe the three things a skeleton cannot express:
#   * FACING - which way the camera sees the character. The skeleton encodes
#     this (side views collapse the shoulders onto one x), so saying it in
#     words reinforces the skeleton instead of fighting it.
#   * INTENT and energy - "aggressive", "off balance", "at rest". Mood is not
#     a joint position.
#   * EFFECTS - fire, smoke, embers. This is the big one. No skeleton can ask
#     for flames, which is exactly why the burning row came back as a zombie
#     standing calmly: nothing in the pipeline had ever mentioned fire.
#
# TOKEN BUDGET. CLIP keeps 77 tokens and silently bins the rest - see
# check_prompt_length. The trigger is only one part of the frame prompt; the
# core's own prompt and the style suffix share the same 77. Measured against a
# 31-token core prompt, the full frame prompt lands at 62-74 tokens with these,
# so there is room but not much. Keep additions under ~24 tokens each, and
# watch for the truncation warning rather than assuming it fits.
#
# The table itself lives in action_prompts.json, beside this file, so the
# wording can be tuned without touching Python or rebuilding the image. Its
# "_readme" block carries the authoring rules above in a form an LLM asked to
# edit the file will actually read.
ACTION_PROMPTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "action_prompts.json")

# (mtime, parsed actions). Re-read when the file changes, so editing prompts
# does not need a worker restart - which matters more than it sounds, because a
# restart also drops the loaded pipeline and costs a ~25s reload on the next
# sheet. Keyed on mtime rather than reloaded per call so a 16-frame sheet does
# not stat-and-parse the file 16 times.
_action_prompts_cache = (None, [])


def _clamp_strength(value, action_id):
    """Validate an optional per-action strength from JSON.

    Anything out of range is dropped rather than passed to the pipeline: a
    strength above 1.0 raises deep inside diffusers with a message that says
    nothing about this file, and a hand-typed "0.9" is far more likely to be a
    mistake than an intent - by 0.9 the character is gone and the skeleton's
    own limb colours start printing onto the sprite.
    """
    if value is None:
        return None
    try:
        s = float(value)
    except (TypeError, ValueError):
        logger.warning(f"action '{action_id}': strength {value!r} is not a "
                       "number; using the default.")
        return None
    if not 0.0 < s <= 0.85:
        logger.warning(f"action '{action_id}': strength {s} is outside the "
                       "usable 0-0.85 range; using the default.")
        return None
    return s


def _clamp_unit(value, action_id, field):
    """Validate an optional 0..1 knob from JSON, or None if absent/bad."""
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        logger.warning(f"action '{action_id}': {field} {value!r} is not a "
                       "number; ignoring.")
        return None
    if not 0.0 <= v <= 1.0:
        logger.warning(f"action '{action_id}': {field} {v} is outside 0..1; "
                       "ignoring.")
        return None
    return v


def load_action_prompts():
    """Parse action_prompts.json, or keep the last good copy on failure.

    A syntax error in a hand-edited prompt file must not take out sprite
    generation: the previous version stays live and the problem is logged.
    """
    global _action_prompts_cache
    try:
        mtime = os.path.getmtime(ACTION_PROMPTS_PATH)
    except OSError as e:
        if _action_prompts_cache[1]:
            return _action_prompts_cache[1]
        logger.error(f"{ACTION_PROMPTS_PATH} is unreadable ({e}); actions will "
                     "be sent to the model as their bare UI names.")
        return []

    if mtime == _action_prompts_cache[0]:
        return _action_prompts_cache[1]

    try:
        with open(ACTION_PROMPTS_PATH, encoding="utf-8") as fh:
            entries = json.load(fh).get("actions", [])
        parsed = [(tuple(e.get("match", ())), e.get("prompt", ""),
                   _clamp_strength(e.get("strength"), e.get("id")),
                   _clamp_unit(e.get("ip_adapter_scale"), e.get("id"),
                               "ip_adapter_scale"),
                   (e.get("view") or "").strip().lower() or None)
                  for e in entries if e.get("match") and e.get("prompt")]
        if not parsed:
            raise ValueError("no usable entries under 'actions'")
    except Exception as e:
        logger.error(f"Could not load {ACTION_PROMPTS_PATH}: {e}. Keeping the "
                     f"previously loaded {len(_action_prompts_cache[1])} entries.")
        return _action_prompts_cache[1]

    _action_prompts_cache = (mtime, parsed)
    logger.info(f"Loaded {len(parsed)} action prompts from action_prompts.json.")
    return parsed


def action_trigger(action: str) -> str:
    """Expand a UI action name into a full prompt fragment.

    Falls back to the raw action text, which is what an unrecognised action got
    before this table existed - a custom action typed by hand still reaches the
    model as its own words rather than being silently dropped.
    """
    return action_entry(action)["prompt"]


def action_entry(action: str) -> dict:
    """Prompt fragment and optional per-action overrides for a UI action.

    A dict rather than a tuple: this started as (prompt,), became
    (prompt, strength), and is now three fields. Every widening of a tuple
    silently breaks every caller that unpacked the old width.
    """
    a = (action or "").lower()
    for keys, text, strength, ipa, view in load_action_prompts():
        if any(k in a for k in keys):
            return {"prompt": text, "strength": strength,
                    "ip_adapter_scale": ipa, "view": view}
    return {"prompt": action, "strength": None, "ip_adapter_scale": None,
            "view": None}


def fit_into_frame(img, box, frame_w, frame_h):
    """Crop `box` out of `img` and centre it in a frame, preserving aspect."""
    crop = img.crop(box)
    if crop.width == 0 or crop.height == 0:
        return Image.new("RGBA", (frame_w, frame_h), (0, 0, 0, 0))

    scale = min(frame_w / crop.width, frame_h / crop.height)
    new_size = (max(1, int(crop.width * scale)), max(1, int(crop.height * scale)))
    # Pick the filter by DIRECTION. NEAREST is right for pixel art only when
    # scaling UP, where it keeps edges hard instead of blurring them into a
    # gradient. This path is almost always scaling DOWN, and hard by default:
    # frames render at 512 with the character ~423px tall, into a 128px frame -
    # a 3.3x reduction. Downscaling with NEAREST keeps every third pixel and
    # discards the other two, so a one-pixel outline survives or vanishes
    # depending on where it lands on the sampling grid. Thin detail breaks into
    # speckle, and that reads as the sprite being noisy rather than small.
    #
    # Measured on the zombie core, mean edge energy per opaque pixel (higher =
    # more high-frequency content, which at this scale is aliasing, not detail):
    #   into 128px:  NEAREST 52.07   BOX 43.95
    #   into 256px:  NEAREST 31.32   BOX 29.26
    # BOX area-averages the pixels being merged, which is what a downscale
    # should do. Above 1:1 nothing changes - NEAREST still wins there.
    #
    # This is also the argument for a larger frame size: at 256 the reduction
    # is only 1.65x and visibly more of the character survives, whichever
    # filter is used. The frame-size selector already offers 256 and 512.
    downscaling = scale < 1.0
    crop = crop.resize(new_size, Image.Resampling.BOX if downscaling
                       else Image.Resampling.NEAREST)

    frame = Image.new("RGBA", (frame_w, frame_h), (0, 0, 0, 0))
    # Centre horizontally, sit on the bottom edge: sprites share a ground line,
    # and centring vertically makes a walk cycle bob against its own baseline.
    frame.paste(crop, ((frame_w - crop.width) // 2, frame_h - crop.height), crop)
    return frame


def check_prompt_length(pipe, text: str, label: str):
    """Warn when a prompt will be silently truncated by CLIP.

    diffusers does not raise on an over-long prompt and does not warn either -
    transformers emits one line about "indexing errors" that is easy to miss in
    a wall of progress bars. Everything past 77 tokens is simply dropped, so a
    carefully worded exclusion at the end of a negative prompt can be absent
    from every generation while looking present in the source. That happened
    here: NEGATIVE_FRAME grew to 89 tokens and its ground-shadow clause never
    reached the model.

    Cheap enough to run per generation, but it is called once per sheet.
    """
    tok = getattr(pipe, "tokenizer", None)
    if tok is None or not text:
        return
    try:
        n = len(tok(text)["input_ids"])
    except Exception:
        return
    limit = getattr(tok, "model_max_length", 77)
    if n > limit:
        logger.warning(
            f"{label} is {n} tokens; CLIP keeps {limit}. The tail is being "
            f"DISCARDED, not applied. Shorten it."
        )


def resolve_sampling_params(llm_name: str, steps: int, cfg: float, negative_prompt: str = ""):
    """Reconcile caller-supplied sampling params with what the model expects.

    Single source of truth for every entry point — the sprite UI, the raw API,
    and the A1111 façade all funnel through here, so a caller using A1111's
    conventional defaults against a distilled checkpoint gets usable output
    instead of mush.

    Returns (steps, cfg, negative_prompt).
    """
    name = (llm_name or "").lower()

    if any(k in name for k in DISTILLED_MARKERS) and (steps > 8 or cfg > 1.0):
        logger.info(
            f"'{llm_name}' is a distilled checkpoint; clamping "
            f"steps {steps}->4, guidance {cfg}->0.0"
        )
        steps, cfg = min(steps, 4), 0.0

    # A negative prompt only does anything through classifier-free guidance, and
    # CFG is inactive at guidance_scale <= 1.0. Passing one anyway is a silent
    # no-op: the caller believes their exclusions are applied when they are not.
    # Say so once rather than letting it look like the negative prompt failed.
    if negative_prompt and cfg <= 1.0:
        logger.info(
            f"Ignoring negative prompt for '{llm_name}': guidance_scale={cfg} "
            "disables classifier-free guidance, so negatives have no effect. "
            "Use a non-distilled checkpoint with guidance > 1 if you need them."
        )
        negative_prompt = ""

    return steps, cfg, negative_prompt

# OpenPose ControlNet checkpoints, one per model family.
#
# A ControlNet is trained against a specific UNet and its blocks have that
# UNet's dimensions, so the SD1.5 checkpoint cannot condition an SDXL model or
# vice versa. Callers keep passing OPENPOSE_CONTROLNET; get_sd_pipeline
# substitutes the SDXL one when the checkpoint turns out to be SDXL, so no call
# site has to know which family it is driving.
#
# Both consume the same COCO-18 skeletons that poses.py renders - OpenPose
# keypoint format is shared - so poses.py needs no change. Its `Y` proportions
# may still want retuning if SDXL draws a different body plan.
OPENPOSE_CONTROLNET = "lllyasviel/control_v11p_sd15_openpose"
OPENPOSE_CONTROLNET_SDXL = "thibaud/controlnet-openpose-sdxl-1.0"


def _is_sdxl_checkpoint(llm_name: str) -> bool:
    """Decide the model family from the checkpoint's config, not its name.

    The previous rule was `"sdxl" in name or "turbo" in name`, which is a guess
    about how somebody chose to name a repo. It is wrong for at least two
    checkpoints this project wants: `stabilityai/stable-diffusion-xl-base-1.0`
    and `stablediffusionapi/pixel-art-diffusion-xl` are both SDXL and both fail
    it, and are then handed an SD1.5 pipeline class that cannot load them.

    `model_index.json` records the pipeline class the checkpoint was saved
    with, which is the actual answer. The name heuristic stays as a fallback
    for the case where the config cannot be read at all - offline with a cold
    cache - because guessing beats raising there.
    """
    try:
        from diffusers import DiffusionPipeline
        cfg = DiffusionPipeline.load_config(
            llm_name,
            cache_dir="/models",
            token=os.environ.get("HF_TOKEN") or None,
        )
        class_name = str(cfg.get("_class_name", ""))
        if class_name:
            return "XL" in class_name
    except Exception as e:
        logger.warning(
            f"Could not read model_index.json for '{llm_name}' "
            f"({e.__class__.__name__}); falling back to the name heuristic."
        )
    return "sdxl" in llm_name.lower() or "turbo" in llm_name.lower()


def get_sd_pipeline(llm_name: str = None,
                    pipeline_type: str = "text2img", controlnet: str = None,
                    lora_scale: float = None):
    # None, resolved here, rather than a literal default: sdxl-turbo was
    # dropped by 0002 and is not on disk, so the old default could only fail.
    # Resolved at CALL time so it follows the roster, not import order.
    if llm_name is None:
        llm_name = default_model()
    # A legacy cache-directory name, still written into old sprite_images rows.
    # Normalised, not revived: nothing fetches turbo any more.
    if llm_name == "models--stabilityai--sdxl-turbo":
        llm_name = "stabilityai/sdxl-turbo"
    global pipes

    # A GGUF image model is not a diffusers checkpoint and only step-1 cores
    # run it (via qwen_t2i.py). Anything else that receives one - a tile, the
    # SD1.5 sheet, a warm - gets a named refusal instead of an HF lookup for a
    # repo called "gguf:...". decisions/0012.
    if is_gguf(llm_name):
        logger.error("'%s' is a GGUF image model; only step-1 cores can use it "
                     "(%s pipeline refused).", llm_name, pipeline_type)
        return None

    # "<base>+<lora>" selects a base checkpoint with a LoRA fused on top.
    #
    # A LoRA is a small rank-decomposition delta over the base UNet's attention
    # weights - tens to hundreds of MB against a multi-GB base - so it is not a
    # model in its own right and cannot be listed like one. Encoding it in the
    # name means the whole existing surface keeps working unchanged: the UI
    # dropdowns, KNOWN_MODELS, the A1111 facade's sd_model_checkpoint, and the
    # `pipes` cache key all treat "base+lora" as one more model string.
    #
    # This is how a general 6.7GB SDXL base is made to draw actual pixel art:
    # the base supplies anatomy and prompt adherence, the LoRA supplies style.
    # Style finetunes at SD1.5 scale cannot match the first half, and SDXL base
    # alone measurably cannot do the second - it returns continuous-tone
    # illustration (see .ai/decisions/0002).
    lora = None
    if "+" in llm_name:
        llm_name, lora = (p.strip() for p in llm_name.split("+", 1))

    # The controlnet is part of the pipeline identity: the same checkpoint
    # with and without one are different objects, and keying them the same
    # hands back a plain img2img pipeline that rejects control_image. The LoRA
    # is part of that identity for the same reason.
    # How strongly the LoRA's delta is folded into the base. 1.0 is full
    # strength; below ~0.6 the base's prompt adherence starts to win back.
    #
    # This matters because an over-trained adapter BULLDOZES the prompt: both
    # adapters trained here learned "grid of bordered cells" from contact-sheet
    # references and reproduced that lattice whatever they were asked for. A
    # scale is not a fix for a bad dataset, but it is the dial that says how
    # much of the adapter you want at all.
    if lora_scale is None:
        lora_scale = float(os.environ.get("LORA_FUSE_SCALE", "1.0"))
    lora_scale = max(0.0, min(2.0, float(lora_scale)))

    # The scale is part of the pipeline IDENTITY, not a render-time argument:
    # fuse_lora folds the delta into the base weights permanently. Leaving it
    # out of the key would hand back the previously fused pipeline and silently
    # ignore the new scale - the change would appear to do nothing, which is
    # the worst possible way for a tuning knob to fail.
    cache_key = (f"{llm_name}_{pipeline_type}_{controlnet or 'none'}_"
                 f"{lora or 'nolora'}_s{lora_scale:g}")
    if cache_key in pipes:
        return pipes[cache_key]
        
    log_cuda_details_once()

    # Evict other pipelines before loading, on CUDA only.
    #
    # `pipes` previously grew without bound. On a 12GB card that is not a cache,
    # it is a leak: SDXL-Turbo (~7GB) plus SD1.5 (~2GB) already drives the card
    # to thrashing — a load that takes ~20s alone stretched past 240s with a
    # second model resident — and a third would OOM. This service is meant to
    # serve many models, so keep exactly one on the GPU and reload on switch.
    # Reloading from the local cache costs seconds; thrashing costs minutes.
    #
    # On CPU the pipelines live in host RAM and swap, so leave that path alone.
    if DEVICE == "cuda" and pipes:
        evicted = sorted(pipes.keys())
        logger.info(f"Evicting {len(evicted)} pipeline(s) from VRAM before loading "
                    f"'{llm_name}': {evicted}")
        pipes.clear()
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    logger.info(f"Loading '{llm_name}' ({pipeline_type}) on {DEVICE.upper()} ({DTYPE})...")
    try:
        from diffusers import (StableDiffusionXLImg2ImgPipeline, StableDiffusionXLPipeline,
                               StableDiffusionPipeline, StableDiffusionImg2ImgPipeline,
                               StableDiffusionControlNetImg2ImgPipeline,
                               StableDiffusionXLControlNetImg2ImgPipeline, ControlNetModel)

        is_sdxl = _is_sdxl_checkpoint(llm_name)
        want_img2img = pipeline_type == "img2img"

        # ControlNet now works on both families. The checkpoint has to match the
        # UNet it conditions, so swap in the SDXL-trained openpose model when the
        # target turns out to be SDXL - callers pass OPENPOSE_CONTROLNET without
        # knowing which family they will get.
        cn_model = None
        if controlnet and want_img2img:
            cn_repo = controlnet
            if is_sdxl and controlnet == OPENPOSE_CONTROLNET:
                cn_repo = OPENPOSE_CONTROLNET_SDXL
                logger.info(f"'{llm_name}' is SDXL; substituting '{cn_repo}' for the "
                            "SD1.5 openpose checkpoint.")
            logger.info(f"Loading ControlNet '{cn_repo}'...")
            cn_model = ControlNetModel.from_pretrained(
                cn_repo, torch_dtype=DTYPE, cache_dir="/models",
                token=os.environ.get("HF_TOKEN") or None,
            )
        elif controlnet:
            logger.warning(f"Ignoring ControlNet '{controlnet}': only the img2img "
                           f"path conditions on it, and this is '{pipeline_type}'.")

        if is_sdxl and cn_model is not None:
            # SDXL UNet (~5GB fp16) + SDXL ControlNet (~2.5GB) + VAE and two text
            # encoders is roughly 9.5GB against ~11.7GB free. It fits with VAE
            # slicing, but it is the tightest combination this service loads -
            # see the OOM fallback after .to(DEVICE).
            pipeline_class = StableDiffusionXLControlNetImg2ImgPipeline
        elif is_sdxl:
            pipeline_class = StableDiffusionXLImg2ImgPipeline if want_img2img else StableDiffusionXLPipeline
        elif cn_model is not None:
            pipeline_class = StableDiffusionControlNetImg2ImgPipeline
        else:
            # The SD1.5 branch previously ignored pipeline_type and always built
            # a text2img pipeline, so asking for img2img silently returned the
            # wrong class and the `image=` argument was rejected at call time.
            pipeline_class = StableDiffusionImg2ImgPipeline if want_img2img else StableDiffusionPipeline
            
        common = dict(
            torch_dtype=DTYPE,
            cache_dir="/models",
            # `or None` is load-bearing: compose always defines HF_TOKEN, so an
            # unconfigured token arrives as "" rather than being absent. Passing
            # the empty string makes huggingface_hub send an empty credential,
            # which can fail auth on repos that need none at all — SDXL-Turbo is
            # ungated and must work with no token.
            token=os.environ.get("HF_TOKEN") or None,
        )
        if cn_model is not None:
            common["controlnet"] = cn_model

        if not is_sdxl:
            # Disable SD1.5's safety checker.
            #
            # It false-positives badly on pixel art and REPLACES the output with
            # a solid black image rather than raising, so the pipeline reports
            # success and every downstream step happily processes a blank frame:
            #   "Potential NSFW content was detected ... A black image will be
            #    returned instead."
            # That silently produced entirely blank spritesheets. This is a
            # local, single-user service generating game sprites from prompts the
            # operator wrote, so the checker costs correctness and buys nothing.
            # SDXL pipelines ship without one, hence the is_sdxl guard.
            common["safety_checker"] = None
            common["requires_safety_checker"] = False

        # Prefer the fp16 weight variant where the repo publishes one.
        #
        # SDXL-Turbo's default weights are fp32: ~13GB on disk, and the load
        # materialises them in host RAM before casting to fp16. This host gives
        # WSL 11GB, so that swaps and a load that should take seconds ran past a
        # 240s request timeout. The fp16 variant is the same model at half the
        # bytes. Not every repo publishes one, hence the fallback.
        try:
            pipe = pipeline_class.from_pretrained(llm_name, variant="fp16", **common)
            logger.info(f"Loaded '{llm_name}' using the fp16 weight variant.")
        except Exception as variant_err:
            logger.info(f"No fp16 variant for '{llm_name}' ({variant_err.__class__.__name__}); "
                        "falling back to default weights.")
            pipe = pipeline_class.from_pretrained(llm_name, **common)

        if lora:
            # Fuse rather than just load. `load_lora_weights` keeps the adapter
            # as a separate set of tensors consulted on every forward pass;
            # `fuse_lora` folds the delta into the base weights once, which costs
            # nothing at inference and avoids the adapter being silently dropped
            # by pipeline surgery later (ControlNet swaps, VAE config edits).
            #
            # Failure here is NOT fatal: a missing or incompatible LoRA should
            # degrade to the plain base model with a loud warning, not take down
            # a generation. An SDXL LoRA on an SD1.5 base raises here, which is
            # the common mistake - the ranks do not match.
            try:
                # weight_name is mandatory under HF_HUB_OFFLINE=1: diffusers
                # would otherwise ask the Hub which file to take and raise
                # "When using the offline mode, you must specify a
                # `weight_name`" — caught below and downgraded to a warning, so
                # the LoRA silently did not apply and the pixel-art option
                # produced plain SDXL. Resolved from the cache rather than
                # hardcoded, so a new LoRA in the roster needs no code change.
                # A `local:<name>` LoRA is one this machine trained, living in
                # /models/loras as a bare .safetensors rather than a Hub
                # snapshot. diffusers loads it by directory + filename; passing
                # the spec through as a repo id would send it to the Hub, which
                # under HF_HUB_OFFLINE=1 fails and silently degrades to the
                # plain base - the trained style just not applying.
                local_file = local_lora_file(lora)
                if local_file:
                    logger.info(f"Loading trained LoRA '{lora}' from "
                                f"{local_file} onto '{llm_name}'...")
                    pipe.load_lora_weights(
                        os.path.dirname(local_file),
                        weight_name=os.path.basename(local_file),
                    )
                else:
                    lora_kwargs = {}
                    weight_name = local_weight_name(lora)
                    if weight_name:
                        lora_kwargs["weight_name"] = weight_name
                    _wn = " (weights: %s)" % weight_name if weight_name else ""
                    logger.info(f"Loading LoRA '{lora}' onto '{llm_name}'{_wn}...")
                    pipe.load_lora_weights(
                        lora, cache_dir="/models",
                        token=os.environ.get("HF_TOKEN") or None,
                        **lora_kwargs,
                    )
                pipe.fuse_lora(lora_scale=lora_scale)
                logger.info(f"LoRA '{lora}' fused at scale {lora_scale:g}.")
            except Exception as lora_err:
                logger.warning(
                    f"Could not apply LoRA '{lora}' to '{llm_name}': "
                    f"{lora_err.__class__.__name__}: {lora_err}. "
                    "Continuing with the base checkpoint only - output will not "
                    "carry the LoRA's style."
                )

        try:
            pipe.to(DEVICE)
        except torch.cuda.OutOfMemoryError:
            # Only SDXL-plus-ControlNet gets close enough to the card's limit for
            # this to fire (~9.5GB of ~11.7GB free), and it fires as a hard error
            # rather than degrading. Offload streams weights through system RAM
            # instead - much slower, but it produces an image rather than a 500.
            # The WSL memory cap is the real ceiling for this path, not VRAM.
            logger.warning(
                f"'{llm_name}' did not fit in VRAM; retrying with "
                "enable_model_cpu_offload(). Expect a large slowdown."
            )
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            pipe.enable_model_cpu_offload()
        if DEVICE == "cuda":
            # SDXL decode of a 1024px latent spikes VRAM well past the UNet's
            # working set; slicing keeps the peak flat on a 12GB card.
            #
            # diffusers 0.40 removed the pipeline-level `enable_vae_slicing()`
            # in favour of the VAE's own `enable_slicing()`. The old call raised
            # AttributeError INSIDE this try, so the whole load was abandoned and
            # get_sd_pipeline returned None — every SDXL text2img request failed
            # with "Model failed to load" long after the weights had loaded
            # successfully. Prefer the current API, keep the old one for older
            # diffusers, and never let a memory optimisation kill a working load.
            try:
                if hasattr(pipe, "enable_vae_slicing"):
                    pipe.enable_vae_slicing()
                elif getattr(pipe, "vae", None) is not None:
                    pipe.vae.enable_slicing()
            except Exception as slicing_err:
                logger.warning(
                    f"Could not enable VAE slicing ({slicing_err.__class__.__name__}: "
                    f"{slicing_err}); continuing without it. Peak VRAM on decode "
                    "will be higher."
                )

            # SLICING IS NOT WHAT KEEPS THE 1024 DECODE FLAT. The comment above
            # used to say it was, and it is wrong in a way that reads as right.
            #
            # `enable_slicing` splits the **batch** - diffusers' own docstring
            # says "allow larger batch sizes". This service decodes ONE image
            # per call, so at batch size 1 it splits nothing and saves nothing.
            # `enable_tiling` is the spatial one: "allow processing larger
            # images". Only the second addresses a 1024x1024 decode.
            #
            # It matters here because the decode runs in fp32 - `force_upcast`
            # is asserted just below, and must stay, because the SDXL VAE
            # overflows in fp16 and returns BLACK PNGs. fp32 doubles the
            # decoder's activations, and a 1024x1024x128 fp32 intermediate is
            # 512MB on its own. Measured 2026-09-10 across a five-image batch:
            # reserved sat at 6,846 MB between images and spiked to 8,812 MB
            # during one, and that ~2GB step is this decode.
            #
            # Enabling it is NOT enough on its own, which is the trap. The
            # guard in `AutoencoderKL._decode` is
            # `z.shape[-1] > tile_latent_min_size`, and SDXL ships
            # tile_latent_min_size=128 - exactly the latent size of a 1024x1024
            # image. `128 > 128` is false, so the flag alone leaves the decode
            # untiled at the one resolution that needs it. Both thresholds have
            # to come down, and `tile_latent_min_size` is computed in __init__
            # rather than derived from the sample size on read, so setting only
            # the sample-size half silently does nothing.
            #
            # ON by default, and the seam worry was measured rather than
            # assumed. Tiled decode blends overlapping tiles, so the fear is a
            # visible seam on flat-palette pixel art. A/B on the same seed and
            # pipeline, 1024x1024, 2026-09-10:
            #
            #   tiling off  peak reserved 11,588 MB  (decode spike 4,790 MB)  16.9s
            #   tiling on   peak reserved  8,148 MB  (decode spike 1,346 MB)  15.5s
            #
            # 11,588 MB of a 12,287 MB card leaves ~700 MB for the Windows
            # desktop and everything else, which IS the fault this box keeps
            # hitting. And the seam did not appear: mean absolute difference
            # 0.50/255, only 0.19% of pixels differing by more than 8, and -
            # the part that matters - the error at the tile boundary was LOWER
            # than the frame average (0.61 vs 0.93), so it is diffuse numerical
            # noise and not a blend line. A flat grey background is the most
            # revealing case there is for seams, and this frame has one.
            #
            # Set VAE_TILING=0 to turn it off if a future checkpoint does seam.
            # Below 512px output it is inert anyway: the latent never exceeds
            # tile_latent_min_size, so `_decode` takes the untiled path.
            if os.environ.get("VAE_TILING", "1").strip().lower() in ("1", "true", "yes"):
                try:
                    vae = getattr(pipe, "vae", None)
                    if vae is not None:
                        tile_px = int(os.environ.get("VAE_TILE_PX", "512"))
                        vae.tile_sample_min_size = tile_px
                        vae.tile_latent_min_size = max(
                            1, tile_px // (2 ** (len(vae.config.block_out_channels) - 1)))
                        vae.enable_tiling()
                        logger.info("VAE tiling enabled (tile %dpx, latent %d): "
                                    "lower decode peak, at the cost of possible "
                                    "blend seams on flat colour.",
                                    tile_px, vae.tile_latent_min_size)
                except Exception as tiling_err:
                    logger.warning(
                        f"Could not enable VAE tiling ({tiling_err.__class__.__name__}: "
                        f"{tiling_err}); continuing without it."
                    )

            if is_sdxl:
                # The original SDXL VAE overflows in fp16 and decodes to pure
                # black — no exception, just black PNGs, which reads as a broken
                # prompt or a broken GPU. diffusers ships force_upcast=True to
                # run the decode in fp32, but a checkpoint can carry a config
                # that turns it off, so assert it rather than assume.
                vae_cfg = getattr(pipe.vae, "config", None)
                if vae_cfg is not None and not getattr(vae_cfg, "force_upcast", True):
                    logger.warning(
                        "SDXL VAE has force_upcast=False under fp16; re-enabling "
                        "to avoid black images."
                    )
                    pipe.vae.config.force_upcast = True
        pipes[cache_key] = pipe
    except Exception as e:
        logger.error(f"Error loading model '{llm_name}' ({pipeline_type}): {e}")
        return None
    return pipes[cache_key]

# Hot-patch for FLUX.2-klein GGUF support in diffusers
def apply_klein_patch():
    try:
   
        # Define the keys known to be missing in Klein/Pruned Flux models
        KLEIN_MISSING_KEYS = {
            "time_in.in_layer.bias": (256,),
            "time_in.out_layer.bias": (3072,),
            "vector_in.in_layer.weight": (256, 768),
            "vector_in.in_layer.bias": (256,),
            "guidance_in.in_layer.bias": (256,),
            "guidance_in.out_layer.bias": (3072,),
        }

        orig_func = sf_utils.convert_flux_transformer_checkpoint_to_diffusers

        def patched_convert(checkpoint, *args, **kwargs):
            # Inject zeros for missing keys so checkpoint.pop() doesn't crash
            # Use bfloat16 as it's the primary inference dtype for FLUX on CPU
            for key, shape in KLEIN_MISSING_KEYS.items():
                if key not in checkpoint:
                    checkpoint[key] = torch.zeros(shape, dtype=torch.bfloat16)
            return orig_func(checkpoint, *args, **kwargs)

        # Force the patch into the module
        sf_utils.convert_flux_transformer_checkpoint_to_diffusers = patched_convert
        print("FLUX.2-klein compatibility patch is now ACTIVE.", flush=True)
    except Exception as e:
        print(f"Failed to apply FLUX.2-klein patch: {e}", flush=True)

apply_klein_patch()

def get_flux_pipeline(pipeline_type: str = "img2img"):
    llm_name = "flux-2-klein-4b-Q8_0.gguf"
    global pipes
    
    cache_key = f"flux_{pipeline_type}"
    if cache_key in pipes:
        return pipes[cache_key]
        
    # On CUDA use fp16 (see DTYPE above). On CPU keep bfloat16: float32 would
    # need ~23GB, bfloat16 halves it to ~11.5GB — still more than this host's
    # WSL allocation, which is precisely why the GPU path exists.
    dtype = DTYPE if DEVICE == "cuda" else torch.bfloat16

    # Clear cache if memory is tight or model changes
    if len(pipes) > 0:
        logger.info("Clearing pipeline cache to free memory...")
        pipes.clear()
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # flux1-schnell.safetensors contains only the transformer weights.
    # Load the transformer from local safetensors, then build the full pipeline
    # using the cached HuggingFace snapshot for all other components (CLIP, T5, VAE, scheduler).
    safetensors_path = "/models/flux1-schnell.safetensors"
    base_repo = "black-forest-labs/FLUX.1-schnell"
    hf_cache = "/models/models--black-forest-labs--FLUX.1-schnell/snapshots/741f7c3ce8b383c54771c7003378a50191e9efe9"
    logger.info(f"Loading FLUX transformer from: {safetensors_path}")
    try:
        from diffusers import FluxImg2ImgPipeline, FluxPipeline, FluxTransformer2DModel

        pipeline_class = FluxImg2ImgPipeline if pipeline_type == "img2img" else FluxPipeline

        logger.info("Loading FluxTransformer2DModel from local safetensors...")
        transformer = FluxTransformer2DModel.from_single_file(
            safetensors_path,
            torch_dtype=dtype,
            config=hf_cache,
            subfolder="transformer",
        )

        logger.info(f"Assembling full pipeline from cached HF snapshot: {hf_cache}")
        if pipeline_type == "img2img":
            p = FluxImg2ImgPipeline.from_pretrained(
                hf_cache,
                transformer=transformer,
                torch_dtype=dtype,
                local_files_only=True,
            )
        else:
            p = FluxPipeline.from_pretrained(
                hf_cache,
                transformer=transformer,
                torch_dtype=dtype,
                local_files_only=True,
            )
        
        # Tiling + slicing keep VAE peak memory flat on both paths: it is the
        # difference between fitting and OOM on a 12GB card at sheet widths.
        logger.info(f"Stabilizing VAE for {DEVICE.upper()} ({dtype} + tiling + slicing)...")
        p.vae.to(dtype=dtype)
        p.vae.enable_tiling()
        p.vae.enable_slicing()
        
        # CPU Dtype Alignment: Force the ENTIRE pipeline to match the target dtype
        logger.info(f"Strict alignment: Moving entire pipeline to {dtype}...")
        p.transformer.to(dtype=dtype)
        p.text_encoder.to(dtype=dtype)
        if hasattr(p, "text_encoder_2") and p.text_encoder_2:
            p.text_encoder_2.to(dtype=dtype)
        
        # Diagnostic: Verify dtypes of major components
        def get_mod_dtype(mod):
            try:
                # Check first parameter for dtype
                return next(mod.parameters()).dtype
            except:
                return "unknown"
        
        logger.info(f"DIAGNOSTIC - Transformer: {get_mod_dtype(p.transformer)}, "
                    f"VAE: {get_mod_dtype(p.vae)}, "
                    f"TextEncoder1: {get_mod_dtype(p.text_encoder)}")
        
        # LoRA Loading Logic
        lora_path = "/models/flux-spritesheet-lora.safetensors"
        if os.path.exists(lora_path):
            try:
                logger.info(f"Loading LoRA weights from {lora_path}...")
                p.load_lora_weights(lora_path)
                # p.fuse_lora() # Optional: Fuse for a slight speedup if stable
                logger.info("LoRA loaded successfully.")
            except Exception as lora_e:
                logger.warning(f"LoRA loading failed, continuing without it: {lora_e}")

        if DEVICE == "cuda":
            # Do NOT .to("cuda") here. A full FLUX pipeline at fp16 is ~24GB —
            # double this card. enable_model_cpu_offload keeps only the module
            # currently executing (T5, then transformer, then VAE) resident and
            # streams the rest from system RAM. accelerate does the hooking.
            # NOTE: this stages weights through host RAM, so WSL's memory cap is
            # the real ceiling here, not VRAM. See README "WSL2 memory".
            logger.info("Enabling sequential model CPU offload for FLUX on CUDA...")
            p.enable_model_cpu_offload()
        else:
            p.to("cpu")
        pipes[cache_key] = p
        logger.info(f"FLUX pipeline loaded and ready on {DEVICE.upper()}.")
    except Exception as e:
        logger.error(f"Error loading FLUX pipeline: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None
    return pipes[cache_key]


def get_db():
    if not DB_URL:
        return None
    try:
        return psycopg2.connect(DB_URL)
    except Exception as e:
        logger.error(f"DB connection failed: {e}")
        return None

def update_task_record(task_id: str, file_path: str = None, duration_ms: float = 0, 
                       error_msg: str = None, progress_pct: int = None, progress_msg: str = None,
                       image_type: str = None, parent_id: int = None, components: list = None,
                       requested_actions: list = None, seed: int = None, sub_task_ids: list = None):
    conn = get_db()
    if not conn:
        return
    try:
        with conn:
            with conn.cursor() as cur:
                update_fields = []
                values = []
                if file_path is not None:
                    update_fields.append("file_path = %s")
                    values.append(file_path)
                    # A row with an image succeeded, so it must not still carry
                    # an error. Matters because the reaper below writes one on
                    # every restart, and the queue renders error before
                    # file_path — a retried task would come back looking failed.
                    # Guarded: assigning the same column twice in one UPDATE is
                    # a Postgres error, and one caller passes both.
                    if error_msg is None:
                        update_fields.append("error = NULL")
                if duration_ms > 0:
                    update_fields.append("duration_ms = %s")
                    values.append(duration_ms)
                if error_msg is not None:
                    update_fields.append("error = %s")
                    values.append(error_msg)
                if progress_pct is not None:
                    update_fields.append("progress_pct = GREATEST(COALESCE(progress_pct, 0), %s)")
                    values.append(progress_pct)
                if progress_msg is not None:
                    update_fields.append("progress_msg = %s")
                    values.append(progress_msg)
                if image_type is not None:
                    update_fields.append("image_type = %s")
                    values.append(image_type)
                if parent_id is not None:
                    update_fields.append("parent_id = %s")
                    values.append(parent_id)
                if components is not None:
                    update_fields.append("components = %s")
                    values.append(json.dumps(components))
                if requested_actions is not None:
                    update_fields.append("requested_actions = %s")
                    values.append(json.dumps(requested_actions))
                if seed is not None:
                    update_fields.append("seed = %s")
                    values.append(seed)
                if sub_task_ids is not None:
                    update_fields.append("sub_task_ids = %s")
                    values.append(json.dumps(sub_task_ids))
                
                if update_fields:
                    values.append(task_id)
                    cur.execute(
                        f"UPDATE sprite_images SET {', '.join(update_fields)} WHERE task_id = %s",
                        tuple(values)
                    )
    except Exception as e:
        logger.error(f"Could not update record {task_id}: {e}")
    finally:
        conn.close()

def get_core_image_path(parent_id: int):
    conn = get_db()
    if not conn: return None
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT file_path FROM sprite_images WHERE id = %s", (parent_id,))
            row = cur.fetchone()
            return row[0] if row else None
    except Exception as e:
        logger.error(f"Error fetching core image path: {e}")
        return None
    finally:
        conn.close()

def log_stats(task_id, llm_name, clean_prompt, total_steps, start_time, end_time, total_duration_ms):
    try:
        import requests
        tokens = float(len(str(clean_prompt).split()) * 10)
        requests.post(
            "http://stats_collector:8000/v1/internal/log_stats",
            json={
                "model_name": llm_name,
                "prompt_tokens": tokens,
                "completion_tokens": float(total_steps),
                "total_tokens": tokens + float(total_steps),
                "tokens_per_second": float(total_steps) / max(end_time - start_time, 0.001),
                "prompt_eval_ms": 0.0,
                "total_duration_ms": total_duration_ms,
            },
            timeout=2,
        )
    except Exception as e:
        logger.error(f"Could not log stats for {task_id}: {e}")

def _isolate_largest_sprite(arr):
    """Drop every opaque blob except the biggest one.

    SDXL-Turbo runs at guidance 0, so classifier-free guidance is OFF and the
    negative prompt - "multiple characters, group, crowd, twins, clones" and
    all - has no effect whatsoever. It duplicates the subject anyway: a
    generated core came back as one large character ringed by five small copies
    of itself, and step 2 then faithfully carried all six into every animation
    frame. Step-2 tuning was chasing a step-1 defect.

    Prompting cannot fix this on a distilled checkpoint. Geometry can. A sprite
    is one connected shape, so keep the largest connected opaque region and
    delete the rest - deterministic, and independent of the sampler.

    8-connectivity, so a limb or outline joined only diagonally is not severed
    from its own body.
    """
    import numpy as np
    from scipy import ndimage

    opaque = arr[:, :, 3] > 0
    labels, n = ndimage.label(opaque, structure=np.ones((3, 3), dtype=bool))
    if n <= 1:
        return arr

    sizes = ndimage.sum(opaque, labels, range(1, n + 1))
    keep = int(np.argmax(sizes)) + 1
    dropped = int(opaque.sum() - sizes[keep - 1])
    arr[(labels != keep) & opaque] = (0, 0, 0, 0)
    logger.info(f"Isolated main sprite: removed {n - 1} stray blob(s), {dropped} px.")
    return arr


# Deriving a side-facing core, for actions whose skeleton is in profile.
#
# WHY THIS EXISTS. img2img cannot rotate a character - it preserves composition,
# and which way a body faces IS composition. So a profile skeleton over a
# camera-facing core asks for a turn the init image forbids, and 'move right'
# rendered as a front-facing zombie shifting its weight while a walk skeleton
# was ignored. Raising strength far enough to force the turn (0.90+) destroyed
# the character, which is why this went unsolved.
#
# WHAT CHANGED. The IP-Adapter. It was rejected for burning because it
# suppresses anything the reference does not contain - but a rotation ADDS
# nothing. The whole character is present in the reference; only the viewing
# angle differs. So it holds identity at a strength high enough to actually
# turn the body, which is a combination nothing else offered.
#
# Swept strength x adapter scale, judged on the rendered images:
#   ipa 0.0  turns, but degrades into a blob at every strength
#   ipa 0.4  clean profile, character intact          <- chosen
#   ipa 0.7  clings to the front-facing core, will not turn
# Aspect ratio was tried as an automatic "is it in profile" score and is NOT
# reliable - a forward-reaching arm widens the bounds and it ranked ipa 0.4
# worst when ipa 0.4 was visibly best. These values come from looking.
SIDE_CORE_STRENGTH = 0.90
SIDE_CORE_IPA_SCALE = 0.4


VIEW_PROMPTS = {
    "back": "back view seen from directly behind, facing away from the camera, "
            "back of the head, no face, no eyes",
    "right": "strict side view profile, facing right, standing in profile, "
             "head turned right",
    "left": "strict side view profile, facing left, standing in profile, "
            "head turned left",
}


def derive_view_core(pipe, core_rgb, control, base_prompt, seed, view,
                     llm_name=None):
    """Render a profile-facing version of a core, or None if unavailable.

    Returns None rather than raising: a sheet rendered from the front core is
    the previous behaviour, which is worse but not broken, and losing a whole
    generation job over an optional enhancement is the wrong trade.

    Always produced facing RIGHT. A left-facing core is that image mirrored -
    free, and it guarantees the two directions are the same character, which
    two independent generations would not.
    """
    if not getattr(pipe, "_ipa_loaded", False):
        logger.warning("Side-facing core needs the IP-Adapter and it is not "
                       "loaded; falling back to the front core.")
        return None
    # The trained trigger LEADS the derivation prompt when the checkpoint has
    # one, with the descriptive wording kept behind it as reinforcement. This is
    # where a view trigger belongs, and where an earlier attempt got it wrong:
    # applying the trigger to the per-frame prompt instead did nothing visible,
    # because at frame settings (strength 0.75, adapter 0.5) the front init and
    # the adapter outvote it. Derivation runs at 0.90 with a weaker adapter,
    # which is the only place there is enough freedom to turn a body.
    vt = view_trigger(llm_name, view)
    described = VIEW_PROMPTS.get(view, VIEW_PROMPTS["right"])
    view_text = f"{vt}, {described}" if vt else described
    try:
        pipe.set_ip_adapter_scale(SIDE_CORE_IPA_SCALE)
        img = pipe(
            prompt=(f"{view_text}, {base_prompt}, "
                    "single character, full body"),
            negative_prompt=NEGATIVE_FRAME,
            image=core_rgb,
            ip_adapter_image=core_rgb,
            strength=SIDE_CORE_STRENGTH,
            num_inference_steps=30,
            guidance_scale=8.0,
            generator=torch.Generator("cpu").manual_seed(seed),
            control_image=control,
            controlnet_conditioning_scale=CONTROLNET_SCALE,
        ).images[0]
        keyed = remove_background(img, keep_largest=True)
        logger.info(f"Derived '{view}' core"
                    + (f" via trained trigger {vt}" if vt else " by prompt")
                    + f" (strength {SIDE_CORE_STRENGTH}, "
                    f"ip_adapter {SIDE_CORE_IPA_SCALE}); bounds {keyed.getbbox()}.")
        return keyed
    except Exception as e:
        logger.warning(f"Could not derive a '{view}' core ({e}); using the "
                       "front core, so this action will not turn.")
        return None


# strip_ground_patch now lives in pixelate.py and is imported above.
#
# It moved because the 2D conveyor (ADR 0005) needs it OUTSIDE this module:
# importing tasks pulls in celery, psycopg2, torch and a CUDA availability
# check that raises when COMPUTE_DEVICE=cuda is set without a card. pixelate
# depends only on PIL and numpy, so every stage can use it. Behaviour, tuning
# constants and the documented stocky-character gap are unchanged - the
# docstring travelled with the code.


def remove_background(master, tolerance: int = 22, keep_largest: bool = False):
    """Make the background transparent, keeping interior detail intact.

    Only removes background-coloured regions **connected to the image border**.
    The previous implementation matched the background colour globally, which
    punched transparent holes through every matching pixel inside the sprite —
    white teeth, pale clothing and highlights all vanished on a white
    background. Flood-filling from the edge is also the right model for pixel
    art, where hard edges matter and a segmentation network's soft alpha would
    be wrong.

    SUPERSEDED on the CUDA worker (2026-09-29): cutout.py's BiRefNet does the
    cut, with its mask snapped to hard 0/255 edges, because this flood fill
    cannot clear a painted checker, a wall, a scene or an enclosed pocket. What
    follows is the fallback - the API process (no GPU), CUTOUT_ENGINE=floodfill,
    or a segmenter that failed to load.
    """
    if cutout.enabled(DEVICE):
        try:
            import numpy as _np   # `np` is bound later in this function
            out = cutout.cut_out(master)
            if keep_largest:
                arr = _np.asarray(out).copy()
                out = Image.fromarray(_isolate_largest_sprite(arr).astype(_np.uint8),
                                      mode="RGBA")
            return out
        except Exception as e:
            logger.warning("BiRefNet cutout failed (%s); falling back to the "
                           "flood fill", e)
    try:
        master = master.convert("RGBA")
        corners = [(0,0), (master.width-1, 0), (0, master.height-1), (master.width-1, master.height-1)]
        bg_r, bg_g, bg_b = 255, 255, 255

        # Take the colour MOST corners agree on. The old rule took the
        # first corner brighter than a fixed threshold, which silently
        # refused to key a dark background: a black-backed frame fell
        # through to the white default, matched nothing and stayed fully
        # opaque. A majority vote also survives a sprite that happens to
        # reach into one corner, which the first-match rule did not.
        samples = [master.getpixel(c)[:3] for c in corners]
        bg_r, bg_g, bg_b = max(set(samples), key=samples.count)

        # Vectorised with numpy. This was a per-pixel Python loop: 262k iterations
        # for a 512x512 image, running on every generated image and every action
        # strip. On a 4-thread CPU that cost seconds per sprite — immediately
        # after the GPU produced the image in under one. numpy arrives with torch.
        import numpy as np
        from scipy import ndimage

        arr = np.array(master, dtype=np.int16)          # H x W x 4 (RGBA)
        rgb = arr[:, :, :3]
        bg = np.array([bg_r, bg_g, bg_b], dtype=np.int16)

        # Every pixel close enough to the sampled background colour...
        colour_match = np.all(np.abs(rgb - bg) < tolerance, axis=-1)

        # ...but only the regions REACHABLE FROM THE BORDER are background.
        # Interior pixels that happen to share the colour (teeth, pale clothing,
        # highlights on a white background) must survive. 4-connectivity matches
        # how pixel art reads: diagonal-only gaps are not leaks.
        labels, n = ndimage.label(colour_match)
        if n == 0:
            return master

        border = np.concatenate([
            labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]
        ])
        border_labels = np.unique(border[border > 0])
        mask = np.isin(labels, border_labels)

        total_pix = mask.size
        pixels_removed = int(mask.sum())

        if pixels_removed / total_pix > 0.98:
            # Almost everything is border-connected background, which means the
            # corner sample was not background at all (e.g. a full-bleed sprite).
            # Wiping it would return an empty image, so keep the original.
            logger.warning(
                f"Safety trigger: background removal would clear "
                f"{pixels_removed / total_pix:.1%} of pixels. Keeping background."
            )
            return master

        interior_kept = int(colour_match.sum()) - pixels_removed
        if interior_kept:
            logger.info(
                f"Background removed ({pixels_removed / total_pix:.1%}); kept "
                f"{interior_kept} interior pixels matching the background colour."
            )

        arr[mask] = (0, 0, 0, 0)

        if keep_largest:
            arr = _isolate_largest_sprite(arr)

        return Image.fromarray(arr.astype(np.uint8), mode="RGBA")
    except Exception as e:
        logger.error(f"BG removal failed: {e}")
        return master


@celery_app.task(name="tasks.generate_core_task", bind=True)
def generate_core_task(self, prompt: str, llm_name: str = None):
    """A step-1 core, regenerated on a new seed when its background survives.

    A core is the source image of every sprite sheet, so an opaque one carries
    its backdrop into the game. 38 of the last 200 cores (2026-09-29) came out
    under CUTOUT_MIN_CLEAR - painted checkers, scenes, item sheets - with no
    check at all. Each attempt already draws a fresh random seed, so the retry
    is the same lever generate_raw_task uses. Nothing here waits on the caller,
    so the loop is bounded by attempt count only.

    There is deliberately no "prop mode" here. One was built and measured on
    2026-10-21 and made duplication markedly worse; the table in _core_prompt
    has the numbers. A subject that must not be dressed as a character goes
    through /sdapi/v1/txt2img, which rewrites nothing - .ai/specs/prop-concepts/.
    """
    # Was "stabilityai/sdxl-turbo" in the signature. Turbo was dropped by 0002
    # (distilled, guidance 0, every negative prompt a silent no-op) and is not
    # on disk, so that default could only fail. Resolved here rather than in
    # the signature so it tracks the roster instead of import order, and so
    # model_gateway's GATED fallback and this agree. Changed 2026-10-13.
    if llm_name is None:
        llm_name = default_model()
    task_id = self.request.id
    attempts = max(1, ENTITY_CUTOUT_ATTEMPTS)
    result = {}
    for attempt in range(1, attempts + 1):
        # Cooperative cancellation (DELETE /api/tasks/{task_id}, SOMET-749).
        # Checked HERE as well as inside the denoise callback because a
        # `control.revoke` is a broadcast with no persistence: a cancel issued
        # while the worker was down does not stop the task when it comes back,
        # and the Redis flag is what does. It is also the only stop the GGUF
        # path has - that lane's denoise runs in a child process and
        # interrupting it mid-request would mean killing the warm Qwen server
        # and charging the NEXT concept ~60-100s of cold reload.
        if is_cancelled(task_id):
            return _core_cancelled(task_id)
        result = _generate_core_once(self, task_id, prompt, llm_name)
        if result.get("error_kind") != "cutout_failed":
            return result
        logger.info("core %s: background survived the cutout on attempt %d/%d "
                    "(%s); regenerating on a new seed", task_id, attempt,
                    attempts, str(result.get("error"))[:90])
        if attempt < attempts:
            update_task_record(task_id, progress_msg=(
                f"Background did not come off - retrying on a new seed "
                f"({attempt + 1}/{attempts})"))
    msg = (f"{result.get('error')} Tried {attempts} seeds; every one kept its "
           f"background. Reword the subject, or retry.")
    update_task_record(task_id, error_msg=msg)
    return {**result, "error": msg}


def _core_cancelled(task_id: str) -> dict:
    """The result of a core that was cancelled, and the row to match.

    `error_kind: "cancelled"` matters: generate_core_task retries only on
    "cutout_failed", so a cancelled attempt returns straight away instead of
    spending the remaining ENTITY_CUTOUT_ATTEMPTS seeds on a caller that has
    already walked away.
    """
    msg = "Cancelled by request"
    update_task_record(task_id, error_msg=msg, progress_msg="Cancelled")
    logger.info("core %s: cancelled by request", task_id)
    return {"error": msg, "error_kind": "cancelled"}


def _generate_core_once(self, task_id: str, prompt: str, llm_name: str):
    """One core attempt: generate, cut out, check. See generate_core_task."""
    logger.info(f"Task {task_id} generated core with llm {llm_name}")
    if is_gguf(llm_name):
        return _generate_core_gguf(task_id, prompt, llm_name)
    p = get_sd_pipeline(llm_name)
    if not p:
        # "Model failed to load on worker" was the only thing the queue panel
        # ever said, for every cause. The common one by far is that the weights
        # are not in /models at all — archived to cold storage, with
        # HF_HUB_OFFLINE=1 making the fetch impossible — and that is a fact this
        # process can establish and name.
        reason = (unavailable_reason(llm_name)
                  or "the checkpoint is present but did not load; see the worker log")
        msg = f"Could not load '{llm_name}': {reason}"
        logger.error(msg)
        update_task_record(task_id, error_msg=msg)
        return {"error": msg}

    seed = random.randint(0, 10**9)
    generator = torch.Generator("cpu").manual_seed(seed)
    negative = NEGATIVE_SINGLE
    clean_prompt, full_prompt = _core_prompt(prompt, llm_name)

    start_time = time.time()

    # Dynamic parameters based on model type. resolve_sampling_params also drops
    # the negative prompt when guidance is 0 — on a distilled checkpoint there is
    # no classifier-free guidance for it to act through, so the long exclusion
    # list below is inert and would otherwise look like it was being applied.
    is_turbo = any(k in llm_name.lower() for k in DISTILLED_MARKERS)
    num_steps = 4 if is_turbo else 35
    guidance = 0.0 if is_turbo else 9.0
    num_steps, guidance, negative = resolve_sampling_params(
        llm_name, num_steps, guidance, negative
    )

    try:
        update_task_record(task_id, progress_pct=0, progress_msg="Generating core image...", seed=seed)

        def progress_callback(pipe, i, t, callback_kwargs):
            # Raise rather than return: there is no other way out of a
            # diffusers denoise loop. Caught below, where the flag is re-read
            # so a genuine failure is still reported as one. Same shape as
            # _raw_image_sd's callback, which this lane was missing.
            if is_cancelled(task_id):
                raise RuntimeError("Cancelled")
            pct = int((i / num_steps) * 100)
            logger.info(f"  > Core generation progress: {pct}%")
            if i % 1 == 0:
                update_task_record(task_id, progress_pct=pct, progress_msg=f"Generating: {int(pct)}%")
                self.update_state(state="PROGRESS", meta={"pct": pct, "msg": "Generating core image"})
            return callback_kwargs

        img = p(
            full_prompt,
            negative_prompt=negative or None,
            height=512,
            width=512,
            num_inference_steps=num_steps,
            guidance_scale=guidance,
            generator=generator,
            callback_on_step_end=progress_callback
        ).images[0]

    except Exception as e:
        # The callback above raises to escape the loop, so a cancel arrives
        # here looking like a failure. Re-read the flag instead of matching on
        # the message: it is the fact, the string is a symptom.
        if is_cancelled(task_id):
            return _core_cancelled(task_id)
        logger.error(f"Task {task_id} failed: {str(e)}", exc_info=True)
        update_task_record(task_id, error_msg=f"Generation failed: {str(e)}")
        return {"error": str(e)}

    end_time = time.time()
    total_duration_ms = (end_time - start_time) * 1000
    log_stats(task_id, llm_name, clean_prompt, num_steps, start_time, end_time, total_duration_ms)
    return _finish_core(task_id, img, total_duration_ms, seed)


def _core_prompt(prompt: str, llm_name: str):
    """(clean_prompt, full_prompt) for a step-1 core. Shared by every model
    family so a Qwen core and an SDXL core are asked for the same thing."""
    clean_prompt = prompt.replace("PixelartFSS", "").strip().lstrip(",").strip()
    # A core is always cut out. Without this, a user who typed "transparent
    # background" skipped the plain-white default below (it contains the word
    # "background") and got the painted checker. See rewrite_transparency.
    clean_prompt = rewrite_transparency(clean_prompt)[0]

    # Strictly aligned prefix: "PixelartFSS, idle front,"
    # Duplicate suppression lives HERE, in the positive prompt, and is worded
    # as an assertion rather than a negation.
    #
    # This checkpoint is distilled and runs at guidance 0, so classifier-free
    # guidance is off and the negative prompt does nothing whatsoever. The old
    # prompt tried to compensate by stating the exclusions positively - "lone
    # character, no duplicates, one standalone character" - and that backfired
    # twice over. A text encoder cannot apply "no"; the token "duplicates"
    # simply lands in the conditioning. And "PixelartFSS" is a trigger word for
    # the SD1.5 sheet checkpoint, not for this one, where it reads as generic
    # sprite-sheet flavouring and invites a grid.
    #
    # It produced cores that were a crowd: one large character ringed by five
    # to nine smaller copies, sometimes touching it, which then defeated
    # _isolate_largest_sprite too - a crowd that overlaps is one blob.
    #
    # Measured over three seeds, share of opaque pixels in the main figure:
    #   old prompt   99.9 / 93.2 / 99.8 %, with up to 44 stray regions
    #   this prompt  100 / 100 / 100 %, and clean across 8 varied subjects
    #
    # Raising guidance to 2.0-3.5 also fixes the duplication, by making the
    # negative prompt work at all - but it visibly flattens the pixel art,
    # posterising faces and detail, and costs 2-3x the steps. Not worth it when
    # the prompt alone does the job at 4 steps.
    background = ("" if "background" in clean_prompt.lower()
                  else ", plain white background")
    trigger = CORE_TRIGGERS.get((llm_name or "").strip().lower())
    if trigger:
        logger.info(f"Using trigger '{trigger}' for '{llm_name}'.")

    # DO NOT SOFTEN "one character alone" FOR NON-CHARACTER SUBJECTS.
    #
    # It reads like scaffolding that only suits humanoids - a crate has no body
    # and does not stand - and a "prop mode" that dropped it was built and
    # measured on 2026-10-21. It made things markedly worse. Same subject ("a
    # tall dense dark green pine tree"), same model (SDXL + nerijs), same 12
    # fixed seeds, counting frames that came back as a forest or a contact
    # sheet instead of one subject:
    #
    #   one character alone, full body, standing      2-3 / 12   <- this
    #   a single X alone                                7 / 12
    #   one object alone, whole object in frame         7 / 12
    #   one object alone, full body, upright            6 / 12
    #
    # The token "character" is itself carrying the isolation. Every
    # substitution lost it and the frame filled with trees, which is the same
    # duplication failure the note above records being fixed by this wording in
    # the first place.
    #
    # The motivating complaint - a prop prompt coming back with a small person
    # at its base - did NOT reproduce in those 48 generations. It is real (it
    # arrived with a sample image), but it is not a reliable consequence of
    # this wording, so it cannot be measured away here. For a subject that must
    # not be dressed as a character, use /sdapi/v1/txt2img, which rewrites
    # nothing: .ai/specs/prop-concepts/.
    full_prompt = (f"{trigger + ', ' if trigger else ''}"
                   f"a single {clean_prompt}, one character alone, full body, "
                   f"standing, centered, pixel art sprite, 16-bit, sharp focus"
                   f"{background}")
    return clean_prompt, full_prompt


# Expected wall clock of one Qwen core, for the long-job flag and Retry-After:
# encode ~35s + transformer load 20-59s (warm/cold file cache) + 20 steps x
# 7.33s + decode. End to end through the worker: 257.6s cold. Measured
# 2026-09-28 (decisions/0012); override if the quant or step count changes.
QWEN_CORE_EXPECTED_S = float(os.environ.get("QWEN_CORE_EXPECTED_S", "260"))
# The Q2_K + Lightning-8 variant: encode ~35s + placement 51s + 24s denoise +
# decode, cold (decisions/0012 2b). Separate so its busy window is honest.
QWEN_FAST_EXPECTED_S = float(os.environ.get("QWEN_FAST_EXPECTED_S", "130"))

# Progress bands for the queue panel. Denoising is ~65% of the wall clock.
_QWEN_BANDS = {"encode": (2, 15), "load": (15, 25), "denoise": (25, 88)}
_QWEN_PROGRESS = re.compile(r"^PROGRESS (\w+) (\d+) (\d+)$")

# Wall-clock ceilings per stage, several times the measured cold figures
# (encode 35s; load 59s + denoise 157s). The worker is --pool=solo: a child
# that hangs - a stalled CUDA call, a stuck read - would otherwise hold every
# later job, images, tiles and audio alike, until someone noticed.
QWEN_STAGE_TIMEOUT_S = {
    "encode": float(os.environ.get("QWEN_ENCODE_TIMEOUT_S", "300")),
    "denoise": float(os.environ.get("QWEN_DENOISE_TIMEOUT_S", "900")),
}

# Free VRAM the Qwen core needs before it starts: measured peak 9.55 GiB
# (9,779 MiB) with the transformer resident, plus a little. Checked AFTER the
# SDXL eviction, so what is missing belongs to another tenant. It is NOT
# "usually the llama.cpp model, resident for --sleep-idle-seconds 120", as this
# said until 2026-11-02: that lane is retired, and the holder that actually
# fires is the persistent Qwen child's own post-reply park. _wait_free_vram.
QWEN_MIN_FREE_MB = int(os.environ.get("QWEN_MIN_FREE_MB", "10000"))
# How long to WAIT for that much before refusing, and what to tell the caller
# when the wait runs out. The number above was being READ seconds before it
# was true - see _wait_free_vram for the measurement.
QWEN_VRAM_WAIT_S = float(os.environ.get("QWEN_VRAM_WAIT_S", "30"))
QWEN_VRAM_RETRY_S = int(os.environ.get("QWEN_VRAM_RETRY_S", "60"))


def _run_qwen_stage(task_id: str, argv: list, label: str) -> str | None:
    """Run one qwen_t2i.py stage as a subprocess. Returns an error or None.

    A subprocess, not an import: the encoder and the transformer must never
    share a process (qwen_t2i.py docstring), and process exit is the only VRAM
    release that is guaranteed complete - the worker's own CUDA context stays
    clean for the next SDXL job.
    """
    import subprocess
    import threading
    cmd = [sys.executable, os.path.join(os.path.dirname(__file__), "qwen_t2i.py")] + argv
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    limit = QWEN_STAGE_TIMEOUT_S.get(argv[0], 900.0)
    timed_out = threading.Event()

    def _kill():
        timed_out.set()
        proc.kill()   # closes stdout, which ends the read loop below

    watchdog = threading.Timer(limit, _kill)
    watchdog.daemon = True
    watchdog.start()
    tail: list = []
    try:
        return _read_qwen_stage(task_id, proc, label, tail, timed_out, limit)
    finally:
        watchdog.cancel()


def _read_qwen_stage(task_id, proc, label, tail, timed_out, limit):
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        if _qwen_progress_line(task_id, line, label):
            continue
        # Progress bars and warnings are noise; keep the tail for the error.
        tail.append(line)
        del tail[:-15]
        if line.startswith(("[", "DONE", "Traceback")) or "Error" in line:
            logger.info("qwen %s: %s", label, line)
    rc = proc.wait()
    if timed_out.is_set():
        return (f"Qwen {label} stage killed after {limit:.0f}s with no result "
                f"- treated as hung. Last output: " + " | ".join(tail[-4:]))
    if rc == 0:
        return None
    err = f"Qwen {label} stage failed (exit {rc}): " + " | ".join(tail[-6:])
    # The child owns its own CUDA context, so a fault there never reached the
    # worker's breaker. Same signatures, same response: stop sending work and
    # let the half-open probe decide. An OOM that reads like a fault ("device
    # not ready") costs one cooldown - cheap next to a retry storm on a card
    # that really did fault.
    if is_cuda_fault(RuntimeError("\n".join(tail))):
        logger.error("Qwen %s stage hit a CUDA fault signature; tripping the "
                     "breaker.", label)
        trip_gpu_breaker(RuntimeError(err))
    return err


# --- The persistent Qwen process (qwen_server.py, decisions/0012 "2c") --------
#
# One child of this worker holds the fast variant's encoder and transformer in
# host RAM (~17 GiB) and serves requests in ~36-46 s instead of ~100-110 s of
# fresh subprocesses. It parks everything in RAM after each reply, so the card
# is free between requests; the gateway stops it on any switch away
# (_gateway_switch), and it exits by itself after QWEN_SERVER_IDLE_S. The
# worker is --pool=solo, so one request at a time - no locking needed.
QWEN_SERVER_READY_S = float(os.environ.get("QWEN_SERVER_READY_S", "420"))
QWEN_SERVER_REQUEST_S = float(os.environ.get("QWEN_SERVER_REQUEST_S", "300"))
QWEN_WARM_EXPECTED_S = float(os.environ.get("QWEN_WARM_EXPECTED_S", "60"))
_qwen_srv = {"proc": None, "model": None}


def _qwen_server_alive(model: str | None = None) -> bool:
    p = _qwen_srv["proc"]
    return (p is not None and p.poll() is None
            and (model is None or _qwen_srv["model"] == model))


def _qwen_server_stop(reason: str) -> None:
    """Stop the child and free its RAM. Safe to call when none is running."""
    p = _qwen_srv["proc"]
    _qwen_srv["proc"], _qwen_srv["model"] = None, None
    if p is None or p.poll() is not None:
        return
    logger.info("qwen server: stopping (%s)", reason)
    try:
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.wait(timeout=15)
    except Exception:
        p.kill()
        p.wait()


def _qwen_read(proc, limit: float, until: str, task_id: str | None, label: str):
    """Read child lines until one starts with `until`; (line, None) or
    (None, error). A watchdog kills a child that goes silent past `limit` -
    the same rule as _run_qwen_stage, for the same solo-worker reason."""
    import threading
    fired = threading.Event()

    def _kill():
        fired.set()
        proc.kill()

    dog = threading.Timer(limit, _kill)
    dog.daemon = True
    dog.start()
    tail: list = []
    try:
        for line in proc.stdout:
            line = line.rstrip()
            if line.startswith(until):
                return line, None
            if task_id and _qwen_progress_line(task_id, line, label):
                continue
            if line:
                tail.append(line)
                del tail[:-8]
    finally:
        dog.cancel()
    why = f"no {until} within {limit:.0f}s" if fired.is_set() else "exited"
    return None, f"qwen server {why}: " + " | ".join(tail[-4:])


def _qwen_server_ensure(llm_name: str) -> str | None:
    """Start the child for `llm_name` unless it is already serving it.
    Returns an error string, or None when it is READY."""
    import subprocess
    if _qwen_server_alive(llm_name):
        return None
    _qwen_server_stop(f"switching it to {llm_name}")
    lora = gguf_lora(llm_name)
    cmd = [sys.executable, os.path.join(os.path.dirname(__file__), "qwen_server.py"),
           "--gguf", gguf_file(llm_name)]
    if lora:
        cmd += ["--lora-repo", lora["repo"], "--lora-weight", lora["weight"]]
    started = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1,
                            env={**os.environ,
                                 "QWEN_SERVER_PARENT": str(os.getpid())})
    line, err = _qwen_read(proc, QWEN_SERVER_READY_S, "READY", None, "starting")
    if err:
        proc.kill()
        proc.wait()
        return err
    _qwen_srv["proc"], _qwen_srv["model"] = proc, llm_name
    logger.info("qwen server: ready for %s in %.1fs", llm_name,
                time.time() - started)
    return None


def _qwen_server_request(task_id, llm_name, prompt, negative, seed, png):
    """One image through the child. Returns None, or an error string - after
    which the child is stopped, so the next request starts clean."""
    err = _qwen_server_ensure(llm_name)
    if err:
        return err
    lora = gguf_lora(llm_name) or {}
    req = {"prompt": prompt, "negative": negative or "", "seed": int(seed),
           "png": png, "steps": lora.get("steps", 8), "cfg": lora.get("cfg", 1.0)}
    proc = _qwen_srv["proc"]
    try:
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
    except Exception as e:
        _qwen_server_stop(f"write failed: {e}")
        return f"qwen server write failed: {e}"
    line, err = _qwen_read(proc, QWEN_SERVER_REQUEST_S, "RESULT", task_id,
                           "loading model")
    if err:
        _qwen_server_stop(err)
        return err
    res = json.loads(line[len("RESULT "):])
    if not res.get("ok"):
        # A refusal (VRAM) leaves a healthy child; anything else restarts it.
        if "not enough free VRAM" not in res.get("error", ""):
            _qwen_server_stop(res.get("error", "request failed"))
        return res.get("error", "qwen server request failed")
    logger.info("qwen server: %s", res.get("timings"))
    return None


def _qwen_progress_line(task_id: str, line: str, label: str) -> bool:
    """Turn a `PROGRESS <stage> <i> <n>` line into queue-panel progress.
    True if the line was one."""
    m = _QWEN_PROGRESS.match(line)
    if not (m and m.group(1) in _QWEN_BANDS):
        return False
    lo, hi = _QWEN_BANDS[m.group(1)]
    i, n = int(m.group(2)), max(int(m.group(3)), 1)
    msg = (f"Qwen: denoising step {i}/{n}" if m.group(1) == "denoise"
           else f"Qwen: {label}")
    update_task_record(task_id, progress_pct=int(lo + (hi - lo) * i / n),
                       progress_msg=msg)
    return True


def _card_holder() -> str:
    """What is on the card, named from this worker's own bookkeeping.

    Everything that can hold this card is either this process or a child of
    it, so a refusal has no reason to guess. The old text named
    "llm-server's chat model, which unloads after 2 idle minutes" whatever was
    actually resident - a line written for the retired `llm_engine` lane and
    its `--sleep-idle-seconds 120`. It cost the something2 session a morning
    hunting a second Qwen process that does not exist (2026-11-02): both
    txt2img calls go to this one solo worker and this one persistent child.
    """
    import brain_engine
    who = []
    if _qwen_server_alive():
        who.append(f"this worker's persistent Qwen child "
                   f"({_qwen_srv['model']}), which moves the transformer and "
                   f"VAE back to host RAM in the seconds after each image")
    if brain_engine.alive():
        who.append("llama-server's chat model (the brain), a child of this "
                   "worker")
    if pipes:
        who.append("resident diffusers pipeline(s): " + ", ".join(sorted(pipes)))
    return "; ".join(who) or ("nothing this worker knows of - the driver may "
                              "still be reclaiming a freed allocation")


def _wait_free_vram(need_mb: int, limit_s: float, label: str,
                    probe=None, sleep=time.sleep):
    """Poll until `need_mb` is free, up to `limit_s`. Returns
    (free_bytes, total_bytes, waited_s) - still short means the caller refuses.

    WHY A WAIT AND NOT A REFUSAL. The persistent child writes RESULT and only
    THEN moves the transformer and VAE off the card (qwen_server's
    `_park_denoiser`, off the request path on purpose). That transfer costs
    about what the placement it undoes costs - `place_s` measures 2.3-3.4 s -
    and a caller that sends its next image straight away arrives in the middle
    of it.

    Measured 2026-11-02 in sprite_worker's log: every refusal that day landed
    **1.2-3.4 s after a SUCCESS**, reading 9.0-9.1 GiB free against the
    9.8 GiB this path wants, while the same card idle reads 10.98 GiB free.
    Nothing else held it. The check was right about the number and wrong about
    the moment, and something2 lost 2-4 minutes per art batch to it.

    The child cannot race itself - it reads the next request only after the
    park returns - so this is the PARENT's check, and waiting is the whole
    fix. A real holder (a brain that will not die, another tenant) still
    refuses, just `limit_s` later and with a Retry-After a caller can obey.

    `probe` and `sleep` are injected so scripts/test-qwen-vram-wait.py can
    replay those numbers without a card.
    """
    probe = probe or torch.cuda.mem_get_info
    need, started, told = need_mb * 2 ** 20, time.time(), False
    while True:
        free, total = probe()
        waited = time.time() - started
        if free >= need or waited >= limit_s:
            # Always, not only after a wait. The MARGIN is what the
            # 2026-11-02 diagnosis was missing: the gate logged a number only
            # when it refused, so nobody could see 10.98 GiB on a quiet card
            # against 9.0 GiB one second after an image. One line per request.
            logger.info("%s: %.2f GiB of %.1f free, needs %.1f%s", label,
                        free / 2 ** 30, total / 2 ** 30, need / 2 ** 30,
                        f" (waited {waited:.1f}s)" if told else "")
            try:
                model_gateway.note_card(free // 2 ** 20, total // 2 ** 20,
                                        _card_holder())
            except Exception as e:
                logger.debug("%s: could not publish the card reading: %s",
                             label, e)
            return free, total, waited
        if not told:
            logger.info("%s: %.1f GiB free of %.1f, needs %.1f - waiting up "
                        "to %.0fs. Holding the card: %s", label,
                        free / 2 ** 30, total / 2 ** 30, need / 2 ** 30,
                        limit_s, _card_holder())
            told = True
        sleep(0.25)


def _qwen_image(task_id: str, prompt: str, negative: str, llm_name: str,
                seed: int, job_label: str):
    """One Qwen-Image picture, as (RGB image, None) or (None, error dict).

    Shared by the UI's core path and the A1111 facade. Neither availability
    nor the breaker is checked here - both callers do that first. The prompt
    goes in exactly as given; styling it is the caller's decision.
    """
    work = f"/tmp/qwen_t2i/{task_id}"
    os.makedirs(work, exist_ok=True)
    embeds, raw_png = f"{work}/embeds.pt", f"{work}/raw.png"

    # The resident SDXL pipeline would leave the subprocess ~6.8 GB short.
    _evict_pipelines(f"a {job_label}")
    release_vram_cache(job_label)

    # Refuse rather than spend a minute on encode + load - but WAIT first,
    # because the commonest reason this is short is the PREVIOUS image's own
    # park still in flight. _wait_free_vram carries the measurement.
    if torch.cuda.is_available():
        free, total, waited = _wait_free_vram(QWEN_MIN_FREE_MB,
                                              QWEN_VRAM_WAIT_S,
                                              f"Task {task_id}")
        if free < QWEN_MIN_FREE_MB * 2 ** 20:
            # "Not enough free VRAM" and "holds the card" are LOAD-BEARING.
            # something2's art and audio drains classify a busy card by
            # matching both, and three answers they cannot classify stop a
            # batch as "provider looks down". An earlier draft of this line
            # said "Holding the card:" and would have broken them (caught
            # 2026-11-02 before it reached them). Changing either phrase is a
            # contract change - scripts/test-qwen-vram-wait.py asserts them.
            msg = (f"Not enough free VRAM for Qwen-Image: {free / 2**30:.1f} GiB "
                   f"free of {total / 2**30:.1f}, needs "
                   f"{QWEN_MIN_FREE_MB / 1024:.1f} GiB, after waiting "
                   f"{waited:.0f}s for it. Another process holds the card: "
                   f"{_card_holder()}. Retry after {QWEN_VRAM_RETRY_S}s.")
            logger.error("Task %s refused: %s", task_id, msg)
            return None, {"error": msg, "error_kind": "vram_busy",
                          "retry_after_s": QWEN_VRAM_RETRY_S}

    # A `+lightning8` value carries its own steps/CFG/LoRA (core_models
    # GGUF_LORAS); without one, qwen_t2i.py runs its benched 20 steps / CFG 4.
    lora = gguf_lora(llm_name)
    extra = (["--lora-repo", lora["repo"], "--lora-weight", lora["weight"],
              "--steps", str(lora["steps"]), "--cfg", str(lora["cfg"])]
             if lora else [])
    served = persistent_qwen(llm_name)
    mark_long_job(job_label,
                  (QWEN_WARM_EXPECTED_S if _qwen_server_alive(llm_name)
                   else QWEN_FAST_EXPECTED_S) if served
                  else QWEN_FAST_EXPECTED_S if lora else QWEN_CORE_EXPECTED_S)
    try:
        if served:
            err = _qwen_server_request(task_id, llm_name, prompt, negative,
                                       seed, raw_png)
            if not err:
                return Image.open(raw_png).convert("RGB"), None
            if "not enough free vram" in err.lower():
                # The child's OWN check, and it is the well-timed one: taken
                # after the child parked its encoder, and the child reads a
                # request only once the previous park returned. The
                # per-request path below would meet the same wall ~100 s
                # later, so answer now with a header the caller can obey.
                logger.error("Task %s refused by the Qwen child: %s", task_id,
                             err)
                return None, {"error": err, "error_kind": "vram_busy",
                              "retry_after_s": QWEN_VRAM_RETRY_S}
            # The per-request path below still works without the child; a
            # failed child costs this request the old ~100 s, not an error.
            logger.warning("Task %s: persistent Qwen failed (%s); falling back "
                           "to per-request subprocesses", task_id, err)
        err = _run_qwen_stage(task_id, ["encode", "--prompt", prompt,
                                        "--negative", negative or "",
                                        "--out", embeds], "encoding prompt")
        if not err:
            err = _run_qwen_stage(task_id, ["denoise", "--embeds", embeds,
                                            "--gguf", gguf_file(llm_name),
                                            "--png", raw_png,
                                            "--seed", str(seed)] + extra,
                                  "loading model")
        if err:
            logger.error("Task %s failed: %s", task_id, err)
            return None, {"error": err}
        return Image.open(raw_png).convert("RGB"), None
    finally:
        clear_long_job()
        for f in (embeds, raw_png):
            try:
                os.remove(f)
            except OSError:
                pass


def _generate_core_gguf(task_id: str, prompt: str, llm_name: str):
    """Step-1 core from a GGUF image model (Qwen-Image-2512). decisions/0012."""
    reason = unavailable_reason(llm_name)
    if reason:
        msg = f"Could not load '{llm_name}': {reason}"
        logger.error(msg)
        update_task_record(task_id, error_msg=msg)
        return {"error": msg}

    # Same gate SD jobs pass through in _generate_raw_once: never start a 4
    # minute job on a card the breaker says is faulted.
    refusal = _gpu_breaker_admit()
    if refusal:
        update_task_record(task_id, error_msg=refusal["error"])
        return refusal

    seed = random.randint(0, 10**9)
    clean_prompt, full_prompt = _core_prompt(prompt, llm_name)

    start_time = time.time()
    update_task_record(task_id, progress_pct=1, seed=seed,
                       progress_msg="Qwen: freeing the card...")
    img, err = _qwen_image(task_id, full_prompt, NEGATIVE_SINGLE, llm_name,
                           seed, "Qwen-Image core")
    if err:
        update_task_record(task_id, error_msg=f"Generation failed: {err['error']}")
        return err

    end_time = time.time()
    total_duration_ms = (end_time - start_time) * 1000
    lora = gguf_lora(llm_name)
    log_stats(task_id, llm_name, clean_prompt,
              lora["steps"] if lora else int(os.environ.get("QWEN_T2I_STEPS", "20")),
              start_time, end_time, total_duration_ms)
    return _finish_core(task_id, img, total_duration_ms, seed)


def _finish_core(task_id: str, img, total_duration_ms: float, seed: int):
    """Background removal, ground-patch strip, save, and close the task row.
    Model-independent - every step-1 path ends here."""
    update_task_record(task_id, progress_pct=90, progress_msg="Finalizing: Removing background...")
    # keep_largest: a core MUST be a single character. See the note in
    # _isolate_largest_sprite - on a distilled checkpoint the negative
    # prompt cannot enforce that, so the geometry does.
    img = remove_background(img, keep_largest=True)
    # After the background key, because the patch has to be a distinct alpha
    # shape before its width can be measured against the body's. The negative
    # prompt asks step 1 not to draw ground at all; this catches the times it
    # does anyway, so a core is clean the moment it is saved rather than being
    # repaired on every sheet that later uses it.
    img = strip_ground_patch(img)

    # Refuse a core whose background survived; generate_core_task retries on a
    # new seed. Everything below CUTOUT_MIN_CLEAR in the last 200 cores was
    # broken (checkers, scenes, sheets - looked at, 2026-09-29), so the floor
    # has no false alarms there. It does NOT catch everything: scenes and
    # walls also sit at 26-42%, next to legit frame-filling subjects - that
    # needs a segmenter, not a threshold (.ai/specs/transparent-cutouts/).
    import numpy as _np
    clear = float((_np.asarray(img.convert("RGBA"))[..., 3] < 128).mean())
    if clear < CUTOUT_MIN_CLEAR:
        return {"error": (f"core background did not come off: only "
                          f"{clear * 100:.1f}% transparent (floor "
                          f"{CUTOUT_MIN_CLEAR * 100:.0f}%)."),
                "error_kind": "cutout_failed"}

    # Smart Aspect Ratio Detection:
    # If the model natively generates a 4x1 animation sequence, strip out Frame 1.
    # Otherwise, if it produces a square character image, do not crop.
    width, height = img.size
    if width > (height * 3.5):
        logger.info(f"Detected 4x1 sheet ({width}x{height}). Cropping first frame as core.")
        frame_width = width // 4
        core_crop = img.crop((0, 0, frame_width, height))
    else:
        logger.info(f"Detected square core ({width}x{height}). No cropping needed.")
        core_crop = img
    
    filename = f"core_{uuid.uuid4().hex[:12]}.png"
    filepath = os.path.join(IMAGES_DIR, filename)
    os.makedirs(IMAGES_DIR, exist_ok=True)
    core_crop.save(filepath, format="PNG")

    update_task_record(task_id, file_path=filepath, duration_ms=total_duration_ms, 
                       error_msg=None, progress_pct=100, progress_msg="Complete", image_type="core", seed=seed)

    return {"status": "success", "url": f"/images/{filename}", "duration_ms": total_duration_ms }

@celery_app.task(name="tasks.generate_spritesheet_task", bind=True)
def generate_spritesheet_task(self, parent_id: int, actions: list, llm_name: str, frame_width: int, frame_height: int, motion_steps: int):
    task_id = self.request.id
    sheet_start = time.time()
    logger.info(f"Task {task_id} generating sheet with {llm_name}, actions: {actions}")
    
    update_task_record(task_id, progress_pct=5, progress_msg="Loading context...")
    
    # Fetch Core Image
    core_path = get_core_image_path(parent_id)
    core_img = None
    if core_path and os.path.exists(core_path):
        # Composite onto WHITE before dropping the alpha channel.
        # .convert("RGB") on an RGBA sprite maps every transparent pixel to
        # BLACK. img2img therefore started from a black-backed character,
        # produced black-backed frames, and remove_background could not key
        # them (it will not treat a dark corner as background) - so the
        # finished sheet came back 100% opaque with a black background, and
        # every frame was unusable as a sprite.
        core_img = Image.open(core_path)
        # Before anything else measures this image. The ground patch is part of
        # the sprite's alpha, so leaving it in would put core_box - and with it
        # the pose skeleton, and the crop applied to every frame - around the
        # character PLUS its dirt, scaling the character down to make room for
        # something that should not be there.
        if core_img.mode in ("RGBA", "LA", "P"):
            core_img = strip_ground_patch(core_img.convert("RGBA"))
        # Keep the sprite's own alpha bounds before compositing flattens them.
        # The pose skeleton is fitted to this box so it lands on the character
        # rather than on the middle of the canvas; a skeleton centred while the
        # sprite sits low and left conditions for a second, differently placed
        # figure, and the frame comes back with two of them.
        core_box = None
        if core_img.mode in ("RGBA", "LA", "P"):
            core_box = core_img.convert("RGBA").getbbox()
        if core_img.mode in ("RGBA", "LA", "P"):
            core_img = core_img.convert("RGBA")
            core_img = Image.alpha_composite(
                Image.new("RGBA", core_img.size, (255, 255, 255, 255)), core_img
            )
        core_img = core_img.convert("RGB")
    else:
        err = "Parent core image not found"
        logger.error(err)
        update_task_record(task_id, error_msg=err)
        return {"error": err}
        
    conn = get_db()
    parent_prompt = ""
    parent_seed = random.randint(0, 10**9)
    if conn:
        with conn.cursor() as cur:
            cur.execute("SELECT prompt, seed FROM sprite_images WHERE id = %s", (parent_id,))
            row = cur.fetchone()
            if row:
                parent_prompt, _seed = row
                if _seed: parent_seed = _seed
        conn.close()

    clean_prompt = parent_prompt.replace("PixelartFSS", "").strip().lstrip(",").strip()
    base_prompt = f"{clean_prompt}, flat solid white background, high quality pixel art, 16-bit, sharp focus" if "background" not in clean_prompt.lower() else f"{clean_prompt}, high quality pixel art, sharp focus"
    
    # Thread count is set once at import from the actual core count; hardcoding
    # 12 here oversubscribed this 4-thread host and is a no-op on CUDA.
    logger.info(f"Task started on {DEVICE.upper()} (torch threads: {torch.get_num_threads()}).")
    
    # Step 2 runs through get_sd_pipeline, not get_flux_pipeline.
    #
    # The FLUX path cannot load on a clean machine: it expects
    # /models/flux1-schnell.safetensors plus a hardcoded HF snapshot hash, while
    # models.txt downloads flux-2-klein-4b-Q8_0.gguf. Neither is wired to the
    # other, so this step had no working pipeline at all.
    #
    # Measured alternative: Onodofthenorth/SD_PixelArt_SpriteSheet_Generator
    # renders the SAME character consistently across a 4-frame row in ~7s, which
    # is exactly what this step needs. Frame-to-frame identity is the hard part
    # of sprite animation, and SDXL-Turbo cannot do it.
    # One pipeline for the whole sheet, ControlNet included if ANY requested
    # action has a pose cycle. Loading a posed and an unposed pipeline would
    # make them evict each other on a 12GB card - see get_sd_pipeline - and a
    # sheet of four actions would then reload the checkpoint four times.
    # Unposed actions run through the same pipeline with a blank control image
    # and conditioning scale 0, which is exactly plain img2img.
    use_pose = any(poses.cycle_for(a) for a in actions)
    if use_pose:
        logger.info("Pose cycles found; loading ControlNet for per-frame pose.")
    p = get_sd_pipeline(llm_name, pipeline_type="img2img",
                        controlnet=OPENPOSE_CONTROLNET if use_pose else None)

    # Same "load it only if some action wants it" rule as ControlNet above. The
    # adapter drags in a CLIP image encoder that stays resident in VRAM beside
    # the checkpoint, so a sheet of actions that all leave ip_adapter_scale unset
    # should never pay for it.
    # Also required by derive_side_core, which is the only thing that lets a
    # profile action actually turn - so a sheet containing one needs the adapter
    # whether or not that action sets ip_adapter_scale for its own frames.
    needs_side = any((action_entry(a).get("view") or "front") != "front"
                     for a in actions)
    ipa_active = False
    if needs_side or any((action_entry(a)["ip_adapter_scale"] or 0.0) > 0
                         for a in actions):
        ipa_active = ensure_ip_adapter(p)
    elif getattr(p, "_ipa_loaded", False):
        # A previous sheet on this cached pipeline turned it on. Unload rather
        # than just zeroing the scale: once the adapter is attached, the UNet
        # expects image embeds on every call, and this sheet will not be
        # passing any. Zero scale would leave that mismatch in place and the
        # first frame would fail inside diffusers rather than here. Unloading
        # also hands the image encoder's VRAM back.
        try:
            p.unload_ip_adapter()
            p._ipa_loaded = False
            logger.info("IP-Adapter unloaded; no action in this sheet uses it.")
        except Exception as e:
            logger.warning(f"Could not unload IP-Adapter: {e}")
    if not p:
        update_task_record(task_id, error_msg=f"Pipeline '{llm_name}' failed to load")
        return {"error": f"Pipeline '{llm_name}' failed to load"}

    check_prompt_length(p, NEGATIVE_FRAME, "NEGATIVE_FRAME")

    # img2img derives output size from the input image; StableDiffusionImg2ImgPipeline
    # takes no width/height. Resize the core to the full strip up front so the
    # model composes across the whole row rather than one frame.
    # Resize to ONE FRAME, preserving the core's aspect ratio.
    #
    # Do not resize to the full strip (frame_width * motion_steps). img2img
    # starts from this image, so a 512x512 core squashed into 512x128 hands the
    # model a 4:1 smear and it denoises from garbage — the output was
    # consistent across frames and consistently unrecognisable. Each frame is
    # generated separately from the undistorted core instead.
    #
    # Generate at the model's NATIVE resolution, then downscale to the sprite
    # frame size afterwards. Do not generate directly at frame_width/height.
    #
    # SD1.5 is trained at 512x512. At a 128x128 request the latent is 16x16,
    # far below what the UNet can work with, and the output is RGB noise — not
    # a poor sprite, actual static. SDXL has the same problem below ~512.
    # Downscaling a good 512px render to 128px is also simply better for pixel
    # art than asking the model for a tiny image.
    GEN_SIZE = 512
    core_frame = core_img.resize((GEN_SIZE, GEN_SIZE), Image.Resampling.LANCZOS)

    # The alpha box was measured on the ORIGINAL core, which is not necessarily
    # GEN_SIZE. Scale it, or the skeleton lands off the character.
    pose_box = None
    if use_pose and core_box:
        sx, sy = GEN_SIZE / core_img.width, GEN_SIZE / core_img.height
        pose_box = (core_box[0] * sx, core_box[1] * sy,
                    core_box[2] * sx, core_box[3] * sy)
    BLANK_CONTROL = Image.new("RGB", (GEN_SIZE, GEN_SIZE), (0, 0, 0))
    logger.info(f"Generating frames at {GEN_SIZE}x{GEN_SIZE} (model native), "
                f"downscaling to {frame_width}x{frame_height} for the sheet.")

    # A profile-facing init for the profile actions, derived once and shared.
    #
    # Derived lazily and cached for the whole sheet: it costs a full generation,
    # so a sheet with four side actions must not pay for it four times, and a
    # sheet with none must not pay for it at all.
    _side_cache = {}

    def view_core_for(view):
        """(init image, pose box) for a non-front view, deriving on first use."""
        # Left is the mirror of right, never its own generation: two independent
        # generations do not agree on the character, and a walk that changes
        # clothes when it turns around is worse than one that does not turn.
        source = "right" if view == "left" else view

        if source not in _side_cache:
            ctrl_action = "move up" if source == "back" else "move right"
            ctrl = poses.control_images(ctrl_action, 1, (GEN_SIZE, GEN_SIZE),
                                        pose_box)[0]
            _side_cache[source] = derive_view_core(
                p, core_frame, ctrl, base_prompt, parent_seed, source, llm_name)
        base_img = _side_cache[source]
        if base_img is None:
            return core_frame, pose_box

        if view not in _side_cache:
            _side_cache[view] = (base_img.transpose(Image.FLIP_LEFT_RIGHT)
                                 if view == "left" else base_img)
        img = _side_cache[view]

        # The turned body has its own bounds, so the skeleton must be refitted
        # to them. Reusing the front core's box would put the skeleton back
        # around a silhouette that no longer exists.
        box = img.getbbox() or (0, 0, GEN_SIZE, GEN_SIZE)
        flat = Image.alpha_composite(
            Image.new("RGBA", img.size, (255, 255, 255, 255)),
            img.convert("RGBA")).convert("RGB")
        return flat, box

    action_strips = []
    failed_actions = []

    # We loop each action sequentially. Flux Img2Img performs best this way.
    total = len(actions)
    for i, action in enumerate(actions):
        if is_cancelled(task_id):
            return {"error": "Cancelled"}
        
        logger.info(f"--- Action {i+1}/{total}: '{action}' ---")
        update_task_record(task_id, progress_pct=10 + int((i/total)*80), progress_msg=f"Generating {action}...")
        
        is_dynamic = any(kw in action.lower() for kw in ["move", "walk", "attack", "damage", "burning"])
        
        _entry = action_entry(action)
        trigger = _entry["prompt"]
        action_strength = _entry["strength"]
        ipa_scale = _entry["ip_adapter_scale"] or 0.0
        
        # Increase strength to force adaptation to new movements
        # img2img strength is how much of the core image to discard. At 0.95 the
        # core is almost entirely overwritten, which is why dynamic actions came
        # back as a completely different character each time — the reference was
        # being thrown away in the name of "more movement". Keep it low enough
        # that identity survives; the pose comes from the prompt, not from
        # destroying the input.
        # Measured on a 4-frame walk, shared seed, mean absolute
        # inter-frame difference (0-255) / max difference from frame 0:
        #   0.35 -> motion 1.7 / drift 2.1   barely moves
        #   0.45 -> motion 3.0 / drift 3.7
        #   0.55 -> motion 4.7 / drift 5.8   best motion still holding identity
        #   0.65 -> motion 8.0 / drift 10.1  design starts changing (a hat
        #                                    appeared halfway through the strip)
        strength = 0.55 if is_dynamic else 0.45

        # Facing comes from ONE of two sources, never both.
        #
        # A checkpoint with a trained view trigger knows what the character
        # looks like from that angle, so the trigger does the work and the front
        # core stays the init. That is strictly better than deriving: a derived
        # core is this pipeline guessing at an unseen angle, where the trigger is
        # the model recalling one it was trained on.
        #
        # Without such a trigger we fall back to derive_side_core, which is the
        # only option for profile actions on All-In-One.
        # Facing is decided ONCE, when the view core is derived - not per frame.
        #
        # Trigger and derivation compose rather than competing. The trigger says
        # WHAT the far side of the character looks like, which only a checkpoint
        # trained on that view knows; the derivation is the one moment with
        # enough denoising freedom to actually turn the body. Applying the
        # trigger per frame instead was measured and did nothing: every row came
        # back front-facing, because at frame settings the init and the adapter
        # outvote a prompt token.
        #
        # `view` is data from action_prompts.json, so this no longer infers
        # facing from skeleton shape - which could only ever distinguish profile
        # from not-profile, and so had no way to express "back".
        view = (_entry.get("view") or "front")
        action_init, action_box = core_frame, pose_box
        if view != "front":
            action_init, action_box = view_core_for(view)

        # Skeletons for this action, or None when it has no cycle.
        frame_controls = (poses.control_images(action, motion_steps,
                                               (GEN_SIZE, GEN_SIZE), action_box)
                          if use_pose else None)
        if frame_controls:
            # ControlNet now holds the pose, so strength no longer has to serve
            # two masters. Without it, strength had to stay low to keep the
            # character - which is exactly why the pose barely moved. Raise it
            # and let the skeleton, not the init image, decide the posture.
            strength = POSED_STRENGTH

        # A per-action strength in action_prompts.json wins over both defaults.
        #
        # One global strength cannot serve every action, because the actions do
        # not all ask for the same thing. Most only need a new POSE, and the
        # skeleton already supplies that - so 0.60 is right, and raising it just
        # trades identity away for nothing. But an action that has to ADD
        # something absent from the core image is a different problem: measured
        # on burning with identical prompt, seed and skeleton, the fraction of
        # the sprite that came back flame-coloured was 0.07% at 0.60 and 4.36%
        # at 0.75. Below ~0.70 there is simply not enough of the frame left
        # unfrozen to paint fire into.
        if action_strength is not None:
            strength = action_strength
        if frame_controls:
            logger.info(f"  > '{action}': pose-conditioned, strength {strength}"
                        + (" (from action_prompts.json)"
                           if action_strength is not None else ""))

        negative = NEGATIVE_FRAME
        
        # Was hardcoded to 4 steps / guidance 0 for FLUX-schnell. Now derived
        # from the selected checkpoint: distilled models get clamped back down
        # to 4/0, non-distilled ones get enough steps and guidance for the
        # negative prompt to actually apply.
        num_inf_steps, sheet_guidance, negative = resolve_sampling_params(
            llm_name, 30, 8.0, negative
        ) 
        
        # The old per-diffusion-step progress callback is gone: progress is now
        # reported per frame, which is both more useful and cheaper (it wrote to
        # the DB every other denoise step). It also shadowed `i` — the action
        # index — with the step index, which was a bug waiting to be triggered.
        #
        # Seeding moved into the per-frame loop below: each frame needs its own
        # generator, derived from parent_seed so the sheet stays reproducible.
        try:
            # ONE GENERATION PER FRAME, from the same undistorted core.
            #
            # Five earlier attempts all asked the model for the LAYOUT - "a row
            # of N animation frames" - and hoped it complied. It does not do so
            # reliably: the same prompt produced a row, a vertical stack and a
            # 2x2 grid on consecutive runs, and no negative prompt fixed it.
            # Layout is not something classifier-free guidance steers well.
            #
            # So stop asking. Render one 512x512 single-character image per
            # frame - which is exactly what step 1 already does reliably - and
            # compose the strip here, where layout is arithmetic instead of a
            # sample from a distribution.
            #
            # What keeps the frames the SAME character:
            #   * every frame starts from the same core image (img2img)
            #   * strength stays low, so the core is not overwritten
            #   * every frame uses the SAME seed, so the added noise and the
            #     denoising trajectory are identical; only the prompt differs
            # What creates motion: the per-frame phase hint, and nothing else.
            #
            # Attempt 4 did generate per frame - but at strength 0.95 with a
            # per-frame seed, breaking both of those at once, and returned four
            # different characters. Measured inter-frame difference on the same
            # walk: shared seed 4.7, per-frame seed 23.2. The seed is what holds
            # identity; the approach was never the problem.
            logger.info(f"  > Rendering {motion_steps} frames for '{action}'...")
            frame_imgs = []
            for f in range(motion_steps):
                if is_cancelled(task_id):
                    return {"error": "Cancelled"}
                # The phase hint describes a walk contact/passing cycle. When
                # a skeleton is driving the frame it already says all of that,
                # more precisely, and the words then fight it - "leading leg
                # extended" against a front-facing or attack skeleton is simply
                # wrong. Use the hint only for unposed actions.
                # No view trigger here on purpose. Facing is already baked into
                # the init image by view_core_for; repeating the trigger per
                # frame was measured to change nothing, and it would only spend
                # tokens from the 77 CLIP keeps.
                frame_prompt = (
                    f"{trigger}, {base_prompt}, single character, full body, centered"
                    if frame_controls else
                    f"{trigger}, {PHASE_HINTS[f % len(PHASE_HINTS)]}, {base_prompt}, "
                    "single character, full body, centered"
                )
                # Only NEGATIVE_FRAME was ever checked, so the positive prompt
                # could overrun 77 tokens in silence - and it is the side that
                # grew when the action triggers were expanded. Check the first
                # frame of each action: the rest differ only by phase hint.
                if f == 0:
                    check_prompt_length(p, frame_prompt, f"frame prompt for '{action}'")
                control_kwargs = {}
                if use_pose:
                    control_kwargs = {
                        "control_image": frame_controls[f] if frame_controls else BLANK_CONTROL,
                        "controlnet_conditioning_scale":
                            CONTROLNET_SCALE if frame_controls else 0.0,
                    }
                # Re-inject the core through cross-attention at every denoising
                # step, instead of only as the starting latent. Off unless this
                # action asked for it - see the IP-Adapter block near
                # POSED_STRENGTH for what it costs an action that adds an effect.
                #
                # The scale is set per frame rather than once per action: the
                # pipeline object is shared and cached, so a scale left behind
                # by a previous action would silently apply to this one.
                if ipa_active:
                    p.set_ip_adapter_scale(ipa_scale)
                    control_kwargs["ip_adapter_image"] = core_frame
                # image=core_frame, and NOT the previous frame. Chaining frame
                # N-1 forward is the obvious fix for frames that do not look
                # like each other, and it was measured and rejected.
                #
                # Swept on the bow row (the worst offender), core-ANCHORED
                # blends so drift had a floor - init = blend(core, prev):
                #   blend 0.00  frame-to-frame 10.65  loop-gap  8.36  <- kept
                #   blend 0.35  frame-to-frame  8.01  loop-gap 12.06
                #   blend 0.50  frame-to-frame  7.81  loop-gap 13.17
                #   blend 0.70  frame-to-frame  9.16  loop-gap 19.51
                # Chaining does make ADJACENT frames more alike, and that is
                # exactly the trap: it buys it by letting the strip walk away
                # from where it started, so frame 4 no longer joins back onto
                # frame 1. loop-gap is the number that matters for a cycle and
                # it gets monotonically worse. Every pass also re-encodes
                # through the VAE, so compression artifacts compound - at
                # blend 0.50 with strength 0.66 the frames came back visibly
                # speckled with yellow blocks.
                #
                # Lowering strength beat it outright on both metrics at once
                # (0.66 unchained: frame-to-frame 6.37, loop-gap 5.22) AND was
                # the only variant that kept the character a zombie rather than
                # a pale bald man. See the per-action strengths in
                # action_prompts.json.
                img = p(
                    prompt=frame_prompt,
                    negative_prompt=negative or None,
                    image=action_init,
                    strength=strength,
                    num_inference_steps=num_inf_steps,
                    guidance_scale=sheet_guidance,
                    # parent_seed, NOT parent_seed + i. The seed is what
                    # holds the character together; varying it per action made
                    # the 'idle' row a visibly different shade of the same
                    # zombie than the 'move right' row. Pose differences come
                    # from the prompt, which is what it is good at.
                    generator=torch.Generator("cpu").manual_seed(parent_seed),
                    **control_kwargs,
                ).images[0]
                # Key at full render resolution - the corner-colour match is far
                # more reliable on a clean 512px image than a resampled one.
                # keep_largest for the same reason as the core: one sprite.
                frame_imgs.append(remove_background(img, keep_largest=True))

            # ONE shared crop box for the whole strip, not one per frame.
            # Fitting each frame to its own alpha bounds rescales every frame
            # independently, so a walk cycle - where the silhouette genuinely
            # widens and narrows - comes out pulsing in size. Union the bounds
            # and apply the same crop and scale to every frame: relative motion
            # survives, apparent size does not.
            boxes = [b for b in (im.getbbox() for im in frame_imgs) if b]
            union = ((min(b[0] for b in boxes), min(b[1] for b in boxes),
                      max(b[2] for b in boxes), max(b[3] for b in boxes))
                     if boxes else (0, 0, GEN_SIZE, GEN_SIZE))

            action_strip = Image.new("RGBA", (frame_width * motion_steps, frame_height), (0, 0, 0, 0))
            for f, img in enumerate(frame_imgs):
                frame_img = fit_into_frame(img, union, frame_width, frame_height)
                action_strip.paste(frame_img, (f * frame_width, 0), frame_img)

            logger.info(f"  > Action '{action}': {motion_steps} frames composed "
                        f"at {frame_width}x{frame_height}.")
            update_task_record(
                task_id,
                progress_pct=10 + int(((i + 1) / total) * 80),
                progress_msg=f"{action}: done",
            )
            action_strips.append(action_strip)
            logger.info(f"  > Action '{action}' processed successfully.")
        except Exception as e:
            # Record and keep going. Aborting the whole sheet on one bad action
            # discards every strip already generated, which on a multi-minute GPU
            # job is the expensive thing to lose. A failed action is simply absent
            # from the sheet, and the error stays visible in the UI.
            logger.error(f"Action '{action}' generation failed: {e}", exc_info=True)
            failed_actions.append(action)
            update_task_record(
                task_id,
                error_msg=f"Failed on: {', '.join(failed_actions)}",
                progress_msg=f"Skipped '{action}' after error",
            )

    # Every action failed: there is nothing to stitch. Image.new with height 0
    # would raise deep in PIL and mask the real cause, so fail explicitly.
    if not action_strips:
        err = f"All {len(actions)} actions failed: {', '.join(failed_actions)}"
        logger.error(err)
        update_task_record(task_id, error_msg=err, progress_msg="Failed")
        return {"error": err}

    # Stitch vertically
    logger.info(f"Stitching {len(action_strips)} action strips into master sheet...")
    sheet_w = frame_width * motion_steps
    sheet_h = frame_height * len(action_strips)
    master = Image.new("RGBA", (sheet_w, sheet_h), (0,0,0,0))
    
    y = 0
    for s in action_strips:
        master.paste(s, (0, y), s)
        y += frame_height
        
    filename = f"sheet_{uuid.uuid4().hex[:12]}.png"
    filepath = os.path.join(IMAGES_DIR, filename)
    os.makedirs(IMAGES_DIR, exist_ok=True)

    # --- pixelation -----------------------------------------------------
    #
    # The stage this conveyor never had. Without it the sheet is a 256px
    # anti-aliased render that reads as a PAINTING of pixel art: measured on
    # sheet_3025b822691a.png, 99,092 colours and 2,080 partial-alpha pixels
    # against a reference sheet's 16-32 colours and none. See ADR 0005.
    #
    # Note the palette is taken from the WHOLE sheet, not from core_img: by
    # this point core_img has been composited onto a background and converted
    # to RGB (it is the img2img init), so it has no alpha left to separate the
    # character from its backdrop, and a third of the palette would be spent on
    # background colours that the alpha threshold then discards.
    if PIXELATE_SHEETS:
        raw_path = os.path.join(IMAGES_DIR, filename.replace(".png", "_raw.png"))
        master.save(raw_path, format="PNG")
        try:
            _px = pixelate
            cell_w, cell_h = PIXEL_CELL
            master = _px.pixelate_sheet(
                master, motion_steps, len(action_strips), cell_w, cell_h,
                n_colors=PIXEL_COLORS,
            )
            logger.info("Pixelated: %dx%d cells of %dx%d, %d colours "
                        "(pre-pixelation sheet kept at %s)",
                        motion_steps, len(action_strips), cell_w, cell_h,
                        PIXEL_COLORS, os.path.basename(raw_path))
        except Exception as e:
            # Ship the un-pixelated sheet rather than nothing. This stage is
            # pure post-processing, so a failure here must not discard a
            # multi-minute GPU job.
            logger.error("Pixelation failed, saving the raw sheet instead: %s",
                         e, exc_info=True)

    master.save(filepath, format="PNG")

    # duration_ms was never passed here, so the column kept its default and the
    # UI rendered "Completed in 0s" for a job that took half a minute - which
    # reads as a cache hit and hid what a sheet actually costs.
    duration_ms = (time.time() - sheet_start) * 1000
    update_task_record(task_id, file_path=filepath, duration_ms=duration_ms, progress_pct=100, progress_msg="Complete", image_type="spritesheet", requested_actions=actions, parent_id=parent_id)
    logger.info(f"Sheet generated {filepath} in {duration_ms/1000:.1f}s")
    return {"status": "success", "url": f"/images/{filename}", "duration_ms": duration_ms}


def _cancel_probe(task_id: str, job_id: str):
    """A callable the stage runner polls between cells.

    Both sources, because neither alone is enough: the Redis flag has a 600 s
    TTL and a single stage runs for up to 100 minutes, while the row survives
    the TTL, a worker restart and a Celery redelivery under a new task id.
    """
    return lambda: is_cancelled(task_id) or _job_cancelled(job_id)


def _job_cancelled(job_id: str) -> bool:
    """Has this job's ROW been cancelled?

    The authoritative answer, used beside the Redis flag because that flag
    expires in 10 minutes and a single conveyor stage runs for up to 100.
    Never raises: a bookkeeping read must not fail a build, and the flag
    still covers the common case if the database is briefly unreachable.
    """
    try:
        conn = get_db()
        with conn, conn.cursor() as cur:
            cur.execute("SELECT status FROM jobs WHERE id = %s", (job_id,))
            row = cur.fetchone()
        conn.close()
        # `cancelling` too: that is what DELETE writes now, and it stays that
        # way until THIS code confirms the stop by writing `cancelled`.
        return bool(row) and row[0] in ("cancelled", "cancelling")
    except Exception as e:
        logger.warning("could not read cancel state for job %s: %s", job_id, e)
        return False


JOB_STAGES = [
    ("turnaround-encode", 8),
    ("turnaround-denoise", 24),
    ("actions-encode", 32),
    ("actions-denoise", 74),
    ("actions-redraw-1", 84),
    ("actions-redraw-2", 91),
    ("actions-redraw-rows", 96),
    ("compose", 100),
]

# Stages that are not simply their own subcommand. A redraw round is the same
# subcommand with a different round number, named separately in JOB_STAGES so
# the job row says which round it is in rather than sitting on one label for
# three passes.
#
# Each redraw round exits immediately when nothing is failing, so a clean
# sheet pays three process starts (~2 s) and no model load at all.
JOB_STAGE_CMD = {
    "actions-redraw-1": ("actions-redraw", ["--round", "1"]),
    "actions-redraw-2": ("actions-redraw", ["--round", "2"]),
    "actions-redraw-rows": ("actions-redraw", ["--round", "3", "--whole-rows"]),
}

# The stages a job skips when it asks for no quality checks. The checks
# themselves still RUN in actions-denoise - they cost one BiRefNet pass per
# cell, which is also what produces the cut-out the sheet is built from - so
# the atlas still reports quality. Only the redraws are skipped.
REDRAW_STAGES = tuple(JOB_STAGE_CMD)


# Job bookkeeping lives in job_runner: DB patches, stage subprocesses and the
# stranded-row sweep. It imports no torch and no Celery, which is what made it
# the safe piece of this 3,200-line module to lift out first.
#
# Aliased to the old private names so every call site below is untouched - a
# smaller diff is a safer diff against a conveyor that works.
from job_runner import (
    now as _now,
    job_update as _job_update,
    training_update as _training_update,
    load_style_profile as _load_style_profile,
    run_stage as _run_stage,
    fail_stranded_jobs as _fail_stranded_jobs,
    fail_stranded_training_runs as _fail_stranded_training_runs,
    CELL_RE as _CELL_RE,
    CANCELLED_RC as _CANCELLED_RC,
)



@celery_app.task(name="tasks.build_sheet_job", bind=True)
def build_sheet_job(self, job_id: str):
    """Run the five-stage sheet build for one job row.

    EACH STAGE IS A SUBPROCESS, and that is not incidental.

    Loading and releasing a large quantised model fragments the CUDA allocator
    under WSL badly enough that a later load fails on a 30 MiB allocation with
    gigabytes free (measured, ADR 0005). Running the stages inside this worker
    would reintroduce exactly that. A fresh interpreter per stage is the only
    thing that reliably clears it, so this task orchestrates rather than
    computes - it holds no CUDA context of its own.

    It also means a crashed stage cannot take the worker down with it, and the
    job's error is whatever that stage printed rather than a traceback from
    inside a shared process.
    """
    import json as _json

    conn = get_db()
    with conn, conn.cursor() as cur:
        cur.execute("SELECT spec, status FROM jobs WHERE id = %s", (job_id,))
        row = cur.fetchone()
    conn.close()
    if not row:
        logger.error("job %s vanished before it started", job_id)
        return {"error": "job not found"}
    spec = row[0] if isinstance(row[0], dict) else _json.loads(row[0])
    if row[1] == "cancelled":
        logger.info("job %s was cancelled before starting", job_id)
        return {"status": "cancelled"}
    # A FINISHED JOB MUST NOT BE REBUILT BY A REDELIVERY.
    #
    # Raising `visibility_timeout` makes redelivery rare, not impossible: a
    # broker restart, a lost ack or a build that somehow outruns even 24 h all
    # hand the same task id back. The worker is `--pool=solo`, so the duplicate
    # does not race the original - it QUEUES, and by the time it runs the row is
    # already `done`. Without this it would redraw the whole sheet from the
    # concept, overwrite a sheet something2 has already fetched, and look like
    # a job that ran twice for no reason.
    #
    # `cancelling` is deliberately NOT terminal (see jobs.TERMINAL) and is not
    # covered here: that status means the card is still busy with this very
    # job, which is the opposite of a duplicate.
    if row[1] in ("done", "failed"):
        logger.warning("job %s is already %s - refusing to rebuild it. This is "
                       "a REDELIVERY of task %s, not a new request.",
                       job_id, row[1], getattr(self.request, "id", "?"))
        return {"status": f"already {row[1]}", "redelivered": True}

    work = os.path.join(IMAGES_DIR, f"_job_{job_id}")
    os.makedirs(work, exist_ok=True)
    sheet_path = os.path.join(IMAGES_DIR, f"sheet_{job_id}.png")
    atlas_path = os.path.splitext(sheet_path)[0] + ".json"

    concept = spec.get("concept_image")
    if not concept:
        _job_update(job_id, status="failed", finished_at=_now(),
                    error="no concept_image; prompt-to-concept is not wired yet")
        return {"error": "concept_image required"}
    if not os.path.isabs(concept):
        concept = os.path.join(IMAGES_DIR, os.path.basename(concept))
    if not os.path.isfile(concept):
        _job_update(job_id, status="failed", finished_at=_now(),
                    error=f"concept image not found: {concept}")
        return {"error": "concept not found"}

    # Refuse a concept that is not an isolated character, BEFORE spending an
    # hour on it.
    #
    # The conveyor accepts anything. Pointed at a landscape it produced twelve
    # structurally perfect cells of a tree - right column count, 24 colours, no
    # partial alpha, baselines aligned, check-sprite PASS - because check-sprite
    # validates the sheet, not the subject. The only tell was that the cells
    # were 31% transparent where a character runs 70-84%.
    #
    # ADR 0004 recorded the same requirement from the 3D side: the constraint on
    # a concept is ISOLATION, not style. One character, no frame, no scenery.
    #
    # A warning rather than a hard refusal for the borderline cases would be
    # kinder, but there is no way to ask - so this fails fast and names the
    # measurement, and `concept_check=false` in the spec overrides it for
    # anything deliberately unusual (a wide creature, a vehicle).
    if spec.get("concept_check", True):
        concept_check = concept_lib
        verdict = concept_check.judge(concept)
        if not verdict["ok"]:
            msg = ("concept does not look like an isolated character: "
                   + concept_check.describe(verdict)
                   + ". Pass concept_check=false to build anyway.")
            logger.error("job %s refused: %s", job_id, msg)
            _job_update(job_id, status="failed", finished_at=_now(), error=msg)
            return {"error": "unsuitable concept"}

    # A style profile, when the caller names one, supplies the constraints
    # MEASURED from their reference art. Only applied when asked for by name:
    # silently repointing the camera because a profile happens to exist would
    # make two identical-looking jobs render differently.
    #
    # The camera is the reason this exists. QWEN_ISO_ELEVATION defaults to
    # "eye" - a flat, side-on 0 degrees - chosen in ADR 0005 because
    # "elevated" cropped legs, which treated a framing symptom with a camera
    # change and never consulted the target projection. A measured tile gives
    # the real answer: a 2:1 diamond is a 26.6 degree camera, whose nearest
    # supported term is "elevated".
    stage_env = None
    profile = _load_style_profile(spec.get("style_profile"))
    cell = spec.get("cell", "48x64")
    colors = spec.get("colors", 24)
    if profile:
        if profile.get("elevation"):
            stage_env = dict(os.environ)
            stage_env["QWEN_ISO_ELEVATION"] = profile["elevation"]
            logger.info("job %s: style profile %r sets camera elevation %r",
                        job_id, profile["name"], profile["elevation"])
        if profile.get("cell_w") and profile.get("cell_h"):
            cell = f"{profile['cell_w']}x{profile['cell_h']}"
        if profile.get("colors"):
            colors = int(profile["colors"])

    base = ["python", "/app/scripts/build-sheet.py"]
    common = ["--work", work]
    per_stage = {
        # `--engine` is passed from the spec, not defaulted here: the stage's
        # own default is "diffusers", so an older spec with no engine field
        # keeps today's behaviour byte for byte.
        "turnaround-encode": [concept, "--directions",
                              ",".join(spec.get("directions", ["s"])),
                              "--seed", str(spec.get("seed", 0)),
                              "--engine", spec.get("engine", "diffusers"),
                              # Only when the caller actually asked. An absent
                              # flag leaves the stage's own default, which is
                              # the engine's default - so a spec written
                              # before these fields existed behaves exactly as
                              # it did.
                              *(["--steps", str(spec["steps"])]
                                if spec.get("steps") else []),
                              *(["--cfg", str(spec["cfg"])]
                                if spec.get("cfg") else []),
                              *(["--quant", str(spec["quant"])]
                                if spec.get("quant") else []),
                              # Absent means the box default (768); the stage
                              # resolves and RECORDS the effective size, so a
                              # redraw weeks later renders at the same one.
                              *(["--ref-size", str(spec["ref_size"])]
                                if spec.get("ref_size") else []),
                              # Guidance is a STORE_TRUE flag, so absent means
                              # off and an older spec is untouched. It is
                              # passed at ENCODE because that is where the
                              # negative embedding is made - a sheet encoded
                              # without one can never be guided later, whatever
                              # the denoise stage is told.
                              *(["--guidance"]
                                if spec.get("guidance") else []),
                              *(["--negative-prompt",
                                 str(spec["negative_prompt"])]
                                if spec.get("negative_prompt") else [])],
        # `--body-plan` goes on actions-encode because the pose text is baked
        # into embeds_act.pt there; a later stage told a different body would
        # render from embeddings that no longer match the file.
        "actions-encode": ["--actions", ",".join(spec.get("actions", ["walk"])),
                           "--frames", str(spec.get("frames", 4)),
                           *(["--body-plan", str(spec["body_plan"])]
                             if spec.get("body_plan") else [])],
        "compose": [sheet_path, "--cell", cell, "--colors", str(colors)],
    }

    _job_update(job_id, status="running", started_at=_now(), progress_pct=0,
                progress_msg="starting")

    stages = list(JOB_STAGES)
    if not spec.get("quality_checks", True):
        stages = [(s, p) for s, p in stages if s not in REDRAW_STAGES]
        logger.info("job %s: quality_checks=false, skipping the redraw rounds",
                    job_id)

    pct_done = 0
    for stage, pct in stages:
        # BOTH the flag and the row, because the flag expires and a stage
        # outlives it. `set_cancel_flag` writes a Redis key with a 600 s TTL
        # and this loop only looks between stages - but `actions-denoise`
        # measured 1 h 43 m on a 7-action sheet and each redraw round 30+ min.
        # Cancel during one of those and the flag is long gone by the time the
        # stage ends, so the job walks into the next one.
        #
        # Observed exactly that: job 148edc23 sat at status `cancelled`, stage
        # `actions-redraw-2`, while running `actions-redraw --round 3`. It had
        # been burning the card for hours and would have ended by setting
        # itself to `done` and publishing a sheet for a job the caller had
        # cancelled.
        #
        # The row is the authority: it does not expire, it survives a worker
        # restart, and it survives Celery redelivering the message under a new
        # task id - none of which the flag does.
        if is_cancelled(self.request.id) or _job_cancelled(job_id):
            _job_update(job_id, status="cancelled", finished_at=_now(),
                        progress_msg=f"cancelled before {stage}")
            logger.info("job %s: cancelled before %s", job_id, stage)
            return {"status": "cancelled"}

        _job_update(job_id, stage=stage, progress_msg=f"running {stage}")
        sub, extra = JOB_STAGE_CMD.get(stage, (stage, []))
        cmd = base + [sub] + extra + per_stage.get(stage, []) + common
        logger.info("job %s: %s", job_id, " ".join(cmd))

        # Interpolate this stage between the previous mark and its own.
        rc, tail = _run_stage(cmd, job_id, pct_done, pct, env=stage_env,
                              cancelled=_cancel_probe(self.request.id, job_id))
        if rc == _CANCELLED_RC:
            # The stage stopped mid-way on a cancel. This is where `cancelling`
            # becomes `cancelled`: the task has actually left the conveyor and
            # the card is free, which is the only moment a caller can trust.
            _job_update(job_id, status="cancelled", stage=stage,
                        finished_at=_now(),
                        progress_msg=f"cancelled during {stage}")
            logger.info("job %s: cancelled during %s", job_id, stage)
            return {"status": "cancelled"}
        if rc != 0:
            logger.error("job %s failed in %s:\n%s", job_id, stage, tail)
            _job_update(job_id, status="failed", stage=stage,
                        finished_at=_now(), error=f"{stage}: {tail}")
            return {"error": f"{stage} failed"}

        pct_done = pct
        _job_update(job_id, progress_pct=pct)

    _job_update(job_id, status="done", progress_pct=100, stage="compose",
                progress_msg="complete", sheet_path=sheet_path,
                atlas_path=atlas_path, finished_at=_now())
    logger.info("job %s done -> %s", job_id, sheet_path)
    return {"status": "done", "sheet": sheet_path}


@celery_app.task(name="tasks.redraw_frames_job", bind=True)
def redraw_frames_job(self, job_id: str):
    """Redraw named frames of a finished sheet, then re-assemble it.

    Its own job row, so the existing GET /api/jobs/{id} polling works
    unchanged and a redraw can be cancelled like anything else. The row's spec
    carries `parent_job` and `frames`.

    It writes into the PARENT's work directory, because a redraw of one frame
    that regenerated the turnaround and the other 200 cells would not be a
    redraw. Only the named frames' files change; compose then re-reads every
    frame file and lays the grid out again.
    """
    import json as _json

    conn = get_db()
    with conn, conn.cursor() as cur:
        cur.execute("SELECT spec, status FROM jobs WHERE id = %s", (job_id,))
        row = cur.fetchone()
    conn.close()
    if not row:
        logger.error("redraw job %s vanished before it started", job_id)
        return {"error": "job not found"}
    spec = row[0] if isinstance(row[0], dict) else _json.loads(row[0])
    if row[1] == "cancelled":
        return {"status": "cancelled"}

    parent = spec.get("parent_job")
    frames = spec.get("frames") or []
    work = os.path.join(IMAGES_DIR, f"_job_{parent}")
    if not os.path.isdir(work):
        _job_update(job_id, status="failed", finished_at=_now(),
                    error=f"parent job {parent} has no work directory left; "
                          f"its cells were cleaned up and a frame cannot be "
                          f"redrawn without them")
        return {"error": "no parent work dir"}

    # The parent's own sheet and atlas paths. A redraw updates the sheet the
    # caller already has a URL for rather than creating a second one.
    sheet_path = os.path.join(IMAGES_DIR, f"sheet_{parent}.png")
    atlas_path = os.path.splitext(sheet_path)[0] + ".json"

    frames_json = os.path.join(work, f"redraw_{job_id}.json")
    with open(frames_json, "w") as fh:
        _json.dump(frames, fh)

    base = ["python", "/app/scripts/build-sheet.py"]
    common = ["--work", work]
    # Encode and denoise are separate processes here for the same reason they
    # are in the main conveyor: the text encoder and the transformer must not
    # be resident together on a 12 GB card.
    plan = [
        ("explicit-encode", ["--frames-json", frames_json], 25),
        ("explicit-denoise", [], 80),
        ("compose",
         [sheet_path, "--cell", spec.get("cell", "48x64"),
          "--colors", str(spec.get("colors", 24))], 100),
    ]

    _job_update(job_id, status="running", started_at=_now(), progress_pct=0,
                progress_msg=f"redrawing {len(frames)} frame(s)")

    pct_done = 0
    for stage, args, pct in plan:
        # The row as well as the flag - see _job_cancelled. A redraw's stages
        # are shorter than a build's, but `explicit-denoise` on a full row
        # still outlives the flag's 600 s TTL.
        if is_cancelled(self.request.id) or _job_cancelled(job_id):
            _job_update(job_id, status="cancelled", finished_at=_now(),
                        progress_msg=f"cancelled during {stage}")
            return {"status": "cancelled"}
        _job_update(job_id, stage=stage, progress_msg=f"running {stage}")
        cmd = base + [stage] + args + common
        logger.info("redraw job %s: %s", job_id, " ".join(cmd))
        rc, tail = _run_stage(cmd, job_id, pct_done, pct,
                              cancelled=_cancel_probe(self.request.id, job_id))
        if rc == _CANCELLED_RC:
            _job_update(job_id, status="cancelled", stage=stage,
                        finished_at=_now(),
                        progress_msg=f"cancelled during {stage}")
            logger.info("redraw job %s: cancelled during %s", job_id, stage)
            return {"status": "cancelled"}
        if rc != 0:
            logger.error("redraw job %s failed in %s:\n%s", job_id, stage, tail)
            _job_update(job_id, status="failed", stage=stage,
                        finished_at=_now(), error=f"{stage}: {tail}")
            return {"error": f"{stage} failed"}
        pct_done = pct

    _job_update(job_id, status="done", progress_pct=100, stage="compose",
                progress_msg=f"redrew {len(frames)} frame(s)",
                sheet_path=sheet_path, atlas_path=atlas_path,
                finished_at=_now())
    logger.info("redraw job %s done -> %s", job_id, sheet_path)
    return {"status": "done", "sheet": sheet_path, "frames": len(frames)}


# How many times a cutout request may be regenerated on a fresh seed before
# giving up. Each attempt is a full generation (~18s at 1024 on this card), and
# the something2 contract is synchronous with a 240s ceiling, so three attempts
# is roughly 54s - comfortable - while four would start crowding a slow load.
ENTITY_CUTOUT_ATTEMPTS = int(os.environ.get("ENTITY_CUTOUT_ATTEMPTS", "3"))

# Wall-clock ceiling on the retry loop, independent of the attempt count.
#
# The attempt count alone is not a safe bound, because attempts are not the
# same size. A warm worker regenerates in ~16s - two attempts measured 31.3s -
# but the FIRST request after a restart or a model switch also pays the load,
# and that measured 242.2s for the same two attempts. something2's ceiling is
# 240s (A1111_GENERATE_TIMEOUT_S), so that run would have come back as their
# opaque timeout instead of an image, and the facade would have revoked a task
# that was about to succeed.
#
# 180s leaves room for the cutout stages and the response inside a 240s
# budget. The check is predictive rather than reactive - it will not START an
# attempt it expects to overshoot - because discovering the overrun afterwards
# is exactly the failure it exists to prevent.
ENTITY_CUTOUT_BUDGET_S = int(os.environ.get("ENTITY_CUTOUT_BUDGET_S", "180"))

# Least transparent share a single-object cutout may have. See the measured gap
# at its use in _finish_raw before moving it.
CUTOUT_MIN_CLEAR = float(os.environ.get("CUTOUT_MIN_CLEAR", "0.25"))


@celery_app.task(name="tasks.generate_raw_task", bind=True)
def generate_raw_task(self, prompt: str, negative_prompt: str, llm_name: str,
                      width: int, height: int, steps: int, cfg_scale: float,
                      seed: int, strip_background: bool = False,
                      lora_scale: float = None):
    """Plain text2img with no prompt rewriting, retried on an unusable cutout.

    Deliberately separate from generate_core_task, which prepends sprite-specific
    styling ("solo individual", "lone character", "centered"). That styling is
    actively wrong for callers asking for a tileable ground texture, which is
    most of what something2 requests. Callers that want the sprite treatment go
    through generate_core_task; callers that want exactly what they asked for
    come here.

    WHY A CUTOUT FAILURE IS RETRIED RATHER THAN RETURNED

    A contact sheet is a property of the SEED, not of the prompt, and the
    ledger proves both halves of that.

    Measured 2026-09-11 on "only a tempered boots, a fantasy armor...", the
    exact prompt and negative something2 sends, at the exact seed it kept
    resending:

        seed 752636216   kept 17.9%   REJECTED   <- the seed being retried
        seed 752636217   kept  100%   fine
        seed 752636218   kept  100%   fine
        seed 12345 / 999 / 4242 / 77777   100 / 100 / 63.6 / 100%

    Six of seven seeds are clean. Meanwhile the caller pins its seed and
    retries the SAME one - six times for that item, six for "a runed band",
    six for "a stone of flame staff". Identical input, identical image,
    identical rejection, about 108s of GPU each, forever. Refusing was
    technically correct and operationally useless.

    Prompt wording cannot fix it, and that was measured too rather than
    assumed: something2's own negative already carries "sprite sheet, tileset,
    grid, panels, collage, multiple objects, duplicate, row of objects" and
    survives CLIP's 77-token truncation intact (96 tokens, but everything
    dropped is duplicated text); adding NEGATIVE_SINGLE moved 3/12 to 3/12;
    lowering lora_scale made it worse. The dial that works is the seed.

    So the detector that used to refuse now drives a retry instead. It only
    fires on a cutout request, because only that caller has asserted the frame
    holds one object - a plain raw generation gets exactly what it asked for,
    once.

    NOTE ON THE SEED CONTRACT: a retry deliberately overrides a caller-pinned
    seed, because a pinned seed that yields an item sheet can never yield
    anything else. The seed actually used comes back in the result, and the
    A1111 facade already forwards it in `info`.

    Returns the saved file path rather than image bytes: the result travels
    through the Redis result backend, and sheets can approach the 32MB cap.
    """
    task_id = self.request.id
    # Before split_negations (in the per-model paths): "no background" is one
    # of the phrases, and that would otherwise move "background" to the
    # negative. Asking for transparency makes this a cutout even without the
    # flag - the owner's rule (.ai/specs/transparent-cutouts/): never hand back
    # an opaque square to a caller who asked for an empty background.
    prompt, negative_prompt, asked = rewrite_transparency(prompt, negative_prompt)
    strip_background = bool(strip_background or asked)
    attempts = max(1, ENTITY_CUTOUT_ATTEMPTS) if strip_background else 1
    result = None

    loop_started = time.time()
    used = 0
    out_of_time = False

    for attempt in range(1, attempts + 1):
        attempt_started = time.time()
        result = _generate_raw_once(
            task_id, prompt, negative_prompt, llm_name, width, height, steps,
            cfg_scale, seed, strip_background, lora_scale)
        used = attempt
        attempt_took = time.time() - attempt_started

        # Anything that is not an unusable cutout is returned as-is: a success,
        # a faulted context (retrying that is exactly the storm the breaker
        # exists to stop), a model that would not load.
        if result.get("error_kind") != "cutout_failed":
            break
        if attempt >= attempts:
            break

        # Do not START an attempt that is expected to overshoot. The previous
        # attempt is the best available estimate of the next one - and after a
        # cold load the first is far larger than the rest, which is precisely
        # the case that would otherwise run past the caller's ceiling.
        elapsed = time.time() - loop_started
        if elapsed + attempt_took > ENTITY_CUTOUT_BUDGET_S:
            out_of_time = True
            logger.warning(
                "cutout unusable after %d attempt(s) and %.0fs; not starting "
                "another (last took %.0fs, budget %ds). Returning the refusal "
                "rather than risking the caller's timeout.",
                attempt, elapsed, attempt_took, ENTITY_CUTOUT_BUDGET_S)
            break

        seed = random.randint(0, 10**9)
        logger.info("cutout unusable on attempt %d/%d (%s); regenerating "
                    "on seed %d", attempt, attempts,
                    str(result.get("error"))[:90], seed)

    # `or out_of_time`, because a slow first attempt can exhaust the budget on
    # its own - a cold load plus one generation already does. Without this the
    # single-attempt budget stop was indistinguishable from "retries are off",
    # which is the one reading that would send someone rewriting the prompt.
    if result and result.get("error_kind") == "cutout_failed" and (used > 1
                                                                  or out_of_time):
        # Say which of the two it was. "Tried 3 seeds" and "stopped after 2
        # because time ran out" call for different responses from whoever
        # reads it, and conflating them is how a budget stop gets mistaken for
        # a prompt that cannot work.
        tail = ("Stopped after %d seed(s) on the %ds time budget, so an "
                "untried seed may still work." % (used, ENTITY_CUTOUT_BUDGET_S)
                if out_of_time else
                "Tried %d seeds; every one came back unusable, so this is the "
                "prompt rather than the seed." % used)
        result = dict(result)
        result["error"] = f"{result['error']} {tail}"
        result["attempts"] = used
    return result


def _generate_raw_once(task_id, prompt: str, negative_prompt: str,
                       llm_name: str, width: int, height: int, steps: int,
                       cfg_scale: float, seed: int,
                       strip_background: bool = False,
                       lora_scale: float = None):
    """One generation attempt. See `generate_raw_task` for the retry policy."""

    # Refuse BEFORE loading a pipeline, not after failing to use one.
    #
    # A faulted context does not decline politely - it accepts the call and
    # dies partway through, which is how one fault became 39 allocator asserts
    # and 3 "device not ready"s in a single day. Every one of those touched the
    # card. The gate has to come before `get_sd_pipeline`, because the load
    # itself is the largest residency demand in the process and is the most
    # likely thing to fault a context that is merely tight.
    refusal = _gpu_breaker_admit()
    if refusal:
        logger.warning("refusing generation %s: %s", task_id, refusal["error"])
        return refusal

    if is_gguf(llm_name):
        img, seed, duration_ms, err = _raw_image_gguf(
            task_id, prompt, negative_prompt, llm_name, width, height, seed,
            strip_background)
        if err:
            return err
    else:
        img, seed, duration_ms, err = _raw_image_sd(
            task_id, prompt, negative_prompt, llm_name, width, height, steps,
            cfg_scale, seed, strip_background, lora_scale)
        if err:
            return err

    return _finish_raw(img, seed, duration_ms, strip_background)


def _raw_image_gguf(task_id, prompt, negative_prompt, llm_name, width, height,
                    seed, strip_background):
    """A1111-facade image from Qwen-Image. decisions/0012 D2 (superseded).

    Steps and cfg from the caller are ignored: they arrive as A1111 defaults
    (20 / 7) and qwen_t2i.py runs its own benched values. Qwen renders square
    at QWEN_T2I_SIZE (512); the facade refuses non-square before queueing, and
    the result is scaled NEAREST to the requested size, which keeps pixel art
    crisp at the 2x something2 asks for.
    """
    reason = unavailable_reason(llm_name)
    if reason:
        return None, seed, 0, {"error": f"Could not load '{llm_name}': {reason}"}
    if seed is None or seed < 0:
        seed = random.randint(0, 10**9)
    if strip_background:
        prompt, negative_prompt = split_negations(prompt, negative_prompt)
    start_time = time.time()
    img, err = _qwen_image(task_id, prompt, negative_prompt, llm_name, seed,
                           "Qwen-Image entity (something2)")
    if err:
        return None, seed, 0, err
    if img.size != (width, height):
        img = img.resize((width, height), Image.NEAREST)
    return img, seed, (time.time() - start_time) * 1000, None


def _raw_image_sd(task_id, prompt, negative_prompt, llm_name, width, height,
                  steps, cfg_scale, seed, strip_background, lora_scale):
    """A1111-facade image from a diffusers pipeline.
    Returns (img, seed, duration_ms, error dict or None)."""
    p = get_sd_pipeline(llm_name, lora_scale=lora_scale)
    if not p:
        return None, seed, 0, {"error": f"Model '{llm_name}' failed to load"}

    if seed is None or seed < 0:
        seed = random.randint(0, 10**9)
    generator = torch.Generator("cpu").manual_seed(seed)

    # Gated on `strip_background` for the same reason the pedestal strip is: a
    # caller asking for a cutout has asserted the frame contains ONE object, so
    # rewriting their wording to serve that is in scope. A plain raw
    # generation has made no such promise and is left exactly as written.
    if strip_background:
        prompt, negative_prompt = split_negations(prompt, negative_prompt)

    # Callers reach this task with A1111 conventions (20 steps / cfg 7), which
    # are wrong for distilled checkpoints. Reconcile here so every entry point
    # gets it, not just the ones that remembered to.
    steps, cfg_scale, negative_prompt = resolve_sampling_params(
        llm_name, steps, cfg_scale, negative_prompt
    )

    # Both halves, because this moved text between them: a negative that
    # overflows 77 tokens loses its tail silently, which is the exact failure
    # `check_prompt_length` was written for.
    check_prompt_length(p, prompt, "entity prompt")
    check_prompt_length(p, negative_prompt, "entity negative prompt")

    start_time = time.time()
    try:
        def progress_callback(pipe, i, t, callback_kwargs):
            if is_cancelled(task_id):
                raise RuntimeError("Cancelled")
            return callback_kwargs

        img = p(
            prompt,
            negative_prompt=negative_prompt or None,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=cfg_scale,
            generator=generator,
            callback_on_step_end=progress_callback,
        ).images[0]
    except Exception as e:
        logger.error(f"Raw generation {task_id} failed: {e}", exc_info=True)
        # Trip the breaker on the way out, so the NEXT caller is turned away in
        # a millisecond instead of driving another 7GB load into a dead
        # context. This is the only place that can classify the failure: by the
        # time it reaches the API it is a string with the cause worn off.
        if is_cuda_fault(e):
            trip_gpu_breaker(e)
            # Give the card back whatever this process can still let go of. On
            # a faulted context the call usually fails, which is why it is
            # inside `release_vram_cache`'s try - but when the fault is a
            # residency squeeze rather than a dead context, this is the thing
            # that makes the 90s quiet window recoverable instead of decorative.
            release_vram_cache("a CUDA fault", floor_mb=0)
            logger.error("CUDA context faulted; refusing new work for %ds. "
                         "Do not restart the worker yet - let it go quiet and "
                         "re-probe (see CLAUDE.md).", GPU_FAULT_COOLDOWN_S)
            return None, seed, 0, {"error": str(e), "error_kind": "gpu_faulted",
                                   "retry_after_s": GPU_FAULT_COOLDOWN_S}
        return None, seed, 0, {"error": str(e)}

    # The image is a PIL object on the CPU from here on, so the card's working
    # set is dead weight until the next request. Release before the cutout
    # stages rather than after: they are numpy/scipy on the host and take a
    # noticeable fraction of a second, which is free time for the driver to
    # reclaim in.
    release_vram_cache("generation")

    return img, seed, (time.time() - start_time) * 1000, None


def _finish_raw(img, seed, duration_ms, strip_background):
    """Cutout, the refusal checks, and the save - model-independent."""
    cutout_stats = None
    if strip_background:
        # keep_largest, matching every other cutout in this file (1380, 1593,
        # 2036). This was the only one without it, so it was the only one that
        # kept the stray duplicates a distilled checkpoint produces - and on
        # sdxl-turbo at guidance 0 the negative prompt cannot suppress them,
        # which is the whole reason _isolate_largest_sprite exists.
        #
        # Gated behind `strip_background` and safe there: a caller asking for a
        # cutout has asserted the image contains one object. It is NOT free -
        # sparks off a torch, or leaves detached from a tree, are dropped with
        # the duplicates. That trade is the one the rest of the file already
        # makes, and a stray copy of the subject is the worse artefact.
        #
        # Run as two explicit stages rather than one `keep_largest=True` call.
        # Identical pixels out - `remove_background(keep_largest=True)` IS
        # flood-fill-then-isolate - but the count in between is what lets the
        # refusal below name which stage ate the subject. Without it the guard
        # can only see the total and has to guess at the cause, which is what
        # it used to do, and it guessed wrong. See the refusal block.
        import numpy as _np

        def _opaque_frac(im):
            return float((_np.asarray(im.convert("RGBA"))[..., 3] >= 128).mean())

        img = remove_background(img, keep_largest=False)
        opaque_after_fill = _opaque_frac(img)

        _arr = _np.asarray(img.convert("RGBA")).copy()
        img = Image.fromarray(_isolate_largest_sprite(_arr), mode="RGBA")
        opaque_after_isolate = _opaque_frac(img)

        # A PEDESTAL IS NOT BACKGROUND, so remove_background cannot touch it.
        #
        # The patch under a generated entity is fused to its feet: not
        # border-connected, so the flood fill walks past it, and not a separate
        # blob, so _isolate_largest_sprite walks past it too. That is why
        # NEGATIVE_SINGLE carries ground terms at all. Prompting is not a
        # reliable second line here either - this task takes the CALLER's
        # negative prompt, and on the distilled checkpoints it is usually run
        # with, resolve_sampling_params strips it entirely because guidance 0
        # disables classifier-free guidance. So the geometry is the only stage
        # that can be depended on.
        #
        # require_legs=True is what makes this safe to apply unconditionally to
        # an arbitrary entity. something2 asks for barrels, bushes, rocks and
        # chests as readily as for characters, and every one of those is
        # legitimately widest at its base - cutting there amputates the subject.
        # The guard declines whenever the shins are not clearly narrower than
        # the body, which on non-humanoid subjects is most of the time.
        img = strip_ground_patch(img, require_legs=True)

        # A cutout that did not cut is the dangerous outcome, not a loud one.
        #
        # something2 composites entity images over terrain, so every one must be
        # RGBA with a transparent surround. An opaque 512x512 square is a
        # perfectly good picture of a tree and a field of grey blocks in the
        # game, and nobody notices until a player looks at it. So measure the
        # result and refuse rather than return it.
        alpha = _np.asarray(img.convert("RGBA"))[..., 3]
        clear = float((alpha < 128).mean())

        # ONLY THE UNAMBIGUOUS CASES ARE REFUSED HERE. Two attempts at detecting
        # a subtler failure were written and measured and BOTH were wrong:
        #
        #   "under 2% transparent means it failed" - a full-frame grass texture
        #   came back 15.6% transparent, sailing past the floor. The flood fill
        #   had chewed 15.6% off a texture's edges, which is not a cutout.
        #
        #   "a real cutout has a clear border ring" - backwards twice over. A
        #   legitimate tree cutout measured 54.3% transparent with only 40% of
        #   its border clear, because the subject touched all four edges; while
        #   the chewed grass scored HIGH, since flood fill removes only
        #   border-connected pixels and so always clears the border it ate.
        #
        # "Object cut out" versus "texture with its edges eaten" is not
        # recoverable from alpha statistics, and a third guess would be a third
        # confident wrong answer. So: refuse what is certainly broken, measure
        # the rest, and hand the numbers to the caller who knows what they asked
        # for.
        transparent = alpha < 128
        ring = _np.zeros_like(transparent)
        ring[0, :] = ring[-1, :] = True
        ring[:, 0] = ring[:, -1] = True
        border_clear = float(transparent[ring].mean())

        if clear < 0.02:
            return {"error": (
                "cutout produced no transparency (%.1f%%): the subject is not "
                "separable from its background. This would be an opaque square. "
                "Reword to isolate the subject on a flat background, or request "
                "without cutout." % (clear * 100)),
                "error_kind": "cutout_failed"}

        # A BACKGROUND THAT SURVIVED. The 2% floor above let these through as
        # successes, and they reached the game as opaque squares with a painted
        # transparency checker in them. CUTOUT_MIN_CLEAR sits in a measured
        # gap (2026-09-29, 1024px, production path, .ai/specs/transparent-cutouts/):
        #
        #   broken:  fast Qwen checker 3.4-17.9% (9/9), SDXL leftovers 10.4%, 18.5%
        #   clean:   fast Qwen 41.4-64.4% (12/12), SDXL 56-95%; the 27 cutouts
        #            served before 2026-09-10 ran 66.9-97%
        #
        # Only on this path, which asserts ONE object - a texture never gets
        # here, so the chewed-grass case below cannot be refused by this. A
        # refusal is cutout_failed, so the retry loop tries another seed first.
        # Known miss: an SDXL chest at 26.8% with grey backdrop left in passes.
        if clear < CUTOUT_MIN_CLEAR:
            return {"error": (
                "cutout left most of the background in place (only %.1f%% "
                "transparent, the floor is %.0f%%): the backdrop could not be "
                "separated from the subject - typically a transparency "
                "checkerboard painted into the image. Returning it would ship "
                "an opaque square." % (clear * 100, CUTOUT_MIN_CLEAR * 100)),
                "error_kind": "cutout_failed"}

        # AND THAT WAS A THIRD CONFIDENT WRONG ANSWER - it was `clear > 0.97`.
        #
        # Measured 2026-09-10 over the 27 entity cutouts this box has actually
        # served, all 1024x1024. They run from 66.9% clear (a gear shift) up to
        # **96.95%** (a crude band) and 96.94% (obsidian greaves), with an iron
        # spear at 95.25% and an arrow at 94.74%. The four refusals in the same
        # window were a wand at 97.7%, two blades at 97.8% and a helm at 98.5%.
        #
        # There is no gap. The threshold ran straight through the middle of a
        # continuous distribution, and every case it caught was a THIN OBJECT -
        # wand, blade, helm - sitting next to accepted thin objects a hair's
        # width below the line. A ring passed at 96.95% and a helm was refused
        # at 98.5% for the same reason: at 1024x1024 a small pixel-art object
        # is simply a small fraction of the frame. 97.7% clear is still ~24,000
        # opaque pixels, which is a wand, not a wiped image.
        #
        # The message was wrong about the cause too, and that is the more
        # useful half. "The background flood fill consumed the subject" is a
        # thing `remove_background` CANNOT do: its mask is
        # `colour_match & border_connected`, so it only ever clears pixels
        # within `tolerance` (22) of the sampled corner colour. A subject that
        # differs from the background by more than that is unreachable by the
        # fill, no matter how much of the frame is background. Callers were
        # being told to reword a prompt against a mechanism that was not
        # running.
        #
        # What CAN eat a subject is the stage after it. `_isolate_largest_sprite`
        # keeps exactly one connected blob and deletes the rest - and a thin
        # object is precisely the thing that fragments, so a wand broken into
        # three segments by antialiasing loses two of them silently. That is a
        # real failure with a real signature, so THAT is what is measured now:
        # not how much of the frame is empty, but how much of the subject a
        # later stage threw away.
        #
        # 0.20 SITS IN A MEASURED GAP, and the gap is narrow, so do not nudge
        # this without re-measuring. Run over all 297 cutouts on disk
        # (2026-09-10), the kept-fraction lands at 8.9%, 12.0%, 32.8%, 32.8%,
        # 75.9% and then a long tail at 99-100%. Both sides of the gap were
        # looked at rather than assumed:
        #
        #   8.9%  - noise confetti, no subject anywhere in the frame. Broken.
        #   12.0% - a 12-item contact sheet, which is a known reject class
        #           (CLAUDE.md, the audit_trainable gate) and not one object.
        #   32.8% - SIX PINE TREES, and keeping one is precisely what this
        #           stage is for. Refusing it would break the case the stage
        #           was written to handle.
        #
        # That last one is why the threshold is not higher. The first draft of
        # this rule used 0.35 on the reasoning that "one figure ringed by five
        # small copies leaves the subject far above it" - the docstring case in
        # `_isolate_largest_sprite`. Measured, that is false: the copies are
        # often the SAME SIZE as the subject, so six equal trees put the
        # survivor at 1/6 of the ink and just under 0.35. The rule would have
        # rejected the thing it was meant to protect.
        kept = (opaque_after_isolate / opaque_after_fill
                if opaque_after_fill > 0 else 1.0)
        if kept < 0.20:
            return {"error": (
                "cutout kept only %.0f%% of the subject: isolating the largest "
                "connected shape discarded the rest. The generation was a "
                "contact sheet or noise rather than one object. Reword to ask "
                "for a single centered subject, or request without cutout."
                % (kept * 100)),
                "error_kind": "cutout_failed"}

        # The floor that remains is an ABSURDITY check, not a quality one. The
        # closest legitimate cutout measured is 96.95% clear, so 99.5% sits a
        # factor of six away from anything real - at 1024x1024 it means under
        # ~1,300 opaque pixels left, which is no longer an object of any kind.
        if clear > 0.995:
            return {"error": (
                "cutout removed %.1f%% of the image - there is essentially no "
                "subject left (%d opaque pixels). The generation was probably "
                "near-empty before the cutout ran."
                % (clear * 100, int((alpha >= 128).sum()))),
                "error_kind": "cutout_failed"}

        logger.info("cutout: %.1f%% transparent, border %.0f%% clear, "
                    "isolate kept %.0f%% of subject",
                    clear * 100, border_clear * 100, kept * 100)
        cutout_stats = {"transparent_pct": round(clear * 100, 1),
                        "border_clear_pct": round(border_clear * 100, 1),
                        # Surfaced for the same reason as the rest: a caller
                        # tracking these can see a subject starting to fragment
                        # long before it crosses the refusal line.
                        "isolate_kept_pct": round(kept * 100, 1)}

    filename = f"raw_{uuid.uuid4().hex[:12]}.png"
    filepath = os.path.join(IMAGES_DIR, filename)
    os.makedirs(IMAGES_DIR, exist_ok=True)
    img.save(filepath, format="PNG")

    return {
        "status": "success",
        "file_path": filepath,
        "url": f"/images/{filename}",
        "seed": seed,
        "duration_ms": duration_ms,
        # Surfaced so the CALLER can apply its own policy. It knows whether it
        # asked for a tree or a texture; this process only knows the numbers.
        **({"cutout": cutout_stats} if strip_background else {}),
    }


# Where the worker leaves its last device readout for the API to find.
#
# The round-trip alone is not enough. The worker runs --pool=solo at
# concurrency=1, so while a task is executing it consumes NOTHING from the
# broker - not other tasks, not control messages. Every describe_device sent
# during a generation therefore times out, and the diagnostics panel spent the
# whole of each generation claiming "Worker unreachable" about a worker that was
# busy working. Leaving a snapshot behind gives the API something truthful to
# show for exactly the window where it cannot ask.
DEVICE_SNAPSHOT_KEY = "device:snapshot"


def _cache_device_snapshot(info: dict):
    """Publish a device readout for the API to read while the worker is busy."""
    try:
        # Stamped, because a busy worker and a dead one both fail the round-trip
        # and would otherwise be reported identically. The age does not prove
        # liveness — a long generation and a long outage look alike — but it is
        # the difference between "busy, 12s ago" and "busy, 40 minutes ago",
        # and the second one tells you to go look at the worker.
        _redis_client.set(DEVICE_SNAPSHOT_KEY,
                          json.dumps({**info, "snapshot_at": time.time()}))
    except Exception as e:
        logger.warning(f"Could not cache device snapshot: {e}")


def read_device_snapshot():
    """The worker's last published readout, or None. Safe to call from the API."""
    try:
        raw = _redis_client.get(DEVICE_SNAPSHOT_KEY)
        return json.loads(raw) if raw else None
    except Exception as e:
        logger.warning(f"Could not read the device snapshot: {e}")
        return None


def _read_device_info() -> dict:
    """Device readout, taken in whatever process calls this."""
    info = {
        "device": DEVICE,
        "dtype": str(DTYPE),
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "loaded_pipelines": sorted(pipes.keys()),
    }
    if DEVICE == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update({
            "gpu_name": props.name,
            "vram_total_gb": round(props.total_memory / 1024**3, 1),
            "vram_reserved_gb": round(torch.cuda.memory_reserved(0) / 1024**3, 2),
            "vram_allocated_gb": round(torch.cuda.memory_allocated(0) / 1024**3, 2),
        })
    return info


@celery_app.task(name="tasks.describe_device")
def describe_device():
    """Report the worker's actual compute device.

    The API process cannot answer this about itself: compose pins it to
    COMPUTE_DEVICE=cpu so it never holds VRAM, while the worker runs on cuda.
    Any device readout taken in the API would therefore always say "cpu" and be
    actively misleading. Ask the process that actually runs inference.
    """
    info = _read_device_info()
    _cache_device_snapshot(info)
    return info


@celery_app.task(name="tasks.gpu_probe")
def gpu_probe():
    """Prove the worker's CUDA context still works. Cheap, and runs in-process.

    WHY THIS EXISTS, and why it cannot be an HTTP route

    On 2026-09-04 the card filled, `dxgkio_make_resident` returned ENOMEM, and
    this worker's CUDA context was left permanently faulted. Every generation
    failed for hours - with a DIFFERENT error each time depending on how far the
    call got before touching the dead context ("device not ready", a c10::Half
    dtype mismatch in the VAE at 512, a CUDACachingAllocator INTERNAL ASSERT at
    1024). Three symptoms, one cause, and two sessions chased the symptoms.

    Nothing caught it. `GET /` and `/docs` answered 200 throughout, because the
    API process is pinned to COMPUTE_DEVICE=cpu and has no CUDA context to be
    broken. A health check pointed at the API reports green while the GPU is
    dead, which is worse than no check at all.

    The trap for anyone writing a replacement: the fault is **process-local to
    this worker's main process**. A probe that shells out, or that runs in the
    API, or that `docker exec`s a fresh python, creates a NEW context, finds it
    healthy, and tells you the GPU is fine. It has to execute here, as a task,
    in the process that owns the broken context. `--pool=solo` guarantees that
    is the same process that runs inference.

    Deliberately does NOT load a pipeline. A few KB and one matmul is enough to
    make the driver hand back a real answer; loading ~7GB of SDXL to answer
    "is the context alive" would itself be a way to run the card out of memory.
    """
    import torch
    if not torch.cuda.is_available():
        return {"ok": DEVICE != "cuda", "device": DEVICE,
                "why": "no CUDA device visible; fine on a CPU worker, "
                       "a fault on a CUDA one"}
    try:
        # Touch the allocator and the compute path, then synchronise. Without
        # the synchronize() a faulted context can return from the matmul
        # without having executed it, and the probe passes a dead card.
        x = torch.randn(64, 64, device="cuda", dtype=torch.float16)
        y = (x @ x).sum().item()
        torch.cuda.synchronize()
        del x
        free_b, total_b = torch.cuda.mem_get_info()
        reserved_b = torch.cuda.memory_reserved()
        allocated_b = torch.cuda.memory_allocated()
        mb = lambda b: round(b / 1024 / 1024)  # noqa: E731

        # `free` alone is NOT the headroom, and reading it as such is how the
        # first version of this probe reported OK at the edge of a cliff.
        #
        # Measured 2026-09-04 22:34, with the box healthy and serving: free was
        # **0 MB**. That is the NORMAL warm state - PyTorch's caching allocator
        # holds essentially the whole card and `expandable_segments:True` means
        # it does not hand it back to the driver. So warning on "free is low"
        # would fire constantly and mean nothing.
        #
        # What actually matters is what the next allocation can draw on: what
        # the driver still has, PLUS what torch has reserved but is not using
        # and can therefore reuse without asking the driver. When THAT figure
        # is small, the next pipeline load has to ask WDDM for memory it does
        # not have, and `dxgkio_make_resident` returns ENOMEM - which is the
        # trigger behind all three faults on 2026-09-04.
        headroom_b = free_b + (reserved_b - allocated_b)
        return {
            "ok": y == y,  # NaN fails this; a faulted matmul often returns NaN
            "device": DEVICE,
            "free_mb": mb(free_b),
            "total_mb": mb(total_b),
            "reserved_mb": mb(reserved_b),
            "allocated_mb": mb(allocated_b),
            "headroom_mb": mb(headroom_b),
            # WHAT "TIGHT" HAS TO MEAN DEPENDS ON WHETHER A LOAD IS COMING.
            #
            # This was a flat `headroom < 7000`, on the reasoning that an SDXL
            # fp16 pipeline is ~7GB and the next load is a coin flip below
            # that. True - but only when there is a next load. Once a pipeline
            # is resident and the caller keeps asking for the same model,
            # nothing is loaded again; the next request needs the INFERENCE
            # peak, not the load.
            #
            # That gap became a live wrong answer once cached VRAM started
            # being released after each generation (`release_vram_cache`). The
            # steady state is now reserved ~6.8GB with ~4.4GB headroom, and the
            # flat rule called that TIGHT and said "do not start a batch here"
            # - immediately after a 12-image batch ran clean in exactly that
            # state, with zero faults.
            #
            # So ask the question that matters: is there room for what happens
            # NEXT. With tiled decode the measured inference peak is ~1,346MB
            # above the resident baseline (2026-09-10); 2GB carries that with
            # margin. With no pipeline resident the old ~7GB figure stands,
            # because a load really is coming.
            "pipeline_resident": bool(pipes),
            "headroom_needed_mb": 2000 if pipes else 7000,
            "headroom_tight": mb(headroom_b) < (2000 if pipes else 7000),
            # Every figure above is GUEST-side. Under WSL2 none of it sees host
            # allocations: this read 1342MB used while Windows showed 11601MB of
            # the same 12GB card. Note that 11.6GB is NOT a leak signature - a
            # healthy warm worker holds about the same. Check
            # (Get-Counter '\GPU Process Memory(*)\Dedicated Usage') on Windows.
            "note": "all figures guest-visible only; see docstring",
        }
    except Exception as e:
        return {"ok": False, "device": DEVICE,
                "error": f"{e.__class__.__name__}: {e}"}


@celery_app.task(name="tasks.warm_model_task", bind=True)
def warm_model_task(self, llm_name: str, pipeline_type: str = "text2img"):
    """Download and load a model into the worker without generating anything.

    Exists because model download time counts against generation timeouts.
    something2 caps a provider call at 5 minutes by default and does not support
    submit/poll, so the first request for an uncached 7GB checkpoint fails there
    no matter how the request is written. Warm the cache out-of-band instead,
    then every real request hits an already-resident pipeline.
    """
    started = time.time()
    logger.info(f"Warming '{llm_name}' ({pipeline_type})...")
    if persistent_qwen(llm_name):
        # The gateway switch before this body usually started the process
        # already; ensure() is then a no-op and this just reports it.
        err = _qwen_server_ensure(llm_name)
        elapsed = time.time() - started
        if err:
            logger.error(f"Warm failed for '{llm_name}': {err}")
            return {"status": "error", "model": llm_name,
                    "elapsed_s": round(elapsed, 1), "error": err}
        logger.info(f"Warmed '{llm_name}' (persistent Qwen process ready)")
        return {"status": "ok", "model": llm_name, "elapsed_s": round(elapsed, 1),
                "device": DEVICE, "loaded": ["qwen_server:" + llm_name]}
    p = get_sd_pipeline(llm_name, pipeline_type)
    elapsed = time.time() - started
    if not p:
        logger.error(f"Warm failed for '{llm_name}' after {elapsed:.0f}s")
        return {"status": "error", "model": llm_name, "elapsed_s": round(elapsed, 1),
                "error": "pipeline failed to load"}
    logger.info(f"Warmed '{llm_name}' in {elapsed:.0f}s")
    return {"status": "ok", "model": llm_name, "elapsed_s": round(elapsed, 1),
            "device": DEVICE, "loaded": sorted(pipes.keys())}


# ---------------------------------------------------------------------------
# Image EDITING (instruction-driven), as opposed to generation.
# ---------------------------------------------------------------------------
#
# img2img changes an image by re-denoising it, so it cannot follow an
# instruction - it has no notion of "remove that" or "turn him to face left",
# only "stay this close to the original". That is the limitation the README's
# step 2 section runs into: pose IS composition, and img2img preserves
# composition.
#
# Qwen-Image-Edit takes the source image AND a natural-language instruction.
#
# The checkpoint is pre-quantised NF4. The unquantised pipeline is ~55GB with a
# 15.45GB fp16 text encoder, which does not fit a 12GB card; NF4 puts the
# transformer at 10.71GB and the encoder at 5.80GB, and ships it that way so
# there is nothing to quantise at load. Requires `bitsandbytes` installed -
# BitsAndBytesConfig imports fine without it and then from_pretrained raises.
#
# Capabilities are LoRAs on ONE base, the same pattern as the pixel-art LoRAs:
# ~0.5GB per capability instead of a separate multi-GB model per task.
# Chosen by TRANSFORMER size, not total size. See .ai/decisions/0002.
# Qwen-Image-Edit-2511 NF4 was tried first and does not fit: its transformer is
# 10.71GB and bitsandbytes 4-bit layers cannot be split or CPU-offloaded, so it
# must be wholly resident, leaving ~0.75GB of an 11.7GB card for the activations
# of a 20B model. FLUX Kontext's NF4 transformer is 6.24GB, which leaves ~5GB.
# Its T5 encoder is a comparable 5.89GB but DOES offload to CPU.
FLUX_EDIT_BASE = "Meatfucker/Flux.1-Kontext-dev-bnb-nf4"

# WHICH EDITOR /api/edit RUNS. Changed 2026-10-21; see .ai/decisions/0015.
#
# "qwen-gguf" is Qwen-Image-Edit-2511 through `qwen_edit.py` - the same model,
# quant and Lightning LoRA the /api/jobs sheet builder already runs, in the
# same two memory-disjoint passes. "flux-nf4" is the original FLUX Kontext NF4
# path below (`get_edit_pipeline`), kept behind this switch rather than deleted
# because its comments ARE the measurement of why NF4 editing does not fit a
# 12GB card.
#
# The reason for the switch is not that Kontext was worse. It is that the
# Kontext weights are not on this machine and cannot be fetched: models.toml
# lists the repo under [[dead]], so `make provision` never pulls it, and the
# worker runs HF_HUB_OFFLINE=1. Every /api/edit call therefore died in
# from_pretrained with "the model is not fully cached locally" - the endpoint
# was reachable and could not work. All five Qwen-Image-Edit repos ARE cached
# (verified 2026-10-21), so this route costs no download at all.
#
# Note the paradox this resolves: the comment above says Qwen-Image-Edit "does
# not fit this card", and that is true of its bitsandbytes NF4 build, whose
# 10.71GB transformer must be wholly resident. It is NOT true of the Q2_K GGUF
# (7.1GB), which is the whole reason qwen_edit.py exists. Read its docstring
# before reaching for the NF4 numbers again.
EDIT_ENGINE = os.environ.get("EDIT_ENGINE", "qwen-gguf").strip().lower()

# What the DB row and /api/edit-capabilities report as the model that ran.
# Derived from EDIT_ENGINE so the gallery cannot attribute a Qwen failure to
# FLUX - which is the exact mistake the sprite_images comment in main.py
# records having been made the other way round.
EDIT_BASE = (FLUX_EDIT_BASE if EDIT_ENGINE == "flux-nf4"
             else "unsloth/Qwen-Image-Edit-2511-GGUF")

# Editing is still OFF by default, and the endpoint refuses rather than trying.
#
# The original reason was specific to the NF4 path: loading it needed all
# 12.52GB of weights in system RAM, the WSL VM was capped at 11GB, and the
# kernel OOM-killed the Celery worker mid-load - silently, at component 4 of 7,
# with no traceback - taking plain sprite generation down until the worker
# respawned. That cap is now 42GB (~38GB available, measured 2026-10-21), and
# the qwen-gguf route runs in a SUBPROCESS, so even a hard kill costs one edit
# rather than the worker.
#
# It stays opt-in anyway, because an edit still takes the whole card for the
# duration and the gateway hands it the same slot as an hour-long sheet build.
# EDIT_ENABLED=1 is set in compose/develop/.env on this host. Note the
# spelling: EDIT_ENABLE (no D) is read by nothing and leaves the endpoint
# answering 503 with the variable visibly set in the container.
EDIT_ENABLED = os.environ.get("EDIT_ENABLED", "").strip().lower() in ("1", "true", "yes")
EDIT_UNAVAILABLE_REASON = (
    "Image editing is disabled on this host. Set EDIT_ENABLED=1 on BOTH the "
    "sprite-generator and sprite-worker services (the API answers this 503 "
    "from the same constant the worker reads) and recreate the containers - a "
    "plain restart does not re-read the environment. An edit holds the whole "
    "card for its duration, which is why it is opt-in. SDXL img2img and "
    "ControlNet cover image-to-image without it."
)

# How much VRAM the editing pipeline needs free before it may start loading.
#
# This is a PREFLIGHT GATE, not a placement budget. It used to be documented as
# the latter - "max_memory keeps a margin" - but nothing ever passed max_memory
# or device_map to from_pretrained, so the margin it described did not exist.
# bitsandbytes places 4-bit weights on the card as from_pretrained walks the
# checkpoint, with nothing to stop it, and the card fills partway through.
#
# Measured on the 12GB card: at "8GiB" the pipeline loaded (11752MiB resident)
# and then died mid-inference with "CUDA driver error: device not ready" - an
# out-of-memory wearing a driver fault's clothing. Worse, that failure leaves
# the CUDA context unusable, so the NEXT request fails differently, with
# "!handles_.at(i) INTERNAL ASSERT FAILED ... CUDACachingAllocator", and the one
# after that with "Cannot copy out of meta tensor". Only a worker restart clears
# it, and in the meantime plain sprite generation is broken too.
#
# So refusing up front is worth more than any placement tuning: one declined
# edit costs nothing, one attempted edit costs every task behind it.
#
# The gate is not academic on this host. llm-server holds 8-9GB of the card
# while a chat model is awake and only releases it after --sleep-idle-seconds,
# so "free VRAM" here routinely means 3GB, not 11.7GB.
EDIT_GPU_BUDGET = os.environ.get("EDIT_GPU_BUDGET", "6GiB")

# Weights that must be resident in system RAM to load the NF4 pipeline. Checked
# against MemAvailable for the same reason as the VRAM gate: the documented
# failure mode here is the kernel OOM-killing the worker mid-load, which takes
# generation down with it and leaves no traceback to read afterwards.
EDIT_HOST_RAM_NEEDED = os.environ.get("EDIT_HOST_RAM_NEEDED", "12.5GiB")


def _parse_bytes(spec: str) -> int:
    """'6GiB' / '12.5GiB' / '6GB' -> bytes. Accepts a bare number as GiB."""
    s = str(spec).strip().lower().replace("b", "")
    mult = 1024 ** 3
    if s.endswith("gi"):
        s = s[:-2]
    elif s.endswith("g"):
        s, mult = s[:-1], 1000 ** 3
    elif s.endswith("mi"):
        s, mult = s[:-2], 1024 ** 2
    elif s.endswith("m"):
        s, mult = s[:-1], 1000 ** 2
    return int(float(s) * mult)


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

# Source images are downscaled to this before editing. 1024px input pushed the
# activations past the card even with weights capped; 512 is also what the
# sprite pipeline works at natively.
EDIT_MAX_SIDE = int(os.environ.get("EDIT_MAX_SIDE", "512"))
# No LoRAs. The two that were wanted -
# fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA (turn the subject) and
# prithivMLmods/Qwen-Image-Edit-2511-Object-Remover (remove an object) - are
# trained against Qwen-Image-Edit, whose transformer does not fit this card.
# A LoRA's ranks are tied to the UNet it was trained on, so they cannot move to
# FLUX Kontext.
#
# The capability is not lost: FLUX Kontext is an instruction-editing model and
# does both of those from the prompt alone ("remove the shield", "show this
# character from the side"). That is what it was built for; the Qwen LoRAs exist
# to teach a general editor one trick each.
EDIT_LORAS = {}


# Why the last load attempt returned None. The task reports this instead of
# "Editing pipeline failed to load", which named no cause and sent anyone
# debugging it to the worker log to find out what the API already knew.
_edit_load_error = None


def _refuse_edit(reason: str):
    """Record and log why the editing pipeline will not load, then return None."""
    global _edit_load_error
    _edit_load_error = reason
    logger.error(reason)
    return None


def get_edit_pipeline(lora: str = None):
    """Load the NF4 editing pipeline, optionally with a capability LoRA.

    Always uses enable_model_cpu_offload rather than .to("cuda"): the NF4
    transformer alone is ~10.7GB against ~11.7GB free, so the text encoder has
    to be evicted after it has encoded the prompt. Offload does exactly that,
    and it is why this is slow but possible at all on this card.

    Returns None on refusal or failure; the reason is in `_edit_load_error`.
    """
    global _edit_load_error
    _edit_load_error = None

    if not EDIT_ENABLED:
        return _refuse_edit(EDIT_UNAVAILABLE_REASON)

    if EDIT_ENGINE != "flux-nf4":
        # Unreachable through edit_image_task, which dispatches on EDIT_ENGINE
        # before it gets here. The guard is for the NEXT caller: this function
        # is the only thing in the file that looks like "the editing pipeline",
        # and the weights it wants are not on this machine and cannot be
        # fetched offline, so an import-and-call would fail several minutes in
        # with an error about a cache rather than about a choice.
        return _refuse_edit(
            f"The FLUX Kontext NF4 editor is not the active engine "
            f"(EDIT_ENGINE={EDIT_ENGINE!r}). /api/edit runs Qwen-Image-Edit "
            f"through qwen_edit.py; see .ai/decisions/0015. Set "
            f"EDIT_ENGINE=flux-nf4 and provision {FLUX_EDIT_BASE} to use this "
            f"path."
        )

    global pipes
    cache_key = f"__edit__{FLUX_EDIT_BASE}_{lora or 'nolora'}"
    if cache_key in pipes:
        return pipes[cache_key]

    log_cuda_details_once()

    # Same eviction rule as get_sd_pipeline, and it matters more here: this
    # pipeline wants nearly the whole card.
    if DEVICE == "cuda" and pipes:
        logger.info(f"Evicting {len(pipes)} pipeline(s) before loading the editor: "
                    f"{sorted(pipes.keys())}")
        pipes.clear()
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    # Preflight. Refuse BEFORE touching the checkpoint.
    #
    # Every failure mode below is one that, once entered, cannot be recovered
    # inside this process: an OOM part-way through bitsandbytes placement leaves
    # the CUDA context unusable for every later task, and a host-RAM OOM has the
    # kernel kill the worker outright. Both are cheap to predict and impossible
    # to undo, which is the whole argument for checking first.
    if DEVICE == "cuda":
        need = _parse_bytes(EDIT_GPU_BUDGET)
        free, total = torch.cuda.mem_get_info()
        if free < need:
            return _refuse_edit(
                f"Not enough free VRAM to load the editing pipeline: "
                f"{free / 1024**3:.1f}GiB free of {total / 1024**3:.1f}GiB, need "
                f"{need / 1024**3:.1f}GiB (EDIT_GPU_BUDGET={EDIT_GPU_BUDGET}). "
                f"Something else holds the card - llm-server keeps a chat model "
                f"resident until it has been idle for --sleep-idle-seconds. "
                f"Loading anyway fills the card mid-placement and poisons the "
                f"CUDA context for every later task."
            )

    ram_need = _parse_bytes(EDIT_HOST_RAM_NEEDED)
    ram_free = _host_ram_available()
    if 0 <= ram_free < ram_need:
        return _refuse_edit(
            f"Not enough system RAM to load the editing pipeline: "
            f"{ram_free / 1024**3:.1f}GiB available, need "
            f"{ram_need / 1024**3:.1f}GiB. Loading anyway gets the worker "
            f"OOM-killed mid-load, silently and with no traceback. "
            f"See .ai/decisions/0002."
        )

    try:
        from diffusers import FluxKontextPipeline
        logger.info(f"Loading editing pipeline '{FLUX_EDIT_BASE}' (NF4)...")

        common = dict(
            torch_dtype=DTYPE, cache_dir="/models",
            token=os.environ.get("HF_TOKEN") or None,
        )

        # There is no placement budget on the load itself, and there cannot be
        # a useful one.
        #
        # bitsandbytes places 4-bit weights on the GPU as from_pretrained walks
        # the checkpoint, before any offload hook can run. The transformer is
        # 10.71GB and the text encoder 5.80GB - 16.5GB - so if the card is
        # short, from_pretrained fills it partway through and dies with "CUDA
        # driver error: device not ready", which reads like a driver fault
        # rather than the out-of-memory it actually is.
        #
        # device_map="balanced" + max_memory does bound placement, and this
        # comment used to claim that is what happens here. It is not, and it
        # must not be: a static device map has no runtime hooks, so calling the
        # offloaded T5 afterwards dies with "Cannot copy out of meta tensor".
        # See the note on enable_model_cpu_offload below. The load stays
        # unbounded; the EDIT_GPU_BUDGET preflight above is what keeps it from
        # being attempted on a card that cannot take it.
        if DEVICE == "cuda":
            try:
                # enable_model_cpu_offload FIRST, not device_map.
                #
                # device_map="balanced" places correctly - measured: transformer
                # on cuda:0, T5 on cpu, 6.62GB allocated - but it is a STATIC
                # map with no runtime hooks, so calling the offloaded T5 dies
                # with "Cannot copy out of meta tensor; no data!".
                #
                # enable_model_cpu_offload installs hooks that move each module
                # to the GPU as it is called and evict it afterwards. The
                # transformer (6.24GB) and T5 (5.89GB) are never needed at the
                # same instant, so the peak is one of them plus VAE and CLIP,
                # rather than the 12.5GB sum that does not fit.
                pipe = FluxKontextPipeline.from_pretrained(FLUX_EDIT_BASE, **common)
                pipe.enable_model_cpu_offload()
                logger.info("Editing pipeline loaded with model CPU offload.")
                pipes[cache_key] = pipe
                return pipe
            except Exception as dm_err:
                # Model-level offload could not even load. Fall back to
                # SEQUENTIAL offload, which moves weights a submodule at a time
                # instead of a whole component: far slower, but its peak is a
                # fraction of one component rather than all of one.
                logger.warning(
                    f"Model CPU offload failed ({dm_err.__class__.__name__}: "
                    f"{dm_err}); retrying with sequential CPU offload."
                )
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                pipe = FluxKontextPipeline.from_pretrained(FLUX_EDIT_BASE, **common)
                pipe.enable_sequential_cpu_offload()
                pipes[cache_key] = pipe
                return pipe
        else:
            pipe = FluxKontextPipeline.from_pretrained(FLUX_EDIT_BASE, **common)

        if lora:
            repo = EDIT_LORAS.get(lora, lora)
            try:
                logger.info(f"Loading edit LoRA '{repo}'...")
                pipe.load_lora_weights(repo, cache_dir="/models",
                                       token=os.environ.get("HF_TOKEN") or None)
                # NOT fused. fuse_lora writes into the base weights, and these
                # are NF4-quantised - fusing into 4-bit tensors is not supported
                # and silently degrades or raises. Keep the adapter separate.
                logger.info(f"Edit LoRA '{repo}' loaded (not fused: base is NF4).")
            except Exception as e:
                logger.warning(f"Could not apply edit LoRA '{repo}': "
                               f"{e.__class__.__name__}: {e}. Continuing without it.")

        # Only the CPU branch reaches here — the CUDA branch above returns from
        # inside its try/except, having already installed offload hooks. Nothing
        # to place on the GPU at this point.
        if DEVICE != "cuda":
            pipe.to(DEVICE)
        pipes[cache_key] = pipe
    except Exception as e:
        _edit_load_error = f"Editing pipeline failed to load: {e.__class__.__name__}: {e}"
        logger.error(f"Error loading editing pipeline: {e}", exc_info=True)
        return None
    return pipes[cache_key]


# Wall-clock ceiling on one Qwen edit subprocess.
#
# Generous on purpose: cold, it pays the text-encoder load, the 7.1GB GGUF
# placement and two LoRA injections before the first of 4 steps runs. The sheet
# lane measures ~24s per image once warm, so this is a hang detector, not a
# budget. The worker is --pool=solo, so a child that never exits would hold
# every later job - images, tiles and audio alike - until someone noticed.
QWEN_EDIT_TIMEOUT_S = float(os.environ.get("QWEN_EDIT_TIMEOUT_S", "900"))

# What each STAGE line the child prints means for the progress bar. The child
# emits them (qwen_edit._edit_one); anything else it writes is kept only as the
# tail of an error message.
_EDIT_STAGE_PCT = {"encode": 10, "denoise": 35}


def _run_qwen_edit(task_id, argv: list) -> str | None:
    """Run `qwen_edit.py edit-one` as a child. Returns an error, or None.

    A sibling of _run_qwen_stage rather than a reuse of it: that one dispatches
    its timeout and its progress parsing off qwen_t2i.py's stage names, neither
    of which applies here. What they share is the reason for being subprocesses
    at all - see _run_qwen_stage's docstring.
    """
    import subprocess
    import threading

    cmd = [sys.executable,
           os.path.join(os.path.dirname(__file__), "qwen_edit.py"),
           "edit-one"] + argv
    logger.info("edit %s: %s", task_id, " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    timed_out = threading.Event()

    def _kill():
        timed_out.set()
        proc.kill()   # closes stdout, which ends the read loop below

    watchdog = threading.Timer(QWEN_EDIT_TIMEOUT_S, _kill)
    watchdog.daemon = True
    watchdog.start()
    tail: list = []
    try:
        for line in proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            if line.startswith("STAGE "):
                stage = line.split(None, 1)[1]
                update_task_record(
                    task_id, progress_pct=_EDIT_STAGE_PCT.get(stage, 0),
                    progress_msg=f"Editing: {stage}")
                logger.info("edit %s: stage %s", task_id, stage)
                continue
            tail.append(line)
            del tail[:-15]
            if line.startswith(("[", "DONE", "ERROR", "Traceback")) or "Error" in line:
                logger.info("edit %s: %s", task_id, line)
        rc = proc.wait()
    finally:
        watchdog.cancel()

    if timed_out.is_set():
        return (f"The edit was killed after {QWEN_EDIT_TIMEOUT_S:.0f}s with no "
                f"result - treated as hung. Last output: "
                + " | ".join(tail[-4:]))
    if rc == 0:
        return None
    err = f"The edit failed (exit {rc}): " + " | ".join(tail[-6:])
    # The child owns its own CUDA context, so a fault there never reached the
    # worker's breaker. Same handling as _read_qwen_stage: stop sending work
    # and let the half-open probe decide.
    if is_cuda_fault(RuntimeError("\n".join(tail))):
        logger.error("edit %s hit a CUDA fault signature; tripping the "
                     "breaker.", task_id)
        trip_gpu_breaker(RuntimeError(err))
    return err


@celery_app.task(name="tasks.edit_image_task", bind=True)
def edit_image_task(self, source_path: str, instruction: str, lora: str = None,
                    steps: int = 0, cfg_scale: float = 1.0, seed: int = None,
                    transparent: bool | None = None):
    """Apply a natural-language edit to an existing image.

    `steps=0` means "whatever the engine's distillation wants" - 4 with the
    Lightning LoRA on the Qwen path. It is 0 rather than 4 so that a caller who
    omits it does not pin a step count to one engine's quirk.

    `transparent=None` means "match the source" - see _edit_qwen.
    """
    task_id = self.request.id
    logger.info(f"Task {task_id} editing '{source_path}' with '{instruction}' "
                f"(engine={EDIT_ENGINE}, lora={lora})")

    if not os.path.exists(source_path):
        update_task_record(task_id, error_msg=f"Source image not found: {source_path}")
        return {"error": f"Source image not found: {source_path}"}

    if seed is None or seed < 0:
        seed = random.randint(0, 10**9)

    if EDIT_ENGINE == "flux-nf4":
        return _edit_flux(task_id, source_path, instruction, lora, steps or 20,
                          cfg_scale, seed)
    return _edit_qwen(task_id, source_path, instruction, steps, seed,
                      transparent)


# How many times an edit may be regenerated on a fresh seed before giving up,
# and how far the result's framing may drift from the source's before it counts
# as a reframe rather than an edit.
#
# Both exist because of one measurement (0015): this editor re-renders the
# whole image, and whether it KEEPS the composition is a property of the seed.
# The same request on the same source returned 61.3% transparent on one seed
# and an unusable 12.7% zoom into foliage on another. Nothing in the response
# distinguished them.
#
# 1.6 is deliberately loose. A real edit changes the subject's extent a little
# - removing a figure standing beside a tree legitimately shrinks the opaque
# area - so this is sized to catch a RECOMPOSITION, not to police a few per
# cent. The measured separation is wide enough that it does not need to be
# tight: good edits landed at ratio 0.99, reframes at 2.2, 3.1 and 4.7.
EDIT_ATTEMPTS = int(os.environ.get("EDIT_ATTEMPTS", "3"))
EDIT_FRAMING_TOLERANCE = float(os.environ.get("EDIT_FRAMING_TOLERANCE", "1.6"))


def _opaque_share(path) -> float | None:
    """Share of pixels that are opaque, or None if it cannot be read.

    This is the framing proxy. It only means anything when the image HAS
    alpha - on an opaque source it is 1.0 either side and carries no signal,
    which is why the caller only consults it on the transparent path.
    """
    try:
        import numpy as _np
        im = Image.open(path).convert("RGBA")
        return float((_np.asarray(im)[..., 3] >= 128).mean())
    except Exception as e:
        logger.warning("could not measure the framing of %s (%s)", path, e)
        return None


def _edit_qwen(task_id, source_path, instruction, steps, seed, transparent=None):
    """One edit, regenerated on a new seed when the model recomposes instead.

    The retry is the same lever generate_core_task and generate_raw_task pull,
    and for the same reason: the failure is seeded, so a fresh seed is the only
    dial that moves it. Re-sending the identical request cannot help, which is
    exactly the loop 0015 records something2 getting stuck in against the old
    editor.

    Only a REFRAME is retried. A failed child is not - that is the storm the
    GPU breaker exists to stop - and neither is a merely disappointing edit,
    which this cannot see.
    """
    if transparent is None:
        transparent = _has_alpha(source_path)

    # No alpha means no framing signal (see _opaque_share), so there is nothing
    # to check and the first result stands.
    src_share = _opaque_share(source_path) if transparent else None
    attempts = max(1, EDIT_ATTEMPTS)
    lo, hi = 1.0 / EDIT_FRAMING_TOLERANCE, EDIT_FRAMING_TOLERANCE
    result, ratio, got = {}, None, None

    for attempt in range(1, attempts + 1):
        result = _edit_qwen_once(task_id, source_path, instruction, steps,
                                 seed, transparent)
        if result.get("error") or not src_share:
            return result

        got = _opaque_share(result.get("file_path"))
        ratio = (got / src_share) if got else None
        if ratio is None:
            # Unmeasurable, so nothing to object to. Returning the edit beats
            # discarding a minute of GPU over a failed PNG read.
            return result
        if lo <= ratio <= hi:
            return {**result, "framing_ratio": round(ratio, 2)}

        logger.info("edit %s: the subject was reframed (%.0f%% of the frame "
                    "against the source's %.0f%%, ratio %.1fx) on attempt "
                    "%d/%d", task_id, (got or 0) * 100, src_share * 100, ratio,
                    attempt, attempts)
        if attempt < attempts:
            # Drop the reframed file; the last one is kept so a human can look
            # at what the refusal is talking about.
            try:
                os.remove(result["file_path"])
            except OSError:
                pass
            seed = random.randint(0, 10**9)
            update_task_record(task_id, progress_msg=(
                f"The editor recomposed the image - retrying on a new seed "
                f"({attempt + 1}/{attempts})"))

    msg = (f"The editor recomposed the image instead of editing it on all "
           f"{attempts} seeds: the subject ends up filling {ratio or 0:.1f}x "
           f"as much of the frame as it did in the source. This model re-renders "
           f"the whole image, so it does this to subjects that leave a lot of "
           f"empty space - see .ai/decisions/0015. The last attempt is kept at "
           f"{result.get('url')}.")
    logger.error("edit %s refused: %s", task_id, msg)
    update_task_record(task_id, error_msg=msg, progress_msg="Failed")
    # `status` is DROPPED, not overwritten. The last attempt's result carries
    # status="success" - it is a real file and really was produced - and
    # merging the refusal over it left a dict saying both at once, which a
    # caller testing `status == "success"` reads as an accepted edit. Every
    # other failure here returns {"error": ...} with no status at all, so this
    # matches them rather than inventing a third shape.
    return {k: v for k, v in result.items() if k != "status"} | {
        "error": msg, "error_kind": "edit_reframed"}


def _edit_qwen_once(task_id, source_path, instruction, steps, seed,
                    transparent=None):
    """One attempt. See _edit_qwen for the retry, .ai/decisions/0015 for why.

    `cfg_scale` is NOT passed through, and that is deliberate rather than an
    oversight. `qwen_edit.denoise_only` pins true_cfg_scale to 1.0 because the
    Lightning LoRA is step-distilled: above 1.0 it does not error, it produces
    over-guided washed-out output that reads like a prompt problem - the same
    trap 0002 records for SDXL-Turbo. The API advertises the range as
    [1.0, 1.0] so a caller is not invited to tune a dial that is nailed down.

    `transparent=None` means "match the source", which is the default and the
    whole reason this argument exists. The editor is a text-to-image model and
    returns RGB: measured 2026-10-21, a core that was 60.8% transparent came
    back 0.0% transparent, with the background painted in. Nothing downstream
    survives that - a sheet built from an opaque concept carries its backdrop
    into the game, which is the failure CUTOUT_MIN_CLEAR and the whole
    transparent-cutouts spec exist to prevent. An edit must not silently
    destroy alpha its source had.
    """
    name = f"edit_{uuid.uuid4().hex[:12]}.png"
    path = os.path.join(IMAGES_DIR, name)
    started = time.time()
    update_task_record(task_id, progress_pct=0, progress_msg="Editing...",
                       seed=seed)

    argv = ["--image", source_path, "--instruction", instruction,
            "--out", path, "--seed", str(seed),
            # Square, because denoise_only renders at size x size. Every
            # concept core is already square; a wide source is squashed rather
            # than letterboxed, which is worth knowing before feeding one in.
            "--size", str(EDIT_MAX_SIDE)]
    if steps:
        argv += ["--steps", str(steps)]

    err = _run_qwen_edit(task_id, argv)
    if err:
        logger.error("Edit %s failed: %s", task_id, err)
        update_task_record(task_id, error_msg=err, progress_msg="Failed")
        return {"error": err}
    if not os.path.exists(path):
        err = ("The edit reported success but wrote no file. Check the worker "
               "log for the qwen_edit child's output.")
        update_task_record(task_id, error_msg=err, progress_msg="Failed")
        return {"error": err}

    clear = None
    if transparent is None:
        transparent = _has_alpha(source_path)
    if transparent:
        # AFTER the child has exited, never alongside it. The subprocess holds
        # the 7.1GB transformer for its whole life, and BiRefNet wants the card
        # too; sequencing them is free here because process exit has already
        # returned every byte.
        update_task_record(task_id, progress_pct=90,
                           progress_msg="Removing the background...")
        try:
            import numpy as _np
            out = remove_background(Image.open(path))
            out.save(path)
            clear = float((_np.asarray(out.convert("RGBA"))[..., 3] < 128).mean())
            logger.info("edit %s: cut out, %.1f%% transparent", task_id,
                        clear * 100)
        except Exception as e:
            # Not fatal, and deliberately not retried. The edit itself is the
            # expensive part and it succeeded; an opaque result is still worth
            # returning as long as the caller is told. CUTOUT_MIN_CLEAR is not
            # applied for the same reason - refusing here would throw away a
            # good edit over a cut that can be redone for free.
            logger.warning("edit %s: cutout failed (%s); returning the opaque "
                           "edit", task_id, e)

    ms = (time.time() - started) * 1000
    update_task_record(task_id, file_path=path, duration_ms=ms,
                       progress_pct=100, progress_msg="Complete")
    logger.info(f"Edit complete in {ms/1000:.1f}s -> {name}")
    return {"status": "success", "url": f"/images/{name}", "file_path": path,
            "seed": seed, "duration_ms": ms,
            # Reported rather than enforced, so a caller that needs
            # transparency can see what it actually got.
            "transparent": clear}


def _has_alpha(path, floor: float = 0.02) -> bool:
    """Does this image carry meaningful transparency?

    A floor rather than "has an A channel": a PNG saved as RGBA with a fully
    opaque alpha is common and means the opposite of what the mode suggests.
    """
    try:
        import numpy as _np
        im = Image.open(path)
        if "A" not in im.getbands():
            return False
        return float((_np.asarray(im.convert("RGBA"))[..., 3] < 128).mean()) >= floor
    except Exception as e:
        logger.warning("could not read the alpha of %s (%s); assuming opaque",
                       path, e)
        return False


def _edit_flux(task_id, source_path, instruction, lora, steps, cfg_scale, seed):
    """The retired FLUX Kontext NF4 path, reachable with EDIT_ENGINE=flux-nf4.

    Kept rather than deleted because `get_edit_pipeline`'s comments are the
    measurement of why NF4 editing does not fit this card, and because the
    weights are not on this machine - so this is also the only code that can
    say so in those terms.
    """
    p = get_edit_pipeline(lora)
    if not p:
        reason = _edit_load_error or "Editing pipeline failed to load"
        update_task_record(task_id, error_msg=reason, progress_msg="Failed")
        return {"error": reason}

    src = Image.open(source_path).convert("RGB")
    if max(src.size) > EDIT_MAX_SIDE:
        # Downscale before editing, not after. The activation cost scales with
        # input area, and a 1024px source is what tipped this over the card.
        # LANCZOS rather than NEAREST: the editor is not a pixel-art model and
        # reasons better about a clean downscale than an aliased one.
        before = src.size
        src.thumbnail((EDIT_MAX_SIDE, EDIT_MAX_SIDE), Image.Resampling.LANCZOS)
        logger.info(f"Downscaled source {before} -> {src.size} for editing.")
    started = time.time()
    try:
        update_task_record(task_id, progress_pct=0, progress_msg="Editing...", seed=seed)
        # FLUX Kontext takes guidance_scale, not true_cfg_scale (that is
        # Qwen-Image-Edit's parameter). It is a guidance-distilled model, so the
        # useful range is roughly 2.5-4.0 rather than SD's 7+; higher values
        # over-bake the edit and drift from the source.
        out = p(
            image=src,
            prompt=instruction,
            num_inference_steps=steps,
            guidance_scale=cfg_scale,
            generator=torch.Generator("cpu").manual_seed(seed),
        ).images[0]

        name = f"edit_{uuid.uuid4().hex[:12]}.png"
        path = os.path.join(IMAGES_DIR, name)
        out.save(path)
        ms = (time.time() - started) * 1000
        update_task_record(task_id, file_path=path, duration_ms=ms,
                           progress_pct=100, progress_msg="Complete")
        logger.info(f"Edit complete in {ms/1000:.1f}s -> {name}")
        return {"status": "success", "url": f"/images/{name}", "file_path": path,
                "seed": seed, "duration_ms": ms}
    except Exception as e:
        logger.error(f"Edit failed: {e}", exc_info=True)
        update_task_record(task_id, error_msg=str(e), progress_msg="Failed")
        return {"error": str(e)}


# --- Stranded task reaper -------------------------------------------------

@worker_ready.connect
def _fail_stranded_tasks(**_):
    """Mark rows that claim to be in progress as failed, once, at worker boot.

    This deployment runs exactly one worker at concurrency=1 on the solo pool,
    so when this signal fires nothing can be running. Any row still showing
    "Waiting in queue..." or a partial progress bar is a task whose worker died
    holding it — an OOM kill, a container restart, the file-descriptor collapse
    that motivated the nofile ulimit in docker-compose.yml.

    Those rows never resolved themselves. acks_late is off (deliberately: a task
    that OOM-kills its worker would otherwise be redelivered forever and take
    the worker down on every attempt), so the message is gone with the process
    and nothing was ever going to update the row. One sat at "Waiting in
    queue... 0%" for 45 minutes with a Delete button as its only exit, which is
    what sent someone looking for a bug in Delete.

    Failing them here is what makes them honest — and, because the queue offers
    Retry on failed cards, re-runnable.

    The 30-second floor covers the one race: a task submitted just before this
    signal fires may already be in the prefetch buffer and about to run. Rows
    that young are left alone; if one is genuinely stranded, the next restart
    catches it.
    """
    conn = get_db()
    if not conn:
        logger.warning("Stranded-task reaper skipped: no database connection.")
        return
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE sprite_images
                       SET error = %s, progress_msg = 'Failed'
                     WHERE file_path IS NULL
                       AND (error IS NULL OR error = '')
                       AND deleted = false
                       AND timestamp < NOW() - INTERVAL '30 seconds'
                    """,
                    ("Worker restarted while this task was queued or running, "
                     "so it was lost. Retry to run it again.",),
                )
                if cur.rowcount:
                    logger.warning(
                        f"Marked {cur.rowcount} stranded task(s) as failed: their "
                        f"worker died before they finished."
                    )
    except Exception as e:
        logger.error(f"Stranded-task reaper failed: {e}")
    finally:
        conn.close()

    _fail_stranded_jobs()
    _fail_stranded_training_runs()


# --- Device snapshot upkeep -----------------------------------------------
#
# Refreshed around every task, not only when describe_device runs, because
# describe_device is precisely what cannot run while the worker is busy. These
# three moments bracket the blind window: what the card looked like when the
# task started, and what it looks like the instant it finishes.

@worker_ready.connect
def _reap_pending_on_boot(**_):
    _reap_pending_ghosts()


@worker_ready.connect
def _snapshot_on_boot(**_):
    _cache_device_snapshot(_read_device_info())


@task_prerun.connect
def _snapshot_before_task(**_):
    _cache_device_snapshot(_read_device_info())


@task_postrun.connect
def _snapshot_after_task(**_):
    _cache_device_snapshot(_read_device_info())


# --- Model gateway ------------------------------------------------------------
#
# model_gateway.py holds the rules; these are the worker-side hooks. Spec:
# .ai/specs/model-gateway/plan.md.

# Tasks whose first argument is a jobs-table id, so a deferral can show there.
_JOB_ROW_TASKS = {"tasks.build_tile_job", "tasks.build_sheet_job",
                  "maps.build_map_job", "maps.resolve_map_props",
                  "tasks.build_vfx_job"}


@before_task_publish.connect
def _gateway_register(sender=None, headers=None, body=None, **_):
    """Every publish of a gated task - from the API or from inside a task -
    joins the pending list the gateway decides on. Retries republish the same
    id and keep their original place (HSETNX)."""
    if sender not in model_gateway.GATED:
        return
    try:
        args, kwargs = (body[0], body[1]) if isinstance(body, (list, tuple)) else ((), {})
        model = model_gateway.model_of(sender, args, kwargs)
        if model:
            model_gateway.register(headers["id"], sender, model)
    except Exception as e:
        logger.warning("gateway: could not register %s: %s", sender, e)


@task_postrun.connect
def _gateway_finished(task_id=None, task=None, state=None, **_):
    """Drop the task from the pending list unless it is only being retried."""
    if task is None or task.name not in model_gateway.GATED or state == "RETRY":
        return
    model_gateway.unregister(task_id)
    active = model_gateway.get_active()
    if active:
        model_gateway.touch(active.get("model"))


@task_revoked.connect
def _gateway_revoked(request=None, **_):
    """Drop a REVOKED task from the pending list.

    `task_postrun` is the only thing that unregisters, and a task revoked
    before it starts never runs a body, so postrun never fires: the worker
    logs "Discarding revoked task" and the gateway counts that task as queued
    for its model FOREVER. One such entry refuses every switch away from that
    model, so `/api/text` answered 503 "1 job(s) queued for the active model"
    with nothing actually queued (found 2026-11-02, left by a timed-out
    txt2img whose caller revoked it).
    """
    try:
        tid = getattr(request, "id", None)
        if tid:
            model_gateway.unregister(tid)
            logger.info("gateway: dropped revoked task %s from pending", tid)
    except Exception as e:
        logger.warning("gateway: could not drop a revoked task: %s", e)


def _reap_pending_ghosts() -> int:
    """Drop pending entries whose Celery state is terminal.

    The signal above covers revocations this worker sees. This covers the rest
    - a worker killed mid-task, a result that expired, a revoke delivered
    while nothing was listening - and it runs at boot, where solo-pool means
    nothing can legitimately be running yet.
    """
    dropped = 0
    try:
        for tid in model_gateway.get_pending():
            if celery_app.AsyncResult(tid).state in ("SUCCESS", "FAILURE",
                                                     "REVOKED"):
                model_gateway.unregister(tid)
                dropped += 1
    except Exception as e:
        logger.warning("gateway: pending sweep failed: %s", e)
    if dropped:
        logger.warning("gateway: dropped %d pending entr(ies) whose task had "
                       "already finished", dropped)
    return dropped


def _note_deferred(task, args, kwargs, reason: str) -> None:
    """Say so where the UI looks: the sprite_images row, or the jobs row."""
    msg = f"Deferred - {reason}"[:250]
    try:
        update_task_record(task.request.id, progress_msg=msg)
        if task.name in _JOB_ROW_TASKS:
            job_id = args[0] if args else next(iter(kwargs.values()), None)
            if job_id:
                _job_update(job_id, progress_msg=msg)
    except Exception as e:
        logger.debug("gateway: could not note deferral: %s", e)


def _gateway_switch(model: str, pinned: bool) -> None:
    """Free the card and, for a diffusers checkpoint, load `model` ahead of the
    job, timing it for the UI's next estimate. The active model is set FIRST,
    so facades asking during the load already see the new one."""
    model_gateway.set_active(model, pinned)
    model_gateway.begin_switch(model, "loading")
    started, load_s = time.time(), None
    try:
        # EVERY switch away stops the persistent Qwen child - including to the
        # fixed labels (audio, qwen-edit, flux, training), whose own evict
        # paths know nothing about it. It parks in RAM, not VRAM, but ~17 GiB
        # of RAM is what an audio or training job may need.
        if not _qwen_server_alive(model):
            _qwen_server_stop(f"gateway switch to {model}")
        import brain_engine
        if not (brain_engine.is_label(model)
                and brain_engine.alive(model[len(brain_engine.LABEL_PREFIX):])):
            _evict_pipelines(f"a model switch to {model}")  # stops any brain
        release_vram_cache("model switch")
        if brain_engine.is_label(model):
            # Start it ahead of the job, timed for the popup's next estimate.
            load_s = brain_engine.ensure(
                model[len(brain_engine.LABEL_PREFIX):]) or None
        elif model_gateway.preloadable(model) and not unavailable_reason(model):
            if get_sd_pipeline(model):
                load_s = time.time() - started
        elif persistent_qwen(model) and not unavailable_reason(model):
            # Start it ahead of the job, timed for the popup's next estimate.
            if not _qwen_server_ensure(model):
                load_s = time.time() - started
    except Exception as e:
        logger.warning("gateway: preload of %s failed (%s); the job will load "
                       "it itself", model, e)
    finally:
        model_gateway.end_switch(model, load_s)
    logger.info("gateway: switched to %s in %.1fs", model, time.time() - started)


def _gateway_admit(task, args, kwargs):
    """None to run the body; a result dict to return instead (sync deferral);
    or raises Retry to wait."""
    tid = task.request.id
    model = model_gateway.model_of(task.name, args, kwargs)
    if not model:
        return None
    model_gateway.register(tid, task.name, model)
    active, now = model_gateway.get_active(), time.time()
    hold = model_gateway.get_hold()
    action, reason = model_gateway.decide(model, tid, active,
                                          model_gateway.get_pending(), now,
                                          hold=hold)
    if action == "defer":
        if task.name in model_gateway.SYNC_TASKS:
            model_gateway.unregister(tid)
            return {"error": f"Model gateway: requested {model}, but {reason}.",
                    "error_kind": "model_deferred",
                    "retry_after_s": model_gateway.retry_after_s(active, now,
                                                                 hold=hold)}
        if task.request.retries == 0:
            logger.info("gateway: deferring %s %s (%s): %s", task.name, tid,
                        model, reason)
        model_gateway.mark_deferred(tid, reason)
        _note_deferred(task, args, kwargs, reason)
        # An EXPLICIT bound. `max_retries=None` here was meant as "retry
        # forever", but Celery reads None as "use the task's default", which
        # is 3: every job deferred longer than 3 x RECHECK_S (15 s) FAILED
        # with MaxRetriesExceededError instead of waiting. Found 2026-11-09
        # when a warm task submitted during a 90 s gpu_claim hold died at
        # its fourth ask. The bound is the gateway's own horizon -
        # PENDING_MAX_AGE_S, after which get_pending forgets the entry anyway.
        raise task.retry(countdown=model_gateway.RECHECK_S,
                         max_retries=(model_gateway.PENDING_MAX_AGE_S
                                      // max(1, model_gateway.RECHECK_S)))
    if action == "switch":
        _gateway_switch(model, pinned=False)
    model_gateway.mark_running(tid)
    model_gateway.touch(model)
    return None


@celery_app.task(name="tasks.model_switch_task")
def model_switch_task(model: str):
    """The UI's switch. Not gated: the API already set the active model, so
    the old model's queued jobs defer and this reaches the card next."""
    model_gateway.set_switch_phase("loading")
    active = model_gateway.get_active() or {}
    if active.get("model") != model:
        # Superseded by a later switch before this ran.
        return {"status": "superseded", "model": model}
    _gateway_switch(model, pinned=True)
    return {"status": "switched", "model": model}


@celery_app.task(name="tasks.release_card_task")
def release_card_task(reason: str = "a gpu_claim"):
    """Empty the card for a registered non-task GPU user (gpu_claim).

    NOT gated, deliberately: it runs while a hold is set, which defers every
    gated task. It is the only way a script outside this process can make the
    worker drop what it keeps resident between jobs - a warm diffusers
    pipeline (~7 GB), a brain's llama-server, the persistent Qwen child - so
    the script starts on the card it measured as free. Nothing is cancelled:
    the next job reloads what it needs, which is the cost of a model switch.
    """
    _qwen_server_stop(f"release for {reason}")
    _evict_pipelines(f"release for {reason}")  # also stops any brain
    release_vram_cache(f"release for {reason}")
    model_gateway.end_switch("", None)
    return {"status": "released", "reason": reason}


# --- GPU truth ----------------------------------------------------------------
#
# What the HARDWARE says, published for the idle banner. The gateway only knows
# what registered with it; on 2026-11-09 a 3 h spike ran via `docker exec` and
# every surface said "idle". nvidia-smi rather than pynvml: it is already in
# the image and pynvml is not. NVML, not CUDA, so it creates no context and is
# safe in this process. Guest-side under WSL2: it sees every container on this
# distro, NOT Windows-host processes (CLAUDE.md, the 1342 vs 11601 MiB note).

GPU_SAMPLE_S = int(os.environ.get("GPU_SAMPLE_S", "5"))
_gpu_sampler_started = False


def _read_nvidia_smi() -> dict | None:
    import subprocess
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip()
        used, total, util = (int(float(x)) for x in out.splitlines()[0].split(","))
        return {"used_mb": used, "total_mb": total, "util": util}
    except Exception as e:
        logger.debug("gpu sampler: nvidia-smi failed: %s", e)
        return None


def _gpu_sampler() -> None:
    """Every GPU_SAMPLE_S: publish the reading, keeping the PEAK utilisation
    of the last three samples - a single sample lands between denoise steps
    or inside a disk-bound load often enough to read 0% on a busy card."""
    import collections
    import gpu_claim
    recent = collections.deque(maxlen=3)
    last_sweep = 0.0
    while True:
        try:
            s = _read_nvidia_smi()
            if s:
                recent.append(s["util"])
                model_gateway.note_gpu({**s, "util_peak": max(recent)})
            if time.time() - last_sweep > 60:
                last_sweep = time.time()
                gpu_claim.sweep_stale()
        except Exception as e:  # noqa: BLE001 - a sampler must not die
            logger.debug("gpu sampler: %s", e)
        time.sleep(GPU_SAMPLE_S)


@worker_ready.connect
def _start_gpu_sampler(**_):
    global _gpu_sampler_started
    # Everything this process spawns runs UNDER a gated task - acestep-generate,
    # train-lora, the build stages, the Qwen child - which already owns the
    # card through the gateway. Marking the process means none of them takes a
    # gpu_claim hold of its own, which would defer the very task waiting on it.
    # A script started with `docker exec` does not inherit this (it gets the
    # container's environment, not this process's), so it still claims.
    import gpu_claim
    os.environ.setdefault(gpu_claim.ENV_VAR, "celery-worker")
    if _gpu_sampler_started:
        return
    import threading
    threading.Thread(target=_gpu_sampler, name="gpu-sampler",
                     daemon=True).start()
    _gpu_sampler_started = True
    logger.info("gpu sampler: publishing nvidia-smi every %ss", GPU_SAMPLE_S)


@worker_ready.connect
def _gateway_reap(**_):
    """A pending entry marked running belongs to a task this worker's previous
    life died holding; it will never post-run. Deferred entries stay: their
    retry messages are redelivered by the broker."""
    for tid, p in model_gateway.get_pending().items():
        if p.get("running"):
            model_gateway.unregister(tid)
    model_gateway.end_switch("", None)


# ---------------------------------------------------------------------------
# LoRA training as a queued job
# ---------------------------------------------------------------------------
#
# Training runs through the SAME queue as generation, and that is the point
# rather than a convenience. There is one GPU and 12 GB on it. A training run
# started while a sheet build is denoising would not politely share - it would
# OOM one of them, most likely the one that had already spent forty minutes.
#
# Celery's default concurrency for this worker is one task at a time, so
# enqueuing is the lease: a training job simply waits its turn behind whatever
# is on the card, and vice versa.

TRAIN_SCRIPT = "/app/scripts/train-lora.py"

# `trained N/M loss X` - the line train-lora.py prints, matching the shape
# build-sheet.py already uses for cells.
_TRAIN_PROGRESS = re.compile(r"trained (\d+)/(\d+) loss ([0-9.]+)")


@celery_app.task(bind=True, name="tasks.train_lora_job")
def train_lora_job(self, run_id: str, job_id: str | None = None):
    """Run scripts/train-lora.py, streaming progress into training_runs.

    A subprocess rather than an import, for the reason ADR 0005 records for the
    sheet stages: torch does not reliably give VRAM back inside a long-lived
    worker process, and the allocator fragments. A process that exits gives
    everything back, every time.
    """
    import subprocess

    with psycopg2.connect(DB_URL) as conn, conn.cursor(
            cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("SELECT * FROM training_runs WHERE id = %s::uuid", (run_id,))
        run = cur.fetchone()
    if not run:
        logger.error("training run %s vanished before it started", run_id)
        return {"error": "no such run"}

    cfg = dict(run["config"] or {})
    name = cfg.get("name") or f"lora-{run_id[:8]}"
    cmd = [
        "python", TRAIN_SCRIPT,
        "--name", name,
        "--data", cfg.get("data", "/app/images"),
        "--pattern", cfg.get("pattern", "ref_sprite_*.png,ref_core_*.png"),
        "--out", cfg.get("out", "/models/loras"),
        "--steps", str(cfg.get("steps", 1000)),
        "--rank", str(cfg.get("rank", 32)),
        "--lr", str(cfg.get("lr", 1e-4)),
        "--resolution", str(cfg.get("resolution", 1024)),
        "--min-images", str(cfg.get("min_images", 8)),
    ]
    if cfg.get("trigger"):
        cmd += ["--trigger", cfg["trigger"]]
    # What the images ARE, in words. Omitted for older queued runs, which then
    # get the trainer's own default rather than a KeyError mid-flight.
    if cfg.get("caption"):
        cmd += ["--caption", cfg["caption"]]
    # Image preparation. These changed defaults in the trainer (pad not crop,
    # nearest not lanczos for pixel art), so passing them explicitly keeps the
    # run record honest about what it did - see the `meta` block train-lora.py
    # writes beside the adapter.
    for key, flag in (("fit", "--fit"), ("resample", "--resample")):
        if cfg.get(key):
            cmd += [flag, str(cfg[key])]
    for key, flag in (("noise_offset", "--noise-offset"),
                      ("min_snr", "--min-snr"), ("warmup", "--warmup")):
        if cfg.get(key) is not None:
            cmd += [flag, str(cfg[key])]
    # The manifest the API froze at submit time. Without it the trainer globs
    # the images directory and picks up files from deleted and rejected
    # references - a different dataset from the one the user was shown.
    if cfg.get("files"):
        cmd += ["--files", cfg["files"]]
    # Incremental runs continue an existing adapter. Without this the run would
    # train a FRESH adapter on only the new images, which is worse than the one
    # it overwrites and says nothing about it.
    if cfg.get("resume_from"):
        cmd += ["--resume", cfg["resume_from"]]

    logger.info("training run %s: %s", run_id, " ".join(cmd))
    _training_update(run_id, status="running", started_at=_now(),
                     steps_total=int(cfg.get("steps", 1000)))
    if job_id:
        _job_update(job_id, status="running", started_at=_now(),
                    stage="train", progress_msg="training")

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail: list[str] = []
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        tail.append(line)
        del tail[:-12]
        m = _TRAIN_PROGRESS.search(line)
        if m:
            done, total, loss = int(m.group(1)), int(m.group(2)), float(m.group(3))
            _training_update(run_id, steps_done=done, loss=loss)
            if job_id:
                _job_update(job_id, progress_pct=int(100 * done / max(total, 1)),
                            progress_msg=f"step {done}/{total}, loss {loss:.4f}")
        else:
            logger.info("run %s: %s", run_id, line)
    rc = proc.wait()

    if rc != 0:
        err = "\n".join(tail) or f"exit code {rc}"
        _training_update(run_id, status="failed", finished_at=_now(), error=err)
        if job_id:
            _job_update(job_id, status="failed", finished_at=_now(), error=err)
        logger.error("training run %s failed: %s", run_id, err)
        return {"error": err}

    out_path = os.path.join(cfg.get("out", "/models/loras"),
                            f"{name}.safetensors")
    _training_update(run_id, status="done", finished_at=_now(),
                     output_path=out_path)

    # Bind the adapter to the profile that requested it, so "which LoRA belongs
    # to this style?" has an answer that is not a filename convention.
    if run.get("profile_id"):
        try:
            trigger = cfg.get("trigger") or f"<{name}-style>"
            with psycopg2.connect(DB_URL) as conn, conn.cursor() as cur:
                cur.execute("UPDATE style_profiles SET lora_path = %s, "
                            "trigger_token = %s WHERE id = %s",
                            (out_path, trigger, run["profile_id"]))
        except Exception as e:
            logger.warning("could not attach LoRA to profile: %s", e)

    if job_id:
        _job_update(job_id, status="done", finished_at=_now(),
                    progress_pct=100, progress_msg="trained")
    logger.info("training run %s finished -> %s", run_id, out_path)
    return {"output_path": out_path}


@celery_app.task(bind=True, name="tasks.build_tile_job")
def build_tile_job(self, job_id: str):
    """Render one isometric ground tile.

    Three steps, and only the first involves a model:

      1. Generate a square texture from the prompt.
      2. Cut it to the rhombus the world's projection requires. The model never
         decides the outline - a tile that does not tessellate exactly shows
         seams across the whole ground plane.
      3. Palette-lock and hard-alpha it, the same pixelation the sheets get.

    Runs on the same worker as everything else, so it queues behind a sheet
    build rather than fighting it for the card.
    """
    tile_lib = tile_geometry

    with psycopg2.connect(DB_URL) as conn, conn.cursor(
            cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("SELECT spec FROM jobs WHERE id = %s::uuid", (job_id,))
        row = cur.fetchone()
    if not row:
        logger.error("tile job %s vanished before it started", job_id)
        return {"error": "no such job"}

    spec = dict(row["spec"] or {})
    w = int(spec.get("tile_w", tile_lib.DEFAULT_TILE_W))
    h = int(spec.get("tile_h", w // 2))
    prompt = spec.get("prompt", "grass")
    llm_name = spec.get("llm_name") or default_model()

    _job_update(job_id, status="running", started_at=_now(), progress_pct=5,
                progress_msg=f"generating {w}x{h} tile")

    try:
        # "seamless" and "top-down" steer the texture; the rhombus itself is
        # applied afterwards, so the prompt only has to get the MATERIAL right.
        full = (f"{prompt}, seamless tiling ground texture, top-down view, "
                f"pixel art, flat lighting, no shadows, no objects")
        p = get_sd_pipeline(llm_name)
        gen = torch.Generator(device=p.device).manual_seed(int(spec.get("seed", 0)))
        image = p(prompt=full, num_inference_steps=25, guidance_scale=7.5,
                  generator=gen).images[0]

        _job_update(job_id, progress_pct=60, progress_msg="cutting the rhombus")
        tile = tile_lib.cut_tile(image, w, h)

        _job_update(job_id, progress_pct=80, progress_msg="palette-locking")
        # NOT pixelate(): that fits a SUBJECT into a cell, with a margin and an
        # alpha-bbox rescale. Correct for a sprite, wrong for a tile - it
        # trimmed the rhombus to 60x30 inside a 64x32 canvas, and a tile whose
        # points stop short of its own edges leaves gaps when tessellated.
        #
        # A tile needs only the palette bound and the alpha hardened, with the
        # geometry untouched. The mask is re-applied afterwards because
        # quantising in Lab can nudge edge pixels either side of the threshold.
        import numpy as np
        arr = np.asarray(tile.convert("RGBA")).copy()
        opaque = arr[..., 3] >= 128
        if opaque.any():
            palette = pixelate.extract_palette(tile, int(spec.get("colors", 16)))
            arr[..., :3] = pixelate.snap_to_palette(arr[..., :3], palette)
        tile = Image.fromarray(arr, "RGBA")
        tile.putalpha(tile_lib.diamond_mask(w, h))

        out_path = os.path.join("/app/images", f"tile_{job_id[:12]}.png")
        tile.save(out_path)
    except Exception as e:
        logger.exception("tile job %s failed", job_id)
        _job_update(job_id, status="failed", finished_at=_now(), error=str(e))
        return {"error": str(e)}

    _job_update(job_id, status="done", finished_at=_now(), progress_pct=100,
                progress_msg="done", sheet_path=out_path)
    logger.info("tile job %s -> %s", job_id, out_path)
    return {"path": out_path}


@celery_app.task(bind=True, name="tasks.build_vfx_job")
def build_vfx_job(self, job_id: str):
    """Render one animated effect strip (POST /api/vfx).

    The card is used ONCE, for the keyframe, through the same persistent
    Qwen-Image child the A1111 facade uses; everything after is CPU
    (vfx.build). Gated under the keyframe model's label, so it queues behind
    a sheet and behind a gpu_claim hold like every other GPU job.
    """
    import vfx

    with psycopg2.connect(DB_URL) as conn, conn.cursor(
            cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("SELECT spec, status FROM jobs WHERE id = %s::uuid",
                    (job_id,))
        row = cur.fetchone()
    if not row:
        logger.error("vfx job %s vanished before it started", job_id)
        return {"error": "no such job"}
    if row["status"] in ("done", "failed", "cancelled"):
        return {"status": f"already {row['status']}", "redelivered": True}

    spec = dict(row["spec"] or {})
    kind = spec["vfx_kind"]
    llm_name = spec.get("llm_name")
    seed = int(spec.get("seed") or 0) or random.randint(1, 10**9)
    started = time.time()
    _job_update(job_id, status="running", started_at=_now(), progress_pct=5,
                stage="keyframe", progress_msg=f"keyframe: {kind}")

    refusal = _gpu_breaker_admit()
    if refusal:
        _job_update(job_id, status="failed", finished_at=_now(),
                    error=refusal.get("error"))
        return refusal

    # Two attempts: a keyframe whose background is not flat is a property of
    # the SEED (the same reasoning as the cutout retries), so one re-roll is
    # worth its ~35 s; a second failure is reported rather than looped on.
    key_s = cpu_s = 0.0
    for attempt in (1, 2):
        t0 = time.time()
        img, err = _qwen_image(f"vfx_{job_id}", spec["keyframe_prompt"], "",
                               llm_name, seed, "vfx keyframe")
        key_s += time.time() - t0
        if err:
            msg = err.get("error", "keyframe failed")
            if err.get("error_kind") == "vram_busy":
                msg += " (card busy - resubmit)"
            _job_update(job_id, status="failed", finished_at=_now(), error=msg)
            return err

        _job_update(job_id, progress_pct=70, stage="animate",
                    progress_msg=f"animating {spec.get('frames')} frames")
        t1 = time.time()
        try:
            strip, atlas, png = vfx.build(
                img, kind=kind, frames=int(spec["frames"]),
                size=int(spec["size"]), blend=spec["blend"],
                colors=int(spec["colors"]), seed=seed, loop=spec.get("loop"))
            cpu_s += time.time() - t1
            break
        except vfx.BackgroundError as e:
            cpu_s += time.time() - t1
            if attempt == 2:
                _job_update(job_id, status="failed", finished_at=_now(),
                            error=f"vfx: {e} (on 2 seeds)")
                return {"error": str(e)}
            logger.info("vfx %s: %s; re-rolling the seed", job_id, e)
            seed = random.randint(1, 10**9)
            _job_update(job_id, progress_pct=10, stage="keyframe",
                        progress_msg="keyframe background not flat; new seed")
        except ValueError as e:
            _job_update(job_id, status="failed", finished_at=_now(),
                        error=f"vfx: {e}")
            return {"error": str(e)}

    lora = gguf_lora(llm_name) if is_gguf(llm_name) else None
    atlas["engine"] = {
        "name": "qwen-image" if is_gguf(llm_name) else "diffusers",
        "model": llm_name,
        "steps": (lora or {}).get("steps"),
        "seed": seed,
        "keyframe_prompt": spec["keyframe_prompt"],
    }
    atlas["timing_s"] = {"keyframe": round(key_s, 1), "cpu": round(cpu_s, 1),
                         "total": round(time.time() - started, 1)}

    base = os.path.join(IMAGES_DIR, f"vfx_{job_id[:12]}")
    with open(base + ".png", "wb") as fh:
        fh.write(png)
    with open(base + ".json", "w") as fh:
        json.dump(atlas, fh, indent=2)
    # The raw keyframe, kept for debugging a strip that looks wrong: it is
    # the only image the model produced.
    img.save(base + "_keyframe.png")

    _job_update(job_id, status="done", finished_at=_now(), progress_pct=100,
                stage="done", progress_msg="done", sheet_path=base + ".png",
                atlas_path=base + ".json")
    logger.info("vfx job %s -> %s (%s, keyframe %.1fs, cpu %.1fs)", job_id,
                base + ".png", kind, key_s, cpu_s)
    return {"path": base + ".png"}


# Thirty minutes, against a longest declared command of six.
#
# Nothing else in this file has a time limit, and for generation that is right:
# a training run is ~2 hours. But these are operator tools on a worker with
# --concurrency=1 shared with the GPU queue, so one hung command blocks every
# sheet and every training run indefinitely, with nothing in the UI saying why.
# A ceiling far above the slowest real run still turns "forever" into "half an
# hour and a clear message".
#
# `soft` fires an exception INSIDE the task so the subprocess can be killed and
# the output kept; `hard` is the backstop if that handler itself wedges.
COMMAND_SOFT_LIMIT_S = 30 * 60
COMMAND_HARD_LIMIT_S = COMMAND_SOFT_LIMIT_S + 60


@celery_app.task(bind=True, name="tasks.run_command_job",
                 soft_time_limit=COMMAND_SOFT_LIMIT_S,
                 time_limit=COMMAND_HARD_LIMIT_S)
def run_command_job(self, name: str):
    """Run one named operator command from the `commands` allowlist.

    The API sends a KEY, never a command line - see `commands.py` for why that
    distinction is the whole design. This looks the key up and refuses anything
    it does not recognise, so a bad name is a failed task rather than a shell.

    Returns the last lines of output rather than all of it. The audit prints a
    line per 25 images and its real product is a file; putting the whole stream
    in the Celery result would push megabytes through Redis for a panel that
    shows a summary. `report_path` points at what to read instead.
    """
    import subprocess

    import commands as command_table

    spec = command_table.COMMANDS.get(name)
    if spec is None:
        # Deliberately does not echo `name` back into a shell or a path. It is
        # already untrusted; the only safe thing to do with it is say no.
        raise ValueError(f"unknown command: {name!r}")

    logger.info("command %s: %s", name, " ".join(spec["argv"]))
    self.update_state(state="PROGRESS",
                      meta={"name": name, "msg": "starting", "lines": []})

    from celery.exceptions import SoftTimeLimitExceeded

    proc = subprocess.Popen(spec["argv"], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail: list[str] = []
    try:
        for line in proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            tail.append(line)
            # Enough to show a failing test's assertions and the summary lines
            # the audit ends with, short enough to survive being polled.
            del tail[:-40]
            logger.info("%s: %s", name, line)
            self.update_state(state="PROGRESS",
                              meta={"name": name, "msg": line,
                                    "lines": tail[-12:]})
        rc = proc.wait()
    except SoftTimeLimitExceeded:
        # The subprocess does NOT die with the task. Without this it keeps the
        # worker slot and its file handles after Celery has given up on it,
        # which is the same hang the limit exists to end - just invisible.
        logger.warning("command %s exceeded %ds; killing it",
                       name, COMMAND_SOFT_LIMIT_S)
        proc.kill()
        proc.wait()
        return {"name": name, "exit_code": None, "lines": tail,
                "writes": spec["writes"], "timed_out": True,
                "error": f"stopped after {COMMAND_SOFT_LIMIT_S // 60} minutes. "
                         f"The output above is everything it produced."}
    except BaseException:
        # Revocation, a worker shutdown, anything else. Same reasoning: an
        # orphaned child holding the slot is worse than the original failure.
        proc.kill()
        proc.wait()
        raise

    result = {"name": name, "exit_code": rc, "lines": tail,
              "writes": spec["writes"]}

    # A non-zero exit is REPORTED, not raised. These are operator tools and a
    # red exit code is frequently the answer - a test suite that fails has done
    # its job. Raising would surface as a Celery traceback and bury the output
    # that says what actually happened.
    if rc != 0:
        result["error"] = "\n".join(tail[-12:]) or f"exit code {rc}"
        logger.warning("command %s exited %d", name, rc)
    return result


# ---------------------------------------------------------------------------
# Audio: music and ambience for something2 maps. See .ai/specs/audio/.
# ---------------------------------------------------------------------------

@celery_app.task(name="tasks.generate_audio_task", bind=True)
def generate_audio_task(self, kind: str, name: str, style: str = None,
                        prompt: str = None, slots: dict = None,
                        seed: int = None, duration_s: float = None,
                        gen_id: str = None):
    """One music track or ambience texture, mastered into a seamless loop.

    Closes its own ledger row. The audio facade may give up waiting and answer
    503 while this is still running - by design, so the build survives the
    request and the next one cache-reads it - and a row nobody closes shows as
    "on the worker" forever.

    The model runs in `audio_engine`, not here: ACE-Step lives in its own venv
    and Stable Audio in this one, and neither belongs in a Celery module that
    must not touch CUDA at import.
    """
    import generations

    blocked = _gpu_breaker_admit()
    if blocked:
        generations.fail(gen_id, blocked["error"])
        return blocked

    if generations.is_closed(gen_id):
        # A second request joined this build and its row was already closed,
        # or an operator cancelled it. Reopening would resurrect a finished
        # row with a second finished_at.
        logger.info("audio %s %r: ledger row %s is already closed; running "
                    "without it", kind, name, gen_id)
        gen_id = None

    start = time.time()
    try:
        import audio_engine
        result = audio_engine.generate(kind, name, style=style, prompt=prompt,
                                       slots=slots, seed=seed,
                                       duration_s=duration_s)
    except Exception as e:
        logger.error("audio %s %r failed: %s", kind, name, e, exc_info=True)
        if is_cuda_fault(e):
            trip_gpu_breaker(e)
            release_vram_cache("a CUDA fault", floor_mb=0)
            msg = (f"GPU context faulted during {kind} generation; refusing new "
                   f"work for {GPU_FAULT_COOLDOWN_S}s.")
            generations.fail(gen_id, msg,
                             duration_ms=(time.time() - start) * 1000)
            return {"error": msg, "error_kind": "gpu_faulted",
                    "retry_after_s": GPU_FAULT_COOLDOWN_S}
        generations.fail(gen_id, str(e),
                         duration_ms=(time.time() - start) * 1000)
        return {"error": str(e)}

    # Merge in what only generating could establish: the real loop length, the
    # sample rate the model chose, the seam figure. `_info` in audio.py reads
    # these back, so a row without them serves nulls to something2.
    generations.finish(
        gen_id, file_path=result["file_path"], seed=result["seed"],
        prompt=result.get("prompt"),
        duration_ms=(time.time() - start) * 1000,
        params={k: result[k] for k in (
            "style", "prompt", "duration_s", "sample_rate", "loop_start",
            "loop_end", "bars", "seam_rms_jump_db", "bpm", "time_signature",
            "master_path", "model_seconds", "load_seconds", "peak_alloc_mb")
            if k in result})
    logger.info("audio %s %r done in %.1fs: %s (%.1fs, seam %.2f dB)",
                kind, name, time.time() - start,
                os.path.basename(result["file_path"]),
                result["duration_s"], result["seam_rms_jump_db"])
    return result


@celery_app.task(name="tasks.generate_sfx_task", bind=True)
def generate_sfx_task(self, items: list):
    """A batch of one-shot cues in ONE model load; closes each cue's own row.

    `items`: [{cue, entity, engine, engine_from, variants, seed, gen_id}]. One
    request for one cue is a batch of one. Each item owns its ledger row, so a
    pack's cues are later cache-addressable one by one, and one bad cue fails
    only its own row.
    """
    import generations

    gen_ids = [it.get("gen_id") for it in items]
    blocked = _gpu_breaker_admit()
    if blocked:
        for g in gen_ids:
            generations.fail(g, blocked["error"])
        return blocked

    start = time.time()
    try:
        import audio_engine
        results = audio_engine.generate_sfx(items)
    except Exception as e:
        logger.error("sfx batch of %d failed: %s", len(items), e, exc_info=True)
        ms = (time.time() - start) * 1000
        if is_cuda_fault(e):
            trip_gpu_breaker(e)
            release_vram_cache("a CUDA fault", floor_mb=0)
            msg = (f"GPU context faulted during sfx generation; refusing new "
                   f"work for {GPU_FAULT_COOLDOWN_S}s.")
            for g in gen_ids:
                generations.fail(g, msg, duration_ms=ms)
            return {"error": msg, "error_kind": "gpu_faulted",
                    "retry_after_s": GPU_FAULT_COOLDOWN_S}
        for g in gen_ids:
            generations.fail(g, str(e), duration_ms=ms)
        return {"error": str(e)}

    ms = (time.time() - start) * 1000
    for item, res in zip(items, results):
        g = item.get("gen_id")
        if generations.is_closed(g):
            continue
        if res.get("error"):
            generations.fail(g, res["error"], duration_ms=ms)
            continue
        generations.finish(
            g, file_path=res["variants"][0]["file_path"], seed=res["seed"],
            prompt=res["prompt"], duration_ms=ms,
            params=audio_engine.sfx_ledger_params(item, res))
    logger.info("sfx batch of %d done in %.1fs (%d failed)", len(items),
                time.time() - start, sum(1 for r in results if r.get("error")))
    return {"items": results}


@celery_app.task(name="tasks.generate_text_task", bind=True)
def generate_text_task(self, brain: str, messages: list, schema: dict | None = None,
                       temperature: float = 0.7, max_tokens: int = 512,
                       gen_id: str | None = None):
    """One brain completion (decisions/0013), gated under "brain:<id>".

    Closes its own ledger row, like generate_audio_task, so a caller that
    stopped waiting still leaves a finished row on the Activity tab.
    Returns the brain_engine.complete dict, or {error, error_kind}.
    """
    import brain_engine
    import generations

    blocked = _gpu_breaker_admit()
    if blocked:
        generations.fail(gen_id, blocked["error"])
        return blocked
    start = time.time()
    try:
        out = brain_engine.complete(brain, messages, schema=schema,
                                    temperature=temperature, max_tokens=max_tokens)
    except brain_engine.BrainError as e:
        generations.fail(gen_id, str(e), duration_ms=(time.time() - start) * 1000)
        return {"error": str(e), "error_kind": e.kind}
    except Exception as e:
        logger.error("brain %s failed: %s", brain, e, exc_info=True)
        generations.fail(gen_id, str(e), duration_ms=(time.time() - start) * 1000)
        if is_cuda_fault(e):
            trip_gpu_breaker(e)
            return {"error": str(e), "error_kind": "gpu_faulted",
                    "retry_after_s": GPU_FAULT_COOLDOWN_S}
        return {"error": str(e), "error_kind": "failed"}
    if not generations.is_closed(gen_id):
        generations.finish(
            gen_id, duration_ms=(time.time() - start) * 1000,
            params=_text_ledger_params(out, schema, temperature, max_tokens))
    out["model"] = brain
    return out


# A reply is stored in the ledger, capped: the Activity tab shows what was
# answered, but a runaway completion must not bloat the generations table.
TEXT_LEDGER_CAP = int(os.environ.get("TEXT_LEDGER_CAP", "32768"))


def _text_ledger_params(out: dict, schema, temperature, max_tokens) -> dict:
    reply = out.get("text") or ""
    return {"reply": reply[:TEXT_LEDGER_CAP],
            "reply_truncated": len(reply) > TEXT_LEDGER_CAP,
            "schema": schema, "temperature": temperature,
            "max_tokens": max_tokens, "usage": out.get("usage"),
            "timings": out.get("timings"),
            "finish_reason": out.get("finish_reason")}
