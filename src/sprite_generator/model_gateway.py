"""Model gateway: one active model on the card, other jobs wait their turn.

Spec: .ai/specs/model-gateway/plan.md.

WHY. The worker is one solo process on a 12 GB card, and `get_sd_pipeline`
evicts everything on any cache miss. A queue that alternates models reloads on
every job - a minute or more each, for nothing. This module decides, per job,
whether it may run now, must wait, or may take the card by switching models.

THE RULES (`decide`, a pure function so they are testable without Redis):

  - A job for the ACTIVE model runs.
  - A job for another model waits while any other job for the active model is
    queued or running - the active model's queue drains first.
  - A PINNED model (switched to from the UI) also holds the card until it has
    been idle for MODEL_SWITCH_IDLE_S, so hand-clicking with gaps between
    requests does not let a deferred job sneak in and force two reloads.
  - An unpinned model is held for at most MODEL_SWITCH_IDLE_S against an older
    waiting job, so a steady stream for one model cannot starve the rest.
  - Among waiting jobs, the OLDEST one's model goes next. The others keep
    waiting, so two deferred models do not ping-pong.

Every GPU task is gated, including the fixed-model ones (sheets, edit, audio,
training), each under a label from `GATED`. No-GPU tasks (commands, probes,
device readouts) are not in `GATED` and are never held.

Safe to import from the API and the worker: Redis and Postgres only, no torch.
"""

from __future__ import annotations

import json
import logging
import os
import time

import redis as _redis

import brain_engine
from core_models import persistent_qwen

logger = logging.getLogger(__name__)

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
_r = _redis.from_url(REDIS_URL, decode_responses=True)

# How long a pinned model holds the card after its last job, and the cap on how
# long an unpinned model can hold it against an older waiting job. .env.
IDLE_S = int(os.environ.get("MODEL_SWITCH_IDLE_S", "300"))
# How often a deferred job re-asks. Each ask is a Celery retry of the same task
# id, so polling clients and `task.get()` see one task throughout.
RECHECK_S = int(os.environ.get("MODEL_GATEWAY_RECHECK_S", "5"))
# The popup's estimate for a model never measured on this box.
DEFAULT_SWITCH_S = 10
# A pending entry older than this belongs to a task that died without its
# postrun signal. Training runs for hours, so this is generous.
PENDING_MAX_AGE_S = 12 * 3600

ACTIVE_KEY = "gw:active"
SWITCHING_KEY = "gw:switching"
PENDING_KEY = "gw:pending"
LOAD_S_KEY = "gw:load_s"
# The worker's last look at the card. Only the worker can take that
# reading - the API process has no CUDA context - so it is published here
# rather than computed in `status`, and `status` always says how old it is.
CARD_KEY = "gw:card"

# A HOLD: GPU work that is NOT a Celery task - a probe, a spike, a hand-run
# build-sheet stage - registered through `gpu_claim.claim`. While it exists,
# every gated task defers, so a job submitted mid-probe QUEUES instead of
# landing on the card beside it (the wedge this module exists to prevent; on
# 2026-11-09 a 3 h reference-size spike ran with the gateway and Activity both
# reporting an idle card). A TTL, refreshed by the holder's heartbeat, means a
# killed script frees the card within HOLD_TTL_S instead of wedging the queue.
HOLD_KEY = "gw:hold"
HOLD_TTL_S = int(os.environ.get("GPU_HOLD_TTL_S", "60"))
# What the hardware says, sampled by the worker (nvidia-smi; the API container
# has no GPU). Lets the UI say "busy" for work nothing registered.
GPU_KEY = "gw:gpu"
# Utilisation, in percent, above which an unregistered card counts as busy.
# Utilisation and not VRAM: a warm, IDLE pipeline holds ~7 GB resident by
# design, so memory alone would call every warm worker busy.
GPU_BUSY_UTIL = int(os.environ.get("GPU_BUSY_UTIL", "30"))
# A hardware sample older than this is not evidence of anything.
GPU_SAMPLE_MAX_AGE_S = 30

# Labels for jobs whose model is fixed by the task, not chosen by the caller.
QWEN_EDIT = "qwen-image-edit"
# The high-quality lane is a DIFFERENT label, not a variant of the one above,
# and that distinction is the whole reason it is registered here. Both lanes
# render with Qwen-Image-Edit, but they are separate processes holding separate
# copies on a 12 GB card: ComfyUI loads its own ~19 GB transformer while the
# worker's child may still hold the Q2_K one. Sharing a label would let the
# gateway consider the card already granted and run them together, which is
# precisely the wedge it exists to prevent - measured once today at 36 MiB
# free when an ungated process landed beside a gated one.
QWEN_EDIT_HQ = "comfyui-hq"
FLUX_EDIT = "flux-kontext-edit"
AUDIO_MUSIC = "audio:ace-step"
AUDIO_STABLE = "audio:stable-audio"
TRAINING = "training:sdxl-lora"
# The brains (brain_engine.BRAINS), one label each: "brain:<id>".
BRAIN_LABELS = tuple(brain_engine.label(b) for b in brain_engine.BRAINS)
FIXED_LABELS = (QWEN_EDIT, FLUX_EDIT, AUDIO_MUSIC, AUDIO_STABLE, TRAINING,
                *BRAIN_LABELS)

# Tasks whose caller blocks on the result (the something2 facades). A deferral
# there is returned as an error at once - holding it would only end in the
# caller's timeout with the GPU work thrown away.
SYNC_TASKS = {"tasks.generate_raw_task", "tasks.generate_text_task"}


def _arg(args, kwargs, index, name, default=None):
    if name in kwargs:
        return kwargs[name]
    return args[index] if len(args) > index else default


def _default_model() -> str:
    """The roster default, imported lazily like the rest of this module.

    core_models is deliberately NOT imported at module scope here (only
    persistent_qwen is), so GATED's lambdas must go through this rather than
    naming core_models directly - a module-level reference would NameError the
    first time a core task was gated.
    """
    import core_models
    return core_models.default_model()


def _edit_engine() -> str:
    """Which editor /api/edit runs, read from tasks for the same reason
    `_default_model` reads core_models: a module-level import of tasks here
    would be circular (tasks imports this module to build GatedTask).

    Falls back to the qwen-gguf default rather than raising - a gateway that
    cannot name a label must still let the task through to the worker, which
    is the only process that can report the real failure.
    """
    try:
        import tasks
        return tasks.EDIT_ENGINE
    except Exception as e:
        logger.warning("gateway: could not read EDIT_ENGINE (%s); assuming "
                       "qwen-gguf", e)
        return "qwen-gguf"


def _sheet_model(job_id) -> str:
    """Which renderer this sheet job needs the card for.

    A redraw of an HQ sheet must resolve to the HQ label too, or a redraw
    would be gated against the wrong renderer and could be granted the card
    while ComfyUI still holds it. Reading it from the row rather than from an
    argument is what makes that automatic: `redraw_frames_job` takes only a
    job id, and the engine is a property of the sheet, not of the request.

    Falls back to the fast lane when the row or the field is missing, which is
    the correct default for every sheet built before the field existed.
    """
    try:
        import job_runner
        conn = job_runner._connect()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT spec->>'engine' FROM jobs WHERE id = %s",
                            (str(job_id),))
                row = cur.fetchone()
        finally:
            conn.close()
        if row and row[0] == "comfyui-hq":
            return QWEN_EDIT_HQ
    except Exception as e:  # noqa: BLE001 - gating must never crash a task
        logger.warning("gateway: could not read engine for job %s (%s); "
                       "gating as the default lane", job_id, e)
    return QWEN_EDIT


def _job_model(job_id) -> str:
    """`spec.llm_name` of a jobs row (tile, map, props), or the default."""
    import core_models
    try:
        import job_runner
        conn = job_runner._connect()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT spec->>'llm_name' FROM jobs WHERE id = %s",
                            (str(job_id),))
                row = cur.fetchone()
        finally:
            conn.close()
        if row and row[0]:
            return row[0]
    except Exception as e:
        logger.warning("gateway: could not read the model of job %s: %s",
                       job_id, e)
    return core_models.default_model()


# task name -> (args, kwargs) -> model label. Positions mirror the task
# signatures in tasks.py / map_tasks.py; a keyword wins when one is passed.
GATED = {
    # The fallback must match generate_core_task's own default, or the gateway
    # gates against one model while the worker loads another. Both are
    # default_model() since 2026-10-13 (was sdxl-turbo, which is not on disk).
    "tasks.generate_core_task":
        lambda a, k: _arg(a, k, 1, "llm_name") or _default_model(),
    "tasks.generate_raw_task": lambda a, k: _arg(a, k, 2, "llm_name"),
    "tasks.generate_spritesheet_task": lambda a, k: _arg(a, k, 2, "llm_name"),
    "tasks.warm_model_task": lambda a, k: _arg(a, k, 0, "llm_name"),
    "tasks.build_tile_job": lambda a, k: _job_model(_arg(a, k, 0, "job_id")),
    # The effect keyframe: one Qwen-Image picture on the persistent child,
    # gated under spec.llm_name like a tile.
    "tasks.build_vfx_job": lambda a, k: _job_model(_arg(a, k, 0, "job_id")),
    "maps.build_map_job": lambda a, k: _job_model(_arg(a, k, 0, "job_id")),
    "maps.resolve_map_props":
        lambda a, k: _job_model(_arg(a, k, 0, "props_job_id")),
    "tasks.build_sheet_job": lambda a, k: _sheet_model(_arg(a, k, 0, "job_id")),
    # Same label as build_sheet_job because it is the same transformer: a
    # redraw re-renders cells of a sheet with Qwen-Image-Edit. Registering it
    # is not optional - a GPU task missing from GATED bypasses the gateway
    # silently and can land on the card beside a model that is already there.
    "tasks.redraw_frames_job":
        lambda a, k: _sheet_model(_arg(a, k, 0, "job_id")),
    # QWEN_EDIT, not FLUX_EDIT, since /api/edit moved onto Qwen-Image-Edit
    # (tasks.EDIT_ENGINE, .ai/decisions/0015). Sharing the label with
    # build_sheet_job is the point and not an accident: it is the same
    # transformer on the card, so an edit queued behind a sheet build is not
    # deferred, and one queued behind an SDXL job is.
    #
    # Read from tasks rather than hardcoded, so EDIT_ENGINE=flux-nf4 does not
    # leave the gateway gating against a model the worker is not loading -
    # which is the drift the generate_core_task note above records.
    "tasks.edit_image_task":
        lambda a, k: (FLUX_EDIT if _edit_engine() == "flux-nf4" else QWEN_EDIT),
    "tasks.train_lora_job": lambda a, k: TRAINING,
    "tasks.generate_audio_task":
        lambda a, k: (AUDIO_MUSIC if _arg(a, k, 0, "kind") == "music"
                      else AUDIO_STABLE),
    "tasks.generate_sfx_task": lambda a, k: AUDIO_STABLE,
    "tasks.generate_text_task":
        lambda a, k: brain_engine.label(_arg(a, k, 0, "brain")),
}


def model_of(task_name: str, args, kwargs) -> str | None:
    fn = GATED.get(task_name)
    if not fn:
        return None
    try:
        return fn(tuple(args or ()), dict(kwargs or {})) or None
    except Exception as e:
        logger.warning("gateway: no model for %s: %s", task_name, e)
        return None


def preloadable(model: str) -> bool:
    """Is this a diffusers checkpoint the worker can load ahead of the job?
    GGUF runs in a subprocess per image and the fixed labels load inside their
    own tasks, so for those a switch only frees the card."""
    return bool(model) and model not in FIXED_LABELS and not model.startswith("gguf:")


def warmable(model: str) -> bool:
    """Does a switch TO this model do real loading worth timing and showing?
    preloadable() models load a diffusers pipeline; persistent_qwen() models
    start the long-lived Qwen process (tasks._qwen_server_ensure, ~85 s cold).
    A brain starts its llama-server child (~37 s cold for the 8B).
    Everything else only frees the card, so its switch is ~instant."""
    return (preloadable(model) or persistent_qwen(model)
            or brain_engine.is_label(model))


# --- The rules --------------------------------------------------------------

def hold_reason(hold: dict) -> str:
    """One line naming what holds the card, for deferral messages."""
    why = f"the GPU is held by {hold.get('label') or 'a script'}"
    if hold.get("owner"):
        why += f" ({hold['owner']})"
    if hold.get("progress"):
        why += f" - {hold['progress']}"
    return why


def decide(model: str, task_id: str | None, active: dict | None,
           pending: dict, now: float, idle_s: int = IDLE_S,
           hold: dict | None = None) -> tuple[str, str | None]:
    """("run" | "switch" | "defer", reason). Pure.

    `pending` maps task_id -> {"model", "queued_at"} and includes running jobs.
    `task_id` is the asking job (None for a facade asking before it queues).
    `hold` is a registered non-task GPU user (`gpu_claim`); while one exists
    EVERYTHING defers, including jobs for the active model - the holder is not
    a model the gateway loaded, so "same model" says nothing about the card.
    """
    if hold:
        return "defer", hold_reason(hold)
    if not active or not active.get("model"):
        return "switch", None
    current = active["model"]
    if model == current:
        return "run", None

    others = {t: p for t, p in pending.items() if t != task_id}
    for_current = [p for p in others.values() if p.get("model") == current]
    waiting = sorted((p for p in others.values() if p.get("model") != current),
                     key=lambda p: p.get("queued_at", now))
    mine_at = pending.get(task_id, {}).get("queued_at", now) if task_id else now
    idle_for = now - float(active.get("last_activity") or active.get("since") or now)

    if active.get("pinned"):
        if for_current:
            return "defer", (f"{len(for_current)} job(s) queued for the active "
                             f"model {current}")
        if idle_for < idle_s:
            return "defer", (f"{current} was selected in the UI and holds the "
                             f"card until {idle_s}s idle "
                             f"({int(idle_s - idle_for)}s left)")
    elif for_current:
        # The starvation cap: an unpinned model's stream yields to a job that
        # has waited IDLE_S, oldest first.
        oldest = min([mine_at] + [p.get("queued_at", now) for p in waiting])
        if not (now - oldest >= idle_s and mine_at <= oldest):
            return "defer", (f"{len(for_current)} job(s) queued for the active "
                             f"model {current}")

    if waiting and waiting[0].get("queued_at", now) < mine_at \
            and waiting[0].get("model") != model:
        return "defer", (f"an older job for {waiting[0].get('model')} goes "
                         f"first")
    return "switch", None


def retry_after_s(active: dict | None, now: float, idle_s: int = IDLE_S,
                  hold: dict | None = None) -> int:
    if hold:
        # A probe has no ETA the gateway can know; ask again soon rather than
        # promising a time.
        return 30
    if active and active.get("pinned"):
        idle_for = now - float(active.get("last_activity") or now)
        return max(RECHECK_S, int(idle_s - idle_for) + 1)
    return 60


def gpu_state(gpu: dict | None, hold: dict | None, pending: dict,
              now: float, busy_util: int = GPU_BUSY_UTIL,
              max_age_s: int = GPU_SAMPLE_MAX_AGE_S) -> dict:
    """What the card is doing, for the idle banner. Pure.

    Returns {"state", "detail"} with state one of:
      held              a registered script holds it (gpu_claim)
      working           a gated task is running
      busy_unregistered nothing is registered, but the hardware is busy
      idle              nothing registered and the hardware is quiet
      unknown           no fresh hardware sample (worker down or not sampling)

    The banner may say "idle" ONLY for `idle`. `unknown` must not be rendered
    as idle: a missing sample is the absence of evidence, and "idle" read off
    nothing is how the old banner came to lie.
    """
    used = (gpu or {}).get("used_mb")
    mem = f", {used / 1024:.1f} GB in use" if isinstance(used, (int, float)) else ""
    if hold:
        return {"state": "held", "detail": hold_reason(hold)}
    running = [p for p in pending.values() if p.get("running")]
    if running:
        return {"state": "working",
                "detail": f"{len(running)} gated job(s) running{mem}"}
    if not gpu or now - float(gpu.get("at") or 0) > max_age_s:
        return {"state": "unknown",
                "detail": "no recent GPU reading from the worker"}
    util = gpu.get("util_peak")
    if util is None:
        util = gpu.get("util", 0)
    if util >= busy_util:
        return {"state": "busy_unregistered",
                "detail": (f"GPU at {util}% with no registered work{mem} - "
                           f"something is running outside the gateway")}
    return {"state": "idle", "detail": f"GPU at {util}%{mem}"}


# --- Redis shell ------------------------------------------------------------

def _load(key):
    try:
        raw = _r.get(key)
        return json.loads(raw) if raw else None
    except Exception as e:
        logger.warning("gateway: could not read %s: %s", key, e)
        return None


def get_active() -> dict | None:
    return _load(ACTIVE_KEY)


def get_switching() -> dict | None:
    return _load(SWITCHING_KEY)


def get_pending() -> dict:
    try:
        raw = _r.hgetall(PENDING_KEY)
    except Exception as e:
        logger.warning("gateway: could not read pending: %s", e)
        return {}
    now, out, stale = time.time(), {}, []
    for tid, val in raw.items():
        try:
            p = json.loads(val)
        except ValueError:
            stale.append(tid)
            continue
        if now - float(p.get("queued_at", now)) > PENDING_MAX_AGE_S:
            stale.append(tid)
            continue
        out[tid] = p
    if stale:
        try:
            _r.hdel(PENDING_KEY, *stale)
        except Exception:
            pass
    return out


def set_active(model: str, pinned: bool) -> dict:
    now = time.time()
    state = {"model": model, "pinned": bool(pinned), "since": now,
             "last_activity": now}
    _r.set(ACTIVE_KEY, json.dumps(state))
    return state


def touch(model: str) -> None:
    """Record activity on the active model; resets the pinned idle clock."""
    state = get_active()
    if state and state.get("model") == model:
        state["last_activity"] = time.time()
        _r.set(ACTIVE_KEY, json.dumps(state))


def register(task_id: str, task_name: str, model: str) -> None:
    """Called on publish. HSETNX: a Celery retry republishes the same id and
    must keep its original place in line."""
    try:
        _r.hsetnx(PENDING_KEY, task_id, json.dumps(
            {"model": model, "task": task_name, "queued_at": time.time()}))
    except Exception as e:
        logger.warning("gateway: could not register %s: %s", task_id, e)


def mark_deferred(task_id: str, reason: str | None) -> None:
    try:
        raw = _r.hget(PENDING_KEY, task_id)
        if raw:
            p = json.loads(raw)
            p["deferred"] = reason
            _r.hset(PENDING_KEY, task_id, json.dumps(p))
    except Exception:
        pass


def mark_running(task_id: str) -> None:
    try:
        raw = _r.hget(PENDING_KEY, task_id)
        if raw:
            p = json.loads(raw)
            p.pop("deferred", None)
            p["running"] = True
            _r.hset(PENDING_KEY, task_id, json.dumps(p))
    except Exception:
        pass


def unregister(task_id: str) -> None:
    try:
        _r.hdel(PENDING_KEY, task_id)
    except Exception:
        pass


def begin_switch(to_model: str, phase: str) -> dict:
    active = get_active()
    try:
        expected = float(_r.hget(LOAD_S_KEY, to_model) or DEFAULT_SWITCH_S)
    except Exception:
        expected = DEFAULT_SWITCH_S
    if not warmable(to_model):
        expected = min(expected, 2.0)
    state = {"from": (active or {}).get("model"), "to": to_model,
             "started": time.time(), "expected_s": round(expected, 1),
             "phase": phase}
    # TTL so a worker that dies mid-switch cannot leave the popup up forever.
    _r.setex(SWITCHING_KEY, 900, json.dumps(state))
    return state


def set_switch_phase(phase: str) -> None:
    state = get_switching()
    if state:
        state["phase"] = phase
        state["loading_started"] = time.time()
        _r.setex(SWITCHING_KEY, 900, json.dumps(state))


def end_switch(model: str, load_s: float | None) -> None:
    if load_s is not None and warmable(model):
        try:
            _r.hset(LOAD_S_KEY, model, round(load_s, 1))
        except Exception:
            pass
    try:
        _r.delete(SWITCHING_KEY)
    except Exception:
        pass


def admit_sync(model: str) -> dict | None:
    """For a blocking facade, BEFORE it queues: None to proceed, or
    {detail, retry_after_s} for an immediate 503."""
    active, now, hold = get_active(), time.time(), get_hold()
    action, reason = decide(model, None, active, get_pending(), now,
                            hold=hold)
    if action != "defer":
        return None
    return {"detail": (f"Model gateway: requested {model}, but {reason}. "
                       f"Active model: {(active or {}).get('model')}."),
            "retry_after_s": retry_after_s(active, now, hold=hold)}


# --- Holds (gpu_claim) -------------------------------------------------------
#
# Compare-the-token scripts, so a holder whose hold EXPIRED (a stalled
# heartbeat) and was taken by someone else can neither refresh nor delete the
# new holder's entry.

_REFRESH_LUA = """
local cur = redis.call('GET', KEYS[1])
if not cur then return 0 end
if cjson.decode(cur)['token'] ~= ARGV[1] then return 0 end
redis.call('SET', KEYS[1], ARGV[2], 'EX', tonumber(ARGV[3]))
return 1
"""
_RELEASE_LUA = """
local cur = redis.call('GET', KEYS[1])
if not cur then return 0 end
if cjson.decode(cur)['token'] ~= ARGV[1] then return 0 end
redis.call('DEL', KEYS[1])
return 1
"""


def get_hold() -> dict | None:
    return _load(HOLD_KEY)


def acquire_hold(state: dict, ttl_s: int = HOLD_TTL_S) -> bool:
    """Take the card for a non-task GPU user. False if someone holds it.

    SET NX: two scripts started together cannot both believe they hold it.
    Raises if Redis is unreachable - `gpu_claim` must fail CLOSED, because an
    unregistered run is exactly what this exists to stop.
    """
    return bool(_r.set(HOLD_KEY, json.dumps(state), nx=True, ex=ttl_s))


def refresh_hold(state: dict, ttl_s: int = HOLD_TTL_S) -> bool:
    """Extend (and update) our hold. False means we LOST it."""
    try:
        return bool(_r.eval(_REFRESH_LUA, 1, HOLD_KEY, state["token"],
                            json.dumps(state), ttl_s))
    except Exception as e:
        logger.warning("gateway: could not refresh hold: %s", e)
        return False


def release_hold(token: str) -> bool:
    try:
        return bool(_r.eval(_RELEASE_LUA, 1, HOLD_KEY, token))
    except Exception as e:
        logger.warning("gateway: could not release hold: %s", e)
        return False


def note_gpu(sample: dict, ttl_s: int = GPU_SAMPLE_MAX_AGE_S * 2) -> None:
    """Publish the worker's nvidia-smi reading (see tasks._gpu_sampler)."""
    try:
        _r.set(GPU_KEY, json.dumps({**sample, "at": time.time()}), ex=ttl_s)
    except Exception as e:
        logger.debug("gateway: could not note the GPU sample: %s", e)


def get_gpu() -> dict | None:
    return _load(GPU_KEY)


def current_gpu_state() -> dict:
    """`gpu_state` over the live Redis readings, plus the raw sample."""
    now, gpu, hold = time.time(), get_gpu(), get_hold()
    state = gpu_state(gpu, hold, get_pending(), now)
    if gpu:
        state["sample"] = {**gpu,
                           "measured_s_ago": int(now - float(gpu.get("at") or now))}
    if hold:
        state["hold"] = {**hold,
                         "held_for_s": int(now - float(hold.get("since") or now))}
    return state


def note_card(free_mb: int, total_mb: int, holder: str,
              ttl_s: int = 3600) -> None:
    """Publish the worker's VRAM reading and what it believes is holding the
    card, for GET /api/model-gateway.

    Wanted by something2 (2026-11-02) to tell "the model is still loading"
    apart from "someone else has the card" without reading container logs.
    Never fatal and never authoritative: it is a SNAPSHOT from whenever the
    worker last measured, which is why `status` reports `measured_s_ago`
    beside it. A client that needs the truth should ask for the work and read
    the 503.
    """
    try:
        _r.set(CARD_KEY, json.dumps({"free_mb": int(free_mb),
                                     "total_mb": int(total_mb),
                                     "holder": holder, "at": time.time()}),
               ex=ttl_s)
    except Exception as e:
        logger.debug("gateway: could not note the card reading: %s", e)


def status() -> dict:
    """What both UIs poll: GET /api/model-gateway."""
    now = time.time()
    active, switching, pending = get_active(), get_switching(), get_pending()
    by_model: dict = {}
    for p in pending.values():
        m = by_model.setdefault(p.get("model"), {"queued": 0, "running": 0,
                                                  "deferred": 0})
        if p.get("running"):
            m["running"] += 1
        elif p.get("deferred"):
            m["deferred"] += 1
        else:
            m["queued"] += 1
    if active:
        idle_for = now - float(active.get("last_activity") or now)
        active = {**active, "idle_for_s": int(idle_for),
                  "pin_release_in_s": (max(0, int(IDLE_S - idle_for))
                                       if active.get("pinned") else None)}
    if switching:
        switching = {**switching,
                     "elapsed_s": round(now - float(switching["started"]), 1)}
    card = _load(CARD_KEY)
    if card:
        card = {**card,
                "measured_s_ago": int(now - float(card.get("at") or now))}
    hold = get_hold()
    if hold:
        hold = {**hold, "held_for_s": int(now - float(hold.get("since") or now))}
    return {
        "active": active,
        "switching": switching,
        "card": card,
        # A registered non-task GPU user (gpu_claim), or None.
        "hold": hold,
        # What the hardware says, so a UI never reports idle on no evidence.
        "gpu": current_gpu_state(),
        "pending": sorted(({"task_id": t, **p} for t, p in pending.items()),
                          key=lambda p: p.get("queued_at", 0)),
        "by_model": by_model,
        "idle_s": IDLE_S,
        "recheck_s": RECHECK_S,
    }
