import os
import io
import time
import json
import requests
import psycopg2
import uuid
import random
from urllib.parse import urlparse
from PIL import Image
from contextlib import asynccontextmanager
from fastapi import (FastAPI, File, Form, Header, HTTPException, Query,
                     Request, UploadFile)
from fastapi.responses import HTMLResponse, Response, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from migrations import run_migrations
from celery.result import AsyncResult
from tasks import (celery_app, generate_core_task, generate_spritesheet_task,
                   remove_background, set_cancel_flag, describe_device,
                   read_device_snapshot,
                   warm_model_task, edit_image_task, EDIT_LORAS,
                   EDIT_BASE, EDIT_ENABLED, EDIT_UNAVAILABLE_REASON,
                   EDIT_ENGINE, EDIT_MAX_SIDE)
from core_models import (roster as core_model_roster, unavailable_reason,
                         default_model, is_gguf, persistent_qwen)
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DB_URL = os.environ.get("DB_URL")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run DB migrations before accepting traffic."""
    run_migrations(DB_URL)
    yield

app = FastAPI(lifespan=lifespan)

# Automatic1111-compatible routes, so something2's admin can register this
# service as a stock A1111 provider with no code changes on its side.
from a1111 import router as a1111_router
app.include_router(a1111_router)

# Async sheet jobs. The A1111 facade above stays for single-image txt2img,
# which fits in one request; a full character is ~2 hours and cannot.
from jobs import router as jobs_router
app.include_router(jobs_router)

# One active image model at a time; see model_gateway.py.
from gateway_api import router as gateway_router
app.include_router(gateway_router)

# API keys. Replaces the single shared token that was a no-op when unset, so
# "is my API open?" has an answer the UI can show.
#
# The module itself is imported too, not just its router: the routes defined in
# THIS file were the last unauthenticated surface in the app - 18 of them,
# including every endpoint that spends GPU time. `auth.require` is inert while
# no key exists, so adding it changes nothing until the first key is minted.
import auth
from auth import router as auth_router
app.include_router(auth_router)

# One list over generated images AND finished job sheets. Before this, the
# gallery read sprite_images only and 13 finished sheets were invisible.
from assets import router as assets_router
app.include_router(assets_router)

# The API request ledger, and the entity registry it carries. Until this
# existed, 731 images generated through the A1111 facade were on disk with no
# database row of any kind - unlisted, unaddressable and re-generated on every
# repeat request. It also owns /api/activity, which is the only place that
# answers "who asked this machine to spend the GPU".
#
# The module itself is imported alongside its router, because the three
# generation endpoints defined in THIS file write ledger rows too - see
# `_ledger`.
import generations
from generations import router as generations_router
app.include_router(generations_router)

# Music and ambience loops for something2 maps. Cache-first like the tile
# facade, but an over-budget build is never revoked - see audio.py.
from audio import router as audio_router
app.include_router(audio_router)

# The brain as a text provider (decisions/0013): synchronous, refused when the
# card is busy, every call on the Activity tab.
from text import router as text_router
app.include_router(text_router)

# What models exist, which are on disk, which holds the card, and how they
# perform - plus the queue the Models tab uses to ask for a download. Reads
# models.toml, the gateway and the generations ledger; never downloads
# anything itself (decisions/0014).
from models_status import router as models_status_router
app.include_router(models_status_router)

# Reference examples and the style profiles measured from them. A tile upload
# is how the camera angle stops being a guess.
from references import router as references_router
app.include_router(references_router)

# LoRA training, queued through the same worker as generation - one GPU means
# a training run and a sheet build cannot overlap.
from training import router as training_router
app.include_router(training_router)

# Operator commands - the audit, the recovery pipeline and the test suites -
# which existed only as Makefile targets and so needed a terminal and a
# checkout. The endpoint takes a KEY from an allowlist, never a command line;
# see commands.py, which explains why that distinction is load-bearing when
# auth is off by default.
from maintenance import router as maintenance_router
app.include_router(maintenance_router)

# Isometric ground tiles. A separate spec from sheets - no actions, no frames -
# but the same queue and the same GET /api/jobs/{id} polling contract.
from tiles import router as tiles_router
app.include_router(tiles_router)

# World maps: a biome painting quantised to a declared terrain set. The picture
# and the walkable grid come from the same array, so they cannot disagree.
from maps import router as maps_router
app.include_router(maps_router)

# something2 map specs. The only SYNCHRONOUS generation surface here - a spec
# is arithmetic over a biome table, not a model, so it fits inside the single
# blocking POST their provider system supports.
from worlds import router as worlds_router
app.include_router(worlds_router)

# Animated effect sprites (projectile, burst, aura, beam): one keyframe plus
# procedural animation, polled through the same GET /api/jobs/{id}.
from vfx_api import router as vfx_router
app.include_router(vfx_router)

# Ensure images directory exists
IMAGES_DIR = "/app/images"
os.makedirs(IMAGES_DIR, exist_ok=True)

# Templates and Static files setup
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

class NoStoreStaticFiles(StaticFiles):
    """Serve generated images without letting the browser cache them.

    The gallery was rendering broken thumbnails with ERR_CACHE_READ_FAILURE in
    the console: the sheets had been cached, this mount answered the reload with
    304 Not Modified, and reading the (unreadable) disk-cache entry then failed -
    which leaves the browser with no body *and* no network fallback, so the <img>
    simply breaks. no-store keeps these responses out of the disk cache entirely,
    the one setting where that failure cannot happen. Always sending the body is
    cheap here: the files are local and the gallery lazy-loads its thumbnails.
    """

    def file_response(self, full_path, stat_result, scope, status_code: int = 200):
        # Deliberately not calling super(): its conditional-request check is what
        # produces the 304 this class exists to avoid.
        response = FileResponse(full_path, status_code=status_code, stat_result=stat_result)
        response.headers["cache-control"] = "no-store, max-age=0"
        return response


# Mount static files for serving saved images
app.mount("/images", NoStoreStaticFiles(directory=IMAGES_DIR), name="images")

# Music, ambience and sfx have their own tree, `<AUDIO_DIR>/<kind>/`, rather
# than sitting flat among the PNGs. Open for the same reason as /images: a
# browser <audio> tag sends no bearer, and the names are unguessable.
AUDIO_DIR = os.environ.get("AUDIO_DIR", "/app/audio")
os.makedirs(AUDIO_DIR, exist_ok=True)
app.mount("/audio", NoStoreStaticFiles(directory=AUDIO_DIR), name="audio")

def _db_target():
    """Host:port/name from DB_URL, without the credentials — safe to log."""
    if not DB_URL:
        return "<unset>"
    parsed = urlparse(DB_URL)
    return f"{parsed.hostname}:{parsed.port}{parsed.path}"


def get_db():
    if not DB_URL:
        logger.error("DB_URL is not set — gallery and task history are unavailable.")
        return None
    try:
        return psycopg2.connect(DB_URL)
    except Exception as e:
        # The callers degrade to an empty gallery, which is indistinguishable from
        # "no sprites yet" in the UI — so name the target the connection failed to.
        logger.error(f"DB connection to {_db_target()} failed: {e}")
        return None

def fetch_gallery_rows(limit=None):
    conn = get_db()
    if not conn:
        return []
    try:
        with conn.cursor() as cur:
            query = """
                SELECT
                    id,
                    timestamp,
                    prompt,
                    file_path,
                    duration_ms,
                    COALESCE(error, '') as error,
                    task_id,
                    progress_pct,
                    progress_msg,
                    attempt_number,
                    image_type, parent_id, components, requested_actions,
                    COALESCE(llm_name, 'Unknown') as llm_name,
                    COALESCE(step_number, 0) as step_number
                FROM (
                    SELECT
                        id,
                        timestamp,
                        prompt,
                        file_path,
                        duration_ms,
                        error,
                        task_id,
                        progress_pct,
                        progress_msg,
                        ROW_NUMBER() OVER (PARTITION BY prompt ORDER BY timestamp) AS attempt_number,
                        image_type, parent_id, components, requested_actions,
                        llm_name, step_number
                    FROM sprite_images WHERE deleted = false
                ) AS sub
                ORDER BY timestamp DESC
            """
            if limit:
                query += f" LIMIT {limit}"
            cur.execute(query)
            cols = [desc[0] for desc in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
    except Exception as e:
        print(f"Could not fetch gallery: {e}")
        return []
    finally:
        conn.close()

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

# The React build, emitted by scripts/build-frontend.sh into static/app. Its
# assets are served by the /static mount above; only the entry document needs a
# route, because the SPA owns its own routing from there.
REACT_INDEX = os.path.join("static", "app", "index.html")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """The React UI, falling back to the legacy template if it is not built.

    The fallback is not politeness: `static/app` is a build artifact and is
    gitignored, so a fresh clone has no UI at all until someone runs the build.
    Serving a blank page there would look like a broken deployment.
    """
    if os.path.isfile(REACT_INDEX):
        return FileResponse(REACT_INDEX, media_type="text/html",
                            headers={"cache-control": "no-store"})
    logger.warning("static/app/index.html missing - serving the legacy UI. "
                   "Run scripts/build-frontend.sh to build the React app.")
    return await legacy_index(request)


@app.get("/legacy", response_class=HTMLResponse)
async def legacy_index(request: Request):
    """The pre-React UI.

    Feature parity was reached on 2026-08-25: React now covers core generation,
    spritesheets, references, tiles, training, gallery, settings, crop, edit,
    task retry/delete and model warm. This is no longer a feature fallback.

    It stays for one reason only - `static/app` is a build artefact and is
    gitignored, so a fresh clone has no React UI until someone runs
    scripts/build-frontend.sh. `/` falls back here rather than serving a blank
    page that looks like a broken deployment. Safe to delete once the build is
    part of the image.
    """
    # The core-model dropdown is rendered from the roster, not hardcoded in the
    # template, so an archived checkpoint is shown as unselectable rather than
    # offered and then failed on by the worker. Both containers mount the same
    # /models cache, so this is a stat() here, not a Celery round-trip.
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"active_page": "gen", "core_models": core_model_roster()}
    )

# GET /gallery was HERE, and was DELETED rather than authenticated.
#
# It rendered `fetch_gallery_rows()` - image paths and prompts - into HTML for
# anyone who could reach the port. That was the one hole that defeated the
# reasoning for leaving the /images mount open: image names are unguessable
# (uuid4().hex[:12]) and StaticFiles does not list directories, so an
# unauthenticated client cannot find a name to ask for - unless a page hands it
# the whole list, which this one did.
#
# Gating it was not an option: a browser sends no Authorization header when it
# NAVIGATES to a page, so bearer auth on an HTML route just makes the page
# unreachable. Deleted instead, which is safe because React reached gallery
# parity on 2026-08-25 (commit 3ce440f) and serves the same data through
# /api/assets, which IS authenticated.


@app.post("/api/warm")
def warm_model(model: str = Form(default_model()),
               authorization: str | None = Header(None)):
    """Queue a model download+load. Returns immediately with a task id.

    Non-blocking on purpose: warming an uncached checkpoint can take far longer
    than any sane HTTP timeout, which is the whole reason this endpoint exists.
    Poll /api/task-status/{task_id} for completion.
    """
    auth.require(authorization, "generate")
    if is_gguf(model) and not persistent_qwen(model):
        # A per-image GGUF (the 20-step Q3_K_M) runs in its own subprocesses
        # and releases the card when it exits - nothing stays resident to
        # warm. The persistent fast model is different: warming starts its
        # long-lived process (warm_model_task). See .ai/decisions/0012.
        raise HTTPException(status_code=400, detail=(
            f"'{model}' loads per image and keeps nothing resident, so there "
            "is nothing to warm. See .ai/decisions/0012."))
    task = warm_model_task.delay(model)
    return JSONResponse({"status": "queued", "task_id": task.id, "model": model})


@app.get("/api/compute-info")
def compute_info(authorization: str | None = Header(None)):
    """Report the worker's real compute device, for the diagnostics panel.

    Deliberately round-trips through Celery rather than reading DEVICE here:
    this process is pinned to COMPUTE_DEVICE=cpu so it never competes for VRAM,
    so a local readout would always report "cpu" and mislead.

    A timeout is NOT a dead worker. The worker runs --pool=solo at concurrency
    1, so for the whole duration of a generation it consumes nothing from the
    broker and this round-trip cannot possibly return. Reporting that as 503
    "Worker unreachable" meant the panel called the worker dead every time it
    was doing its job, and filled the browser console with failed requests on
    every sprite. Fall back to the snapshot the worker leaves in Redis and say
    "busy"; only a missing snapshot means genuinely unreachable.
    """
    auth.require(authorization, "read")
    try:
        # expires: a poll that has already timed out client-side is of no use
        # when it finally reaches the front of the queue. Without this, a long
        # generation accumulates one stale describe_device per 15s and runs the
        # lot in a burst the moment it finishes.
        return describe_device.apply_async(expires=12).get(timeout=4)
    except Exception as e:
        cached = read_device_snapshot()
        if cached:
            age = max(0, int(time.time() - cached.get("snapshot_at", 0)))
            cached.update({
                "stale": True,
                "worker_state": "busy",
                "snapshot_age_s": age,
                "note": f"Worker is running a task and cannot answer; figures "
                        f"are {age}s old. A number in the minutes here means "
                        f"a long generation — or a worker that has stopped.",
            })
            return JSONResponse(cached)

        return JSONResponse(
            {"error": f"Worker did not respond: {e}", "device": "unknown",
             "worker_state": "unreachable"},
            status_code=503,
        )


@app.get("/api/settings")
def get_settings(authorization: str | None = Header(None)):
    auth.require(authorization, "read")
    conn = get_db()
    if not conn: return {"compute_mode": "cpu"}
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT key, value FROM app_settings")
            rows = cur.fetchall()
            return {row[0]: row[1] for row in rows}
    except Exception as e:
        print(f"Error fetching settings: {e}")
        return {"compute_mode": "cpu"}
    finally: conn.close()

@app.post("/api/settings")
async def save_settings(request: Request,
                        authorization: str | None = Header(None)):
    # `admin`, not `generate`: this writes app_settings, which steers what every
    # other caller gets. A key handed to something2 so it can render sprites has
    # no business changing this machine's configuration.
    auth.require(authorization, "admin")
    data = await request.json()
    conn = get_db()
    if not conn: return JSONResponse({"status": "error"}, status_code=500)
    try:
        with conn:
            with conn.cursor() as cur:
                for k, v in data.items():
                    cur.execute(
                        "INSERT INTO app_settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = %s, updated_at = CURRENT_TIMESTAMP",
                        (k, json.dumps(v), json.dumps(v))
                    )
        return {"status": "success"}
    except Exception as e:
        print(f"Error saving settings: {e}")
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)
    finally: conn.close()


@app.get("/api/core-models")
def core_models(authorization: str | None = Header(None)):
    """The step-1 model roster with live availability.

    Lets the page re-check after a restore without a container restart, and
    gives any other client the same answer the dropdown was rendered from.
    """
    auth.require(authorization, "read")
    return JSONResponse({"models": core_model_roster()})


def _ledger(request, principal, row, kind, route, prompt, model):
    """Record who asked for a browser-side generation, beside its image row.

    The three endpoints below spend GPU time and, until migration 018, were the
    only generation paths with no attribution at all: they wrote a
    `sprite_images` row and the Activity tab could say nothing about them
    except "browser (local UI)" - true of every one of them, including calls
    made with a key from another machine.

    `row` is the `RETURNING id` result. It is passed in rather than fetched
    here so this stays inside the caller's transaction: the ledger row and the
    image row are one fact, and a ledger row pointing at an image that was
    rolled back would be worse than no ledger row.

    NOTE THIS NEVER CALLS `finish`. The worker owns the outcome and writes it to
    `sprite_images`; `activity_v` resolves the status through `image_id`. Adding
    a ledger write to `tasks.py` would mean restarting the GPU worker for a
    bookkeeping change, which is a bad trade on a card with no spare VRAM.
    """
    if not row:
        return
    generations.begin(kind=kind, route=route, prompt=prompt or "",
                      model=model, image_id=row[0],
                      caller=generations.describe_caller(principal, request))


@app.post("/api/generate_core")
def generate_core(request: Request,
                  prompt: str = Form(...),
                  # The roster default, not sdxl-turbo: turbo was dropped from
                  # the roster (distilled, guidance 0, lost the bench) but this
                  # fallback kept serving it to any caller that omitted the field.
                  llm_name: str = Form(default_model()),
                  authorization: str | None = Header(None)):
    principal = auth.require(authorization, "generate")
    # Refuse a model that is not on disk instead of queueing work that cannot
    # succeed. Offline, a missing checkpoint is not a transient failure: the
    # worker would log a load error, write "Model failed to load on worker" to
    # the task row, and leave a dead entry in the queue panel that invites a
    # Retry which fails identically. Say why here, where the operator is.
    reason = unavailable_reason(llm_name)
    if reason:
        logger.warning(f"Refusing generate_core for '{llm_name}': {reason}")
        raise HTTPException(status_code=409, detail=reason)

    task = generate_core_task.delay(prompt, llm_name)
    conn = get_db()
    if conn:
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "INSERT INTO sprite_images (prompt, task_id, progress_msg, image_type, llm_name, step_number) VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
                        (prompt, task.id, "Waiting in queue...", "core", llm_name, 1)
                    )
                    _ledger(request, principal, cur.fetchone(), "core",
                            "/api/generate_core", prompt, llm_name)
        except Exception as e: print(f"Record error: {e}")
        finally: conn.close()
    return JSONResponse({"status": "queued", "task_id": task.id})

# Uploads are art, not archives - same ceiling references.py uses for the
# same reason: generous for a spritesheet, small enough that a mis-drag of a
# video file fails fast rather than slowly filling the disk.
IMAGE_UPLOAD_MAX_BYTES = 24 * 1024 * 1024

@app.post("/api/images", status_code=201)
async def upload_image(file: UploadFile = File(...),
                       authorization: str | None = Header(None)):
    """Store an already-approved image for use as a job's `concept_image`.

    SOMET-660: something2 wants a creature sheet to start from the entity's
    approved art instead of `/api/generate_core` inventing one. This is the
    intake for that art - nothing else. It does not measure, score or train
    on the upload; that is what /api/references is for, and reusing it here
    would feed someone's uploaded art into the LoRA training set, which is
    not what an approved-art upload consents to.

    `POST /api/jobs` resolves `concept_image` with
    `os.path.join(IMAGES_DIR, os.path.basename(concept))` - the same
    traversal guard `/api/edit`'s `source` uses on a filename it did not
    create. Applied here to the CLIENT-SUPPLIED name as well, for the same
    reason: a crafted `../../something` must not escape IMAGES_DIR. Unlike
    `/api/edit`, this endpoint is the one WRITING the file, so the basename
    alone is not enough - two uploads named "goblin.png" would silently
    overwrite each other (or, worse, an unrelated file that happens to share
    a name with something this service generates). A short random prefix
    keeps the caller's own name readable in the path without that collision.
    """
    auth.require(authorization, "generate")

    blob = await file.read()
    if not blob:
        raise HTTPException(status_code=400, detail="empty upload")
    if len(blob) > IMAGE_UPLOAD_MAX_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"{len(blob) / 1e6:.1f} MB exceeds the "
                   f"{IMAGE_UPLOAD_MAX_BYTES / 1e6:.0f} MB limit")

    try:
        img = Image.open(io.BytesIO(blob))
        img.load()
    except Exception as e:
        raise HTTPException(status_code=400,
                            detail=f"not a readable image: {e}")

    # Keep the alpha channel if the upload actually has one; do not invent one
    # for an opaque source. The project's cutout path treats "has alpha" as a
    # fact about the image, and a flattened-to-RGBA opaque upload would read as
    # a sprite with a fully-opaque mask instead of as a non-transparent image.
    has_alpha = img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info)
    img = img.convert("RGBA" if has_alpha else "RGB")

    safe_name = os.path.basename(file.filename or "upload.png")
    stem = os.path.splitext(safe_name)[0] or "upload"
    name = f"upload_{uuid.uuid4().hex[:8]}_{stem}.png"
    path = os.path.join(IMAGES_DIR, name)
    img.save(path, "PNG")

    return {"status": "success", "concept_image": name,
           "url": f"/images/{name}", "transparent": has_alpha}

@app.get("/api/edit-capabilities")
def edit_capabilities(authorization: str | None = Header(None)):
    """What the editing model can be asked to do.

    Reported from the constants rather than written out here, because the
    engine is switchable (tasks.EDIT_ENGINE, .ai/decisions/0015) and a
    hardcoded model name is how the queue came to attribute every FLUX failure
    to a Qwen checkpoint that was not installed - see the sprite_images insert
    below.

    `null` is the only capability: both engines are instruction-following
    editors and do these from the prompt alone. EDIT_LORAS is empty on the Qwen
    path on purpose - the camera LoRA that exists pins pose as well as framing,
    which fights an edit instruction (tasks._edit_qwen).
    """
    auth.require(authorization, "read")
    qwen = EDIT_ENGINE != "flux-nf4"
    return JSONResponse({
        "model": ("Qwen-Image-Edit-2511 (GGUF, Lightning 4-step)" if qwen
                  else "FLUX.1-Kontext-dev (NF4)"),
        "engine": EDIT_ENGINE,
        "capabilities": [None] + sorted(EDIT_LORAS.keys()),
        "note": "Editing is instruction-driven, unlike img2img: say what to "
                "change ('remove the shield', 'show this character from the "
                "side'), not how far to deviate. One task at a time: the "
                "transformer takes most of the card, so this evicts any "
                "generation pipeline." + (
                    " Output is square at source_max_side; a wide source is "
                    "squashed, not letterboxed. Leave steps and cfg_scale "
                    "unset: the Lightning LoRA is step-distilled, so 4 steps "
                    "at cfg 1.0 is what it was trained for and a higher cfg "
                    "silently washes the result out." if qwen else ""),
        "source_max_side": EDIT_MAX_SIDE,
        # Pinned on the Qwen path, not a range to tune - see tasks._edit_qwen.
        "guidance_range": [1.0, 1.0] if qwen else [2.5, 4.0],
        "default_steps": 4 if qwen else 20,
    })


@app.post("/api/edit")
def edit_image(request: Request,
               source: str = Form(...), instruction: str = Form(...),
               capability: str = Form(None), steps: int = Form(0),
               cfg_scale: float = Form(1.0), seed: int = Form(-1),
               transparent: bool | None = Form(None),
               authorization: str | None = Header(None)):
    """Apply a natural-language edit to an image already in IMAGES_DIR.

    `source` is a filename, not a path: joining a caller-supplied path would let
    any file on the worker be opened. Only the images directory is reachable.

    steps=0 means "the engine's own default" - 4 on the Qwen path, because the
    Lightning LoRA is 4-step distilled. The old defaults were 20 steps at cfg
    4.0, which were right for FLUX Kontext and are the documented way to wash
    out a distilled model's output, so they could not stay once the engine
    changed (.ai/decisions/0015). cfg_scale is ignored entirely on the Qwen
    path; /api/edit-capabilities reports its range as [1.0, 1.0] to say so.

    `transparent` unset means "match the source". The editor returns RGB, so
    an edit of a cut-out core comes back with its background painted in -
    measured 60.8% transparent in, 0.0% out - and a sheet built from an opaque
    concept carries that backdrop into the game. Pass false for a deliberately
    opaque result (a tile, a terrain patch), true to force the cutout on a
    source that had none.
    """
    principal = auth.require(authorization, "generate")
    if not EDIT_ENABLED:
        # 503, not 500: the service is fine, this capability is switched
        # off. Refuse before queueing rather than letting the worker find
        # out - an edit holds the whole card for its duration, so a queued
        # one blocks generation behind it for nothing.
        return JSONResponse({"error": EDIT_UNAVAILABLE_REASON,
                             "enable_with": "EDIT_ENABLED=1"}, status_code=503)

    name = os.path.basename(source)
    path = os.path.join("/app/images", name)
    if not os.path.exists(path):
        return JSONResponse({"error": f"No such image: {name}"}, status_code=404)
    if capability and capability not in EDIT_LORAS:
        return JSONResponse(
            {"error": f"Unknown capability '{capability}'",
             "available": sorted(EDIT_LORAS.keys())}, status_code=400)

    task = edit_image_task.delay(path, instruction, capability, steps,
                                 cfg_scale, seed, transparent)
    conn = get_db()
    if conn:
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "INSERT INTO sprite_images (prompt, task_id, progress_msg, image_type, llm_name, step_number) VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
                        # Record the model that actually runs. This said
                        # "qwen-image-edit-2511/..." long after the editor moved
                        # to FLUX Kontext NF4, so the queue and the gallery
                        # attributed every FLUX failure to a model that is not
                        # installed — which is a bad place to start debugging.
                        (instruction, task.id, "Waiting in queue...", "edit",
                         f"{EDIT_BASE}/{capability or 'base'}", 1)
                    )
                    _ledger(request, principal, cur.fetchone(), "edit",
                            "/api/edit", instruction,
                            f"{EDIT_BASE}/{capability or 'base'}")
        except Exception as e: print(f"Record error: {e}")
        finally: conn.close()
    return JSONResponse({"status": "queued", "task_id": task.id})


@app.post("/api/generate_sheet")
def generate_sheet(request: Request,
                   parent_id: int = Form(...), actions: str = Form(...),
                   # Was "stabilityai/sdxl-turbo", which 0002 dropped for cause
                   # and which is not cached - so a sheet request that omitted
                   # llm_name could only fail under HF_HUB_OFFLINE=1. The core
                   # route above has used default_model() all along; this is
                   # the gap 0012 named in its Open #2. Changed 2026-10-13.
                   llm_name: str = Form(default_model()),
                   width: int = Form(128), height: int = Form(128),
                   motion_steps: int = Form(4),
                   authorization: str | None = Header(None)):
    principal = auth.require(authorization, "generate")
    actions_list = json.loads(actions)
    task = generate_spritesheet_task.delay(parent_id, actions_list, llm_name, width, height, motion_steps)
    conn = get_db()
    if conn:
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "INSERT INTO sprite_images (prompt, task_id, progress_msg, image_type, parent_id, requested_actions, llm_name, step_number) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                        (str(actions_list), task.id, "Waiting in queue...", "spritesheet", parent_id, json.dumps(actions_list), llm_name, 2)
                    )
                    _ledger(request, principal, cur.fetchone(), "spritesheet",
                            "/api/generate_sheet", str(actions_list), llm_name)
        except Exception as e: print(f"Record error: {e}")
        finally: conn.close()
    return JSONResponse({"status": "queued", "task_id": task.id})

@app.post("/api/crop")
async def crop_sprite(request: Request,
                      authorization: str | None = Header(None)):
    principal = auth.require(authorization, "generate")
    try:
        data = await request.json()
        source_id = data.get('source_id')
        x = int(data.get('x', 0))
        y = int(data.get('y', 0))
        w = int(data.get('w', 0))
        h = int(data.get('h', 0))
        
        if not source_id or w == 0 or h == 0:
            raise HTTPException(status_code=400, detail="Invalid crop data")
            
        conn = get_db()
        if not conn: raise HTTPException(status_code=500, detail="DB Connection failed")
        
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT file_path, prompt, llm_name FROM sprite_images WHERE id = %s", (source_id,))
                    row = cur.fetchone()
                    if not row: raise HTTPException(status_code=404, detail="Source image not found")
                    
                    orig_path, prompt, llm_name = row
                    if not os.path.exists(orig_path):
                        raise HTTPException(status_code=404, detail="Original file missing on disk")
                        
                    # Perform Crop
                    with Image.open(orig_path) as img:
                        # PIL crop uses (left, top, right, bottom)
                        cropped = img.crop((x, y, x + w, y + h))
                        cropped = remove_background(cropped)
                        
                        filename = f"crop_{uuid.uuid4().hex[:12]}.png"
                        filepath = os.path.join(IMAGES_DIR, filename)
                        cropped.save(filepath, "PNG")
                        
                        # Save new core record with source link
                        cur.execute(
                            "INSERT INTO sprite_images (prompt, file_path, image_type, parent_id, cropped_from, progress_pct, progress_msg, llm_name, duration_ms) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                            (f"Cropped: {prompt}", filepath, "core", source_id, source_id, 100, "Cropped & Saved", llm_name, 0)
                        )
                        new_row = cur.fetchone()
                        # A crop spends no GPU, so it was left out of the ledger
                        # at first. That was the wrong line to draw: the
                        # Activity tab is a record of what changed the image
                        # library, and a crop creates a new core that the
                        # spritesheet step can then be pointed at. Cheap is not
                        # the same as invisible.
                        _ledger(request, principal, new_row, "core",
                                "/api/crop", f"Cropped: {prompt}", llm_name)
                        new_id = new_row[0]
                        return {"status": "success", "id": new_id, "url": f"/images/{filename}"}
        finally: conn.close()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# The vocabulary the Entity search box autocompletes against. Prompts here are
# comma-separated tags ("green zombie, tattered clothes, pixel art"), so the
# useful unit is the tag, not the whole prompt: nobody remembers the exact
# sentence they typed a fortnight ago, but they do recognise "tattered clothes"
# when it is offered. Ranked by how often a tag has actually been used, which
# puts this project's real vocabulary first rather than an alphabet.
CORE_SUGGEST_SQL = """
    SELECT term FROM (
        SELECT regexp_replace(lower(btrim(term)), '^cropped:[[:space:]]*', '') AS term,
               count(*) AS n
        FROM sprite_images, LATERAL unnest(string_to_array(prompt, ',')) AS tag(term)
        WHERE image_type='core' AND deleted = false AND prompt IS NOT NULL
        GROUP BY 1
    ) s
    WHERE length(term) BETWEEN 3 AND 40
    ORDER BY n DESC, term ASC
    LIMIT 40
"""


@app.get("/api/cores")
def get_cores(q: str | None = Query(None, description="substring of the prompt"),
              limit: int = Query(24, ge=1, le=200),
              offset: int = Query(0, ge=0),
              authorization: str | None = Header(None)):
    """Entities, newest first, searchable and paged.

    This used to return a bare list hard-capped at 24 rows, which is why the
    Entity tab could only ever show the two dozen newest: everything older was
    generated, stored, and then unreachable from the UI. `total` comes back
    with the page so the pager can say "24 of 137" without a second round trip.

    One of the endpoints that ENUMERATES image filenames. That matters more
    than it looks: the /images mount is deliberately left unauthenticated, and
    the argument for that is only sound while no unauthenticated caller can
    discover a name to ask for. Keep this authenticated.
    """
    auth.require(authorization, "read")
    empty = {"items": [], "total": 0, "limit": limit, "offset": offset,
             "suggestions": []}
    conn = get_db()
    if not conn: return empty

    where = ["image_type='core'", "file_path IS NOT NULL", "deleted = false"]
    params: list = []
    if q:
        where.append("prompt ILIKE %s")
        params.append(f"%{q}%")
    clause = " AND ".join(where)

    try:
        with conn.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM sprite_images WHERE {clause}",
                        params)
            total = cur.fetchone()[0]

            cur.execute(
                f"SELECT id, file_path, prompt, timestamp FROM sprite_images "
                f"WHERE {clause} ORDER BY timestamp DESC, id DESC LIMIT %s OFFSET %s",
                params + [limit, offset])
            cols = [desc[0] for desc in cur.description]
            items = []
            for row in cur.fetchall():
                r = dict(zip(cols, row))
                ts = r.pop("timestamp", None)
                r["created_at"] = ts.isoformat() if ts else None
                items.append(r)

            # Deliberately NOT filtered by `q`: the suggestions are the whole
            # vocabulary to search within, so narrowing them by what has been
            # typed so far would remove exactly the terms still worth offering.
            cur.execute(CORE_SUGGEST_SQL)
            suggestions = [row[0] for row in cur.fetchall()]

            return {"items": items, "total": total, "limit": limit,
                    "offset": offset, "suggestions": suggestions}
    except Exception as e:
        print(f"Error fetching cores: {e}")
        return empty
    finally: conn.close()

@app.delete("/api/task/{id}")
def delete_task(id: int, authorization: str | None = Header(None)):
    auth.require(authorization, "generate")
    conn = get_db()
    if not conn: raise HTTPException(status_code=500, detail="DB Connection failed")
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute("SELECT file_path, components, task_id, sub_task_ids FROM sprite_images WHERE id = %s", (id,))
                row = cur.fetchone()
                if row:
                    filepath = row[0]
                    comps = row[1]
                    task_id_to_revoke = row[2]
                    sub_task_ids_json = row[3] if len(row) > 3 else None
                     # 1. Set cooperative cancel flags (stops inference callback loops)
                    if task_id_to_revoke:
                        try:
                            set_cancel_flag(task_id_to_revoke)
                        except Exception as e:
                            print(f"Error setting cancel flag for {task_id_to_revoke}: {e}")

                    if sub_task_ids_json:
                        try:
                            sub_ids = sub_task_ids_json if isinstance(sub_task_ids_json, list) else json.loads(sub_task_ids_json)
                            if isinstance(sub_ids, list):
                                for sid in sub_ids:
                                    try:
                                        set_cancel_flag(sid)
                                    except Exception as e:
                                        print(f"Error setting cancel flag for sub-task {sid}: {e}")
                        except Exception as parse_e:
                            print(f"Error parsing sub_task_ids: {parse_e}")

                    # 2. Also send SIGTERM via Celery revoke (belt + suspenders)
                    if sub_task_ids_json:
                        try:
                            sub_ids = sub_task_ids_json if isinstance(sub_task_ids_json, list) else json.loads(sub_task_ids_json)
                            if isinstance(sub_ids, list):
                                for sid in sub_ids:
                                    try:
                                        celery_app.control.revoke(sid, terminate=True)
                                    except Exception as e:
                                        print(f"Error revoking sub-task {sid}: {e}")
                        except Exception:
                            pass

                    # 3. Revoke primary task
                    if task_id_to_revoke:
                        try:
                            celery_app.control.revoke(task_id_to_revoke, terminate=True)
                        except Exception as revoke_e:
                            print(f"Error revoking main task {task_id_to_revoke}: {revoke_e}")

                # 4. GUARANTEE database flag update
                cur.execute("UPDATE sprite_images SET deleted = true WHERE id = %s", (id,))
                logger.info(f"Task record {id} marked as deleted in DB.")
        return {"status": "deleted"}
    finally: conn.close()

@app.post("/api/task/{id}/retry")
def retry_task(id: int, request: Request,
               authorization: str | None = Header(None)):
    principal = auth.require(authorization, "generate")
    conn = get_db()
    if not conn: raise HTTPException(status_code=500, detail="DB Connection failed")
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute("SELECT prompt, image_type, parent_id, requested_actions, llm_name, step_number FROM sprite_images WHERE id = %s", (id,))
                row = cur.fetchone()
                if not row:
                    raise HTTPException(status_code=404, detail="Task not found")
                
                prompt, image_type, parent_id, requested_actions, llm_name, step_number = row
                
                # default_model(), not sdxl-turbo: a retry of a row whose
                # llm_name was never recorded must not reach for a checkpoint
                # that was dropped from the roster and is not on disk.
                llm_actual = llm_name if llm_name and llm_name != 'Unknown' else default_model()
                
                if image_type == "core":
                    task = generate_core_task.delay(prompt, llm_actual)
                    cur.execute(
                        "INSERT INTO sprite_images (prompt, task_id, progress_msg, image_type, llm_name, step_number) VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
                        (prompt, task.id, "Waiting in queue...", "core", llm_actual, step_number)
                    )
                    # A retry spends the card exactly as the original did, so
                    # it is attributed exactly as the original is.
                    _ledger(request, principal, cur.fetchone(), "core",
                            "/api/task/{}/retry".format(id), prompt, llm_actual)
                elif image_type == "spritesheet":
                    task = generate_spritesheet_task.delay(parent_id, requested_actions, llm_actual, 128, 128, 4)
                    cur.execute(
                        "INSERT INTO sprite_images (prompt, task_id, progress_msg, image_type, parent_id, requested_actions, llm_name, step_number) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                        (prompt, task.id, "Waiting in queue...", "spritesheet", parent_id, json.dumps(requested_actions), llm_actual, step_number)
                    )
                    _ledger(request, principal, cur.fetchone(), "spritesheet",
                            "/api/task/{}/retry".format(id), prompt, llm_actual)
                else:
                    # Reads the retryable types off the front, so an "edit" row
                    # lands here. It used to answer by putting `task.id` in the
                    # payload — a name that is only bound inside the two
                    # branches above — so this line raised NameError and the
                    # caller got a 500 with no message. Unreachable while Retry
                    # was only offered on completed tasks; not any more.
                    #
                    # 400, and honest about why: an edit is defined by its
                    # SOURCE IMAGE, and the row stores only the instruction as
                    # its prompt. There is nothing here to re-run.
                    raise HTTPException(
                        status_code=400,
                        detail=f"Tasks of type '{image_type}' cannot be retried "
                               f"from history. Re-submit it against the source image.",
                    )

                return {"status": "queued", "task_id": task.id, "image_type": image_type}
    finally: conn.close()

@app.get("/api/task-status/{task_id}")
def get_task_status(task_id: str, authorization: str | None = Header(None)):
    auth.require(authorization, "read")
    res = AsyncResult(task_id, app=celery_app)
    result_data = res.result if res.ready() else None
    return {"task_id": task_id, "status": res.status, "result": result_data}

def _job_for_task(task_id: str) -> str | None:
    """The jobs row a celery id belongs to, if any. See cancel_celery_task."""
    conn = get_db()
    if not conn:
        return None
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id FROM jobs WHERE celery_task_id = %s",
                            (task_id,))
                row = cur.fetchone()
                return str(row[0]) if row else None
    except Exception as e:
        logger.warning("cancel: could not look up a job for %s: %s", task_id, e)
        return None
    finally:
        conn.close()


def _history_row_for_task(task_id: str):
    """The newest live sprite_images row for a celery id, or None."""
    conn = get_db()
    if not conn:
        return None
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id FROM sprite_images WHERE task_id = %s "
                    "AND COALESCE(deleted, false) = false "
                    "ORDER BY id DESC LIMIT 1", (task_id,))
                row = cur.fetchone()
                return row[0] if row else None
    except Exception as e:
        logger.warning("cancel: could not find a row for %s: %s", task_id, e)
        return None
    finally:
        conn.close()


def _mark_row_cancelled(row_id: int, started: bool) -> None:
    """Say so where the queue panel looks.

    `error` is written only for a task that never STARTED, because nothing else
    ever will: a revoked-before-start task runs no body, so the row would sit
    at "Waiting in queue..." forever. A running task writes its own error when
    it notices the flag (tasks._core_cancelled), and writing one from here
    would race it.
    """
    conn = get_db()
    if not conn:
        return
    try:
        with conn:
            with conn.cursor() as cur:
                if started:
                    cur.execute(
                        "UPDATE sprite_images SET progress_msg = %s "
                        "WHERE id = %s", ("Cancelling by request", row_id))
                else:
                    cur.execute(
                        "UPDATE sprite_images SET progress_msg = %s, "
                        "error = COALESCE(error, %s) WHERE id = %s",
                        ("Cancelled", "Cancelled before it started", row_id))
    except Exception as e:
        logger.warning("cancel: could not update row %s: %s", row_id, e)
    finally:
        conn.close()


@app.delete("/api/tasks/{task_id}")
def cancel_celery_task(task_id: str, authorization: str | None = Header(None)):
    """Cancel a task by its CELERY id - the id POST /api/generate_core returns.

    Why this exists, and why DELETE /api/task/{id} is not it: that route takes
    the integer HISTORY id, marks the row `deleted`, and revokes with
    `terminate=True`. A caller that dispatched a concept and then gave up (a
    halt, a queue cap, a run timeout) holds only the celery id, does not want
    the history row erased, and must not signal a --pool=solo worker's only
    process. Asked for by something2 (SOMET-749) after two abandoned concepts
    ran for nothing on 2026-10-27.

    BEST EFFORT, AND 200 EVEN FOR AN ID THAT DOES NOT EXIST. Celery reports an
    unknown id as PENDING - indistinguishable from "queued, not yet started" -
    so there is no honest 404 to give. A repeat cancel is also 200. Read
    `state` and `was_running` rather than the status code.

    WHAT IT DOES TO A TASK ALREADY RUNNING, per lane:
      * An SDXL/diffusers core stops inside one denoise step, via the flag its
        step callback now reads (tasks._generate_core_once).
      * A GGUF (Qwen) core is NOT interrupted mid-denoise: that request is
        served by the persistent warm child over stdin, and stopping it would
        mean killing ~17 GiB of warm model and charging the next concept
        ~60-100s of cold reload. It is flagged, so the retry loop stops at the
        next attempt boundary and the result is discarded - but the attempt
        already on the card runs to completion.
      * A sheet job is NOT cancelled here. Its celery id is recognised and
        delegated to DELETE /api/jobs/{job_id}, which owns the two-phase
        cancelling/cancelled contract (SOMET-694); a bare revoke would stop
        the task while the row said `running` forever.
    """
    auth.require(authorization, "generate")

    job_id = _job_for_task(task_id)
    if job_id:
        from jobs import cancel_job
        out = cancel_job(job_id, authorization)
        return {**out, "kind": "job", "task_id": task_id,
                "note": ("this celery id belongs to a sheet job; cancelled "
                         "through the jobs contract. "
                         + str(out.get("note", "")))}

    state = "UNKNOWN"
    try:
        state = AsyncResult(task_id, app=celery_app).state
    except Exception as e:
        logger.warning("cancel %s: could not read celery state: %s", task_id, e)
    was_running = state == "STARTED"

    # The flag stops a task already on the card, cooperatively. The revoke
    # stops one still in the queue. NOT terminate=True: this worker is
    # --pool=solo, so terminating the running task signals the only worker
    # process - the same reason jobs.cancel_job leaves it off.
    flagged = revoked = False
    try:
        set_cancel_flag(task_id)
        flagged = True
    except Exception as e:
        logger.warning("cancel %s: could not set the flag: %s", task_id, e)
    try:
        celery_app.control.revoke(task_id)
        revoked = True
    except Exception as e:
        logger.warning("cancel %s: could not revoke: %s", task_id, e)

    # Clear the gateway's pending entry for a task that has not started.
    #
    # `@task_revoked` already does this - but only when the worker reaches the
    # message and discards it, which on a solo worker busy with a multi-hour
    # sheet can be hours away. Until then the entry refuses every switch away
    # from that model, which is the symptom something2 reported on REVOKED
    # task 4afb945e.
    #
    # Only for a task that is NOT running: unregistering a live one would let
    # the gateway switch models under it. Safe here precisely because this task
    # has just been flagged and revoked - it will refuse to do any work.
    cleared = False
    if not was_running:
        try:
            import model_gateway
            if task_id in (model_gateway.get_pending() or {}):
                model_gateway.unregister(task_id)
                cleared = True
        except Exception as e:
            logger.warning("cancel %s: could not clear gateway pending: %s",
                           task_id, e)

    row_id = _history_row_for_task(task_id)
    if row_id:
        _mark_row_cancelled(row_id, was_running)

    logger.info("cancel %s: state=%s running=%s revoked=%s flagged=%s "
                "pending_cleared=%s row=%s", task_id, state, was_running,
                revoked, flagged, cleared, row_id)
    return {"task_id": task_id, "kind": "task", "state": state,
            "was_running": was_running, "revoked": revoked,
            "cancel_flag": flagged, "cleared_from_gateway_pending": cleared,
            "history_id": row_id,
            "note": ("best effort: a queued task will not run; a running SDXL "
                     "core stops within a denoise step; a running GGUF core "
                     "finishes its current attempt and the result is "
                     "discarded. Poll GET /api/task-status/{task_id}.")}


@app.get("/api/tasks/recent")
def recent_tasks(authorization: str | None = Header(None)):
    # Enumerates image filenames, like /api/cores. See the note there.
    auth.require(authorization, "read")
    return fetch_gallery_rows(limit=12)