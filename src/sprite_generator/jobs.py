"""Async sheet jobs for something2.

The contract, per the consumer's own description:

    something2 puts a task on a queue and does NOT wait. All it needs back
    immediately is a task number. Later it asks for status - either for one
    task, or for all the tasks it has sent.

This supersedes what `.ai/specs/something2-provider/contract.md` says. That
document was written from their published `docs/ai-providers.md`, which
describes a synchronous txt2img facade and states that submit/poll is
unsupported (their SOMET-334) - **and it carried an explicit caveat that their
actual calling code had never been read.** The caveat was the accurate part.

Why this is not the A1111 facade with a longer timeout: a full character is
~2 hours of GPU time on this hardware (measured, ADR 0005). No HTTP timeout
makes that synchronous. The facade in `a1111.py` stays for single-image
txt2img, which genuinely does fit in one request.

Endpoints:

    POST   /api/jobs              -> 202 {"job_id": ..., "status": "queued"}
    GET    /api/jobs/{job_id}     -> one job
    GET    /api/jobs?ids=a,b,c    -> those jobs        (poll a known set)
    GET    /api/jobs?since=<ts>   -> jobs updated since (poll for changes)
    GET    /api/jobs/{job_id}/sheet  -> the finished PNG
    GET    /api/jobs/{job_id}/atlas  -> the atlas JSON
    DELETE /api/jobs/{job_id}     -> request cancellation

    GET    /api/jobs/{job_id}/frames               -> the per-frame PNG index
    GET    /api/jobs/{job_id}/frames/{row}/{n}.png -> one finished cell
    POST   /api/jobs/{job_id}/redraw               -> 202, a child job id

A sheet is a folder of per-frame images and sheet.png is assembled from them,
so one cell can be re-rendered without touching the other 335. The redraw
endpoint returns a NEW job id to poll through the same GET above rather than
inventing a second status shape, and it rewrites the PARENT's sheet in place -
a caller holding /api/jobs/{parent}/sheet keeps working.

Every addition here is additive. The POST /api/jobs body, the job status
fields, the /sheet PNG layout and the existing /atlas fields are unchanged;
the atlas gains `quality`, `frames` and, on a flipped row, `mirrored_from`.
"""

import json
import logging
import os
import uuid
from datetime import datetime, timezone

import psycopg2
import psycopg2.extras
from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

# The pose library. stdlib-only, so the API process can consult it without
# pulling in the Celery/torch import chain that tasks.py brings.
import actions as action_lib
import auth
import engines
# The request ledger. Safe at module scope - `generations` pulls in auth,
# fastapi and psycopg2 and nothing from the Celery/torch chain, which is also
# why `a1111.py` imports it the same way.
import generations

logger = logging.getLogger(__name__)
router = APIRouter()

DB_URL = os.environ.get("DB_URL")
API_TOKEN = os.environ.get("SPRITE_API_TOKEN", "").strip()
IMAGES_DIR = "/app/images"

# Terminal states. A client that sees one of these can stop polling.
TERMINAL = {"done", "failed", "cancelled"}

# `cancelling` is deliberately NOT terminal: it means "asked to stop, and the
# task has not confirmed it yet". something2 polls status and needs to tell
# those apart - a job that reads `cancelled` while its stage is still drawing
# told them the GPU was free when it was not (SOMET-694). The task itself
# writes `cancelled` once it has actually left the conveyor.
CANCELLING = "cancelling"

# The cap on one redraw request, named once so the validator and the
# capability block the UI reads cannot disagree about it.
REDRAW_MAX_FRAMES = 64


def _db():
    return psycopg2.connect(DB_URL)


def _require_auth(authorization: str | None, scope: str = "read"):
    """Delegates to the shared key system.

    This used to be a local check against one env var that began
    `if not API_TOKEN: return`. Leaving it in place after migration 013 would
    have been worse than never adding keys at all: creating a key would secure
    /api/assets and /api/references while /api/jobs - the endpoint that spends
    GPU hours - stayed open, and the UI would have said "API secured".

    The legacy token still works; `auth` honours it. See auth.py.
    """
    return auth.require(authorization, scope)


# The renderers a sheet can be drawn with. `diffusers` is the lane that has
# always existed; `comfyui-hq` is the quality lane. Kept as data rather than a
# literal in the validator so `main.py` and the gateway read one list.
#
# Built from engines.ENGINE_INFO, which also describes each one for the
# catalog route - one list, so the validator and what callers are told can
# never disagree.
ENGINES = tuple(engines.ENGINE_INFO)

# The engine a caller gets when they say nothing, which must stay `diffusers`
# forever: every existing something2 integration omits the field, and changing
# what silence means would move every one of them onto a lane that costs hours
# per sheet without anyone asking for it.
DEFAULT_ENGINE = "diffusers"


class JobSpec(BaseModel):
    """What to build. Every field has a default so a minimal POST works."""

    prompt: str = Field("", description="concept prompt, if generating a concept")
    concept_image: str | None = Field(
        None, description="path under images/ to use instead of generating one")
    actions: list[str] = Field(default_factory=lambda: ["walk"])
    directions: list[str] = Field(
        default_factory=lambda: ["s", "se", "e", "ne", "n", "nw", "w", "sw"])
    frames: int = 4

    @field_validator("directions")
    @classmethod
    def _empty_means_front(cls, v):
        """An explicitly EMPTY direction list means front only.

        Not the same as omitting the field, which keeps the documented full
        turnaround for existing API consumers. The UI always sends the array,
        so unticking every direction arrives here as [] - and a direction is
        not something a caller should be forced to think about to get a sheet.
        Front is the cheapest possible answer (one row) and the canonical
        facing, so an empty choice costs 8 minutes rather than 24.
        """
        return v if v else ["s"]
    cell: str = "48x64"
    colors: int = 24
    seed: int = 0

    # Name of a style profile derived from reference art. When set, its
    # MEASURED constraints win over the defaults above - most importantly the
    # camera elevation, which is otherwise an unverified guess.
    #
    # Opt-in by name rather than "use the newest profile": a job whose output
    # depends on which profile happened to be derived last is not reproducible.
    style_profile: str | None = None

    # Declared because `build_sheet_job` reads `spec.get("concept_check", True)`
    # and tells the caller, in the failure message, to "Pass concept_check=false
    # to build anyway". Pydantic drops undeclared fields silently and
    # `model_dump()` is what gets stored, so that flag never reached the task:
    # a caller followed the instruction, sent it, and got the identical refusal.
    # The escape hatch for a wide creature or a vehicle did not exist.
    #
    # This is the pairing to watch for anywhere - a field the model does not
    # declare, read downstream with `.get(name, default)`. The drop is silent,
    # the default is plausible, and nothing between them can tell that the
    # caller ever spoke. `tiles.py` shows the other correct shape: it augments
    # the dump explicitly, `{**spec.model_dump(), "tile_h": h}`, for values the
    # server computes rather than the caller supplies.
    concept_check: bool = True

    # Run the redraw rounds. The CHECKS always run - they are a by-product of
    # the cutout that every cell needs anyway, and the atlas reports them
    # either way - so this only controls whether a failing frame is
    # re-rendered. Declared here rather than read with `.get` downstream for
    # the reason `concept_check` records: Pydantic drops an undeclared field
    # silently and the caller cannot tell it was ignored.
    quality_checks: bool = True

    # Which renderer draws this sheet. Declared here for exactly the reason
    # `concept_check` records above: an undeclared field is dropped in
    # silence, and silence is the one failure mode this field cannot have. A
    # caller that asks for the high-quality lane and is quietly served the
    # fast one gets a sheet that looks like the lane it paid hours for did
    # nothing, with no way to tell the difference from the response.
    #
    # "diffusers" is today's path, byte for byte - same stages, same defaults,
    # same output. "comfyui-hq" renders the turnaround and the action frames
    # through ComfyUI at higher precision and without the 4-step distillation;
    # everything after the render - cutout, QA, redraws, pixelate, atlas - is
    # the SAME CODE, so the two lanes differ only where they must.
    #
    # An unknown or unavailable engine is 422 + X-Error-Kind: engine_unavailable
    # and is NOT retryable, which is what distinguishes it from the 503 +
    # Retry-After that `vram_busy` returns. IT NEVER FALLS BACK: a lane that
    # silently degrades to diffusers would be indistinguishable from the HQ
    # lane not working, and the whole point of the field is to be able to tell.
    engine: str = "diffusers"

    # Per-job sampling, so a caller can trade wall clock for quality WITHOUT
    # an operator editing env vars and restarting containers. None means "use
    # the engine's configured default", which is what every existing caller
    # sends and is why today's behaviour is untouched.
    #
    # These two are the whole quality/time dial on this box, and the costs are
    # measured rather than guessed (Q6_K + group offload, 210-cell sheet):
    #
    #   4 steps, cfg 1.0   ~30 s/cell    3h07   today's default (Q2_K)
    #   6 steps, cfg 1.0   ~88 s/cell    ~5.1 h  no negative prompt possible
    #   4 steps, cfg 4.0  ~117 s/cell    ~6.8 h
    #   6 steps, cfg 4.0  ~175 s/cell   ~10.2 h
    #
    # CFG ABOVE 1.0 DOUBLES THE WORK PER STEP, because classifier-free
    # guidance runs a second, negative pass - that is not overhead, it IS the
    # negative prompt. At cfg <= 1.0 a negative prompt is inert.
    #
    # **BUT ON THE DIFFUSERS LANE `cfg` DOES NOTHING WITHOUT `guidance`**, and
    # the cfg rows in the table above were never reachable there. Guidance
    # needs a negative embedding to subtract with, and without one the
    # renderer clamps to 1.0 - silently, until 2026-11-04. Asking for cfg > 1
    # on this lane with `guidance` false is now a 422 rather than a clamp, so
    # the table's cfg rows apply to `comfyui-hq`, or to diffusers WITH
    # guidance on. Do not read them as diffusers defaults.
    steps: int | None = None
    cfg: float | None = None

    # REAL CLASSIFIER-FREE GUIDANCE ON THE DIFFUSERS LANE. Off by default, so
    # every existing job renders byte-identically.
    #
    # True means: the 4-step Lightning distillation is NOT loaded, `cfg` is
    # applied for real, and a negative embedding is encoded so there is
    # something for the guidance to subtract. Those three move together or not
    # at all - that is the whole reason this is one flag rather than three
    # fields a caller can combine into a no-op.
    #
    # The angles LoRA stays loaded at full strength: only Lightning comes off,
    # so camera control and the mirrored western azimuths are untouched.
    #
    # Expect it to be SLOW. Lightning is what bounds this box to 4 steps, and
    # without it a usable sheet needs ~12-20 steps, each of which runs twice
    # for the negative pass. Pair it with a RESIDENT quant (Q2_K): group
    # offload streams the whole transformer across PCIe once per step, and the
    # only reason Q6_K is bearable today is that 4 steps bound that cost.
    #
    # Ignored by `comfyui-hq`, which is unconditionally guided - that lane has
    # a real negative prompt and no distillation by definition. The atlas echo
    # reports what actually happened either way, so a caller never has to
    # trust this field to know what it got.
    guidance: bool = False

    # The negative prompt to subtract, when `guidance` is on. None means the
    # box's own (`engines.HQ_NEGATIVE`), which is reused rather than retyped so
    # the two lanes cannot drift into subtracting different things.
    #
    # Inert without `guidance`, and that combination is refused rather than
    # accepted-and-ignored.
    negative_prompt: str | None = None

    # WHICH BODY THE POSE TEXT DESCRIBES. Unset means humanoid, which is what
    # every existing job gets and is byte-identical to today.
    #
    # It exists because `action_prompts.json` is written in human anatomy -
    # "arms at sides", "fingers open", "weight centred on both feet" - and the
    # editor obeys it. A four-legged beast sent through the humanoid lists came
    # back as an upright bipedal beast-man, and QA PASSED it: every check is
    # reference-relative or a colour histogram, and a biped and a quadruped of
    # the same creature share a colour histogram.
    #
    # EXPLICIT, NOT DETECTED. Zero-shot CLIP classification of the concept was
    # built and measured on 2026-11-04: 64% accurate, and every miss was a prop
    # called HUMANOID with high confidence - a six-legged beetle at 0.996 -
    # while the two real quadrupeds scored 0.748 and 0.849. No confidence
    # threshold separates those, so detection was dropped rather than shipped
    # behind a number that does not work.
    #
    # It does NOT fix the directions. The turnaround is wrong for quadrupeds
    # for a different reason (the angles LoRA), in a different stage, and this
    # field does not touch it. See qwen_edit.AZIMUTHS.
    body_plan: str | None = None

    @field_validator("body_plan")
    @classmethod
    def _known_body_plan(cls, v):
        if v is not None and v not in action_lib.BODY_PLANS:
            raise ValueError(
                f"body_plan={v!r} is not one of {list(action_lib.BODY_PLANS)}. "
                f"Other bodies - six legs, serpents, slimes, winged - are "
                f"deliberately out of scope: there is no pose text for them "
                f"and drawing them from humanoid poses is the defect this "
                f"field exists to prevent.")
        return v

    # WHICH QUANT, BY NAME. Declared alongside steps/cfg because the three are
    # one decision: the measured timings above are all Q6_K, so a job asking
    # for 6 steps at CFG 4 against the box's default Q2_K would be an A/B
    # comparison of sampling at the wrong precision - the exact trap this
    # field exists to close.
    #
    # A NAME, never a path: `engines.QUANTS` is the fixed set of answers, and
    # "the model is a request field" is only safe while that set is closed.
    # None means the engine's configured default, which is what every existing
    # caller sends.
    quant: str | None = None

    # REFERENCE RESOLUTION, in px. The diffusers Qwen-Edit-Plus pipeline
    # VAE-encodes every reference at 1024x1024 whatever the output size, so at
    # 512 px output the reference is ~80% of the tokens per step. Measured
    # 2026-11-09 (sprite-speed-report/refsize-spike): 768 is cleaner than 1024
    # (warrior flagged 1/48 vs 14/48, no painted frames) and 1.29x faster in
    # production (23.5 vs 30.4 s/cell at 4 steps);
    # 512 flipped a profile's facing and lost props, so it is accepted only as
    # an explicit experiment. None means the box default (engines.REF_SIZE,
    # 768) - so a caller written before this field gets the faster default.
    # The diffusers lane only; comfyui-hq sizes its own references.
    ref_size: int | None = None

    @field_validator("ref_size")
    @classmethod
    def _known_ref_size(cls, v):
        if v is not None and v not in engines.REF_SIZES:
            raise ValueError(
                f"ref_size={v} is not one of "
                f"{', '.join(map(str, engines.REF_SIZES))}. 768 is the "
                f"measured default; 512 is faster but flipped facing and lost "
                f"props in the 2026-11-09 spike.")
        return v

    @field_validator("quant")
    @classmethod
    def _known_quant(cls, v):
        """Reject an unknown quant, and one the chosen engine cannot load."""
        if v is None:
            return v
        if v not in engines.QUANTS:
            raise ValueError(
                f"unknown quant {v!r}; valid quants are "
                f"{', '.join(sorted(engines.QUANTS))}")
        return v

    @field_validator("steps")
    @classmethod
    def _sane_steps(cls, v):
        """Bounded because the cost is linear and the caller pays it in hours.

        1-60: below 1 renders nothing, and 60 steps on a 210-cell sheet is
        over four days on this card. Refusing here beats discovering it from
        a progress bar.
        """
        if v is not None and not (1 <= v <= 60):
            raise ValueError(
                f"steps={v} is outside 1-60. On this box a 210-cell sheet "
                f"costs roughly {v} x 29 s/cell at cfg 1, so 60 steps is "
                f"already days of GPU.")
        return v

    @field_validator("cfg")
    @classmethod
    def _sane_cfg(cls, v):
        """1.0-15.0. Above 1.0 doubles the per-step cost."""
        if v is not None and not (1.0 <= v <= 15.0):
            raise ValueError(
                f"cfg={v} is outside 1.0-15.0. 1.0 disables classifier-free "
                f"guidance (and with it any negative prompt); above ~8 the "
                f"image usually burns.")
        return v

    @field_validator("engine")
    @classmethod
    def _known_engine(cls, v):
        """Reject an unknown engine at the edge, with the valid set named.

        Validation only - it says nothing about whether the engine can RUN
        right now. Availability is a runtime question (is ComfyUI up, are its
        weights on disk) and is answered where the job is accepted, so that a
        box with the field but no ComfyUI gives a different, truthful error
        from a typo.
        """
        if v not in ENGINES:
            raise ValueError(
                f"unknown engine {v!r}; valid engines are "
                f"{', '.join(sorted(ENGINES))}")
        return v

    def cells(self) -> int:
        """Cell count, which is what actually predicts runtime."""
        return len(self.actions) * len(self.directions) * self.frames

    def estimated_seconds(self) -> int:
        """Run time on the card, MEASURED - not counting the queue ahead,
        a model switch, or redraw rounds (quality_checks on adds 0 to +150%).

        Fit 2026-11-09 on Q2_K: 7.4 s/step + 0.8 s at the 1024 reference
        (30.4 s/cell at 4 steps, ~60 at 8, cutout included), scaled by the
        reference's share of the tokens (engines.REF_COST: 768 x0.73). Every
        requested direction renders a turnaround reference, but mirrored
        western ROWS are flips, so cells count rendered directions only.
        Calibrated on job 6262e6b5: 72 cells + 3 refs at 4 steps measured
        2549 s, this gives 2550 s. The old `cells * 33 + 360` said 2736.
        """
        try:
            from qwen_edit import MIRRORED_AZIMUTHS
        except Exception:  # noqa: BLE001 - an estimate must never fail a submit
            MIRRORED_AZIMUTHS = {"w": "e", "nw": "ne", "sw": "se"}
        rendered = {MIRRORED_AZIMUTHS.get(d, d) for d in self.directions}
        cells = len(self.actions) * len(rendered) * self.frames
        refs = len(self.directions)
        if self.engine == "comfyui-hq":
            # Measured on 2 jobs only: ~190 s/cell at 6 steps, Q6_K.
            per = 190.0 * (self.steps or engines.HQ_STEPS) / 6
            return int(270 + (cells + refs) * per)
        if self.engine == "wan-animate":
            # Measured 2026-12-12 on small jobs (elf, walk e+s): one 49-frame
            # 512 px clip per action x rendered direction at 4 steps takes
            # ~145 s on streamed Q4_K_S experts (8 more clips of a full sheet
            # measured 138-142 s), plus ~60 s to load both and ~20 s to
            # encode. The turnaround is the default lane's.
            clips = len(self.actions) * len(rendered)
            ref_per = 7.4 * 4 + 0.8
            return int(270 + 80 + clips * 145 + refs * ref_per)
        steps = self.steps or 4
        per = (7.4 * steps + 0.8) * engines.REF_COST[
            self.ref_size or engines.REF_SIZE]
        if self.guidance:
            per *= 2          # a second (negative) pass per step
        if self.quant and engines.QUANTS.get(self.quant, {}).get("needs_offload"):
            per *= 2.3        # group offload: 68.8 vs 30.1 s/cell measured
        if self.engine in ("anypose", "pose-skeleton"):
            # Second reference image: 22.6 -> ~34 s/cell measured
            # (scripts/probe-pose-skeleton.py). References are unaffected.
            return int(270 + cells * per * 1.5 + refs * per)
        return int(270 + (cells + refs) * per)


def _row_to_job(row) -> dict:
    """Shape one DB row into the response body.

    `sheet_url` is present only when the job is done, so a client can treat its
    presence as "ready" without parsing status strings.
    """
    out = {
        "job_id": str(row["id"]),
        "status": row["status"],
        "stage": row["stage"],
        "progress_pct": row["progress_pct"],
        "progress_msg": row["progress_msg"],
        "spec": row["spec"],
        "created_at": row["created_at"].isoformat() if row["created_at"] else None,
        "updated_at": row["updated_at"].isoformat() if row["updated_at"] else None,
        "finished_at": row["finished_at"].isoformat() if row["finished_at"] else None,
        "error": row["error"],
    }
    # Which renderer this job asked for, echoed at the top level so a caller
    # does not have to dig through `spec` to find it. The ATLAS carries the
    # authoritative block describing what actually drew the pixels - this one
    # says what was requested, which is the comparison a caller needs: a job
    # whose atlas says "diffusers" against a request that said "comfyui-hq"
    # is the failure the echo exists to expose.
    spec = row["spec"] or {}
    out["engine"] = spec.get("engine", DEFAULT_ENGINE)

    if row["status"] == "done" and row["sheet_path"]:
        out["sheet_url"] = f"/api/jobs/{row['id']}/sheet"
        out["atlas_url"] = f"/api/jobs/{row['id']}/atlas"
        # Read from the atlas on disk rather than recomputed: it is the record
        # of what ran, and a default read at response time would describe the
        # box's CURRENT configuration instead of the sheet in hand.
        try:
            ap = os.path.splitext(row["sheet_path"])[0] + ".json"
            if os.path.exists(ap):
                with open(ap) as f:
                    eng = json.load(f).get("engine")
                if eng:
                    out["engine_info"] = eng
        except Exception as e:  # noqa: BLE001 - never fail a status read
            logger.debug("could not read engine from the atlas of %s: %s",
                         row["id"], e)
    return out


@router.post("/api/jobs", status_code=202)
def create_job(spec: JobSpec, request: Request,
               authorization: str | None = Header(None)):
    """Enqueue a sheet build. Returns immediately with an id.

    202 rather than 200 on purpose: nothing has been produced yet, and the
    status code should say so rather than relying on the caller reading the
    body carefully.

    `request` is here only to attribute the row. Until 0017 this route recorded
    nothing at all, so a sheet submitted over the API reached the Activity tab
    only through `activity_v`'s unledgered-job arm, labelled "unattributed" -
    and the browser posts here too (`frontend/src/tabs/SheetGenerator.tsx`), so
    that one bucket held two askers and could distinguish neither.
    """
    principal = _require_auth(authorization, "generate")

    # Validate the spec against the pose library before spending any GPU time.
    #
    # These used to fail deep inside the worker, minutes in and after the
    # turnaround pass had already been paid for: an unknown action as a
    # SystemExit from stage_actions, and too many frames as
    # `KeyError: 'idle|s|4'` halfway through the denoise pass. Both are
    # answerable here, instantly, from the request alone.
    unknown = [a for a in spec.actions if a not in action_lib.ACTIONS]
    if unknown:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown action(s): {', '.join(unknown)}. "
                   f"Available: {', '.join(sorted(action_lib.ACTIONS))}")

    limit = action_lib.max_frames(spec.actions, spec.directions)
    if spec.frames > limit:
        raise HTTPException(
            status_code=400,
            detail=f"{spec.frames} frames requested, but the pose library "
                   f"defines only {limit} for {', '.join(spec.actions)}. "
                   f"A frame is a named pose, not an interpolation - asking "
                   f"for more cannot produce more motion. Use {limit} or "
                   f"fewer, or add poses to action_prompts.json.")

    # Can the requested engine actually run, here, now? Asked before the row
    # exists, because the alternative is a job that sits queued and then fails
    # hours later for a reason that was knowable at submit time.
    #
    # 422, not 400 and not 503: the request is well-formed and the engine name
    # is valid, but this box cannot serve it - and unlike `vram_busy`, waiting
    # will not help, so it carries no Retry-After. A caller that retries this
    # is burning requests on an answer that cannot change without an operator.
    # A quant the chosen engine cannot load is a 422 too, and for the same
    # reason: knowable now, and otherwise discovered hours in. fp8 has no
    # diffusers path at all - that lane loads GGUF through
    # GGUFQuantizationConfig and cannot take an fp8 safetensors.
    if spec.quant and not engines.quant_file(spec.quant, spec.engine):
        raise HTTPException(
            status_code=422,
            detail=f"engine {spec.engine!r} cannot load quant "
                   f"{spec.quant!r}. This job was NOT queued. "
                   f"{engines.QUANTS[spec.quant].get('measured', '')}",
            headers={"X-Error-Kind": "engine_unavailable"})

    # The reference-size patch lives in the diffusers pipeline; the HQ lane
    # builds its own references in ComfyUI, so the field would be echoed and
    # never applied - the same "accepted, not honoured" trap `cfg` was.
    if spec.ref_size and spec.engine == "comfyui-hq":
        raise HTTPException(
            status_code=422,
            detail="ref_size applies to the diffusers lane only; comfyui-hq "
                   "sizes its own references. This job was NOT queued.",
            headers={"X-Error-Kind": "unsupported_field"})

    if spec.engine != DEFAULT_ENGINE:
        why = engines.unavailable_reason(spec.engine)
        if why:
            raise HTTPException(
                status_code=422,
                detail=f"engine {spec.engine!r} is not available on this box: "
                       f"{why}. This job was NOT queued and no concept was "
                       f"consumed. It will not succeed on retry.",
                headers={"X-Error-Kind": "engine_unavailable"})

    validate_guidance(spec)
    validate_body_plan(spec)

    job_id = uuid.uuid4()
    with _db() as conn, conn.cursor() as cur:
        cur.execute(
            # `kind` was left NULL here while tiles and maps set theirs, so
            # every sheet relied on the view's COALESCE default. Setting it
            # means the column answers "what kind of job is this" on its own.
            "INSERT INTO jobs (id, status, kind, spec, progress_msg) "
            "VALUES (%s, 'queued', 'sheet', %s, %s)",
            (str(job_id), json.dumps(spec.model_dump()),
             f"queued, {spec.cells()} cells"),
        )

    # AFTER the insert so `job_id` never dangles, BEFORE `.delay()` so the row
    # exists for the whole time the work is queued - which is the window
    # someone watching the Activity tab is actually looking at. A `begin` that
    # fails returns None and the job falls back to the unledgered arm:
    # degraded, not broken, the same trade every other ledger write makes.
    # No `model`: a sheet build is not one model. The conveyor runs a concept
    # checkpoint, then the Qwen editor for the turnaround and the actions, so
    # any single value here would be a guess. The view leaves it NULL and the
    # model filter skips the row, which is the honest answer.
    generations.begin(
        kind="sheet", route="/api/jobs", prompt=spec.prompt,
        job_id=str(job_id),
        params={"actions": spec.actions, "directions": spec.directions,
                "frames": spec.frames, "cells": spec.cells(),
                "seed": spec.seed, "style_profile": spec.style_profile},
        caller=generations.describe_caller(principal, request))

    # Imported here, not at module scope: main.py imports this router in the
    # API process, which must not pull in the Celery/torch import chain.
    from tasks import build_sheet_job

    async_result = build_sheet_job.delay(str(job_id))
    with _db() as conn, conn.cursor() as cur:
        cur.execute("UPDATE jobs SET celery_task_id = %s WHERE id = %s",
                    (async_result.id, str(job_id)))

    logger.info("job %s queued: %d cells (%s x %s x %d frames)", job_id,
                spec.cells(), spec.actions, spec.directions, spec.frames)
    return {
        "job_id": str(job_id),
        "status": "queued",
        "cells": spec.cells(),
        # Measured, see JobSpec.estimated_seconds: card time only - no queue,
        # no model switch, no redraw rounds.
        "estimated_seconds": spec.estimated_seconds(),
        # The size this job WILL render at, resolved now so a caller that
        # omitted the field can see the default it got.
        "ref_size": (spec.ref_size or engines.REF_SIZE
                     if spec.engine != "comfyui-hq" else None),
        "poll": f"/api/jobs/{job_id}",
    }


@router.get("/api/jobs")
def list_jobs(ids: str | None = Query(None, description="comma-separated job ids"),
              since: str | None = Query(None, description="ISO timestamp"),
              status: str | None = Query(None),
              limit: int = Query(100, le=1000),
              authorization: str | None = Header(None)):
    """Poll many jobs at once.

    Three ways to ask, matching how a consumer actually polls:
      - `ids=`    the set it submitted and is tracking
      - `since=`  anything that changed since it last asked
      - `status=` everything currently queued/running/done
    """
    _require_auth(authorization)

    where, params = [], []
    if ids:
        wanted = [s.strip() for s in ids.split(",") if s.strip()]
        if not wanted:
            return {"jobs": []}
        try:
            wanted = [str(uuid.UUID(w)) for w in wanted]
        except ValueError as e:
            raise HTTPException(status_code=400, detail=f"bad job id: {e}")
        # ::uuid[] is required, not decorative. psycopg2 sends a Python list of
        # strings as text[], and Postgres has no uuid = text operator, so the
        # query fails with "operator does not exist: uuid = text" rather than
        # returning nothing.
        where.append("id = ANY(%s::uuid[])")
        params.append(wanted)
    if since:
        try:
            datetime.fromisoformat(since.replace("Z", "+00:00"))
        except ValueError:
            raise HTTPException(status_code=400,
                                detail="`since` must be an ISO timestamp")
        where.append("updated_at > %s")
        params.append(since)
    if status:
        where.append("status = %s")
        params.append(status)

    sql = "SELECT * FROM jobs"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY updated_at DESC LIMIT %s"
    params.append(limit)

    with _db() as conn, conn.cursor(
            cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()

    jobs = [_row_to_job(r) for r in rows]
    # `server_time` so a client can use it as the next `since` without trusting
    # its own clock to agree with the database's.
    return {"jobs": jobs, "count": len(jobs),
            "server_time": datetime.now(timezone.utc).isoformat()}


@router.get("/api/jobs/{job_id}")
def get_job(job_id: str, authorization: str | None = Header(None)):
    _require_auth(authorization)
    with _db() as conn, conn.cursor(
            cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("SELECT * FROM jobs WHERE id = %s", (job_id,))
        row = cur.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="no such job")
    return _row_to_job(row)


def _finished_file(job_id: str, column: str, media_type: str):
    with _db() as conn, conn.cursor(
            cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("SELECT status, %s AS path FROM jobs WHERE id = %%s"
                    % column, (job_id,))
        row = cur.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="no such job")
    if row["status"] != "done":
        # 409 rather than 404: the job exists, it is just not ready. A client
        # that cannot tell those apart will give up on a job that is still
        # running.
        raise HTTPException(status_code=409,
                            detail=f"job is {row['status']}, not done")
    if not row["path"] or not os.path.isfile(row["path"]):
        raise HTTPException(status_code=410,
                            detail="output no longer on disk")
    return FileResponse(row["path"], media_type=media_type)


class Turnaround3DSpec(BaseModel):
    """A static 8-direction turnaround built from an existing job's views."""
    source_job: str
    cell: str = "48x64"


GUIDANCE_ERROR_KIND = "invalid_guidance"

# THE RENDERER HALF DOES NOT EXIST YET, SO A WELL-FORMED REQUEST IS REFUSED.
#
# The fields, their validation and the echo contract are agreed and tested;
# what is missing is `denoise_cells` actually dropping Lightning and encoding a
# negative embedding. Accepting `guidance: true` before that exists would
# render the job UNGUIDED and report success - which is the exact failure this
# whole contract was written to remove, and the same shape as the `quant` field
# that selected a weight the placement code never honoured.
#
# Flip to True in the commit that lands the renderer, and delete the branch
# below with it. The test asserts both halves, so this cannot be forgotten in
# one place and remembered in the other.
GUIDANCE_IMPLEMENTED = False
GUIDANCE_PENDING_KIND = "guidance_not_implemented"


def validate_guidance(spec) -> None:
    """Refuse a guidance/cfg combination that would be accepted and ignored.

    A FUNCTION, NOT INLINE IN THE HANDLER, so the contract can be tested
    without queueing a real sheet. The refusal cases are safe over HTTP (they
    raise before the row is written), but the ACCEPTED case is not - asserting
    it through the endpoint would start hours of GPU work to prove a
    validator said yes.

    SCOPED TO THE DIFFUSERS LANE ON PURPOSE. `comfyui-hq` is unconditionally
    guided - real negative prompt, no distillation - so an HQ row sending
    `cfg: 4` with no `guidance` field is correct there and must not 422.
    This check exists for the lane where the silent clamp lived.

    Refusing rather than warning is the lesson from that clamp: a request for
    cfg 4 that rendered at 1.0 produced sheets indistinguishable from the
    unguided lane, and an A/B against them compared a difference that did not
    exist. Every message says the job was NOT queued, because a caller's
    retry logic needs to know no concept was consumed.
    """
    # Every lane except comfyui-hq renders through qwen_edit.denoise_cells
    # (the pose engines' cells, and wan-animate's turnaround), so the same
    # clamp and the same refusal apply to them.
    if spec.engine == "comfyui-hq":
        return
    if spec.guidance and (spec.cfg is None or spec.cfg <= 1.0):
        raise HTTPException(
            status_code=422,
            detail="guidance=true needs cfg > 1.0: classifier-free guidance "
                   "with a scale of 1.0 subtracts nothing, so this would "
                   "render exactly as the unguided lane while costing more. "
                   "This job was NOT queued and no concept was consumed. "
                   "Send cfg 2.5-4.0, or guidance=false.",
            headers={"X-Error-Kind": GUIDANCE_ERROR_KIND})
    if not spec.guidance and spec.cfg is not None and spec.cfg > 1.0:
        raise HTTPException(
            status_code=422,
            detail=f"cfg {spec.cfg} has no effect on the diffusers lane "
                   f"without guidance=true: there is no negative embedding to "
                   f"subtract with, so the renderer would clamp to 1.0 and "
                   f"the sheet would be identical to a cfg 1.0 job. This job "
                   f"was NOT queued and no concept was consumed. Send "
                   f"guidance=true, or drop cfg.",
            headers={"X-Error-Kind": GUIDANCE_ERROR_KIND})
    if spec.negative_prompt and not spec.guidance:
        raise HTTPException(
            status_code=422,
            detail="negative_prompt needs guidance=true: without "
                   "classifier-free guidance there is no negative pass to put "
                   "it in, so it would be encoded and ignored. This job was "
                   "NOT queued and no concept was consumed.",
            headers={"X-Error-Kind": GUIDANCE_ERROR_KIND})
    # Checked LAST, so a malformed request still gets the specific message
    # that tells the caller what to fix rather than a blanket "not yet".
    if spec.guidance and not GUIDANCE_IMPLEMENTED:
        raise HTTPException(
            status_code=422,
            detail="guidance is accepted by this API but the renderer half is "
                   "not built yet: Lightning is still loaded and no negative "
                   "embedding is encoded, so the sheet would come back "
                   "UNGUIDED while reporting success. Refusing instead. This "
                   "job was NOT queued and no concept was consumed.",
            headers={"X-Error-Kind": GUIDANCE_PENDING_KIND})


BODY_PLAN_ERROR_KIND = "unsupported_body_plan"


def validate_body_plan(spec) -> None:
    """Refuse an action this body has no pose text for, before anything runs.

    `cast` and `use` need hands. A quadruped asking for them would otherwise be
    drawn from humanoid poses and come back as an upright beast-man that passes
    every QA check - which is the defect `body_plan` exists to remove, so
    falling back would defeat the field entirely.

    Named at submit, so the caller keeps its concept and learns exactly which
    actions to drop rather than discovering it from a sheet hours later.
    """
    if not spec.body_plan or spec.body_plan == action_lib.HUMANOID:
        return
    bad = action_lib.unsupported(spec.actions, spec.body_plan)
    if bad:
        raise HTTPException(
            status_code=422,
            detail=f"body_plan {spec.body_plan!r} has no pose text for "
                   f"{bad}: those actions need hands, so they are refused "
                   f"rather than drawn from humanoid poses. This job was NOT "
                   f"queued and no concept was consumed. Remove them and "
                   f"resubmit.",
            headers={"X-Error-Kind": BODY_PLAN_ERROR_KIND})


MESH_QUEUE = "mesh3d"
MESH_PING_TIMEOUT_S = float(os.environ.get("MESH_PING_TIMEOUT_S", "2.0"))


def _mesh_worker_up() -> bool:
    """Is anything consuming the mesh3d queue right now?

    Asked over Celery's control channel, which is broadcast on the broker, so
    the API can see mesh-worker without importing mesh_tasks (it has TripoSR's
    dependencies and the API has no business carrying them).

    FAILS OPEN ON ANYTHING IT CANNOT PROVE. `active_queues()` returning None
    means no worker answered, which is the case this guard is for. But an
    EXCEPTION means the control channel itself is unreadable, and refusing
    every 3D job because Redis hiccuped would be worse than the bug being
    fixed - so that path allows the job through.

    KNOWN LIMITATION, stated rather than discovered later: mesh-worker runs
    `--pool=solo`, and a solo worker busy inside a stage may not answer a
    control ping within the timeout. That would read as "down" and refuse a job
    the box could actually have queued. The timeout is generous for a local
    broker and `MESH_PING_TIMEOUT_S` raises it; a false refusal is a 503 the
    caller retries, where the bug it replaces was a job that hung forever.
    """
    try:
        from tasks import celery_app
        replies = celery_app.control.inspect(
            timeout=MESH_PING_TIMEOUT_S).active_queues()
    except Exception as e:  # noqa: BLE001
        logger.warning("could not inspect the mesh3d queue (%s); allowing the "
                       "job through rather than refusing on a broker fault", e)
        return True
    if not replies:
        return False
    for queues in replies.values():
        if any(q.get("name") == MESH_QUEUE for q in (queues or [])):
            return True
    return False


@router.post("/api/turnaround3d", status_code=202)
def create_turnaround3d(spec: Turnaround3DSpec, request: Request,
                        authorization: str | None = Header(None)):
    """Enqueue a static 8-direction turnaround from a finished sheet job.

    WHAT THIS IS, AND WHAT IT IS NOT
    Static only. It produces one 48x64 cell per direction and no action
    frames: those need a rigged mesh, and the rigging gate failed 0 of 2 with
    a clean synthetic control (decisions/0016). Do not read this route as a
    revival of the 3D conveyor.

    What it gives that `POST /api/jobs` cannot is eight structurally correct
    directions. In the 2D lane a direction is a prompt, so the front quarters
    collapse onto the front view (|s-se| 12.8) and the west rows are flipped
    east rows with handedness swapped. Here a direction is a camera position,
    so neither failure can occur.

    IT DOES NOT TOUCH THE GPU. The work runs on the `mesh3d` queue in
    mesh-worker, so it proceeds in parallel with whatever sprite-worker is
    doing on the card rather than queueing behind it. That is also why it is
    absent from model_gateway.GATED - see mesh_tasks.py.

    202 and poll, like every other generation surface here - and that IS
    connectable to something2. This docstring used to say they "cannot poll";
    that was the superseded reading of their docs, corrected 2026-10-24: they
    queue the task, do not wait, and poll later. See
    specs/something2-provider/contract.md, which opens with the correction.
    A turnaround measures 2m42s, inside their 285s budget either way.
    """
    principal = _require_auth(authorization, "generate")

    # Answer from the request rather than failing three minutes in: the source
    # job's turnaround views are the whole input, and without them the first
    # stage dies on a missing dir_s.png after the row has been created.
    src = os.path.join(IMAGES_DIR, f"_job_{spec.source_job}")
    if not os.path.isdir(src):
        raise HTTPException(status_code=404,
                            detail=f"No such job directory: _job_"
                                   f"{spec.source_job}")
    missing = [v for v in ("dir_s.png", "dir_e.png", "dir_n.png")
               if not os.path.isfile(os.path.join(src, v))]
    if missing:
        raise HTTPException(
            status_code=409,
            detail=f"{spec.source_job} has no usable turnaround: missing "
                   f"{', '.join(missing)}. A turnaround3d is built from an "
                   f"existing job's views, so that job must have completed "
                   f"its turnaround stage.")

    # REFUSE RATHER THAN ACCEPT WORK NOTHING WILL DO.
    #
    # `send_task` to a queue with no consumer succeeds: Redis takes the
    # message, the row says `queued`, and the caller polls a job that will
    # never start. mesh-worker was profile-gated until 2026-11-04 and was found
    # `Exited (255) 3 days`, so this was the live behaviour, not a hypothetical.
    if not _mesh_worker_up():
        raise HTTPException(
            status_code=503,
            detail="No worker is consuming the mesh3d queue, so this job "
                   "would be accepted and never start. Bring mesh-worker up "
                   "(`make up`) and retry.",
            headers={"Retry-After": "30", "X-Error-Kind": "no_mesh_worker"})

    job_id = uuid.uuid4()
    with _db() as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO jobs (id, status, kind, spec, progress_msg) "
            "VALUES (%s, 'queued', 'turnaround3d', %s, %s)",
            (str(job_id), json.dumps(spec.model_dump()),
             f"queued, 8 directions from {spec.source_job[:8]}"),
        )

    # No `model`: TripoSR reconstructs and the colour comes from views the 2D
    # lane already produced, so no single checkpoint describes this row. The
    # view leaves it NULL and the model filter skips it, same as a sheet.
    generations.begin(
        kind="turnaround3d", route="/api/turnaround3d",
        prompt=f"turnaround3d from {spec.source_job}",
        job_id=str(job_id),
        params={"source_job": spec.source_job, "cell": spec.cell,
                "directions": 8, "static": True},
        caller=generations.describe_caller(principal, request))

    # send_task, not .delay(): this task is defined in mesh_worker, which the
    # API process does not import - it has TripoSR's dependencies and the API
    # has no business carrying them. The queue name is the contract.
    from tasks import celery_app
    celery_app.send_task("mesh3d.turnaround",
                         args=[str(job_id), spec.source_job, spec.cell],
                         queue="mesh3d")
    return {
        "job_id": str(job_id),
        "status": "queued",
        "cells": 8,
        # Measured end to end through this route, twice: 160s and 162s. Five
        # stages, and the TripoSR load is ~60s of it, so a warm second call is
        # faster - but a client should budget the cold figure.
        "estimated_seconds": 170,
        "poll": f"/api/jobs/{job_id}",
        "sheet_url": f"/api/jobs/{job_id}/sheet",
    }


@router.get("/api/jobs/{job_id}/sheet")
def get_sheet(job_id: str, authorization: str | None = Header(None)):
    _require_auth(authorization)
    return _finished_file(job_id, "sheet_path", "image/png")


@router.get("/api/jobs/{job_id}/atlas")
def get_atlas(job_id: str, authorization: str | None = Header(None)):
    _require_auth(authorization)
    return _finished_file(job_id, "atlas_path", "application/json")


class RedrawFrame(BaseModel):
    action: str
    direction: str
    frame: int


class RedrawSpec(BaseModel):
    """Which cells to re-render. Everything else on the sheet is left alone."""

    frames: list[RedrawFrame] = Field(default_factory=list)

    @field_validator("frames")
    @classmethod
    def _not_empty(cls, v):
        # An empty list is refused rather than treated as "all": a redraw is
        # GPU time, and "redraw nothing" and "redraw everything" are too far
        # apart to guess between.
        if not v:
            raise ValueError("name at least one frame to redraw")
        if len(v) > REDRAW_MAX_FRAMES:
            raise ValueError(
                f"{len(v)} frames is more than a redraw is for; the cap is "
                f"{REDRAW_MAX_FRAMES}. Past about a row and a half it is "
                f"cheaper to rebuild the sheet.")
        return v


def _work_dir(job_id: str) -> str:
    """The job's work directory, for the routes that read files from it.

    The id is parsed as a UUID first, and that is not decoration. Every other
    route puts `job_id` into a parameterised SQL query, where a strange value
    is simply not found; these are the first to put it into a FILESYSTEM
    PATH, and `_job_../../etc` normalises to `/etc`. A job id is a uuid4 in
    every code path that creates one, so parsing it costs nothing and closes
    the traversal.
    """
    try:
        return os.path.join(IMAGES_DIR, f"_job_{uuid.UUID(job_id)}")
    except (ValueError, AttributeError, TypeError):
        raise HTTPException(status_code=400, detail="bad job id")


@router.get("/api/jobs/{job_id}/frames")
def list_frames(job_id: str, authorization: str | None = Header(None)):
    """The per-frame PNGs that this sheet was assembled from.

    A sheet IS a folder of frames; the grid is the packaging. Exposed so a
    consumer can fetch one cell without slicing, and so an admin UI can show a
    frame beside its quality verdict and ask for that one to be redrawn.
    """
    _require_auth(authorization)
    root = os.path.join(_work_dir(job_id), "frames")
    if not os.path.isdir(root):
        raise HTTPException(
            status_code=404,
            detail="no per-frame output for this job; it was built before "
                   "frames were written, or its work directory is gone")
    rows = {}
    for row in sorted(os.listdir(root)):
        d = os.path.join(root, row)
        if not os.path.isdir(d):
            continue
        names = sorted((f for f in os.listdir(d) if f.endswith(".png")),
                       key=lambda f: int(os.path.splitext(f)[0] or 0))
        rows[row] = [f"/api/jobs/{job_id}/frames/{row}/{f}" for f in names]
    # `rows` keeps its exact shape - a list of URLs - because consumers index
    # it. The stages are advertised separately so they are discoverable
    # without changing what anyone already parses.
    return {"job_id": job_id, "rows": rows,
            "count": sum(len(v) for v in rows.values()),
            "stages": {
                "fitted": "the cell as it appears in the sheet (default)",
                "cut": "512px RGBA, after the cutout and BEFORE the fit",
                "raw": "512px RGB, straight off the denoise, backdrop intact",
            },
            "stage_query": f"/api/jobs/{job_id}/frames/<row>/<n>.png?stage=raw"}


# The three things a cell exists as on disk, smallest last.
#
# Only `fitted` was ever reachable, and that is the one image that cannot
# answer "why does this sprite look wrong": it is 48x64 or 96x128 and the
# damage is already done. Every diagnosis this repo has made about framing -
# close-ups, backdrop, the cell-size measurements in 0019 - was made by
# reading `cut_*.png` or `cell_*.png` off the work directory by hand, because
# the API does not serve them.
#
# `raw` still has the backdrop, which is the point: it is the only way to see
# what the model actually produced before BiRefNet decided what was figure.
STAGES = {
    "fitted": None,          # frames/<row>/<n>.png - the cell in the sheet
    "cut": "cut_%s_%s.png",  # 512 RGBA, after the cutout, BEFORE the fit
    "raw": "cell_%s_%s.png",  # 512 RGB, straight off the denoise
}


@router.get("/api/jobs/{job_id}/frames/{row}/{name}")
def get_frame(job_id: str, row: str, name: str,
              stage: str = "fitted",
              authorization: str | None = Header(None)):
    """One cell as its own PNG, at the stage asked for.

    `stage` defaults to `fitted`, so every existing caller gets exactly the
    bytes it got before. `cut` and `raw` are the 512px images the cell was
    made from - what the frame looked like before it was shrunk into a sprite.

    A MIRRORED row has no 512px image of its own: `w`/`nw`/`sw` are flips of
    `e`/`ne`/`se` (MIRROR_WEST), so a pre-fit stage is served from the source
    direction and the response says so in `X-Mirrored-From`. Returning a 404
    there would read as "the frame is missing" when it is "this row was never
    rendered".
    """
    _require_auth(authorization)
    # Both components are joined into a filesystem path, so they are checked
    # rather than trusted. `..` in either would otherwise read any file the
    # API process can see.
    for part in (row, name):
        if not part or "/" in part or "\\" in part or part.startswith("."):
            raise HTTPException(status_code=400, detail="bad frame path")
    if not name.endswith(".png"):
        raise HTTPException(status_code=400, detail="frames are .png")
    if stage not in STAGES:
        raise HTTPException(
            status_code=400,
            detail=f"unknown stage {stage!r}; use one of {sorted(STAGES)}")

    work = _work_dir(job_id)
    if stage == "fitted":
        path = os.path.join(work, "frames", row, name)
        if not os.path.isfile(path):
            raise HTTPException(status_code=404, detail="no such frame")
        return FileResponse(path, media_type="image/png")

    # `row` is "<action>_<direction>"; the 512px files are flat and carry the
    # frame index, so the name is rebuilt rather than reused.
    action, _, direction = row.rpartition("_")
    if not action:
        raise HTTPException(status_code=400, detail="bad row")
    index = os.path.splitext(name)[0]
    if not index.isdigit():
        raise HTTPException(status_code=400,
                            detail="frame name must be <n>.png for a pre-fit "
                                   "stage")

    mirrored_from = None
    src_dir = direction
    candidate = os.path.join(work, STAGES[stage] % (f"{action}_{src_dir}",
                                                   index))
    if not os.path.isfile(candidate):
        from qwen_edit import MIRRORED_AZIMUTHS
        alt = MIRRORED_AZIMUTHS.get(direction)
        if alt:
            src_dir = alt
            mirrored_from = f"{action}_{alt}"
            candidate = os.path.join(
                work, STAGES[stage] % (f"{action}_{src_dir}", index))
    if not os.path.isfile(candidate):
        raise HTTPException(
            status_code=404,
            detail=f"no {stage} image for {row}/{name}; a sheet built before "
                   f"the frame store, or a pruned work directory")
    headers = {"X-Mirrored-From": mirrored_from} if mirrored_from else None
    return FileResponse(candidate, media_type="image/png", headers=headers)


def _frame_labels(frames: list, show: int = 6) -> str:
    """`walk/se/2, attack/n/0 (+3 more)` - a redraw's title, not its record.

    Truncated because `REDRAW_MAX_FRAMES` is 64 and this ends up in a table
    cell. The full list is in the ledger row's `params`, which is what an
    audit should read.
    """
    labels = [f"{f.action}/{f.direction}/{f.frame}" for f in frames[:show]]
    rest = len(frames) - len(labels)
    return ", ".join(labels) + (f" (+{rest} more)" if rest > 0 else "")


@router.post("/api/jobs/{job_id}/redraw", status_code=202)
def redraw_frames(job_id: str, spec: RedrawSpec, request: Request,
                  authorization: str | None = Header(None)):
    """Re-render named frames of a finished sheet.

    Returns a NEW job id to poll with the usual GET /api/jobs/{id}, rather
    than inventing a second status shape. The parent's sheet and atlas URLs
    are unchanged and are rewritten in place when the redraw finishes, so a
    caller holding `/api/jobs/{parent}/sheet` keeps working.
    """
    principal = _require_auth(authorization, "generate")

    # Parsed before the query, so a malformed id is a 400 rather than a
    # psycopg2 DataError surfacing as a 500.
    work = _work_dir(job_id)

    with _db() as conn, conn.cursor(
            cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("SELECT status, spec FROM jobs WHERE id = %s", (job_id,))
        parent = cur.fetchone()
    if not parent:
        raise HTTPException(status_code=404, detail="no such job")
    if parent["status"] != "done":
        raise HTTPException(
            status_code=409,
            detail=f"job is {parent['status']}, not done; there is nothing "
                   f"to redraw yet")
    if not os.path.isdir(work):
        raise HTTPException(
            status_code=410,
            detail="this job's cells are no longer on disk, so a single "
                   "frame cannot be re-rendered; rebuild the sheet")

    pspec = parent["spec"] if isinstance(parent["spec"], dict) else {}
    if pspec.get("engine", DEFAULT_ENGINE) not in engines.CELL_REDRAWABLE:
        raise HTTPException(
            status_code=409,
            detail=f"engine {pspec.get('engine')!r} draws each row as one "
                   f"video clip, so single frames cannot be redrawn. Submit "
                   f"a new job with a different seed to re-render the row.",
            headers={"X-Error-Kind": "not_redrawable"})
    known = set(pspec.get("actions") or [])
    bad = [f"{f.action}/{f.direction}/{f.frame}" for f in spec.frames
           if (known and f.action not in known)
           or f.direction not in (pspec.get("directions") or [])
           or f.frame < 0]
    if bad:
        raise HTTPException(
            status_code=400,
            detail=f"not in this sheet: {', '.join(bad[:6])}. It has "
                   f"actions {sorted(known)} and directions "
                   f"{pspec.get('directions')}.")

    child = uuid.uuid4()
    cspec = {
        "parent_job": job_id,
        "frames": [f.model_dump() for f in spec.frames],
        "cell": pspec.get("cell", "48x64"),
        "colors": pspec.get("colors", 24),
        "kind": "redraw",
    }
    with _db() as conn, conn.cursor() as cur:
        cur.execute(
            # `kind` in the COLUMN, not only in the spec JSON. `activity_v`
            # reads the column, so while this was spec-only every redraw was
            # displayed as an ordinary sheet and a 2-frame repair looked like a
            # 336-cell build.
            "INSERT INTO jobs (id, status, kind, spec, progress_msg) "
            "VALUES (%s, 'queued', 'redraw', %s, %s)",
            (str(child), json.dumps(cspec),
             f"queued, redraw of {len(spec.frames)} frame(s)"),
        )

    # A redraw gets its OWN jobs row (the child above), so attributing it does
    # not touch the parent's row or its status. A `RedrawSpec` carries no
    # prompt, so the title is synthesized: the one question asked of a redraw
    # row is WHICH frames, and the view would otherwise title every one of
    # them "(no prompt)".
    generations.begin(
        kind="redraw", route="/api/jobs/{id}/redraw",
        prompt=f"redraw of {len(spec.frames)} frame(s) in "
               f"{job_id[:8]}: {_frame_labels(spec.frames)}",
        job_id=str(child),
        params={"parent_job": job_id,
                "frames": [f.model_dump() for f in spec.frames]},
        caller=generations.describe_caller(principal, request))

    from tasks import redraw_frames_job

    async_result = redraw_frames_job.delay(str(child))
    with _db() as conn, conn.cursor() as cur:
        cur.execute("UPDATE jobs SET celery_task_id = %s WHERE id = %s",
                    (async_result.id, str(child)))

    logger.info("redraw %s queued for job %s: %d frame(s)", child, job_id,
                len(spec.frames))
    return {
        "job_id": str(child),
        "parent_job": job_id,
        "status": "queued",
        "frames": len(spec.frames),
        # One encode pass and one denoise pass over the named frames, plus a
        # compose. The model loads dominate for a small redraw.
        "estimated_seconds": len(spec.frames) * 33 + 200,
        "poll": f"/api/jobs/{child}",
        "sheet_url": f"/api/jobs/{job_id}/sheet",
    }


def _task_is_live(task_id: str | None) -> bool:
    """Is this Celery task still capable of running? The signal something2
    asked for: `updated_at` advancing is a symptom, this is the state.

    PENDING counts as live - for Celery that means "queued or unknown", and a
    job waiting its turn must still be cancellable. Only the terminal states
    mean the task can no longer touch the card.
    """
    if not task_id:
        return False
    try:
        from tasks import celery_app
        return celery_app.AsyncResult(task_id).state not in (
            "SUCCESS", "FAILURE", "REVOKED")
    except Exception as e:
        logger.warning("could not read celery state for %s: %s", task_id, e)
        return False


@router.delete("/api/jobs/{job_id}")
def cancel_job(job_id: str, authorization: str | None = Header(None)):
    """Ask a job to stop.

    Cooperative, not immediate: a stage in the middle of a denoise finishes its
    current cell first. Already-terminal jobs are left alone rather than
    reported as an error - cancelling something that already finished is a
    race, not a mistake.
    """
    _require_auth(authorization, "generate")
    with _db() as conn, conn.cursor(
            cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("SELECT status, celery_task_id FROM jobs WHERE id = %s",
                    (job_id,))
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="no such job")

        # A TERMINAL row is only the end of the story if the task really has
        # stopped. It said "already finished; nothing to cancel" while the
        # stage was still drawing - the row was terminal because the FIRST
        # cancel wrote `cancelled` and `finished_at` up front, then the stage
        # ran to completion because the conveyor only looked between stages.
        # Measured on job 3061288d: cancelled 18:12, still at cell 176/205 at
        # 19:34, and a second DELETE refused to do anything about it.
        # So: terminal AND no live task -> nothing to do; otherwise re-issue.
        live = _task_is_live(row["celery_task_id"])
        if row["status"] in TERMINAL and not live:
            return {"job_id": job_id, "status": row["status"],
                    "note": "already finished; nothing to cancel"}
        cur.execute("UPDATE jobs SET status = %s, "
                    "progress_msg = 'cancelling by request', "
                    "finished_at = NULL WHERE id = %s", (CANCELLING, job_id))

    settled_queued = False
    if row["celery_task_id"]:
        from tasks import celery_app, set_cancel_flag
        # The flag stops a RUNNING task cooperatively, between cells.
        set_cancel_flag(row["celery_task_id"])
        # The revoke stops one that has not started yet - without it a queued
        # sheet was cancelled on the row and then ran anyway when its turn
        # came. NOT `terminate=True`: this worker is --pool=solo, so
        # terminating the running task signals the only worker process. The
        # flag is how a running task is stopped; this is for the queue.
        revoke_ok = True
        try:
            celery_app.control.revoke(row["celery_task_id"])
        except Exception as e:
            revoke_ok = False
            logger.warning("job %s: could not revoke %s: %s", job_id,
                           row["celery_task_id"], e)

        # A task that was only QUEUED runs no body once revoked, so nothing
        # would ever write the terminal 'cancelled' status - the row sat in
        # CANCELLING until the next worker restart's stranded-job reaper
        # caught it, hours or days later, as 'failed: stranded' rather than
        # 'cancelled'. Found 2026-11-06: two rows (885b7c98, 9530ff16) both
        # with started_at NULL, stuck since the previous day.
        #
        # Checked AFTER the revoke, not before: `live` above answers "is this
        # task still able to run" at the moment of the request, which is what
        # decides whether to act at all; this answers "did it, in fact, ever
        # start" once the revoke has had its effect, which is what decides
        # whether anything is ever coming to finish the row. PENDING or
        # REVOKED here means the task body never ran and now never will -
        # but only when the revoke call itself is known to have reached the
        # broker. A revoke that raised (broker unreachable) leaves the task
        # genuinely still queued despite reading PENDING here, and it WILL
        # run later; writing 'cancelled' in that case would be a lie the task
        # then falsifies by actually executing.
        post_state = None
        if revoke_ok:
            try:
                post_state = celery_app.AsyncResult(row["celery_task_id"]).state
            except Exception as e:
                logger.warning("job %s: could not read post-revoke state: %s",
                               job_id, e)
        if post_state in ("PENDING", "REVOKED"):
            with _db() as conn, conn.cursor() as cur:
                cur.execute(
                    "UPDATE jobs SET status = 'cancelled', "
                    "progress_msg = 'cancelled (was queued)', "
                    "finished_at = now() "
                    "WHERE id = %s AND status = %s",
                    (job_id, CANCELLING))
                settled_queued = bool(cur.rowcount)

    if settled_queued:
        return {"job_id": job_id, "status": "cancelled",
                "note": "was only queued; revoked before it ever started",
                "was_running": False}

    return {"job_id": job_id, "status": CANCELLING,
            "note": ("asked the task to stop; poll GET /api/jobs/{id} until "
                     "status is 'cancelled'"),
            "was_running": bool(live)}


def _sheet_engine() -> dict:
    """Which model the conveyor will run, for the UI to name it.

    The sheet tab has no model dropdown and should not get one - the editor is
    fixed by the task, not chosen per request (model_gateway.QWEN_EDIT, ADR
    0005). The cost of that was a tab that said nothing at all about what it
    was about to spend an hour of GPU time on: the only mention lived in an
    HTML comment, where no user has ever read it.

    Served rather than written into the page for the same reason the core
    roster is: every field here is an env override (QWEN_EDIT_GGUF_FILE,
    QWEN_LIGHTNING_STEPS and friends), so text hardcoded in the tab would be
    wrong on the first machine that sets one.

    `qwen_edit` is imported HERE, not at module scope, on purpose. This module
    is otherwise stdlib-only so the API process can consult the pose library
    without the torch import chain - and qwen_edit imports torch. That is
    already paid for in practice (main.py imports tasks.py, which imports torch
    and calls torch.cuda.is_available() at module scope in this same process),
    and a failure here degrades to "unknown" instead of taking the sheet tab
    down. If this module ever has to stay genuinely torch-free, move those
    constants to a dependency-free module and import them from both sides - do
    NOT copy their defaults here, which is the drift core_models.py exists to
    prevent.
    """
    try:
        import core_models
        import qwen_edit as qe
    except Exception as e:
        logger.warning("could not read the sheet engine config: %s", e)
        return {"fixed": True, "label": "Qwen-Image-Edit (GGUF)",
                "unreadable": "could not be read in this process"}

    # Repo-level, which is all core_models.is_cached can answer: a cached repo
    # whose snapshot lacks THIS quant still reports present. So the result is
    # reported as "missing" when non-empty and claims no readiness when it is
    # empty - a wrong green light is worse than none.
    repos = [qe.REPO, qe.CONFIG_REPO, qe.GGUF_REPO,
             qe.ANGLES_LORA, qe.LIGHTNING_LORA]
    return {
        # Fixed by the task, so there is nothing for the UI to offer.
        "fixed": True,
        "label": "Qwen-Image-Edit-2511 (GGUF)",
        "transformer": qe.GGUF_FILE,
        "transformer_repo": qe.GGUF_REPO,
        "encoder_repo": qe.REPO,
        "steps": qe.LIGHTNING_STEPS,
        "loras": [
            {"repo": qe.ANGLES_LORA, "weight": qe.ANGLES_WEIGHT,
             "role": "8 azimuths - the camera, and what pins framing"},
            {"repo": qe.LIGHTNING_LORA, "weight": qe.LIGHTNING_WEIGHT,
             "role": (f"step distillation - {qe.LIGHTNING_STEPS} steps "
                      f"at scale {qe.LIGHTNING_SCALE}")},
        ],
        "missing": [r for r in repos if not core_models.is_cached(r)],
        # Step 1 IS a choice, and a different model. Named so this tab cannot
        # be read as "the model the whole app uses".
        "concept_note": ("The concept image comes from the Entity tab, which "
                         "has its own model roster."),
    }


def _redraw_capabilities() -> dict:
    """What a redraw actually does, so a consumer need not assume.

    This exists because something2's admin UI was built against a stand-in
    box and captioned a redraw "f1, f2 redrawn in order - context: f0, f3".
    Neither half is true here: marked frames are rendered together in one
    batched pass, and neighbours do not condition anything. A UI that states
    otherwise is telling an operator something the box did not do, and the
    only way it could know is if the box says so.

    `frame_context` is read from the environment rather than from the
    conveyor, because the conveyor runs in the WORKER and this is the API
    process. The worker is the authority: if SHEET_FRAME_CONTEXT is set on
    one container and not the other, this reports the API's view and the
    worker's behaviour wins. Set it on both or neither.
    """
    on = os.environ.get("SHEET_FRAME_CONTEXT", "0").strip() != "0"
    return {
        "supported": True,
        "max_frames": REDRAW_MAX_FRAMES,
        # False: a redrawn cell is conditioned on its direction view and its
        # camera+pose prompt, on a fresh seed. Measured at +115% time and
        # +600 MB for one extra image, degrading superlinearly with the cells
        # in a pass, so it does not fit this card.
        "frame_context": on,
        # Every marked frame is embedded and denoised in ONE pass. Strict
        # ordering would need a re-encode per frame - an embedding belongs to
        # the (prompt, image) pair - and the text encoder and transformer
        # cannot be co-resident on 12 GB, so it would cost ~180 s of model
        # loading per frame.
        "ordering": "batched",
        # Marking w/nw/sw redraws its e/ne/se source, and BOTH rows change.
        "mirrored_rows_map_to_source": True,
        # A redraw needs the parent job's work directory. 410 once it is gone.
        "requires_parent_work_dir": True,
    }


@router.get("/api/action-catalog")
def action_catalog():
    """What the pose library can build, for the UI to constrain its inputs.

    Served rather than hardcoded in the template for the same reason the core
    model roster is: the frames input offered up to 8 while every action
    defined 4 poses, and the only feedback was a job that died mid-render.
    """
    cat = action_lib.catalog()
    return {
        # [{id, label, max_frames}], so the UI renders the checkboxes from the
        # library instead of hardcoding three of them in the template - which
        # is what kept the four newest actions invisible until this existed.
        "actions": cat["actions"],
        "directions": [
            {"id": d, "family": action_lib.family(d)}
            for d in ["s", "se", "e", "ne", "n", "nw", "w", "sw"]
        ],
        "max_frames": cat["max_frames"],
        "frames_by_action": {a["id"]: a["max_frames"] for a in cat["actions"]},
        # Empty directions is a valid request, not an error. Named here so the
        # UI can say what it will build rather than guessing.
        "default_direction": "s",
        # The DEFAULT lane's model, stated where a user can see it. Other
        # renderers are opt-in per job via `engine` (see "engines" below).
        "engine": _sheet_engine(),
        # Every renderer a job may name in `engine`, whether it can run on
        # this box now, and why not. The default stays "diffusers" whatever
        # this lists; a caller opts in by sending the name.
        "engines": engines.catalog(),
        "default_engine": DEFAULT_ENGINE,
        # What POST /api/jobs/{id}/redraw will and will not do.
        "redraw": _redraw_capabilities(),
    }


@router.get("/api/jobs-health")
def jobs_health():
    """Queue depth, so an operator can see a backlog without reading logs."""
    with _db() as conn, conn.cursor(
            cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("SELECT status, count(*) AS n FROM jobs GROUP BY status")
        counts = {r["status"]: r["n"] for r in cur.fetchall()}
    return JSONResponse({"counts": counts})
