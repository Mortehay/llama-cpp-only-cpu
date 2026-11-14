"""POST /api/vfx - queue an animated effect sprite (projectile, burst, aura,
beam, shell, slash).

Same shape as tiles.py: a row in `jobs` with kind 'vfx', polled through the
SAME GET /api/jobs/{id}, /sheet and /atlas a sheet uses. The work is
`tasks.build_vfx_job`, a GATED task under the keyframe model's own label, so
it queues behind a sheet (and behind a gpu_claim hold) instead of sharing the
card. How the strip is made: vfx.py.
"""

from __future__ import annotations

import json
import logging
import os
import uuid

import psycopg2
from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

import auth
import generations
import vfx

logger = logging.getLogger(__name__)
router = APIRouter()

DB_URL = os.environ.get("DB_URL")

# The keyframe model: the fast Qwen-Image lane, served by the warm persistent
# child (~54 s warm, ~110 s cold). SDXL is not the default - the owner rejected
# it for creatures - and was not measured better for effects.
DEFAULT_VFX_MODEL = os.environ.get("VFX_MODEL",
                                   "gguf:qwen-image-2512-Q2_K+lightning8")

# Measured on the proof effects 2026-11-09 (see the contract): keyframe on the
# warm child plus a few seconds of CPU. Cold adds the child start.
EST_WARM_S = 60
EST_COLD_S = 130


class VfxSpec(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=300,
                        description="the SUBJECT only: 'fire', 'ice shard', "
                                    "'shadow veil' - the box adds the framing")
    kind: str = Field(..., description="projectile | burst | aura | beam | "
                                       "shell | slash")
    frames: int = Field(8, ge=1, le=vfx.MAX_FRAMES)
    size: int = Field(64, ge=16, le=512,
                      description="cell side in px; a beam cell is size*4 x "
                                  "size, a shell cell is round(size*2/3) wide "
                                  "x size high")
    loop: bool | None = Field(None, description="default: true except burst "
                                                "and slash (one-shot, loop=true "
                                                "is 422); a shell always loops "
                                                "(loop=false is 422)")
    blend: str = Field("additive", description="additive (light effects, "
                                               "keyed on black) | alpha (dark "
                                               "effects, keyed on white)")
    colors: int = Field(16, ge=4, le=64)
    seed: int = 0
    name: str | None = Field(None, max_length=120)
    llm_name: str | None = None

    @field_validator("kind")
    @classmethod
    def _kind(cls, v):
        if v not in vfx.KINDS:
            raise ValueError(f"kind must be one of {', '.join(vfx.KINDS)}")
        return v

    @field_validator("blend")
    @classmethod
    def _blend(cls, v):
        if v not in vfx.BLENDS:
            raise ValueError(f"blend must be one of {', '.join(vfx.BLENDS)}")
        return v


def validate(spec: VfxSpec) -> tuple[int, int]:
    """422s that are knowable before queueing. Returns the cell size."""
    cw, ch = vfx.cell_size(spec.kind, spec.size)
    if spec.frames * cw > vfx.MAX_W or ch > vfx.MAX_H:
        raise HTTPException(
            status_code=422,
            detail=f"strip would be {spec.frames * cw}x{ch}; the limit is "
                   f"{vfx.MAX_W}x{vfx.MAX_H}. Fewer frames or a smaller size.")
    if spec.kind == "burst" and spec.loop:
        raise HTTPException(
            status_code=422,
            detail="a burst is one-shot (it expands and fades to nothing); "
                   "loop=true cannot be honoured. Use an aura for a loop.")
    if spec.kind == "slash" and spec.loop:
        raise HTTPException(
            status_code=422,
            detail="a slash is one-shot (one swing, ending empty); loop=true "
                   "cannot be honoured.")
    if spec.kind in vfx.ALWAYS_LOOPS and spec.loop is False:
        raise HTTPException(
            status_code=422,
            detail="a shell is a held loop around a standing character; "
                   "loop=false cannot be honoured.")
    return cw, ch


@router.post("/api/vfx", status_code=202)
def create_vfx(spec: VfxSpec, request: Request,
               authorization: str | None = Header(None)):
    """Queue an effect strip. Poll GET /api/jobs/{job_id}; fetch /sheet and
    /atlas when done."""
    principal = auth.require(authorization, "generate")
    cw, ch = validate(spec)
    llm_name = spec.llm_name or DEFAULT_VFX_MODEL
    keyframe_prompt = vfx.keyframe_prompt(spec.kind, spec.prompt, spec.blend)

    job_id = str(uuid.uuid4())
    payload = {**spec.model_dump(), "llm_name": llm_name, "kind": "vfx",
               "vfx_kind": spec.kind, "cell_w": cw, "cell_h": ch,
               "keyframe_prompt": keyframe_prompt}
    with psycopg2.connect(DB_URL) as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO jobs (id, kind, status, spec, progress_msg) "
            "VALUES (%s, 'vfx', 'queued', %s, %s)",
            (job_id, json.dumps(payload),
             f"queued, {spec.kind} x {spec.frames} frames"))

    # Ledgered like a sheet, so Activity names the caller; the trigger from
    # migration 023 closes the row when the job ends.
    generations.begin(
        kind="vfx", route="/api/vfx", name=spec.name, prompt=spec.prompt,
        model=llm_name, seed=spec.seed, job_id=job_id,
        params={"vfx_kind": spec.kind, "frames": spec.frames,
                "size": spec.size, "blend": spec.blend},
        caller=generations.describe_caller(principal, request))

    from tasks import build_vfx_job
    async_result = build_vfx_job.delay(job_id)
    with psycopg2.connect(DB_URL) as conn, conn.cursor() as cur:
        cur.execute("UPDATE jobs SET celery_task_id = %s WHERE id = %s",
                    (async_result.id, job_id))

    logger.info("vfx %s queued: %s %r x%d", job_id, spec.kind, spec.prompt,
                spec.frames)
    return {
        "job_id": job_id,
        "status": "queued",
        "kind": spec.kind,
        "cell": {"w": cw, "h": ch},
        "strip": {"w": spec.frames * cw, "h": ch},
        # Card time only: excludes the queue ahead and a model switch.
        "estimated_seconds": EST_WARM_S,
        "estimated_seconds_cold": EST_COLD_S,
        "poll": f"/api/jobs/{job_id}",
    }
