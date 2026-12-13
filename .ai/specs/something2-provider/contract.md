# something2 provider registration

> **CORRECTED 2026-08-23. This document previously said something2 is
> synchronous-only and cannot poll**, citing their `docs/ai-providers.md` and
> their SOMET-334. That was read from published docs, with an explicit caveat
> that their actual calling code had never been reviewed — and the caveat was
> the accurate part. **The project owner states something2 queues the task, does
> not wait, and polls later** — either for one task or for every task it has
> sent. All it needs back immediately is a task number.
>
> That is now implemented as the **job API** below. The A1111 façade is kept for
> single-image txt2img, which genuinely fits in one request.

There are therefore TWO surfaces, for two different jobs:

| Surface | For | Shape |
|---|---|---|
| **Job API** (`/api/jobs`) | Character sheets | Async: submit, get an id, poll |
| A1111 façade (`/sdapi/v1/txt2img`) | One image | Synchronous, 240 s budget |

**Use the job API for anything with actions or directions.** A full character is
~2 hours of GPU time on this hardware (measured, ADR 0005); no HTTP timeout
makes that synchronous, which is why the façade cannot serve it whatever the
timeout is set to.

## A third surface: static 8-direction turnarounds

    POST /api/turnaround3d  -> 202 {"job_id", "status", "cells": 8,
                                    "estimated_seconds", "poll", "sheet_url"}

Then poll and fetch with the **same** routes as a sheet - `GET /api/jobs/{id}`,
`/sheet`, `/atlas`. It writes `sheet_path` and `atlas_path` on the jobs row, so
there is no separate read side to learn.

```json
{"source_job": "<a finished job id>", "cell": "48x64"}
```

**What it is for.** Eight structurally correct directions of a STATIC subject,
built by reconstructing a mesh from a finished job's turnaround and rendering
it from eight cameras. A direction here is a camera position, so the two
defects the 2D lane has cannot occur: the front quarters cannot collapse onto
the front view (`|s-se|` 12.8, still open) and the west rows are not flipped
east rows with the handedness swapped.

**What it is NOT.** No action frames. Those need a rigged mesh and that gate
failed 0 of 2 with a clean synthetic control - see `decisions/0016`. For
anything with actions, use the job API above.

**It does not use the GPU.** The work runs on its own `mesh3d` queue in
mesh-worker rather than in the solo sprite-worker, so a turnaround proceeds in
parallel with whatever is on the card instead of blocking it. ~170 s measured
end to end through this route (160 s and 162 s on two runs), of which ~60 s is
a cold TripoSR load.

**Two source requirements**, both answered up front rather than three minutes
in:
- the source job must have a turnaround (`dir_s`, `dir_e`, `dir_n`) -> 409
- its views must key cleanly. A vignette, disc or frame whose rim reaches the
  image border survives the corner flood fill and gets reconstructed as
  GEOMETRY - one job produced eight views of a medal with a wolf on it.
  Refused, with the measured reason.

**`cell` accepts a landscape cell and a wide subject wants one.** Measured: a
quadruped fills 64% of a 48x64 cell (96% of the width, 67% of the height)
against a humanoid's 89%; `"cell": "64x48"` takes it to 73%. The response does
not transpose it for you - cell size is part of what the consumer expects. See
also `decisions/0019` on cell size and recognisability.

## Concept generation and cancel - undocumented until now (SOMET-749, SOMET-698)

A step-1 "core" - the source image a sheet's `concept_image` later points at
- is generated separately, before any job exists. `POST /api/jobs` requires
`concept_image`; there is no "give me a prompt and a sheet" one-shot route.

    POST /api/generate_core     -> {prompt, llm_name}, returns a CELERY task id
    GET  /api/task-status/{id}  -> {task_id, status, result}
    DELETE /api/tasks/{id}      -> cancel by that same celery id (added 2026-11-06)

### `status` is SUCCESS even when generation failed - read `result`, not `status`

This was reported as a bug (SOMET-749, issue 3) and it is intentional
behaviour, now documented rather than changed: `generate_core_task` never lets
an exception escape to Celery. Every outcome - a model that would not load, a
GPU fault, an exhausted cutout retry, a cancel - is caught and returned as a
plain dict, so `/api/task-status` reports `SUCCESS` with that dict as
`result` in all of them. Only a result missing `url` means the attempt
failed; `status` alone cannot tell you.

Changing this to a Celery `FAILURE` was considered and rejected for now: the
UI queue panel, the a1111 façade, and the retry path all read these same
result dicts today, and switching the signal would need all three checked
first. Revisit if that audit happens.

`result` shapes, exhaustively - every one of them has `error`; only the first
has `url`:

| when | shape |
|---|---|
| success | `{"status": "success", "url": "/images/<file>.png", "duration_ms": N}` |
| generic failure (model would not load, generation raised, encoding subprocess failed) | `{"error": "<message>"}` - no `error_kind` |
| every cutout attempt kept its background (`ENTITY_CUTOUT_ATTEMPTS`, default 3, exhausted) | `{"error": "<message>", "error_kind": "cutout_failed"}` |
| the card had no free VRAM after waiting `QWEN_VRAM_WAIT_S` | `{"error": "<message>", "error_kind": "vram_busy", "retry_after_s": N}` - **worth a retry** after that many seconds |
| a CUDA context fault tripped the breaker | `{"error": "<message>", "error_kind": "gpu_faulted", "retry_after_s": N}` - **worth a retry** after that many seconds |
| cancelled (see below) | `{"error": "Cancelled by request", "error_kind": "cancelled"}` - **not** worth a retry on the same request; the caller asked for this |

`cutout_failed` is retried INTERNALLY on a fresh seed before this task ever
returns - it only reaches you after every attempt failed. A single bad draw
never surfaces as `cutout_failed`; if it does, rewording the prompt is more
likely to help than an identical retry.

### `DELETE /api/tasks/{task_id}` - best effort, added for SOMET-749

Cancel a concept by the celery id `POST /api/generate_core` returned. Scope
`generate`, same bearer as submit.

- **Always 200 once authenticated, never 404.** Celery cannot distinguish an
  unknown id from one that is queued and simply hasn't started, so there is
  no honest 404 to give. Read the body's `state`, not the status code.
- A **queued** task is revoked and never runs.
- A **running SDXL/diffusers** core stops within one denoise step.
- A **running GGUF (Qwen) core is NOT interrupted mid-denoise.** That request
  runs through a persistent warm child over stdin; stopping it mid-reply would
  mean killing ~17 GiB of warm model and charging the NEXT concept ~60-100 s
  of cold reload. It is flagged instead, so the retry loop (the
  `cutout_failed` table row above) stops at the next attempt boundary and the
  result is discarded - but whatever attempt is already on the card runs to
  completion first. If the cost of letting it finish turns out to exceed the
  reload cost in practice, bring measured numbers back rather than asking for
  the aggressive version by default.
- A celery id that belongs to a **sheet job** is recognised and delegated to
  `DELETE /api/jobs/{job_id}` (the two-phase `cancelling`/`cancelled` contract
  above) instead of being half-cancelled here.
- A **repeat** cancel is quiet and distinguishable: `state` reads `PENDING`
  the first time an unknown/queued id is cancelled, `REVOKED` on every call
  after.

## Job API

    POST   /api/jobs                 -> 202 {"job_id", "status":"queued",
                                             "cells", "estimated_seconds", "poll"}
    GET    /api/jobs/{id}            -> one job
    GET    /api/jobs?ids=a,b,c       -> a known set        (poll what you sent)
    GET    /api/jobs?since=<iso>     -> anything changed   (poll for updates)
    GET    /api/jobs?status=running  -> by state
    GET    /api/jobs/{id}/sheet      -> the PNG   (409 until done)
    GET    /api/jobs/{id}/atlas      -> the JSON  (409 until done)
    DELETE /api/jobs/{id}            -> cooperative cancel, 2-phase status

Submit body (every field optional except `concept_image`):

```json
{
  "concept_image": "meshtest_core.png",
  "actions": ["walk", "attack"],
  "directions": ["s", "se", "e", "ne", "n", "nw", "w", "sw"],
  "frames": 4,
  "cell": "48x64",
  "colors": 24,
  "seed": 0
}
```

### `engine` - choosing the renderer, incl. three experimental ones (2026-12-12)

Optional. **Omitting it is `"diffusers"`, unchanged forever** - no existing
integration moves lanes without asking. Discover the choices at runtime:

    GET /api/action-catalog  ->  "engines": [{name, label, summary,
                                  experimental, turnaround, available,
                                  unavailable_reason}],
                                 "default_engine": "diffusers"

| `engine` | action frames drawn by | notes |
|---|---|---|
| `diffusers` | Qwen-Image-Edit, pose described in text | the default |
| `comfyui-hq` | Qwen-Image-Edit via ComfyUI, higher precision | hours per sheet |
| `pose-skeleton` | Qwen-Image-Edit + a stick-figure **pose image** per frame | experimental, the better of the two pose engines; ~1.5x cost per cell. Actions with no authored skeleton for a view fall back to text **per cell** |
| `anypose` | `pose-skeleton` + the AnyPose LoRA | experimental; **measured worse on pixel art**: colours drift (identity median 0.099 vs 0.025, every frame flagged). Kept for comparison |
| `wan-animate` | Wan2.2 image-to-video clip per action x direction, sampled into frames | experimental; frames of a row come from ONE clip, so identity and size hold across the row |

All three experimental engines draw the 8 **direction views** on the default
lane, so `dir_*` references and mirrored west rows behave exactly as before.
The atlas `engine` block names what drew the cells (`name`, LoRAs, and for
the pose engines the `view_scale`).

- An engine whose weights are not on the box is **422 +
  `X-Error-Kind: engine_unavailable`**, not retryable. It never falls back.
- **`wan-animate` frames cannot be redrawn one at a time** (`POST
  /api/jobs/{id}/redraw` answers **409 + `X-Error-Kind: not_redrawable`**),
  and the automatic redraw rounds are skipped for it: re-rendering one frame
  of a clip would break the row. Re-roll a row with a new job and seed.
- `estimated_seconds`: `wan-animate` ~145 s per clip (one 49-frame clip per
  action x rendered direction); the pose engines are the measured diffusers
  formula x1.5 on cells.
- First measurements (one elf, 2026-12-12): `wan-animate` holds identity
  and size across a row far better than either Qwen lane. 49-frame clips
  and stronger wording raised walk leg motion 3.4 -> 12.9 per frame on the
  front view and 14.8 -> 19.1 on the side, 0 frames flagged. Wording
  matters: "arms swinging wide" made the front view spread its arms like
  wings. Only `walk` is tuned; the other actions' wording is a first draft.
  `pose-skeleton` moves more but drifts in size and can lose identity on
  back views.
- Full 8-action `wan-animate` sheet (elf, 2026-12-13, 40 clips, ~2h20m):
  `death` is the strongest row (falls and holds the lying pose). attack /
  cast / damage / use strike in the first half of their clip, so frames are
  sampled from the clip's ACTIVE window, not evenly - evenly put half of
  each row on the standing pose. `cast` painted floating rings/sparks off
  the body while its motion text said "casting a spell"; reworded to body
  motion only (hand back to the hip, open palm pushed forward at shoulder
  height, lowered) on 2026-12-14. Same elf and seed: frames with detached
  pieces 10/30 -> 0/30 (up to 24 blobs per frame -> 1), `identity`
  fails 13 -> 9, and by eye no rings or sparks on any view. `identity`
  flags ~40% of frames, mostly mid-action and lying poses judged against
  the standing reference; read the picture, not the count.
  A sheet's saved clips can be re-sampled without rendering
  (`build-sheet.py wan-resample`).
- Why they exist: `scripts/probe-pose-skeleton.py` docstring and
  `src/sprite_generator/pose_engines.py`.

### `ref_size` - the reference resolution, default 768 (2026-11-09)

Optional, `512 | 768 | 1024`, diffusers lane only (422 with
`X-Error-Kind: unsupported_field` on `comfyui-hq`). **Omitting it gives the
box default, 768** - so a caller written before the field exists gets the
faster rendering too. The 202 response echoes the size the job WILL use as
`ref_size`, and the finished atlas records the size the cells WERE drawn at as
**`engine.ref_size`**.

Why: diffusers' Qwen-Edit-Plus pipeline VAE-encoded every reference at
1024x1024 regardless of output size. 768 was cleaner on 288 spike cells
(warrior + wolf, 2 seeds) and, measured on the production path after the
deploy, **23.5 s/cell at 4 steps and 46.5 at 8** (1024: 30.4 / ~60), i.e.
1.29x faster. 512 is faster still but flipped a
profile's facing and lost props, so it is an explicit experiment only.
Details: `sprite-speed-report-2026-11-09/refsize-spike/REPORT.md` on the box.

- A **redraw** renders at the size its sheet was built with: the effective
  value is recorded in the work directory at encode, and a sheet built
  before the field existed stays at 1024.
- `estimated_seconds` is measured now (card time only - no queue, no model
  switch, no redraw rounds): `270 + (rendered cells + references) x
  (7.4 x steps + 0.8) x {1024: 1.0, 768: 0.77, 512: 0.58}`. Mirrored western
  rows are not rendered, so they add a reference, not cells.

### Cancel is two-phase, and `cancelling` is a NEW status (2026-11-03)

`DELETE /api/jobs/{id}` answers `{"status": "cancelling", "was_running":
bool}`. The job reads `cancelling` until the task has actually left the
conveyor, then `cancelled`. **Do not treat `cancelling` as terminal** - the
card is still busy, and that distinction is the whole point of the change.

Before this, DELETE wrote `cancelled` and `finished_at` immediately while the
stage ran to completion: the conveyor only looked for a cancel BETWEEN stages
and `actions-denoise` measures up to 1 h 43 m. Job 3061288d was cancelled at
18:12 UTC and was still drawing `cell 176/205` at 19:34, with the next job
queued behind it for ~75 minutes, and a second DELETE answered "already
finished; nothing to cancel". Now:

- a running stage stops **within one cell** (checked where the progress bar is
  already parsed, so it works in every stage);
- a second DELETE on a job that is still drawing **re-issues** the stop
  instead of claiming it finished; it only answers "already finished" when the
  Celery task is genuinely terminal;
- a queued job is also revoked, so it cannot start later (not
  `terminate=True`: the worker is `--pool=solo`, so terminating the running
  task would signal the only worker process);
- `progress_msg` reads `cancelling at cell N/M`, then `cancelled during
  <stage>`.

### `/api/vfx` - animated effect sprites (2026-11-09)

    POST /api/vfx  -> 202 {"job_id", "status":"queued", "kind", "cell",
                           "strip", "estimated_seconds", "poll"}
    then the SAME  GET /api/jobs/{id}, /api/jobs/{id}/sheet, /api/jobs/{id}/atlas

Body: `prompt` (the SUBJECT only - "fire bolt", "shadow veil"; the box adds
the framing), `kind` (`projectile | burst | aura | beam | shell | slash`),
`frames` (1-64,
default 8), `size` (cell side px, default 64; a beam cell is `size*4 x
size`), `loop` (default true except burst; `burst` + `loop: true` is 422),
`blend` (`additive` default | `alpha`), `colors` (4-64, default 16), `seed`,
optional `name`.

- **One horizontal strip of equal cells.** 422 if it would exceed 8192 x
  2048; the PNG is brought under 600 KB by spending fewer colours (never by
  resizing) and the job FAILS, naming the cap, if it cannot be.
- **Projectiles and beams point RIGHT (+x)**, enforced in code (alpha
  principal axis, denser/brighter end to the right) because the model does
  not reliably obey "pointing right". `atlas.orientation: "right"`.
- **Keying:** `additive` renders on black and takes alpha from luminance -
  fire, ice, lightning, arcane. `alpha` renders on WHITE and takes alpha from
  the distance to white - for DARK effects (void, shade, dread, curse), which
  a luminance key would make vanish. Colour is un-premultiplied either way.
  No BiRefNet: it snaps alpha to 0/255 and would delete the glow.
- **Animation is procedural and deterministic in `seed`:** aura = rotate +
  6% pulse + alpha flicker; projectile = brightness flicker + tail shimmer;
  beam = per-column vertical jitter + flicker; burst = ease-out expand from
  0.25 to ~1.15, fade over the last 40%, noise dissolve to empty. Loops are
  periodic in `frames`, so the strip wraps without a seam.
- **Atlas:** `{kind, frames, fps_hint, loop, blend, pivot{x,y}, cell{w,h},
  strip{columns,rows}, orientation, colors, palette, png_bytes, engine{name,
  model, steps, seed, keyframe_prompt}, timing_s{keyframe, cpu, total}}`.
  `pivot` is the centre for aura and burst, the TAIL (left end, y 0.5) for
  projectile and beam.
- Keyframe model: the fast Qwen-Image lane (`VFX_MODEL` overrides), gated
  like any job - it queues behind sheets and behind a GPU hold.

#### `shell` and `slash` (2026-11-14)

- **`shell`** - a buff drawn AROUND a standing character (Shield Wall, Ice
  Armor, Barkskin). Cell is **`round(size*2/3)` wide x `size` high** (size
  128 -> 85x128), pivot the centre `{0.5, 0.5}`, `orientation: null`. Always
  loops: `loop: false` is 422. **No geometry moves** - the outline is fixed
  to the character across every frame; the animation is a pulse, a bright
  band rising through it and a faint flicker. The keyframe is stretched to
  fill the 2:3 cell, at most 1.35x out of its own aspect.
  - **The middle is see-through by construction, not by request.** The raw
    keyframe's mean alpha inside half its radius is measured: above 0.50 it
    is refused as solid (the model painted a figure or a filled blob) and
    the seed is re-rolled once, as for a non-flat background. Whatever
    passes is then thinned by a soft elliptical mask to 15% of its alpha in
    the middle (full strength from 95% of the radius out). The measured raw
    value is returned as `atlas.centre_alpha_raw`.
- **`slash`** - a one-shot melee swing. Square cell, `orientation: "right"`
  (the arc bulges toward +x; the game rotates it to the aim), pivot the LEFT
  end at y 0.5 - the swinging body, like a projectile's tail. Never loops:
  `loop: true` is 422. One swing top to bottom: the arc is revealed past a
  bright leading edge over the first half, then erased from where it started;
  the last frame is empty. `frames: 1` returns the whole arc. `fps_hint` 16.
- Neither kind rotates the picture in-plane. (`aura` still does - it is a
  top-down ring.)

### `death` - a one-shot action, and `"play": "once"` (2026-11-09)

`/api/action-catalog` lists `death` with `"one_shot": true`, `max_frames: 6`
and `"body_plans": ["humanoid", "quadruped"]` (every action now carries
`body_plans`). It is drawn like any action, with three differences:

- **The last frame is always the held pose.** A loop asked for fewer frames
  than its list is cut short; a one-shot is SPREAD from first to last, so
  `frames: 4` gives poses 0, 2, 3, 5 - struck, knees buckling, toppling,
  lying - and `frames: 1` gives the lying pose alone. Six poses, so it does
  not cap a 6-frame sheet.
- **The atlas row says `"play": "once"`** - exactly that key and value, on
  every death row including mirrored ones. Play it once and hold the last
  frame. Looping rows omit the key.
- **QA:** from frame 1 on, `facing` and `close_up` are exempt (a lying body
  has no head-over-hips lean and no standing area to compare); `border` stays
  enforced - a held frame cut at the cell edge is the defect.

The final pose is a compact heap on its side, not a body stretched flat: the
sheet-wide fit is the minimum over all cells, so the widest cell would shrink
every row.

### Where `mirrored_from` lives, and the one format trap

A mirrored row (`w`, `nw`, `sw`) declares itself in three places, all written
on every sheet:

- **`atlas.rows[i].mirrored_from`** - the field to read. Value is a bare
  DIRECTION: `"e"`, `"ne"`, `"se"`. The same row also carries
  **`handedness: "swapped"`**. Non-mirrored rows simply omit both keys.
- **`atlas.quality[]`** entries carry the same `mirrored_from` per FRAME, with
  the same bare-direction value.
- **`atlas.mirrored`** is a top-level convenience map,
  `{"nw": "ne", "w": "e", "sw": "se"}`.

**The trap:** `GET /api/jobs/{id}/frames/{row}/{n}.png` sends an
`X-Mirrored-From` header whose value is `action_direction` (`"idle_e"`), NOT
the bare direction the atlas uses. Same field name, two formats. Parse them
separately, or prefer the atlas.

**The better "is the task really dead" signal is `status`, not `updated_at`.**
`updated_at` advancing means a stage is still writing progress, which is a
symptom; `cancelled` with `finished_at` set is the box confirming the task has
exited. `GET /api/jobs/{id}` keeps updating `updated_at` and `progress_msg`
throughout, as before.

Three details worth knowing on the consumer side:

- **`sheet_url` appears only when the job is done.** Treat its presence as
  "ready" rather than string-matching on `status`.
- **Asking for the sheet early returns 409, not 404.** The job exists, it is
  just not finished. A client that conflates those will abandon live jobs.
- **List responses carry `server_time`.** Use it as the next `since` rather than
  the client's own clock.

Verify the whole contract with `scripts/verify-jobs-api.py --submit`.

## A1111 façade (single images only)

Source of truth for this half remains something2's `docs/ai-providers.md`.

## Values to enter in the admin

| Field | Value |
|---|---|
| Base URL | `http://<windows-lan-ip>:8001/sdapi/v1/txt2img` |
| Models path | `/sdapi/v1/sd-models` |
| Models pointer | `$[*].model_name` |
| Image pointer | `images[0]` |
| Auth header | `Authorization` *(only if `SPRITE_API_TOKEN` is set)* |
| Auth token | `Bearer <SPRITE_API_TOKEN>` |

Use the **Windows** LAN address, not the WSL address. WSL2 is NAT'd; the
Windows host forwards these ports only after `scripts/lan-expose.ps1` has been
run elevated. See the README's "Home-network exposure".

## Request template

```json
{
  "prompt": "{{prompt}}",
  "negative_prompt": "",
  "steps": 4,
  "cfg_scale": 0,
  "width": "{{width}}",
  "height": "{{height}}",
  "seed": "{{seed}}",
  "frames": "{{frames}}",
  "override_settings": { "sd_model_checkpoint": "{{model}}" }
}
```

Notes on why this differs from something2's documented example:

- **`steps: 4`, `cfg_scale: 0`** — their example uses A1111's conventional
  `steps: 20, cfg_scale: 7`. Those are wrong for distilled checkpoints like
  SDXL-Turbo, which expect 1-4 steps at zero guidance and produce over-guided
  output otherwise. The façade clamps this defensively for any model whose name
  contains `turbo`/`schnell`/`lightning`, but setting it correctly here is
  clearer. For a non-distilled checkpoint, 20/7 is right.
- **`frames`** is not an A1111 field. It is accepted so a sheet request does not
  422; when `frames > 1` the canvas is widened to `width * frames` and returned
  as one horizontal grid, which something2 then slices itself.
- Quoted numbers (`"{{width}}"`) are intentional — that is how something2
  substitutes. The façade coerces strings, and falls back to per-field defaults
  when a placeholder arrives unsubstituted as `""`.

## Sprite sheet settings

something2 slices grids itself and requires the image to divide **evenly** into
the declared grid, or the job fails. For a 4-frame strip from a single action:

| Setting | Value |
|---|---|
| Sprite sheet | `flat` |
| Columns | `4` |
| Rows | `1` |

With `frames=4` and `width=128`, this service returns a 512x128 PNG.

## Verifying before touching the admin

```bash
# 1. Model discovery — must be a bare JSON array with model_name on each entry.
curl -s http://<host>:8001/sdapi/v1/sd-models | head -c 400

# 2. A generation round-trip. Blocks until done; returns base64 at images[0].
curl -s -X POST http://<host>:8001/sdapi/v1/txt2img \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"green zombie, pixel art","width":"512","height":"512","seed":"-1",
       "override_settings":{"sd_model_checkpoint":"stabilityai/sdxl-turbo"}}' \
  | python3 -c "import sys,json,base64; d=json.load(sys.stdin); \
      open('out.png','wb').write(base64.b64decode(d['images'][0])); \
      print('wrote out.png', d['info'])"
```

Run these from another LAN machine, not just localhost — that is what actually
exercises the portproxy.

## Timeouts

something2's `AI_PROVIDER_GENERATE_TIMEOUT_MS` defaults to 5 minutes and it does
**not** support submit/poll queues (their SOMET-334), so this service blocks
until the image is ready. `A1111_GENERATE_TIMEOUT_S` (default **285**, raised
from 240 on 2026-09-28) is set below their limit deliberately, so a slow job
surfaces as our 504 with a message rather than their opaque timeout. If jobs
legitimately need longer, raise both.

**Default model changed 2026-09-28 (decisions/0012 2b).** A request that
names no `sd_model_checkpoint` now gets `KNOWN_MODELS[0]` =
`gguf:qwen-image-2512-Q2_K+lightning8` (Qwen-Image-2512, 8-step Lightning),
not an SDXL checkpoint. Measured over HTTP with a real key that day: 1024x1024
cutout, no model named -> `200` in **101 s cold**, `info.model` names it. What
the caller should know:
- **Square only.** Non-square or multi-frame requests get `400` before
  queueing; name an SDXL model for those. It renders at 512 and is scaled
  NEAREST to the requested size.
- **The negative prompt is inert** (step-distilled, true CFG 1). The bench
  still measured 0/12 contact sheets against SDXL + nerijs's 2/12.
- **~100-130 s cold, faster warm**, against the 285 s budget: room for one
  cutout retry, not three.
- It is its own model string to the model gateway, so a request for an SDXL
  model after a Qwen one is a model switch.

**Refusals before anything is queued:**
- `503` + `Retry-After` when a long job (a Qwen-Image core, or a sheet / map /
  training job) holds the one worker - `tasks.worker_busy_reason()`. Measured:
  0.09 s, `retry-after: 229`. Queueing behind it could only time out late.
- `503` + `Retry-After` from the model gateway when another model holds the
  card (see `.ai/specs/model-gateway/`).

**A refusal AFTER queueing, and it used to be a 500** (`error_kind:
vram_busy`, fixed 2026-11-02, SOMET-684):
- The Qwen path refuses when the card has less than `QWEN_MIN_FREE_MB`
  (10,000 MiB) free. That is now `503` + `Retry-After: 60`, never `500`: the
  card is occupied, not broken, and something2 read `500` as "the box
  crashed".
- **It waits first.** `QWEN_VRAM_WAIT_S` (30 s) of polling before it gives up,
  because the commonest holder is the box's OWN previous image: the persistent
  Qwen child replies and only THEN moves the transformer and VAE back to host
  RAM, so a caller that sends the next request at once is measured
  mid-transfer. Every one of the eight refusals on 2026-11-02 landed 1.2-3.4 s
  after a SUCCESS, reading 9.0-9.1 GiB free against the 9.8 GiB wanted, on a
  card that reads 10.98 GiB free when quiet. Nothing else held it, so the
  2-4 minutes per art batch bought nothing.
- **There was never a second process to route around.** `generate_raw_task` is
  the only txt2img route, the worker is `--pool=solo`, and there is exactly
  one persistent child. A request is never served by a process that would load
  a second copy of the model.
- The message now NAMES the holder from the worker's own bookkeeping
  (`tasks._card_holder`). It used to blame "llm-server's chat model, which
  unloads after 2 idle minutes" unconditionally - a line written for the
  retired `llm_engine` lane, and wrong in exactly the case that fires most.

## Troubleshooting, mapped to their error text

| Their error | Cause here |
|---|---|
| `no image found at response_image_pointer` | Image pointer is not `images[0]` |
| `models_pointer selected objects rather than names` | Pointer must be `$[*].model_name`, not `$[*]` |
| `sheet is NxM px, which does not divide evenly` | `frames` and their columns/rows disagree |
| `refusing to call …: scheme file: is not allowed` | Base URL missing `http://` |
| Connection refused / timeout from another machine | `scripts/lan-expose.ps1` not run, or WSL IP changed since it was |
| 401 | `SPRITE_API_TOKEN` set here but the admin's auth header is missing or malformed |

## Verified against their code (2026-08-25)

Everything above this section was written from something2's published
`docs/ai-providers.md`. Their **calling code has now been read**, at
`Mortehay/something2@main`, and reported back by the Claude session working in
that checkout. Facts below are from the implementation, not the doc.

### The auth token is sent VERBATIM - nothing prepends "Bearer"

`authHeaders(provider)` in both `services/remoteImageProvider.js` and
`services/providerDiscovery.js` is literally
`{ [provider.auth_header_name]: provider.auth_token }`, applied only when both
are non-empty. So the "Auth token" table row above is correct as written: the
admin types the **whole** value including the word `Bearer`. If this service
ever moves to a bare-key header, the admin types a bare key.

### base_url and auth_token are NOT in something2's .env

They are **columns on the `ai_providers` table** - `base_url`,
`auth_header_name`, `auth_token`, plus `model`, `models_path`,
`models_pointer`, `response_image_pointer`, `request_template`, `sheet_*` -
written through their admin Settings UI. `auth_token` is stored in plaintext and
is redacted on every read by `services/aiProviders.js`.

Only these remote-provider *tunables* are env, and all have defaults:
`AI_PROVIDER_GENERATE_TIMEOUT_MS`, `AI_PROVIDER_DISCOVERY_TIMEOUT_MS`,
`AI_PROVIDER_MAX_IMAGE_BYTES`, `AI_PROVIDER_MAX_DISCOVERY_BYTES`,
`AI_PROVIDER_JOB_TTL_MS`, `AI_PROVIDER_MAX_JOBS`.

**There is a second, separate integration path that IS env-configured:**
`SPRITE_GEN_URL`, `SPRITE_GEN_TIMEOUT_MS`, `SPRITE_GEN_SHARED_SECRET`, reached
via `spriteGen.postGenerate` as the fallback when no remote provider resolves.
Which of the two paths this service should occupy is **an open decision** - the
remote-provider path is what this whole spec describes, but the shared-secret
path is the one that matches "put the token in something2's .env".

### Real timeouts and retries

| | Measured |
|---|---|
| Generate | `AbortSignal.timeout(GENERATE_TIMEOUT_MS())` - **5 min default**, not the 240 s assumed above. **Negotiable:** read at call time from `AI_PROVIDER_GENERATE_TIMEOUT_MS` on their backend container, so a longer budget is a config change on their side - not a code change and not a lost job. Tell them the number you need. |
| Discovery / reachability | separate **10 s** budget |
| Retries | **none, anywhere** - one attempt, no backoff |
| Image body cap | 32 MB, streamed and abandoned mid-stream if exceeded |
| Discovery body cap | 2 MB |
| Redirects | max 3 hops, each re-validated, **auth header dropped on a cross-origin hop** |

A non-2xx becomes job error `provider answered <status>`; a transport failure
becomes `could not reach <redacted url>: <msg>`.

### Tiles already have a route on their side

`index.js:2683 startGenerationJob()` is shared by `POST /api/sprite-jobs`,
`/api/entity-jobs` and **`/api/tile-jobs`** (index.js:2897). It resolves
local-vs-remote through `services/generationTarget.js resolveGenerationTarget()`
(precedence: request body -> per-type pin `ai_provider_mode`/`ai_provider_id` ->
active provider -> local sprite-gen), then calls
`remoteImageProvider.startGeneration`. A `sprite_sets` row is inserted either
way; remote rows carry `backend = remote:<provider name>`.

So something2 can already *ask* for a tile. What it cannot do is wait on a
`202` + poll: **SOMET-334 is still unsupported** - no submit/poll path exists,
only the header comment at `remoteImageProvider.js:11` and
`docs/ai-providers.md:268` ("Sync services only"). One POST, one response.

Precision on that claim: what was verified is **the code**, not the Plane
ticket. No submit/poll/fetch path exists on their calling side. The ticket's own
status was never queried - if it matters to phase 2, check `SOMET` directly
rather than trusting "still unsupported" here.

`POST /api/tiles` here is `202` + poll, so **the tile path is not connectable
today**. Closing it means a synchronous tile route on the facade - a cache
reader over the background job - which is its own design decision.

**Maps inherit this exact wall**, and harder - a map build is minutes to hours,
not one tile. [decisions/0007](../../decisions/0007-maps-paint-then-quantize.md)
takes the cache-reader route for both rather than waiting on SOMET-334, and
[specs/maps/contract.md](../maps/contract.md) is the wire format. The useful
point for this document: tiles and maps are **one blocker, not two**, so
whichever is closed first should close the other.

### Multi-frame works now (their SOMET-346)

`frames > 1` expects **one image containing a grid**, cut by
`services/spriteSheet.js manifestForSheet()` using the provider columns
`sheet_layout` (`flat`|`directional`), `sheet_columns`, `sheet_rows`,
`sheet_directions`. The grid must divide the PNG evenly or the job errors before
anything is stored; the result is `atlas.png` + `atlas.json` rather than
`static.png`.

Their own code comment claiming `frames > 1` "fails loudly" against a remote
provider is **stale** - the published doc's "Animated sprites" section is the
correct one.

### Their "job" is not our job

`remoteImageProvider.startGeneration()` creates an **in-memory** job with an
`rmt_` prefix and returns immediately; `runGeneration()` does the POST on a
floating promise and writes status into a registry. That is a bookkeeping handle
around one blocking HTTP call - not a queue. See the "Task" section in
`../../domain.md`.
