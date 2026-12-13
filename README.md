# Sprite Generator

A local, GPU-accelerated pixel-art **sprite sheet generator**, exposed as a REST
API for the home network and as a browser tool for iterating on prompts.

> **Repo name is historical.** This began as a CPU-only `llama.cpp` cluster.
> The live component is now `src/sprite_generator/`; the `llm-server`,
> `collector`, and `orchestrator` services are legacy from that original
> purpose. The previous README is kept at `README.md.bak`.

## The conveyor

Current direction is [ADR 0005](.ai/decisions/0005-back-to-2d-modern-editors.md),
which reversed the 3D pivot. **The 3D route (`src/mesh_worker/`,
`src/rig_worker/`) is retired** — it failed its own gate, rigging 1 of 5
generated meshes. Its Docker images were deleted; the code stays in git.

```
concept        key          angles           poses            pixelate        pack
------------   ----------   --------------   --------------   -------------   ------------
Z-Image-Turbo  chroma-key   Qwen-Edit-2511   Qwen-Edit-2511   palette-lock    grid PNG
6B, 8 steps    + RMBG-2.0   +Angles LoRA     +AnyPose LoRA    + NN downscale  + atlas JSON
(or SDXL)      fallback     8 azimuths       N frames/action  + alpha thresh  + RGBA
```

Everything after `concept` **edits one image** rather than sampling a new one.
That is what keeps ~150 cells looking like the same character, and it is the
property the 3D detour was chasing.

| Target | Does | Needs a GPU |
|---|---|---|
| `make fetch-qwen` | Pull the editor stack (~16.5 GB, two publishers) | no |
| `make turnaround core=images/core_X.png` | One concept → 8 directions | yes |
| `make pixelate src=<png> grid=4x2 cell=48x48` | Real pixel art: palette lock, hard alpha | no |
| `make check-sprite src=<png> grid=4x2` | Assert it *is* transparent palette-locked pixel art | no |
| `make smoke-sheet` | Composition + pixelation under test, no model | no |

### Generating a sheet

Two ways in, for two different situations.

**From the command line**, five stages, resumable:

```bash
./scripts/build-sheet.sh images/core.png images/out.png s,e,n,w walk 4
```

**Over HTTP**, for something2 or anything else that wants to queue and walk
away. Submit returns a job id immediately; poll for the rest:

```bash
python scripts/submit-job.py core.png --actions walk,attack --frames 4
python scripts/await-job.py <job_id>
```

```
POST   /api/jobs             -> 202 {job_id, cells, estimated_seconds, poll}
GET    /api/jobs/{id}        -> one job
GET    /api/jobs?ids=a,b,c   -> the set you sent
GET    /api/jobs?since=<iso> -> anything that changed
GET    /api/jobs/{id}/sheet  -> the PNG   (409 until done, not 404)
DELETE /api/jobs/{id}        -> cancel
GET    /api/action-catalog   -> which actions exist and their frame ceilings
```

`POST /api/jobs` answers **400** for a spec the pose library cannot build,
rather than accepting it and failing mid-render:

* an unknown action name — the old behaviour was a `SystemExit` from
  `stage_actions`, minutes in;
* more frames than the action defines poses for. A frame **is** a named pose,
  not an interpolation, so asking for six of an action with four cannot produce
  more motion. This used to encode keys 0..3, look up 0..5, and die with
  `KeyError: 'idle|s|4'` after the turnaround pass had already been paid for.

`directions: []` means the **front row only**. Omitting the field is different
and still gives the full eight-way turnaround, so an existing consumer sees no
change. Ticking nothing in the UI costs one row, not eight.

### Adding or changing an action

Everything an action *is* lives in
[`src/sprite_generator/action_prompts.json`](src/sprite_generator/action_prompts.json) —
its prompt, its per-view-family frame poses, and the overrides each pipeline
reads. **No code change and no rebuild:** the file is re-read when its mtime
changes, so an edit applies to the next sheet, and malformed JSON keeps the
last good version loaded rather than taking the service down.

Its `_readme` block carries the authoring rules. The one that gets violated is:

> A frame pose must change the **silhouette** as seen from **that camera**.
> Motion along the view axis does not exist in the output.

Ask a front camera for a forward punch and the model does not fail loudly — it
draws the nearest thing it can see, measured as a literal T-pose in six of eight
directions. Profile cameras get strides and thrusts; front and back get knee
lifts and overhead swings.

Shipped: `walk`, `attack`, `idle`, `damage`, `use`, `cast`, `sway`. The last is
written for subjects with no skeleton — a tree, a banner — and is the reason
its poses name the whole silhouette rather than limbs.

`scripts/validate-actions.py` asserts the tables agree with each other. It runs
no model and needs no GPU.

Full contract in [.ai/specs/something2-provider/contract.md](.ai/specs/something2-provider/contract.md);
verify it with `scripts/verify-jobs-api.py --submit`.

**Before a long run**, two things that are not optional on this machine:

| | why |
|---|---|
| `wsl --shutdown` first | The text encoder needs a **1.02 GiB contiguous** allocation and WSL's GPU manager cannot always provide it once fragmented — it fails with gigabytes nominally free |
| stop `llm_engine` | llama.cpp holds the same 12 GB card, and `stats_collector` polling it can trigger a model load mid-run. `build-sheet.sh` does this for you |

Budget roughly **33 s per cell** plus ~90 s per model load. A full character
(8 directions x 3 actions x 4 frames = 96 cells) is about an hour.

### The two stages that were missing entirely

`pixelate.py` and `sheet.py` are new, and their absence is most of why earlier
output did not look like the reference sheets. Measured on the same sheet:

| | before | after |
|---|---|---|
| colours | 99,092 | 24 |
| partial-alpha (halo) pixels | 2,080 | 0 |
| cell size | 256 px | 48 px |

**Always run `make check-sprite` before believing a sheet.** A viewer
composites RGBA over white, so a sheet with no alpha at all looks identical to a
correctly keyed one.

## Requirements

- **NVIDIA GPU** with a reasonably current driver (developed against a
  RTX 3060 12 GB, driver 610.88 / CUDA 13.3).
- **WSL2 with Docker Engine installed inside the distro.** Docker Desktop is
  *not* used — see `.ai/decisions/0001-gpu-pivot-and-engine-choice.md`.
- **NVIDIA Container Toolkit** installed in the same distro.

> **Run every `make` target from inside WSL**, not from Windows PowerShell or
> Git Bash. The Docker daemon lives in the distro.

**This stack is GPU-only, and now says so.** The CUDA overlay used to be applied
only when `which nvidia-smi` succeeded and was silently dropped otherwise, so a
failed check did not stop anything — it ran everything on CPU, came up healthy,
and was ~50x slower with nothing in any log explaining why. The check fails for
reasons unrelated to the card being absent (a WSL restart before the driver shim
is mounted, a different PATH under `sudo`).

`make up` and `make build` now refuse to start without `nvidia-smi`, and
`sprite-worker` raises on import if `COMPUTE_DEVICE=cuda` but CUDA is
unavailable, rather than reporting itself ready and quietly doing the job
wrong. `COMPUTE_DEVICE=cpu` survives in exactly one place — the API process,
which imports torch but never runs inference and must not hold VRAM.


---

## First run

```bash
# 1. Create compose/develop/.env (or copy it yourself from .env.example)
make env

# 2. Fill in HF_TOKEN. Exactly ONE declared repo is gated today —
#    stabilityai/stable-audio-open-1.0, the ambience model — and you must
#    accept its terms on huggingface.co with the same account. Skip the token
#    only if you also skip the optional audio tier.
#    Also set the storage paths — see "Storage" below. Model weights and the
#    Postgres data dir MUST be on WSL ext4; generated images stay in the repo.
$EDITOR compose/develop/.env

# 3. Confirm the GPU is visible *from inside a container*. Host nvidia-smi
#    passing proves nothing about container access.
make gpu-check

# 4. Build the GPU image on its own first. This pulls the torch wheel
#    (~2.4 GB) and takes 15-25 minutes on a cold cache — do it before wiring
#    in the rest so a slow download is not tangled up with model fetching.
docker compose -f compose/develop/docker-compose.yml \
               -f compose/develop/docker-compose.cuda.yml \
               --env-file compose/develop/.env build sprite-worker

# 5. Fetch the model weights. NOTHING ELSE DOES THIS — not `make up`, not
#    `make build`. Look before you leap; the required tier is tens of GB.
make provision dry=1
make provision

# 6. Build the rest and start.
make build

# 7. Mint API keys. Auth enforcement is ON, so until you do this every
#    route answers 401 — including plain <img src="/api/jobs/.../sheet">.
make api-key       # the scripts' key, written to .env as SPRITE_API_KEY
make browser-key   # an admin key for the web UI, printed once
```

`make browser-key` prints a token: paste it into **Settings & API → This
browser's token → Save** and reload. It is also the fix whenever the UI shows
**"Invalid or revoked token"** — the UI's own *Generate* button needs a working
admin token, so it cannot recover a revoked one. `SPRITE_API_TOKEN` in `.env`
is a legacy shared secret and is **not** what the UI wants; leave it empty.

Then open **http://localhost:8001**.

> **If the UI offers fewer models than you expect, that is working as
> intended.** `core_models` hides any checkpoint that is not on disk, because
> under `HF_HUB_OFFLINE=1` a missing one can never be recovered by retrying.
> Run `make models` to see what is declared versus present.

| Service | URL | Purpose |
|---|---|---|
| `sprite_generator` | http://localhost:8001 | Sprite API + browser tool |
| `sprite_worker` | *(internal)* | Celery worker — **owns the GPU** |
| `stats_db` | `localhost:5432` | Postgres: sprite history, settings |
| `redis_broker` | `localhost:6379` | Celery broker |
| `model_downloader` | *(internal)* | Holds `/models`. Two jobs: what `make provision` runs in, and the background download lane — `scripts/provision-daemon.py` is the single consumer of queued `POST /api/models/download` requests. Not idle |

**Legacy, from the CPU-LLM-cluster era this repo is named after.** They still
build and still start, and none of them is on the sprite path. Do not reach for
them when something is wrong with generation:

| Service | URL | Was |
|---|---|---|
| `model_orchestrator` | http://localhost:7860 | Download/delete GGUF models |
| `stats_collector` | http://localhost:8002 | LLM stats proxy |
| `open_webui` | http://localhost:3000 | Chat UI |
| `grafana` | http://localhost:3001 | Metrics |
| `llm_engine` | *(internal)* | llama.cpp router. Retired 2026-10-01 to the `legacy-llm` profile; the brain replaced it (`.ai/decisions/0013`). This is the only consumer `models.txt` has left |


---

## Deploying to another machine

> **Not yet verified on a clean box.** Written 2026-10-13 from the code and
> from a full inventory of the machine it was developed on. Every claim about
> what the code requires was checked; the walkthrough end to end on fresh
> hardware has not been run. Treat a surprise here as a doc bug and fix it.

**What travels and what does not.** The repo carries no weights. A new machine
needs 56.4 GB for the required tier, or 103 GB for every optional feature, and the manifest at
`compose/develop/downloader/models.toml` is the authority on which.

| | Comes from | Note |
|---|---|---|
| Code, compose, Makefile | git | |
| ACE-Step venv, `llama-server` | `Dockerfile.cuda` | Built, not downloaded |
| Model weights | `make provision` | Declared in `models.toml` |
| Trained LoRAs (`/models/loras`) | **nothing** | Trained locally. Copy by hand or retrain — see below |
| Postgres history | **nothing** | A fresh deploy starts empty. That is fine |
| API keys | `make api-key`, `make browser-key` | Enforcement is on; mint one per machine (keys are hashed, so they cannot be copied) |

### The sequence

1. Everything under **First run** above, in order.
2. `make provision dry=1` first, always. It reports real sizes from the Hub,
   names any gated repo, and downloads nothing.
3. `make provision` for the required tier, or `tier=all` for every optional
   feature. Safe to interrupt and re-run — anything present is skipped.
4. `make models` to confirm what landed.
5. `make test-models-manifest` to confirm nothing the code wants is undeclared.

### Tiers, and what skipping costs

`required` is the default lane: both brains, the default Qwen-Image GGUF and
its Lightning LoRA, the NF4 companions, SDXL + the pixel-art LoRA, BiRefNet,
the SD1.5 checkpoint and both openpose ControlNets.

`optional` is per feature, and each entry's `skipping` field in the manifest
says exactly what breaks. The large ones: the Edit stack (~9 GB) is the
8-direction turnaround; Stable Audio Open (~15 GB) is ambience; ACE-Step
(~15 GB) is music; the Q3_K_M quant (~10 GB) is the slow high-quality core.

### Things that will bite

- **Check free space on the Windows side first.** `df` inside WSL reports the
  VHDX's nominal size, not real free space. Use `Get-PSDrive C`.
- **Weights must be on WSL ext4**, never `/mnt/c` or `/mnt/d`. Measured on 9p:
  44 MB/s against 3.9 GB/s, and a pipeline load of 62 s against 10 s.
- **One gated repo.** `stabilityai/stable-audio-open-1.0` needs its terms
  accepted with the same account as `HF_TOKEN`, or it 401s. The provisioner
  names it up front and keeps going if it fails.
- **Two files are saved under a different name than the Hub publishes**
  (the VL-8B brain, and the Q3_K_M image quant). The manifest's `as` field
  handles it. Fetching those by hand with `hf download` leaves a file that
  exists and that nothing finds.
- **One model cannot be reproduced exactly.** The `Qwen-Image-2512-Q3_K_M`
  on the source machine is a third-party 9.69 GB build whose publisher was
  never recorded; the manifest substitutes unsloth's 9.93 GB build and says
  so. `.ai/decisions/0012`'s timings for it may not transfer — re-measure.
- **The trained LoRAs cannot be downloaded.** Copy `$MODELS_DIR/loras/`
  (4 files plus their `.json` siblings, ~744 MB) if you want them. Nothing
  breaks without them — the roster just offers fewer entries. Note that
  `.ai/decisions/0009` found both character adapters failed, so they may not
  be worth the bytes.
- **A different GPU does not need a different manifest.** Everything declared
  runs on a larger card; the quant choices are conservative for 12 GB, not
  incompatible. Tune with `BRAIN_35B_CPU_MOE`, `BRAIN_35B_MIN_FREE_MB` and
  `QWEN_EDIT_GGUF_FILE` rather than by editing `models.toml`.

## Starting the stack (after every reboot)

Nothing here survives a reboot on its own. Run these in order — steps 1 and 4
are the two that get forgotten, and both fail in ways that do not look like
their cause.

```powershell
# --- Windows PowerShell -------------------------------------------------

# 1. Keep the distro alive. Do this FIRST. Without it WSL2 tears the distro
#    down as soon as no wsl.exe client is attached, and every container dies
#    with a clean exit code and nothing wrong in its logs.
powershell -ExecutionPolicy Bypass -File .\scripts\wsl-keepalive.ps1
```

```bash
# --- inside WSL (Ubuntu) ------------------------------------------------

# 2. Start Docker if it is not already running. With systemd enabled in WSL
#    (`systemd=true` in /etc/wsl.conf) docker.service is enabled and comes up
#    with the distro, so this is usually a no-op - check before assuming it
#    is your problem.
service docker status >/dev/null || sudo service docker start

# 3. Bring the stack up. `make up` waits for db, redis and the sprite
#    services to report healthy, then applies migrations.
cd "$(find /mnt/c/Users -maxdepth 5 -type d -name llama-cpp-only-cpu -print -quit 2>/dev/null)"
make up

# 5. Load a checkpoint into VRAM before anything calls the API. A cold model
#    takes minutes to fetch and load, which blows past every client timeout -
#    including something2's 5 minute cap, which cannot poll.
make warm
```

```powershell
# --- back in an ELEVATED Windows PowerShell -----------------------------

# 4. Re-publish the ports. REQUIRED after every reboot: WSL2 gets a new IP
#    each boot, the portproxy entries persist pointing at the OLD one, and
#    they fail silently - LAN clients just hang. See "Home-network exposure".
powershell -ExecutionPolicy Bypass -File .\scripts\lan-expose.ps1
```

Then check it actually works, rather than assuming:

```bash
make smoke                                    # GPU in use, models listed, txt2img round-trip
./scripts/verify-something2-contract.sh <lan-ip>   # what something2 will see
```

### If WSL will not start at all

```
WSL2 is unable to start since virtualization is not enabled on this machine.
Error code: Wsl/Service/CreateInstance/CreateVm/HCS/HCS_E_HYPERV_NOT_INSTALLED
```

Virtualization is off at the firmware level. Confirm from Windows:

```powershell
(Get-CimInstance Win32_ComputerSystem).HypervisorPresent          # expect True
(Get-CimInstance Win32_Processor).VirtualizationFirmwareEnabled   # expect True
```

Enable **Intel VT-x** (or AMD **SVM**) in BIOS/UEFI, then **fully power off and
on** — a warm restart does not always re-read the setting. If it is already on
in firmware, the Windows components are missing; from an elevated prompt:

```powershell
wsl.exe --install --no-distribution     # re-enables Virtual Machine Platform + WSL
```

Reboot again afterwards.


---

## GPU configuration

The Makefile detects `nvidia-smi` and layers `compose/develop/docker-compose.cuda.yml`
over the base compose file automatically. That overlay:

- builds from `Dockerfile.cuda`, which installs torch from the
  PyPI default (current CUDA), matching driver 610.88;
- reserves the GPU for **`sprite-worker`** (diffusion) and **`llm-server`**
  (llama.cpp);
- sets `COMPUTE_DEVICE=cuda` on the worker and `COMPUTE_DEVICE=cpu` on the API
  process, which imports torch but never runs inference and must not hold VRAM.

### llama.cpp on the GPU

Open WebUI's chat models run through `llm-server`. Getting them onto the card
takes **three** changes, and any one alone does nothing:

| | why |
|---|---|
| `ghcr.io/ggml-org/llama.cpp:full-cuda` | the plain `full` tag is a CPU-only build |
| device reservation | without it the container cannot see the card |
| `-ngl 99` | **llama.cpp offloads zero layers by default** |

That last one is the trap. A CUDA build with a visible GPU and no `-ngl` still
runs entirely on the CPU, and nothing reports a problem — which is exactly what
this stack did for a while: 99% CPU, 93% RAM, GPU idle at 15%. `--mlock` is
also dropped on the GPU path; pinning weights into RAM is pointless once they
live in VRAM, and it was a large part of that memory pressure.

**VRAM budget.** One 12GB card now serves both. `sprite-worker` keeps exactly
one diffusion pipeline resident (~2–4 GB for SD1.5 + ControlNet, ~7 GB for
SDXL-Turbo), so `--models-max 1` holds llama.cpp to a single model rather than
the four the CPU build could afford. A 1–3B Q4 GGUF is roughly 1–2.5 GB and
coexists fine. A large GGUF *plus* SDXL-Turbo will exhaust the card — if you
want big chat models and diffusion at once, this is the thing that breaks.

To put llama.cpp back on the CPU, delete the `llm-server` block from
`docker-compose.cuda.yml`; the base file's CPU definition takes over.

`src/sprite_generator/tasks.py` resolves `DEVICE`/`DTYPE` once at import.
`COMPUTE_DEVICE=auto` (the default when unset) autodetects. If you set `cuda`
and CUDA is unavailable, it logs a loud warning and falls back to CPU rather
than failing silently.

### VRAM notes

- The Windows desktop consumes ~0.5 GB. Budget against **~11.7 GB** free.
- FLUX uses `enable_model_cpu_offload()` rather than `.to("cuda")` — a full FLUX
  pipeline at fp16 is ~24 GB. Offload streams weights through **system RAM**, so
  the WSL memory cap is the real ceiling. `~/.wslconfig` sets `memory=11GB`.
- `sprite-worker` runs `--concurrency=1` deliberately. A second worker would
  double-load pipelines into VRAM.


---

## Storage

| What | Path | In container | Set by |
|---|---|---|---|
| Model weights | `/home/<you>/sprite-data/models` — **WSL ext4** | `/models` | `MODELS_DIR` |
| Generated sprites | `./images` — **in the repo** | `/app/images` | `IMAGES_DIR` |
| Scratch frames | tmpfs — **RAM**, 2 GB cap | `/app/images/temp` | compose `tmpfs:` |
| Postgres data | `/home/<you>/sprite-data/db` — **WSL ext4** | `/var/lib/postgresql/data` | `DB_DATA_DIR` |

**On native Ubuntu**, weights can live on any mounted ext4 disk. Set
`MODELS_DIR=/mnt/data/models` and `COMFY_MODELS_DIR=/mnt/data/models/comfy-hq`
after mounting it. Check with `df -h <path>` that the path is really on that
disk, because a folder named after a disk may not be. For the mount and fstab
steps, see [setup-ubuntu.md](setup-ubuntu.md#putting-weights-on-a-second-disk).

The split is deliberate and measured on this host:

| | `/mnt/c` (9p) | WSL ext4 |
|---|---|---|
| Write 512 MB | 48 MB/s | 54 MB/s |
| Read 512 MB | 44 MB/s | 3.9 GB/s (cached) |
| Create 2000 small files | 17,556 ms | 494 ms |

- **Generated sprites live in the repo** so they are visible in Explorer and the
  IDE. A 1 MB PNG costs ~20 ms to write either way — the 9p penalty is
  irrelevant for small, write-once files.
- **Model weights must not.** An HF snapshot is hundreds of files totalling GBs;
  at 44 MB/s with a 35x small-file penalty a cold load takes minutes instead of
  seconds, and 9p reads do not benefit from the page cache, so every worker
  restart or model switch pays it again.
- **Postgres must not**, and not only for speed: `initdb` needs POSIX ownership
  that DrvFs/9p cannot provide (`could not change permissions of directory`),
  and 9p fsync semantics are not safe for a database.

### Seeing the models in the project tree

Weights used to sit in `<repo>/models`; the compose mount still defaults to it
(`${MODELS_DIR:-../../models}`) and only `.env` redirects it to ext4. Moving
them was a speed decision, and it cost the visibility that having them in the
repo gave. You can have both — link the cache back into the project instead of
moving it:

```powershell
# ELEVATED PowerShell. Windows requires elevation for symlinks, and a junction
# (mklink /J, no privilege needed) cannot target a UNC path, which is what a
# WSL path is from the Windows side. There is no unprivileged route.
powershell -ExecutionPolicy Bypass -File .\scripts\link-models.ps1

# Undo (removes the link only — the weights are never touched):
powershell -ExecutionPolicy Bypass -File .\scripts\link-models.ps1 -Remove
```

`models\` then appears at the repo root and browses normally in Explorer, VS
Code and the project tree, while every read still goes through ext4. Docker is
unaffected: it bind-mounts `MODELS_DIR` directly and never sees the link. The
script reads the target from `MODELS_DIR`, so it keeps working if that changes,
and it says so and exits if `MODELS_DIR` is already repo-relative.

`models` is gitignored as a single entry rather than `models/*` — otherwise git
tracks a symlink pointing at a path that exists on exactly one machine.

**If you would rather have the real files in the repo**, set
`MODELS_DIR=../../models` in `compose/develop/.env` and move the cache across.
It works. Expect a cold SDXL-Turbo load to go from ~2 s to ~160 s, the HF cache
to lose its blob symlinks, and something2's 300 s no-polling cap to become
reachable on a cold model.

To browse the whole ext4 side from Windows, open this in Explorer (pin it for
convenience) or add it as a folder in your IDE:

```
\\wsl.localhost\Ubuntu\home\<you>\sprite-data
```

Models are also manageable from the orchestrator UI at http://localhost:7860
without touching the filesystem.

---

## Home-network exposure

**WSL2 is NAT'd.** Ports bound inside WSL are reachable from Windows via
`localhost` but *not* from other machines on the LAN. `networkingMode=mirrored`
would fix this but needs Windows 11 22H2+; on Windows 10, forward explicitly:

This runs in **Windows PowerShell, as Administrator**. Not in WSL — `netsh
portproxy` and the Windows firewall are Windows-side, and forwarding *into*
WSL's NAT is the entire point.

Two separate things block it on a default Windows 10 install, and they need
different fixes:

| Symptom | Cause | Fix |
|---|---|---|
| `cannot be loaded because running scripts is disabled` | Execution policy is `Restricted` | Launch `powershell.exe` with `-ExecutionPolicy Bypass`. The flag cannot be applied to a session that is already running, so `.\scripts\lan-expose.ps1` on its own will always fail. |
| `Must run as Administrator` | `netsh portproxy` and `New-NetFirewallRule` require elevation | Open the window with Win+X -> "Windows PowerShell (Admin)" |

Open an elevated window, then:

```powershell
cd (Get-ChildItem $HOME -Recurse -Depth 4 -Directory -Filter llama-cpp-only-cpu -ErrorAction SilentlyContinue | Select-Object -First 1).FullName
powershell -ExecutionPolicy Bypass -File .\scripts\lan-expose.ps1

# To undo everything it created:
powershell -ExecutionPolicy Bypass -File .\scripts\lan-expose.ps1 -Remove
```

Or, from a normal (non-elevated) PowerShell already sitting in the repo — this
spawns the elevated window for you, via a UAC prompt:

```powershell
Start-Process powershell -Verb RunAs -ArgumentList `
  "-NoExit -ExecutionPolicy Bypass -File `"$PWD\scripts\lan-expose.ps1`""
```

To stop passing the flag every time, `Set-ExecutionPolicy -Scope CurrentUser
RemoteSigned` makes local scripts runnable permanently. The Administrator
window is still required — that part is `netsh`, not policy.

The script defaults to distro `Ubuntu`; pass `-Distro <name>` if `wsl -l -v`
shows something else.

**Re-run it after every WSL restart** — the WSL IP is assigned per boot, and
stale portproxy entries fail silently.

Then confirm the service is actually reachable from the network, not just from
this machine:

```bash
./scripts/verify-something2-contract.sh <lan-ip>
```

`localhost` passing proves nothing about LAN reachability; this is the half
that matters for something2.


---

## Keeping the stack running (WSL2 gotcha)

**WSL2 terminates the distro once no `wsl.exe` client process is attached**,
taking systemd, dockerd and every running container with it. Containers appear
to exit on their own with status 0 or 255, minutes after starting, with nothing
wrong in their own logs. The giveaway is in `journalctl`:

```
systemd[1]: Startup finished in 20.877s     <- a FULL systemd boot, again
```

Start a keepalive before running the stack, and leave it running:

```powershell
# Windows PowerShell (elevation NOT required):
powershell -ExecutionPolicy Bypass -File .\scripts\wsl-keepalive.ps1
```

Notes:

- `vmIdleTimeout` in `.wslconfig` does **not** fix this on Windows 10 — that
  setting is Windows 11 only and is silently ignored.
- `uptime` inside WSL is misleading here: it reports the VM, which stays up
  while the distro cycles. Check `journalctl` for repeated "Startup finished"
  lines instead.
- The keepalive dies at logoff/reboot. Register it as a logon task so you stop
  having to remember — from an **elevated** PowerShell:

  ```powershell
  powershell -ExecutionPolicy Bypass -File .\scripts\wsl-keepalive.ps1 -Install

  # Undo:
  powershell -ExecutionPolicy Bypass -File .\scripts\wsl-keepalive.ps1 -Uninstall
  ```

  **This section previously said "normal PowerShell, no elevation needed".
  That is wrong.** `Register-ScheduledTask` fails without Administrator:

  ```
  Register-ScheduledTask : Access is denied.
  FullyQualifiedErrorId : HRESULT 0x80070005
  ```

  Only *registering* the task needs elevation; the keepalive itself does not,
  so the plain `.\scripts\wsl-keepalive.ps1` stays unprivileged. `-Install`
  checks and refuses with that instruction rather than failing obscurely.

  The task sets `ExecutionTimeLimit` to zero deliberately. The default is three
  days, after which the task engine stops the keepalive — and every container
  then dies exactly as if it had never been started, which is the hardest
  version of this bug to diagnose.

  The task starts at your **next** logon; run the script once by hand for the
  current session.

  This does **not** cover `lan-expose.ps1`, which needs elevation at *run* time
  and so would need a task configured to run with highest privileges.
- Keeping any interactive WSL terminal open has the same effect.

---

## Make commands

| Command | Description |
|---|---|
| `make env` | Create `compose/develop/.env` from the example if missing |
| `make gpu-check` | Verify the GPU is reachable from inside a container |
| `make up` | Start the stack. **Downloads nothing**; warns if a required weight is missing |
| `make build` | Build images and start. **Downloads no model weights** |
| `make provision` | **Fetch the weights `models.toml` declares** (required tier) |
| `make provision tier=all` | …including every optional feature (103 GB total; required alone is 56.4 GB) |
| `make provision dry=1` | Plan only: what is missing, and how big, from the Hub |
| `make test-models-manifest` | Fail if the code references a model nothing declares |
| *(no target)* | Models can also be queued over HTTP — `POST /api/models/download` — and the `downloader` container fetches them in the background, one at a time. `GET /api/models/status` reports declared / on disk / in use plus per-brain token and speed statistics |
| `make recreate` | Force-recreate the sprite services (fixes stale container DNS) |
| `make rebuild-clean` | Full no-cache rebuild |
| `make down` / `make stop` | Stop the stack |
| `make logs` | Tail a service (`SERVICE_NAME=sprite-generator make logs`) |
| `make download repo=<hf-repo> file=<f>` | Ad-hoc fetch into the running stack. Prints the `models.toml` stanza to add — it does **not** declare the model for you |
| `make api-key` | Mint a bearer key. Auth enforcement is **on**; a fresh deploy needs this |
| `make browser-key` | Mint an admin key for the web UI and print it (paste into Settings & API → Save). Fixes "Invalid or revoked token"; `NAME=` optional |
| `make warm` | Preload models into VRAM out-of-band (avoids request timeouts) |
| `make smoke` | Verify GPU, model discovery and a txt2img round-trip |
| `make test-flow` | Verify the full core -> spritesheet workflow |
| `make sync-models` | **Legacy.** Fetches `models.txt`, which feeds only the retired llama.cpp router (profile `legacy-llm`). Not the provisioning path |
| `make models` | List models four ways: declared, code-referenced, on disk, served |

### Changing the CUDA version

`torch` is installed in `Dockerfile.cuda` from PyPI with **no index override**,
in its own layer, and is deliberately **not** listed in `requirements.cuda.txt`.
PyPI's default torch is a current-CUDA build, which driver 610.88 (CUDA 13.3)
runs natively. The build asserts `torch.version.cuda` is non-null so a CPU-only
wheel fails the build instead of shipping an image that silently runs on CPU.

**If you ever run this against an older driver**, torch must be pinned to a
matching CUDA build, and neither pip index flag works alone:

- **`--extra-index-url` without a version pin** merely *adds* an index. pip
  resolves across it and PyPI and installs the highest version — which may be a
  newer-CUDA build than the driver supports. It imports without error and
  reports `torch.cuda.is_available() == False`, indistinguishable from a missing
  container runtime.
- **Exclusive `--index-url`** forces the right CUDA build but also forces torch's
  *dependencies* onto the PyTorch index, where `typing_extensions` trips pip's
  name-consistency check and the sdist fallback needs `flit_core`, which isn't
  published there. The install fails outright.

The fix is both together: `--extra-index-url <torch-index>` plus
`torch==<ver>+cuXXX`. That local version tag exists only on the PyTorch index,
so it forces the exact wheel while dependencies still come from PyPI.


---


### Step 2 (spritesheet): how it works, and what it still cannot do

Step 2 produces a usable sheet now — a transparent 512x256 sheet, one
consistent character across all frames, in about 10 seconds per action. It took
six attempts, and the last one only worked after a step-1 defect was found.

| Attempt | Approach | Result |
|---|---|---|
| 1 | Original FLUX path | Could not load at all — wrong weights wired up |
| 2 | img2img on a 512x128 strip | Core squashed 4:1; model denoised from a smear |
| 3 | Per-frame img2img at 128x128 | RGB static — SD1.5 cannot generate below ~512 |
| 4 | Per-frame at 512, downscaled | Real sprites, but a different character per frame (strength 0.95 discarded the reference) and each frame held its own mini-row |
| 5 | One row per action, alpha-sliced, strength 0.65 | Model rendered vertical stacks, not a row; slicer assumes a row |
| 6 | Per-frame at 512, **shared seed**, strength 0.55, composed in PIL | Works |

Three things had to be true at once, and every earlier attempt broke at least
one of them.

**Stop asking the model for a layout.** Attempts 2, 4 and 5 all requested "a row
of N frames" and hoped. The same prompt returns a row, a vertical stack or a
loose grid on consecutive runs; layout is not something classifier-free guidance
steers well. Step 1 already renders a single centred character reliably, so
step 2 now renders one frame at a time and composes the strip in PIL, where
layout is arithmetic instead of a sample from a distribution.

**The seed is what holds identity, not the strength.** Attempt 4 was the right
approach at the wrong settings. Measured on a 4-frame walk (mean absolute
inter-frame difference, 0-255):

| strength | motion | drift from frame 0 | |
|---|---|---|---|
| 0.35 | 1.7 | 2.1 | barely moves |
| 0.45 | 3.0 | 3.7 | used for static actions |
| 0.55 | 4.7 | 5.8 | used for dynamic actions |
| 0.65 | 8.0 | 10.1 | design starts changing (a hat appeared mid-strip) |
| 0.55, seed per frame | **23.2** | 24.2 | four different characters |

Same strength, only the seed policy changed: 4.7 versus 23.2. Every frame now
uses `parent_seed` — not `parent_seed + i` — so the noise and the denoising
trajectory are identical and only the prompt differs.

**The core was carrying stowaways.** The real reason step 2 output looked wrong
for so long: SDXL-Turbo runs at guidance 0, which switches classifier-free
guidance off entirely, which makes the negative prompt — including "multiple
characters, group, crowd" — a no-op. Cores were coming out as one large
character ringed by five small copies of itself, and step 2 faithfully carried
all six into every frame. No prompt can fix that on a distilled checkpoint, so
`_isolate_largest_sprite` keeps the largest connected opaque region and deletes
the rest. Geometry, not prompting.

A related bug hid behind it: the core was handed to img2img with a transparent
background, `.convert("RGB")` turned that black, and `remove_background` refused
to key a dark corner — so a finished sheet came back 100% opaque on a black
backdrop while every colour-based check passed. The core is now composited onto
white first, corner sampling takes a majority vote instead of a brightness
threshold, and `make test-flow` fails a sheet under 5% transparent.

**What it still cannot do.** Motion is a shift in posture and limb position, not
a real walk cycle, and asking for a side profile does not turn the character
around. That is inherent to img2img: it preserves composition, and pose *is*
composition — the same knob controls both, so identity and pose cannot be
separated. Frames also often keep the model's ground-shadow ellipse, which is
connected to the feet and so survives both the background key and the
largest-blob filter; negative prompting reduces it but does not clear it.

### ControlNet: what it fixed, and what it did not

Pose now has its own conditioning channel —
`StableDiffusionControlNetImg2ImgPipeline` with
`lllyasviel/control_v11p_sd15_openpose`, driven by skeletons authored in
[`poses.py`](src/sprite_generator/poses.py). Identity still comes from the core
through img2img; posture comes from the skeleton.

Two things came out of wiring it up, and the second was worth more than the
first.

**The cores were the real problem.** Step 2 output looked wrong because it was
being handed a crowd. The core prompt asserted its constraints as negations —
`lone character, no duplicates, one standalone character` — and a text encoder
cannot apply "no": the token `duplicates` simply lands in the conditioning. It
also carried `PixelartFSS`, a trigger word for the *other* checkpoint and a
sheet-flavoured one at that. Cores came back as one large character ringed by
five to nine smaller copies, sometimes overlapping it — and an overlapping
crowd is a single connected blob, so `_isolate_largest_sprite` could not help
either. Share of opaque pixels in the main figure, three seeds:

| prompt | main figure | stray regions |
|---|---|---|
| old | 99.9 / 93.2 / 99.8 % | up to 44 |
| current | 100 / 100 / 100 % | specks only |

Raising guidance to 2.0–3.5 fixes the duplication too, by making the negative
prompt work at all — but it visibly flattens the pixel art and costs 2–3× the
steps. The prompt alone does it at 4 steps.

**A 77-token wall had been silently eating prompts.** CLIP keeps 77 tokens and
diffusers discards the rest without raising. `NEGATIVE_FRAME` had grown to 89,
and the dropped tail was the entire ground-shadow clause — so an earlier "fix"
for the shadow under every sprite had never once been applied. It is now 43
tokens, and `check_prompt_length()` warns rather than letting it recur.

**What ControlNet actually bought:** repeatable, named pose phases instead of
whatever the sampler felt like, and enough headroom to raise strength from 0.55
to 0.60 without losing the character. Swept on a clean core — mean inter-frame
difference / drift from frame 0 / distance from the core:

| strength | motion | drift | vs core | |
|---|---|---|---|---|
| 0.50 | 1.3 | 1.5 | 14.2 | barely moves |
| 0.60 | 3.6 | 3.9 | 16.6 | **chosen** |
| 0.70 | 9.1 | 9.7 | 20.2 | silhouette breaks up |

Conditioning scale 1.0 beat 0.6 at every strength.

**What it did not buy: a change of viewpoint.** Asking for "move right" still
returns a front-facing character. The side-view skeleton was made unambiguous —
one eye, trailing ear, shoulders and hips on a single x — and it still loses,
because at strength 0.60 the front-facing *init image* dominates the
composition, and raising strength far enough to overrule it discards the
character along with the viewpoint.

That is not a tuning problem. A front-facing sprite cannot be rotated by
img2img while staying the same sprite. The fix is to stop trying: generate one
**core per facing direction** and animate each from its own init image, or
train a character LoRA so identity no longer has to come from an init image at
all. Sprites also still keep the model's ground shadow.

---

## Known issues

- **The FLUX branch of step 2 is dead code.** `tasks.py` expects
  `/models/flux1-schnell.safetensors` plus a hardcoded HF snapshot hash; the
  `models.txt` FLUX lines are commented out and nothing fetches either. Both
  repos are in `models.toml`'s `[[dead]]` table, so this will not be revived by
  accident. Low priority: FLUX is a worse fit anyway — schnell is distilled, so
  guidance is off and negative prompts do nothing, the exact trap that hid the
  duplicate-character bug in step 1. (Corrected 2026-10-13: an earlier version
  of this entry said step 2 runs on
  `Onodofthenorth/SD_PixelArt_SpriteSheet_Generator`. It does not, and that
  checkpoint is not on disk — step 2 is img2img on the parent core's own
  checkpoint, pose-conditioned through openpose ControlNet.)

- **Pose-conditioned step 2 depends on two ControlNets that must be fetched.**
  `use_pose` turns on automatically for any action with a cycle, and under
  `HF_HUB_OFFLINE=1` a missing ControlNet cannot be recovered by retrying.
  Both are declared `required` in `models.toml`; `make provision` fetches them.
  They were absent here until 2026-10-13, which broke that path silently for
  both model families; after fetching, `make test-flow` passes with
  `pose-conditioned, strength 0.75` in the worker log.
- **Not a bug:** on an SDXL target the worker logs *"thibaud/controlnet-openpose-sdxl-1.0
  does not appear to have a file named `diffusion_pytorch_model.safetensors`"*.
  That repo publishes only the `.bin`, and diffusers falls back to it and
  proceeds. Do not "fix" this by filtering the repo to safetensors — there is
  nothing to fall back to.

- **Sprites keep the model's ground shadow.** A green ellipse under the feet,
  connected to the sprite, so neither the background key nor the largest-blob
  filter removes it. Cosmetic; see the step 2 section above.

Fixed in the GPU pivot, listed here because they shaped the current code:

- The per-action `try/except` in `generate_spritesheet_task` was commented out,
  so one failed action aborted the sheet with no error recorded. It now records
  the failure and **continues with the remaining actions** — losing every strip
  already rendered is the expensive outcome on a multi-minute GPU job. An
  all-actions-failed run returns an explicit error instead of constructing a
  zero-height image.
- `POST /api/settings/{key}` was dead code that always returned an error.
  Removed.
- The Settings tab's CPU/CUDA radio wrote to `app_settings` that nothing read,
  and the device is resolved from `COMPUTE_DEVICE` at worker import, so it could
  not have worked. Replaced with a read-only readout backed by
  `GET /api/compute-info`, which round-trips through Celery to the worker.
- The diagnostics panel reported the **browser's** WebGL renderer as "Hardware",
  which describes the machine viewing the page, not where inference runs.

See `.ai/project-context.md` for measured hardware constraints and the
something2 integration contract.
