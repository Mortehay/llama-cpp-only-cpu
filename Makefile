# The CUDA overlay is NOT optional. This stack targets an NVIDIA card and every
# service is configured for one.
#
# It used to be applied only when `which nvidia-smi` succeeded, and silently
# dropped otherwise - which meant a failed check did not stop anything, it just
# ran the whole stack on CPU. The check fails for reasons that have nothing to
# do with the card being absent: a WSL restart before the driver shim is
# mounted, a different PATH under sudo. The symptom was a stack that came up
# fine and was ~50x slower, with nothing in any log saying why.
COMPOSE_FILE := compose/develop/docker-compose.yml -f compose/develop/docker-compose.cuda.yml
HAS_GPU := $(shell which nvidia-smi > /dev/null 2>&1 && echo yes || echo no)
# The stack runs on either WSL2 Ubuntu (the original box) or native Ubuntu.
# Only the hints differ; the compose files are the same on both.
IS_WSL := $(shell grep -qi microsoft /proc/version 2>/dev/null && echo yes || echo no)
# dockerd needs the NVIDIA Container Toolkit's runtime (or a CDI spec) for
# `driver: nvidia` in compose to resolve. A working host driver does not imply
# it: without it every GPU service fails with `could not select device driver
# "nvidia" with capabilities: [[gpu]]`.
DOCKER_NVIDIA = $(shell (docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia || ls /etc/cdi/nvidia*.yaml /var/run/cdi/nvidia*.yaml >/dev/null 2>&1) && echo yes || echo no)

ENV_FILE := compose/develop/.env
# MODELS_DIR as the HOST sees it. Compose resolves a relative MODELS_DIR against
# compose/develop/, but host-side scripts run from the repo root, where the same
# `../../models` points two levels above the checkout - so models-warn reported
# every required model missing while all of them sat on disk. Resolve it the way
# compose does, with compose's own default (${MODELS_DIR:-../../models}).
# Deferred (=), so it reads .env as it is when a target runs, after `make env`.
ENV_MODELS_DIR = $(shell grep -E '^MODELS_DIR=' $(ENV_FILE) 2>/dev/null | tail -1 | cut -d= -f2-)
HOST_MODELS_DIR = $(if $(filter /%,$(ENV_MODELS_DIR)),$(ENV_MODELS_DIR),compose/develop/$(or $(ENV_MODELS_DIR),../../models))
SERVICE_NAME := collector
# Services `make up` blocks on. Deliberately excludes open-webui/grafana, whose
# own healthchecks take minutes to settle and shouldn't fail a start.
CORE_SERVICES := db redis sprite-generator sprite-worker
DB_PASSWORD ?= password
DB_URL=postgresql://postgres:$(DB_PASSWORD)@127.0.0.1:5432/postgres

.PHONY: setup-gpu host-dirs turnaround3d gpu-health lan-check lan-expose test-model-gateway test-text-contract test-transparency-rewrite test-all dev build stop clean logs shell up down recreate rebuild rebuild-clean rebuild-app download sync-models models gpu-check env warm smoke test-flow require-gpu fetch-qwen turnaround pixelate check-sprite smoke-sheet sheet8 audit-refs audit-sheets audit-refs-apply key-checkerboard test-train-prep recover-cells test-split-sheets test-apply-verdicts audit-cells test-audit-mirrors-cutout test-pedestal-guard test-auth-scopes api-key browser-key test-audio-paths test-audio test-spec-fields recover-entity-refs test-maps check-artifacts test-isolate-mirrors-tasks register-entity-cutouts test-register-cutouts provision test-models-manifest models-warn compact-wsl compact-wsl-dry test-gpu-claim gpu-run test-ref-size test-one-shot test-vfx test-asset-cleanup

# Create compose/develop/.env from the example if it is missing. Every target
# below passes --env-file, and compose aborts outright when the file is absent.
env:
	@if [ ! -f $(ENV_FILE) ]; then \
		cp compose/develop/.env.example $(ENV_FILE); \
		echo "Created $(ENV_FILE) from .env.example — set HF_TOKEN before downloading gated models."; \
	fi

# Verify the GPU is actually reachable *from inside a container*. `nvidia-smi`
# on the host passing proves nothing: the Makefile picks the CUDA override off
# the host binary, but inference runs in a container and needs
# nvidia-container-toolkit installed on the Docker host.
gpu-check:
	@echo "Host GPU detected by Makefile: $(HAS_GPU)"
	@echo "Compose files in use: $(COMPOSE_FILE)"
	@echo "--- Running nvidia-smi inside a container ---"
	@docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi \
		|| (echo ""; \
		    echo "GPU is NOT visible to Docker. Install nvidia-container-toolkit on the"; \
		    echo "Docker host and register its runtime: make setup-gpu"; exit 1)

# Pre-create bind-mount sources as you, not as dockerd's root. Why: the script.
host-dirs: env
	@./scripts/host-dirs.sh

# One-time host setup: NVIDIA Container Toolkit + docker runtime registration.
# Restarts dockerd, which stops every container on the host.
setup-gpu:
	sudo ./scripts/setup-nvidia-docker.sh

# Ask the WORKER whether its CUDA context still works. Different question from
# gpu-check above, and the difference is the whole point.
#
# `gpu-check` asks "can a container see the card at all", by starting a FRESH
# container. That answered yes throughout the 2026-09-04 outage, because a new
# process gets a new CUDA context and the new one was fine. The broken context
# was the long-lived worker's, and only the worker can report on it - so this
# goes through Celery and makes the worker answer in its own process.
#
# Run this FIRST whenever generation fails and the API still answers 200. On
# 2026-09-04 a faulted context produced three different errors at three call
# sites, took the SAME wall-clock time as a success (12.53s failing vs 12.66s
# succeeding - it completed the denoise and died in the VAE decode at the end),
# and left /docs and the models route answering 200. Nothing else caught it.
gpu-health:
	@docker exec sprite_generator python /app/scripts/check-gpu-health.py

# Ports scripts/lan-expose.ps1 forwards by default. Keep the two lists in sync.
# On a native host, lan-check/lan-expose run scripts/lan-native.sh instead:
# no portproxy there, so it probes the LAN address and adds subnet-scoped ufw rules.
LAN_PORTS := 8001 7860 8002 3000 3001

# Are LAN clients (something2) able to reach us? Read-only, needs no elevation.
#
# The WSL IP changes at every WSL start and the Windows portproxy entries do not
# follow it, so after a restart they are either gone or point at a dead address.
# From inside, nothing looks wrong: containers healthy, localhost answers, logs
# clean. On 2026-09-28 something2 reported an error while the API log showed not
# a single sdapi request -- the forwards for 8001 were simply missing.
lan-check:
ifneq ($(IS_WSL),yes)
	@./scripts/lan-native.sh check $(LAN_PORTS)
else
	@ip=$$(hostname -I | awk '{print $$1}'); \
	table=$$(netsh.exe interface portproxy show v4tov4 | tr -d '\r'); \
	bad=0; \
	for p in $(LAN_PORTS); do \
		if echo "$$table" | grep -qE "^0\.0\.0\.0 +$$p +$$ip +$$p *$$"; then \
			echo "ok     0.0.0.0:$$p -> $$ip:$$p"; \
		else \
			echo "STALE  0.0.0.0:$$p has no forward to $$ip:$$p"; bad=1; \
		fi; \
	done; \
	if [ $$bad -ne 0 ]; then echo "LAN clients cannot reach these ports. Run: make lan-expose"; exit 1; fi
endif

# Re-run scripts/lan-expose.ps1 elevated, from inside WSL. Pops a UAC prompt on
# the Windows desktop. The elevated window closes when done, so its output is
# lost; lan-check afterwards reports the result instead. If it fails, run the
# script by hand in an admin PowerShell to see why.
#
# Start-Process failing (UAC declined or timed out) is a NON-terminating error
# by default: $p stays null, `exit $null` exits 0, and make carried on as if it
# had worked. Hence -ErrorAction Stop and the try/catch.
lan-expose:
ifneq ($(IS_WSL),yes)
	@./scripts/lan-native.sh expose $(LAN_PORTS)
else
	@script=$$(wslpath -w "$(CURDIR)/scripts/lan-expose.ps1"); \
	echo "Approve the UAC prompt on the Windows desktop..."; \
	powershell.exe -NoProfile -Command "try { \$$p = Start-Process powershell.exe -Verb RunAs -Wait -PassThru -ErrorAction Stop -ArgumentList ('-NoProfile -ExecutionPolicy Bypass -File ' + [char]34 + '$$script' + [char]34); exit \$$p.ExitCode } catch { \$$_.Exception.Message; exit 1 }" \
		|| { echo "lan-expose.ps1 failed, or the UAC prompt was declined."; exit 1; }
	@$(MAKE) --no-print-directory lan-check
endif

# Return space freed INSIDE the distro to the Windows drive. ext4.vhdx grows as
# the distro writes and NEVER shrinks on its own, so `docker builder prune` and
# `make prune-job-cache` only move the number `df` reports -- Windows keeps
# seeing the file at its high-water mark until this runs. Runbook: compact-wsl.md
#
# Deliberately NOT -Wait, unlike lan-expose: the make process running this
# target lives inside the distro the script shuts down, so waiting here would
# mean waiting to be killed. The elevated window is a Windows process and
# outlives it; -Restore has it bring the keepalive, the containers and
# lan-check back by itself. Watch that window, not this shell.
compact-wsl:
	@script=$$(wslpath -w "$(CURDIR)/scripts/compact-wsl-disk.ps1"); \
	echo "Approve the UAC prompt on the Windows desktop."; \
	echo "WSL goes DOWN (every container stops) and comes back by itself."; \
	echo "Progress is in the elevated window; THIS shell gets killed."; \
	powershell.exe -NoProfile -Command "Start-Process powershell.exe -Verb RunAs -ArgumentList ('-NoProfile -NoExit -ExecutionPolicy Bypass -File ' + [char]34 + '$$script' + [char]34 + ' -Restore')"

# Numbers only: what compaction would return. No UAC, no shutdown, nothing
# changed. Compare "Allocated" against the used column of `df -h /` -- that gap
# is the prize, and `df` alone cannot show it. Also the honest check afterwards.
compact-wsl-dry:
	@script=$$(wslpath -w "$(CURDIR)/scripts/compact-wsl-disk.ps1"); \
	powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$$script" -WhatIfOnly

# Load models into VRAM out-of-band. A cold checkpoint takes minutes to fetch
# and load, which blows past any HTTP client's timeout -- including something2's
# 5 minute cap. Run this after `up`, before pointing anything at the API.
warm:
	./scripts/warm-models.sh

# Verify the API contract: GPU in use, model discovery, txt2img round-trip.
# Pass HOST=<lan-ip> to test what other machines see rather than localhost.
smoke:
	./scripts/smoke-test.sh $(HOST)

# Verify the full core -> spritesheet workflow the browser UI drives.
test-flow:
	./scripts/two-step-test.sh $(HOST)

# Refuse to start without a GPU, rather than quietly running on CPU.
require-gpu:
	@if [ "$(HAS_GPU)" != "yes" ]; then \
	  echo "nvidia-smi not found on PATH. This stack is GPU-only."; \
	  echo ""; \
	  if [ "$(IS_WSL)" = "yes" ]; then \
	    echo "Run make from INSIDE the WSL distro, where the NVIDIA driver shim is"; \
	    echo "mounted - not from Windows PowerShell or Git Bash."; \
	    echo "If you are already inside WSL, the distro may have restarted without"; \
	    echo "the shim; confirm container access with: make gpu-check"; \
	  else \
	    echo "Install the NVIDIA driver: sudo ubuntu-drivers install && sudo reboot"; \
	  fi; \
	  exit 1; \
	fi
	@if [ "$(DOCKER_NVIDIA)" != "yes" ]; then \
	  echo "The host driver works, but Docker has no 'nvidia' runtime or CDI spec,"; \
	  echo "so every GPU container would fail with:"; \
	  echo "  could not select device driver \"nvidia\" with capabilities: [[gpu]]"; \
	  echo ""; \
	  echo "Fix (once per host; restarts dockerd): make setup-gpu"; \
	  exit 1; \
	fi

# Warn - never fail - when a REQUIRED weight is missing. Host-only, no
# network, no containers: it compares models.toml against MODELS_DIR.
#
# This replaced a `run --rm downloader download_models.sh` step that used to
# sit in up/build/rebuild/rebuild-clean. That step fetched `models.txt`, which
# has had no live consumer since the brain landed (0013) - so on every single
# `make up` it printed "[SKIPPED] Qwen2.5-3B-Instruct-Q4_K_M.gguf already
# present", a 1.8 GB model nothing loads, and fetched NONE of the 56.4 GB the
# stack actually needs. Starting the stack no longer pretends to provision it;
# `make provision` does that, explicitly. See .ai/decisions/0014.
models-warn:
	@out=$$(python3 scripts/check-models-manifest.py \
	         --models-dir "$(HOST_MODELS_DIR)" 2>/dev/null \
	       | grep 'declared but not present' | grep '\[required\]' || true); \
	if [ -n "$$out" ]; then \
	    echo; \
	    echo "WARNING: required model weights are missing from MODELS_DIR:"; \
	    echo "$$out" | sed 's/^ *- declared but not present: /  /'; \
	    echo "  Nothing in \`make up\` downloads them. Run: make provision"; \
	    echo; \
	fi

# Start containers in the background
up: env host-dirs require-gpu
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) up -d --remove-orphans
	@echo "Waiting for db, redis and the sprite services to report healthy..."
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) up -d --wait $(CORE_SERVICES)
	@echo "Checking/applying database migrations..."
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) exec -T sprite-generator python migrations.py
	@$(MAKE) --no-print-directory models-warn

# Force a rebuild of the images and start
build: env host-dirs require-gpu
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) build
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) up -d --remove-orphans
	@echo "Waiting for db, redis and the sprite services to report healthy..."
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) up -d --wait $(CORE_SERVICES)
	@echo "Checking/applying database migrations..."
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) exec -T sprite-generator python migrations.py
	@$(MAKE) --no-print-directory models-warn

# Rebuild the app containers from scratch without touching images.
# Use this when sprite_generator/sprite_worker are "Running" but cannot resolve
# db/redis — `up -d` treats them as satisfied, only a recreate re-wires DNS.
recreate:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) up -d --wait --force-recreate sprite-generator sprite-worker
	@echo "Checking/applying database migrations..."
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) exec -T sprite-generator python migrations.py

# Stop the containers
stop:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) stop

# Down the containers (removes network/containers)
down:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) down

# View logs for the next-app
logs:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) logs -f ${SERVICE_NAME}

# Clean up Docker (removes unused volumes/images)
clean:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) down -v --rmi local

# Jump inside the container shell for debugging
shell:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) exec ${SERVICE_NAME} sh

# Force a total rebuild from scratch (no cache)
rebuild-clean: require-gpu
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) build --no-cache
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) up -d --remove-orphans
	@echo "Waiting for db, redis and the sprite services to report healthy..."
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) up -d --wait $(CORE_SERVICES)
	@echo "Checking/applying database migrations..."
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) exec -T sprite-generator python migrations.py
	@$(MAKE) --no-print-directory models-warn

# Rebuild
rebuild: require-gpu
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) build
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) up -d --remove-orphans
	@echo "Waiting for db, redis and the sprite services to report healthy..."
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) up -d --wait $(CORE_SERVICES)
	@echo "Checking/applying database migrations..."
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) exec -T sprite-generator python migrations.py
	@$(MAKE) --no-print-directory models-warn

# Download a new model dynamically using the background running downloader container
download:
	@if [ -z "$(repo)" ] || [ -z "$(file)" ]; then \
		echo "Usage: make download repo=<hf-repo> file=<filename>"; \
		exit 1; \
	fi
	@echo "Downloading $(file) from $(repo)..."
	docker exec -it model_downloader hf download "$(repo)" "$(file)" --local-dir /models
	@echo
	@echo "Fetched to /models (FLAT - --local-dir, not HF cache layout)."
	@echo "It is NOT declared anywhere, so a second machine will not get it and"
	@echo "\`make test-models-manifest\` will fail if code starts referencing it."
	@echo "Add a stanza to compose/develop/downloader/models.toml, e.g.:"
	@echo
	@echo "  [[model]]"
	@echo "  name = \"CHANGEME\""
	@echo "  kind = \"hf-file\"      # or hf-cache if diffusers resolves it by repo id"
	@echo "  tier = \"optional\""
	@echo "  repo = \"$(repo)\""
	@echo "  file = \"$(file)\""
	@echo "  dest = \"CHANGEME\"     # two levels deep for a GGUF"
	@echo "  used_by = [\"CHANGEME\"]"
	@echo "  why = \"CHANGEME\""
	@echo
	@echo "Then move the file to \$$MODELS_DIR/<dest>/ - \`make provision\` will not"
	@echo "re-fetch it, but it looks for it there, not at the flat path above."

# Show what models are declared, what is on disk, and what is actually served.
# Read-only, and the three answers routinely disagree - see the script header.
# Pass HOST=<lan-ip> to query another machine's stack.
models:
	./scripts/list-models.sh $(HOST)

# Fetch everything models.toml declares. THIS is how a machine gets its weights.
#
#   make provision                 the required tier - the default lane
#   make provision tier=all        every optional feature too (103 GB)
#   make provision dry=1           plan and real sizes, downloads nothing
#   make provision only=birefnet   one entry
#   make provision audit=1 tier=all          resolve EVERY entry against the
#                                            Hub, present or not: true sizes,
#                                            and proof each allow/ignore glob
#                                            selects what it was meant to
#   make provision audit=1 files=1 only=X    list the files X would fetch
#
# Deliberately NOT part of `make up`. Two containers downloading into the same
# /models cache deadlocked on HuggingFace's file locks, which is why the
# downloader service idles instead of fetching on startup.
#
# --models-dir is NOT passed: the container's HF_HUB_CACHE already names the
# bind mount. Passing the host's MODELS_DIR here would name a path that is not
# the mount, and the download would land in a layer `--rm` discards - the same
# trap documented on fetch-qwen below, inverted.
# Reclaim the build scratch from FINISHED sheet jobs. DRY RUN unless apply=1.
#
#   make prune-job-cache                 what it would delete, deletes nothing
#   make prune-job-cache apply=1         delete it
#   make prune-job-cache older=7         only jobs finished over 7 days ago
#   make prune-job-cache orphans=1       include dirs with no job row
#
# Deletes only `embeds_*.pt` and `att*_*.png`, which nothing reads once a
# build has finished - 71% of a 490 MB sheet is the embeddings alone. It never
# touches config.json, dir_*.png, cut_*.png, cell_*.png, scores.json or
# frames/, because POST /api/jobs/{id}/redraw re-reads all of those.
#
# OPT-IN ON PURPOSE, with no scheduler and no hook: a redraw is only possible
# while the parent work directory survives, so anything that deletes from it
# is deciding how long a sheet stays repairable. `make up` must not acquire a
# retention policy by accident. See .ai/specs/sheet-quality/contract.md 5d.
prune-job-cache:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) exec -T \
		sprite-generator python3 /app/scripts/prune-job-cache.py \
		$(if $(apply),--apply,) $(if $(older),--older-than $(older),) \
		$(if $(only),--only $(only),) $(if $(orphans),--orphans,)

tier ?= required
provision:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python3 downloader /app/scripts/provision-models.py \
		--tier $(tier) $(if $(dry),--dry-run,) $(if $(only),--only $(only),) \
		$(if $(audit),--audit,) $(if $(files),--files,)

# Does every model the CODE references appear in the manifest? Host-only, no
# containers, no GPU, no network. This is what stops models.toml rotting the
# way models.txt did - see .ai/decisions/0014.
# A job's 2D turnaround -> a static 8-direction 48x64 sheet, via a mesh.
#
#   make turnaround3d JOB=<job-id>            TripoSR, all CPU
#   make turnaround3d JOB=<id> CELL=64x64     a bigger cell
#
# STATIC ONLY. No action frames: that needs a rig, and the rigging gate failed
# 0 of 2 with a clean control (.ai/decisions/0016). What this gives that the 2D
# lane cannot is eight structurally correct directions - a direction here is a
# camera position, so the front quarters cannot collapse and the west rows are
# not flipped east rows.
#
# Runs entirely off the GPU, so it does NOT contend with a sheet build. Check
# nothing else is mid-download though: mesh.py fetches TripoSR itself rather
# than going through `make provision`.
turnaround3d:
	@test -n "$(JOB)" || { echo "JOB=<job-id> required"; exit 2; }
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) --profile mesh up -d mesh-worker
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) --profile mesh exec -T mesh-worker python /app/turnaround.py \
	    views /app/images/_job_$(JOB) /app/images/_job_$(JOB)/t3d/views
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) --profile mesh exec -T mesh-worker python /app/mesh.py \
	    /app/images/_job_$(JOB)/t3d/views/front.png \
	    -o /app/images/_job_$(JOB)/t3d/mesh.obj --device cpu
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) --profile mesh exec -T mesh-worker python /app/turnaround.py \
	    colour /app/images/_job_$(JOB)/t3d/mesh.obj \
	    /app/images/_job_$(JOB)/t3d/views \
	    /app/images/_job_$(JOB)/t3d/mesh_col.glb
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) --profile mesh exec -T mesh-worker python /app/turnaround.py \
	    render /app/images/_job_$(JOB)/t3d/mesh_col.glb \
	    /app/images/_job_$(JOB)/t3d/renders \
	    --views /app/images/_job_$(JOB)/t3d/views
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) --profile mesh exec -T mesh-worker python /app/turnaround.py \
	    sheet /app/images/_job_$(JOB)/t3d/renders \
	    /app/images/_job_$(JOB)/t3d/sheet.png --cell $(or $(CELL),48x64)
	@echo "sheet: images/_job_$(JOB)/t3d/sheet.png"

test-models-manifest:
	python3 scripts/check-models-manifest.py --models-dir "$(HOST_MODELS_DIR)"

# LEGACY. models.txt feeds the retired llama.cpp router (profile `legacy-llm`)
# and nothing else; its last live entry was superseded by the brain in 0013.
# For real provisioning use `make provision`.
sync-models:
	@echo "models.txt is the LEGACY llm-server lane - see models.toml and \`make provision\`."
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm downloader /usr/local/bin/download_models.sh

# --- 2D conveyor (ADR 0005) ---------------------------------------------
#
# These run inside sprite-worker rather than on the host: PIL, numpy and
# diffusers are in the image and nowhere else on this machine.

# Fetch the Qwen-Image-Edit-2511 stack, assembled from two publishers so it fits
# a 12GB card. ~16.5GB. See scripts/fetch-qwen-edit.py for why it is not a
# single snapshot_download.
#
# --models-dir is passed EXPLICITLY and must stay that way. --env-file puts the
# host's MODELS_DIR into the container, where it names a path that is not the
# bind mount, and the download then lands in a layer `--rm` discards.
fetch-qwen:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/fetch-qwen-edit.py --models-dir /models

# One concept image -> 8 directions. ~33s per direction plus a ~90s model load.
# core=<path> is any images/core_*.png; dirs=s,e limits it for a quick check.
#
# Verified working 2026-08-23 on the 3060: Q2_K resident on the GPU, no offload.
# See .ai/decisions/0005 for why offloading is the wrong call on this machine.
turnaround:
	@if [ -z "$(core)" ]; then echo "Usage: make turnaround core=images/core_XXXX.png [dirs=s,e] [size=512]"; exit 1; fi
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/qwen_edit.py --selftest --image /app/$(core) \
		--size $(or $(size),512) \
		$(if $(dirs),--directions $(dirs),) \
		--out /app/images/_turnaround.png

# The whole conveyor on one character: turnaround -> key -> pixelate -> sheet.
# Produces a transparent, palette-locked 8-direction sheet and checks it.
sheet8:
	@if [ -z "$(core)" ]; then echo "Usage: make sheet8 core=images/core_XXXX.png"; exit 1; fi
	$(MAKE) turnaround core=$(core)
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker /app/pixelate.py \
		/app/images/_turnaround.png /app/images/_sheet8.png \
		--grid 8x1 --cell 48x64 --colors 24 --key --key-tolerance 10 \
		--preview-scale 6
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker /app/scripts/check-sprite.py \
		/app/images/_sheet8.png --grid 8x1

# Pixelate anything into a palette-locked, hard-alpha sheet. No GPU, no model.
#   make pixelate src=images/foo.png grid=4x2 cell=48x48
pixelate:
	@if [ -z "$(src)" ]; then echo "Usage: make pixelate src=<png> [grid=4x2] [cell=48x48]"; exit 1; fi
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/pixelate.py /app/$(src) /app/$(basename $(src))_px.png \
		--grid $(or $(grid),1x1) --cell $(or $(cell),48x48) --key --preview-scale 6

# Assert a finished sheet really is transparent, palette-locked pixel art.
# A viewer composites RGBA over white, so an unkeyed sheet LOOKS correct.
check-sprite:
	@if [ -z "$(src)" ]; then echo "Usage: make check-sprite src=<png> [grid=4x2]"; exit 1; fi
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/check-sprite.py /app/$(src) --grid $(or $(grid),1x1)

# Composition + pixelation under test without any model involved.
smoke-sheet:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/smoke-sheet.py images/sheet_3025b822691a.png images/_smoke_sheet.png

# Shortcut to just rebuild the specific service without cache
rebuild-app:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) build --no-cache $(SERVICE_NAME)
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) up -d $(SERVICE_NAME)

# --------------------------------------------------------------------------
# Training data audit
# --------------------------------------------------------------------------
#
# Run these BEFORE queueing a training run, not after wondering why the adapter
# is wrong. See .ai/decisions/0009-character-training-dataset.md - the first
# pass found 146 of 149 sprite references and 128 of 334 core references could
# not teach anything, and nothing in the pipeline said so. The three sprite
# files it did pass turned out to be a tree, a plinth and an architectural
# fragment, so for CHARACTERS the number is 0 of 149; the audit reports subject
# COUNT and framing, and cannot tell you what the subject is.

# Report only. Writes the per-image verdict and reason to .ai/specs/.
audit-refs:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/audit-character-refs.py \
		--out /app/images/reference-audit.md \
		--json /app/images/reference-audit.json

# Same verdicts as contact sheets - green keep, amber review, red reject.
# The markdown answers "why was this one excluded"; this answers "what IS this
# dataset", which is the question that found the problem.
audit-sheets: audit-refs
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/audit-contact-sheets.py \
		--json /app/images/reference-audit.json --out /app/images/audit

# Writes trainable=false + trainable_why, so the UI can explain each absence.
audit-refs-apply:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/audit-character-refs.py --apply

# Turn a painted-on transparency checker back into real alpha. Originals are
# never touched; run split-sheets.py on the output afterwards.
key-checkerboard:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/key-checkerboard.py --out /app/images/recovered/keyed --write

# Every suite, in one run, continuing past a failure and summarising at the end.
#
# This target exists because running them as a SET is what found the bug that
# running them individually could not. Each suite is normally run when its own
# subject changes, so `test-audit-mirrors-cutout` sat broken by the ENVIRONMENT
# rather than by the code under test - it resolved tasks.py through
# `<repo>/src/sprite_generator` and died on FileNotFoundError through this very
# Makefile, while passing from a host shell. Nobody had reason to run it,
# because nobody had touched its subject.
#
# `-` on each line so one red suite does not hide the ones after it. The
# summary is what you read; the output above it is where you look afterwards.
test-all:
	@fail=0; \
	for t in test-train-prep test-split-sheets test-apply-verdicts \
	         test-auth-scopes test-spec-fields test-audit-mirrors-cutout \
	         test-pedestal-guard test-audio test-text-contract \
	         test-qwen-vram-wait test-job-cancel test-action-poses \
	         test-brain-vision test-engine-contract test-models-manifest \
	         test-gpu-claim test-ref-size test-one-shot test-vfx \
	         test-asset-cleanup; do \
	    printf '\n=== %s ===\n' "$$t"; \
	    if $(MAKE) --no-print-directory $$t; then \
	        echo "--- $$t OK"; \
	    else \
	        echo "--- $$t FAILED"; fail=1; \
	    fi; \
	done; \
	echo; \
	if [ $$fail -eq 0 ]; then echo "ALL SUITES GREEN"; \
	else echo "AT LEAST ONE SUITE FAILED - see above"; exit 1; fi

# The trainer's GPU-free half. No CUDA, no weights - runs in seconds.
test-train-prep:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-train-prep.py

# Split the keyed sheets into single-character cells. --min-side keeps the 63px
# mush out; --max-aspect drops the title banners, which are perfectly good
# components and read as subjects.
#
# The cells are well-framed and cleanly cut, and they are NOT pixel art: they
# fail a round-trip through their own blocks at 10.79 where hand-made art
# scores 0.00. Useful as silhouette and framing material, not as a style
# reference. See 0009's recovery section before training on them.
recover-cells:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/split-sheets.py --images /app/images/recovered/keyed \
		--kind sprite --out /app/images/recovered/cells --write \
		--min-side 160 --max-aspect 2.0 --drop-edge-slivers

# Put the recovered cells through the SAME gate as the references. Skipping
# this is what let "the only training-grade character material here" stand in
# an ADR for half a day: they were judged from thumbnails and never measured.
# Report only - these files have no reference_assets row, and --apply refuses
# to combine with --pattern for exactly that reason.
audit-cells:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/audit-character-refs.py --kind sprite \
		--data /app/images/recovered/cells --pattern 'cell_sprite_*.png' \
		--out /app/images/recovered/cells-audit.md

# Cell cleanup, tested. `drop_edge_slivers` edits pixels in training images, so
# it gets a suite that was itself checked by mutation - see the module note.
test-split-sheets:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-split-sheets.py

# `--apply` is the only WRITING part of the audit and it had never run once.
# This builds a throwaway database from production's schema, exercises it there,
# and drops it. Production is read-only throughout.
#
# This target used to be dead: the image had no `pg_dump`, so the run died on
# FileNotFoundError. It was only ever executed from a host shell, where the
# binary exists - green where it was written, dead where it shipped.
# postgresql-client is now in compose/develop/sprite_generator/Dockerfile, so
# the target runs where it claims to. `make rebuild-app` if you are on an image
# built before that.
test-apply-verdicts:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-apply-verdicts.py

# Does the entity audit still predict what the cutout stage actually does?
#
# `audit-entity-refs.key_background` is a copy of `tasks.remove_background`'s
# rule, and the audit's whole claim - "this backdrop is recoverable, that one is
# not" - holds only while the copy matches. It once mirrored a DIFFERENT
# function and mis-scored 300 of 462 references before anyone compared them.
#
# The test executes remove_background's real source out of tasks.py rather than
# re-stating the rule, because a transcription inherits whatever misunderstanding
# wrote it. Mutation result is in the script's docstring.
test-audit-mirrors-cutout:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-audit-mirrors-cutout.py --data /app/images

# Does the entity cutout remove a pedestal without amputating a wide-based prop?
#
# generate_raw_task runs strip_ground_patch(require_legs=True) on every cutout.
# A pedestal is fused to the feet, so neither remove_background nor
# _isolate_largest_sprite can see it - and prompting cannot be the backstop,
# because the caller's negative prompt is discarded outright on a distilled
# checkpoint. The guard is what stops the same cut amputating a barrel.
test-pedestal-guard:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-pedestal-guard.py

# Does every endpoint ask for a scope this server can actually grant?
#
# auth.require passes an admin key unconditionally, so a scope name outside
# ALL_SCOPES does not fail loudly - it silently becomes "admin only" and tells
# everyone else they lack a scope that cannot be granted. POST /api/commands
# asked for "write" from the day it was written and was only ever exercised in
# open mode, where require() returns before the comparison. Static, so it also
# covers endpoints nobody has called.
test-auth-scopes:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-auth-scopes.py

# "transparent background" in a prompt makes the model PAINT a checkerboard;
# rewrite_transparency swaps it for a keyable plain white backdrop. Checks the
# wordings that must fire and the subject-transparency ones that must not.
test-transparency-rewrite:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-transparency-rewrite.py

# The model gateway's rules (model_gateway.decide), table-tested with no
# Redis, GPU or database, plus a static check that every gated task name is a
# real task - a typo there would silently leave that path ungated.
test-model-gateway:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-model-gateway.py

# GPU work outside the queue is registered (gpu_claim): the gateway hold
# rules, nesting, run_stage marking, the hold's Redis scripts on a throwaway
# key, and a guard that fails on any script touching the GPU without a claim.
test-gpu-claim:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-gpu-claim.py

# ref_size: the reference-resolution patch sets and restores diffusers'
# constant, the 768 default, legacy work dirs resolving to 1024, and the
# measured estimate. CPU only.
test-ref-size:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-ref-size.py

# One-shot actions (death): spread selection ending on the held pose, the
# facing/close_up exemptions (border stays), catalog flags. CPU only.
test-one-shot:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-one-shot.py

# Effect sprites (vfx.py, /api/vfx) on synthetic keyframes: keying, +x
# orientation, seamless loops, burst fade, PNG cap, the API's 422s. CPU only.
test-vfx:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-vfx.py

# Age-based cleanup (Gallery -> Free up space): what it deletes and what it
# must not - redraw parents, shared sheets, keep-list, references, symlinks.
# Temp dir only; no database, no GPU.
test-asset-cleanup:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-asset-cleanup.py

# Run ANY command as registered GPU work: it shows in Activity and holds the
# gateway, so a job submitted meanwhile queues instead of sharing the card.
#   make gpu-run LABEL=refsize-spike CMD="python /app/scripts/probe-foo.py --x 1"
gpu-run:
	@test -n "$(CMD)" || { echo 'usage: make gpu-run LABEL=name CMD="python /app/scripts/..."'; exit 2; }
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) exec -T \
		-e GPU_CLAIM_OWNER="$${GPU_CLAIM_OWNER:-operator@$$(hostname)}" \
		sprite-worker python /app/scripts/gpu-run.py \
		$(if $(LABEL),--label "$(LABEL)") -- $(CMD)

# Cancel stops a sheet build within one cell, not one stage (SOMET-694).
# Drives the real run_stage loop against a fake stage; no GPU, no database.
test-job-cancel:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm 		--entrypoint python sprite-worker 		/app/scripts/test-job-cancel.py

# The sheet pose lists against the rules their own _readme sets out. Structural
# only - no GPU, no render - because the one thing these cannot judge is whether
# a pose is good. Exists because `back_is_not_front` records the walk front 2/5
# repeat as fixed in 2026-10-22 and it survived in `front` until 2026-11-03,
# invisible because row_motion counts consecutive duplicates only.
test-action-poses:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-action-poses.py

# The brain's vision wiring: has_vision, the --mmproj guard, base64 content
# parts, and the REFUSAL when the projector is absent - which is the point,
# because the language GGUF answers about an image it never received and
# sounds no less certain. CPU-only, starts no brain, safe while a build holds
# the card. It does NOT judge whether a framing verdict is correct; that needs
# the weights and the card, in scripts/judge-references.py.
test-brain-vision:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-brain-vision.py

# The engine field, its 422, the provenance echo and the gateway labels. Two
# silent failures are what it guards: a dropped `engine` serving the fast lane
# to a caller who asked for HQ, and an HQ job quietly rendering with diffusers
# - both indistinguishable from success in the response. No GPU, no ComfyUI.
test-engine-contract:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-engine-contract.py

# The Qwen VRAM gate waits out the persistent child's post-reply park instead
# of refusing (2026-11-02). Replays the measured readings; no GPU, no Redis.
test-qwen-vram-wait:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-qwen-vram-wait.py

# /api/text's 422 rules and the brain roster (decisions/0013), no stack needed.
test-text-contract:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-text-contract.py

# Create or rotate the CLIENT key scripts use, stored as SPRITE_API_KEY in
# .env (gitignored, never passed to containers). Rotation keeps name and
# scopes and revokes the old secret atomically. NAME, SCOPES, FRESH=1 optional.
api-key:
	@ENV_FILE=$(ENV_FILE) NAME="$(NAME)" SCOPES="$(SCOPES)" FRESH="$(FRESH)" \
		bash scripts/api-key.sh

# Mint an ADMIN key for the web UI and print it, to paste into Settings & API ->
# "This browser's token" -> Save. This is the way back in when the browser's
# token was revoked or lost: the UI's own Generate button needs a working admin
# token, so the first one has to come from outside the browser. Out-of-band via
# mint-key.py inside the container (DB access is the trust boundary). The secret
# is hashed server-side and shown only this once. NAME optional (default browser).
browser-key:
	@docker exec sprite_generator python /app/scripts/mint-key.py \
		--name "$(or $(NAME),browser)" --scopes read,generate,admin --quiet \
		| { read -r t; case "$$t" in sk_*) ;; *) echo "mint-key.py did not return a token" >&2; exit 1;; esac; \
		    echo "$$t"; \
		    echo "Paste into Settings & API -> This browser's token -> Save, then reload." >&2; \
		    echo "Revoke old browser keys there once it works." >&2; }

# audio names come from callers; a raw join once wrote anywhere the worker can.
test-audio-paths:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-audio-paths.py

# The audio suite: roster, bar arithmetic, loop seams, one-shot mastering, the
# retro synth, the OGG block-write guard (a single >=60 s write segfaulted the
# worker), plus the path-safety test above. No GPU, no weights, ~seconds.
test-audio: test-audio-paths
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/smoke-audio.py

# Can a caller's flag reach the worker, or does the model drop it in silence?
#
# Pydantic ignores undeclared fields and model_dump() emits only declared ones,
# so a field a task reads with `spec.get(name, default)` but the model does not
# declare is silently replaced by the default. JobSpec never declared
# `concept_check` while build_sheet_job read it AND the refusal message told
# the caller to send it. The escape hatch never existed.
test-spec-fields:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-spec-fields.py

# Repair the grid-locked references into entity training data, and count what
# actually survives.
#
# The audit said 21 of 23 candidates were held back only by a flat backdrop,
# which remove_background fixes outright. That was a claim about the BACKDROP -
# how much a flood fill would take - and it never asked what is left standing.
# This keys them with the real function, re-measures the REPAIRED file, and
# yields eleven, six of them from keying alone. Two survivors kept most of a
# solid backdrop and passed every automatic check; four more were killed only
# by eye at magnification. Two stages are gated on a by-eye verdict file.
#
# Look at the sheet it writes. Do not take the count on trust - that is the
# mistake this target exists to stop repeating.
# .ai/ is not one of the directories compose mounts, so the verdicts file is
# invisible in the worker. Mounted here rather than in docker-compose.yml: this
# is one operator target's input, not a service dependency.
# Quoted: this repo lives under a path with a space in it, and an unquoted
# -v splits there and is read as a service name.
VERDICTS_MOUNT := -v "$(CURDIR)/.ai/specs/entity-cutout:/app/verdicts:ro"
VERDICTS_ARG := --verdicts /app/verdicts/entity_verdicts.txt

recover-entity-refs:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		$(VERDICTS_MOUNT) --entrypoint python sprite-worker \
		/app/scripts/recover-grid-refs.py --dir /app/images \
		--grid-list /app/images/_audit/grid483.txt \
		--out /app/images/recovered/entity $(VERDICTS_ARG) \
		--contact-sheet /app/images/_audit/recovered_entity.png \
		--markdown /app/images/_audit/recovered_entity.md

# Does the recovery's restated _isolate_largest_sprite still match the original?
# It decides which pixels get deleted from a training reference, and a restated
# rule is what already went wrong once here.
test-isolate-mirrors-tasks:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-isolate-mirrors-tasks.py \
		--data /app/images/recovered/entity

# The map and world suites, as a SET.
#
# These eight existed for a day reachable only by remembering
# `docker exec sprite_generator python /app/scripts/smoke-map-build.py`, which
# means nobody but their author was ever going to run them - the same failure
# as the map rows that never existed because the endpoint wanted a key
# (ADR 0008 D14). A test nobody can find is a test nobody runs.
#
# One target rather than eight, because running only the suites you touched is
# how a suite that cannot execute in the container it ships to stays green on
# a laptop. Runs through `run --rm` like the others so it works on a machine
# where nothing is up yet.
#
# CONTINUES PAST A FAILURE, and the first version did not.
#
# It stopped at the first `|| exit 1`, so a broken FIRST suite hid the other
# seven - the same "only run what you touched" blindness this target exists to
# prevent, rebuilt inside the fix for it. Found by mutation-checking in first
# position, which is the position that matters: failing the last suite proves
# nothing about whether the loop continues.
MAP_SUITES := smoke-map-build smoke-map-resolve smoke-map-facade \
              smoke-map-palette smoke-regions smoke-world-gen \
              smoke-world-api smoke-measure-map

test-maps:
	@fails=0; results=""; \
	for s in $(MAP_SUITES); do \
		echo "== $$s"; \
		if docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
			--entrypoint python sprite-generator /app/scripts/$$s.py; then \
			results="$$results\n  OK      $$s"; \
		else \
			results="$$results\n  FAILED  $$s"; \
			fails=`expr $$fails + 1`; \
		fi; \
	done; \
	printf '%b\n' "$$results"; \
	if [ $$fails -gt 0 ]; then \
		echo "$$fails of $(words $(MAP_SUITES)) suite(s) FAILED"; \
		exit 1; \
	fi; \
	echo "$(words $(MAP_SUITES)) suites, all green"

# Is what we SERVE what this code would produce?
#
# Regenerates every stored region from its own parameters and diffs it, then
# checks that finished maps are internally whole. Run it after deploying and
# before telling anyone a fix has landed - a green suite says nothing about
# what is being served, which is the whole of ADR 0008 D12.
check-artifacts:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-generator /app/scripts/check-artifacts.py

# Make the repaired entity cutouts visible to training.
#
# WITHOUT THIS THE RECOVERY IS INERT. all_trainable_refs selects from
# reference_assets by file_path, so repaired PNGs in images/recovered/entity
# are invisible to the trainer - and the originals are still trainable and
# still point at the versions with the backdrop and the floating litter. A
# training run started after the recovery consumes what the recovery removed.
#
# Writes: inserts one reference per cutout and retires its original. Snapshot
# reference_assets first. test-register-cutouts proves the shape on a throwaway
# database.
register-entity-cutouts:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		$(VERDICTS_MOUNT) --entrypoint python sprite-worker \
		/app/scripts/recover-grid-refs.py --dir /app/images \
		--grid-list /app/images/_audit/grid483.txt \
		--out /app/images/recovered/entity $(VERDICTS_ARG) \
		--images-dir /app/images --register

# Does --register put the cutouts where training will see them?
# Builds a throwaway database from production's schema; production is read-only.
test-register-cutouts:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) run --rm \
		--entrypoint python sprite-worker \
		/app/scripts/test-register-cutouts.py

# --- the high-quality lane (engine="comfyui-hq") -------------------------
#
# Off by default: `profiles: ["hq"]` keeps the service stopped unless asked
# for, which is also exactly when the API answers 422 engine_unavailable.

hq-up:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) --profile hq \
		up -d comfyui
	@echo "ComfyUI starting. It loads no model until a render arrives;"
	@echo "check with: make hq-health"

hq-down:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) --profile hq \
		stop comfyui

hq-logs:
	docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE) --profile hq \
		logs --tail 80 -f comfyui

# Answers the two questions the 422 is built on - are the weights there, is
# the server up - from the worker's point of view, which is the one that
# decides. Reports the pinned versions the image actually got.
# Asks the RUNNING worker, via `docker exec`, NOT `compose run`.
#
# `compose run` starts a FRESH container from the current compose file, so it
# sees mounts the running worker may not have. That disagreement is not
# hypothetical: this target reported AVAILABLE while the live worker - started
# before /models-hq was added - could not see a single weight file, and the
# smoke render failed with "4 HQ weight files not on disk" seconds later.
# The question is always "can the process that will run the job see them".
hq-health:
	@docker exec sprite_worker python -c \
		"import sys; sys.path.insert(0,'/app'); import engines; \
r = engines.unavailable_reason('comfyui-hq'); \
print('comfyui-hq (as the RUNNING worker sees it):', \
'AVAILABLE' if r is None else 'unavailable - ' + r)" \
		2>/dev/null || echo "sprite_worker is not running"
	@-docker exec comfyui_hq sh -c \
		'echo "comfyui  $$(cat /opt/comfyui.sha 2>/dev/null)"; \
		 echo "gguf     $$(cat /opt/comfyui-gguf.sha 2>/dev/null)"' \
		2>/dev/null || echo "(container not running)"
