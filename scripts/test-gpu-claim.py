#!/usr/bin/env python3
"""GPU work outside the queue must be registered: rules, plumbing, and a guard.

WHY. On 2026-11-09 a 3 h spike ran build-sheet.py by `docker exec` while the
gateway and the Activity tab both said the GPU was idle - and a job submitted
from the admin UI in that window would have shared the 12 GB card with it.
`gpu_claim` (a hold in the gateway + a ledger row) and the worker's nvidia-smi
sample are the fix; this keeps them honest.

  1. model_gateway rules with a hold: everything defers, sync callers get a
     Retry-After, and the idle banner's states (pure, no Redis).
  2. Nesting: a process that already owns the card never takes a hold of its
     own - via GPU_CLAIMED_BY, or via the hold's pid being an ancestor. Getting
     this wrong deadlocks a job on its own child.
  3. job_runner.run_stage marks every conveyor stage as owning the card.
  4. The hold's Redis scripts, against the real Redis on a THROWAWAY key, if
     Redis is reachable (skipped otherwise, and says so).
  5. A static guard: every scripts/*.py that touches the GPU must use
     gpu_claim, or be on the frozen ALLOW list below with a reason. The list
     may only shrink - an entry that no longer touches the GPU, or now claims,
     fails until it is removed.

Run: make test-gpu-claim
"""

import os
import re
import sys
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/app")
sys.path.insert(0, os.path.join(HERE, "..", "src", "sprite_generator"))

import gpu_claim  # noqa: E402
import job_runner  # noqa: E402
import model_gateway as g  # noqa: E402

failures = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f" - {detail}" if detail else ""))
    if not ok:
        failures.append(name)


# --- 1. rules ---------------------------------------------------------------

NOW = 10_000.0
HOLD = {"token": "t", "label": "refsize-spike", "owner": "operator",
        "since": NOW - 60, "progress": "run 3/12"}
ACTIVE = {"model": g.QWEN_EDIT, "pinned": False, "since": NOW - 900,
          "last_activity": NOW}

a, why = g.decide(g.QWEN_EDIT, "t1", ACTIVE, {}, NOW, hold=HOLD)
check("hold defers a job for the ACTIVE model", a == "defer", why)
check("the reason names the holder and its progress",
      "refsize-spike" in (why or "") and "run 3/12" in (why or ""), why)
check("hold defers a job for another model",
      g.decide("sdxl", "t1", ACTIVE, {}, NOW, hold=HOLD)[0] == "defer")
check("hold defers when nothing is active yet",
      g.decide("sdxl", "t1", None, {}, NOW, hold=HOLD)[0] == "defer")
check("no hold -> the old rules (active model runs)",
      g.decide(g.QWEN_EDIT, "t1", ACTIVE, {}, NOW)[0] == "run")
check("sync callers are told to retry in 30 s during a hold",
      g.retry_after_s(ACTIVE, NOW, hold=HOLD) == 30)

S = lambda util, age=1, used=7000: {"used_mb": used, "util": util,  # noqa: E731
                                    "util_peak": util, "at": NOW - age}
st = lambda gpu, hold=None, pending=None: g.gpu_state(  # noqa: E731
    gpu, hold, pending or {}, NOW, busy_util=30, max_age_s=30)["state"]
check("banner: a hold is 'held'", st(S(92), HOLD) == "held")
check("banner: a running gated job is 'working'",
      st(S(92), None, {"x": {"running": True}}) == "working")
check("banner: busy hardware, nothing registered -> busy_unregistered",
      st(S(92)) == "busy_unregistered")
check("banner: a WARM idle pipeline (7 GB, 3%) is idle, not busy",
      st(S(3, used=7000)) == "idle")
check("banner: no sample is 'unknown', never idle", st(None) == "unknown")
check("banner: a stale sample is 'unknown', never idle",
      st(S(0, age=120)) == "unknown")
check("banner: a queued-but-not-running job does not make it 'working'",
      st(S(2), None, {"x": {"running": False}}) == "idle")

# --- 2. nesting -------------------------------------------------------------

os.environ[gpu_claim.ENV_VAR] = "job:test"
try:
    with gpu_claim.claim("nested") as c:
        check("GPU_CLAIMED_BY set -> claim is a no-op (no Redis, no row)",
              c.token is None and c.gen_id is None)
finally:
    os.environ.pop(gpu_claim.ENV_VAR, None)

check("_is_ancestor: this process", gpu_claim._is_ancestor(os.getpid()))
# The real case: a CHILD (here, through a shell, so a grandchild) recognises
# this process as its ancestor. Not os.getppid() here - under
# `docker compose run` this test is PID 1 and its parent is pid 0.
import subprocess  # noqa: E402
_probe = subprocess.run(
    ["sh", "-c", f"{sys.executable} -c \"import sys; sys.path[:0] = "
                 f"{sys.path[:2]!r}; import gpu_claim; "
                 f"print(gpu_claim._is_ancestor({os.getpid()}))\""],
    capture_output=True, text=True)
check("_is_ancestor: a grandchild sees this process as its ancestor",
      _probe.stdout.strip() == "True", _probe.stdout + _probe.stderr)
check("_is_ancestor: an unrelated pid is not",
      not gpu_claim._is_ancestor(2 ** 22 + 7))
check("_is_ancestor: junk is not", not gpu_claim._is_ancestor("x"))

# --- 3. conveyor stages own the card ----------------------------------------

os.environ.pop(gpu_claim.ENV_VAR, None)
rc, tail = job_runner.run_stage(
    [sys.executable, "-c",
     "import os; print('CLAIM=' + os.environ.get('GPU_CLAIMED_BY', ''))"],
    "unit-test", 0, 1)
check("run_stage gives the stage GPU_CLAIMED_BY=job:<id>",
      rc == 0 and "CLAIM=job:unit-test" in tail, tail)
rc, tail = job_runner.run_stage(
    [sys.executable, "-c",
     "import os; print('CLAIM=' + os.environ.get('GPU_CLAIMED_BY', ''))"],
    "unit-test", 0, 1, env={"PATH": os.environ.get("PATH", "")})
check("...even when the caller passes its own env",
      "CLAIM=job:unit-test" in tail, tail)

# --- 4. the hold, live, on a throwaway key ----------------------------------

real_key = g.HOLD_KEY
try:
    g._r.ping()
    redis_up = True
except Exception as e:  # noqa: BLE001
    redis_up = False
    print(f"skip live hold checks - Redis unreachable ({e})")
if redis_up:
    g.HOLD_KEY = f"gw:hold:test:{uuid.uuid4().hex}"
    try:
        mine = {"token": "A", "label": "x", "since": NOW}
        theirs = {"token": "B", "label": "y", "since": NOW}
        check("acquire on a free card", g.acquire_hold(mine, ttl_s=30))
        check("a second holder is refused (SET NX)",
              not g.acquire_hold(theirs, ttl_s=30))
        check("the holder can refresh", g.refresh_hold(
            {**mine, "progress": "p"}, ttl_s=30))
        check("refresh is visible", (g.get_hold() or {}).get("progress") == "p")
        check("another token cannot refresh", not g.refresh_hold(theirs, 30))
        check("another token cannot release", not g.release_hold("B"))
        check("the holder releases", g.release_hold("A"))
        check("released means free", g.get_hold() is None)
        check("a lost hold cannot be refreshed back into existence",
              not g.refresh_hold(mine, 30))
    finally:
        g._r.delete(g.HOLD_KEY)
        g.HOLD_KEY = real_key

# --- 4b. a deferral must be able to outlast a hold ---------------------------

# Celery reads `retry(max_retries=None)` as "the task's default" (3), not
# "forever", so a job deferred behind a hold died after 15 s instead of
# queueing. The gateway's retry must name an explicit, large bound.
# Beside model_gateway, wherever that resolved: /app in the container,
# src/sprite_generator in a checkout.
_tasks_src = open(os.path.join(os.path.dirname(os.path.abspath(g.__file__)),
                               "tasks.py"), encoding="utf-8").read()
_gw_retry = re.search(r"raise task\.retry\(countdown=model_gateway\.RECHECK_S,"
                      r"(.*?)\)\)?\n", _tasks_src, re.S)
check("the gateway's deferral retry exists",
      _gw_retry is not None)
check("...and does not pass max_retries=None (Celery: that means 3)",
      bool(_gw_retry) and "max_retries=None" not in _gw_retry.group(0)
      and "PENDING_MAX_AGE_S" in _gw_retry.group(0),
      _gw_retry.group(0).strip() if _gw_retry else "")
check("the bound covers a 12 h hold (>= 1000 retries)",
      g.PENDING_MAX_AGE_S // max(1, g.RECHECK_S) >= 1000)

# --- 5. the guard -----------------------------------------------------------

# Touches the GPU: a CUDA call, a model load, or an import of a module that
# loads one. Over-matching is fine - that is what ALLOW is for; missing a real
# GPU script is not.
GPU = re.compile(
    r"torch\.cuda|\.cuda\(|\.to\(\s*['\"]cuda|device\s*=\s*['\"]cuda|"
    r"denoise_cells\(|denoise_only\(|cut_out\(|"
    r"enable_(model|sequential)_cpu_offload|enable_group_offload|"
    r"get_sd_pipeline\(|turnaround_cells\(|"
    r"^\s*(import|from) (torch|qwen_edit|cutout|sheet_qc|tasks|comfy_client|"
    r"audio_engine|brain_engine)\b", re.M)

# Do not add to this to make the test pass - use gpu_claim. The ONLY entries
# allowed are scripts that genuinely never touch the card (CPU-only tests
# that import a GPU module for a pure helper) or that a gated task launches.
# Each entry says which.
ALLOW = {
    "acestep-generate.py": "launched by the gated audio task (owns the card)",
    "train-lora.py": "launched by the gated train_lora_job (owns the card)",
    "check-gpu-health.py": "diagnostic; must run BESIDE work, incl. a wedge",
    "inspect-embeds.py": "CPU only: torch.load of an embeds file",
    "smoke-map-resolve.py": "CPU only: the pure half of the prop resolver",
    "test-brain-vision.py": "CPU only: starts no brain",
    "test-model-gateway.py": "CPU only: gateway rules",
    "test-offload-placement.py": "CPU only: placement rule vs declarations",
    "test-ref-size.py": "CPU only: patches a diffusers constant, no CUDA",
    "test-one-shot.py": "CPU only: pose selection + sheet_qc.failures",
    "test-text-contract.py": "CPU only: text contract",
    "test-transparency-rewrite.py": "CPU only: prompt rewriting",
    "validate-actions.py": "CPU only: pose/prompt consistency (tokenizer)",
}

scripts_dir = HERE
seen = set()
for name in sorted(os.listdir(scripts_dir)):
    if not name.endswith(".py") or name == os.path.basename(__file__):
        continue
    with open(os.path.join(scripts_dir, name), encoding="utf-8",
              errors="replace") as f:
        text = f.read()
    touches = bool(GPU.search(text))
    claims = "gpu_claim" in text
    if name in ALLOW:
        seen.add(name)
        if not touches:
            check(f"guard: {name} no longer touches the GPU - drop it from "
                  f"ALLOW", False)
        elif claims:
            check(f"guard: {name} claims now - drop it from ALLOW", False)
        continue
    if touches and not claims:
        check(f"guard: {name} touches the GPU without gpu_claim "
              f"(wrap its __main__ in `with gpu_claim.claim(...)`)", False)
for name in sorted(set(ALLOW) - seen):
    check(f"guard: ALLOW names {name}, which does not exist - drop it", False)
check("guard: build-sheet.py claims when run by hand",
      "gpu_claim" in open(os.path.join(scripts_dir, "build-sheet.py"),
                          encoding="utf-8").read())
check("guard: score-sheet.py claims (BiRefNet on the card)",
      "gpu_claim" in open(os.path.join(scripts_dir, "score-sheet.py"),
                          encoding="utf-8").read())

# --- gpu-run CLI ------------------------------------------------------------

import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location(
    "gpu_run", os.path.join(scripts_dir, "gpu-run.py"))
gpu_run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpu_run)
check("gpu-run refuses a command without `--`", gpu_run.main(["ls"]) == 2)

print()
if failures:
    print(f"{len(failures)} FAILED")
    sys.exit(1)
print("ALL OK")
