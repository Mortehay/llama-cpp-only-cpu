"""A CPU-only brain for small text jobs that must not wait for the GPU.

WHY. Every brain call through `text.run_text` is a gateway model on the card:
while a sheet build, a Wan run or a `gpu-run` hold owns the GPU, a request
for an entity prompt is refused with 503 "GPU busy" - for a ~60-token answer.
This runs llama-server as a child of the API process instead, which has no
GPU at all (the `sprite-generator` container is not given the card), so it
cannot compete with the conveyor and needs neither the gateway nor the solo
worker (which a sheet job would occupy for hours).

WHAT IT COSTS. RAM and CPU, never VRAM. Qwen3-VL-8B Q4_K_M is a 5 GB mmap,
measured 2026-12-14 on the Ryzen 5 5500 at 6 threads: 26 s cold load,
~33 tok/s prompt, ~4.4 tok/s decode, ~11 s for one entity prompt. It exits
after `BRAIN_CPU_IDLE_S` so it does not sit on RAM the 35B brain's 20 GiB
preflight needs.

Only short answers belong here. Anything long (world specs) stays on the GPU
brain, where decode is ~4x faster.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request

from brain_engine import BIN, LIBS, BrainError

logger = logging.getLogger(__name__)

MODELS = os.environ.get("MODELS_DIR_IN_CONTAINER", "/models")
PATH = os.environ.get(
    "BRAIN_CPU_PATH",
    f"{MODELS}/image-gguf/qwen-image-2.1/Qwen3VL-8B-Instruct-Q4_K_M.gguf")
NAME = os.environ.get("BRAIN_CPU_NAME", "qwen3-vl-8b-cpu")
# Not brain_engine's 8099: that one lives in the worker container, but a
# distinct port keeps the two apart in logs and if they ever share a netns.
PORT = int(os.environ.get("BRAIN_CPU_PORT", "8098"))
CTX = int(os.environ.get("BRAIN_CPU_CTX", "4096"))
# Physical cores: llama.cpp decode gains nothing from SMT siblings.
THREADS = int(os.environ.get("BRAIN_CPU_THREADS", str(max(1, (os.cpu_count() or 4) // 2))))
READY_S = float(os.environ.get("BRAIN_CPU_READY_S", "180"))
REQUEST_S = float(os.environ.get("BRAIN_CPU_REQUEST_S", "180"))
IDLE_S = float(os.environ.get("BRAIN_CPU_IDLE_S", "300"))
# The weights are mmapped, so this is the working set, not the file size.
MIN_RAM_GIB = float(os.environ.get("BRAIN_CPU_MIN_RAM_GIB", "3"))
# uvicorn --reload replaces the API process and orphans its child; the next
# process reads this to stop the orphan before binding the port again.
PIDFILE = f"/tmp/brain-cpu-{PORT}.pid"
LOG = f"/tmp/brain-cpu-{PORT}.log"

_lock = threading.Lock()  # one request at a time; llama-server runs --parallel 1
_srv: dict = {"proc": None, "timer": None, "unreported_load_s": 0.0}


def _alive() -> bool:
    p = _srv["proc"]
    return p is not None and p.poll() is None


def stop(reason: str) -> None:
    p, t = _srv["proc"], _srv["timer"]
    _srv.update(proc=None, timer=None)
    if t:
        t.cancel()
    if p is not None and p.poll() is None:
        logger.info("brain-cpu: stopping (%s)", reason)
        p.terminate()
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    try:
        os.unlink(PIDFILE)
    except OSError:
        pass


def _stop_idle() -> None:
    # The timer thread must not stop the child mid-request.
    with _lock:
        stop(f"idle {IDLE_S:.0f}s")


def _arm_idle_timer() -> None:
    if _srv["timer"]:
        _srv["timer"].cancel()
    t = threading.Timer(IDLE_S, _stop_idle)
    t.daemon = True
    t.start()
    _srv["timer"] = t


def _kill_orphan() -> None:
    try:
        pid = int(open(PIDFILE).read().strip())
        cmd = open(f"/proc/{pid}/cmdline", "rb").read()
    except (OSError, ValueError):
        return
    if b"llama-server" in cmd:
        logger.info("brain-cpu: stopping orphan llama-server pid %d", pid)
        try:
            os.kill(pid, signal.SIGTERM)
            for _ in range(30):
                os.kill(pid, 0)
                time.sleep(0.5)
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _get(path: str) -> int:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=2) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:
        return 0


def _log_tail(n: int = 6) -> str:
    try:
        with open(LOG, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 4000))
            return " | ".join(f.read().decode("utf-8", "replace").splitlines()[-n:])
    except OSError:
        return ""


def _ensure() -> None:
    if _alive():
        return
    stop("restarting")
    _kill_orphan()
    if not os.path.exists(PATH):
        raise BrainError("unavailable", f"CPU brain: {PATH} not on disk (make provision)")
    try:
        with open("/proc/meminfo") as f:
            avail = next(int(x.split()[1]) * 1024 for x in f if x.startswith("MemAvailable:"))
        if avail < MIN_RAM_GIB * 1024 ** 3:
            raise BrainError("unavailable", (
                f"CPU brain: {avail / 1024 ** 3:.1f} GiB RAM available, "
                f"needs {MIN_RAM_GIB:.0f} GiB"))
    except (OSError, StopIteration):
        pass
    cmd = [BIN, "--host", "127.0.0.1", "--port", str(PORT), "-m", PATH,
           "-c", str(CTX), "--jinja", "-ngl", "0", "--threads", str(THREADS),
           "--parallel", "1", "--no-webui"]
    started = time.time()
    with open(LOG, "wb") as out:
        # CUDA_VISIBLE_DEVICES="" so this can never touch a card, even if the
        # container is one day given one.
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT,
                                env={**os.environ, "LD_LIBRARY_PATH": LIBS,
                                     "CUDA_VISIBLE_DEVICES": ""})
    _srv["proc"] = proc
    with open(PIDFILE, "w") as f:
        f.write(str(proc.pid))
    while time.time() - started < READY_S:
        if proc.poll() is not None:
            tail = _log_tail()
            stop("exited during load")
            raise BrainError("failed", f"CPU brain exited while loading: {tail}")
        if _get("/health") == 200:
            _srv["unreported_load_s"] = round(time.time() - started, 1)
            logger.info("brain-cpu: %s ready in %.1fs", NAME, _srv["unreported_load_s"])
            return
        time.sleep(0.5)
    tail = _log_tail()
    stop(f"not ready within {READY_S:.0f}s")
    raise BrainError("failed", f"CPU brain not ready within {READY_S:.0f}s: {tail}")


def complete(messages: list[dict], *, schema: dict | None = None,
             temperature: float = 0.7, max_tokens: int = 512) -> dict:
    """Same return shape as brain_engine.complete. Raises BrainError.
    Blocking: call it from a threadpool, not the event loop."""
    with _lock:
        _ensure()
        load_s, _srv["unreported_load_s"] = _srv["unreported_load_s"], 0.0
        body = {"messages": messages, "temperature": float(temperature),
                "max_tokens": int(max_tokens),
                "chat_template_kwargs": {"enable_thinking": False}}
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "out", "strict": True, "schema": schema}}
        req = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/v1/chat/completions",
            data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_S) as r:
                data = json.load(r)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            if e.code == 400 and schema is not None:
                raise BrainError("unsupported_schema", f"the brain cannot use this schema: {detail}")
            raise BrainError("failed", f"CPU brain HTTP {e.code}: {detail}")
        except Exception as e:
            tail = _log_tail()
            if not _alive():
                stop("died mid-request")
            raise BrainError("failed", f"CPU brain request failed: {e} {tail}".strip())
        finally:
            _arm_idle_timer()

    choice = (data.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content") or ""
    finish = choice.get("finish_reason")
    out = {"text": text, "finish_reason": finish, "usage": data.get("usage", {}),
           "model": NAME,
           "timings": {"load_s": load_s, "generate_s": round(time.time() - t0, 2),
                       "decode_tok_s": round((data.get("timings") or {})
                                             .get("predicted_per_second", 0), 1)}}
    if schema is not None:
        if finish == "length":
            raise BrainError("truncated", f"the answer hit max_tokens={max_tokens}")
        try:
            out["json"] = json.loads(text)
        except ValueError as e:
            raise BrainError("failed", f"grammar-constrained output did not parse: {e}")
    return out
