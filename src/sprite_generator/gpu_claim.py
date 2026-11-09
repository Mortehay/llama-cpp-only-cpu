"""Register GPU work that is not a Celery task: probes, spikes, hand-run stages.

WHY. The gateway (model_gateway.py) and the Activity tab only know about work
that came through the API or the queue. A script started with `docker exec` -
a benchmark, a spike, a hand-run `build-sheet.py` stage - used the card while
both said "Nothing queued or running - the GPU is idle". Found 2026-11-09
during a 3 h reference-size spike. Worse than a wrong banner: a job submitted
from the admin UI during that window would have landed on the card BESIDE the
script, which is the wedge the gateway exists to prevent.

WHAT A CLAIM DOES, in order:
  1. Takes a HOLD in Redis (model_gateway.acquire_hold, SET NX + TTL). While
     it exists every gated task defers - a job submitted now QUEUES - and the
     sync facades answer 503 + Retry-After.
  2. Waits for any gated task that was ALREADY running to finish. A running
     job is never interrupted, the same rule as a model switch.
  3. Asks the worker to empty the card (`tasks.release_card_task`), so the
     script starts on the card it will measure as free rather than beside a
     warm pipeline.
  4. Writes a running row to the `generations` ledger (route
     `internal:gpu-run:<label>`), which Activity already lists as source
     "internal". `progress()` updates it.
  5. On exit, closes the row done / failed / cancelled and releases the hold.
     A heartbeat thread refreshes the hold every HOLD_TTL_S / 4, so a KILLED
     script frees the card within HOLD_TTL_S; the worker's sampler then marks
     its orphaned row failed (`sweep_stale`).

FAILS CLOSED. If Redis or the database is unreachable, `claim` raises rather
than letting the script run unregistered - running unregistered is the defect.

NESTING. A process whose environment carries `GPU_CLAIMED_BY` already owns the
card - set by job_runner.run_stage for conveyor stages, and by `claim` itself
for its children - so a nested `claim` is a no-op. That is what lets
build-sheet.py claim when run by hand and NOT claim when the conveyor runs it.

Use:
    with gpu_claim.claim("refsize-spike", owner="operator") as c:
        ...
        c.progress("run 3/12", pct=25)

or from a shell, for any command:
    python /app/scripts/gpu-run.py --label refsize-spike -- python probe.py
"""

from __future__ import annotations

import json
import logging
import os
import socket
import sys
import threading
import time
import uuid
from contextlib import contextmanager

logger = logging.getLogger(__name__)

ENV_VAR = "GPU_CLAIMED_BY"
ROUTE_PREFIX = "internal:gpu-run:"
# How long a claim waits for the card (another hold, or a running job) before
# giving up. Generous: a sheet build ahead of you can take hours, and giving up
# is the caller's choice (wait_s=0 to fail fast).
DEFAULT_WAIT_S = int(os.environ.get("GPU_CLAIM_WAIT_S", str(6 * 3600)))
# How long to wait for the worker to empty the card. A worker busy with a
# deferred task's retry answers within a few seconds; one that is down never
# does, and then the card is empty anyway.
RELEASE_WAIT_S = 180
# Ledger writes from progress() are throttled to one per this many seconds.
PROGRESS_WRITE_S = 5.0


class ClaimRefused(RuntimeError):
    """The card could not be claimed (held, busy past the wait, or no Redis)."""


class _Claim:
    def __init__(self, state: dict, gen_id: str | None):
        self.state = state
        self.gen_id = gen_id
        self.token = state["token"]
        self._last_write = 0.0
        self.lost = False

    def progress(self, msg: str, pct: int | None = None) -> None:
        """Show where the work is, in Activity and in the hold."""
        self.state["progress"] = msg[:200]
        if pct is not None:
            self.state["pct"] = int(pct)
        now = time.time()
        if now - self._last_write >= PROGRESS_WRITE_S:
            self._last_write = now
            _ledger_progress(self.gen_id, self.state)


class _NoClaim:
    """Returned when the caller already owns the card (GPU_CLAIMED_BY)."""
    token = None
    gen_id = None
    lost = False

    def progress(self, msg: str, pct: int | None = None) -> None:
        pass


def default_owner() -> str:
    return (os.environ.get("GPU_CLAIM_OWNER")
            or f"operator@{socket.gethostname()}")


# --- ledger -----------------------------------------------------------------

def _connect():
    import job_runner
    return job_runner._connect()


def _ledger_open(gen_id: str, state: dict, kind: str) -> None:
    with _connect() as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO generations (id, kind, name, status, route, prompt, "
            "  model, principal_name, params) "
            "VALUES (%s, %s, %s, 'running', %s, %s, %s, %s, %s)",
            (gen_id, kind, state["label"][:120],
             (ROUTE_PREFIX + state["label"])[:200],
             state.get("title") or state["label"],
             state.get("model"), state["owner"][:200],
             json.dumps({"claim_token": state["token"],
                         "pid": state["pid"], "host": state["host"],
                         "cmd": state.get("cmd"), "progress": None})))


def _ledger_progress(gen_id: str | None, state: dict) -> None:
    if not gen_id:
        return
    try:
        with _connect() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE generations SET params = params || %s::jsonb "
                "WHERE id = %s AND status = 'running'",
                (json.dumps({"progress": {"msg": state.get("progress"),
                                          "pct": state.get("pct")}}),
                 gen_id))
    except Exception as e:  # noqa: BLE001 - progress must not kill the work
        logger.warning("gpu_claim: could not write progress: %s", e)


def _ledger_close(gen_id: str | None, status: str, error: str | None,
                  started: float) -> None:
    if not gen_id:
        return
    try:
        with _connect() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE generations SET status = %s, error = %s, "
                "  finished_at = now(), duration_ms = %s "
                "WHERE id = %s AND status = 'running'",
                (status, error, int((time.time() - started) * 1000), gen_id))
    except Exception as e:  # noqa: BLE001
        logger.warning("gpu_claim: could not close ledger row %s: %s",
                       gen_id, e)


def sweep_stale() -> int:
    """Fail claim rows whose holder died without releasing.

    A row is orphaned when it is still `running` but its token no longer
    holds the card. The 2-minute grace covers a claim between writing its row
    and the first heartbeat. Called by the worker's GPU sampler once a minute.
    """
    import model_gateway
    hold = model_gateway.get_hold() or {}
    token = hold.get("token") or ""
    try:
        with _connect() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE generations SET status = 'failed', finished_at = now(), "
                "  error = 'claim lost: the process holding the GPU stopped "
                "without releasing it (killed, or its heartbeat stalled)' "
                "WHERE status = 'running' AND route LIKE %s "
                "  AND coalesce(params->>'claim_token', '') <> %s "
                "  AND created_at < now() - interval '2 minutes'",
                (ROUTE_PREFIX + "%", token))
            return cur.rowcount
    except Exception as e:  # noqa: BLE001
        logger.debug("gpu_claim: sweep failed: %s", e)
        return 0


# --- the worker -------------------------------------------------------------

def _release_card(label: str, log) -> None:
    """Ask the worker to drop its resident models. Best effort."""
    try:
        from celery import Celery
        app = Celery("gpu_claim", broker=os.environ.get("REDIS_URL"),
                     backend=os.environ.get("REDIS_URL"))
        res = app.send_task("tasks.release_card_task", args=[label])
        res.get(timeout=RELEASE_WAIT_S)
        log(f"gpu_claim: worker released the card for {label}")
    except Exception as e:  # noqa: BLE001
        log(f"gpu_claim: WARNING - the worker did not confirm releasing the "
            f"card ({e}). If it is down the card is empty anyway; if not, "
            f"a warm model may still be resident.")


def _is_ancestor(pid) -> bool:
    """Is `pid` this process or one of its parents (same PID namespace)?

    The backstop for nesting: a caller that builds its child's environment
    from scratch drops GPU_CLAIMED_BY, and the child would then wait forever
    on its own parent's hold. Reading /proc catches that without trusting the
    environment. Linux only; anywhere else it answers False.
    """
    try:
        pid, cur = int(pid), os.getpid()
    except (TypeError, ValueError):
        return False
    for _ in range(64):
        if cur == pid:
            return True
        if cur <= 1:
            return False
        try:
            with open(f"/proc/{cur}/stat") as f:
                # Field 4 is the ppid; the name in field 2 may contain spaces,
                # so split after its closing parenthesis.
                cur = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            return False
    return False


def _running_jobs(model_gateway) -> list:
    return [p for p in model_gateway.get_pending().values() if p.get("running")]


# --- the claim --------------------------------------------------------------

@contextmanager
def claim(label: str, *, model: str | None = None, owner: str | None = None,
          kind: str = "probe", title: str | None = None, cmd: str | None = None,
          wait_s: int | None = None, free_card: bool = True,
          wait_for_jobs: bool = True, log=None):
    """Hold the GPU for the duration of the block. See the module docstring."""
    log = log or (lambda m: print(m, file=sys.stderr, flush=True))
    if os.environ.get(ENV_VAR):
        # Already inside a claim or a conveyor stage: the card is ours.
        yield _NoClaim()
        return

    import model_gateway
    try:
        current = model_gateway.get_hold() or {}
    except Exception:  # noqa: BLE001 - acquire below fails closed anyway
        current = {}
    if current and current.get("host") == socket.gethostname() \
            and _is_ancestor(current.get("pid")):
        # Our own parent holds the card; it just did not pass the variable.
        yield _NoClaim()
        return
    wait_s = DEFAULT_WAIT_S if wait_s is None else wait_s
    state = {"token": uuid.uuid4().hex, "label": label,
             "owner": owner or default_owner(), "model": model,
             "title": title, "cmd": cmd, "pid": os.getpid(),
             "host": socket.gethostname(), "since": time.time(),
             "progress": "waiting for the card"}

    deadline = time.time() + wait_s
    # 1. The hold. Fails closed on a Redis error (acquire_hold raises).
    try:
        while not model_gateway.acquire_hold(state):
            other = model_gateway.get_hold() or {}
            if time.time() > deadline:
                raise ClaimRefused(
                    f"the GPU is held by {other.get('label')} "
                    f"({other.get('owner')}) and the wait ran out")
            log(f"gpu_claim: waiting - {model_gateway.hold_reason(other)}")
            time.sleep(10)
    except ClaimRefused:
        raise
    except Exception as e:
        raise ClaimRefused(f"could not register with the gateway ({e}); "
                           f"refusing to run unregistered") from e

    stop = threading.Event()
    handle = _Claim(state, None)

    def _heartbeat():
        while not stop.wait(max(5, model_gateway.HOLD_TTL_S // 4)):
            if not model_gateway.refresh_hold(state):
                handle.lost = True
                log("gpu_claim: WARNING - the hold was LOST (expired or "
                    "taken). Jobs may now start beside this work.")
                return

    beat = threading.Thread(target=_heartbeat, name="gpu-claim-heartbeat",
                            daemon=True)
    beat.start()
    started = time.time()
    status, error = "failed", None
    prev_env = os.environ.get(ENV_VAR)
    try:
        # 2. A job already on the card finishes first. `wait_for_jobs=False`
        # exists for a STALE running entry (a task that died without its
        # postrun signal) - never to cut in front of a live job.
        while wait_for_jobs and (running := _running_jobs(model_gateway)):
            if time.time() > deadline:
                raise ClaimRefused("a gated job is still running and the "
                                   "wait ran out")
            log(f"gpu_claim: waiting for {len(running)} running job(s) to "
                f"finish ({', '.join(str(p.get('task')) for p in running)}); "
                f"new jobs are held")
            time.sleep(10)
        # 3. Empty the card.
        if free_card:
            _release_card(label, log)
        # 4. The ledger row. Fails closed: no row, no run.
        gen_id = str(uuid.uuid4())
        try:
            _ledger_open(gen_id, state, kind)
        except Exception as e:
            raise ClaimRefused(f"could not write the Activity ledger row "
                               f"({e}); refusing to run unregistered") from e
        handle.gen_id = gen_id
        state["progress"] = "running"
        model_gateway.refresh_hold(state)
        os.environ[ENV_VAR] = state["token"]
        log(f"gpu_claim: holding the GPU as {label!r} (ledger {gen_id[:8]})")
        yield handle
        status = "done"
    except SystemExit as e:
        # `with claim(...): sys.exit(main())` is the usual shape, so exit 0
        # is a success, not an exception.
        if e.code in (0, None):
            status = "done"
        else:
            error = f"exit {e.code}"
        raise
    except KeyboardInterrupt:
        status, error = "cancelled", "interrupted"
        raise
    except ClaimRefused as e:
        status, error = "cancelled", str(e)
        raise
    except BaseException as e:
        error = f"{type(e).__name__}: {e}"[:500]
        raise
    finally:
        stop.set()
        if prev_env is None:
            os.environ.pop(ENV_VAR, None)
        else:
            os.environ[ENV_VAR] = prev_env
        _ledger_close(handle.gen_id, status, error, started)
        model_gateway.release_hold(state["token"])
        log(f"gpu_claim: released the GPU ({status})")
