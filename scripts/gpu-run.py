#!/usr/bin/env python3
"""Run any command as registered GPU work: visible in Activity, held in the
gateway, so a job submitted meanwhile queues instead of sharing the card.

Run INSIDE the worker container (it needs the worker's Redis, database and
/app modules):

    docker exec sprite_worker python /app/scripts/gpu-run.py \
        --label refsize-spike -- python /app/scripts/probe-foo.py --x 1

or `make gpu-run LABEL=refsize-spike CMD="python /app/scripts/probe-foo.py"`.

Progress shown in Activity is read off the command's output: a
`denoised N/M` line (the conveyor's per-cell line) becomes a percentage, and
any other line becomes the progress message, throttled. The exit code is the
command's own. See src/sprite_generator/gpu_claim.py for what a claim does.
"""

import argparse
import os
import shlex
import subprocess
import sys

sys.path.insert(0, "/app")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src",
                                "sprite_generator"))

import gpu_claim  # noqa: E402
import job_runner  # noqa: E402


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        print("usage: gpu-run.py [options] -- COMMAND [ARGS...]",
              file=sys.stderr)
        return 2
    cut = argv.index("--")
    opts, cmd = argv[:cut], argv[cut + 1:]
    p = argparse.ArgumentParser(prog="gpu-run.py")
    p.add_argument("--label", default=None,
                   help="what Activity calls this (default: the command)")
    p.add_argument("--model", default=None,
                   help="the model it uses, for the Activity model column")
    p.add_argument("--owner", default=None,
                   help="who ran it (default: $GPU_CLAIM_OWNER or "
                        "operator@<host>)")
    p.add_argument("--kind", default="probe")
    p.add_argument("--wait-s", type=int, default=None,
                   help="give up after this long waiting for the card")
    p.add_argument("--keep-card", action="store_true",
                   help="do not ask the worker to empty the card first")
    p.add_argument("--no-wait-jobs", action="store_true",
                   help="do not wait for a 'running' gated job - ONLY for a "
                        "stale entry left by a dead task")
    a = p.parse_args(opts)
    if not cmd:
        p.error("no command after --")

    label = a.label or os.path.basename(cmd[1] if cmd[0].startswith("python")
                                        and len(cmd) > 1 else cmd[0])
    shown = " ".join(shlex.quote(c) for c in cmd)
    try:
        with gpu_claim.claim(label, model=a.model, owner=a.owner, kind=a.kind,
                             title=f"{label}: {shown}"[:300], cmd=shown,
                             wait_s=a.wait_s, free_card=not a.keep_card,
                             wait_for_jobs=not a.no_wait_jobs) as c:
            # The child inherits GPU_CLAIMED_BY from os.environ (set by the
            # claim), so a build-sheet.py inside does not claim again.
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True,
                                    bufsize=1)
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                text = line.strip()
                if not text:
                    continue
                m = job_runner.CELL_RE.search(text)
                if m:
                    n, total = int(m.group(1)), int(m.group(2))
                    c.progress(f"cell {n}/{total}",
                               pct=int(100 * n / max(total, 1)))
                elif "%|" not in text:   # skip tqdm bars, keep real lines
                    c.progress(text[:200])
            rc = proc.wait()
            if rc != 0:
                # Raise so the claim records `failed`; the rc is still ours.
                raise RuntimeError(f"command exited {rc}")
            return 0
    except gpu_claim.ClaimRefused as e:
        print(f"gpu-run: NOT RUN - {e}", file=sys.stderr)
        return 75  # EX_TEMPFAIL: try again later
    except RuntimeError as e:
        msg = str(e)
        if msg.startswith("command exited "):
            return int(msg.split()[-1])
        raise


if __name__ == "__main__":
    sys.exit(main())
