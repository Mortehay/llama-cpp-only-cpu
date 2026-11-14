"""Free disk by deleting generated output older than N days.

    GET  /api/assets/cleanup?older_than_days=7&categories=images,sprites,audio
         -> what WOULD go, per category, with sizes. Deletes nothing.
    POST /api/assets/cleanup  {"older_than_days": 7, "categories": [...],
                               "keep_named": true, "confirm": true}
         -> does it.

The routes live in `assets.py`; this module is the decision, kept free of
FastAPI so `scripts/test-asset-cleanup.py` can drive it against a temp dir.

WHERE THE SPACE ACTUALLY IS (measured 2026-11-14)

`images/` held 34 GB, and **30.3 GB of it was 259 `_job_<id>/` work
directories** - the conveyor's scratch, ~490 MB per sheet. The finished sheet
PNG that the gallery shows is a few hundred KB. So the per-item Delete in the
gallery, which unlinks `sheet_path` and `atlas_path`, reclaims almost nothing.
This sweep removes the work directory with the job; that is the point of it.
Audio was 6.7 GB, raw API images 1.4 GB.

Removing `_job_<id>/` ends the sheet's ability to be redrawn
(`POST /api/jobs/{id}/redraw` answers 410). That is the trade
`make prune-job-cache` refused to make implicitly; here a human picks the age
and presses the button, which is the explicit decision that note asks for.

FILE OWNERSHIP IS NOT ONE ROW, ONE FILE - the traps this is built around

* A `redraw` job's `sheet_path` is its PARENT's sheet
  (`sheet_<parent id>.png`), and it writes into the parent's `_job_` dir.
* A `turnaround3d` job's `sheet_path` lives inside ANOTHER job's
  `_job_<id>/t3d/`.
* Jobs chain through `spec.parent_job`, `spec.source_job` and `spec.map_job`,
  and a sheet can name a concept file by basename (`spec.concept_image`).

So the rule is about SURVIVORS, not about candidates: a path is deleted only
if no row that survives the sweep - in any table, any category, hidden or
not - references it; a `_job_<id>/` directory goes only when its own job is
being deleted and no survivor points inside it; and an old job stays while a
surviving job names it as parent/source/map (computed to a fixed point, since
chains are possible).

WHAT IS NEVER A CANDIDATE

* anything not finished: queued/running/cancelling jobs, running ledger rows,
  a `sprite_images` row with neither a file nor an error;
* any file a `reference_assets` row points at (training data; promotion
  copies, but nothing enforces that);
* any row whose id starts with an entry in `cleanup-keep.txt` - the
  measurement baselines `CLAUDE.md` and the probe scripts cite;
* with `keep_named` (the default), any NAMED ledger row or job. Those are
  something2's cache - entities, tiles, maps and sfx it fetches by name.
  Deleting one is not fatal (every name lookup filters `deleted = false`, so
  it regenerates), but it re-spends GPU the next time the game asks;
* anything outside `IMAGES_DIR` / `AUDIO_DIR`, resolved through symlinks.

Rows are SOFT-deleted (`deleted = true`), exactly as the per-item delete
does, so something2 polling an old job id still gets its row. The UPDATE
commits before any unlink: a file removed under a row that then fails to
commit would leave a visible asset pointing at nothing.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import stat
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

logger = logging.getLogger(__name__)

IMAGES_DIR = "/app/images"
AUDIO_DIR = os.environ.get("AUDIO_DIR", "/app/audio")
KEEP_FILE = os.environ.get(
    "CLEANUP_KEEP_FILE",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "cleanup-keep.txt"))

CATEGORIES = ("images", "sprites", "audio")
AUDIO_KINDS = {"music", "ambience", "sfx"}
JOB_TERMINAL = {"done", "failed", "cancelled"}

# Top-level files a job writes next to its sheet, keyed by its id. Tile, map
# and vfx outputs use `id[:12]` (hyphen included); sheets the full id, which
# starts with the same twelve characters, so one glob covers both.
JOB_SIBLING_PREFIXES = ("sheet_", "vfx_", "map_", "tile_")

# A keep entry shorter than this would match by accident (`1` is a prefix of
# every sprite_images id from 1 to 1999...).
MIN_KEEP_PREFIX = 8


@dataclass
class Row:
    table: str                  # image | generation | job
    id: str
    category: str | None        # images | sprites | audio | None (owns nothing)
    at: datetime | None         # when it was generated
    finished: bool
    named: bool = False
    paths: list[str] = field(default_factory=list)
    refs: list[str] = field(default_factory=list)   # job ids this job depends on
    concept: str | None = None  # basename in IMAGES_DIR this job was built from
    kind: str | None = None
    deleted: bool = False


@dataclass
class Plan:
    cutoff: datetime
    categories: list[str]
    rows: list[Row] = field(default_factory=list)            # to soft-delete
    files: dict[str, int] = field(default_factory=dict)      # path -> bytes
    dirs: dict[str, int] = field(default_factory=dict)       # path -> bytes
    per_category: dict[str, dict] = field(default_factory=dict)
    protected: dict[str, int] = field(default_factory=dict)
    # Per category: old rows spared only because they are named. Audio is
    # ALL named (something2's sfx/music cache), so without this the UI shows
    # "audio: 0" and the checkbox looks broken.
    named_kept: dict[str, int] = field(default_factory=dict)
    largest: list[dict] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return sum(self.files.values()) + sum(self.dirs.values())

    def summary(self) -> dict:
        return {
            "cutoff": self.cutoff.isoformat(),
            "categories": self.categories,
            "per_category": self.per_category,
            "protected": self.protected,
            "named_kept": self.named_kept,
            "rows": len(self.rows),
            "files": len(self.files),
            "dirs": len(self.dirs),
            "bytes": self.total_bytes,
            "largest": self.largest,
        }


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------

def inside(path: str, roots: tuple[str, ...]) -> bool:
    """True when `path` resolves strictly INSIDE one of `roots`.

    Strictly: the root itself is never deletable. Symlinks are resolved, so a
    link in images/ pointing at /models does not make /models deletable.
    """
    rp = os.path.realpath(path)
    for root in roots:
        r = os.path.realpath(root)
        if rp != r and os.path.commonpath([rp, r]) == r:
            return True
    return False


def _size(path: str) -> int:
    try:
        st = os.lstat(path)
    except OSError:
        return 0
    if not os.path.isdir(path) or os.path.islink(path):
        return st.st_size
    total = 0
    for dirpath, dirnames, filenames in os.walk(path):
        for n in filenames:
            try:
                total += os.lstat(os.path.join(dirpath, n)).st_size
            except OSError:
                pass
    return total


def _audio_siblings(path: str, audio_dir: str) -> list[str]:
    """An audio take is written as `<stem>.wav` + `<stem>.ogg`; the ledger
    records one of them. Both go, or the WAV - the larger - is left behind."""
    if not path.startswith(audio_dir.rstrip("/") + "/"):
        return []
    stem, _ = os.path.splitext(path)
    return [stem + ".wav", stem + ".ogg"]


def _sibling_index(images_dir: str) -> dict[str, list[str]]:
    """`id[:12]` -> top-level files a job wrote next to its sheet.

    ONE listing of IMAGES_DIR rather than a glob per prefix per job: the
    directory holds ~13k entries on a 9p mount of C:, and 4 globs x 466 jobs
    re-listed it ~1,900 times.
    """
    idx: dict[str, list[str]] = {}
    try:
        names = os.listdir(images_dir)
    except OSError:
        return idx
    for n in names:
        for prefix in JOB_SIBLING_PREFIXES:
            if n.startswith(prefix):
                key = n[len(prefix):len(prefix) + 12]
                idx.setdefault(key, []).append(os.path.join(images_dir, n))
                break
    return idx


# A finished job's work dir does not change, and sizing one means a stat per
# file across 9p (~1,500 files each). Keyed by the dir's own mtime, which a
# redraw writing new attempt files at the top level does move.
_DIR_SIZE_CACHE: dict[str, tuple[float, int]] = {}


def _dir_size_cached(path: str) -> int:
    try:
        mtime = os.stat(path).st_mtime
    except OSError:
        return 0
    hit = _DIR_SIZE_CACHE.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    n = _size(path)
    _DIR_SIZE_CACHE[path] = (mtime, n)
    return n


def job_dir(job_id: str, images_dir: str) -> str:
    return os.path.join(images_dir, f"_job_{job_id}")


# ---------------------------------------------------------------------------
# Keep list
# ---------------------------------------------------------------------------

def load_keep(path: str = KEEP_FILE) -> list[str]:
    """Id prefixes from `cleanup-keep.txt`; `#` starts a comment."""
    out = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                tok = line.split("#", 1)[0].strip().lower()
                if not tok:
                    continue
                if len(tok) < MIN_KEEP_PREFIX:
                    logger.warning("cleanup-keep: %r is shorter than %d "
                                   "characters; ignored", tok, MIN_KEEP_PREFIX)
                    continue
                out.append(tok)
    except FileNotFoundError:
        logger.warning("cleanup-keep file %s is missing; nothing is pinned",
                       path)
    return out


# ---------------------------------------------------------------------------
# The decision
# ---------------------------------------------------------------------------

def plan(rows: list[Row], *, older_than_days: float, categories: list[str],
         keep_named: bool = True, keep: list[str] = (),
         reference_paths: list[str] = (), now: datetime | None = None,
         images_dir: str = IMAGES_DIR, audio_dir: str = AUDIO_DIR) -> Plan:
    """Decide what goes. Reads the filesystem (globs, sizes), writes nothing."""
    bad = [c for c in categories if c not in CATEGORIES]
    if bad:
        raise ValueError(f"unknown categories {bad}; expected {CATEGORIES}")
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=older_than_days)
    roots = (images_dir, audio_dir)
    p = Plan(cutoff=cutoff, categories=list(categories))
    prot = {"keep_list": 0, "named": 0, "referenced_by_newer_job": 0,
            "shared_files": 0}

    def old(r: Row) -> bool:
        at = r.at
        if at is not None and at.tzinfo is None:
            at = at.replace(tzinfo=timezone.utc)
        return at is not None and at < cutoff

    cand: dict[tuple[str, str], Row] = {}
    for r in rows:
        if r.category not in categories or not r.finished or not old(r):
            continue
        if any(str(r.id).lower().startswith(k) for k in keep):
            prot["keep_list"] += 1
            continue
        if keep_named and r.named:
            prot["named"] += 1
            p.named_kept[r.category] = p.named_kept.get(r.category, 0) + 1
            continue
        cand[(r.table, r.id)] = r

    # A surviving job keeps every job it depends on, transitively.
    changed = True
    while changed:
        changed = False
        for r in rows:
            if r.table != "job" or ("job", r.id) in cand:
                continue
            for ref in r.refs:
                if ("job", ref) in cand:
                    del cand[("job", ref)]
                    prot["referenced_by_newer_job"] += 1
                    changed = True

    # Everything a survivor references. Compared as NORMALISED STRINGS
    # (`/app/images//x.png` == `/app/images/x.png`), not realpaths: on this
    # box both trees are 9p mounts of C:, where realpath costs a round trip
    # per path component, and ~13k survivor paths made that the dominant
    # cost of a preview. Symlinks are still handled - by the containment
    # check on each candidate below, which does resolve.
    norm = os.path.normpath
    images_n = norm(images_dir)

    def job_dir_of(path: str) -> str | None:
        """`<images>/_job_<id>` when `path` lies inside one, else None."""
        if not path.startswith(images_n + os.sep + "_job_"):
            return None
        return os.path.join(images_n, path[len(images_n) + 1:].split(os.sep)[0])

    keep_paths: set[str] = {norm(x) for x in reference_paths if x}
    for r in rows:
        if (r.table, r.id) in cand:
            continue
        keep_paths.update(norm(x) for x in r.paths if x)
        if r.concept:
            keep_paths.add(norm(os.path.join(images_dir,
                                             os.path.basename(r.concept))))
    kept_job_dirs = {d for d in map(job_dir_of, keep_paths) if d}

    # Pass 1, strings only: which paths each candidate would take; the first
    # claim wins, so a file two candidates share is counted once.
    want_files: dict[str, Row] = {}
    want_dirs: dict[str, Row] = {}
    siblings = _sibling_index(images_dir)
    for r in cand.values():
        want = [norm(x) for x in r.paths if x]
        for x in list(want):
            want.extend(_audio_siblings(x, audio_dir))
        if r.table == "job":
            want.extend(norm(x) for x in siblings.get(r.id[:12], []))
            d = norm(job_dir(r.id, images_dir))
            if d in kept_job_dirs:
                prot["shared_files"] += 1
            else:
                want_dirs.setdefault(d, r)
        for x in want:
            if x in keep_paths:
                prot["shared_files"] += 1
            else:
                want_files.setdefault(x, r)

    # A file inside a directory that is going anyway is not counted twice (a
    # turnaround3d writes into its source job's `_job_` dir).
    for x in list(want_files):
        if job_dir_of(x) in want_dirs:
            del want_files[x]

    # Pass 2, filesystem, in parallel: exists, is the right type, resolves
    # inside a root. Latency-bound on 9p, so threads help.
    def check_file(x: str) -> str:
        try:
            st = os.lstat(x)
        except OSError:
            return "missing"
        if stat.S_ISDIR(st.st_mode):
            return "missing"
        return "ok" if inside(x, roots) else "outside"

    def check_dir(d: str) -> str:
        try:
            st = os.lstat(d)
        except OSError:
            return "missing"
        if not stat.S_ISDIR(st.st_mode):   # a symlink is not followed
            return "missing"
        return "ok" if inside(d, (images_dir,)) else "outside"

    prot["outside_roots"] = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        fverdict = dict(zip(want_files, pool.map(check_file, list(want_files))))
        dverdict = dict(zip(want_dirs, pool.map(check_dir, list(want_dirs))))
    owner_files = {x: r for x, r in want_files.items() if fverdict[x] == "ok"}
    owner_dirs = {d: r for d, r in want_dirs.items() if dverdict[d] == "ok"}
    prot["outside_roots"] = (
        sum(v == "outside" for v in fverdict.values())
        + sum(v == "outside" for v in dverdict.values()))

    # Pass 3: sizes, per row and per category. In parallel: on a 9p mount
    # each stat is a round trip, so this is latency-bound, not CPU-bound.
    with ThreadPoolExecutor(max_workers=16) as pool:
        fsizes = dict(zip(owner_files, pool.map(_size, list(owner_files))))
        dsizes = dict(zip(owner_dirs, pool.map(_dir_size_cached,
                                               list(owner_dirs))))
    stats = {c: {"rows": 0, "files": 0, "dirs": 0, "bytes": 0}
             for c in categories}
    row_bytes: dict[tuple[str, str], int] = {k: 0 for k in cand}
    for rp, r in owner_files.items():
        n = fsizes[rp]
        p.files[rp] = n
        row_bytes[(r.table, r.id)] += n
        stats[r.category]["files"] += 1
        stats[r.category]["bytes"] += n
    for rd, r in owner_dirs.items():
        n = dsizes[rd]
        p.dirs[rd] = n
        row_bytes[(r.table, r.id)] += n
        stats[r.category]["dirs"] += 1
        stats[r.category]["bytes"] += n

    per_row: list[tuple[int, Row]] = []
    for key, r in cand.items():
        p.rows.append(r)
        stats[r.category]["rows"] += 1
        per_row.append((row_bytes[key], r))

    per_row.sort(key=lambda t: -t[0])
    p.largest = [{"table": r.table, "id": r.id, "kind": r.kind,
                  "category": r.category, "bytes": n,
                  "generated_at": r.at.isoformat() if r.at else None}
                 for n, r in per_row[:8] if n]
    p.per_category = stats
    p.protected = prot
    return p


def execute(p: Plan, conn) -> dict:
    """Soft-delete the rows, commit, then remove files and directories.

    Returns what was freed. A file already gone is not an error - another
    sweep or a per-item Delete got there first.
    """
    by_table: dict[str, list[str]] = {"image": [], "generation": [], "job": []}
    for r in p.rows:
        by_table[r.table].append(r.id)
    # An explicit commit, NOT `with conn:` - the route already holds the
    # connection in a `with`, and psycopg2 refuses to re-enter one ("the
    # connection cannot be re-entered recursively"), which was the first
    # production failure of this endpoint.
    with conn.cursor() as cur:
        if by_table["image"]:
            cur.execute("UPDATE sprite_images SET deleted = true "
                        "WHERE id = ANY(%s::int[]) AND deleted IS NOT TRUE",
                        ([int(i) for i in by_table["image"]],))
        if by_table["generation"]:
            cur.execute("UPDATE generations SET deleted = true "
                        "WHERE id = ANY(%s::uuid[]) AND deleted = false",
                        (by_table["generation"],))
        if by_table["job"]:
            cur.execute("UPDATE jobs SET deleted = true "
                        "WHERE id = ANY(%s::uuid[]) AND deleted = false",
                        (by_table["job"],))
    conn.commit()   # rows hidden BEFORE any unlink; a failure above unlinks nothing

    freed, errors = 0, []
    for path, n in p.files.items():
        try:
            os.remove(path)
            freed += n
        except FileNotFoundError:
            pass
        except OSError as e:
            errors.append(f"{path}: {e}")
    for path, n in p.dirs.items():
        def onerror(fn, target, exc):
            errors.append(f"{target}: {exc[1]}")
        try:
            shutil.rmtree(path, onerror=onerror)
            freed += n
        except FileNotFoundError:
            pass
    logger.info("cleanup: %d rows hidden, %d files + %d dirs removed, "
                "%.1f MB freed, %d errors", len(p.rows), len(p.files),
                len(p.dirs), freed / 1e6, len(errors))
    return {"freed_bytes": freed, "errors": errors[:20],
            "error_count": len(errors)}


# ---------------------------------------------------------------------------
# Loading from the database
# ---------------------------------------------------------------------------

_UUID = re.compile(r"^[0-9a-f-]{36}$")


def load_rows(conn) -> tuple[list[Row], list[str]]:
    """Every row that can own a generated file, plus every reference path.

    ALL rows, hidden ones included: a row hidden without purge still owns its
    file, and a row outside the chosen categories still protects what it
    references.
    """
    import psycopg2.extras

    rows: list[Row] = []
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("SELECT id, image_type, file_path, error, deleted, "
                    "       timestamp FROM sprite_images")
        for r in cur.fetchall():
            rows.append(Row(
                table="image", id=str(r["id"]), category="images",
                at=r["timestamp"], kind=r["image_type"] or "core",
                finished=bool(r["file_path"] or (r["error"] or "").strip()),
                paths=[r["file_path"]] if r["file_path"] else [],
                deleted=bool(r["deleted"])))

        cur.execute("SELECT id::text AS id, kind, status, name, file_path, "
                    "       job_id, image_id, deleted, "
                    "       params -> 'variants' AS variants, "
                    "       COALESCE(finished_at, created_at) AS at "
                    "FROM generations")
        for r in cur.fetchall():
            paths = [r["file_path"]] if r["file_path"] else []
            for v in (r["variants"] or []):
                if isinstance(v, dict) and v.get("file_path"):
                    paths.append(v["file_path"])
            owns = not r["job_id"] and r["image_id"] is None
            cat = (("audio" if r["kind"] in AUDIO_KINDS else "images")
                   if owns else None)
            rows.append(Row(
                table="generation", id=r["id"], category=cat, at=r["at"],
                kind=r["kind"], finished=r["status"] != "running",
                named=bool((r["name"] or "").strip()), paths=paths,
                deleted=bool(r["deleted"])))

        cur.execute("SELECT id::text AS id, kind, status, deleted, "
                    "       sheet_path, atlas_path, "
                    "       spec ->> 'name' AS name, "
                    "       spec ->> 'parent_job' AS parent_job, "
                    "       spec ->> 'source_job' AS source_job, "
                    "       spec ->> 'map_job' AS map_job, "
                    "       spec ->> 'concept_image' AS concept_image, "
                    "       COALESCE(finished_at, updated_at, created_at) AS at "
                    "FROM jobs")
        for r in cur.fetchall():
            refs = [x.lower() for x in (r["parent_job"], r["source_job"],
                                        r["map_job"])
                    if x and _UUID.match(x.lower())]
            rows.append(Row(
                table="job", id=r["id"], category="sprites", at=r["at"],
                kind=r["kind"], finished=r["status"] in JOB_TERMINAL,
                named=bool((r["name"] or "").strip()),
                paths=[x for x in (r["sheet_path"], r["atlas_path"]) if x],
                refs=refs, concept=r["concept_image"],
                deleted=bool(r["deleted"])))

        cur.execute("SELECT file_path FROM reference_assets "
                    "WHERE file_path IS NOT NULL")
        refs = [r["file_path"] for r in cur.fetchall()]
    return rows, refs
