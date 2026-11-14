#!/usr/bin/env python3
"""asset_cleanup: what an age-based sweep deletes, and what it must not.

No database and no GPU: rows are built by hand, files live in a temp dir, and
`execute` gets a fake connection that records the UPDATEs. Each case is one of
the ownership traps in asset_cleanup's docstring, found in the live data on
2026-11-14 - a redraw whose sheet_path is its parent's sheet, a turnaround3d
writing into another job's work dir, job chains, shared concept files.

    make test-asset-cleanup
"""

import os
import shutil
import sys
import tempfile
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/app")
sys.path.insert(0, os.path.join(HERE, "..", "src", "sprite_generator"))

import asset_cleanup as ac  # noqa: E402
from asset_cleanup import Row  # noqa: E402

NOW = datetime(2026, 11, 14, 12, 0, tzinfo=timezone.utc)
OLD = NOW - timedelta(days=10)
NEW = NOW - timedelta(hours=2)

# Distinct, valid-looking uuids whose first 8 characters differ.
J = {k: f"{ord(k):08x}-0000-4000-8000-000000000000" for k in "abcdefghijklmn"}

failures = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        failures.append(name)


def touch(path, n=100):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"x" * n)
    return path


class FakeCursor:
    def __init__(self, log):
        self.log = log

    def execute(self, sql, params=None):
        self.log.append((sql, params))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeConn:
    """Behaves like psycopg2 where it bit: entering a connection that is
    already entered raises. The route holds `with _db() as conn:` around
    `execute`, so an inner `with conn:` 500'd in production."""

    def __init__(self):
        self.log = []
        self.entered = False
        self.commits = 0

    def cursor(self, **kw):
        return FakeCursor(self.log)

    def commit(self):
        self.commits += 1

    def __enter__(self):
        if self.entered:
            raise RuntimeError("the connection cannot be re-entered recursively")
        self.entered = True
        return self

    def __exit__(self, *a):
        self.entered = False
        return False


def main():
    tmp = tempfile.mkdtemp(prefix="cleanup-test-")
    try:
        run(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print()
    if failures:
        print(f"{len(failures)} FAILED: {', '.join(failures)}")
        sys.exit(1)
    print("all passed")


def run(tmp):
    img = os.path.join(tmp, "images")
    aud = os.path.join(tmp, "audio")
    outside = os.path.join(tmp, "models")
    os.makedirs(img)
    os.makedirs(aud)
    lora = touch(os.path.join(outside, "loras", "precious.safetensors"))

    def jdir(k):
        return os.path.join(img, f"_job_{J[k]}")

    def sheet(k):
        return touch(os.path.join(img, f"sheet_{J[k]}.png"))

    def job(k, at, **kw):
        d = dict(table="job", id=J[k], category="sprites", at=at,
                 finished=True, kind="sheet")
        d.update(kw)
        return Row(**d)

    # a: plain old sheet, own dir and sheet+atlas -> goes entirely
    touch(os.path.join(jdir("a"), "embeds_act.pt"), 5000)
    a_sheet = sheet("a")
    a_atlas = touch(os.path.join(img, f"sheet_{J['a']}.json"))
    # b: young sheet -> stays
    touch(os.path.join(jdir("b"), "cell.png"))
    b_sheet = sheet("b")
    # c: OLD redraw whose sheet_path is b's sheet (young parent)
    # d: old parent of a young child e -> kept; f: old grandparent of d -> kept
    touch(os.path.join(jdir("d"), "x.png"))
    touch(os.path.join(jdir("f"), "x.png"))
    # g: old source job, h: YOUNG turnaround3d writing inside g's dir
    h_sheet = touch(os.path.join(jdir("g"), "t3d", "sheet.png"))
    # i: old source, j: OLD turnaround3d inside i's dir (no double count)
    j_sheet = touch(os.path.join(jdir("i"), "t3d", "sheet.png"), 300)
    # k: keep-listed old job; l: old named tile; m: running old job
    touch(os.path.join(jdir("k"), "x.png"))
    l_tile = touch(os.path.join(img, f"tile_{J['l'][:12]}.png"))
    touch(os.path.join(jdir("m"), "embeds_act.pt"))
    # n: old vfx with an unrecorded keyframe sibling
    n_png = touch(os.path.join(img, f"vfx_{J['n'][:12]}.png"))
    n_key = touch(os.path.join(img, f"vfx_{J['n'][:12]}_keyframe.png"))

    # Images. concept used by YOUNG job b; ref-shared file; outside-root row;
    # symlink escaping the root.
    concept = touch(os.path.join(img, "core_concept.png"))
    plain = touch(os.path.join(img, "core_plain.png"), 700)
    shared_ref = touch(os.path.join(img, "core_promoted_in_place.png"))
    link = os.path.join(img, "core_link.png")
    os.symlink(lora, link)

    # Audio: ogg recorded, wav sibling unrecorded, a variant + its wav.
    ogg = touch(os.path.join(aud, "sfx", "retro", "hit", "orc_1_v0.ogg"))
    wav = touch(os.path.join(aud, "sfx", "retro", "hit", "orc_1_v0.wav"), 4000)
    v1 = touch(os.path.join(aud, "sfx", "retro", "hit", "orc_1_v1.ogg"))
    v1w = touch(os.path.join(aud, "sfx", "retro", "hit", "orc_1_v1.wav"))
    named_ogg = touch(os.path.join(aud, "music", "theme_1.ogg"))

    rows = [
        job("a", OLD, paths=[a_sheet, a_atlas]),
        job("b", NEW, paths=[b_sheet], concept="core_concept.png"),
        job("c", OLD, kind="redraw", paths=[b_sheet], refs=[J["b"]]),
        job("d", OLD, refs=[J["f"]]),
        job("e", NEW, kind="redraw", refs=[J["d"]]),
        job("f", OLD),
        job("g", OLD),
        # No refs on purpose: the DIRECTORY rule alone must keep g's dir.
        job("h", NEW, kind="turnaround3d", paths=[h_sheet]),
        job("i", OLD),
        job("j", OLD, kind="turnaround3d", paths=[j_sheet]),
        job("k", OLD),
        job("l", OLD, kind="tile", named=True, paths=[l_tile]),
        job("m", OLD, finished=False),
        job("n", OLD, kind="vfx", paths=[n_png]),
        Row("image", "1", "images", OLD, True, paths=[concept]),
        Row("image", "2", "images", OLD, True, paths=[plain]),
        Row("image", "3", "images", OLD, True, paths=[shared_ref]),
        Row("image", "4", "images", OLD, True, paths=[lora]),
        Row("image", "5", "images", OLD, True, paths=[link]),
        Row("generation", "g-sfx", "audio", OLD, True, kind="sfx",
            paths=[ogg, v1]),
        Row("generation", "g-music", "audio", OLD, True, kind="music",
            named=True, paths=[named_ogg]),
        # Owns nothing (job-linked ledger row): never a candidate.
        Row("generation", "g-link", None, OLD, True, paths=[]),
    ]

    p = ac.plan(rows, older_than_days=7, categories=list(ac.CATEGORIES),
                keep=[J["k"][:8]], reference_paths=[shared_ref],
                now=NOW, images_dir=img, audio_dir=aud)
    ids = {r.id for r in p.rows}
    rp = os.path.realpath
    files, dirs = set(p.files), set(p.dirs)

    check("old sheet: row, dir, sheet and atlas go",
          J["a"] in ids and rp(jdir("a")) in dirs
          and {rp(a_sheet), rp(a_atlas)} <= files)
    check("young sheet stays", J["b"] not in ids and rp(b_sheet) not in files)
    check("old redraw row goes but its parent's sheet does NOT",
          J["c"] in ids and rp(b_sheet) not in files)
    check("old parent of a young redraw is kept", J["d"] not in ids
          and rp(jdir("d")) not in dirs)
    check("grandparent kept transitively (fixed point)", J["f"] not in ids)
    check("old source dir kept while a young t3d lives inside it",
          J["g"] in ids and rp(jdir("g")) not in dirs)
    check("old t3d inside an old source: dir goes, file not double-counted",
          rp(jdir("i")) in dirs and rp(j_sheet) not in files)
    check("keep-list prefix protects", J["k"] not in ids
          and p.protected["keep_list"] == 1)
    check("named tile kept by default", J["l"] not in ids
          and rp(l_tile) not in files)
    check("unfinished job never a candidate", J["m"] not in ids
          and rp(jdir("m")) not in dirs)
    check("vfx unrecorded keyframe sibling goes",
          {rp(n_png), rp(n_key)} <= files)
    check("concept of a surviving job is kept", rp(concept) not in files)
    check("plain old image goes", rp(plain) in files)
    check("file a reference row points at is kept", rp(shared_ref) not in files)
    check("path outside the roots is refused", rp(lora) not in files
          and os.path.exists(lora))
    check("symlink escaping the root is refused", rp(link) not in files
          and link not in files)
    check("audio: recorded ogg, unrecorded wav and variant + wav all go",
          {rp(ogg), rp(wav), rp(v1), rp(v1w)} <= files)
    check("named audio kept by default", rp(named_ogg) not in files)
    check("ledger row owning nothing is never a candidate", "g-link" not in ids)
    check("sizes add up", p.total_bytes == sum(p.files.values())
          + sum(p.dirs.values()) and p.per_category["sprites"]["bytes"] > 5000)

    # keep_named=False widens; a single category narrows.
    p2 = ac.plan(rows, older_than_days=7, categories=["audio"],
                 keep_named=False, now=NOW, images_dir=img, audio_dir=aud)
    check("keep_named=False takes named audio",
          rp(named_ogg) in set(p2.files))
    check("category filter: audio-only touches no image or job",
          all(r.category == "audio" for r in p2.rows))
    check("rows outside the chosen category still protect their files",
          rp(plain) not in set(p2.files))

    p3 = ac.plan(rows, older_than_days=30, categories=list(ac.CATEGORIES),
                 now=NOW, images_dir=img, audio_dir=aud)
    check("nothing is older than 30 days -> empty plan",
          not p3.rows and not p3.files and not p3.dirs)

    kf = touch(os.path.join(tmp, "keep.txt"))
    with open(kf, "w") as fh:
        fh.write("# comment\n1\n  ABCDEF12-x  # trailing\n\n")
    check("keep file: comments stripped, case folded, <8 chars ignored",
          ac.load_keep(kf) == ["abcdef12-x"], str(ac.load_keep(kf)))
    check("missing keep file pins nothing (and does not raise)",
          ac.load_keep(os.path.join(tmp, "nope.txt")) == [])
    check("the shipped keep list parses and pins the cited baselines",
          J and "2ff8af36-eb43-4c30-9eb3-c5db70423927" in ac.load_keep())

    try:
        ac.plan(rows, older_than_days=1, categories=["videos"], now=NOW)
        check("unknown category rejected", False)
    except ValueError:
        check("unknown category rejected", True)

    # Execute: UPDATEs per table, then the files and dirs are gone.
    conn = FakeConn()
    try:
        with conn:   # exactly as the route calls it
            res = ac.execute(p, conn)
    except Exception as e:  # noqa: BLE001 - report it as a named failure
        check("execute runs inside the route's open connection", False, repr(e))
        return
    check("execute runs inside the route's open connection", True)
    check("execute commits the soft-delete", conn.commits == 1)
    sql = " ".join(s for s, _ in conn.log)
    check("execute soft-deletes in all three tables",
          "UPDATE sprite_images" in sql and "UPDATE generations" in sql
          and "UPDATE jobs" in sql)
    job_ids = next(prm[0] for s, prm in conn.log if "UPDATE jobs" in s)
    check("execute never names a protected job",
          not ({J["b"], J["d"], J["f"], J["k"], J["l"], J["m"]}
               & set(job_ids)))
    check("execute removed the files and dirs",
          not os.path.exists(a_sheet) and not os.path.exists(jdir("a"))
          and not os.path.exists(wav) and os.path.exists(b_sheet)
          and os.path.exists(h_sheet) and os.path.exists(lora))
    check("freed bytes reported", res["freed_bytes"] == p.total_bytes
          and res["error_count"] == 0, str(res))


if __name__ == "__main__":
    main()
