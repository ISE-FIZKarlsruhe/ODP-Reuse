#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rebuild_release.py -- re-gate the archived corpus for a major version.

A harvest version (quarterly; v1.3.0 and v1.4.0 were monthly) only adds
ontologies (merge_harvest.py). A change to the gate (pipeline/odpqual) is a
major version (X.0.0): every ontology of the archive is gated again, in the
order the release was built, and every table of the release is written again.
This script does that from the archive alone.

  1. Analyse every ontology of --corpus with the working tree's gate
     (odpqual.gate.analyse_ontology), cached in --work so that a run can be
     resumed. The cache records the gate that wrote it (gate.json: the sha256 of
     every file of pipeline/odpqual); a cache of another gate is refused, never
     read. Files larger than --big-mb are analysed last, one at a time, each
     in a fresh process. A file this machine cannot hold in memory stays
     pending, and the rebuild stops and names it. No value of the previous
     release is carried over, unless --carry-forward names that ontology; the
     change file then lists it as "not re-gated".
  2. Gate in the order the release was built (verify_reproduction.replay): first
     the ontologies no additions/v*.csv lists, then each version's additions,
     gated against those published before them with merge_harvest.regate, the
     code that published them. A copy published later stays the duplicate of
     the copy published first. A major version adds no ontology: its MANIFEST
     holds the previous rows, in their order, minus those whose files left the
     archive. Only an excluded owner's files may leave (--excluded-owners), and
     a file may differ from the hash the previous release recorded only if
     --restored names it with both hashes.
  3. Re-verify every removal from the files (audit_filters.verify_removal, as
     the harvest merges do). A DISPUTED removal stops the rebuild before
     anything is written.
  4. Write MANIFEST.csv, views/, dataset_statistics.csv, gate_summary.csv|md and
     audit/ with the writers the harvest versions use (build_release.write_view,
     merge_harvest), with LF line endings. additions/ is copied unchanged: it
     records what each version added, and step 2 reads it. A major version
     writes no additions file of its own.
  5. Write changes/v<version>.csv: one row per ontology whose verdict, set of
     paired patterns or set of completely reused patterns changed, and one per
     restored file (--restored) whether or not anything else changed, with the
     old and the new verdict and the cause. A summary goes to
     <work>/v<version>-summary.json.

A view's pairs are computed from the analysis itself (the entity sets
analyse_ontology already holds), so a large file is parsed once. For every file
up to --big-mb they are checked against build_release.pair_rows, the function
the harvest versions use; any difference stops the rebuild.

CAUSES (several can apply; ``cause`` lists them in this order)
  excluded owner  the ontology left the archive: its GitHub owner is listed in
                  --excluded-owners.
  G2(a)           on the files of the previous archive, the new gate removes it
                  as a pattern copy because it declares a pattern's ontology IRI.
  built-ins       on the files of the previous archive, the new gate gives
                  another verdict or other pairs, and the previous way of
                  counting entities (every IRI except owl:Thing and owl:Nothing,
                  G2(a) off) gives the previous release's row back: the
                  difference is the xsd:, rdf:, rdfs: and owl: IRIs that are no
                  longer entities.
  attachment      its pattern files differ between the two archives, and the new
                  gate gives another verdict or other pairs on the new files than
                  on the old ones.
  original bytes restored
                  --restored names its file: the previous archive held a copy
                  the harvesting pipeline had re-serialised, this archive holds
                  the bytes first retrieved from the source. Listed whether or
                  not its verdict or pairs changed. The other causes are judged
                  on its previous files, so a change the restored bytes alone
                  make carries this cause only; if its pattern files changed
                  too, attachment is listed as well (the two are not told
                  apart).
  order effect    it became, or stopped being, a G3 duplicate because another
                  ontology changed: the copy it duplicated left the archive or
                  changed verdict, or a copy published earlier now passes G1-G2.
                  An ontology that itself enters or leaves G1-G2 changes its G3
                  status through its own files (G2 is tested first): that is
                  its own cause, not an order effect. A duplicate that only
                  points at another original keeps its verdict and is counted in
                  the summary (g3_original_changed), not listed.
  not re-gated    --carry-forward: its row is the previous release's.
  unexplained     none of the above reproduces the change. It should not occur;
                  it is listed so that it cannot pass unnoticed.

Usage
-----
    python rebuild_release.py --version 2.0.0 --corpus C:/tmp/v2/corpus \\
        --previous ../release-iri --previous-corpus C:/tmp/v140/corpus \\
        --excluded-owners ../MultiSource/excluded_owners.csv \\
        --work C:/tmp/v2/work --out C:/tmp/v2/release-iri --workers 3

    # the small files first, then each large one on its own
    python rebuild_release.py ... --skip-big
    python rebuild_release.py ... --only OBO/upheno

Exit status: 0 written; 1 a removal is DISPUTED (nothing written).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing
import queue
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import audit_filters  # noqa: E402
import build_release  # noqa: E402
import merge_harvest as mh  # noqa: E402
from odpqual.gate import (  # noqa: E402
    OntologyRecord,
    analyse_ontology,
    main_ontology_file,
    name_order,
    pattern_files,
    sha256,
)
from verify_reproduction import build_environment, load_additions, replay  # noqa: E402

Key = tuple[str, str]
EOL = "\n"
MB = 1024 * 1024
HERE = Path(__file__).resolve().parent
CAUSES = ("excluded owner", "G2(a)", "built-ins", "attachment", "original bytes restored",
          "order effect", "not re-gated", "unexplained")
CHANGE_COLUMNS = ["dataset", "ontology_id", "old_verdict", "new_verdict",
                  "old_drop_reason", "new_drop_reason", "pairs_removed", "pairs_added",
                  "complete_removed", "complete_added", "cause"]
# The numbers the previous gate wrote and the built-ins check must give back.
CHECKED_COUNTS = ("n_entities_wide", "n_own_entities", "n_gt_patterns",
                  "n_complete_patterns", "max_reuse_pct")
THING_NOTHING = frozenset({"http://www.w3.org/2002/07/owl#Thing",
                           "http://www.w3.org/2002/07/owl#Nothing"})


def log(*a) -> None:
    print(*a, flush=True)


# ------------------------------------------------------------------ analysis

def corpus_dirs(corpus: Path) -> dict[Key, Path]:
    """{(dataset, ontology_id): folder} of a corpus in release layout, each
    dataset's folders in name_order (the same on every OS)."""
    out: dict[Key, Path] = {}
    for ds in build_release.SOURCES:
        root = corpus / ds
        if root.is_dir():
            for d in sorted((p for p in root.iterdir() if p.is_dir()), key=name_order):
                out[(ds, d.name)] = d
    return out


def parse_keys(items) -> list[Key]:
    out = []
    for i in items or []:
        if isinstance(i, tuple):
            out.append(i)
        else:
            ds, _, oid = str(i).replace("\\", "/").partition("/")
            out.append((ds, oid))
    return out


def as_row(rec: OntologyRecord) -> dict:
    return {k: "" if v is None else str(v) for k, v in rec.csv_row().items()}


@contextmanager
def previous_gate():
    """The gate as it counted entities up to v1.4.0: every IRI except owl:Thing
    and owl:Nothing is an entity, and G2(a) never fires (it read the stripped
    graph). Used only to attribute a change to the built-ins."""
    from odpqual import entities, gate
    saved = entities.is_builtin, gate.pattern_declared
    entities.is_builtin = lambda iri: str(iri) in THING_NOTHING
    gate.pattern_declared = lambda *_a, **_k: ""
    try:
        yield
    finally:
        entities.is_builtin, gate.pattern_declared = saved


def pairs_from_record(rec: OntologyRecord, onto_dir: Path, source: str) -> list[dict] | None:
    """The view's pairs of one ontology, from the entity sets analyse_ontology
    holds: build_release.pair_rows without parsing the files again. None when
    two pattern files share a stem (the record keeps one of them)."""
    files = pattern_files(onto_dir)
    if len({pf.stem for pf in files}) != len(files):
        return None
    oid = onto_dir.name
    out = []
    for pf in files:
        pents = rec.patterns.get(pf.stem)
        if not pents:
            continue
        inter = rec.entities & pents
        if not inter:
            continue
        out.append({
            "ontology_id": oid,
            "pattern": pf.stem,
            "n_label_entities": 0,
            "pattern_file": f"../../corpus/{source}/{oid}/patterns/{pf.name}",
            "n_pattern_entities": len(pents),
            "n_reused_entities": len(inter),
            "coverage_pct": round(100.0 * len(inter) / len(pents), 2),
            "complete_reuse": int(pents <= rec.entities),
            "ontology_dir": f"../../corpus/{source}/{oid}",
        })
    return out


def view_pairs(onto_dir: Path, source: str) -> list[dict]:
    """build_release.pair_rows with the paths a view writes (as build_dataset)."""
    oid = onto_dir.name
    prs = build_release.pair_rows(onto_dir, oid)
    for p in prs:
        p["pattern_file"] = (f"../../corpus/{source}/{oid}/patterns/"
                             + Path(p["pattern_file"]).name)
        p["ontology_dir"] = f"../../corpus/{source}/{oid}"
    return prs


def out_of_memory(row: dict) -> bool:
    """parse_graph turns every exception into a parse failure, MemoryError too:
    such a verdict says what the machine lacked, not what the file is."""
    return row.get("parsed") == "MemoryError" or "MemoryError" in row.get("pattern_errors", "")


def analyse_one(task: tuple) -> dict:
    """Analyse one folder (a worker). A MemoryError leaves the row pending."""
    d, ds, legacy = Path(task[0]), task[1], task[2]
    t0 = time.time()
    pending = {"dataset": ds, "ontology_id": d.name, "_pending": "MemoryError"}
    with previous_gate() if legacy else nullcontext():
        try:
            rec = analyse_ontology(d, ds)
            row = as_row(rec)
            if out_of_memory(row):
                return pending
            if not row["drop_reason"].startswith(("G1", "G2")):
                prs = pairs_from_record(rec, d, ds)
                row["_pairs"] = prs if prs is not None else view_pairs(d, ds)
        except MemoryError:
            return pending
        except Exception as exc:  # noqa: BLE001 - as build_manifest records it
            rec = OntologyRecord(ontology_id=d.name, dataset=ds, path=f"{ds}/{d.name}")
            rec.parsed = type(exc).__name__
            rec.drop_reason = f"G1_parse:{type(exc).__name__}"
            row = as_row(rec)
    row["_seconds"] = round(time.time() - t0, 2)
    return row


def read_cache(cache: Path) -> dict[Key, dict]:
    out: dict[Key, dict] = {}
    f = cache / "analysis.jsonl"
    if f.is_file():
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    d = json.loads(line)
                    out[(d["dataset"], d["ontology_id"])] = d
    return out


def _public(row: dict) -> dict:
    return {k: v for k, v in row.items() if not k.startswith("_")}


def gate_fingerprint() -> dict[str, str]:
    """sha256 of the gate's code and data (pipeline/odpqual): what a cached
    analysis depends on. The pairs are not covered: every run checks them
    against build_release.pair_rows for each file up to --big-mb."""
    files = sorted((HERE / "odpqual").glob("*.py")) + [HERE / "odpqual" / "pattern_catalogue.csv"]
    return {f"pipeline/{p.relative_to(HERE).as_posix()}": file_sha(p) for p in files if p.is_file()}


def check_cache_gate(cache: Path, legacy: bool) -> None:
    """A cache holds the verdicts of one gate: refuse to extend or read it with
    another (a gate edit, or the previous gate's counting). The first write
    records the gate in <cache>/gate.json."""
    want = {"gate": gate_fingerprint(), "counting": "previous" if legacy else "current"}
    rec = cache / "gate.json"
    if rec.is_file():
        have = json.loads(rec.read_text(encoding="utf-8"))
        if have != want:
            hg, wg = have.get("gate", {}), want["gate"]
            what = sorted(f for f in set(hg) | set(wg) if hg.get(f) != wg.get(f))
            if have.get("counting") != want["counting"]:
                what.append(f"the {have.get('counting')} gate's counting")
            raise SystemExit(f"{cache} was written by another gate ({', '.join(what)}); "
                             "give a new --work, or delete it to analyse again")
        return
    if read_cache(cache):
        raise SystemExit(f"{cache} records no gate (no gate.json), so its rows cannot be "
                         "matched to the gate that wrote them; give a new --work")
    cache.mkdir(parents=True, exist_ok=True)
    rec.write_text(json.dumps(want, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def _run(tasks: list[tuple], workers: int, sink) -> None:
    if not tasks:
        return
    if workers <= 1:
        for t in tasks:
            sink(analyse_one(t))
        return
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(analyse_one, t) for t in tasks]
        for f in as_completed(futs):
            try:
                sink(f.result())
            except Exception as exc:  # noqa: BLE001 - a worker killed by the OS
                log(f"[pending] a worker died: {type(exc).__name__}: {exc}")


def available_bytes() -> int:
    """The machine's available memory in bytes; -1 when psutil is missing
    (the watchdog is then off)."""
    try:
        import psutil
    except ImportError:
        return -1
    return int(psutil.virtual_memory().available)


def _analyse_child(task: tuple, q) -> None:
    q.put(analyse_one(task))


def analyse_watched(task: tuple, min_free_gb: float, poll: float = 0.5) -> dict:
    """analyse_one for a large file, in a process of its own (its memory goes
    back when it ends) under a watchdog: it is not started, or is stopped,
    while the machine's available memory is below ``min_free_gb`` GiB. The row
    then stays pending: a machine short of memory gives no verdict."""
    d, ds = Path(task[0]), task[1]
    floor = min_free_gb * 2**30

    def short(why: str) -> dict:
        return {"dataset": ds, "ontology_id": d.name, "_pending": why}

    def low() -> float | None:
        avail = available_bytes()
        return avail / 2**30 if min_free_gb > 0 and 0 <= avail < floor else None

    if (gib := low()) is not None:
        return short(f"not started: available memory {gib:.2f} GiB < --min-free-gb {min_free_gb}")
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_analyse_child, args=(task, q), daemon=True)
    p.start()
    try:
        while True:
            if (gib := low()) is not None:
                p.kill()
                return short(f"stopped: available memory {gib:.2f} GiB < --min-free-gb {min_free_gb}")
            try:
                return q.get(timeout=poll)
            except queue.Empty:
                if not p.is_alive():
                    try:
                        return q.get(timeout=5)
                    except queue.Empty:
                        return short(f"the analysis process ended without a result "
                                     f"(exit code {p.exitcode})")
    finally:
        p.join(timeout=60)


def analyse_corpus(corpus: Path, cache: Path, *, big_mb: float = 50.0,
                   skip_big: bool = False, only=None, keys=None, workers: int = 1,
                   legacy: bool = False, min_free_gb: float = 1.5) -> dict[Key, dict]:
    """Analyse what the cache lacks; return {key: row} for every cached folder.

    ``keys`` limits the folders considered, ``only`` the ones analysed now.
    Files above ``big_mb`` go last, one at a time, each in a process of its own
    under the memory watchdog (analyse_watched, ``min_free_gb``; 0 turns it
    off); ``skip_big`` leaves them pending. ``legacy`` runs previous_gate().
    """
    dirs = corpus_dirs(corpus)
    if keys is not None:
        missing = [k for k in keys if k not in dirs]
        if missing:
            raise SystemExit(f"not in {corpus}: " + ", ".join(f"{d}/{o}" for d, o in missing[:10]))
        dirs = {k: dirs[k] for k in keys}
    cache.mkdir(parents=True, exist_ok=True)
    check_cache_gate(cache, legacy)
    done = read_cache(cache)
    todo = [k for k in dirs if k not in done]
    if only:
        wanted = set(parse_keys(only))
        todo = [k for k in todo if k in wanted]

    def size(k: Key) -> int:
        m = main_ontology_file(dirs[k])
        return m.stat().st_size if m is not None else 0

    sizes = {k: size(k) for k in todo}
    big = sorted((k for k in todo if sizes[k] > big_mb * MB), key=lambda k: sizes[k])
    small = [k for k in todo if sizes[k] <= big_mb * MB]
    n = {"done": 0, "pending": 0}
    t0 = time.time()

    with (cache / "analysis.jsonl").open("a", encoding="utf-8") as fh:
        def sink(row: dict) -> None:
            k = (row["dataset"], row["ontology_id"])
            if row.get("_pending"):
                n["pending"] += 1
                log(f"[pending] {k[0]}/{k[1]}: {row['_pending']} (not cached)")
                return
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            done[k] = row
            n["done"] += 1
            if n["done"] % 100 == 0 or sizes.get(k, 0) > big_mb * MB:
                log(f"[analyse] {n['done']}/{len(small) + len(big)} "
                    f"{time.time() - t0:7.0f}s  last {k[0]}/{k[1]} ({row.get('_seconds')}s)")

        _run([(str(dirs[k]), k[0], legacy) for k in small], workers, sink)
        if big and not skip_big:
            log(f"[analyse] {len(big)} files above {big_mb} MB, one at a time"
                + (f", stopped below {min_free_gb} GiB of free memory" if min_free_gb > 0 else "")
                + ": " + ", ".join(f"{d}/{o}" for d, o in big))
            for k in big:
                sink(analyse_watched((str(dirs[k]), k[0], legacy), min_free_gb))
    return {k: _public(done[k]) for k in dirs if k in done}


def pending(corpus: Path, cache: Path, keys=None) -> list[Key]:
    done = read_cache(cache)
    ks = list(corpus_dirs(corpus)) if keys is None else list(keys)
    return [k for k in ks if k not in done]


def cached_pairs(cache: Path) -> dict[Key, list[dict]]:
    return {k: r["_pairs"] for k, r in read_cache(cache).items() if "_pairs" in r}


# ------------------------------------------------------------------- gating

def gate_in_build_order(rows: dict[Key, dict], versions: list[tuple[str, set[Key]]],
                        min_own_entities: int = 1) -> tuple[dict[Key, dict], list]:
    """G3-G6 in the order the release was built (verify_reproduction.replay)."""
    return replay(rows, {}, versions, min_own_entities)


def manifest_rows(previous: list[dict], gated: dict[Key, dict]) -> list[dict]:
    """The previous MANIFEST's order; a row it lacks goes after its dataset's
    last row, as merge_harvest places additions."""
    prev = [mh.key(r) for r in previous]
    present = [k for k in prev if k in gated]
    pend: dict[str, list[dict]] = defaultdict(list)
    for k in sorted(set(gated) - set(prev)):
        pend[k[0]].append(gated[k])
    last = {k[0]: i for i, k in enumerate(present)}
    out: list[dict] = []
    for i, k in enumerate(present):
        out.append(gated[k])
        if last[k[0]] == i:
            out.extend(pend.pop(k[0], []))
    for ds in list(pend):
        out.extend(pend.pop(ds))
    return out


def load_owners(path: Path | None) -> set[str]:
    if path is None:
        return set()
    with path.open(encoding="utf-8", newline="") as fh:
        return {r["owner"].strip().casefold() for r in csv.DictReader(fh)
                if (r.get("owner") or "").strip()}


def load_restored(path: Path | None) -> dict[Key, dict]:
    """--restored: the files whose bytes were restored, with the hash the
    previous release recorded (previous_sha256) and the archived one (sha256)."""
    if path is None:
        return {}
    with path.open(encoding="utf-8", newline="") as fh:
        return {(r["dataset"], r["ontology_id"]): r for r in csv.DictReader(fh)}


def owner(oid: str) -> str:
    """A GitHub folder is <owner>_<repo>_<file>; owner names hold no underscore."""
    return oid.split("_", 1)[0].casefold() if "_" in oid else ""


def removed_rows(previous: list[dict], present: set[Key], excluded_owners) -> dict[Key, str]:
    """The previous rows whose folder left the archive; only an excluded
    owner's may (any other stops the rebuild)."""
    owners = {o.casefold() for o in excluded_owners}
    out, bad = {}, []
    for r in previous:
        k = mh.key(r)
        if k in present:
            continue
        if k[0] == "github" and owner(k[1]) in owners:
            out[k] = "excluded owner"
        else:
            bad.append(k)
    if bad:
        raise SystemExit(f"{len(bad)} ontologies of the previous release are not in the corpus "
                         "and their owner is not excluded: "
                         + ", ".join(f"{d}/{o}" for d, o in bad[:20]))
    return out


def carried_row(old: dict, onto_dir: Path) -> dict:
    """The previous release's row, with the path written as the gate writes it."""
    r = dict(old)
    main = main_ontology_file(onto_dir)
    r["path"] = f"{mh.key(old)[0]}/{onto_dir.name}" + (f"/{main.name}" if main else "")
    return r


# --------------------------------------------------------------------- audit

def reverify(rule: str, d: Path, r: dict, keeper_dir: Path | None,
             min_own_entities: int) -> tuple[str, dict]:
    """audit_filters.verify_removal, the re-check merge_harvest.py runs too
    (G2(a) included: audit_filters.verify_g2 runs the gate's own test,
    odpqual.gate.pattern_copy_by_iri)."""
    return audit_filters.verify_removal(rule, d, r, keeper_dir, min_own_entities)


def _verify(task: tuple) -> tuple:
    rule, d, r, kd, m = task
    try:
        v, ev = reverify(rule, Path(d), r, Path(kd) if kd else None, m)
    except Exception as exc:  # noqa: BLE001 - as audit_filters records it
        # the file by its place in the corpus, never the machine's path
        v, ev = "DISPUTED", {"evidence": audit_filters.audit_error(
            exc, Path(d), f"{r['dataset']}/{r['ontology_id']}")}
    return mh.key(r), r["drop_reason"], v, ev


AUDIT_BASE = ("dataset", "ontology_id", "drop_reason", "n_entities_wide",
              "n_pattern_files", "n_own_entities", "path")


def audit_removals(rows: list[dict], corpus: Path, cache: Path, workers: int = 1,
                   min_own_entities: int = 1, carried: dict[Key, dict] | None = None
                   ) -> dict[str, list[dict]]:
    """{rule: audit rows} for every removal, in MANIFEST order (audit_filters)."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    done: dict[tuple, tuple] = {}
    if cache.is_file():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                done[(d["dataset"], d["ontology_id"], d["drop_reason"])] = (d["verified"], d["evidence"])
    carried = carried or {}
    tasks = []
    for r in rows:
        k = mh.key(r)
        if mh.kept(r) or k in carried or (*k, r["drop_reason"]) in done:
            continue
        rule = r["drop_reason"].split(":", 1)[0]
        kd = (corpus / k[0] / r["duplicate_of"]) if rule == "G3_duplicate" and r["duplicate_of"] else None
        tasks.append((rule, str(corpus / k[0] / k[1]), r, str(kd) if kd else None, min_own_entities))
    with cache.open("a", encoding="utf-8") as fh:
        def sink(res):
            (ds, oid), drop, v, ev = res
            done[(ds, oid, drop)] = (v, ev)
            fh.write(json.dumps({"dataset": ds, "ontology_id": oid, "drop_reason": drop,
                                 "verified": v, "evidence": ev}, ensure_ascii=False) + "\n")
        if workers <= 1:
            for t in tasks:
                sink(_verify(t))
        elif tasks:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for f in as_completed([ex.submit(_verify, t) for t in tasks]):
                    sink(f.result())
    out: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        k = mh.key(r)
        if mh.kept(r):
            continue
        rule = r["drop_reason"].split(":", 1)[0]
        if k in carried:                 # the previous check, on the same file
            out[rule].append({**carried[k], "path": r["path"]})
            continue
        v, ev = done[(*k, r["drop_reason"])]
        out[rule].append({**{c: r[c] for c in AUDIT_BASE}, "verified": v, **ev})
    return out


def previous_audit(release: Path) -> dict[Key, dict]:
    out = {}
    for f in sorted((release / "audit").glob("removed_*.csv")):
        for r in mh.read_csv(f):
            out[mh.key(r)] = r
    return out


# ------------------------------------------------------------------- changes

def verdict(r: dict | None) -> str:
    if r is None:
        return ""
    return r["drop_reason"].split(":", 1)[0][:2] if r.get("drop_reason") else "KEPT"


def alone(r: dict, min_own_entities: int = 1) -> str:
    """The verdict an ontology's own files give, before G3 (which depends on
    the other ontologies)."""
    v = verdict(r)
    if v in ("G1", "G2"):
        return v
    if int(r.get("n_own_entities") or 0) < min_own_entities:
        return "G4"
    if int(r.get("n_gt_patterns") or 0) == 0:
        return "G5"
    return "KEPT"


def pair_sets(prs) -> tuple[frozenset, frozenset]:
    prs = prs or []
    return (frozenset(p["pattern"] for p in prs),
            frozenset(p["pattern"] for p in prs if int(p["complete_reuse"])))


def is_g2a(r: dict) -> bool:
    return (r.get("drop_reason") or "").startswith("G2_pattern_copy:declares_pattern_iri")


def code_step(o: dict, c: dict, old_pairs, c_pairs, m: int) -> str:
    """'G2(a)', 'built-ins' or '' for the new gate on the previous files."""
    if alone(o, m) != alone(c, m):
        return "G2(a)" if is_g2a(c) else "built-ins"
    if verdict(o) == "KEPT" and alone(c, m) == "KEPT" and pair_sets(old_pairs) != pair_sets(c_pairs):
        return "built-ins"
    return ""


def reproduces(o: dict, legacy: dict | None, old_pairs, legacy_pairs, m: int) -> bool:
    """The previous gate's entity counting on the previous files gives the
    previous release's row back."""
    if legacy is None or alone(legacy, m) != alone(o, m):
        return False
    if alone(o, m) in ("G1", "G2"):
        return True
    if any((legacy.get(c) or "") != (o.get(c) or "") for c in CHECKED_COUNTS):
        return False
    return verdict(o) != "KEPT" or pair_sets(old_pairs) == pair_sets(legacy_pairs)


def change_rows(previous: list[dict], new: dict[Key, dict], removed: dict[Key, str],
                old_pairs: dict, new_pairs: dict, cf: dict, cf_pairs: dict,
                legacy: dict | None = None, legacy_pairs: dict | None = None,
                carried=(), min_own_entities: int = 1, restored=frozenset(),
                touched=None) -> list[dict]:
    """One row per ontology whose verdict, pairs or complete pairs changed, and
    one per restored file.

    ``new_pairs`` holds every analysed candidate's pairs, ``cf``/``cf_pairs`` the
    new gate on the previous files of the ontologies whose pattern files
    changed (``touched``; None: every ontology of ``cf``) or whose file was
    restored (``restored``), ``legacy``/``legacy_pairs`` the previous entity
    counting on the previous files. With ``legacy`` None, a built-ins cause is
    not yet checked.
    """
    m = min_own_entities
    out = []
    old = {mh.key(r): r for r in previous}
    order = [mh.key(r) for r in previous] + sorted(set(new) - set(old))
    for k in order:
        o, n = old.get(k), new.get(k)
        ov, nv = verdict(o), verdict(n)
        op = pair_sets(old_pairs.get(k)) if ov == "KEPT" else (frozenset(), frozenset())
        np_ = pair_sets(new_pairs.get(k)) if nv == "KEPT" else (frozenset(), frozenset())
        causes: list[str] = []
        if k in carried:
            causes.append("not re-gated")
        elif n is None:
            causes.append(removed.get(k, "unexplained"))
        elif o is None:
            causes.append("unexplained")
        else:
            changed = (ov, op) != (nv, np_)
            if not changed and k not in restored:
                continue
            if changed:
                c = cf.get(k, n)
                c_pairs = cf_pairs.get(k) if k in cf else new_pairs.get(k)
                step = code_step(o, c, old_pairs.get(k), c_pairs, m)
                if step == "built-ins" and legacy is not None and not reproduces(
                        o, legacy.get(k), old_pairs.get(k), (legacy_pairs or {}).get(k), m):
                    step = "unexplained"
                if step:
                    causes.append(step)
                # the new gate gives another row on the previous files: their
                # pattern files changed (attachment), or the restored bytes
                # (listed below) did
                if k in cf and (touched is None or k in touched) and (
                        alone(c, m) != alone(n, m) or (
                        alone(c, m) == "KEPT"
                        and pair_sets(c_pairs) != pair_sets(new_pairs.get(k)))):
                    causes.append("attachment")
                # G3 groups the ontologies that pass G1-G2. One that enters or
                # leaves G2 changes its G3 status through its own files;
                # otherwise the change comes from another ontology of its
                # duplicate group.
                if (ov == "G3") != (nv == "G3") and "G1" not in (alone(o, m), alone(n, m)) \
                        and "G2" not in (alone(o, m), alone(n, m)):
                    causes.append("order effect")
                if not causes and k not in restored:
                    causes.append("unexplained")
            if k in restored:
                causes.append("original bytes restored")
        causes = sorted(set(causes), key=CAUSES.index)
        out.append({
            "dataset": k[0], "ontology_id": k[1], "old_verdict": ov, "new_verdict": nv,
            "old_drop_reason": (o or {}).get("drop_reason", ""),
            "new_drop_reason": (n or {}).get("drop_reason", ""),
            "pairs_removed": ";".join(sorted(op[0] - np_[0])),
            "pairs_added": ";".join(sorted(np_[0] - op[0])),
            "complete_removed": ";".join(sorted(op[1] - np_[1])),
            "complete_added": ";".join(sorted(np_[1] - op[1])),
            "cause": "; ".join(causes),
        })
    return out


def g3_original_changed(previous: list[dict], new: dict[Key, dict]) -> list[Key]:
    """Duplicates that stay G3 but now point at another original (the copy
    they duplicated left the archive or no longer passes G1-G2). Their verdict
    did not change, so changes/ does not list them; the summary counts them."""
    out = []
    for r in previous:
        k = mh.key(r)
        n = new.get(k)
        if n is not None and verdict(r) == verdict(n) == "G3" \
                and r.get("duplicate_of") != n.get("duplicate_of"):
            out.append(k)
    return out


def needs_legacy(changes: list[dict]) -> list[Key]:
    return [(r["dataset"], r["ontology_id"]) for r in changes if "built-ins" in r["cause"]]


def touched_rows(previous_corpus: Path, corpus: Path, keys) -> list[Key]:
    """Ontologies whose pattern files (names or bytes) differ between archives."""
    out = []
    for ds, oid in keys:
        a, b = previous_corpus / ds / oid, corpus / ds / oid
        if not a.is_dir():
            raise SystemExit(f"{ds}/{oid} is not in the previous archive {previous_corpus}")
        if [(p.name, sha256(p)) for p in pattern_files(a)] != \
                [(p.name, sha256(p)) for p in pattern_files(b)]:
            out.append((ds, oid))
    return out


def release_pairs(release: Path) -> dict[Key, list[dict]]:
    """The pairs of the previous release's reuse views."""
    out: dict[Key, list[dict]] = {}
    for source in build_release.SOURCES:
        vdir = release / "views" / f"{source}-reuse"
        if (vdir / "pairs.csv").is_file():
            for p in mh.load_view(vdir)[0]:          # typed as the writers expect
                out.setdefault((source, p["ontology_id"]), []).append(p)
    return out


# -------------------------------------------------------------------- tables

def previous_views(release: Path) -> list[tuple[str, str]]:
    have = {p.name for p in (release / "views").iterdir()} if (release / "views").is_dir() else None
    return [(s, lv) for s in build_release.SOURCES for lv in build_release.LEVELS
            if have is None or f"{s}-{lv}" in have]


def write_views(out: Path, rows: list[dict], pairs: dict[Key, list[dict]],
                views: list[tuple[str, str]]) -> list[dict]:
    """Every view, as build_release.build_dataset selects and writes it."""
    summary = []
    for source, level in views:
        kept, all_pairs = [], []
        for r in build_release.select(rows, source, level):
            prs = pairs.get(mh.key(r)) or []
            if level == "complete":
                if not any(int(p["complete_reuse"]) for p in prs):
                    continue
            elif not prs:
                log(f"[WARN] {source}/{r['ontology_id']} passes the gate but yields no pair")
                continue
            all_pairs.extend(prs)
            kept.append(r)
        stats = build_release.write_view(out / "views" / f"{source}-{level}", source, level,
                                         kept, all_pairs, eol=EOL)
        summary.append({"dataset": f"{source}-{level}", **stats})
    return summary


def check_pairs(keys: list[Key], corpus: Path, pairs: dict[Key, list[dict]],
                workers: int = 1) -> list[Key]:
    """The ontologies whose pairs differ from build_release.pair_rows."""
    tasks = [(str(corpus / ds / oid), ds) for ds, oid in keys]
    got: dict[Key, list[dict]] = {}
    if workers <= 1:
        for t in tasks:
            got[(t[1], Path(t[0]).name)] = view_pairs(Path(t[0]), t[1])
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_view_pairs_task, t): t for t in tasks}
            for f in as_completed(futs):
                t = futs[f]
                got[(t[1], Path(t[0]).name)] = f.result()

    def norm(prs):
        return json.loads(json.dumps(prs or [], sort_keys=True))
    return [k for k in keys if norm(got[k]) != norm(pairs.get(k))]


def _view_pairs_task(t: tuple) -> list[dict]:
    return view_pairs(Path(t[0]), t[1])


def file_sha(p: Path) -> str:
    """sha256 of a file of the repository as git stores it, with LF line ends:
    a Windows checkout (core.autocrlf) has CRLF, and the same commit must give
    the same digest on every machine."""
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def inputs() -> dict[str, str]:
    files = sorted((HERE / "odpqual").glob("*.py")) + [HERE / "odpqual" / "pattern_catalogue.csv"]
    files += [HERE / f for f in ("rebuild_release.py", "build_manifest.py", "build_release.py",
                                 "merge_harvest.py", "audit_filters.py", "verify_reproduction.py")]
    return {f"pipeline/{p.relative_to(HERE).as_posix()}": file_sha(p) for p in files if p.is_file()}


def gate_table(rows: list[dict]) -> dict[str, dict]:
    from types import SimpleNamespace
    from odpqual.gate import gate_summary
    per: dict[str, list] = {}
    for r in rows:
        per.setdefault(r["dataset"], []).append(SimpleNamespace(
            drop_reason=r["drop_reason"], n_complete_patterns=int(r["n_complete_patterns"] or 0)))
    return {ds: gate_summary(recs) for ds, recs in per.items()}


# ---------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True, help="the major version, e.g. 2.0.0")
    ap.add_argument("--corpus", required=True, type=Path,
                    help="the archive to gate, release layout <corpus>/<dataset>/<id>/")
    ap.add_argument("--previous", required=True, type=Path,
                    help="the previous release's tables (MANIFEST.csv, views/, additions/)")
    ap.add_argument("--previous-corpus", required=True, type=Path,
                    help="the previous release's archive, to attribute each change")
    ap.add_argument("--excluded-owners", type=Path,
                    help="CSV with an owner column: the only rows allowed to leave")
    ap.add_argument("--work", required=True, type=Path, help="caches and the summary")
    ap.add_argument("--out", required=True, type=Path, help="where the tables are written")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--big-mb", type=float, default=50.0,
                    help="files above this many MB are analysed last, one at a time")
    ap.add_argument("--skip-big", action="store_true", help="leave the large files pending")
    ap.add_argument("--only", nargs="*", default=None, help="analyse only these <dataset>/<id>")
    ap.add_argument("--carry-forward", nargs="*", default=[],
                    help="<dataset>/<id> whose previous row is kept, not re-gated "
                         "(a file too large for this machine): never analysed, and "
                         "listed as such")
    ap.add_argument("--restored", type=Path,
                    help="CSV (dataset, ontology_id, previous_sha256, sha256, ...) of the "
                         "files restored to the bytes first retrieved: the only files "
                         "allowed to differ from the hash the previous release recorded")
    ap.add_argument("--min-free-gb", type=float, default=1.5,
                    help="a file above --big-mb is not started, or is stopped, while the "
                         "machine has less free memory than this (GiB); 0 = no watchdog")
    ap.add_argument("--min-own-entities", type=int, default=1)
    a = ap.parse_args(argv)
    t_start = time.time()
    m = a.min_own_entities
    version = a.version.lstrip("v")

    prev_rows = mh.read_csv(a.previous / "MANIFEST.csv")
    prev_cols = mh.read_header(a.previous / "MANIFEST.csv")
    old = {mh.key(r): r for r in prev_rows}
    dirs = corpus_dirs(a.corpus)
    extra = sorted(set(dirs) - set(old))
    if extra:
        raise SystemExit(f"{len(extra)} ontologies are not in the previous release "
                         "(a major version adds none; merge_harvest.py adds them): "
                         + ", ".join(f"{d}/{o}" for d, o in extra[:20]))
    removed = removed_rows(prev_rows, set(dirs), load_owners(a.excluded_owners))
    carry = [k for k in parse_keys(a.carry_forward) if k in dirs]
    restored = load_restored(a.restored)
    stale = [k for k, r in restored.items()
             if k not in dirs or r.get("previous_sha256") != old[k].get("content_sha256")]
    if stale:
        raise SystemExit(f"{len(stale)} files of --restored are not in the archive or were "
                         "recorded with another hash by the previous release: "
                         + ", ".join(f"{d}/{o}" for d, o in stale[:20]))
    both = [k for k in carry if k in restored]
    if both:
        raise SystemExit("a restored file is gated again, never carried forward: "
                         + ", ".join(f"{d}/{o}" for d, o in both))

    # 1. analyse (a carried ontology never: this machine cannot hold it)
    t0 = time.time()
    cache = a.work / "analysis"
    in_cache = [k for k in carry if k in read_cache(cache)]
    if in_cache:
        log("[carry] analysed in the cache, carried all the same (drop them from "
            "--carry-forward to use the analysis): " + ", ".join(f"{d}/{o}" for d, o in in_cache))
    rows = analyse_corpus(a.corpus, cache, big_mb=a.big_mb, skip_big=a.skip_big,
                          only=a.only, workers=a.workers, min_free_gb=a.min_free_gb,
                          keys=[k for k in dirs if k not in carry])
    left = [k for k in dirs if k not in rows and k not in carry]
    if left:
        raise SystemExit(f"{len(left)} ontologies are not analysed yet: "
                         + ", ".join(f"{d}/{o}" for d, o in left[:50])
                         + ". Analyse them (--only) on a machine that can hold them, or name "
                           "them in --carry-forward to keep their previous rows.")
    t_analyse = time.time() - t0
    for k in carry:
        rows[k] = carried_row(old[k], dirs[k])

    def archived_hash(k: Key) -> str:
        if k not in carry:
            return rows[k].get("content_sha256") or ""
        main = main_ontology_file(dirs[k])
        return sha256(main) if main is not None else ""
    def recorded_hash(k: Key) -> str:
        return restored[k]["sha256"] if k in restored else (old[k].get("content_sha256") or "")
    changed_files = [k for k in dirs if archived_hash(k) != recorded_hash(k)]
    if changed_files:
        raise SystemExit(f"{len(changed_files)} ontology files differ from the hash the previous "
                         "release recorded (or --restored gives): "
                         + ", ".join(f"{d}/{o}" for d, o in changed_files[:20]))

    # 2. gate in the order the release was built
    versions = load_additions(a.previous / "additions")
    gated, steps = gate_in_build_order(rows, versions, m)
    manifest = manifest_rows(prev_rows, gated)

    # pairs: from the analysis, checked against build_release.pair_rows
    old_pairs = release_pairs(a.previous)
    new_pairs = cached_pairs(cache)
    for k in carry:
        new_pairs[k] = old_pairs.get(k, [])
    kept_keys = [mh.key(r) for r in manifest if mh.kept(r)]
    small = [k for k in kept_keys if k not in carry and (main_ontology_file(dirs[k]).stat().st_size
                                                          <= a.big_mb * MB)]
    t0 = time.time()
    bad = check_pairs(small, a.corpus, new_pairs, a.workers)
    if bad:
        raise SystemExit(f"{len(bad)} ontologies' pairs differ from build_release.pair_rows: "
                         + ", ".join(f"{d}/{o}" for d, o in bad[:20]))
    log(f"[pairs] {len(small)} ontologies checked against build_release.pair_rows "
        f"({time.time() - t0:.0f}s)")

    # 3. audit
    t0 = time.time()
    prev_audit = previous_audit(a.previous)
    audit = audit_removals(manifest, a.corpus, a.work / "audit.jsonl", a.workers, m,
                           carried={k: prev_audit[k] for k in carry if k in prev_audit})
    t_audit = time.time() - t0
    disputed = [r for rs in audit.values() for r in rs if r.get("verified") != "ok"]
    if disputed:
        for r in disputed[:30]:
            log(f"[DISPUTED] {r['dataset']}/{r['ontology_id']} {r['drop_reason']}: "
                f"{r.get('evidence', '')}")
        log(f"{len(disputed)} removals are DISPUTED; nothing was written")
        return 1

    # 5. changes: the new gate on the previous files, then the previous counting
    t0 = time.time()
    present = [k for k in dirs if k not in carry]
    touched = touched_rows(a.previous_corpus, a.corpus, present)
    cf_cache = a.work / "new-gate-previous-files"
    cf = analyse_corpus(a.previous_corpus, cf_cache,
                        keys=touched + sorted(set(restored) - set(touched)),
                        big_mb=a.big_mb, workers=a.workers, min_free_gb=a.min_free_gb)
    cf_pairs = cached_pairs(cf_cache)
    new = {mh.key(r): r for r in manifest}
    first = change_rows(prev_rows, new, removed, old_pairs, new_pairs, cf, cf_pairs,
                        carried=set(carry), min_own_entities=m, restored=set(restored),
                        touched=set(touched))
    lg_keys = needs_legacy(first)
    lg_cache = a.work / "previous-gate-previous-files"
    legacy = analyse_corpus(a.previous_corpus, lg_cache, keys=lg_keys, big_mb=a.big_mb,
                            workers=a.workers, legacy=True, min_free_gb=a.min_free_gb)
    changes = change_rows(prev_rows, new, removed, old_pairs, new_pairs, cf, cf_pairs,
                          legacy, cached_pairs(lg_cache), set(carry), m, set(restored),
                          set(touched))
    t_changes = time.time() - t0

    # 4. write
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    mh.write_csv(out / "MANIFEST.csv", manifest, prev_cols)
    views = previous_views(a.previous)
    stats = write_views(out, manifest, new_pairs, views)
    ds_cols = (mh.read_header(a.previous / "dataset_statistics.csv")
               if (a.previous / "dataset_statistics.csv").is_file() else list(stats[0]))
    mh.write_csv(out / "dataset_statistics.csv", stats, ds_cols)
    mh.write_gate_summary(manifest, out, m)
    audit_dir = out / "audit"
    for rule in mh.AUDIT_RULES:
        (audit_dir / f"removed_{rule}.csv").unlink(missing_ok=True)
    (audit_dir / "audit_summary.csv").unlink(missing_ok=True)
    mh.append_audit(audit_dir, audit)
    if (a.previous / "additions").is_dir() and out.resolve() != a.previous.resolve():
        for f in sorted((a.previous / "additions").glob("v*.csv")):
            (out / "additions").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, out / "additions" / f.name)
    mh.write_csv(out / "changes" / f"v{version}.csv", changes, CHANGE_COLUMNS)

    # the summary
    tokens = Counter(c for r in changes for c in r["cause"].split("; "))
    transitions: dict[str, Counter] = defaultdict(Counter)
    for r in changes:
        for c in r["cause"].split("; "):
            transitions[c][f"{r['old_verdict'] or '-'}->{r['new_verdict'] or '-'}"] += 1
    relabelled = sum(1 for k, r in new.items() if k in old and is_g2a(r)
                     and verdict(old[k]) == "G2" and not is_g2a(old[k]))
    coverage = sum(
        1 for k in kept_keys if k in old and verdict(old[k]) == "KEPT"
        and pair_sets(old_pairs.get(k)) == pair_sets(new_pairs.get(k))
        and {p["pattern"]: (str(p["n_pattern_entities"]), str(p["n_reused_entities"]))
             for p in old_pairs.get(k, [])}
        != {p["pattern"]: (str(p["n_pattern_entities"]), str(p["n_reused_entities"]))
            for p in new_pairs.get(k, [])})
    summary = {
        "version": version,
        "previous_gate": gate_table(prev_rows),
        "gate": gate_table(manifest),
        "build_order": [list(s) for s in steps],
        "views": {s["dataset"]: s for s in stats},
        "changes": {"rows": len(changes), "by_cause": dict(tokens),
                    "transitions": {c: dict(t) for c, t in transitions.items()},
                    "g2_relabelled_as_g2a": relabelled,
                    "g3_original_changed": [f"{d}/{o}" for d, o in g3_original_changed(prev_rows, new)],
                    "kept_rows_with_same_pairs_but_other_counts": coverage},
        "pattern_files_changed": len(touched),
        "removed": {f"{d}/{o}": c for (d, o), c in removed.items()},
        "carried_forward": [f"{d}/{o}" for d, o in carry],
        "unexplained": [f"{r['dataset']}/{r['ontology_id']}" for r in changes
                        if "unexplained" in r["cause"]],
        "audit": {rule: dict(Counter(r["verified"] for r in rs)) for rule, rs in audit.items()},
        "seconds": {"analyse": round(t_analyse), "audit": round(t_audit),
                    "changes": round(t_changes), "total": round(time.time() - t_start)},
        "inputs": inputs(),
        "environment": build_environment(),
    }
    a.work.mkdir(parents=True, exist_ok=True)
    (a.work / f"v{version}-summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline=EOL)

    for ds, g in summary["gate"].items():
        log(f"[gate] {ds}: " + ", ".join(f"{k}={v}" for k, v in g.items()))
    log(f"[changes] {len(changes)} ontologies: " + ", ".join(f"{c} {n}" for c, n in tokens.items()))
    if summary["unexplained"]:
        log(f"[WARN] {len(summary['unexplained'])} changes are unexplained: "
            + ", ".join(summary["unexplained"][:20]))
    log(f"[OK] v{version} written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
