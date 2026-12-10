#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_gt.py -- freeze the UC1 ground truth of one ODP-Reuse release.

UC1 asks a method to partition a host ontology's entities into reused pattern
instances.  This tool writes, from a release (``MANIFEST.csv`` and
``views/<dataset>-reuse/pairs.csv``) and its corpus, everything the scorer needs
and nothing a method may use:

  gt_instances.jsonl  one line per (dataset, ontology, pattern) pair with a
                      non-empty overlap: the reused entity IRIs, sorted.
  gt_hosts.jsonl      one line per ontology: its entity universe (the WIDE
                      entity set the methods partition), the main file, its
                      SHA-256 and whether that matches MANIFEST.content_sha256.
  gt_mismatches.csv   every disagreement with the release (see below).
  gt_meta.json        inputs by name and SHA-256, the code that ran (commit,
                      dirty flag, digest of the code files), counts.  No
                      absolute path: the frozen ground truth is committed.

Repository groups are not frozen here: ``score_uc1.py --groups`` reads UC2's
groups (``use-cases/odp-recommendation/groups/``), so both use cases resample
the same groups (review C-5).

ENTITIES ARE THE GATE'S
    Host and pattern entities come from ``odpqual.gate.analyse_ontology`` --
    the function the quality gate itself runs -- so the frozen ground truth
    cannot drift from the gate: parse, strip annotations, WIDE entity set,
    instance = host entities & pattern entities.  Whatever definition of an
    entity the pipeline uses at release time is the one frozen here.

CHECKED AGAINST THE RELEASE
    Every pair's entity count must equal the view's ``n_reused_entities``;
    every view pair must be recomputed and no extra pair may appear; the host
    universe must have MANIFEST's ``n_entities_wide``.  Any disagreement is a
    row of ``gt_mismatches.csv``, ``consistent_with_view: false`` in
    ``gt_meta.json`` and, by default, exit status 1; ``score_uc1.py`` refuses
    such a ground truth.  A host left without an instance means the release
    and the ground truth were built from different code or files: rebuild,
    never score around it.  Run with ``--on-mismatch warn`` only to inspect an
    older release against a newer pipeline.

NO MACHINE PATH IN AN IRI (review C-7 item 4)
    An IRI written relative to its file resolves against the base the parser
    is given.  odpqual gives a fixed one (``file:///odp-reuse/corpus/<dataset>/
    <id>/<file>``); an older odpqual gave the file's absolute location, and the
    ground truth then carried the machine's path (a user name under
    ``C:\\Users\\<name>``).  Any ``file:`` IRI that holds a local path or the
    corpus root is refused: nothing but ``gt_meta.json`` and a redacted
    ``gt_machine_paths.csv`` is written, a stale ground truth in ``--out`` is
    removed, and the exit status is 1.  There is no option to override it.

Usage
-----
    python -I tools/make_gt.py --release ../../release-iri \
        --corpus-root C:/odp200/plain --out benchmark/uc1/v2.0.0
    (--ids FILE: only the 'dataset/ontology_id' lines of FILE, for a preview)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import platform
import sys
from pathlib import Path

_USECASE = Path(__file__).resolve().parent.parent
_REPO = _USECASE.parent.parent
_PIPELINE = _REPO / "pipeline"
for _p in (_USECASE, _PIPELINE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

logging.getLogger("rdflib").setLevel(logging.ERROR)

from odpqual.gate import analyse_ontology, main_ontology_file, pattern_files  # noqa: E402

from extractbench import provenance as P  # noqa: E402

MISMATCH_COLS = ["dataset", "ontology_id", "pattern", "kind", "view_n",
                 "computed_n", "detail"]
MACHINE_PATH_COLS = ["dataset", "ontology_id", "where", "iri_redacted"]
GT_FILES = ("gt_instances.jsonl", "gt_hosts.jsonl")


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def read_ids(path: Path) -> set[tuple[str, str]]:
    """{(dataset, ontology_id)} from 'dataset/ontology_id' lines."""
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            ds, _sep, oid = line.partition("/")
            out.add((ds, oid))
    return out


def host_ground_truth(onto_dir: Path, dataset: str):
    """(record, {pattern stem: reused entities}) exactly as the gate sees them."""
    rec = analyse_ontology(onto_dir, dataset)
    gt = {}
    for stem in sorted(rec.patterns):
        inter = rec.entities & rec.patterns[stem]
        if inter:
            gt[stem] = inter
    return rec, gt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", type=Path, required=True,
                    help="release directory holding MANIFEST.csv and views/")
    ap.add_argument("--corpus-root", type=Path, required=True,
                    help="plain corpus with <dataset>/<ontology_id>/ folders; "
                         "use a short root on Windows (MAX_PATH)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--datasets", nargs="*", default=["github", "noOBO"],
                    help="DOS-DP (OBO) is not part of UC1; see README")
    ap.add_argument("--ids", type=Path, default=None,
                    help="only the ontologies of this file ('dataset/"
                         "ontology_id' lines), e.g. for a preview")
    ap.add_argument("--on-mismatch", choices=("fail", "warn"), default="fail")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    # absolute and normalised, links not followed (a short link to the corpus
    # is how Windows stays under 260 characters; see run_uc1.py)
    for a in ("release", "corpus_root", "out", "ids"):
        v = getattr(args, a)
        if isinstance(v, Path):
            setattr(args, a, Path(os.path.abspath(v)))
    args.out.mkdir(parents=True, exist_ok=True)
    only = read_ids(args.ids) if args.ids else None

    manifest_path = args.release / "MANIFEST.csv"
    manifest = {(r["dataset"], r["ontology_id"]): r for r in _read_csv(manifest_path)}

    instances: list[dict] = []
    hosts: list[dict] = []
    mismatches: list[dict] = []
    view_hashes: dict[str, str] = {}

    def mismatch(ds, oid, pattern, kind, view_n="", computed_n="", detail=""):
        mismatches.append({"dataset": ds, "ontology_id": oid, "pattern": pattern,
                           "kind": kind, "view_n": view_n,
                           "computed_n": computed_n, "detail": detail})

    for ds in args.datasets:
        view = args.release / "views" / f"{ds}-reuse" / "pairs.csv"
        view_hashes[f"{ds}-reuse/pairs.csv"] = _sha_file(view)
        by_onto: dict[str, dict[str, dict]] = {}
        for r in _read_csv(view):
            by_onto.setdefault(r["ontology_id"], {})[r["pattern"]] = r
        ids = sorted(by_onto)
        if only is not None:
            ids = [o for o in ids if (ds, o) in only]
        if args.limit:
            ids = ids[:args.limit]
        for i, oid in enumerate(ids, 1):
            onto_dir = args.corpus_root / ds / oid
            if not onto_dir.is_dir():
                mismatch(ds, oid, "", "no_ontology_dir", detail=f"{ds}/{oid}")
                continue
            rec, gt = host_ground_truth(onto_dir, ds)
            if rec.drop_reason:
                mismatch(ds, oid, "", "dropped_by_gate", detail=rec.drop_reason)
            main_f = main_ontology_file(onto_dir)
            m = manifest.get((ds, oid), {})
            sha_ok = bool(m) and rec.content_sha256 == m.get("content_sha256")
            if m and str(len(rec.entities)) != str(m.get("n_entities_wide", "")):
                mismatch(ds, oid, "", "n_entities", m.get("n_entities_wide", ""),
                         len(rec.entities))
            pfiles = {p.stem: p for p in pattern_files(onto_dir)}
            for stem, vr in by_onto[oid].items():
                if int(vr.get("n_label_entities") or 0):
                    mismatch(ds, oid, stem, "label_gt_unsupported",
                             detail="UC1 freezes the IRI ground truth only")
                if stem not in gt:
                    mismatch(ds, oid, stem, "missing", vr["n_reused_entities"], 0)
                elif len(gt[stem]) != int(vr["n_reused_entities"]):
                    mismatch(ds, oid, stem, "count", vr["n_reused_entities"],
                             len(gt[stem]))
            for stem in gt:
                if stem not in by_onto[oid]:
                    mismatch(ds, oid, stem, "extra", "", len(gt[stem]))
            for stem, ents in gt.items():
                pents = rec.patterns[stem]
                pf = pfiles.get(stem)
                instances.append({
                    "dataset": ds, "ontology_id": oid, "pattern": stem,
                    "pattern_file": (pf.relative_to(args.corpus_root).as_posix()
                                     if pf else ""),
                    "n_pattern_entities": len(pents),
                    "n_reused_entities": len(ents),
                    "complete_reuse": int(pents <= rec.entities),
                    "entities": sorted(ents),
                })
            hosts.append({
                "dataset": ds, "ontology_id": oid,
                "main_file": (main_f.relative_to(args.corpus_root).as_posix()
                              if main_f else ""),
                "content_sha256": rec.content_sha256,
                "sha256_ok": sha_ok,
                "n_entities": len(rec.entities),
                "n_gt": len(gt),
                "entities": sorted(rec.entities),
            })
            if i % 50 == 0:
                print(f"  {ds}: {i}/{len(ids)}", flush=True)

    key = lambda r: (r["dataset"], r["ontology_id"], r.get("pattern", ""))  # noqa: E731
    roots = [args.corpus_root, args.release]
    bad = [{"dataset": h["dataset"], "ontology_id": h["ontology_id"],
            "where": "host", "iri_redacted": P.redact(iri, roots)}
           for h in hosts for iri in P.machine_path_iris(h["entities"], roots)]
    bad += [{"dataset": x["dataset"], "ontology_id": x["ontology_id"],
             "where": f"instance:{x['pattern']}",
             "iri_redacted": P.redact(iri, roots)}
            for x in instances
            for iri in P.machine_path_iris(x["entities"], roots)]
    if bad:
        # Never write a ground truth that names the machine: remove a stale
        # one, so no later step can score it by mistake.
        for f in GT_FILES:
            (args.out / f).unlink(missing_ok=True)
    else:
        with (args.out / "gt_instances.jsonl").open("w", encoding="utf-8",
                                                    newline="\n") as fh:
            for r in sorted(instances, key=key):
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        with (args.out / "gt_hosts.jsonl").open("w", encoding="utf-8",
                                                newline="\n") as fh:
            for r in sorted(hosts, key=key):
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tables = [("gt_mismatches.csv", mismatches, MISMATCH_COLS)]
    if bad:
        tables.append(("gt_machine_paths.csv", bad, MACHINE_PATH_COLS))
    else:
        (args.out / "gt_machine_paths.csv").unlink(missing_ok=True)
    for name, rows, cols in tables:
        with (args.out / name).open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
            w.writeheader()
            w.writerows(sorted(rows, key=key))

    import rdflib
    meta = {
        "tool": "make_gt.py",
        # by name (repository-relative inside the repository), never by path
        "release": P.rel_to(args.release, _REPO) or args.release.name,
        "manifest": P.file_ref(manifest_path),
        "manifest_sha256": _sha_file(manifest_path),
        "views_sha256": view_hashes,
        "corpus_root": args.corpus_root.name,
        "ids": P.file_ref(args.ids) if args.ids else None,
        "datasets": args.datasets,
        "entity_definition": {
            f: _sha_file(_PIPELINE / "odpqual" / f)
            for f in ("entities.py", "gate.py")},
        "code": P.code_state(_REPO, "make_gt.py"),
        "argv": P.sanitize_argv(
            ["make_gt.py", *(sys.argv[1:] if argv is None else argv)], _REPO),
        "n_ontologies": {ds: sum(1 for h in hosts if h["dataset"] == ds)
                         for ds in args.datasets},
        "n_pairs": {ds: sum(1 for x in instances if x["dataset"] == ds)
                    for ds in args.datasets},
        "n_pairs_ge3": {ds: sum(1 for x in instances if x["dataset"] == ds
                                and x["n_reused_entities"] >= 3)
                        for ds in args.datasets},
        "n_hosts_without_gt": sum(1 for h in hosts if not h["n_gt"]),
        "n_mismatches": len(mismatches),
        "n_machine_path_iris": len(bad),
        "refused": "machine_path_iris" if bad else "",
        "consistent_with_view": not mismatches and not bad,
        "n_sha256_mismatch": sum(1 for h in hosts if not h["sha256_ok"]),
        "python": platform.python_version(),
        "rdflib": rdflib.__version__,
    }
    (args.out / "gt_meta.json").write_text(json.dumps(meta, indent=2),
                                           encoding="utf-8")
    if bad:
        print(f"[REFUSED] {len(bad)} ground-truth IRIs are file: URIs that "
              f"carry a machine path (a relative IRI resolved against the "
              f"file's location); no ground truth written. Redacted list: "
              f"gt_machine_paths.csv. First: {bad[0]['iri_redacted']}",
              flush=True)
        return 1
    print(f"[OK] {len(hosts)} ontologies, {len(instances)} pairs -> "
          f"{args.out.name}")
    if mismatches:
        print(f"[{'FAIL' if args.on_mismatch == 'fail' else 'WARN'}] "
              f"{len(mismatches)} disagreements with the release -> "
              f"gt_mismatches.csv", flush=True)
        if args.on_mismatch == "fail":
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
