#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stage_pr_additions.py -- stage Paper & Repository ontologies listed for a new version.

The quarterly harvest adds GitHub files that code search finds. A Paper &
Repository (P&R) ontology is found by reading papers, so it is added from a
reviewed list instead (scholar/input/pr_additions_v2.1.0.csv for v2.1.0, the
WOP 2025 and 2026 proceedings). This script fetches every listed file, checks
it against the hash of the file that was reviewed, and writes the layout that
build_manifest.py, merge_harvest.py and build_provenance.py read:

    <root>/<dataset folder>/<ontology_id>/<ontology_id><suffix>
    <root>/<dataset folder>/<ontology_id>/patterns/<stem><suffix>

LIST COLUMNS (UTF-8 CSV with a header row; other columns, e.g. paper, are kept
for the reader and ignored here)

    dataset         noOBO (Paper & Repository) or OBO (DOS-DP); GitHub files come
                    from the harvest
    ontology_id     the folder name: letters, digits, '.', '_' and '-'
    url             where the file is fetched: a commit-pinned URL wherever one
                    exists (raw.githubusercontent.com/<owner>/<repo>/<40-hex sha>/...),
                    otherwise a Web Archive snapshot (web.archive.org/web/<time>id_/<url>)
    sha256          the sha256 of the reviewed file (required)
    patterns        the pattern files the paper names, "stem=url" separated by
                    " | "; the attached file is the one whose ontology IRI is the
                    pattern's, as the gate's pattern catalogue locates it
    pattern_sha256  their sha256, in the same order, separated by " | " (required)

Every file must have exactly the reviewed bytes. One failed row stages nothing:
the version adds the whole list or nothing. Downloads are untrusted data: they
are written, never parsed or executed here.

With --snapshot, the staged ontology files are also zipped (members dated by
the download) for build_provenance.py --pr-snapshot, which takes retrieved_at
from it.

    python pipeline/stage_pr_additions.py --list scholar/input/pr_additions_v2.1.0.csv \\
        --root harvest --snapshot harvest/pr-snapshot.zip

Exit status: 0 staged, 1 any problem (nothing staged).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_manifest import DATASETS  # noqa: E402

RDF_SUFFIXES = (".owl", ".ttl", ".rdf", ".xml", ".n3", ".nt", ".trig", ".jsonld")
STAGED_DATASETS = ("noOBO", "OBO")          # GitHub files come from the harvest
RX_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
RX_SHA = re.compile(r"^[0-9a-f]{64}$")
USER_AGENT = "odp-reuse-stage-pr-additions"


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r:    # noqa: S310 - listed, hash-checked URLs
        return r.read()


def suffix(url: str) -> str:
    s = PurePosixPath(urllib.parse.urlparse(url).path).suffix.lower()
    if s not in RDF_SUFFIXES:
        raise ValueError(f"{url}: '{s or '(no suffix)'}' is not a suffix the gate reads")
    return s


def checked(url: str, want: str, what: str) -> bytes:
    data = fetch(url)
    if not data:
        raise ValueError(f"{what}: empty file")
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise ValueError(f"{what}: sha256 {got[:12]} is not the reviewed {want[:12]}")
    return data


def plan(rows: list[dict]) -> tuple[list[dict], list[str]]:
    """The rows as staging steps, and every problem found before anything is fetched."""
    problems, steps, seen = [], [], {}
    for n, r in enumerate(rows, start=2):                     # line 1 is the header
        ds, oid = (r.get("dataset") or "").strip(), (r.get("ontology_id") or "").strip()
        where = f"line {n} ({ds}/{oid})"
        if ds not in STAGED_DATASETS:
            problems.append(f"{where}: dataset must be one of {', '.join(STAGED_DATASETS)}")
            continue
        if not RX_ID.match(oid):
            problems.append(f"{where}: ontology_id is not a plain folder name")
            continue
        if (ds, oid.lower()) in seen:
            problems.append(f"{where}: same folder as line {seen[ds, oid.lower()]} on a "
                            "case-insensitive file system")
            continue
        seen[ds, oid.lower()] = n
        url, sha = (r.get("url") or "").strip(), (r.get("sha256") or "").strip().lower()
        if not RX_SHA.match(sha):
            problems.append(f"{where}: sha256 of the reviewed file is missing or malformed")
            continue
        entries = [e.strip() for e in (r.get("patterns") or "").split(" | ") if e.strip()]
        shas = [s.strip().lower() for s in (r.get("pattern_sha256") or "").split(" | ") if s.strip()]
        if len(shas) != len(entries) or not all(RX_SHA.match(s) for s in shas):
            problems.append(f"{where}: every pattern file needs the sha256 of the reviewed file")
            continue
        patterns = []
        for entry, psha in zip(entries, shas):
            stem, _, purl = entry.partition("=")
            stem, purl = stem.strip(), purl.strip()
            if not RX_ID.match(stem) or not purl:
                problems.append(f"{where}: pattern entry '{entry}' is not stem=url")
                continue
            patterns.append((stem, purl, psha))
        try:
            suffixes = [suffix(url)] + [suffix(p[1]) for p in patterns]
        except ValueError as exc:
            problems.append(f"{where}: {exc}")
            continue
        steps.append({"dataset": ds, "id": oid, "url": url, "sha": sha, "suffix": suffixes[0],
                      "patterns": [(s, u, h, x) for (s, u, h), x in zip(patterns, suffixes[1:])]})
    return steps, problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", required=True, type=Path, help="the reviewed list (see LIST COLUMNS)")
    ap.add_argument("--root", required=True, type=Path, help="data root to stage into")
    ap.add_argument("--snapshot", type=Path, help="also zip the staged ontology files here")
    a = ap.parse_args(argv)

    with a.list.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    steps, problems = plan(rows)
    if not rows:
        problems.append(f"{a.list}: no rows")
    for s in steps:
        if (a.root / DATASETS[s["dataset"]] / s["id"]).exists():
            problems.append(f"{s['dataset']}/{s['id']}: already staged under {a.root}")
    staged = []
    if not problems:
        for s in steps:
            d = a.root / DATASETS[s["dataset"]] / s["id"]
            try:
                files = {d / f"{s['id']}{s['suffix']}":
                         checked(s["url"], s["sha"], f"{s['dataset']}/{s['id']}")}
                for stem, purl, psha, psuffix in s["patterns"]:
                    files[d / "patterns" / f"{stem}{psuffix}"] = checked(
                        purl, psha, f"{s['dataset']}/{s['id']} pattern {stem}")
            except Exception as exc:  # noqa: BLE001 - reported; nothing of the list stays
                problems.append(f"{s['dataset']}/{s['id']}: {type(exc).__name__}: {exc}")
                break
            (d / "patterns").mkdir(parents=True)
            staged.append(d)
            for path, data in files.items():
                path.write_bytes(data)
            print(f"[OK] {s['dataset']}/{s['id']}: {len(files) - 1} pattern file(s), "
                  f"sha256 {s['sha'][:12]}")
    if problems:
        for d in staged:
            shutil.rmtree(d, ignore_errors=True)
        for p in problems:
            print(f"::error::{p}")
        print(f"nothing staged: {len(problems)} problem(s)")
        return 1
    if a.snapshot:
        a.snapshot.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(a.snapshot, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for d in staged:
                for p in sorted(d.iterdir()):
                    if p.is_file():
                        zf.write(p, "snapshot/" + p.relative_to(a.root).as_posix())
    print(f"staged {len(staged)} ontologies under {a.root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
