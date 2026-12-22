#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pack_uc1.py -- the raw UC1 outputs as one deterministic tar.gz (review C-4).

The score tables and the frozen ground truth are committed; the raw
per-ontology outputs behind them are not.  They go to the GitHub release of
the version as this one archive (the Zenodo records hold the dataset only),
and ``score_uc1.py --raw-archive`` records its SHA-256 in ``score_meta.json``.

What is packed
    --run VARIANT=DIR      a run_uc1.py output: ``onto/<dataset>/<key>.json``
                           and ``run_meta*.json``.  An unfinished atomic write
                           (``<key>.tmp<pid>``) is left out.
    --methods VARIANT=DIR  a run_method_eval.py output: ``predictions.jsonl``
                           without the one-cluster and singleton partitions
                           (``all_in_one``, ``singletons``: score_uc1.py
                           builds those itself and never reads them),
                           ``run_meta.json``, ``lawrynowicz_mining_stats.json``
                           and ``methods_skipped.csv``.  The legacy matched-F1
                           files are left out.
    Both are repeatable (both corpora; a support-sensitivity run).  Each input
    becomes ``<root>/<its folder name>/...``, so folder names must differ.

    ``<root>/pack_meta.json`` ties every file to what score_meta.json records:
    a run tree by the same digest (``provenance.run_tree_digest``), a
    predictions file by the SHA-256 of the file that was scored (``source``)
    beside that of the archived, filtered copy.  ``<root>/SHA256SUMS`` lists
    every other member (``sha256sum -c`` format).  pack_meta.json also records
    the code state (commit, dirty flag, digest).

Determinism
    Members are regular files only, sorted by name, with mtime ``--mtime``
    (default 0), mode 0644, owner and group 0 with empty names, in POSIX.1-2001
    (pax) format; the gzip header carries no file name and time 0.  Packing
    the same outputs twice -- from any folder, with any file times -- gives the
    same bytes (with the same code state, which pack_meta.json records).

No machine path is published
    Every packed text is checked (``provenance.machine_paths_in``): an
    absolute local path, or a ``file:`` IRI carrying one, anywhere -- metadata,
    an error message, an entity or a predicted cluster -- refuses the whole
    archive (exit 1) and nothing is written.  Entities resolved against the
    fixed corpus base (``file:///odp-reuse/corpus/...``) are not machine paths.

Usage
-----
    python -I tools/pack_uc1.py --out C:/tmp/uc1_v200/uc1-v2.0.0-raw.tar.gz \
        --run hashed=results/uc1-v200-hashed --run plain=results/uc1-v200-plain \
        --methods hashed=results/uc1-v200-methods-hashed \
        --methods plain=results/uc1-v200-methods-plain
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path

_USECASE = Path(__file__).resolve().parent.parent
_REPO = _USECASE.parent.parent
for _p in (_USECASE, _REPO / "pipeline"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from extractbench import provenance as P  # noqa: E402

VARIANTS = ("plain", "hashed")
DEGENERATE = ("all_in_one", "singletons")
METHOD_FILES = ("predictions.jsonl", "run_meta.json",
                "lawrynowicz_mining_stats.json", "methods_skipped.csv")
SUFFIX = ".tar.gz"
_SPOOL = 32 << 20          # filtered predictions above this go to a temp file


def _check(obj, where: str, problems: list[str]) -> None:
    for s in P.machine_paths_in(obj):
        problems.append(f"{where}: {s[:160]}")


def _json(path: Path, where: str, problems: list[str]) -> bytes:
    data = path.read_bytes()
    _check(json.loads(data.decode("utf-8")), where, problems)
    return data


def _csv(path: Path, where: str, problems: list[str]) -> bytes:
    data = path.read_bytes()
    _check(list(csv.reader(io.StringIO(data.decode("utf-8")))), where,
           problems)
    return data


def _predictions(path: Path, where: str, problems: list[str]):
    """(spooled filtered copy, size, sha256, n_kept, n_dropped)."""
    out = tempfile.SpooledTemporaryFile(max_size=_SPOOL)
    h = hashlib.sha256()
    kept = dropped = 0
    with path.open("rb") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            rec = json.loads(line.decode("utf-8"))
            if rec.get("method") in DEGENERATE:
                dropped += 1
                continue
            _check(rec, f"{where} line {n}", problems)
            if not line.endswith(b"\n"):
                line += b"\n"
            out.write(line)
            h.update(line)
            kept += 1
    size = out.tell()
    out.seek(0)
    return out, size, h.hexdigest(), kept, dropped


def collect(inputs: list[tuple[str, str, Path]]):
    """The members as (archive path under the root, source) and the inputs
    part of pack_meta.json.  A source is bytes, or (file object, size)."""
    members: list[tuple[str, object]] = []
    entries: list[dict] = []
    problems: list[str] = []
    for kind, variant, d in sorted(inputs, key=lambda t: t[2].name):
        if kind == "run":
            files = [*sorted(d.glob("run_meta*.json")),
                     *sorted((d / "onto").rglob("*.json"))]
            for f in files:
                rel = f.relative_to(d).as_posix()
                members.append((f"{d.name}/{rel}",
                                _json(f, f"{d.name}/{rel}", problems)))
            entries.append({"kind": "run", "variant": variant, "name": d.name,
                            "tree": P.run_tree_digest(d),
                            "n_files": len(files)})
            continue
        entry = {"kind": "methods", "variant": variant, "name": d.name,
                 "files": []}
        for fname in METHOD_FILES:
            f = d / fname
            if not f.is_file():
                continue
            where = f"{d.name}/{fname}"
            if fname == "predictions.jsonl":
                fh, size, sha, kept, dropped = _predictions(f, where, problems)
                members.append((where, (fh, size)))
                entry["predictions"] = {
                    "source": P.file_ref(f), "archived_sha256": sha,
                    "n_lines": kept, "n_dropped": dropped,
                    "dropped_methods": list(DEGENERATE)}
            elif fname.endswith(".csv"):
                members.append((where, _csv(f, where, problems)))
            else:
                members.append((where, _json(f, where, problems)))
            entry["files"].append(fname)
        entries.append(entry)
    return members, entries, problems


def _sha(src) -> str:
    if isinstance(src, bytes):
        return hashlib.sha256(src).hexdigest()
    fh, _size = src
    h = hashlib.sha256()
    for chunk in iter(lambda: fh.read(1 << 20), b""):
        h.update(chunk)
    fh.seek(0)
    return h.hexdigest()


def write_archive(out: Path, root: str, members: list[tuple[str, object]],
                  mtime: int) -> None:
    """Members sorted by name; fixed times, owners and modes; atomic."""
    tmp = out.with_name(f"{out.name}.tmp{os.getpid()}")
    try:
        with tmp.open("wb") as raw, \
                gzip.GzipFile(filename="", mode="wb", fileobj=raw,
                              compresslevel=9, mtime=0) as gz, \
                tarfile.open(fileobj=gz, mode="w",
                             format=tarfile.PAX_FORMAT) as tf:
            for name, src in sorted(members, key=lambda m: m[0]):
                ti = tarfile.TarInfo(f"{root}/{name}")
                ti.type, ti.mode, ti.mtime = tarfile.REGTYPE, 0o644, mtime
                ti.uid = ti.gid = 0
                ti.uname = ti.gname = ""
                if isinstance(src, bytes):
                    ti.size = len(src)
                    tf.addfile(ti, io.BytesIO(src))
                else:
                    fh, ti.size = src
                    tf.addfile(ti, fh)
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()


def _inputs(ap, args) -> list[tuple[str, str, Path]]:
    out = []
    for kind, specs in (("run", args.run), ("methods", args.methods)):
        for spec in specs:
            variant, sep, path = spec.partition("=")
            if not sep or variant not in VARIANTS:
                ap.error(f"--{kind} expects plain=DIR or hashed=DIR: {spec}")
            d = Path(os.path.abspath(path))      # a short link stays a link
            if kind == "run" and not (d / "onto").is_dir():
                ap.error(f"--run {variant}={d.name}: not a run_uc1.py output "
                         f"(no onto/ folder)")
            if kind == "methods" and not (d / "predictions.jsonl").is_file():
                ap.error(f"--methods {variant}={d.name}: no predictions.jsonl "
                         f"(run_method_eval.py --emit-predictions)")
            out.append((kind, variant, d))
    if not out:
        ap.error("give at least one --run or --methods")
    names = [d.name for _k, _v, d in out]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        ap.error(f"two inputs share the folder name {dup[0]}: each input "
                 f"becomes <root>/<folder name>/ in the archive")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True,
                    help="the archive, NAME.tar.gz")
    ap.add_argument("--run", action="append", default=[],
                    help="VARIANT=DIR, a run_uc1.py output (repeatable)")
    ap.add_argument("--methods", action="append", default=[],
                    help="VARIANT=DIR, a run_method_eval.py output "
                         "(repeatable)")
    ap.add_argument("--root", default=None,
                    help="the top folder inside the archive (default: NAME)")
    ap.add_argument("--mtime", type=int, default=0,
                    help="the time of every member, seconds since 1970")
    args = ap.parse_args(argv)
    out = Path(os.path.abspath(args.out))
    if not out.name.endswith(SUFFIX) or out.name == SUFFIX:
        ap.error(f"--out must name a {SUFFIX} file")
    root = args.root or out.name[:-len(SUFFIX)]
    if root in (".", "..") or any(c in root for c in "/\\:"):
        ap.error(f"--root must be a plain folder name: {root}")
    inputs = _inputs(ap, args)

    members, entries, problems = collect(inputs)
    try:
        if problems:
            for msg in problems[:50]:
                print(f"[REFUSED] machine path in {msg}", flush=True)
            print(f"[REFUSED] {len(problems)} packed texts hold a machine "
                  f"path; nothing was written.  Rebuild those outputs with "
                  f"the path-free tools (odpqual's fixed base, provenance.py) "
                  f"instead of editing them.", flush=True)
            return 1
        meta = {"tool": "pack_uc1.py", "archive_root": root,
                "mtime": args.mtime, "inputs": entries,
                "dropped_from_predictions": list(DEGENERATE),
                "n_members": len(members) + 2,
                "code": P.code_state(_REPO, "pack_uc1.py")}
        meta_bytes = (json.dumps(meta, indent=2) + "\n").encode("utf-8")
        members.append(("pack_meta.json", meta_bytes))
        sums = "".join(f"{_sha(src)}  {name}\n" for name, src in
                       sorted(members, key=lambda m: m[0])).encode("utf-8")
        members.append(("SHA256SUMS", sums))
        out.parent.mkdir(parents=True, exist_ok=True)
        write_archive(out, root, members, args.mtime)
    finally:
        for _name, src in members:
            if not isinstance(src, bytes):
                src[0].close()
    sha = P.sha256_file(out)
    print(f"[OK] {len(members)} files -> {out.name} "
          f"({out.stat().st_size / 1e6:.1f} MB, sha256 {sha})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
