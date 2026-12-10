#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_groups.py -- the cross-validation groups of a release, frozen in one file
for both datasets. UC2 (``python -m recobench.run --groups``) and UC1
(``score_uc1.py --groups``) read the same file, so both use cases split and
resample by the same groups.

Base groups
  GitHub               one per repository: ``provenance.csv`` of the release,
                       column ``repository`` (owner/repo).
  Paper & Repository   one per curated project family: ``groups/noOBO_families.csv``
                       (column ``family``; the ``basis`` column says why).
Merge
  Per dataset, two base groups are merged when an ontology of one and an
  ontology of the other are near-duplicates: Jaccard >= ``--threshold`` (0.9)
  of the gate's WIDE entity sets (built-ins removed) or of the raw token bags
  (``recobench.groups``). Merging is transitive (union-find); the key of a
  merged group is the smallest base key it contains.

Only the gated ontologies of each dataset (``MANIFEST.csv``, empty
``drop_reason``) are grouped. Every one must have a base group, or the tool
stops.

Writes to ``--out``:
  groups.csv           dataset, ontology_id, base_group, group
  near_duplicates.csv  dataset, a, b, entity_jaccard, token_jaccard, same_base_group
  summary.json         the inputs by name and sha256 (no paths), the parser
                       fingerprint, the threshold and the counts per dataset

Usage (from use-cases/odp-recommendation):
    python tools/build_groups.py --release ../../release-iri --corpus C:/tmp/v2/corpus \\
        --release-version v2.0.0 --cache-dir C:/tmp/uc2/cache --out groups/v2.0.0

The features (entity sets, token bags) come from the gate's parser, so the
groups depend on it; ``summary.json`` records its fingerprint, and
``recobench.run`` refuses frozen groups that the current data no longer gives.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from recobench.features import FeatureCache, PatternMask, parser_fingerprint  # noqa: E402
from recobench.groups import (group_report, merge_groups, near_duplicate_pairs,  # noqa: E402
                              read_groups_csv, write_frozen)
from recobench.release import gated_ids, load_release, release_version  # noqa: E402

DATASETS = ("github", "noOBO")
DEFAULT_FAMILIES = HERE / "groups" / "noOBO_families.csv"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def base_groups(dataset: str, ids: list[str], provenance: Path, families: Path
                ) -> dict[str, str]:
    if dataset == "github":
        return read_groups_csv(provenance, ids=ids, group_col="repository",
                               dataset="github")
    if dataset == "noOBO":
        return read_groups_csv(families, ids=ids, group_col="family")
    raise ValueError(f"no base groups are defined for dataset {dataset!r}")


def build(release: Path, corpus: Path, families: Path, provenance: Path,
          datasets=DATASETS, threshold: float = 0.9, cache_dir: Path | None = None
          ) -> tuple[list[dict], list[dict], dict]:
    """(group rows, near-duplicate rows, per-dataset report)."""
    rows: list[dict] = []
    pair_rows: list[dict] = []
    report: dict = {}
    for ds in datasets:
        t0 = time.time()
        ids = gated_ids(release, ds)
        base = base_groups(ds, ids, provenance, families)
        cache = FeatureCache(Path(cache_dir) / f"features_groups_{ds}.json"
                             if cache_dir else None, PatternMask.empty())
        onts = load_release(release, corpus, ds, extractor=cache)
        cache.save()
        pairs = near_duplicate_pairs(onts, threshold)
        merged = merge_groups(base, pairs)
        rows += [{"dataset": ds, "ontology_id": i, "base_group": base[i],
                  "group": merged[i]} for i in ids]
        pair_rows += [{"dataset": ds, "a": p.a, "b": p.b,
                       "entity_jaccard": p.entity_jaccard, "token_jaccard": p.token_jaccard,
                       "same_base_group": "yes" if base[p.a] == base[p.b] else "no"}
                      for p in pairs]
        rep = group_report(base, merged, pairs)
        rep["largest_groups"] = [[n, g] for n, g in rep["largest_groups"]]
        report[ds] = rep
        print(f"[OK] {ds}: {rep['n_ontologies']} ontologies, {rep['n_base_groups']} base "
              f"groups, {rep['n_near_duplicate_pairs']} near-duplicate pairs "
              f"({rep['n_pairs_across_groups']} across base groups) -> "
              f"{rep['n_groups']} groups ({time.time() - t0:.0f}s)")
    return rows, pair_rows, report


def write_pair_rows(path: Path, rows: list[dict]) -> None:
    import csv
    cols = ["dataset", "a", "b", "entity_jaccard", "token_jaccard", "same_base_group"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["dataset"], r["a"], r["b"])):
            w.writerow(r)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", type=Path, required=True,
                    help="release directory (MANIFEST.csv, views/, provenance.csv)")
    ap.add_argument("--corpus", type=Path, required=True,
                    help="corpus directory (<dataset>/<id>/...)")
    ap.add_argument("--provenance", type=Path, default=None,
                    help="default <release>/provenance.csv")
    ap.add_argument("--families", type=Path, default=DEFAULT_FAMILIES)
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--release-version", default=None,
                    help="the release these groups are for (default: archive.json)")
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="feature cache (by content hash); default: none")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    provenance = args.provenance or args.release / "provenance.csv"
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    try:
        rows, pair_rows, report = build(args.release, args.corpus, args.families,
                                        provenance, datasets, args.threshold,
                                        args.cache_dir)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"error: {e}")

    args.out.mkdir(parents=True, exist_ok=True)
    write_frozen(args.out / "groups.csv", rows)
    write_pair_rows(args.out / "near_duplicates.csv", pair_rows)
    inputs = {"MANIFEST.csv": _sha256(args.release / "MANIFEST.csv")}
    if "github" in datasets:
        inputs["provenance.csv"] = _sha256(provenance)
    if "noOBO" in datasets:
        inputs[args.families.name] = _sha256(args.families)
    summary = {
        "release_version": args.release_version or release_version(args.release),
        "archive_json_release_tag": release_version(args.release),
        "inputs_sha256": inputs,
        "base_groups": {"github": "provenance.csv: repository",
                        "noOBO": f"{args.families.name}: family"},
        "near_dup_threshold": args.threshold,
        "near_dup_rule": "Jaccard of WIDE entity sets (built-ins removed) or of raw "
                         "token bags >= threshold; union-find; key = smallest base key",
        "parser": parser_fingerprint(),
        "groups_sha256": _sha256(args.out / "groups.csv"),
        "datasets": report,
    }
    # bytes, not text: the same file on every platform (write_text would write
    # the OS's line ends)
    (args.out / "summary.json").write_bytes(
        (json.dumps(summary, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    print(f"[OK] {args.out / 'groups.csv'} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
