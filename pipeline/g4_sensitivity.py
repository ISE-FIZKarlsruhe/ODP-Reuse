#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
g4_sensitivity.py -- price the G4 threshold instead of asserting it.

G4 keeps an ontology only if it contributes at least `--min-own-entities`
entities beyond those supplied by its patterns. The released value is 1
("contributes at least one entity of its own"); v1.2.0 and earlier drafts used
10. Neither value is derived from anything, so this script measures what the
choice costs, and a reader can disagree with it from the data rather than from
taste.

The gate applies G1, G2, G3, G4, G5 in order, so moving the G4 threshold can only
move ontologies between G4 and {G5, kept}. That makes the whole curve computable
from MANIFEST.csv without re-running the gate:

    kept(T) = survives G1-G3  AND  n_own_entities >= T  AND  n_gt_patterns >= 1

Before reporting anything the script checks that kept(1) equals the kept count
of the release it reads (`gate_summary.csv` next to the manifest, or the
manifest's own verdicts when there is no summary), so a manifest the
reconstruction does not reproduce stops it.

Pair columns need the pairs of every ontology kept(T) holds. Without --pairs
they come from the release's reuse views (`views/*-reuse/pairs.csv`), which
hold the ontologies kept at T = 1, so they are filled for T >= 1 and left
empty for T = 0. --pairs takes a pairs table over all parseable ontologies
(columns ontology, dataset, pattern, n_reused, coverage_pct), as
`run_rq_stats.py --population all` writes it, and fills every row.

It also reports a second statistic the absolute threshold cannot see: the SHARE
of an ontology that is its own work. That distinguishes the two very different
things an absolute count conflates --- a genuinely small ontology, and a copy of
a pattern library with one class bolted on.

    python pipeline/g4_sensitivity.py --manifest release-iri/MANIFEST.csv \\
        --out pipeline/out/g4_sensitivity
"""
from __future__ import annotations

import argparse
import collections
import csv
import statistics
import sys
from pathlib import Path

EARLY = ("G1_parse", "G2_pattern_copy", "G3_duplicate")
THRESHOLDS = (0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100)
DATASETS = ("github", "noOBO", "OBO")
# The released G4 threshold (build_manifest.py --min-own-entities, gate.py).
SHIPPED_DEFAULT = 1
# The superseded threshold; g4_band_1_to_9.csv lists what it would drop.
OLD_THRESHOLD = 10


def rule(r: dict) -> str:
    return (r["drop_reason"] or "").split(":")[0]


def own(r: dict) -> int:
    return int(r["n_own_entities"] or 0)


def share(r: dict) -> float:
    w = int(r["n_entities_wide"] or 0)
    return own(r) / w if w else 0.0


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def shipped_kept(manifest: Path, man: list[dict]) -> tuple[int, str]:
    """The release's kept count, and where it was read."""
    summary = manifest.parent / "gate_summary.csv"
    if summary.is_file():
        return sum(int(r["kept_reuse"] or 0) for r in read_csv(summary)), "gate_summary.csv"
    return sum(1 for r in man if not r["drop_reason"]), "the manifest's verdicts"


def view_pairs(release: Path) -> list[dict]:
    """The release's reuse views, as rows of the --pairs format."""
    out = []
    for ds in DATASETS:
        path = release / "views" / f"{ds}-reuse" / "pairs.csv"
        if not path.is_file():
            sys.exit(f"{path} is missing; give --pairs")
        out += [{"ontology": p["ontology_id"], "dataset": ds, "pattern": p["pattern"],
                 "n_reused": p["n_reused_entities"], "coverage_pct": p["coverage_pct"]}
                for p in read_csv(path)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--pairs", type=Path,
                    help="pairs over ALL parseable ontologies, so any threshold "
                         "can be scored (default: the release's reuse views, "
                         "which score T >= 1)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    man = read_csv(args.manifest)
    surv = [r for r in man if rule(r) not in EARLY]

    def kept(t: int) -> list[dict]:
        return [r for r in surv
                if own(r) >= t and int(r["n_gt_patterns"] or 0) >= 1]

    shipped, source = shipped_kept(args.manifest, man)
    check = len(kept(SHIPPED_DEFAULT))
    if check != shipped:
        sys.exit(f"kept({SHIPPED_DEFAULT}) = {check}, but {source} says {shipped}: "
                 "the reconstruction does not reproduce the gate")
    print(f"[ok] kept({SHIPPED_DEFAULT}) reproduces the release exactly "
          f"({shipped}, {source})")

    if args.pairs:
        rows_in = read_csv(args.pairs)
        covered = None                      # every parseable ontology
    else:
        rows_in = view_pairs(args.manifest.parent)
        covered = {r["ontology_id"] for r in kept(SHIPPED_DEFAULT)}
    pairs = collections.defaultdict(list)
    for p in rows_in:
        if int(p["n_reused"]) > 0:
            pairs[p["ontology"]].append(p)

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in THRESHOLDS:
        ks = kept(t)
        ids = {r["ontology_id"] for r in ks}
        scored = covered is None or ids <= covered
        ps = [p for i in ids for p in pairs.get(i, [])]
        row = {"threshold": t, "kept": len(ks), "delta_vs_shipped": len(ks) - shipped,
               "pairs": len(ps) if scored else "",
               "complete_reuse_onto": sum(
                   1 for r in ks if int(r["n_complete_patterns"] or 0) > 0)}
        for ds in DATASETS:
            sel = [r for r in ks if r["dataset"] == ds]
            sids = {r["ontology_id"] for r in sel}
            dps = [p for i in sids for p in pairs.get(i, [])
                   if p["dataset"] == ds]
            row[f"{ds}_onto"] = len(sel)
            row[f"{ds}_pairs"] = len(dps) if scored else ""
            row[f"{ds}_patterns"] = len({p["pattern"] for p in dps}) if scored else ""
            row[f"{ds}_mean_patterns_per_onto"] = round(
                len(dps) / len(sel), 2) if sel and scored else ""
            row[f"{ds}_complete_pct"] = round(
                100 * sum(1 for r in sel
                          if int(r["n_complete_patterns"] or 0) > 0)
                / len(sel), 1) if sel else ""
            row[f"{ds}_mean_coverage_pct"] = round(
                statistics.mean(float(p["coverage_pct"]) for p in dps), 1) \
                if dps and scored else ""
        rows.append(row)

    p = args.out / "g4_threshold_sensitivity.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[OK] {p}")

    # ---- who is in the band a threshold of 10 would drop -----------------
    band_all = [r for r in surv if 1 <= own(r) < OLD_THRESHOLD]
    band = [r for r in band_all if int(r["n_gt_patterns"] or 0) >= 1]
    q = args.out / "g4_band_1_to_9.csv"
    cols = ["ontology_id", "dataset", "n_own_entities", "n_entities_wide",
            "own_share", "n_gt_patterns", "n_complete_patterns"]
    with q.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(band, key=lambda x: (share(x), x["ontology_id"])):
            w.writerow({**r, "own_share": round(share(r), 3)})
    print(f"[OK] {q}  ({len(band)} rows)")

    ks1 = kept(SHIPPED_DEFAULT)
    print("\n=== the curve ===")
    print(f'{"T":>4} {"kept":>6} {"vs shipped":>11} {"pairs":>7} {"GH mean p/o":>12} '
          f'{"GH complete%":>13} {"GH patterns":>12}')
    for r in rows:
        print(f'{r["threshold"]:>4} {r["kept"]:>6} {r["delta_vs_shipped"]:>+11} '
              f'{r["pairs"]:>7} {r["github_mean_patterns_per_onto"]:>12} '
              f'{r["github_complete_pct"]:>13} {r["github_patterns"]:>12}')

    print(f"\n=== the band a threshold of {OLD_THRESHOLD} would drop "
          f"(1-{OLD_THRESHOLD - 1} own entities) ===")
    print(f"  surviving G1-G3           : {len(band_all)}")
    print(f"  ...and passing G5 as well : {len(band)}   <- kept at T={SHIPPED_DEFAULT}, "
          f"dropped at T={OLD_THRESHOLD}")
    print(f"  the other {len(band_all) - len(band)} have no pattern overlap and "
          f"G5 drops them anyway.")
    if band:
        sh = [share(r) for r in band]
        sk = [share(r) for r in ks1]
        print(f"  own-share, band             : median {statistics.median(sh)*100:.0f}%")
        print(f"  own-share, all {len(ks1)} kept : median {statistics.median(sk)*100:.0f}%")
        print(f"  band members >=50% their own work : "
              f"{sum(1 for x in sh if x >= .5)} of {len(band)}")
        print(f"  band members <25% their own work  : "
              f"{sum(1 for x in sh if x < .25)} of {len(band)}")

    print("\n=== is there a natural threshold in the data? ===")
    c = collections.Counter(own(r) for r in surv)
    for v in list(range(0, 21)):
        mark = "   <- released value" if v == SHIPPED_DEFAULT else ""
        print(f"  own={v:>2} {c[v]:>4}  {'#' * min(c[v], 60)}{mark}")
    print(f"  own>=21 {sum(n for v, n in c.items() if v >= 21):>4}")


if __name__ == "__main__":
    main()
