#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
audit_filters.py -- write one reviewable removal report per filter, and
independently RE-VERIFY each removal against the source files.

Every drop the gate makes is a claim about a file. This script re-checks those
claims from scratch -- it does not trust MANIFEST.csv -- so that a human can read
`removed_G2_pattern_copy.csv` and judge whether each exclusion was justified.

For every filter it writes `audit/removed_<rule>.csv` containing one row per
removed ontology with the evidence needed to judge it, plus a `verified` column:

    verified = ok        the removal was re-confirmed from the files
    verified = DISPUTED  re-checking did NOT reproduce the removal -- inspect
    verified = unchecked the check was skipped (see --sample / --skip-slow)

Usage
-----
    python audit_filters.py --manifest out/MANIFEST.csv \\
        --data-root /path/to/MultiSource --out out/audit

    # verify only N per rule (the expensive rules re-parse files)
    python audit_filters.py ... --sample 40
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

logging.getLogger("rdflib").setLevel(logging.ERROR)

from build_manifest import DATASETS  # noqa: E402
from odpqual.entities import (  # noqa: E402
    collect_entities,
    hide_machine_location,
    parse_graph,
    relative_location,
    strip_annotations,
)
from odpqual.gate import (  # noqa: E402
    main_ontology_file,
    pattern_copy_by_iri,
    pattern_files,
    sha256,
)


def onto_dir(data_root: Path, r: dict) -> Path:
    return data_root / DATASETS[r["dataset"]] / r["ontology_id"]


def load(g_path: Path, strip: bool = True):
    g, err = parse_graph(g_path)
    if g is None:
        return None, err
    if strip:
        g, _ = strip_annotations(g)
    return g, ""


# ----------------------------------------------------------------------
# per-rule verification: each returns (verified, evidence_dict)
# ----------------------------------------------------------------------

def verify_g1(d: Path, r: dict) -> tuple[str, dict]:
    """Re-attempt the parse. The removal is right iff it still fails."""
    main = main_ontology_file(d)
    if main is None:
        return "ok", {"evidence": "no RDF file in directory",
                      "file": "", "size_mb": ""}
    g, err = parse_graph(main)
    size = f"{main.stat().st_size / 1e6:.2f}"
    if g is None:
        return "ok", {"evidence": err, "file": main.name, "size_mb": size}
    return "DISPUTED", {"evidence": f"re-parsed OK ({len(g)} triples)",
                        "file": main.name, "size_mb": size}


G2_TESTS = ("declares_pattern_iri", "identical_file", "identical_entities")


def verify_g2(d: Path, r: dict) -> tuple[str, dict]:
    """Re-check a pattern-copy removal from the files.

    A row that records the test that removed it (MANIFEST.csv's
    self_match_reason) is re-checked on that test alone: a removal recorded as
    one test and reproduced only by another is a disagreement to inspect, so it
    is DISPUTED, and the evidence names the test that does hold. A row with no
    recorded test is re-checked on (a), (b), (c) in the gate's order.

    rebuild_release.py and merge_harvest.py run this function too: it is the one
    re-check of a G2 removal."""
    main = main_ontology_file(d)
    if main is None:
        return "DISPUTED", {"evidence": "no ontology file"}
    g, err = load(main)
    if g is None:
        return "DISPUTED", {"evidence": f"does not parse: {err}"}
    # (a) reads the files unstripped: stripping removes the owl:Ontology header
    hit, declared = pattern_copy_by_iri(d)
    iris = ";".join([relative_location(i, main) for i in declared][:3])

    def identical_file() -> str:
        mh = sha256(main)
        return next((pf.name for pf in pattern_files(d) if sha256(pf) == mh), "")

    def identical_entities() -> str:
        ents = set(collect_entities(g, wide=True))
        for pf in pattern_files(d):
            pg, _ = load(pf)
            if pg is None:
                continue
            pe = set(collect_entities(pg, wide=True))
            if pe and pe == ents:
                return f"{pf.stem} ({len(pe)} entities)"
        return ""

    tests = {"declares_pattern_iri": lambda: hit, "identical_file": identical_file,
             "identical_entities": identical_entities}
    recorded = (r.get("self_match_reason") or "").strip()
    if recorded in tests:
        evidence = tests[recorded]()
        if evidence:
            return "ok", {"test": recorded, "evidence": evidence, "declared_iris": iris}
        holding = [t for t in G2_TESTS if t != recorded and tests[t]()]
        return "DISPUTED", {"test": "", "declared_iris": iris, "evidence": (
            f"the recorded test {recorded} does not hold"
            + (f"; {', '.join(holding)} does" if holding else "; no pattern-copy test fires"))}
    for t in G2_TESTS:
        evidence = tests[t]()
        if evidence:
            return "ok", {"test": t, "evidence": evidence, "declared_iris": iris}
    return "DISPUTED", {"test": "", "evidence": "no pattern-copy test fires",
                        "declared_iris": iris}


def verify_g3(d: Path, r: dict, keeper_dir: Path | None) -> tuple[str, dict]:
    """A duplicate is right iff the two files really are byte-identical."""
    main = main_ontology_file(d)
    if main is None or keeper_dir is None:
        return "DISPUTED", {"evidence": "keeper or file missing"}
    kmain = main_ontology_file(keeper_dir)
    if kmain is None:
        return "DISPUTED", {"evidence": "keeper has no ontology file"}
    h1, h2 = sha256(main), sha256(kmain)
    if h1 == h2:
        return "ok", {"evidence": f"sha256 match {h1[:16]}...",
                      "kept_instead": keeper_dir.name,
                      "size_mb": f"{main.stat().st_size / 1e6:.2f}"}
    return "DISPUTED", {"evidence": f"hashes DIFFER {h1[:12]} vs {h2[:12]}",
                        "kept_instead": keeper_dir.name, "size_mb": ""}


def verify_g4(d: Path, r: dict, threshold: int) -> tuple[str, dict]:
    """Re-count entities the ontology contributes beyond its patterns."""
    main = main_ontology_file(d)
    if main is None:
        return "DISPUTED", {"evidence": "no ontology file"}
    g, err = load(main)
    if g is None:
        return "DISPUTED", {"evidence": f"does not parse: {err}"}
    ents = set(collect_entities(g, wide=True))
    supplied: set[str] = set()
    for pf in pattern_files(d):
        pg, _ = load(pf)
        if pg is not None:
            supplied |= set(collect_entities(pg, wide=True))
    own = len(ents - supplied)
    ok = own < threshold
    return ("ok" if ok else "DISPUTED"), {
        "evidence": f"own_entities={own} (threshold {threshold})",
        "n_entities_wide": len(ents), "n_triples": len(g),
        "n_pattern_files": len(pattern_files(d))}


def verify_g5(d: Path, r: dict) -> tuple[str, dict]:
    """No-ground-truth is right iff no pattern shares an entity with the host."""
    main = main_ontology_file(d)
    if main is None:
        return "DISPUTED", {"evidence": "no ontology file"}
    g, err = load(main)
    if g is None:
        return "DISPUTED", {"evidence": f"does not parse: {err}"}
    ents = set(collect_entities(g, wide=True))
    best, best_p = 0, ""
    n_pat = 0
    for pf in pattern_files(d):
        pg, _ = load(pf)
        if pg is None:
            continue
        n_pat += 1
        inter = len(ents & set(collect_entities(pg, wide=True)))
        if inter > best:
            best, best_p = inter, pf.stem
    if best == 0:
        return "ok", {"evidence": f"0 overlap across {n_pat} pattern file(s)",
                      "n_entities_wide": len(ents), "n_pattern_files": n_pat}
    return "DISPUTED", {"evidence": f"overlap {best} with {best_p}",
                        "n_entities_wide": len(ents), "n_pattern_files": n_pat}


def audit_error(exc: BaseException, d: Path, name: str) -> str:
    """The evidence for a re-check that raised. The exception can quote a file
    by its absolute location (an OSError quotes it as a repr, so on Windows with
    its backslashes doubled); that location is replaced by its place in the
    corpus. ``name`` is the ontology folder's: <dataset>/<ontology_id>.
    Then the last resort, as parse_graph_format's (hide_machine_location), on
    the first 2000 characters, which are all that is kept: a location of the
    folder or below it that is quoted another way (another root, a resolved
    link) is replaced too."""
    text = " ".join(f"{type(exc).__name__}: {exc}".split()).replace("\\\\", "\\")
    text = relative_location(text, d, name)
    text = hide_machine_location(text[:2000], d, name, below=True)
    # a path below the folder, or below its dataset: forward slashes, as MANIFEST.csv
    folder = re.escape(name.split("/", 1)[0] + "/")
    text = re.sub(folder + r"[^\s'\"]*", lambda m: m.group(0).replace("\\", "/"), text)
    return f"audit error: {text}"


def verify_removal(rule: str, d: Path, r: dict, keeper_dir: Path | None,
                   min_own_entities: int) -> tuple[str, dict]:
    """Re-check one removal by its rule. Shared with merge_harvest.py."""
    if rule == "G1_parse":
        return verify_g1(d, r)
    if rule == "G2_pattern_copy":
        return verify_g2(d, r)
    if rule == "G3_duplicate":
        return verify_g3(d, r, keeper_dir)
    if rule == "G4_substantive":
        return verify_g4(d, r, min_own_entities)
    if rule == "G5_has_gt":
        return verify_g5(d, r)
    return "unchecked", {}


# ----------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--min-own-entities", type=int, default=1,
                    help="must match the threshold the manifest was built "
                         "with; 1 is the released value")
    ap.add_argument("--sample", type=int, default=0,
                    help="verify at most N removals per rule (0 = all)")
    ap.add_argument("--rules", nargs="*",
                    default=["G1_parse", "G2_pattern_copy", "G3_duplicate",
                             "G4_substantive", "G5_has_gt"])
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(args.manifest.open(encoding="utf-8")))
    by_id = {(r["dataset"], r["ontology_id"]): r for r in rows}

    grouped: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["drop_reason"]:
            grouped[r["drop_reason"].split(":", 1)[0]].append(r)

    summary = []
    for rule in args.rules:
        removed = grouped.get(rule, [])
        if not removed:
            print(f"[{rule}] nothing removed")
            continue
        to_check = removed if not args.sample else removed[:args.sample]
        print(f"[{rule}] {len(removed)} removed, verifying {len(to_check)} ...")

        out_rows = []
        verdicts = Counter()
        for i, r in enumerate(removed, 1):
            d = onto_dir(args.data_root, r)
            base = {
                "dataset": r["dataset"], "ontology_id": r["ontology_id"],
                "drop_reason": r["drop_reason"],
                "n_entities_wide": r["n_entities_wide"],
                "n_pattern_files": r["n_pattern_files"],
                "n_own_entities": r["n_own_entities"],
                "path": r["path"],
            }
            if r not in to_check or not d.is_dir():
                base.update({"verified": "unchecked", "evidence": ""})
                verdicts["unchecked"] += 1
                out_rows.append(base)
                continue
            try:
                kd = None
                if rule == "G3_duplicate" and r["duplicate_of"]:
                    kd = onto_dir(args.data_root,
                                  by_id.get((r["dataset"], r["duplicate_of"]), r))
                v, ev = verify_removal(rule, d, r, kd, args.min_own_entities)
            except Exception as exc:  # noqa: BLE001
                v, ev = "DISPUTED", {"evidence": audit_error(
                    exc, d, f"{r['dataset']}/{r['ontology_id']}")}
            base.update({"verified": v, **ev})
            verdicts[v] += 1
            out_rows.append(base)
            if i % 50 == 0:
                print(f"    {i}/{len(removed)}", flush=True)

        cols = sorted({k for row in out_rows for k in row},
                      key=lambda c: (c not in ("dataset", "ontology_id",
                                               "verified", "evidence"), c))
        p = args.out / f"removed_{rule}.csv"
        with p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(out_rows)
        print(f"    -> {p.name}  {dict(verdicts)}")
        summary.append({"rule": rule, "n_removed": len(removed),
                        **{k: v for k, v in verdicts.items()}})

    if summary:
        cols = sorted({k for r in summary for k in r},
                      key=lambda c: (c not in ("rule", "n_removed"), c))
        with (args.out / "audit_summary.csv").open("w", newline="",
                                                   encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(summary)
        print("\n=== AUDIT SUMMARY ===")
        for s in summary:
            dis = s.get("DISPUTED", 0)
            flag = f"  <-- {dis} DISPUTED, INSPECT" if dis else ""
            print(f"  {s['rule']:20s} removed={s['n_removed']:>5d} "
                  f"ok={s.get('ok', 0):>5d} disputed={dis:>4d} "
                  f"unchecked={s.get('unchecked', 0):>5d}{flag}")


if __name__ == "__main__":
    main()
