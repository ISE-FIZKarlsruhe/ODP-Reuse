#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_rq_stats.py -- RQ1-RQ3, coverage and "beyond pattern" over the quality-gated
corpus, read from the release layout, written as CSV tables plus summary.json.

The population is MANIFEST.csv's gated rows (``--population gated``, the
default); the files come from a release corpus laid out as inside corpus.zip:
``<corpus>/<dataset>/<ontology_id>/<file>`` with ``patterns/*`` beside it,
where ``<file>`` is the one the MANIFEST row names (its ``path``). The final
v2.0.0 run merges its runs into pipeline/out/rq_v2.0.0/ (OUTPUT_FILES).

Usage (from the repository root)
--------------------------------
    JAR=pipeline/owlapi-metrics/target/owlapi-metrics-1.1.0-all.jar

    # GitHub and P&R: RQ1-RQ3 in one run
    python pipeline/run_rq_stats.py --manifest release-iri/MANIFEST.csv \
        --corpus C:/odp/corpus --datasets github noOBO --out OUT_GH_PR \
        --owlapi-jar $JAR --owlapi-xmx 3g --owlapi-timeout 300

    # DOS-DP: one run per host, each host in a JVM of its own; a host that
    # fails is retried with a larger heap, then without annotation axioms,
    # each retry labelled in its row (xmx, annotations_loaded, attempts)
    python pipeline/run_rq_stats.py --manifest release-iri/MANIFEST.csv \
        --corpus C:/odp/corpus --datasets OBO --ontologies maxo --out OUT_OBO_maxo \
        --owlapi-jar $JAR --owlapi-xmx 16g --owlapi-timeout 3600 \
        --owlapi-one-host-per-jvm --owlapi-retry-xmx 64g \
        --owlapi-retry-without-annotations

    # rebuild every table from the row-level files of earlier runs (no parsing,
    # no measuring); summary.json keeps each source run's settings
    python pipeline/run_rq_stats.py --rows-from OUT_GH_PR OUT_OBO_maxo ... --out OUT_ALL

Outputs (all in --out)
    row level   pairs.csv, per_ontology.csv, rq2_entity_forms.csv, skipped.csv,
                owlapi_files.csv and owlapi_metrics.tsv (with RQ3); with
                --rows-from, the union of those of the directories given
    tables      rq1_extent.csv, rq1_top_patterns.csv, coverage.csv,
                beyond_pattern.csv, rq2_forms.csv (both partner rules,
                labelled primary / appendix), rq2_copied_verbatim.csv,
                rq2_imports.csv, rq2_occurrences.csv, and with RQ3
                rq3_hosts.csv, rq3_comparison.csv, rq3_groups.csv,
                rq3_profiles.csv, rq3_pairs.csv, rq3_by_pattern.csv
    summary     summary.json, keyed by dataset and by the measures the paper cites
    No output names a local path: files are named relative to the corpus, and
    the manifest, corpus, jar and source directories by their names only.
    Caveats of the measures: pipeline/odpstats/CAVEATS.md.

A merge (--rows-from) refuses an ontology found in two sources and sources
analysed on different manifests or populations; it does not measure, so
--owlapi-jar is refused with it.

Exit status: 0 on success; 2 when a selected manifest row could not be
analysed (listed in skipped.csv; nothing is dropped silently).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

logging.getLogger("rdflib").setLevel(logging.ERROR)

from odpstats import owlapi  # noqa: E402
from odpstats.forms import (  # noqa: E402
    BREAKDOWN,
    DEFAULT_PARTNER_RULE,
    FORMS,
    PARTNER_RULES,
    TABLE_FORMS,
    copied_verbatim_table,
    forms_tables,
    imports_table,
    occurrences_table,
    unit_column,
)
from odpstats.rq_stats import (  # noqa: E402
    analyse,
    beyond_pattern_table,
    coverage_table,
    read_csv,
    rq1,
    rq1_top_patterns,
    unexpected_skips,
    write_csv,
)

DATASET_CHOICES = ("github", "noOBO", "OBO")
UNIT_COLUMNS = ["dataset", "ontology", "pattern", "entity", "n_reused_patterns",
                *[unit_column(f, r) for r in PARTNER_RULES for f in (*FORMS, *BREAKDOWN)],
                "copied_verbatim_only"]
SKIP_COLUMNS = ["dataset", "ontology", "reason", "detail"]

# Every file a run writes in --out, nothing else (a test keeps the list exact).
# The final run writes them in pipeline/out/rq_v2.0.0/, which .gitignore
# re-includes by these names. RQ3_FILES only when RQ3 is computed
# (--owlapi-jar, or --rows-from directories of runs that measured).
ROW_LEVEL_FILES = ("pairs.csv", "per_ontology.csv", "rq2_entity_forms.csv", "skipped.csv")
TABLE_FILES = ("rq1_extent.csv", "rq1_top_patterns.csv", "coverage.csv",
               "beyond_pattern.csv", "rq2_forms.csv", "rq2_copied_verbatim.csv",
               "rq2_imports.csv", "rq2_occurrences.csv")
RQ3_FILES = ("owlapi_files.csv", "owlapi_metrics.tsv", "rq3_hosts.csv",
             "rq3_comparison.csv", "rq3_groups.csv", "rq3_profiles.csv",
             "rq3_pairs.csv", "rq3_by_pattern.csv")
OUTPUT_FILES = (*ROW_LEVEL_FILES, *TABLE_FILES, *RQ3_FILES, "summary.json")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", type=Path, help="MANIFEST.csv of the release")
    ap.add_argument("--corpus", type=Path,
                    help="release corpus: <corpus>/<dataset>/<ontology_id>/")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--population", choices=("gated", "all"), default="gated",
                    help="'gated' (default): MANIFEST rows with no drop_reason, "
                         "the paper's population. 'all': every row that parsed.")
    ap.add_argument("--datasets", nargs="*", choices=DATASET_CHOICES, default=None,
                    help="restrict to these datasets (default: all)")
    ap.add_argument("--ontologies", nargs="*", default=None,
                    help="restrict to these ontology ids (e.g. a DOS-DP sample)")
    ap.add_argument("--max-mb", type=float, default=0.0,
                    help="skip ontology files larger than this (recorded as size_limit)")
    ap.add_argument("--partner-rule", choices=PARTNER_RULES, default=DEFAULT_PARTNER_RULE,
                    help="RQ2: the partner rule reported as primary (default every_form: "
                         "an axiom made of pattern IRIs only is no reuse form, whatever "
                         "the form). Both rules are always computed; the other one is "
                         "written beside it, labelled 'appendix' (odpstats.forms).")
    ap.add_argument("--keep-annotations", action="store_true")
    ap.add_argument("--approved-labels", type=Path, default=None,
                    help="CSV of human-adjudicated label matches (iri+label track "
                         "only; omit for the IRI track)")
    ap.add_argument("--rows-from", nargs="+", type=Path, default=None,
                    help="skip parsing: rebuild the tables from the row-level CSVs "
                         "in these earlier output directories")
    owlapi.add_arguments(ap)
    args = ap.parse_args(argv)
    if not args.rows_from and (args.manifest is None or args.corpus is None):
        ap.error("--manifest and --corpus are required unless --rows-from is given")
    if args.rows_from and args.owlapi_jar is not None:
        ap.error("--owlapi-jar measures the files of an analysis; --rows-from analyses "
                 "nothing. Measure in the runs that produce the rows, then merge them "
                 "with --rows-from")
    owlapi.check_arguments(ap, args)
    return args


# The analysis settings recorded in summary.json (meta); with --rows-from,
# once per source run (meta.sources).
ANALYSIS_SETTINGS = ("manifest", "manifest_sha256", "corpus", "population", "datasets",
                     "ontologies", "max_mb", "annotations_stripped", "approved_labels",
                     "partner_rule")


def check_sources(sources: list[dict], per_onto: list[dict], skipped: list[dict]) -> None:
    """Refuse a merge that would count an ontology twice or mix populations."""
    seen = Counter((r["dataset"], r["ontology"]) for r in per_onto + skipped)
    dup = sorted(k for k, n in seen.items() if n > 1)
    if dup:
        sys.exit(f"[FAIL] --rows-from: {len(dup)} ontologies are in more than one source "
                 f"(first: {dup[0][0]}/{dup[0][1]}); each must come from one run only")
    for key in ("manifest_sha256", "population"):
        values = {s[key] for s in sources if s.get(key)}
        if len(values) > 1:
            sys.exit(f"[FAIL] --rows-from: the sources were analysed with different "
                     f"{key.replace('_sha256', ' files')} ({', '.join(sorted(values))}); "
                     "merge only runs on the same manifest and population")


def load_approved(path: Path | None) -> set[tuple[str, str, str]]:
    approved: set[tuple[str, str, str]] = set()
    if path and path.is_file():
        import csv as _csv
        with path.open(encoding="utf-8") as fh:
            for r in _csv.DictReader(fh):
                if r.get("human_verdict", "").strip().lower() == "reuse":
                    approved.add((r["dataset"], r["ontology"], r["pattern"]))
        print(f"[iri+label] {len(approved)} human-confirmed label matches loaded")
    return approved


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def build_summary(t: dict[str, list[dict]], counts: dict, meta: dict) -> dict:
    """summary.json: the paper's numbers, keyed by section, dataset and measure.

    Sections mirror the paper: rq1 (tab:rq1_reuse_table), rq1_top_patterns
    (tab:rq1_top_patterns; pct_ontologies = share of the dataset's ontologies),
    coverage and beyond_pattern (RQ1 text, RQ3 "Beyond pattern"), rq2_forms
    (tab:rq2_forms, unit = reused entity, under the primary partner rule;
    rq2_forms_appendix holds the other rule), rq2_copied_verbatim (what the
    partner rule removes), rq2_imports (unit = reused pair),
    rq2_occurrences_once_per_ontology (comparison with v1.x only) and rq3.
    Definitions are in the docstrings of the functions named under "tables".
    """
    def by_ds(rows):
        return {r["dataset"]: {k: v for k, v in r.items() if k != "dataset"} for r in rows}

    rq1_rows = by_ds(t["rq1_extent"])
    top: dict[str, list[dict]] = {}
    for r in t["rq1_top_patterns"]:
        n_onto = rq1_rows.get(r["dataset"], {}).get("onto_analysed", 0)
        top.setdefault(r["dataset"], []).append({
            "rank": r["rank"], "pattern": r["pattern"], "n_ontologies": r["n_ontologies"],
            "pct_ontologies": round(100.0 * r["n_ontologies"] / n_onto, 1) if n_onto else 0.0})

    forms: dict[str, dict[str, dict]] = {"primary": {}, "appendix": {}}
    cov = by_ds(t["coverage"])
    for r in t["rq2_forms"]:
        d = forms[r["variant"]].setdefault(r["dataset"], {
            "partner_rule": r["partner_rule"],
            "unit": r["unit"], "n_ontologies": r["n_ontologies"], "n_units": r["n_units"],
            "n_reused_pairs": cov.get(r["dataset"], {}).get("n_reused_pairs", 0),
            "forms": {}})
        d["forms"][r["form"]] = {k: r[k] for k in (
            "n_units_with_form", "micro_pct", "macro_pct", "median_pct",
            "n_ontologies_with_form", "largest_ontology", "largest_ontology_n_units",
            "largest_ontology_share_pct")}

    summary = {
        "meta": meta,
        "counts": counts,
        "rq1": rq1_rows,
        "rq1_top_patterns": top,
        "coverage": cov,
        "beyond_pattern": by_ds(t["beyond_pattern"]),
        "rq2_forms": forms["primary"],
        "rq2_forms_appendix": forms["appendix"],
        "rq2_copied_verbatim": by_ds(t["rq2_copied_verbatim"]),
        "rq2_imports": by_ds(t["rq2_imports"]),
        "rq2_occurrences_once_per_ontology": by_ds(t["rq2_occurrences"]),
        "tables": {
            "rq1": "odpstats.rq_stats.rq1 / rq1_top_patterns",
            "coverage": "odpstats.rq_stats.coverage_table",
            "beyond_pattern": "odpstats.rq_stats.beyond_pattern_table",
            "rq2_forms": "odpstats.forms.forms_tables (forms: " + ", ".join(TABLE_FORMS)
                         + "; rq2_forms = the primary partner rule, rq2_forms_appendix "
                           "= the other one)",
            "rq2_copied_verbatim": "odpstats.forms.copied_verbatim_table",
            "rq2_imports": "odpstats.forms.imports_table",
            "rq2_occurrences_once_per_ontology": "odpstats.forms.occurrences_table",
            "rq3": "odpstats.owlapi.rq3_tables",
        },
    }
    if "rq3_comparison" in t:
        summary["rq3"] = owlapi.summarise(t)
    else:
        summary["rq3"] = {"status": "not computed (no --owlapi-jar; with --rows-from, "
                                  "no owlapi_files.csv in those directories)"}
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.rows_from:
        pairs, per_onto, units, skipped = [], [], [], []
        for d in args.rows_from:
            pairs += read_csv(d / "pairs.csv")
            per_onto += read_csv(d / "per_ontology.csv")
            units += read_csv(d / "rq2_entity_forms.csv")
            skipped += read_csv(d / "skipped.csv")
        missing = [c for c in UNIT_COLUMNS if units and c not in units[0]]
        if missing:
            sys.exit(f"[FAIL] rq2_entity_forms.csv in --rows-from lacks {missing[0]} and "
                     f"{len(missing) - 1} more columns: it predates the RQ2 partner-rule "
                     "variants. Re-run the analysis for those directories.")
        sources = owlapi.source_settings(args.rows_from, None, ANALYSIS_SETTINGS)
        check_sources(sources, per_onto, skipped)
        considered = Counter(o["dataset"] for o in per_onto)
        considered.update(s["dataset"] for s in skipped)
        meta = {"rows_from": [d.name for d in args.rows_from], "sources": sources}
    else:
        print(f"analysing ontologies (population={args.population}) ...", flush=True)
        res = analyse(args.manifest, args.corpus, population=args.population,
                      datasets=args.datasets, ontologies=args.ontologies,
                      strip_annots=not args.keep_annotations, max_mb=args.max_mb,
                      approved_labels=load_approved(args.approved_labels) or None)
        pairs, per_onto, units, skipped = (res["pairs"], res["per_onto"],
                                           res["units"], res["skipped"])
        considered = Counter(res["considered"])
        # names only: the outputs carry no local paths
        meta = {"manifest": args.manifest.name,
                "manifest_sha256": sha256_of(args.manifest),
                "corpus": Path(args.corpus).resolve().name,
                "population": args.population,
                "datasets": args.datasets or list(DATASET_CHOICES),
                "ontologies": args.ontologies or "all",
                "max_mb": args.max_mb,
                "annotations_stripped": not args.keep_annotations,
                "approved_labels": (args.approved_labels.name
                                    if args.approved_labels else None)}
    meta["partner_rule"] = args.partner_rule
    # row-level files, also for a merge, so that --out is complete in itself
    write_csv(args.out / "pairs.csv", pairs)
    write_csv(args.out / "per_ontology.csv", per_onto)
    write_csv(args.out / "rq2_entity_forms.csv", units, UNIT_COLUMNS)
    write_csv(args.out / "skipped.csv", skipped, SKIP_COLUMNS)
    print(f"pairs: {len(pairs)}   ontologies: {len(per_onto)}   "
          f"entity units: {len(units)}   skipped: {len(skipped)}", flush=True)

    n_skip = Counter(s["dataset"] for s in skipped)
    n_done = Counter(o["dataset"] for o in per_onto)
    counts = {ds: {"n_manifest_rows": considered[ds], "n_analysed": n_done[ds],
                   "n_skipped": n_skip[ds]} for ds in sorted(considered)}

    tables = {
        "rq1_extent": rq1(pairs, per_onto),
        "rq1_top_patterns": rq1_top_patterns(pairs),
        "coverage": coverage_table(pairs),
        "beyond_pattern": beyond_pattern_table(per_onto),
        "rq2_forms": forms_tables(units, args.partner_rule),
        "rq2_copied_verbatim": copied_verbatim_table(units),
        "rq2_imports": imports_table(pairs, per_onto),
        "rq2_occurrences": occurrences_table(per_onto),
    }
    rq3 = owlapi.run_from_args(args, pairs, per_onto, skipped)
    if rq3 is not None:
        tables.update(rq3["tables"])
        meta["owlapi"] = rq3["meta"]
    for name, rows in tables.items():
        write_csv(args.out / f"{name}.csv", rows, owlapi.TABLE_COLUMNS.get(name))

    summary = build_summary(tables, counts, meta)
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] tables and summary.json in {args.out}")

    bad = unexpected_skips(skipped)
    if bad:
        print(f"[FAIL] {len(bad)} selected manifest rows could not be analysed; "
              f"see skipped.csv in {args.out}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
