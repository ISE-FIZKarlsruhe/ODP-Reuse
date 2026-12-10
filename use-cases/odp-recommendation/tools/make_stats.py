#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_stats.py -- statistics for the grouped UC2 benchmark (PROTOCOL.md).

Reads the result tree ``python -m recobench.run`` writes,

    <results>/<dataset>/<view>/<mask>/<backend>.json

(per-ontology metrics, each the mean over the CV repeats, with the ontology's
CV group, released stems and top-10 lists), and writes tidy CSVs; no number is
typed in.

  reco_headline.csv      one row per (dataset, view, mask, recommender): n,
                         groups, MAP with a CLUSTER bootstrap CI (groups
                         resampled) and an ontology-level CI, P@1, R@10,
                         nDCG@10, MRR, spread of MAP over the repeats.
  reco_paired_tests.csv  the fixed family of comparisons (FAMILIES, PROTOCOL.md)
                         for every (dataset, view, mask), always all of them:
                         mean per-ontology delta, cluster CI, cluster bootstrap
                         p, the exact sign test over GROUPS with its Holm-
                         adjusted p (Holm over the family), and the verdict:
                           direction  a>b / a<b when the 95% cluster CI
                                      (unadjusted) and the group sign test point
                                      the same way, else empty
                           verdict    the direction when the Holm-adjusted group
                                      sign-test p < alpha, else "not shown"
                                      ("missing" for absent results, see below);
                                      a<b is a significant LOSS of A
                           both_tests_holm  yes/no, the same rule
                         Every verdict is on the group unit. The ontology-level
                         CI, W/L/T and sign-test p (raw and Holm) are a contrast,
                         never a verdict. Power: n_nontied_groups, the best Holm p
                         those groups allow (all in one direction, smallest p of
                         the family) and whether it can fall below alpha.
                         Holm and the verdicts use the exact sign-test p-values;
                         the CSV gives them with 6 decimals.
  reco_power.csv         per (dataset, view, mask): groups, family size and the
                         smallest number of non-tied groups, all in one
                         direction, that can reach Holm p < alpha.
  reco_dul_split.csv     means only (no test, no verdict: the strata are defined
                         by the truth): MAP and P@1 of every recommender on the
                         ontologies whose truth includes DUL and on the others
                         (view "all").
  reco_dul_rank.csv      the share of top-10 lists that contain DUL (all lists,
                         and the lists of ontologies whose truth includes DUL)
                         and that rank it first, per recommender, in every view
                         whose catalogue holds DUL.

The family is fixed. A (dataset, view, mask) whose results lack a backend of
the family stops the script; with ``--allow-missing`` the comparison is written
with verdict "missing" and p = 1 and still counts in the Holm family, which never
shrinks. ``--family without-popularity-vs-retrieval`` drops the one comparison
added before the v2.0.0 run (popularity vs embedding retrieval), to show that
the family without it differs by that row only (and by the Holm multipliers).

Usage
-----
    python tools/make_stats.py --results C:\\tmp\\uc2\\v2.0.0
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from recobench.stats import (bootstrap_ci, cluster_bootstrap_ci,  # noqa: E402
                             holm, paired_delta, paired_delta_clustered, sign_test_p)

# The fixed comparison family of PROTOCOL.md, the same for every (dataset,
# view, mask). "popularity vs embedding retrieval" was added before the v2.0.0
# run (authors' decision of 10 December 2026, review extra finding 1): the
# documentation baseline the reuse data is tested against is then also the
# strongest one, not only Doc2Vec. CF (Jaccard) vs random is not in the family
# (D-7): popularity vs random is its pre-specified equivalent.
POP_VS_RETRIEVAL = ("popularity vs embedding retrieval", "popularity", "embed_item")
COMPARISONS = [
    ("CF (Jaccard) vs popularity", "cf_jaccard", "popularity"),
    ("CF (embedding) vs popularity", "embed_knn", "popularity"),
    ("CF (Jaccard) vs CF (embedding)", "cf_jaccard", "embed_knn"),
    ("popularity vs Doc2Vec", "popularity", "doc2vec"),
    POP_VS_RETRIEVAL,
    ("CF (Jaccard) vs Doc2Vec", "cf_jaccard", "doc2vec"),
    ("popularity vs random", "popularity", "random"),
    ("embedding retrieval vs Doc2Vec", "embed_item", "doc2vec"),
    ("Doc2Vec vs random", "doc2vec", "random"),
    ("embedding retrieval vs random", "embed_item", "random"),
]
FAMILIES = {
    "protocol": COMPARISONS,
    "without-popularity-vs-retrieval": [c for c in COMPARISONS if c != POP_VS_RETRIEVAL],
}
DUL_SUBSETS = ("truth_with_dul", "truth_without_dul")
DUL = "dul"
P_DECIMALS = 6     # p-values in the CSVs; Holm and the verdicts use exact values
METRICS = [("map", "map"), ("precision@1", "p_at_1"), ("recall@10", "r_at_10"),
           ("ndcg@10", "ndcg_at_10"), ("mrr", "mrr")]


def discover(results: Path) -> dict:
    """{(dataset, view, mask): {backend: document}}."""
    out: dict = {}
    for ds in sorted(p for p in results.iterdir() if p.is_dir()):
        if ds.name.startswith(".") or ds.name == "stats":
            continue
        for view in sorted(p for p in ds.iterdir() if p.is_dir()):
            for mask in sorted(p for p in view.iterdir() if p.is_dir()):
                docs = {f.stem: json.loads(f.read_text(encoding="utf-8"))
                        for f in sorted(mask.glob("*.json"))}
                if docs:
                    out[(ds.name, view.name, mask.name)] = docs
    return out


def _release(results: Path, dataset: str) -> str:
    f = results / dataset / "run.json"
    if f.is_file():
        return json.loads(f.read_text(encoding="utf-8")).get("release_version", "")
    return ""


def write_csv(path: Path, header: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=header, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in header})
    print(f"[OK] {path}  ({len(rows)} rows)")


def _fmt_wlt(d: dict, prefix: str = "") -> str:
    return f"{d[prefix + 'wins']}/{d[prefix + 'losses']}/{d[prefix + 'ties']}"


def headline_rows(tree: dict, results: Path, n_boot: int, seed: int) -> list[dict]:
    rows = []
    for (ds, view, mask), docs in sorted(tree.items()):
        for b, doc in sorted(docs.items()):
            per = doc.get("per_ontology", [])
            if not per:
                continue
            ci = cluster_bootstrap_ci(per, "map", n_boot=n_boot, seed=seed)
            oc = bootstrap_ci(per, "map", n_boot=n_boot, seed=seed)
            p1 = cluster_bootstrap_ci(per, "precision@1", n_boot=n_boot, seed=seed)
            reps = doc.get("summary", {}).get("map_by_repeat") or []
            row = {"dataset": ds, "view": view, "mask": mask, "recommender": b,
                   "information": doc.get("information", ""),
                   "release_version": doc.get("release_version") or _release(results, ds),
                   "n": ci["n"], "n_groups": ci["n_groups"],
                   "cluster_ci_lo": ci["lo"], "cluster_ci_hi": ci["hi"],
                   "onto_ci_lo": oc["lo"], "onto_ci_hi": oc["hi"],
                   "p_at_1_cluster_ci_lo": p1["lo"], "p_at_1_cluster_ci_hi": p1["hi"],
                   "map_sd_over_repeats": round(float(np.std(reps)), 4) if reps else ""}
            for key, col in METRICS:
                row[col] = round(float(np.mean([float(r.get(key, 0) or 0) for r in per])), 4)
            rows.append(row)
    return rows


def _paired_row(per_a, per_b, n_boot, seed, alpha) -> dict:
    d = paired_delta_clustered(per_a, per_b, "map", n_boot=n_boot, seed=seed, alpha=alpha)
    if not d.get("n"):
        return {}
    o = paired_delta(per_a, per_b, "map", n_boot=n_boot, seed=seed)
    return {"status": "ok", "n": d["n"], "n_groups": d["n_groups"],
            "mean_delta": d["mean_delta"],
            "ci_lo": d["ci_lo"], "ci_hi": d["ci_hi"], "p_bootstrap": d["p_bootstrap"],
            "group_win_loss_tie": f"{d['group_wins']}/{d['group_losses']}/{d['group_ties']}",
            "n_nontied_groups": d["group_wins"] + d["group_losses"],
            "p_sign_groups": d["p_sign_groups"],
            "onto_ci_lo": o["ci_lo"], "onto_ci_hi": o["ci_hi"],
            "win_loss_tie": _fmt_wlt(d), "p_sign_ontologies": d["p_sign_ontologies"],
            "direction": d["direction"],
            "both_tests_raw": "yes" if d["both_tests"] else "no"}


def _missing_row() -> dict:
    """A comparison of the family whose results are absent: p = 1, no verdict,
    and it still counts in the Holm family."""
    return {"status": "missing", "p_sign_groups": 1.0, "p_sign_ontologies": 1.0,
            "n_nontied_groups": 0, "direction": "", "both_tests_raw": "no"}


def min_nontied_groups(m: int, alpha: float) -> int:
    """The smallest number of non-tied groups that can reach a Holm-adjusted
    group sign-test p below ``alpha`` in a family of ``m``: all of them in one
    direction (two-sided p = 2^(1-g)) and the smallest p of the family (Holm
    multiplies it by m)."""
    g = 1
    while m * sign_test_p(g, 0) >= alpha:
        g += 1
    return g


def _apply_holm(rows: list[dict], alpha: float) -> None:
    """Holm over the whole fixed family (missing comparisons count with p = 1)."""
    if not rows:
        return
    m = len(rows)
    # Holm and the verdict use the exact p-values; they are rounded (6 decimals)
    # only for the CSV, after the verdict is made
    hg = holm([r["p_sign_groups"] for r in rows])
    ho = holm([r["p_sign_ontologies"] for r in rows])
    for r, g, o in zip(rows, hg, ho):
        r["p_sign_groups_holm"] = round(g, P_DECIMALS)
        r["p_sign_ontologies_holm"] = round(o, P_DECIMALS)
        r["p_sign_groups"] = round(r["p_sign_groups"], P_DECIMALS)
        r["p_sign_ontologies"] = round(r["p_sign_ontologies"], P_DECIMALS)
        r["holm_family_size"] = m
        sig = bool(r["direction"]) and g < alpha
        r["both_tests_holm"] = "yes" if sig else "no"
        r["verdict"] = ("missing" if r["status"] == "missing"
                        else r["direction"] if sig else "not shown")
        best = min(1.0, m * sign_test_p(r["n_nontied_groups"], 0))
        r["best_possible_p_holm"] = round(best, P_DECIMALS)
        r["can_reach_alpha"] = "yes" if best < alpha else "no"


def paired_rows(tree: dict, n_boot: int, seed: int, alpha: float,
                family: str = "protocol", allow_missing: bool = False) -> list[dict]:
    comparisons = FAMILIES[family]
    out, missing = [], []
    for (ds, view, mask), docs in sorted(tree.items()):
        fam = []
        for label, a, b in comparisons:
            r = {}
            if a in docs and b in docs:
                r = _paired_row(docs[a]["per_ontology"], docs[b]["per_ontology"],
                                n_boot, seed, alpha)
            if not r:
                lost = ", ".join(x for x in (a, b) if x not in docs) or "no shared ontologies"
                missing.append(f"{ds}/{view}/{mask}: {label} ({lost})")
                r = _missing_row()
            r.update({"dataset": ds, "view": view, "mask": mask, "comparison": label,
                      "method_a": a, "method_b": b})
            fam.append(r)
        _apply_holm(fam, alpha)
        out += fam
    if missing and not allow_missing:
        raise SystemExit("[ERROR] the fixed comparison family is incomplete; run the "
                         "missing backends, or pass --allow-missing to report them as "
                         "'missing' (p = 1, still counted by Holm):\n  "
                         + "\n  ".join(missing))
    return out


def power_rows(tree: dict, paired: list[dict], alpha: float) -> list[dict]:
    """The power statement of every (dataset, view, mask) family."""
    out = []
    for (ds, view, mask), docs in sorted(tree.items()):
        fam = [r for r in paired if (r["dataset"], r["view"], r["mask"]) == (ds, view, mask)]
        if not fam:
            continue
        m = len(fam)
        per = max((d.get("per_ontology", []) for d in docs.values()), key=len)
        groups = {r.get("group") or f"__self__:{r['ontology']}" for r in per}
        g = min_nontied_groups(m, alpha)
        able = sum(1 for r in fam if r["can_reach_alpha"] == "yes")
        out.append({
            "dataset": ds, "view": view, "mask": mask, "n": len(per),
            "n_groups": len(groups), "holm_family_size": m, "alpha": alpha,
            "min_nontied_groups": g,
            "best_possible_p_holm_all_groups":
                round(min(1.0, m * sign_test_p(len(groups), 0)), 6),
            "n_comparisons_that_can_pass": able,
            "any_comparison_can_pass": "yes" if able else "no",
            "statement": (f"{ds}/{view}/{mask}: {len(per)} ontologies in {len(groups)} "
                          f"groups; with Holm over {m} comparisons a comparison needs at "
                          f"least {g} non-tied groups, all in one direction, to reach "
                          f"p < {alpha:g} (and only if its p is the smallest of the "
                          f"family); {able} of the {m} comparisons have that many")})
    return out


def _has_dul(row: dict) -> bool:
    return DUL in (row.get("truth") or "").split(";")


def _group(row: dict) -> str:
    return row.get("group") or f"__self__:{row['ontology']}"


def dul_rows(tree: dict) -> list[dict]:
    """Means only: the strata are defined by the outcome, so no test applies."""
    out = []
    for (ds, view, mask), docs in sorted(tree.items()):
        if view != "all":
            continue
        for b, doc in sorted(docs.items()):
            per = doc.get("per_ontology", [])
            if not per or "truth" not in per[0]:
                continue
            for subset in DUL_SUBSETS:
                rows = [r for r in per if _has_dul(r) == (subset == "truth_with_dul")]
                if not rows:
                    continue
                out.append({
                    "dataset": ds, "view": view, "mask": mask, "subset": subset,
                    "recommender": b, "information": doc.get("information", ""),
                    "n": len(rows), "n_groups": len({_group(r) for r in rows}),
                    "map": round(float(np.mean([float(r.get("map", 0) or 0)
                                                for r in rows])), 4),
                    "p_at_1": round(float(np.mean([float(r.get("precision@1", 0) or 0)
                                                   for r in rows])), 4)})
    return out


def dul_rank_rows(tree: dict, top_n: int = 10) -> list[dict]:
    """How often a recommender's top-``top_n`` lists contain DUL, and rank it first."""
    out = []
    for (ds, view, mask), docs in sorted(tree.items()):
        for b, doc in sorted(docs.items()):
            per = doc.get("per_ontology", [])
            if not per or "top_by_repeat" not in per[0]:
                continue
            cat = doc.get("catalog")
            if (DUL not in cat) if cat is not None else view != "all":
                continue
            n = n_dul = n_first = t = t_dul = 0
            for r in per:
                truth_dul = _has_dul(r)
                for lst in r.get("top_by_repeat") or []:
                    top = [x for x in lst.split(";") if x][:top_n]
                    n += 1
                    n_dul += DUL in top
                    n_first += bool(top) and top[0] == DUL
                    if truth_dul:
                        t += 1
                        t_dul += DUL in top
            out.append({
                "dataset": ds, "view": view, "mask": mask, "recommender": b,
                "information": doc.get("information", ""), "top_n": top_n,
                "n_lists": n, "n_lists_with_dul": n_dul,
                "share_lists_with_dul": round(n_dul / n, 4) if n else "",
                "share_lists_dul_first": round(n_first / n, 4) if n else "",
                "n_lists_dul_truth": t, "n_dul_truth_lists_with_dul": t_dul,
                "share_dul_truth_lists_with_dul": round(t_dul / t, 4) if t else ""})
    return out


HEADLINE_COLS = ["dataset", "view", "mask", "recommender", "information", "release_version",
                 "n", "n_groups", "map", "cluster_ci_lo", "cluster_ci_hi", "onto_ci_lo",
                 "onto_ci_hi", "p_at_1", "p_at_1_cluster_ci_lo", "p_at_1_cluster_ci_hi",
                 "r_at_10", "ndcg_at_10", "mrr", "map_sd_over_repeats"]
PAIRED_COLS = ["dataset", "view", "mask", "comparison", "method_a", "method_b", "status",
               "n", "n_groups", "mean_delta", "ci_lo", "ci_hi", "p_bootstrap",
               "group_win_loss_tie", "n_nontied_groups", "p_sign_groups",
               "p_sign_groups_holm", "holm_family_size", "direction", "verdict",
               "both_tests_holm", "both_tests_raw", "best_possible_p_holm",
               "can_reach_alpha", "onto_ci_lo", "onto_ci_hi", "win_loss_tie",
               "p_sign_ontologies", "p_sign_ontologies_holm"]
POWER_COLS = ["dataset", "view", "mask", "n", "n_groups", "holm_family_size", "alpha",
              "min_nontied_groups", "best_possible_p_holm_all_groups",
              "n_comparisons_that_can_pass", "any_comparison_can_pass", "statement"]
DUL_COLS = ["dataset", "view", "mask", "subset", "recommender", "information", "n",
            "n_groups", "map", "p_at_1"]
DUL_RANK_COLS = ["dataset", "view", "mask", "recommender", "information", "top_n",
                 "n_lists", "n_lists_with_dul", "share_lists_with_dul",
                 "share_lists_dul_first", "n_lists_dul_truth",
                 "n_dul_truth_lists_with_dul", "share_dul_truth_lists_with_dul"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True,
                    help="the --out directory of python -m recobench.run")
    ap.add_argument("--out-dir", type=Path, default=None, help="default <results>/stats")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--family", choices=sorted(FAMILIES), default="protocol",
                    help="the comparison family (PROTOCOL.md): 'protocol' (10 "
                         "comparisons) or 'without-popularity-vs-retrieval' (the 9 "
                         "before that row was added)")
    ap.add_argument("--allow-missing", action="store_true",
                    help="write a comparison whose results are absent as 'missing' "
                         "(p = 1, counted by Holm) instead of stopping")
    ap.add_argument("--top-n", type=int, default=10,
                    help="list length for reco_dul_rank.csv")
    args = ap.parse_args(argv)

    tree = discover(args.results)
    if not tree:
        sys.exit(f"[ERROR] no <dataset>/<view>/<mask>/<backend>.json under {args.results}")
    out = args.out_dir or (args.results / "stats")
    # everything is computed before anything is written: an incomplete family
    # leaves no partial output behind
    headline = headline_rows(tree, args.results, args.n_boot, args.seed)
    paired = paired_rows(tree, args.n_boot, args.seed, args.alpha, family=args.family,
                         allow_missing=args.allow_missing)
    power = power_rows(tree, paired, args.alpha)
    write_csv(out / "reco_headline.csv", HEADLINE_COLS, headline)
    write_csv(out / "reco_paired_tests.csv", PAIRED_COLS, paired)
    write_csv(out / "reco_power.csv", POWER_COLS, power)
    write_csv(out / "reco_dul_split.csv", DUL_COLS, dul_rows(tree))
    write_csv(out / "reco_dul_rank.csv", DUL_RANK_COLS, dul_rank_rows(tree, args.top_n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
