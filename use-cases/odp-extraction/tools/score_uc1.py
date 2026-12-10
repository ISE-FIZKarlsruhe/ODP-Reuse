#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
score_uc1.py -- every number of the UC1 table, from per-ontology outputs.

Inputs
    --gt DIR            make_gt.py output: gt_hosts.jsonl (entity universe of
                        each host), gt_instances.jsonl (reused entities of
                        each ontology-pattern pair), in plain IRIs, and
                        gt_meta.json.
    --run VARIANT=DIR   a run_uc1.py output (embedding grids), VARIANT being
                        ``plain`` or ``hashed``; one per variant.
    --methods VARIANT=FILE
                        a run_method_eval.py predictions.jsonl (connected
                        components, namespace grouping, Asprino et al. step 1,
                        Lawrynowicz et al.).  Repeatable, also for one variant:
                        the files are merged, and a prediction given twice is
                        refused.  Rows ``law_ap:support<N>`` and ``law_cfp:
                        support<N>`` (run_method_eval.py --row-suffix) are the
                        support sensitivity rows (README, "Lawrynowicz et al.").
    --groups [DATASET=]FILE
                        the repository groups of the recommendation use case,
                        ``use-cases/odp-recommendation/groups/<release>/
                        groups.csv`` (dataset, ontology_id, base_group, group),
                        so that both use cases resample and test the same
                        groups (review C-5).  Repeatable; a file without a
                        ``dataset`` column is given as DATASET=FILE.  Every
                        scored ontology must have a group.
    --raw-archive FILE  the tar.gz of the raw per-ontology outputs
                        (pack_uc1.py), recorded by name and SHA-256.

THE GROUND TRUTH IS CHECKED FIRST (review C-3)
    gt_meta.json must say ``consistent_with_view: true`` with nothing refused,
    and every host must have at least one instance.  Otherwise the ground truth
    and the release were built from different code or files: the scorer stops,
    and the remedy is to rebuild, never to score around it.
    ``--allow-inconsistent-gt`` scores anyway, for a preview, and score_meta.json
    says so.  A ground truth make_gt.py refused (machine paths in its IRIs) is
    never scored.

For the hashed variant the ground truth is mapped through the corpus's IRI hash
(``build_release.hash_iri``, vocabulary namespaces untouched, as
``hash_corpus.py`` does), so plain and hashed runs are scored against the same
instances.

What is scored, per ontology and per view (``all`` instances, and ``ge3``:
instances of at least --min-size entities, ontologies without one dropped):

  one_cluster, singletons            the degenerate partitions
  connected_components, namespace,   from --methods (absent rows: abstained)
  asprino_cc, law_ap, law_cfp
  law_ap:support<N>, ...             sensitivity rows, when given; never in
                                     the LaTeX table
  E = <embedder>+<clusterer>         the grid configuration with the highest
                                     silhouette (first in grid order on ties)
  E:random_k                         uniform random partition into the same
                                     number of clusters, mean of --reps draws
  E:random_sizes                     E's labels shuffled over the entities
                                     (same cluster sizes and noise), mean
  E:oracle                           per metric, the best grid configuration
                                     against the ground truth (upper bound)
  E:grid_null                        per metric, the best of the grid after
                                     shuffling every configuration, mean over
                                     draws -- the null of the oracle

Metrics (extractbench/metrics.py): ari (adjusted Rand index over all host
entities with one "no pattern" block; unclustered entities form one predicted
block), ceaf_f1 (CEAF-e), mf1_legacy (the published matched-pair F1),
mf1_penalised (the same matching, unmatched clusters and instances count 0).

A method that produced nothing for an ontology (failed run, no grid
configuration, missing prediction) is scored as predicting no pattern, flagged
``abstained`` and kept in the denominator.

Statistics (extractbench/stats.py), the decision rule of UC2
    summary.csv   mean; 95% percentile bootstrap CI over ontologies, and over
                  groups (whole groups resampled).
    paired.csv    paired differences a - b over the ontologies both rows
                  scored: bootstrap CI over ontologies and over groups; the
                  exact sign test over ontologies (p_sign, Holm: p_holm) and
                  over groups, each group voting once with the sign of its
                  mean difference (p_group, Holm: p_holm_group); ``direction``
                  'a>b' / 'a<b' when the group CI excludes 0 and the group
                  votes agree; ``verdict`` = direction when p_holm_group <
                  0.05, else empty.  The ontology-level test is kept as a
                  contrast; a verdict is decided by groups only.
                  Holm family ``main``: every comparison of one variant x
                  dataset x view x metric -- each embedding row against its
                  two random nulls, the degenerate partitions, connected
                  components and the three published rows; every published
                  row and connected components against one another and
                  against one cluster; the oracle against the selected
                  configuration and the grid null.  These are the comparisons
                  a reader of the table makes (review extra finding 3).
                  ``best_embedding`` names the silhouette-selected embedding
                  row with the highest mean in that cell (ties: grid order);
                  all four are in the family, so the family does not depend
                  on the data.  Family ``sensitivity``: law_ap:support<N> -
                  law_ap and law_cfp:support<N> - law_cfp, Holm on their own.

Outputs (--out)
    per_ontology.csv, summary.csv, paired.csv, oracle.csv, alignment.csv,
    table8_<variant>_<view>.tex, score_meta.json (inputs by name and SHA-256,
    the code state; no absolute path), and with both variants:
    plain_minus_hashed.csv
                  plain - hashed per row, with the statistics of paired.csv:
                  the test of namespace information carried by the plain
                  token order (review C-2).  Family ``leakage`` (Holm per
                  dataset x view x metric): the silhouette-selected and oracle
                  embedding rows.  The method rows are listed with what to
                  expect: 0 for connected components and Lawrynowicz et al.
                  (the twin is a bijection), > 0 by construction for
                  namespace grouping.
    twin_check.csv, twin_check_differences.csv
                  per dataset and method, the hashed predictions against the
                  plain ones mapped through the hash.  Connected components
                  and Lawrynowicz et al. must be identical (review extra
                  finding 4); a difference is a twin problem, printed as a
                  WARNING and counted in score_meta.json.
    namespace_twin.csv
                  namespace grouping on both corpora (review C-7 item 3).  On
                  the twin every hashed IRI has the namespace
                  ``http://www.mydata.org/``, so the method returns one
                  cluster and scores ARI 0 by construction, except where a
                  host has entities in a namespace the twin leaves readable
                  (RDF, RDFS, OWL, XSD, XML and the annotation namespaces).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_USECASE = Path(__file__).resolve().parent.parent
_REPO = _USECASE.parent.parent
for _p in (_USECASE, _REPO / "pipeline"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from extractbench import metrics as M  # noqa: E402
from extractbench import nulls  # noqa: E402
from extractbench import provenance as P  # noqa: E402
from extractbench import stats as S  # noqa: E402

EMBS = (("owl2vec", "kmeans"), ("owl2vec", "hdbscan"),
        ("rdf2vec", "kmeans"), ("rdf2vec", "hdbscan"))
METHOD_ROWS = ("connected_components", "namespace", "asprino_cc", "law_ap",
               "law_cfp")
PUBLISHED = ("asprino_cc", "law_ap", "law_cfp")
REF_ROWS = ("one_cluster", "singletons") + METHOD_ROWS
SUFFIXES = ("", ":random_k", ":random_sizes", ":oracle", ":grid_null")
EMB_ROWS = tuple(f"{e}+{c}{s}" for e, c in EMBS for s in SUFFIXES)
ROW_ORDER = REF_ROWS + EMB_ROWS
# run_method_eval.py --row-suffix ":support4" (README: the support-4 rows)
SENSITIVITY = re.compile(r"^(law_ap|law_cfp):support\d+$")
# the rows whose plain - hashed difference tests order-borne leakage (C-2)
LEAK_FAMILY = tuple(f"{e}+{c}{s}" for e, c in EMBS for s in ("", ":oracle"))
VIEWS = ("all", "ge3")
DATASETS = ("github", "noOBO", "OBO")
GT_FILES = ("gt_hosts.jsonl", "gt_instances.jsonl", "gt_meta.json")
PER_COLS = ["variant", "dataset", "view", "ontology_id", "row", *M.METRICS,
            "n_pred", "n_gt", "n_entities", "config", "abstained"]
STAT_COLS = ["n", "mean_delta", "ci_lo", "ci_hi", "wins", "losses", "ties",
             "p_sign", "p_holm", "n_groups", "gci_lo", "gci_hi", "g_wins",
             "g_losses", "g_ties", "p_group", "p_holm_group", "direction",
             "verdict"]
PAIR_COLS = ["variant", "dataset", "view", "metric", "family", "a", "b",
             "best_embedding", *STAT_COLS]
LEAK_COLS = ["dataset", "view", "metric", "row", "family", "expected",
             "mean_plain", "mean_hashed", *STAT_COLS]
LEAK_EXPECT = {
    "connected_components": "0: structure only, and the twin is a bijection",
    "law_ap": "0: the twin is a bijection (review extra finding 4)",
    "law_cfp": "0: the twin is a bijection (review extra finding 4)",
    "namespace": "> 0 by construction: every hashed IRI has one namespace",
    "asprino_cc": "about 0: greedy modularity may break ties by node order",
}
TWIN_EXPECT = {
    "connected_components": "identical",
    "law_ap": "identical",
    "law_cfp": "identical",
    "asprino_cc": "may differ: greedy modularity breaks ties by node order",
    "namespace": "differs by construction: every hashed IRI has one namespace",
}
TWIN_COLS = ["dataset", "method", "expected", "n_both", "n_identical",
             "n_different", "n_only_plain", "n_only_hashed", "different"]
TWIN_DIFF_COLS = ["dataset", "ontology_id", "method", "expected",
                  "n_pred_plain", "n_pred_hashed", "ari_between"]
NS_COLS = ["dataset", "view", "n_hosts", "mean_ari_plain", "mean_ari_hashed",
           "n_hashed_abstained", "n_hashed_one_namespace",
           "n_hashed_readable_namespaces", "mean_ari_hashed_readable",
           "n_hashed_ari_nonzero", "max_ari_hashed"]
DS_LABEL = {"github": "GitHub", "noOBO": "Paper \\& Repo"}
LABEL = {
    "one_cluster": "One cluster", "singletons": "Singletons",
    "connected_components": "Connected components",
    "namespace": "Namespace grouping",
    "asprino_cc": "Asprino et al.\\ (step 1)",
    "law_ap": "{\\L}awrynowicz et al.\\ (axiom patterns)",
    "law_cfp": "{\\L}awrynowicz et al.\\ (class frames)",
    "owl2vec": "OWL2Vec*-style", "rdf2vec": "RDF2Vec-style",
    "kmeans": "K-Means", "hdbscan": "HDBSCAN",
}


# ---------------------------------------------------------------- inputs
def _jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip()]


def load_gt(gt_dir: Path) -> dict:
    inst: dict = defaultdict(dict)
    for r in _jsonl(gt_dir / "gt_instances.jsonl"):
        inst[(r["dataset"], r["ontology_id"])][r["pattern"]] = list(r["entities"])
    return {(h["dataset"], h["ontology_id"]):
            {"entities": list(h["entities"]),
             "gt": inst.get((h["dataset"], h["ontology_id"]), {})}
            for h in _jsonl(gt_dir / "gt_hosts.jsonl")}


def is_sensitivity(row: str) -> bool:
    return bool(SENSITIVITY.match(row))


def row_rank(row: str) -> tuple:
    """Table order; a sensitivity row right after the row it varies."""
    if row in ROW_ORDER:
        return (ROW_ORDER.index(row), row)
    base = row.split(":", 1)[0]
    return (ROW_ORDER.index(base) if base in ROW_ORDER else len(ROW_ORDER),
            row)


def read_gt_meta(gt_dir: Path) -> tuple[dict, list[str], bool]:
    """(gt_meta, problems, fatal).  A fatal problem cannot be overridden."""
    path = gt_dir / "gt_meta.json"
    if not path.is_file():
        return {}, ["gt_meta.json is missing, so whether this ground truth "
                    "agrees with the release is unknown"], False
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta.get("refused"):
        return meta, [f"make_gt.py refused this ground truth "
                      f"({meta['refused']}; see gt_machine_paths.csv)"], True
    problems = []
    if meta.get("consistent_with_view") is not True:
        problems.append(
            f"gt_meta.json: consistent_with_view is "
            f"{meta.get('consistent_with_view')!r} "
            f"({meta.get('n_mismatches', '?')} disagreements with the release; "
            f"see gt_mismatches.csv)")
    return meta, problems, False


def _refuse(problems: list[str], overridable: bool = True) -> int:
    for msg in problems:
        print(f"[REFUSED] {msg}", flush=True)
    print("[REFUSED] The ground truth does not match the release it was built "
          "from: rebuild it with make_gt.py from that release and the corpus "
          "the methods ran on; never score around it."
          + (" (--allow-inconsistent-gt scores a preview anyway.)"
             if overridable else ""), flush=True)
    return 1


def load_groups(specs: list[str]) -> tuple[dict, list[dict]]:
    """{(dataset, ontology_id): group} and the files by name and SHA-256.

    A spec is FILE (with a ``dataset`` column, as UC2's frozen
    ``groups/<release>/groups.csv``) or DATASET=FILE (any file with
    ``ontology_id`` and ``group``; with a dataset column, only that dataset's
    rows are read)."""
    groups: dict = {}
    refs = []
    for spec in specs:
        ds, sep, rest = str(spec).partition("=")
        prefix, path = (ds, Path(rest)) if sep and ds in DATASETS else \
            (None, Path(spec))
        with path.open(encoding="utf-8", newline="") as fh:
            rd = csv.DictReader(fh)
            cols = rd.fieldnames or []
            if "ontology_id" not in cols or "group" not in cols:
                raise SystemExit(f"--groups {path.name}: needs the columns "
                                 f"ontology_id and group")
            if "dataset" not in cols and prefix is None:
                raise SystemExit(f"--groups {path.name} has no dataset column: "
                                 f"give it as DATASET={path.name}")
            for r in rd:
                d = r["dataset"] if "dataset" in cols else prefix
                if prefix is not None and d != prefix:
                    continue
                key, g = (d, r["ontology_id"]), (r["group"] or "").strip()
                if not g:
                    raise SystemExit(f"--groups {path.name}: {d}/"
                                     f"{r['ontology_id']} has an empty group")
                if groups.get(key, g) != g:
                    raise SystemExit(f"--groups: {d}/{r['ontology_id']} is in "
                                     f"two groups ({groups[key]}, {g})")
                groups[key] = g
        refs.append(P.file_ref(path))
    return groups, refs


def index_run(run_dir: Path) -> dict:
    out = {}
    for p in sorted((run_dir / "onto").rglob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out[(d["dataset"], d["ontology_id"])] = str(p)
    return out


def load_methods(paths: list[Path]) -> tuple[dict, list[str]]:
    """{(dataset, ontology): {method: clusters}} merged over the files, and
    the sensitivity rows found.  A prediction given twice is refused."""
    out: dict = defaultdict(dict)
    extra: set = set()
    for path in paths:
        for r in _jsonl(path):
            m = r["method"]
            if m not in METHOD_ROWS and not is_sensitivity(m):
                continue          # all_in_one, singletons: scored here anyway
            key = (r["dataset"], r["ontology"])
            if m in out[key]:
                raise SystemExit(f"--methods: {key[0]}/{key[1]} {m} is given "
                                 f"twice (again in {path.name})")
            out[key][m] = r["clusters"]
            if is_sensitivity(m):
                extra.add(m)
    return dict(out), sorted(extra, key=row_rank)


def tree_digest(run_dir: Path) -> dict:
    """A run_uc1.py output by name, and a digest of the files read here (the
    same digest pack_uc1.py records for the archived tree)."""
    return P.run_tree_digest(run_dir)


def iri_mapper(variant: str):
    if variant == "plain":
        return lambda iri: iri
    from build_release import hash_iri
    from hash_corpus import protected_prefixes
    protected = protected_prefixes()
    return lambda iri: iri if iri.startswith(protected) else hash_iri(iri)


# ---------------------------------------------------------------- scoring
def _row(name, scores, *, config="", n_pred=None, abstained=0):
    d = {"row": name, **{m: scores[m] for m in M.METRICS},
         "n_pred": scores.get("n_pred", "") if n_pred is None else n_pred,
         "n_gt": scores["n_gt"], "config": config, "abstained": abstained}
    return d


def _mean(dicts):
    return {m: float(np.mean([d[m] for d in dicts])) for m in M.METRICS}


def candidates(run: dict | None, emb: str, cl: str, universe: list[str]):
    """Aligned (config, silhouette, labels) of one grid, or None if absent."""
    if not run or run.get("error"):
        return None
    entry = run.get("embedders", {}).get(emb)
    if not entry or entry.get("error"):
        return None
    cands = entry.get("clusterers", {}).get(cl) or []
    if not cands:
        return None
    pos = {e: i for i, e in enumerate(run["entities"])}
    idx = [pos.get(e, -1) for e in universe]
    out = []
    for c in cands:
        lab = c["labels"]
        out.append((c["config"], float(c["silhouette"]),
                    np.array([lab[i] if i >= 0 else -1 for i in idx], dtype=int)))
    return out


def score_ontology(task: dict) -> tuple[list[dict], dict]:
    """All rows of one (variant, ontology), both views."""
    variant, (ds, oid) = task["variant"], task["key"]
    fmap = iri_mapper(variant)
    universe = [fmap(e) for e in task["entities"]]
    gt_all = {p: {fmap(e) for e in v} for p, v in task["gt"].items()}
    n = len(universe)
    run = (json.loads(Path(task["run_path"]).read_text(encoding="utf-8"))
           if task.get("run_path") else None)
    run_ents = set(run["entities"]) if run else set()
    align = {"variant": variant, "dataset": ds, "ontology_id": oid,
             "n_universe": n, "n_run": len(run_ents),
             "n_missing": len(set(universe) - run_ents) if run else n,
             "n_extra": len(run_ents - set(universe)),
             "run_error": (run or {}).get("error", "missing_run_record")}
    reps = task["reps"]
    grids = {(e, c): candidates(run, e, c, universe) for e, c in EMBS}
    none = np.full(n, -1, dtype=int)
    rows: list[dict] = []
    for view in VIEWS:
        gt = gt_all if view == "all" else M.filter_gt(gt_all, task["min_size"])
        if not gt:
            continue
        sc = M.LabelScorer(universe, gt)
        out = [_row("one_cluster", sc.score(np.zeros(n, dtype=int))),
               _row("singletons", sc.score(np.arange(n)))]
        meth = task.get("methods")
        if meth is not None:
            for m in METHOD_ROWS + tuple(task.get("extra_rows", ())):
                cl = meth.get(m)
                if cl is None:
                    out.append(_row(m, sc.score(none), abstained=1))
                else:
                    out.append(_row(m, M.score_partition(universe, cl, gt)))
        for (e, c) in EMBS:
            name = f"{e}+{c}"
            cands = grids[(e, c)]
            if not cands:
                s0 = sc.score(none)
                for suf in SUFFIXES:
                    out.append(_row(name + suf, s0, abstained=1))
                continue
            cand_scores = [sc.score(lab) for _cfg, _sil, lab in cands]
            best = max(range(len(cands)), key=lambda i: cands[i][1])
            cfg, _sil, lab = cands[best]
            k = int(len(np.unique(lab[lab >= 0])))
            out.append(_row(name, cand_scores[best], config=cfg))
            rk = [sc.score(nulls.random_k_labels(
                      n, max(k, 1), nulls.rng_for(ds, oid, name, "random_k", r)))
                  for r in range(reps)]
            out.append(_row(name + ":random_k", {**_mean(rk), "n_gt": len(gt)},
                            n_pred=max(k, 1)))
            rs = [sc.score(nulls.permuted_labels(
                      lab, nulls.rng_for(ds, oid, name, "random_sizes", r)))
                  for r in range(reps)]
            out.append(_row(name + ":random_sizes",
                            {**_mean(rs), "n_gt": len(gt)}, n_pred=k))
            orc = {m: max(s[m] for s in cand_scores) for m in M.METRICS}
            ibest = max(range(len(cands)), key=lambda i: cand_scores[i]["ari"])
            out.append(_row(name + ":oracle", {**orc, "n_gt": len(gt)},
                            config=cands[ibest][0],
                            n_pred=cand_scores[ibest]["n_pred"]))
            per_rep = []
            for r in range(reps):
                shuf = [sc.score(nulls.permuted_labels(
                            lb, nulls.rng_for(ds, oid, name, cf, "grid", r)))
                        for cf, _s, lb in cands]
                per_rep.append({m: max(s[m] for s in shuf) for m in M.METRICS})
            out.append(_row(name + ":grid_null",
                            {**_mean(per_rep), "n_gt": len(gt)}, n_pred=""))
        for r in out:
            r.update({"variant": variant, "dataset": ds, "view": view,
                      "ontology_id": oid, "n_entities": n})
        rows.extend(out)
    return rows, align


# ---------------------------------------------------------------- aggregation
def _cells(per: list[dict]) -> dict:
    cells: dict = defaultdict(list)
    for r in per:
        cells[(r["variant"], r["dataset"], r["view"], r["row"])].append(r)
    for v in cells.values():
        v.sort(key=lambda r: r["ontology_id"])
    return cells


def summarise(per: list[dict], groups: dict, n_boot: int) -> list[dict]:
    out = []
    for (variant, ds, view, row), rs in sorted(
            _cells(per).items(),
            key=lambda kv: (kv[0][0], kv[0][1], kv[0][2],
                            row_rank(kv[0][3]))):
        grp = [groups.get((ds, r["ontology_id"]), f"{ds}:{r['ontology_id']}")
               for r in rs]
        for m in M.METRICS:
            x = [float(r[m]) for r in rs]
            seed = nulls.stable_seed("boot", variant, ds, view, row, m)
            lo, hi = S.boot_ci(x, n_boot=n_boot, seed=seed)
            d = {"variant": variant, "dataset": ds, "view": view, "row": row,
                 "metric": m, "n": len(x), "mean": float(np.mean(x)),
                 "ci_lo": lo, "ci_hi": hi, "n_groups": "", "gci_lo": "",
                 "gci_hi": "",
                 "n_abstained": sum(int(r["abstained"]) for r in rs)}
            if groups:
                glo, ghi = S.boot_ci(x, n_boot=n_boot, seed=seed, groups=grp)
                d.update({"n_groups": len(set(grp)), "gci_lo": glo,
                          "gci_hi": ghi})
            out.append(d)
    return out


def comparisons() -> list[tuple[str, str]]:
    """The Holm family ``main`` of one variant x dataset x view x metric."""
    pairs = []
    for e, c in EMBS:
        E = f"{e}+{c}"
        pairs += [(E, f"{E}:random_k"), (E, f"{E}:random_sizes"),
                  (E, "one_cluster"), (E, "singletons"),
                  (E, "connected_components")]
        pairs += [(E, m) for m in PUBLISHED]                # extra finding 3
        pairs += [(f"{E}:oracle", E), (f"{E}:oracle", f"{E}:grid_null")]
    pairs += [(m, "one_cluster") for m in METHOD_ROWS]
    pairs += [("asprino_cc", "law_ap"), ("asprino_cc", "law_cfp"),
              ("law_ap", "law_cfp")]
    pairs += [(m, "connected_components") for m in PUBLISHED]
    return pairs


def compare(va: dict, vb: dict, ds: str, groups: dict, n_boot: int,
            seed: int) -> dict | None:
    """Paired statistics of a - b over the ontologies both scored."""
    common = sorted(set(va) & set(vb))
    if not common:
        return None
    d = np.array([va[o] - vb[o] for o in common])
    lo, hi = S.boot_ci(d, n_boot=n_boot, seed=seed)
    row = {"n": len(d), "mean_delta": float(d.mean()), "ci_lo": lo,
           "ci_hi": hi, "wins": int((d > 0).sum()),
           "losses": int((d < 0).sum()), "ties": int((d == 0).sum()),
           "p_sign": S.sign_test(d), "n_groups": "", "gci_lo": "",
           "gci_hi": "", "g_wins": "", "g_losses": "", "g_ties": "",
           "p_group": "", "direction": ""}
    if groups:
        grp = [groups.get((ds, o), f"{ds}:{o}") for o in common]
        glo, ghi = S.boot_ci(d, n_boot=n_boot, seed=seed, groups=grp)
        gs = S.group_sign_test(d, grp)
        row.update({"n_groups": gs["n_groups"], "gci_lo": glo, "gci_hi": ghi,
                    "g_wins": gs["wins"], "g_losses": gs["losses"],
                    "g_ties": gs["ties"], "p_group": gs["p"],
                    "direction": S.direction(glo, ghi, gs["wins"],
                                             gs["losses"])})
    return row


def holm_family(fam: list[dict], grouped: bool) -> None:
    """Holm over one family, on both tests; the verdict uses the groups."""
    for row, p in zip(fam, S.holm([r["p_sign"] for r in fam])):
        row["p_holm"] = p
    for row in fam:
        row["p_holm_group"], row["verdict"] = "", ""
    if grouped:
        for row, p in zip(fam, S.holm([r["p_group"] for r in fam])):
            row["p_holm_group"] = p
            if row["direction"] and p < 0.05:
                row["verdict"] = row["direction"]


def best_embedding(cells: dict, variant: str, ds: str, view: str,
                   m: str) -> str:
    """The silhouette-selected embedding row with the highest mean."""
    best, top = "", None
    for e, c in EMBS:
        rs = cells.get((variant, ds, view, f"{e}+{c}"))
        if rs:
            mu = float(np.mean([float(r[m]) for r in rs]))
            if top is None or mu > top:
                best, top = f"{e}+{c}", mu
    return best


def paired(per: list[dict], groups: dict, n_boot: int) -> list[dict]:
    cells = _cells(per)
    out = []
    for variant, ds, view in sorted({k[:3] for k in cells}):
        sens = [(r, r.split(":", 1)[0]) for r in sorted(
            {k[3] for k in cells if k[:3] == (variant, ds, view)},
            key=row_rank) if is_sensitivity(r)]
        for m in M.METRICS:
            best = best_embedding(cells, variant, ds, view, m)
            for family, pairs in (("main", comparisons()),
                                  ("sensitivity", sens)):
                fam = []
                for a, b in pairs:
                    ra = cells.get((variant, ds, view, a))
                    rb = cells.get((variant, ds, view, b))
                    if not ra or not rb:
                        continue
                    st = compare({r["ontology_id"]: float(r[m]) for r in ra},
                                 {r["ontology_id"]: float(r[m]) for r in rb},
                                 ds, groups, n_boot,
                                 nulls.stable_seed("paired", variant, ds,
                                                   view, m, a, b))
                    if st is not None:
                        fam.append({"variant": variant, "dataset": ds,
                                    "view": view, "metric": m,
                                    "family": family, "a": a, "b": b,
                                    "best_embedding": best, **st})
                holm_family(fam, bool(groups))
                out.extend(fam)
    return out


def plain_minus_hashed(per: list[dict], groups: dict,
                       n_boot: int) -> list[dict]:
    """plain - hashed per row (review C-2: order-borne namespace leakage)."""
    cells = _cells(per)
    both = sorted({k[1:3] for k in cells if k[0] == "plain"}
                  & {k[1:3] for k in cells if k[0] == "hashed"})
    out = []
    for ds, view in both:
        rows = sorted({k[3] for k in cells if k[1:3] == (ds, view)
                       and ("plain", ds, view, k[3]) in cells
                       and ("hashed", ds, view, k[3]) in cells
                       and (k[3] in LEAK_FAMILY or k[3] in METHOD_ROWS
                            or is_sensitivity(k[3]))}, key=row_rank)
        for m in M.METRICS:
            fam, rest = [], []
            for r in rows:
                va = {x["ontology_id"]: float(x[m])
                      for x in cells[("plain", ds, view, r)]}
                vb = {x["ontology_id"]: float(x[m])
                      for x in cells[("hashed", ds, view, r)]}
                st = compare(va, vb, ds, groups, n_boot,
                             nulls.stable_seed("plain-hashed", ds, view, m, r))
                if st is None:
                    continue
                common = sorted(set(va) & set(vb))
                leak = r in LEAK_FAMILY
                row = {"dataset": ds, "view": view, "metric": m, "row": r,
                       "family": "leakage" if leak else "",
                       "expected": ("0 unless the plain token order carries "
                                    "namespace information") if leak else
                       LEAK_EXPECT.get(r.split(":", 1)[0], ""),
                       "mean_plain": float(np.mean([va[o] for o in common])),
                       "mean_hashed": float(np.mean([vb[o] for o in common])),
                       **st}
                (fam if leak else rest).append(row)
            holm_family(fam, bool(groups))
            for row in rest:                    # not tested: no family
                row.update({"p_holm": "", "p_holm_group": "", "verdict": ""})
            out.extend(sorted(fam + rest, key=lambda x: row_rank(x["row"])))
    return out


def _partition(clusters, universe: set) -> set:
    return {frozenset(c) for c in (set(x) & universe for x in clusters) if c}


def twin_check(keys: list, hosts: dict, plain: dict, hashed: dict
               ) -> tuple[list[dict], list[dict], int]:
    """Hashed predictions against the plain ones mapped through the hash
    (review extra finding 4), on the host universes."""
    from sklearn.metrics import adjusted_rand_score
    fmap = iri_mapper("hashed")
    names = sorted({m for v in plain.values() for m in v}
                   | {m for v in hashed.values() for m in v}, key=row_rank)
    summary, diffs = [], []
    for ds in sorted({k[0] for k in keys}):
        for m in names:
            expect = TWIN_EXPECT.get(m.split(":", 1)[0], "")
            n_both = n_same = n_p = n_h = 0
            different = []
            for key in (k for k in keys if k[0] == ds):
                cp = plain.get(key, {}).get(m)
                ch = hashed.get(key, {}).get(m)
                if cp is None or ch is None:
                    n_p += cp is not None
                    n_h += ch is not None
                    continue
                n_both += 1
                uni = [fmap(e) for e in hosts[key]["entities"]]
                us = set(uni)
                a = _partition([[fmap(e) for e in c] for c in cp], us)
                b = _partition(ch, us)
                if a == b:
                    n_same += 1
                    continue
                different.append(key[1])
                diffs.append({
                    "dataset": ds, "ontology_id": key[1], "method": m,
                    "expected": expect, "n_pred_plain": len(a),
                    "n_pred_hashed": len(b),
                    "ari_between": float(adjusted_rand_score(
                        M.pred_labels(uni, a), M.pred_labels(uni, b)))})
            if n_both or n_p or n_h:
                summary.append({"dataset": ds, "method": m, "expected": expect,
                                "n_both": n_both, "n_identical": n_same,
                                "n_different": len(different),
                                "n_only_plain": n_p, "n_only_hashed": n_h,
                                "different": ";".join(different[:20])})
    unexpected = sum(r["n_different"] for r in summary
                     if r["expected"] == "identical")
    return summary, diffs, unexpected


def namespace_twin(per: list[dict]) -> list[dict]:
    """Namespace grouping on both corpora (review C-7 item 3)."""
    cells = _cells(per)
    out = []
    for ds, view in sorted({k[1:3] for k in cells if k[3] == "namespace"}):
        p = cells.get(("plain", ds, view, "namespace"))
        h = cells.get(("hashed", ds, view, "namespace"))
        if not p or not h:
            continue
        pv = {r["ontology_id"]: r for r in p}
        hv = {r["ontology_id"]: r for r in h}
        common = sorted(set(pv) & set(hv))
        abst = [o for o in common if int(hv[o]["abstained"])]
        multi = [o for o in common if o not in abst
                 and int(hv[o]["n_pred"] or 0) > 1]
        ari_h = {o: float(hv[o]["ari"]) for o in common}
        out.append({
            "dataset": ds, "view": view, "n_hosts": len(common),
            "mean_ari_plain": float(np.mean([float(pv[o]["ari"])
                                             for o in common])),
            "mean_ari_hashed": float(np.mean(list(ari_h.values()))),
            "n_hashed_abstained": len(abst),
            "n_hashed_one_namespace": len(common) - len(abst) - len(multi),
            "n_hashed_readable_namespaces": len(multi),
            "mean_ari_hashed_readable": (float(np.mean([ari_h[o]
                                                        for o in multi]))
                                         if multi else ""),
            "n_hashed_ari_nonzero": sum(1 for v in ari_h.values()
                                        if abs(v) > 1e-12),
            "max_ari_hashed": max(ari_h.values())})
    return out


def oracle_table(summary: list[dict], pair_rows: list[dict]) -> list[dict]:
    mean = {(r["variant"], r["dataset"], r["view"], r["row"], r["metric"]):
            r["mean"] for r in summary}
    pr = {(r["variant"], r["dataset"], r["view"], r["metric"], r["a"], r["b"]):
          r for r in pair_rows}
    configs = {f"{e}+{c}" for e, c in EMBS}
    out = []
    for (variant, ds, view, row, m) in sorted(mean):
        if row not in configs:
            continue
        o, g = f"{row}:oracle", f"{row}:grid_null"
        gap = pr.get((variant, ds, view, m, o, row))
        null = pr.get((variant, ds, view, m, o, g))
        out.append({"variant": variant, "dataset": ds, "view": view,
                    "config": row, "metric": m,
                    "unsup": mean[(variant, ds, view, row, m)],
                    "oracle": mean.get((variant, ds, view, o, m), ""),
                    "gap": gap["mean_delta"] if gap else "",
                    "gap_ci_lo": gap["ci_lo"] if gap else "",
                    "gap_ci_hi": gap["ci_hi"] if gap else "",
                    "grid_null": mean.get((variant, ds, view, g, m), ""),
                    "oracle_minus_null": null["mean_delta"] if null else "",
                    "omn_ci_lo": null["ci_lo"] if null else "",
                    "omn_ci_hi": null["ci_hi"] if null else ""})
    return out


# ---------------------------------------------------------------- LaTeX
def _label(row: str) -> str:
    if row in LABEL:
        return LABEL[row]
    base, _, suf = row.partition(":")
    e, c = base.split("+")
    name = f"{LABEL[e]} + {LABEL[c]}"
    return {"": name, "random_k": "\\quad random partition, same $k$",
            "random_sizes": "\\quad random, same cluster sizes",
            "oracle": f"{name}, oracle",
            "grid_null": "\\quad best-of-grid random"}[suf]


def latex(summary: list[dict], variant: str, view: str) -> str:
    val = {(r["dataset"], r["row"], r["metric"]): r for r in summary
           if r["variant"] == variant and r["view"] == view}
    dss = [d for d in ("github", "noOBO") if any(k[0] == d for k in val)]
    n = {d: next(r["n"] for k, r in val.items() if k[0] == d) for d in dss}
    heads = ["ARI", "CEAF-e", "mF$_1$", "mF$_1^{pen}$"]
    what = ("all instances" if view == "all"
            else "instances of $\\geq$3 entities")
    sizes = "; ".join(f"{DS_LABEL[d]} $n={n[d]}$" for d in dss)
    lines = [
        "\\begin{table*}[t]", "\\centering", "\\small",
        f"\\caption{{UC1 ({variant} corpus, {what}"
        "): mean over ontologies of the adjusted Rand index over all host "
        "entities with a ``no pattern'' block (ARI), CEAF-e $F_1$, the "
        "matched-pair $F_1$ as published (mF$_1$) and with unmatched clusters "
        "and instances counted as 0 (mF$_1^{pen}$). Embedding rows: grid "
        "configuration chosen by silhouette; oracle rows: best configuration "
        "per ontology against the ground truth (an upper bound). Random rows "
        "are means over replicates. " + sizes + ".}",
        f"\\label{{tab:uc1_{variant}_{view}}}",
        "\\begin{tabular}{l" + "rrrr" * len(dss) + "}", "\\toprule",
        " & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{DS_LABEL[d]}}}"
                           for d in dss) + " \\\\",
        "Method & " + " & ".join(heads * len(dss)) + " \\\\", "\\midrule"]

    def line(row):
        cells = []
        for d in dss:
            for m in M.METRICS:
                r = val.get((d, row, m))
                cells.append(f"{r['mean']:.3f}" if r else "--")
        return f"{_label(row)} & " + " & ".join(cells) + " \\\\"

    lines += [line(r) for r in REF_ROWS]
    lines.append("\\midrule")
    for e, c in EMBS:
        lines += [line(f"{e}+{c}"), line(f"{e}+{c}:random_k")]
    lines.append("\\midrule")
    for e, c in EMBS:
        lines += [line(f"{e}+{c}:oracle"), line(f"{e}+{c}:grid_null")]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main
def _write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n",
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _pairs(values: list[str], what: str, multi: bool = False) -> dict:
    """VARIANT=PATH options: {variant: path}, or {variant: [paths]}.  Paths
    are made absolute without following links (a short link to a long
    folder is how Windows stays under 260 characters)."""
    out: dict = {}
    for v in values:
        variant, sep, path = v.partition("=")
        if not sep or variant not in ("plain", "hashed"):
            raise SystemExit(f"--{what} expects plain=PATH or hashed=PATH: {v}")
        p = Path(os.path.abspath(path))
        if multi:
            out.setdefault(variant, []).append(p)
        elif variant in out:
            raise SystemExit(f"--{what} {variant}=... is given twice")
        else:
            out[variant] = p
    return out


def _argv(argv: list[str]) -> list[str]:
    """argv without machine paths; VARIANT= and DATASET= prefixes kept."""
    out = []
    for tok in argv:
        pre, sep, rest = str(tok).partition("=")
        if sep and pre in ("plain", "hashed", *DATASETS):
            out.append(f"{pre}={P.sanitize_argv([rest], _REPO)[0]}")
        else:
            out.extend(P.sanitize_argv([tok], _REPO))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--methods", action="append", default=[])
    ap.add_argument("--groups", action="append", default=[],
                    help="[DATASET=]FILE; UC2's groups/<release>/groups.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--min-size", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--datasets", nargs="*", default=["github", "noOBO"])
    ap.add_argument("--allow-inconsistent-gt", action="store_true",
                    help="score a ground truth that disagrees with the "
                         "release (previews only; recorded in score_meta)")
    ap.add_argument("--raw-archive", type=Path, default=None,
                    help="the tar.gz of the raw outputs (pack_uc1.py), "
                         "recorded by name and SHA-256")
    args = ap.parse_args(argv)
    runs = _pairs(args.run, "run")
    meths = _pairs(args.methods, "methods", multi=True)
    if not runs:
        ap.error("give at least one --run VARIANT=DIR")
    if args.raw_archive is not None and not args.raw_archive.is_file():
        ap.error(f"--raw-archive: no such file: {args.raw_archive.name}")

    # 1. the ground truth must be the release's (review C-3)
    gt_dir = Path(os.path.abspath(args.gt))
    gt_meta, problems, fatal = read_gt_meta(gt_dir)
    if fatal or (problems and not args.allow_inconsistent_gt):
        return _refuse(problems, overridable=not fatal)
    hosts = load_gt(gt_dir)
    without = sorted(f"{d}/{o}" for (d, o), h in hosts.items()
                     if d in args.datasets and not h["gt"])
    if without:
        problems.append(f"{len(without)} hosts have an entity universe and no "
                        f"ground-truth instance (first: "
                        f"{', '.join(without[:5])})")
        if not args.allow_inconsistent_gt:
            return _refuse(problems[-1:])
    for msg in problems:
        print(f"[WARNING] scored anyway (--allow-inconsistent-gt): {msg}",
              flush=True)
    keys = [k for k in sorted(hosts)
            if k[0] in args.datasets and hosts[k]["gt"]]

    # 2. the groups of UC2, for every scored ontology (review C-5)
    groups, group_refs = load_groups(args.groups)
    if groups:
        missing = [f"{d}/{o}" for d, o in keys if (d, o) not in groups]
        if missing:
            raise SystemExit(
                f"--groups: {len(missing)} scored ontologies have no group "
                f"(first: {', '.join(missing[:5])}); give the groups built "
                f"for this release (use-cases/odp-recommendation/groups/)")
    else:
        print("[WARNING] no --groups: intervals and sign tests over "
              "ontologies only, and no verdict", flush=True)

    loaded = {v: load_methods(ps) for v, ps in meths.items()}
    out_dir = Path(os.path.abspath(args.out))
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for variant, run_dir in sorted(runs.items()):
        idx = index_run(run_dir)
        meth, extra = loaded.get(variant, (None, []))
        for key in keys:
            tasks.append({"variant": variant, "key": key,
                          "entities": hosts[key]["entities"],
                          "gt": hosts[key]["gt"], "run_path": idx.get(key),
                          "methods": (meth.get(key, {}) if meth is not None
                                      else None),
                          "extra_rows": extra,
                          "reps": args.reps, "min_size": args.min_size})
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(score_ontology, tasks, chunksize=4))
    else:
        results = [score_ontology(t) for t in tasks]

    per = [r for rows, _a in results for r in rows]
    per.sort(key=lambda r: (r["variant"], r["dataset"], r["view"],
                            r["ontology_id"], row_rank(r["row"])))
    align = [a for _rows, a in results]
    summary = summarise(per, groups, args.n_boot)
    pair_rows = paired(per, groups, args.n_boot)
    _write_csv(out_dir / "per_ontology.csv", per, PER_COLS)
    _write_csv(out_dir / "summary.csv", summary, list(summary[0]))
    _write_csv(out_dir / "paired.csv", pair_rows, PAIR_COLS)
    orc = oracle_table(summary, pair_rows)
    if orc:
        _write_csv(out_dir / "oracle.csv", orc, list(orc[0]))
    _write_csv(out_dir / "alignment.csv", align, list(align[0]))
    for variant in sorted(runs):
        for view in VIEWS:
            if any(r["variant"] == variant and r["view"] == view for r in summary):
                (out_dir / f"table8_{variant}_{view}.tex").write_text(
                    latex(summary, variant, view), encoding="utf-8")

    # 3. plain against hashed (reviews C-2, C-7 item 3, extra finding 4)
    twin = None
    if {"plain", "hashed"} <= set(runs):
        _write_csv(out_dir / "plain_minus_hashed.csv",
                   plain_minus_hashed(per, groups, args.n_boot), LEAK_COLS)
        ns = namespace_twin(per)
        if ns:
            _write_csv(out_dir / "namespace_twin.csv", ns, NS_COLS)
    if {"plain", "hashed"} <= set(loaded):
        tc, diffs, unexpected = twin_check(keys, hosts, loaded["plain"][0],
                                           loaded["hashed"][0])
        _write_csv(out_dir / "twin_check.csv", tc, TWIN_COLS)
        _write_csv(out_dir / "twin_check_differences.csv", diffs,
                   TWIN_DIFF_COLS)
        twin = {"n_unexpected_differences": unexpected,
                "n_differences": len(diffs)}
        if unexpected:
            print(f"[WARNING] twin check: {unexpected} predictions of rows "
                  f"that must be identical on the plain and the hashed corpus "
                  f"differ (twin_check_differences.csv): the twin is not a "
                  f"faithful renaming there", flush=True)

    scored = {d: sorted({groups[k] for k in keys if k[0] == d})
              for d in args.datasets} if groups else {}
    meta = {
        "tool": "score_uc1.py",
        "gt": {"dir": gt_dir.name,
               "files": {f: P.sha256_file(gt_dir / f) for f in GT_FILES},
               "release": gt_meta.get("release", ""),
               "code_commit": (gt_meta.get("code") or {}).get("commit", ""),
               "consistent": not problems,
               "allow_inconsistent_gt": bool(args.allow_inconsistent_gt),
               "problems": problems},
        "n_hosts_without_gt": len(without),
        "hosts_without_gt": without[:50],
        "runs": {v: tree_digest(d) for v, d in sorted(runs.items())},
        "methods": {v: [P.file_ref(p) for p in ps]
                    for v, ps in sorted(meths.items())},
        "sensitivity_rows": {v: extra for v, (_m, extra)
                             in sorted(loaded.items())},
        "groups": group_refs or None,
        "n_groups": {d: len(g) for d, g in scored.items()},
        "raw_archive": (P.file_ref(args.raw_archive) if args.raw_archive
                        else None),
        "datasets": args.datasets,
        "reps": args.reps, "n_boot": args.n_boot, "min_size": args.min_size,
        "n_tasks": len(tasks),
        "n_missing_run_record": sum(1 for a in align
                                    if a["run_error"] == "missing_run_record"),
        "n_run_errors": sum(1 for a in align if a["run_error"] and
                            a["run_error"] != "missing_run_record"),
        "n_universe_mismatch": sum(1 for a in align
                                   if a["n_missing"] or a["n_extra"]),
        "twin_check": twin,
        "code": P.code_state(_REPO, "score_uc1.py"),
        "argv": ["score_uc1.py",
                 *_argv(sys.argv[1:] if argv is None else list(argv))],
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    (out_dir / "score_meta.json").write_text(json.dumps(meta, indent=2),
                                             encoding="utf-8")
    print(f"[OK] {len(tasks)} (variant, ontology) scored -> {out_dir.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
