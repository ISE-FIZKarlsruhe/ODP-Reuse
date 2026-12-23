"""tools/uc1_precision_recall.py: the precision and recall behind the UC1 F1.

score_uc1.py writes the matched-pair F1 (as published and penalised) and the
CEAF-e F1 of every row; extractbench/metrics.py computes a precision and a
recall on the way to each, and nothing wrote them out.  The tool scores the
raw archive again through score_uc1.score_ontology, keeps the two, and writes
nothing unless the scores it recomputes on the way are the committed ones.

Universe a..f, ground truth A = {a,b,c}, B = {d,e}.  Every expected value
below is derived by hand in the comment next to it.
"""
import csv
import io
import json
import subprocess
import sys
import tarfile
import types

import numpy as np
import pytest

import pack_uc1
import score_uc1
import uc1_precision_recall as PR
from conftest import USECASE
from extractbench import metrics as M
from extractbench import nulls
from extractbench import provenance as P
from test_score_uc1 import (G1, N1, cand, make_groups, make_gt, make_run,
                            write_methods)

TOOL = USECASE / "tools" / "uc1_precision_recall.py"

U6 = ["a", "b", "c", "d", "e", "f"]
GT = {"A": {"a", "b", "c"}, "B": {"d", "e"}}
ONE = {"A": {"a", "b", "c"}}


def pr(scores):
    """The six values the tool adds, in the order of PR.PR_METRICS:
    mp_penalised, mr_penalised, mp_legacy, mr_legacy, ceaf_p, ceaf_r."""
    return [scores[m] for m in PR.PR_METRICS]


# ------------------------------------------------- one prediction, by hand
def test_overlapping_blocks_are_matched_one_to_one():
    # Blocks P1 = {a,b}, P2 = {b,c,d}, P3 = {d,e,f}: b and d are in two.
    # Pair F1: A-P1 0.8 (P 1, R 2/3), A-P2 2/3, B-P2 0.4, B-P3 0.8 (P 2/3,
    # R 1); the matching takes A-P1 and B-P3: sum P = 5/3, sum R = 5/3.
    #   penalised  P = (5/3) / 3 blocks = 5/9, R = (5/3) / 2 instances = 5/6
    #   legacy     both sums over the 2 matched pairs: 5/6 and 5/6
    #   CEAF-e     phi is the pair F1, sum 1.6: P = 1.6/3 = 8/15, R = 1.6/2
    s = PR.score_partition(U6, [{"a", "b"}, {"b", "c", "d"}, {"d", "e", "f"}],
                           GT)
    assert pr(s) == pytest.approx([5 / 9, 5 / 6, 5 / 6, 5 / 6, 8 / 15, 0.8])
    assert s["n_pred"] == 3 and s["n_gt"] == 2
    # the F1 beside them is the mean of the pairs' F1, never the harmonic
    # mean of the two columns: 1.6/3 against 2*(5/9)*(5/6)/(5/9+5/6) = 2/3
    assert s["mf1_penalised"] == pytest.approx(1.6 / 3)


def test_one_block_for_two_instances_costs_recall():
    # {a..f} against A: P 3/6, R 1, F1 2/3; against B: P 2/6, R 1, F1 1/2.
    # A is matched, B is not: sum P = 1/2, sum R = 1.
    #   penalised  P = (1/2) / 1 block, R = 1 / 2 instances
    #   legacy     one matched pair: P 1/2, R 1
    #   CEAF-e     phi(A) = 2*3/(3+6) = 2/3: P = 2/3, R = (2/3)/2
    s = PR.score_partition(U6, [set(U6)], GT)
    assert pr(s) == pytest.approx([0.5, 0.5, 0.5, 1.0, 2 / 3, 1 / 3])


def test_singletons_cost_precision():
    # Six blocks of one entity.  A-{a}: P 1, R 1/3, F1 1/2; B-{d}: P 1,
    # R 1/2, F1 2/3.  Two pairs are matched: sum P = 2, sum R = 5/6.
    #   penalised  P = 2 / 6 blocks = 1/3, R = (5/6) / 2 = 5/12
    #   legacy     P = 2/2 = 1, R = 5/12
    #   CEAF-e     phi = 1/2 + 2/3 = 7/6: P = (7/6)/6 = 7/36, R = 7/12
    s = PR.score_partition(U6, [{e} for e in U6], GT)
    assert pr(s) == pytest.approx([1 / 3, 5 / 12, 1.0, 5 / 12, 7 / 36, 7 / 12])


def test_no_predicted_block_scores_zero_precision_and_recall():
    # 0 blocks: the precision would be 0/0.  metrics.py returns 0 for
    # precision, recall and F1 alike, and so does the tool -- for a method
    # that found nothing, and for one whose blocks hold no host entity.
    for clusters in ([], [{"zz"}], {}):
        s = PR.score_partition(U6, clusters, GT)
        assert pr(s) == [0.0] * 6 and s["n_pred"] == 0
    s = PR.LabelScorer(U6, GT).score([-1] * 6)        # abstained, all noise
    assert pr(s) == [0.0] * 6 and s["n_pred"] == 0


def test_entities_outside_the_universe_cost_no_precision():
    # "zz" is not a host entity.  As in score_partition it neither shrinks
    # the precision of {a,b,c,zz} nor forms a block of its own: one block,
    # equal to A.  P = 1/1, R = 1/2 instances; CEAF-e phi = 1.
    s = PR.score_partition(U6, [{"a", "b", "c", "zz"}, {"zz"}], GT)
    assert pr(s) == pytest.approx([1.0, 0.5, 1.0, 1.0, 1.0, 0.5])
    assert s["n_pred"] == 1


# ------------------------------------------------- the F1 stays the scorer's
def _random_case(rng):
    n = int(rng.integers(2, 30))
    ents = [f"e{i:02d}" for i in range(n)]
    gt = {}
    for j in range(int(rng.integers(1, 4))):
        size = int(rng.integers(1, n + 1))
        gt[f"P{j}"] = {ents[i] for i in rng.choice(n, size, replace=False)}
    lab = rng.integers(-1, int(rng.integers(1, n + 1)), size=n)
    return ents, gt, lab


def test_the_four_metrics_are_those_of_score_partition():
    # The tool only adds columns: on the same input the ARI and the three F1
    # are score_partition's own, bit for bit, overlapping blocks included.
    rng = np.random.default_rng(11)
    for trial in range(60):
        ents, gt, lab = _random_case(rng)
        blocks = list(nulls.clusters_from_labels(ents, lab).values())
        blocks += [set(ents[:3]), set(ents[1:5]) | {"outside"}]   # overlap
        want = M.score_partition(ents, blocks, gt)
        got = PR.score_partition(ents, blocks, gt)
        assert {k: got[k] for k in want} == want, trial
        # CEAF-e's F1 is the harmonic mean of its precision and recall
        p, r = got["ceaf_p"], got["ceaf_r"]
        assert got["ceaf_f1"] == (2 * p * r / (p + r) if p + r else 0.0)


def test_label_vectors_score_as_the_scorer_scores_them():
    # Embedding rows and random draws are label vectors (negative = no
    # block).  The four metrics are LabelScorer's own; the precision and
    # recall are those of the same blocks given as sets, in label order.
    rng = np.random.default_rng(12)
    for trial in range(60):
        ents, gt, lab = _random_case(rng)
        got = PR.LabelScorer(ents, gt).score(lab)
        want = M.LabelScorer(ents, gt).score(lab)
        assert {k: got[k] for k in want} == want, trial
        by_label = nulls.clusters_from_labels(ents, lab)
        sets = PR.score_partition(ents, [by_label[k] for k in sorted(by_label)],
                                  gt)
        assert pr(got) == pr(sets), trial


def test_a_tie_between_two_blocks_is_decided_as_the_scorer_decides_it():
    # A = {a,b,c}.  {a}: P 1, R 1/3, F1 1/2.  {b,c,d,e,f}: P 2/5, R 2/3,
    # F1 = 2*(2/5)*(2/3)/(2/5+2/3) = 1/2.  Both matchings give the F1 the
    # table reports, with different precision and recall; the scorer's
    # columns are the labels in increasing order and the solver keeps the
    # first, so the numbering of the clusters decides.  The tool reports the
    # matching the scorer used, whichever it is.
    big_first = PR.LabelScorer(U6, ONE).score([1, 0, 0, 0, 0, 0])
    assert pr(big_first)[2:4] == pytest.approx([0.4, 2 / 3])
    assert pr(big_first)[:2] == pytest.approx([0.4 / 2, 2 / 3])
    small_first = PR.LabelScorer(U6, ONE).score([0, 1, 1, 1, 1, 1])
    assert pr(small_first)[2:4] == pytest.approx([1.0, 1 / 3])
    assert big_first["mf1_legacy"] == small_first["mf1_legacy"] == 0.5


def test_label_rows_report_the_matching_the_scorer_itself_computed(
        monkeypatch):
    # What LabelScorer.score computes inside (metrics._matched_from_counts,
    # metrics._ceaf_from_counts) and never returns is exactly what the tool
    # writes.  Small universes, so ties between blocks are frequent.
    seen = {}
    matched, ceaf = M._matched_from_counts, M._ceaf_from_counts

    def spy_matched(inter, gs, ps):
        seen["matched"] = matched(inter, gs, ps)
        return seen["matched"]

    def spy_ceaf(inter, gs, ps):
        seen["ceaf"] = ceaf(inter, gs, ps)
        return seen["ceaf"]

    monkeypatch.setattr(M, "_matched_from_counts", spy_matched)
    monkeypatch.setattr(M, "_ceaf_from_counts", spy_ceaf)
    rng = np.random.default_rng(13)
    for trial in range(300):
        n = int(rng.integers(2, 9))
        ents = [f"e{i}" for i in range(n)]
        gt = {f"P{j}": {ents[i] for i in rng.choice(
                  n, int(rng.integers(1, n + 1)), replace=False)}
              for j in range(int(rng.integers(1, 4)))}
        lab = rng.permutation(rng.integers(-1, n, size=n))
        M.LabelScorer(ents, gt).score(lab)             # the scorer's own call
        mf, ce = seen["matched"], seen["ceaf"]
        want = [mf["penalised_precision"], mf["penalised_recall"],
                mf["legacy_precision"], mf["legacy_recall"],
                ce["precision"], ce["recall"]]
        assert pr(PR.LabelScorer(ents, gt).score(lab)) == want, trial


# ------------------------------------------------- the rows of the table
def _task(tmp_path, reps=5):
    """One (variant, ontology) as score_uc1.main hands it to score_ontology:
    g1 of tests/test_score_uc1.py, ground truth A = {a,b,c}."""
    run = tmp_path / "g1.json"
    run.write_text(json.dumps({
        "dataset": "github", "ontology_id": "g1", "error": "", "entities": G1,
        "embedders": {
            "owl2vec": {"error": "", "clusterers": {
                "kmeans": [cand("kmeans_k2", .9, [0, 0, 0, 1, 1, 1]),
                           cand("kmeans_k3", .1, [0, 1, 2, 0, 1, 2])],
                "hdbscan": [cand("hdbscan_mcs2", .5, [0, 0, -1, -1, -1, -1])]}},
            "rdf2vec": {"error": "", "clusterers": {
                "kmeans": [cand("kmeans_k2", .7, [0, 1, 0, 1, 0, 1]),
                           cand("kmeans_k3", .2, [0, 0, 0, 1, 1, 2])],
                "hdbscan": []}}}}), encoding="utf-8")
    return {"variant": "plain", "key": ("github", "g1"), "entities": G1,
            "gt": {"A": G1[:3]}, "run_path": str(run),
            "methods": {"connected_components": [G1[:3], G1[3:]],
                        "law_ap": [G1[:2], G1[1:4], G1[3:]],
                        "law_cfp": []},
            "extra_rows": ["law_ap:support4"], "reps": reps, "min_size": 3}


def test_rows_are_score_ontologys_rows_with_precision_and_recall(tmp_path):
    task = _task(tmp_path)
    rows = PR.score_task(task)
    want, _alignment = score_uc1.score_ontology(task)
    # every row of the scorer, in its order, with every value it has
    assert [{k: r[k] for k in w} for r, w in zip(rows, want)] == want
    assert len(rows) == len(want) and all(set(PR.PR_METRICS) <= set(r)
                                          for r in rows)
    by = {(r["view"], r["row"]): r for r in rows}
    # {a..f} against A: P 3/6, R 1; phi = 2*3/(3+6)
    assert pr(by[("all", "one_cluster")]) == pytest.approx(
        [0.5, 1.0, 0.5, 1.0, 2 / 3, 2 / 3])
    # {a,b,c} and {d,e,f}: A-{a,b,c} P 1, R 1, over 2 blocks and 1 instance
    for row in ("connected_components", "owl2vec+kmeans"):
        assert pr(by[("all", row)]) == pytest.approx(
            [0.5, 1.0, 1.0, 1.0, 0.5, 1.0]), row
    # {a,b}, {b,c,d}, {d,e,f}: A-{a,b} P 1, R 2/3 (F1 0.8 beats 2/3), over
    # 3 blocks and 1 instance; phi = 2*2/(3+2) = 0.8
    assert pr(by[("all", "law_ap")]) == pytest.approx(
        [1 / 3, 2 / 3, 1.0, 2 / 3, 0.8 / 3, 0.8])
    # HDBSCAN: {a,b} and four noise entities, which are no block
    assert pr(by[("all", "owl2vec+hdbscan")]) == pytest.approx(
        [1.0, 2 / 3, 1.0, 2 / 3, 0.8, 0.8])
    # {a,c,e}, {b,d,f}: A-{a,c,e} P 2/3, R 2/3 over 2 blocks; phi = 4/6
    assert pr(by[("all", "rdf2vec+kmeans")]) == pytest.approx(
        [1 / 3, 2 / 3, 2 / 3, 2 / 3, 1 / 3, 2 / 3])
    # ran and found nothing / gave no prediction / has no grid: no block
    for row, abstained in (("law_cfp", 0), ("asprino_cc", 1),
                           ("law_ap:support4", 1), ("rdf2vec+hdbscan", 1),
                           ("rdf2vec+hdbscan:random_k", 1)):
        r = by[("all", row)]
        assert pr(r) == [0.0] * 6 and r["n_pred"] == 0, row
        assert r["abstained"] == abstained, row
    # A has three entities: the ge3 view scores the same instance
    assert pr(by[("ge3", "law_ap")]) == pr(by[("all", "law_ap")])


def test_a_random_row_is_the_mean_of_its_draws_as_its_f1_is(tmp_path):
    # E:random_k -- uniform partitions into as many blocks as E has -- and
    # E:random_sizes -- E's labels shuffled -- are means over --reps draws
    # (score_uc1.score_ontology, with its seeds).  The precision and recall
    # of such a row are the means over the same draws.
    by = {(r["view"], r["row"]): r for r in PR.score_task(_task(tmp_path))}
    sc = PR.LabelScorer(G1, {"A": set(G1[:3])})
    draws = [sc.score(nulls.random_k_labels(6, 2, nulls.rng_for(
        "github", "g1", "owl2vec+kmeans", "random_k", r))) for r in range(5)]
    row = by[("all", "owl2vec+kmeans:random_k")]
    for m in M.METRICS + PR.PR_METRICS:
        assert row[m] == float(np.mean([d[m] for d in draws])), m
    assert len({d["mp_penalised"] for d in draws}) > 1       # they do differ
    lab = np.array([0, 0, -1, -1, -1, -1])
    draws = [sc.score(nulls.permuted_labels(lab, nulls.rng_for(
        "github", "g1", "owl2vec+hdbscan", "random_sizes", r)))
        for r in range(5)]
    row = by[("all", "owl2vec+hdbscan:random_sizes")]
    for m in M.METRICS + PR.PR_METRICS:
        assert row[m] == float(np.mean([d[m] for d in draws])), m


def test_score_uc1_is_left_as_it_was(tmp_path):
    # While a task is scored, score_uc1 sees the metrics module through the
    # tool; afterwards, and after a failure, it sees extractbench.metrics.
    task = _task(tmp_path)
    PR.score_task(task)
    assert score_uc1.M is M
    with pytest.raises(OSError):
        PR.score_task({**task, "run_path": str(tmp_path / "missing.json")})
    assert score_uc1.M is M
    rows, _alignment = score_uc1.score_ontology(task)
    assert not any(m in r for r in rows for m in PR.PR_METRICS)


# ------------------------------------------------- one line per row
def _cell(values, row="law_ap", ds="github", view="all", variant="hashed"):
    """Per-ontology rows of one row of the table, from {ontology_id:
    (blocks, precision, recall)}; the legacy columns repeat the two, the
    CEAF-e columns are half of them."""
    return [{"variant": variant, "dataset": ds, "view": view, "row": row,
             "ontology_id": o, "n_pred": k, "abstained": 0,
             "mp_penalised": p, "mr_penalised": r, "mp_legacy": p,
             "mr_legacy": r, "ceaf_p": p / 2, "ceaf_r": r / 2}
            for o, (k, p, r) in values.items()]


def test_an_ontology_without_a_block_stays_in_the_mean_with_zero():
    # o2's row predicted no block: precision 0 by the convention of
    # metrics.py, and one of the three ontologies of the mean.
    per = _cell({"o1": (2, 0.6, 0.4), "o2": (0, 0.0, 0.0), "o3": (1, 0.3, 1.0)})
    groups = {("github", "o1"): "x/one", ("github", "o2"): "x/one",
              ("github", "o3"): "x/two"}
    (s,) = PR.summarise(per, groups, 2000)
    assert (s["variant"], s["dataset"], s["view"], s["row"]) == (
        "hashed", "github", "all", "law_ap")
    assert (s["n"], s["n_groups"], s["n_no_block"]) == (3, 2, 1)
    assert s["mp_penalised"] == pytest.approx(0.3)          # (.6 + 0 + .3) / 3
    assert s["mp_penalised_with_block"] == pytest.approx(0.45)   # (.6 + .3) / 2
    assert s["mr_penalised"] == pytest.approx(1.4 / 3)
    assert (s["mp_legacy"], s["mr_legacy"]) == pytest.approx((0.3, 1.4 / 3))
    assert (s["ceaf_p"], s["ceaf_r"]) == pytest.approx((0.15, 0.7 / 3))
    assert list(s) == PR.SUMMARY_COLS


def test_group_intervals_are_resampled_as_summary_csv_resamples_them(
        monkeypatch):
    # The reference is score_uc1.summarise itself, told that its metrics are
    # the two columns: the same order of the ontologies, the same groups,
    # resample count and seed give the same interval, to the last bit.
    rng = np.random.default_rng(5)
    ids = [f"o{i:02d}" for i in range(40)]
    per = _cell({o: (int(k), float(p), float(r)) for o, k, p, r in zip(
        ids, rng.integers(0, 4, 40), rng.random(40), rng.random(40))},
        row="owl2vec+kmeans:random_k", ds="noOBO", view="ge3")
    groups = {("noOBO", o): f"family{i % 9}" for i, o in enumerate(ids)}
    (s,) = PR.summarise(list(reversed(per)), groups, 3000)
    monkeypatch.setattr(score_uc1, "M", types.SimpleNamespace(
        METRICS=("mp_penalised", "mr_penalised")))
    ref = {r["metric"]: r for r in score_uc1.summarise(per, groups, 3000)}
    for m in ("mp_penalised", "mr_penalised"):
        assert s[m] == ref[m]["mean"]
        assert (s[f"{m}_gci_lo"], s[f"{m}_gci_hi"]) == (
            ref[m]["gci_lo"], ref[m]["gci_hi"])
        assert s[f"{m}_gci_lo"] < s[m] < s[f"{m}_gci_hi"]
    assert (s["n"], s["n_groups"]) == (40, 9) == (
        ref["mp_penalised"]["n"], ref["mp_penalised"]["n_groups"])


def test_one_repository_gives_an_interval_without_width():
    # both ontologies in one group: every resample is the same pair
    per = _cell({"o1": (1, 1.0, 0.5), "o2": (1, 0.0, 0.25)})
    groups = dict.fromkeys([("github", "o1"), ("github", "o2")], "x/one")
    (s,) = PR.summarise(per, groups, 500)
    assert (s["mp_penalised_gci_lo"], s["mp_penalised_gci_hi"]) == \
        pytest.approx((0.5, 0.5))
    assert (s["mr_penalised_gci_lo"], s["mr_penalised_gci_hi"]) == \
        pytest.approx((0.375, 0.375))


def test_lines_come_in_the_order_of_summary_csv():
    one = {"o1": (1, 0.5, 0.5)}
    per = (_cell(one, row="owl2vec+kmeans:random_k")
           + _cell(one, row="law_ap:support4") + _cell(one, row="law_ap")
           + _cell({"o1": (0, 0.0, 0.0)}, row="law_cfp")
           + _cell(one, row="one_cluster", variant="plain")
           + _cell(one, row="one_cluster", ds="noOBO")
           + _cell(one, row="one_cluster", view="ge3")
           + _cell(one, row="one_cluster"))
    groups = {("github", "o1"): "x/one", ("noOBO", "o1"): "family"}
    out = PR.summarise(per, groups, 200)
    assert [(s["variant"], s["dataset"], s["view"], s["row"]) for s in out] == [
        ("hashed", "github", "all", "one_cluster"),
        ("hashed", "github", "all", "law_ap"),
        ("hashed", "github", "all", "law_ap:support4"),
        ("hashed", "github", "all", "law_cfp"),
        ("hashed", "github", "all", "owl2vec+kmeans:random_k"),
        ("hashed", "github", "ge3", "one_cluster"),
        ("hashed", "noOBO", "all", "one_cluster"),
        ("plain", "github", "all", "one_cluster")]
    # no ontology with a block: no mean over the ontologies with one
    cfp = out[3]
    assert cfp["n_no_block"] == 1 and cfp["mp_penalised"] == 0.0
    assert cfp["mp_penalised_with_block"] == ""


# ------------------------------------------------- the check
def _committed(tmp_path, rows):
    """per_ontology.csv as score_uc1.py writes it."""
    path = tmp_path / "per_ontology.csv"
    score_uc1._write_csv(path, rows, score_uc1.PER_COLS)
    return path


def test_the_check_passes_on_the_scores_score_uc1_wrote(tmp_path):
    task = _task(tmp_path)
    committed, _alignment = score_uc1.score_ontology(task)
    c = PR.check_scores(PR.score_task(task), _committed(tmp_path, committed))
    assert c["passed"] is True and c["max_abs_diff"] == 0.0
    assert c["n_rows"] == len(committed) and c["n_values"] == 4 * len(committed)
    assert c["columns"] == list(M.METRICS)
    assert (c["n_rows_only_in_file"], c["n_rows_only_recomputed"],
            c["n_other_differences"]) == (0, 0, 0)
    assert any(r["row"].endswith(":oracle") for r in committed)   # all rows


@pytest.mark.parametrize("change", ["value", "blocks", "row_missing",
                                    "row_added"])
def test_the_check_fails_on_any_difference(tmp_path, change):
    task = _task(tmp_path)
    rows = PR.score_task(task)
    committed, _alignment = score_uc1.score_ontology(task)
    law_ap = next(r for r in committed if r["row"] == "law_ap")
    if change == "value":             # the smallest change a float can have
        law_ap["mf1_penalised"] = float(np.nextafter(law_ap["mf1_penalised"],
                                                     1.0))
    elif change == "blocks":
        law_ap["n_pred"] = 4
    elif change == "row_missing":
        committed = committed[:-1]
    else:
        rows = rows[:-1]
    c = PR.check_scores(rows, _committed(tmp_path, committed))
    assert c["passed"] is False
    assert (0 < c["max_abs_diff"] < 1e-15) == (change == "value")
    assert c["n_other_differences"] == (change == "blocks")
    assert c["n_rows_only_recomputed"] == (change == "row_missing")
    assert c["n_rows_only_in_file"] == (change == "row_added")
    assert c["differences"]


# ------------------------------------------------- the archive
def _tar(path, members):
    """A tar.gz from (name, bytes, type); pack_meta.json names one run."""
    meta = {"archive_root": "raw", "inputs": [
        {"kind": "run", "variant": "plain", "name": "run"}]}
    members = [("raw/pack_meta.json", json.dumps(meta).encode(), None),
               *members]
    with tarfile.open(path, "w:gz") as tf:
        for name, data, kind in members:
            ti = tarfile.TarInfo(name)
            if kind is None:
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
            else:
                ti.type, ti.linkname = kind, "pack_meta.json"
                tf.addfile(ti)
    return path


def test_unpack_writes_what_the_scorer_reads_and_nothing_else(tmp_path):
    rec = json.dumps({"dataset": "github", "ontology_id": "g1"}).encode()
    archive = _tar(tmp_path / "a.tar.gz", [
        ("raw/SHA256SUMS", b"not read\n", None),
        ("raw/run/onto/github/0001.json", rec, None),
        ("raw/run/run_meta.json", b"{}", None),
        ("raw/other/predictions.jsonl", b"{}\n", None)])
    runs, methods = PR.unpack(archive, tmp_path / "x")
    assert runs == {"plain": tmp_path / "x" / "raw" / "run"} and methods == {}
    files = sorted(p.relative_to(tmp_path / "x").as_posix()
                   for p in (tmp_path / "x").rglob("*") if p.is_file())
    assert files == ["raw/run/onto/github/0001.json"]
    assert (tmp_path / "x" / "raw/run/onto/github/0001.json").read_bytes() == rec
    assert score_uc1.index_run(runs["plain"]) == {
        ("github", "g1"): str(tmp_path / "x" / "raw" / "run" / "onto"
                              / "github" / "0001.json")}


@pytest.mark.parametrize("name,kind", [
    ("raw/run/onto/../../../escaped.json", None),
    ("/raw/run/onto/github/0001.json", None),
    ("raw/run/onto/github/link.json", tarfile.SYMTYPE),
    ("raw/run/onto/github/hard.json", tarfile.LNKTYPE)])
def test_unpack_refuses_links_and_names_that_leave_the_folder(
        tmp_path, name, kind):
    archive = _tar(tmp_path / "a.tar.gz", [(name, b"{}", kind)])
    with pytest.raises(SystemExit):
        PR.unpack(archive, tmp_path / "x" / "y")
    assert not [p for p in tmp_path.rglob("*")
                if p.is_file() and p != archive]


def test_unpack_needs_the_pack_meta_of_pack_uc1(tmp_path):
    archive = tmp_path / "a.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        ti = tarfile.TarInfo("raw/run/onto/github/0001.json")
        ti.size = 2
        tf.addfile(ti, io.BytesIO(b"{}"))
    with pytest.raises(SystemExit, match="pack_meta.json"):
        PR.unpack(archive, tmp_path / "x")


# ------------------------------------------------- end to end
PREDICTIONS = [("github", "g1", "connected_components", [G1[:3], G1[3:]]),
               ("github", "g1", "law_ap", [G1[:2], G1[1:4], G1[3:]]),
               ("github", "g1", "law_cfp", []),
               ("noOBO", "n1", "law_ap", [N1[:2]])]
SUPPORT4 = [("github", "g1", "law_ap:support4", [G1[:3]])]
FILES = ("precision_recall.csv", "precision_recall_meta.json")
PER_ONTOLOGY = "precision_recall_per_ontology.csv"


def _csv(path):
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _cells(rows):
    return {(r["variant"], r["dataset"], r["view"], r["row"]): r for r in rows}


@pytest.fixture
def release(tmp_path):
    """A scored release in small (the ontologies of tests/test_score_uc1.py):
    ground truth, groups, the raw archive of both corpora as pack_uc1.py
    packs it, and the score tables score_uc1.py wrote from the same files."""
    gt, groups = make_gt(tmp_path), make_groups(tmp_path)
    runs, preds = [], []
    for v in ("plain", "hashed"):
        runs += ["--run", f"{v}={make_run(tmp_path, f'uc1-{v}', v == 'hashed')}"]
        preds.append((v, write_methods(
            tmp_path / f"uc1-methods-{v}" / "predictions.jsonl", PREDICTIONS,
            hashed=(v == "hashed"))))
    preds.append(("hashed", write_methods(
        tmp_path / "uc1-methods-hashed-support4" / "predictions.jsonl",
        SUPPORT4, hashed=True)))
    pack = [*runs, *[a for v, p in preds
                     for a in ("--methods", f"{v}={p.parent}")]]
    archive = tmp_path / "uc1-test-raw.tar.gz"
    assert pack_uc1.main(["--out", str(archive), *pack]) == 0
    scores = tmp_path / "stats" / "uc1-test"
    assert score_uc1.main([
        "--gt", str(gt), "--groups", str(groups), *runs,
        *[a for v, p in preds for a in ("--methods", f"{v}={p}")],
        "--raw-archive", str(archive), "--out", str(scores),
        "--reps", "5", "--n-boot", "2000"]) == 0
    return types.SimpleNamespace(tmp=tmp_path, gt=gt, groups=groups,
                                 archive=archive, scores=scores, pack=pack)


def _argv(rel, out, *extra):
    return ["--raw", str(rel.archive), "--gt", str(rel.gt),
            "--groups", str(rel.groups), "--scores", str(rel.scores),
            "--out", str(rel.tmp / out), "--tmp", str(rel.tmp / "unpacked"),
            *extra]


def test_one_line_for_every_row_of_summary_csv(release):
    assert PR.main(_argv(release, "out")) == 0
    out = release.tmp / "out"
    lines = _csv(out / "precision_recall.csv")
    assert list(lines[0]) == PR.SUMMARY_COLS
    by = _cells(lines)
    summary = _cells(_csv(release.scores / "summary.csv"))
    assert any(k[3].endswith(":oracle") for k in summary)
    # the rows of summary.csv, in its order, over as many ontologies; the
    # oracle and grid-null rows aside
    kept = [k for k in summary if not k[3].endswith((":oracle", ":grid_null"))]
    assert list(by) == kept
    assert all(by[k]["n"] == summary[k]["n"] for k in kept)
    for v in ("plain", "hashed"):
        s = by[(v, "github", "all", "law_ap")]
        # g1: {a,b}, {b,c,d}, {d,e,f} against A = {a,b,c}: P = 1/3 blocks,
        # R = 2/3; g2 has no prediction: 0 and 0.  Means over the two.
        assert (s["n"], s["n_groups"], s["n_no_block"]) == ("2", "2", "1")
        assert float(s["mp_penalised"]) == pytest.approx(1 / 6)
        assert float(s["mr_penalised"]) == pytest.approx(1 / 3)
        assert float(s["mp_penalised_with_block"]) == pytest.approx(1 / 3)
        assert float(s["mp_legacy"]) == pytest.approx(1 / 2)
        assert float(s["mr_legacy"]) == pytest.approx(1 / 3)
        assert float(s["ceaf_p"]) == pytest.approx(0.8 / 3 / 2)
        assert float(s["ceaf_r"]) == pytest.approx(0.8 / 2)
        # two repositories with one ontology each, 1/3 and 0: a resample is
        # twice the first (1/4 of the draws), twice the second or one of each
        assert (float(s["mp_penalised_gci_lo"]),
                float(s["mp_penalised_gci_hi"])) == pytest.approx((0, 1 / 3))
        assert (float(s["mr_penalised_gci_lo"]),
                float(s["mr_penalised_gci_hi"])) == pytest.approx((0, 2 / 3))
        # g1 ran and found nothing, g2 gave no prediction: no block at all
        c = by[(v, "github", "all", "law_cfp")]
        assert (c["n_no_block"], c["mp_penalised"],
                c["mp_penalised_with_block"]) == ("2", "0.0", "")
        # the three-entity view scores g1's instance as the full view does
        assert by[(v, "github", "ge3", "law_ap")]["mp_penalised"] == \
            s["mp_penalised"]
    # the support-4 row was mined on the hashed corpus only
    assert ("hashed", "github", "all", "law_ap:support4") in by
    assert ("plain", "github", "all", "law_ap:support4") not in by
    assert not (out / PER_ONTOLOGY).exists()


def test_meta_names_the_inputs_and_the_check_and_no_path(release):
    assert PR.main(_argv(release, "out")) == 0
    out = release.tmp / "out"
    text = (out / "precision_recall_meta.json").read_text(encoding="utf-8")
    meta = json.loads(text)
    assert meta["tool"] == "uc1_precision_recall.py"
    assert meta["raw_archive"] == P.file_ref(release.archive)
    assert meta["gt"]["files"]["gt_instances.jsonl"] == P.sha256_file(
        release.gt / "gt_instances.jsonl")
    assert meta["groups"] == [P.file_ref(release.groups)]
    assert P.absolute_paths_in(meta) == []
    assert str(release.tmp) not in text and release.tmp.as_posix() not in text
    # the parameters of the scored run (score_meta.json), not defaults
    assert (meta["reps"], meta["n_boot"], meta["min_size"]) == (5, 2000, 3)
    assert meta["datasets"] == ["github", "noOBO"]
    per = _csv(release.scores / "per_ontology.csv")
    c = meta["check"]
    assert c["passed"] is True and c["max_abs_diff"] == 0.0
    assert (c["file"], c["n_rows"]) == ("per_ontology.csv", len(per))
    assert c["n_values"] == 4 * len(per) and "differences" not in c
    kept = [r for r in per if not r["row"].endswith((":oracle", ":grid_null"))]
    lines = _csv(out / "precision_recall.csv")
    assert meta["rows"]["left_out"] == [":oracle", ":grid_null"]
    assert meta["rows"]["n_lines"] == len(lines)
    assert meta["rows"]["n_left_out"] == len(_cells(_csv(
        release.scores / "summary.csv"))) - len(lines)
    assert meta["outputs"]["precision_recall.csv"] == {
        "n_rows": len(lines),
        "sha256": P.sha256_file(out / "precision_recall.csv")}
    assert meta["outputs"][PER_ONTOLOGY]["n_rows"] == len(kept)
    assert meta["intervals"]["columns"] == ["mp_penalised", "mr_penalised"]
    assert "stable_seed" in meta["intervals"]["seed"]
    for f in FILES:                       # LF on every platform, as committed
        assert b"\r" not in (out / f).read_bytes(), f


def test_the_per_ontology_values_are_written_on_request(release):
    assert PR.main(_argv(release, "a")) == 0
    assert PR.main(_argv(release, "b", "--per-ontology")) == 0
    a, b = release.tmp / "a", release.tmp / "b"
    # the same lines and the same meta: the meta names the per-ontology
    # table by its digest whether or not the file is written
    for f in FILES:
        assert (a / f).read_bytes() == (b / f).read_bytes(), f
    meta = json.loads((b / "precision_recall_meta.json").read_text("utf-8"))
    assert meta["outputs"][PER_ONTOLOGY]["sha256"] == P.sha256_file(
        b / PER_ONTOLOGY)
    rows = _csv(b / PER_ONTOLOGY)
    assert list(rows[0]) == PR.PER_COLS
    per = [r for r in _csv(release.scores / "per_ontology.csv")
           if not r["row"].endswith((":oracle", ":grid_null"))]
    key = [tuple(r[c] for c in PR.KEY_COLS) for r in rows]
    assert key == [tuple(r[c] for c in PR.KEY_COLS) for r in per]
    assert [(r["n_pred"], r["n_gt"]) for r in rows] == [
        (r["n_pred"], r["n_gt"]) for r in per]
    r = next(r for r in rows if (r["variant"], r["ontology_id"], r["view"],
                                 r["row"]) == ("hashed", "g1", "all", "law_ap"))
    assert float(r["mp_penalised"]) == pytest.approx(1 / 3)
    assert float(r["mr_penalised"]) == pytest.approx(2 / 3)
    # the lines are the means of these values
    mean = np.mean([float(r["mr_legacy"]) for r in rows
                    if (r["variant"], r["dataset"], r["view"], r["row"]) ==
                    ("plain", "github", "all", "singletons")])
    line = _cells(_csv(b / "precision_recall.csv"))[
        ("plain", "github", "all", "singletons")]
    assert float(line["mr_legacy"]) == float(mean)


def test_nothing_of_the_archive_stays_on_disk(release):
    assert PR.main(_argv(release, "out")) == 0
    assert list((release.tmp / "unpacked").iterdir()) == []


def test_two_runs_give_the_same_bytes_with_any_number_of_workers(release):
    assert PR.main(_argv(release, "a", "--per-ontology")) == 0
    r = subprocess.run([sys.executable, str(TOOL),
                        *_argv(release, "b", "--per-ontology", "--workers",
                               "2")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    for f in (*FILES, PER_ONTOLOGY):
        assert (release.tmp / "a" / f).read_bytes() == \
            (release.tmp / "b" / f).read_bytes(), f


@pytest.mark.parametrize("change", ["score", "row"])
def test_scores_the_archive_does_not_reproduce_stop_the_tool(
        release, capsys, change):
    if change == "score":             # one value of one ontology, by 1e-9
        path = release.scores / "per_ontology.csv"
        rows = _csv(path)
        r = next(r for r in rows if r["row"] == "law_ap")
        r["mf1_penalised"] = repr(float(r["mf1_penalised"]) + 1e-9)
    else:                             # summary.csv has a row no output has
        path = release.scores / "summary.csv"
        rows = _csv(path)
        rows.append({**rows[0], "row": "law_ap:support9"})
    score_uc1._write_csv(path, rows, list(rows[0]))
    assert PR.main(_argv(release, "out")) == 1
    said = capsys.readouterr().out
    assert "[FAILED]" in said and path.name in said
    assert not (release.tmp / "out").exists()
    assert list((release.tmp / "unpacked").iterdir()) == []


@pytest.mark.parametrize("other", ["archive", "gt", "groups"])
def test_inputs_other_than_the_scored_ones_are_refused(release, capsys,
                                                       other):
    argv = _argv(release, "out")
    if other == "archive":            # the same outputs, packed another day
        again = release.tmp / "again" / release.archive.name
        assert pack_uc1.main(["--out", str(again), *release.pack,
                              "--mtime", "86400"]) == 0
        argv[1] = str(again)
    elif other == "gt":
        with (release.gt / "gt_hosts.jsonl").open("a", encoding="utf-8",
                                                 newline="\n") as fh:
            fh.write("\n")
    else:
        make_groups(release.tmp, one_repo=True)
    assert PR.main(argv) == 1
    said = capsys.readouterr().out
    assert "[REFUSED]" in said and "score_meta.json" in said
    assert not (release.tmp / "out").exists()
    assert not (release.tmp / "unpacked").exists()


# ------------------------------------------------- review of 22 December 2026
@pytest.mark.parametrize("name", ["../../outside", "..", "a/b", "a\\b", "c:x", ""])
def test_unpack_refuses_a_run_folder_name_that_leaves_the_folder(tmp_path, name):
    # pack_meta.json names the run folders; a name with a path in it would put
    # the folder the scorer reads outside the unpack folder
    meta = {"archive_root": "raw",
            "inputs": [{"kind": "run", "variant": "plain", "name": name}]}
    archive = tmp_path / "a.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        data = json.dumps(meta).encode()
        ti = tarfile.TarInfo("raw/pack_meta.json")
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
    with pytest.raises(SystemExit, match="pack_meta.json"):
        PR.unpack(archive, tmp_path / "x")
    assert not (tmp_path / "outside").exists()


def test_meta_records_the_code_state_as_score_uc1_does(release):
    assert PR.main(_argv(release, "code")) == 0
    meta = json.loads((release.tmp / "code" / "precision_recall_meta.json")
                      .read_text(encoding="utf-8"))
    code = meta["code"]
    assert len(code["commit"]) == 40 and isinstance(code["dirty"], bool)
    assert code["code_sha256"]["n_files"] > 0
    assert len(code["code_sha256"]["sha256"]) == 64
    assert P.absolute_paths_in(code) == []
