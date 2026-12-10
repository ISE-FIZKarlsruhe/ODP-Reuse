"""Partition and matching metrics for UC1 (review item M9).

Every expected value below is derived by hand in the comment next to it.
"""
import pytest

from extractbench import metrics as M
from extractbench.evaluate import match_and_score

U6 = ["a", "b", "c", "d", "e", "f"]


# ---------------------------------------------------------------- ARI, block
def test_ari_non_pattern_entities_form_one_block():
    # GT partition: {a,b,c} = A, {d,e,f} = "no pattern".  A prediction that
    # puts d,e,f together reproduces it exactly -> ARI 1.  If "no pattern"
    # entities were treated as singletons the two partitions would differ.
    gt = {"A": {"a", "b", "c"}}
    pred = {0: {"a", "b", "c"}, 1: {"d", "e", "f"}}
    assert M.ari_block(U6, pred, gt) == pytest.approx(1.0)


def test_ari_unclustered_entities_form_the_predicted_none_block():
    # HDBSCAN noise / uncovered entities are the method's "no pattern" answer:
    # d,e,f unclustered -> one predicted block -> identical partition -> 1.
    gt = {"A": {"a", "b", "c"}}
    assert M.ari_block(U6, {0: {"a", "b", "c"}}, gt) == pytest.approx(1.0)


def test_ari_degenerate_partitions_score_zero():
    gt = {"A": {"a", "b", "c"}, "B": {"d", "e"}}
    one = {0: set(U6)}
    single = {i: {e} for i, e in enumerate(U6)}
    assert M.ari_block(U6, one, gt) == pytest.approx(0.0)
    assert M.ari_block(U6, single, gt) == pytest.approx(0.0)


def test_ari_entity_in_two_instances_gets_its_own_label():
    # a,b only in A; c in A and B; d,e only in B; f,g in none.  The predicted
    # partition {a,b} {c} {d,e} {f,g} is then exactly the GT partition.  If c
    # were assigned to A alone, GT would be {a,b,c} {d,e} {f,g} and ARI < 1.
    u = ["a", "b", "c", "d", "e", "f", "g"]
    gt = {"A": {"a", "b", "c"}, "B": {"c", "d", "e"}}
    pred = [{"a", "b"}, {"c"}, {"d", "e"}]
    assert M.ari_block(u, pred, gt) == pytest.approx(1.0)


def test_ari_entity_in_two_predicted_clusters_gets_its_own_label():
    # Overlapping predictions (Lawrynowicz) are read the same way as
    # overlapping GT: c in clusters 0 and 1 gets the label "0|1".
    u = ["a", "b", "c", "d", "e", "f", "g"]
    gt = {"A": {"a", "b"}, "B": {"c"}, "C": {"d", "e"}}
    pred = [{"a", "b", "c"}, {"c", "d", "e"}]
    assert M.ari_block(u, pred, gt) == pytest.approx(1.0)


def test_ari_ignores_predicted_entities_outside_the_universe():
    gt = {"A": {"a", "b", "c"}}
    pred = {0: {"a", "b", "c", "zz"}, 1: {"d", "e", "f"}}
    assert M.ari_block(U6, pred, gt) == pytest.approx(1.0)


# ---------------------------------------------------------------- CEAF-e
def test_ceaf_e_hand_computed():
    # phi(A,{a,b}) = 2*2/(4+2) = 2/3 ; phi(A,{c,d,e}) = 2*2/(4+3) = 4/7.
    # best match A<->{a,b}: sum phi = 2/3.  P = (2/3)/2 = 1/3, R = (2/3)/1,
    # F = 2*(1/3)*(2/3)/(1/3+2/3) = 4/9.
    gt = {"A": {"a", "b", "c", "d"}}
    pred = {0: {"a", "b"}, 1: {"c", "d", "e"}}
    s = M.ceaf_e(pred, gt)
    assert s["precision"] == pytest.approx(1 / 3)
    assert s["recall"] == pytest.approx(2 / 3)
    assert s["f1"] == pytest.approx(4 / 9)


def test_ceaf_e_penalises_over_segmentation():
    # singletons over 6 entities, GT {a,b}: best phi = 2*1/(2+1) = 2/3,
    # P = (2/3)/6 = 1/9, R = 2/3, F = 2*(1/9)*(2/3)/(1/9+2/3) = 4/21.
    gt = {"A": {"a", "b"}}
    pred = {i: {e} for i, e in enumerate(U6)}
    assert M.ceaf_e(pred, gt)["f1"] == pytest.approx(4 / 21)


def test_ceaf_e_empty_prediction_is_zero():
    assert M.ceaf_e({}, {"A": {"a"}})["f1"] == 0.0


# ---------------------------------------------------------------- matched F1
GT2 = {"A": {"a", "b", "c", "d"}, "B": {"e", "f"}}
PRED4 = {0: {"a", "b"}, 1: {"c", "d", "e"}, 2: {"f"}, 3: {"g"}}
# F1 matrix: A0 = 2/3 (P1, R.5), A1 = 4/7, B1 = 0.4, B2 = 2/3 (P1, R.5).
# Hungarian (max F1): A<->0, B<->2, sum F1 = 4/3.


def test_matched_f1_legacy_hand_computed_and_equal_to_published_metric():
    s = M.matched_f1(PRED4, GT2)
    assert s["legacy_precision"] == pytest.approx(1.0)
    assert s["legacy_recall"] == pytest.approx(0.5)
    assert s["legacy_f1"] == pytest.approx(2 / 3)
    old = match_and_score(PRED4, GT2)
    assert s["legacy_f1"] == pytest.approx(old["f1"])
    assert s["legacy_precision"] == pytest.approx(old["precision"])
    assert s["legacy_recall"] == pytest.approx(old["recall"])


def test_matched_f1_penalised_counts_unmatched_clusters_and_instances():
    # 4 clusters, 2 instances, 2 matched pairs: unmatched clusters 1 and 3
    # count F1 0.  F1_pen = (4/3)/max(2,4) = 1/3; P_pen = (1+1)/4; R_pen =
    # (.5+.5)/2.
    s = M.matched_f1(PRED4, GT2)
    assert s["penalised_f1"] == pytest.approx(1 / 3)
    assert s["penalised_precision"] == pytest.approx(0.5)
    assert s["penalised_recall"] == pytest.approx(0.5)


def test_matched_f1_penalised_counts_unmatched_instances():
    # one cluster {a..f} vs two instances: A<->cluster F1 = 2*(4/6*1)/(4/6+1)
    # = 0.8; B unmatched -> F1_pen = 0.8/2 = 0.4, legacy stays 0.8.
    s = M.matched_f1({0: set(U6)}, GT2)
    assert s["legacy_f1"] == pytest.approx(0.8)
    assert s["penalised_f1"] == pytest.approx(0.4)


# ---------------------------------------------------------------- views
def test_filter_gt_keeps_instances_of_at_least_min_size():
    gt = {"A": {"a", "b", "c"}, "B": {"d", "e"}}
    assert M.filter_gt(gt, 3) == {"A": {"a", "b", "c"}}
    assert M.filter_gt(gt, 1) == gt


# ---------------------------------------------------------------- one call
def test_score_partition_returns_every_reported_metric():
    gt = {"A": {"a", "b", "c"}}
    s = M.score_partition(U6, {0: {"a", "b", "c"}, 1: {"d", "e", "f"}}, gt)
    assert s["ari"] == pytest.approx(1.0)
    assert s["ceaf_f1"] == pytest.approx(2 / 3)    # phi=1, P=1/2, R=1
    assert s["mf1_legacy"] == pytest.approx(1.0)
    assert s["mf1_penalised"] == pytest.approx(0.5)  # 1 / max(1, 2)
    assert s["n_pred"] == 2 and s["n_gt"] == 1


def test_score_partition_restricts_clusters_to_the_universe():
    # "zz" is not a host entity: it must neither shrink precision nor form a
    # cluster of its own, so the scores equal the exact-partition scores.
    gt = {"A": {"a", "b", "c"}}
    s = M.score_partition(U6, {0: {"a", "b", "c", "zz"}, 1: {"d", "e", "f"},
                               2: {"zz"}}, gt)
    assert s["ceaf_f1"] == pytest.approx(2 / 3)
    assert s["mf1_legacy"] == pytest.approx(1.0)
    assert s["n_pred"] == 2


def test_label_scorer_agrees_with_the_set_scorer():
    # The fast path the scorer uses for label vectors (embedding grids and the
    # random nulls) must give exactly the reference values, noise and
    # overlapping ground truth included.
    import numpy as np
    rng = np.random.default_rng(7)
    for trial in range(60):
        n = int(rng.integers(2, 40))
        ents = [f"e{i:02d}" for i in range(n)]
        gt = {}
        for j in range(int(rng.integers(1, 4))):
            size = int(rng.integers(1, n + 1))
            gt[f"P{j}"] = {ents[i] for i in rng.choice(n, size, replace=False)}
        k = int(rng.integers(1, n + 1))
        lab = rng.integers(-1, k, size=n)
        clusters = {}
        for e, l in zip(ents, lab):
            if l >= 0:
                clusters.setdefault(int(l), set()).add(e)
        want = M.score_partition(ents, clusters, gt)
        got = M.LabelScorer(ents, gt).score(lab)
        for key in M.METRICS + ("n_pred", "n_gt"):
            assert got[key] == pytest.approx(want[key], abs=1e-12), (trial, key)


def test_score_partition_of_an_abstaining_method_is_zero():
    s = M.score_partition(U6, {}, {"A": {"a", "b", "c"}})
    assert s["ari"] == pytest.approx(0.0)
    assert s["ceaf_f1"] == 0.0 and s["mf1_legacy"] == 0.0
    assert s["mf1_penalised"] == 0.0 and s["n_pred"] == 0


def test_ari_codes_is_bit_identical_to_sklearn():
    # The scorer evaluates ~1,000 label vectors per ontology; sklearn's
    # adjusted_rand_score spends most of that time validating its input.
    # ari_codes must return exactly (==, not approx) what sklearn returns,
    # including its special cases: one element, identical partitions, one
    # cluster against one cluster, singletons against singletons.
    import numpy as np
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(7)
    cases = [([0], [0]), ([0, 0], [0, 0]), ([0, 1], [0, 1]), ([0, 1], [0, 0]),
             ([0, 0, 0], [0, 1, 2]), ([0, 1, 2, 3], [3, 2, 1, 0]),
             ([0, 0, 1, 1], [1, 1, 0, 0]), ([0, 0, 1, 2], [0, 1, 1, 2])]
    for _ in range(300):
        n = int(rng.integers(1, 60))
        a = rng.integers(0, int(rng.integers(1, n + 1)), n)
        b = rng.integers(0, int(rng.integers(1, n + 1)), n)
        cases.append((a.tolist(), b.tolist()))
    # many clusters on both sides: the sparse branch (no dense table)
    big = np.arange(3000)
    cases += [(big.tolist(), rng.integers(0, 2900, 3000).tolist()),
              (big.tolist(), big[::-1].tolist())]
    for a, b in cases:
        want = float(adjusted_rand_score(a, b))
        got = M.ari_codes(np.asarray(a), np.asarray(b))
        assert got == want, (a, b, got, want)
