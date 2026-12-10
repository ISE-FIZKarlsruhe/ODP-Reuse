"""Cluster bootstrap, group-level sign test, Holm correction, both-tests rule."""
from __future__ import annotations

import pytest

from recobench.stats import (bootstrap_ci, cluster_bootstrap_ci, group_sign_test,
                             holm, paired_delta_clustered, sign_test_p)


def _per(rows):
    """rows: (ontology, group, map) -> per-ontology dicts as evaluate_folds writes them."""
    return [{"ontology": o, "group": g, "map": v} for o, g, v in rows]


def test_sign_test_p_exact_values():
    assert sign_test_p(5, 0) == pytest.approx(2 / 32)
    assert sign_test_p(0, 0) == 1.0
    # 12 wins, 2 losses: 2 * (C(14,0)+C(14,1)+C(14,2)) / 2^14
    assert sign_test_p(12, 2) == pytest.approx(2 * (1 + 14 + 91) / 16384)


def test_cluster_ci_is_wider_than_ontology_ci_when_groups_are_homogeneous():
    per = _per([(f"a{i}", "g1", 1.0) for i in range(10)]
               + [(f"b{i}", "g2", 0.0) for i in range(10)])
    onto = bootstrap_ci(per, "map")
    clus = cluster_bootstrap_ci(per, "map")
    assert onto["lo"] > 0.2 and onto["hi"] < 0.8
    # with two groups a resample is {g1,g1}, {g1,g2} or {g2,g2}
    assert clus["lo"] == 0.0 and clus["hi"] == 1.0
    assert clus["mean"] == 0.5 and clus["n"] == 20 and clus["n_groups"] == 2


def test_cluster_ci_uses_the_ontology_level_mean_and_is_seeded():
    per = _per([("a", "g1", 1.0), ("b", "g1", 1.0), ("c", "g1", 1.0), ("d", "g2", 0.0)])
    one = cluster_bootstrap_ci(per, "map", seed=3)
    two = cluster_bootstrap_ci(per, "map", seed=3)
    assert one == two
    assert one["mean"] == 0.75            # ontologies count once, not groups


def test_missing_group_makes_the_ontology_its_own_group():
    per = [{"ontology": "a", "map": 1.0}, {"ontology": "b", "map": 0.0},
           {"ontology": "c", "group": "", "map": 0.5}]
    assert cluster_bootstrap_ci(per, "map")["n_groups"] == 3


def test_group_sign_test_counts_groups_not_ontologies():
    # one big repository where A wins on 12 ontologies, two small ones where B wins
    a = _per([(f"x{i}", "big", 1.0) for i in range(12)]
             + [("y", "s1", 0.0), ("z", "s2", 0.0)])
    b = _per([(f"x{i}", "big", 0.0) for i in range(12)]
             + [("y", "s1", 1.0), ("z", "s2", 1.0)])
    g = group_sign_test(a, b, "map")
    assert (g["wins"], g["losses"], g["ties"]) == (1, 2, 0)
    assert g["p"] == 1.0
    d = paired_delta_clustered(a, b, "map")
    assert d["p_sign_ontologies"] == pytest.approx(2 * (1 + 14 + 91) / 16384, abs=1e-4)
    assert d["p_sign_groups"] == 1.0
    assert d["n"] == 14 and d["n_groups"] == 3


def _wins_losses(w, l):
    """Two recommenders on w + l one-ontology groups: A wins w, loses l."""
    a = _per([(f"o{i}", f"g{i}", 1.0 if i < w else 0.0) for i in range(w + l)])
    b = _per([(f"o{i}", f"g{i}", 0.0 if i < w else 1.0) for i in range(w + l)])
    return a, b


def test_sign_test_p_values_are_exact_not_rounded():
    # Holm multiplies them, so a rounded p can flip a verdict: 42 wins and 20
    # losses give p = 0.0071487; times 7 that is 0.05004, but the rounded 0.0071
    # times 7 is 0.0497
    a, b = _wins_losses(42, 20)
    assert group_sign_test(a, b, "map")["p"] == sign_test_p(42, 20)
    d = paired_delta_clustered(a, b, "map", n_boot=200)
    assert d["p_sign_groups"] == sign_test_p(42, 20)
    assert d["p_sign_ontologies"] == sign_test_p(42, 20)
    assert 7 * d["p_sign_groups"] > 0.05 > 7 * round(d["p_sign_groups"], 4)


def test_group_with_zero_mean_delta_is_a_tie():
    a = _per([("a", "g1", 1.0), ("b", "g1", 0.0), ("c", "g2", 1.0)])
    b = _per([("a", "g1", 0.0), ("b", "g1", 1.0), ("c", "g2", 0.0)])
    g = group_sign_test(a, b, "map")
    assert (g["wins"], g["losses"], g["ties"]) == (1, 0, 1)


def test_holm_step_down():
    adj = holm([0.01, 0.04, 0.03, 0.005])
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm({"x": 0.5, "y": 0.01}) == pytest.approx({"x": 0.5, "y": 0.02})
    assert holm([0.6, 0.7]) == pytest.approx([1.0, 1.0])
    assert holm([]) == []


def test_both_tests_rule_needs_ci_and_group_sign_test():
    # four repositories, A better in all of them: the cluster CI excludes 0,
    # but 4-0 groups gives an exact two-sided sign-test p of 0.125
    rows_a, rows_b = [], []
    for gi, gain in enumerate([0.2, 0.3, 0.4, 0.5]):
        for j in range(3):
            rows_a.append((f"o{gi}{j}", f"g{gi}", 0.5 + gain))
            rows_b.append((f"o{gi}{j}", f"g{gi}", 0.5))
    d = paired_delta_clustered(_per(rows_a), _per(rows_b), "map")
    assert d["ci_lo"] > 0
    assert d["p_sign_groups"] == pytest.approx(0.125)
    assert d["both_tests"] is False
    # with ten repositories the same pattern passes both tests
    rows_a, rows_b = [], []
    for gi in range(10):
        rows_a.append((f"o{gi}", f"g{gi}", 0.9))
        rows_b.append((f"o{gi}", f"g{gi}", 0.5))
    d = paired_delta_clustered(_per(rows_a), _per(rows_b), "map")
    assert d["ci_lo"] > 0 and d["p_sign_groups"] < 0.05
    assert d["both_tests"] is True


def test_both_tests_rule_needs_the_two_tests_to_agree_on_the_direction():
    # four repositories where A gains a lot on many ontologies, 26 one-ontology
    # repositories where A loses a little: the cluster CI lies above 0 while the
    # group sign test is significant in B's favour -- no verdict either way
    rows_a, rows_b = [], []
    for gi in range(4):
        for j in range(20):
            rows_a.append((f"w{gi}_{j}", f"win{gi}", 1.0))
            rows_b.append((f"w{gi}_{j}", f"win{gi}", 0.0))
    for gi in range(26):
        rows_a.append((f"l{gi}", f"lose{gi}", 0.49))
        rows_b.append((f"l{gi}", f"lose{gi}", 0.5))
    d = paired_delta_clustered(_per(rows_a), _per(rows_b), "map")
    assert d["ci_lo"] > 0
    assert d["group_losses"] > d["group_wins"] and d["p_sign_groups"] < 0.05
    assert d["both_tests"] is False
    assert d["direction"] == ""
    # a significant loss is a verdict too, and says which way it goes
    rows_a = [(f"o{gi}", f"g{gi}", 0.5) for gi in range(10)]
    rows_b = [(f"o{gi}", f"g{gi}", 0.9) for gi in range(10)]
    d = paired_delta_clustered(_per(rows_a), _per(rows_b), "map")
    assert d["direction"] == "a<b" and d["both_tests"] is True
    d = paired_delta_clustered(_per(rows_b), _per(rows_a), "map")
    assert d["direction"] == "a>b" and d["both_tests"] is True


def test_paired_delta_clustered_only_uses_shared_ontologies():
    a = _per([("a", "g1", 1.0), ("b", "g2", 1.0), ("only_a", "g3", 1.0)])
    b = _per([("a", "g1", 0.0), ("b", "g2", 0.5)])
    d = paired_delta_clustered(a, b, "map")
    assert d["n"] == 2 and d["mean_delta"] == pytest.approx(0.75)
