"""Bootstrap intervals, the sign test and Holm's correction for UC1."""
import pytest

from extractbench import stats as S


def test_bootstrap_of_a_constant_is_that_constant():
    assert S.boot_ci([0.3] * 7, n_boot=500, seed=1) == pytest.approx((0.3, 0.3))


def test_group_bootstrap_resamples_whole_repositories():
    # values 0,0,0 in repo g1 and 1 in repo g2.  Resampling ontologies gives a
    # mean of 1 only if all four draws hit the last one (p = 1/256 < 2.5%), so
    # the upper bound is 0.75.  Resampling repositories gives a mean of 1
    # whenever both draws are g2 (p = 1/4), so the upper bound is 1.
    vals = [0.0, 0.0, 0.0, 1.0]
    _lo, hi = S.boot_ci(vals, n_boot=20000, seed=3)
    assert hi == pytest.approx(0.75)
    glo, ghi = S.boot_ci(vals, n_boot=20000, seed=3,
                         groups=["g1", "g1", "g1", "g2"])
    assert (glo, ghi) == pytest.approx((0.0, 1.0))


def test_bootstrap_is_reproducible_from_its_seed():
    vals = [0.1, 0.5, 0.2, 0.9, 0.4]
    assert S.boot_ci(vals, n_boot=999, seed=5) == S.boot_ci(vals, n_boot=999, seed=5)


def test_exact_sign_test_ignores_ties():
    # five positive differences, two ties: 2 * (1/2)^5 = 0.0625
    assert S.sign_test([0.1, 0.2, 0.3, 0.1, 0.5, 0.0, 0.0]) == pytest.approx(0.0625)
    assert S.sign_test([0.0, 0.0]) == 1.0


def test_holm_adjusts_in_step_down_order():
    # sorted 0.01, 0.03, 0.04 -> 3*0.01, max(0.03, 2*0.03), max(0.06, 1*0.04)
    assert S.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    # sorted 0.6, 0.9 -> min(1, 2*0.6) = 1, max(1, 0.9) = 1 (monotone)
    assert S.holm([0.6, 0.9]) == pytest.approx([1.0, 1.0])
    assert S.holm([0.2, 0.01]) == pytest.approx([0.2, 0.02])


# ------------------------------------------- the group unit (review C-5, UC2's rule)
def test_group_sign_test_gives_each_group_one_vote():
    # Ontology level: 6 wins, 3 losses.  Group level: A's mean is +0.1, F's
    # mean is 0 up to rounding (a tie), so 5 groups win and none loses.
    d = [0.3, -0.1, 0.2, 0.1, 0.4, 0.2, 0.3, -0.1, -0.2]
    g = ["A", "A", "B", "C", "D", "E", "F", "F", "F"]
    res = S.group_sign_test(d, g)
    assert (res["wins"], res["losses"], res["ties"], res["n_groups"]) == (5, 0, 1, 6)
    assert res["p"] == pytest.approx(2 / 32)
    assert S.sign_test(d) == pytest.approx(2 * (1 + 9 + 36 + 84) / 2 ** 9)


def test_group_sign_test_of_singleton_groups_is_the_ontology_test():
    d = [0.1, 0.2, -0.3, 0.0, 0.4]
    res = S.group_sign_test(d, ["a", "b", "c", "d", "e"])
    assert res["p"] == pytest.approx(S.sign_test(d))
    assert (res["wins"], res["losses"], res["ties"]) == (3, 1, 1)


def test_direction_needs_the_interval_and_the_votes_to_agree():
    assert S.direction(0.01, 0.2, 7, 2) == "a>b"
    assert S.direction(-0.2, -0.01, 2, 7) == "a<b"
    assert S.direction(-0.01, 0.2, 7, 2) == ""      # interval covers 0
    assert S.direction(0.01, 0.2, 2, 7) == ""       # votes point the other way
