"""Random reference partitions for UC1 and their seeds."""
import os
import subprocess
import sys

import numpy as np

from extractbench import nulls
from conftest import USECASE


def _seed_in_child(hashseed: str) -> str:
    code = ("import sys; sys.path.insert(0, sys.argv[1]);"
            "from extractbench.nulls import stable_seed;"
            "print(stable_seed('github', 'some_onto', 'random_k', 3))")
    env = dict(os.environ, PYTHONHASHSEED=hashseed)
    return subprocess.run([sys.executable, "-c", code, str(USECASE)], env=env,
                          capture_output=True, text=True, check=True).stdout


def test_stable_seed_does_not_depend_on_the_interpreter_hash_salt():
    # Python's hash() of a str changes with PYTHONHASHSEED; the replicate
    # seeds of the random baselines must not.
    assert _seed_in_child("1") == _seed_in_child("2")


def test_stable_seed_separates_its_parts():
    assert nulls.stable_seed("ab", "c") != nulls.stable_seed("a", "bc")


def test_random_k_labels_uses_exactly_k_non_empty_clusters():
    rng = np.random.default_rng(0)
    for n, k in ((10, 4), (5, 5), (30, 9)):
        lab = nulls.random_k_labels(n, k, rng)
        assert len(lab) == n
        assert sorted(set(lab.tolist())) == list(range(k))


def test_random_k_labels_caps_k_at_the_number_of_entities():
    lab = nulls.random_k_labels(3, 7, np.random.default_rng(0))
    assert sorted(lab.tolist()) == [0, 1, 2]


def test_random_k_labels_is_reproducible_from_the_seed():
    a = nulls.random_k_labels(40, 6, np.random.default_rng(11))
    b = nulls.random_k_labels(40, 6, np.random.default_rng(11))
    assert a.tolist() == b.tolist()


def test_permuted_labels_keeps_sizes_and_noise_but_moves_members():
    lab = np.array([0] * 20 + [1] * 15 + [2] * 5 + [-1] * 10)
    out = nulls.permuted_labels(lab, np.random.default_rng(3))
    assert sorted(out.tolist()) == sorted(lab.tolist())
    assert out.tolist() != lab.tolist()


def test_clusters_from_labels_drops_noise():
    ents = ["a", "b", "c", "d"]
    assert nulls.clusters_from_labels(ents, [1, 1, -1, 0]) == \
        {1: {"a", "b"}, 0: {"d"}}
