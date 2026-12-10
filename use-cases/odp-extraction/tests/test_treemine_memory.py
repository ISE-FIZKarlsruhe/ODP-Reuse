"""Memory of the Lawrynowicz subtree miner (extractbench/lawrynowicz/treemine.py).

On the v1.4.0 population (685 ontologies, 34,098 axiom trees, support 4
ontologies, size cap 12) the level-wise miner held every frequent pattern of
every level, with all its occurrences, until the end: 158,000 patterns and
2.9 M occurrence sets, more than 3.6 GB.  Only maximal patterns are returned,
and a pattern's maximality is final as soon as the next level is known, so the
others can be released level by level.  These tests pin that down and check
that the output does not change.
"""
import gc
import hashlib
import random
from types import SimpleNamespace

from extractbench.lawrynowicz.treemine import FlatTree, MinedPattern, mine


def _node(label, *kids):
    return SimpleNamespace(label=("T", label), children=list(kids))


def _tree(root):
    return FlatTree(SimpleNamespace(root=root))


def _star():
    # A with children B, C, D: frequent subtrees of sizes 1..4.  Every pattern
    # rooted at A below size 4 is non-maximal.  (B, C and D alone stay
    # "maximal": the miner only removes leaves, never a root -- harmless,
    # since an axiom operator is always the root of its tree, so a pattern
    # rooted lower never passes the axiom-pattern filter.)
    return _tree(_node("A", _node("B"), _node("C"), _node("D")))


def test_mine_releases_non_maximal_patterns_of_finished_levels():
    forests = [[_star()] for _ in range(4)]
    alive_at = {}

    def progress(msg):
        size = int(msg.split("size ")[1].split(":")[0])
        gc.collect()
        alive_at[size] = sorted(
            o.size for o in gc.get_objects()
            if isinstance(o, MinedPattern) and not o.maximal)

    _pats, stats = mine(forests, 4, "forest", max_size=6, progress=progress)
    assert stats["n_frequent"] == 4 + 3 + 3 + 1
    # When level 4 has been mined, the maximality of levels 1-3 is final; a
    # non-maximal pattern of levels 1-2 still alive is memory held for nothing.
    assert all(s >= 3 for s in alive_at[4]), alive_at


def _random_tree(rng, n):
    nodes = [_node(rng.choice("ABCDE"))]
    for _ in range(n - 1):
        kid = _node(rng.choice("ABCDE"))
        rng.choice(nodes).children.append(kid)
        nodes.append(kid)
    return _tree(nodes[0])


def _digest(pats):
    h = hashlib.sha256()
    for p in pats:
        occ = sorted((fid, tid, tuple(sorted(sorted(img) for img in imgs)))
                     for fid, per in p.occurrences.items()
                     for tid, imgs in per.items())
        h.update(repr((p.canon, p.size, occ)).encode())
    return h.hexdigest()


def _corpus():
    # random trees, plus one 8-node tree shared by half of the forests (as
    # near-duplicate ontologies share axioms), so patterns of every size up to
    # 8 are frequent and a size cap truncates the search
    n = _node
    rng = random.Random(3)
    return [[_random_tree(rng, rng.randint(1, 9)) for _ in range(6)]
            + ([_tree(n("A", n("B", n("C"), n("D")),
                        n("E", n("F"), n("G", n("H")))))] if f % 2 == 0 else [])
            for f in range(12)]


# Golden values computed with the miner as it was before patterns were
# released level by level.  On the full v1.4.0 forests with a size cap of 10
# both versions also return the same 28,382 maximal patterns (same digest).
GOLDEN = {
    6: (([8, 27, 13, 8, 8, 7], 71, 30, 7),
        "5a585e4ea1b7644ddc90178f955d284e61b11993d91f586fcf5e97af11b197d3"),
    9: (([8, 27, 13, 8, 8, 7, 4, 1, 0], 76, 24, 0),
        "2513260674a04b9032ffd3d10782a199113f4d02d4652f5942089ce366cc0b94"),
}


def test_mine_output_is_unchanged():
    for max_size, (want_stats, want_digest) in GOLDEN.items():
        pats, stats = mine(_corpus(), 4, "forest", max_size=max_size)
        assert (stats["levels"], stats["n_frequent"], stats["n_maximal"],
                stats["hit_max_size"]) == want_stats
        assert len(pats) == stats["n_maximal"]
        assert _digest(pats) == want_digest
