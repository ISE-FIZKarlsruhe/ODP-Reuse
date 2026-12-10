"""
recobench.baselines
====================

Lightweight, dependency-free recommender backends:

  * RandomRecommender       -- floor; does NOT use the reuse signal.
  * PopularityRecommender   -- rank by how often each pattern is reused in TRAIN
                               (a global prior; the simplest "uses-the-dataset"
                               method, and a famously strong recsys baseline).
  * OntologyKNNRecommender  -- user-based collaborative filtering for cold start:
                               find the TRAIN ontologies most similar to the test
                               ontology (by Jaccard overlap of their term bags),
                               then recommend the patterns those neighbours reused,
                               weighted by similarity. The headline "structural"
                               dataset method.

These three bracket Thread 1: Random (no dataset) vs Popularity / kNN-CF (dataset).
"""
from __future__ import annotations

import random as _random

from .core import Ontology, Recommender, pattern_popularity


def random_ranking(catalog, seed: int, name: str) -> list:
    """The random baseline's ranking of ``catalog`` for ontology ``name`` in
    repeat ``seed``: a shuffle of the sorted catalogue seeded by a string
    (hashed with SHA-512 by Python), the same in every process and on every
    platform. The documentation recommenders return it for an empty text."""
    cat = sorted(catalog)
    _random.Random(f"random|{seed}|{name}").shuffle(cat)
    return cat


class RandomRecommender(Recommender):
    """Shuffle of the catalogue, seeded by (seed, ontology id).

    The generator is seeded with a string, which Python hashes with SHA-512,
    so the ranking is the same in every process and on every platform (the
    previous ``hash(name)`` seed changed with PYTHONHASHSEED). Pass the repeat
    index as ``seed`` to draw a fresh ranking per cross-validation repeat.
    """
    name = "random"
    uses_dataset = False
    information = "none"

    def __init__(self, seed: int = 7):
        self.seed = seed

    def fit(self, train, catalog):
        self.catalog = sorted(catalog)

    def recommend(self, onto: Ontology, top_n: int = 10):
        return random_ranking(self.catalog, self.seed, onto.name)[:top_n]


class PopularityRecommender(Recommender):
    name = "popularity"
    uses_dataset = True
    information = "reuse_matrix"

    def fit(self, train, catalog):
        self.catalog = list(catalog)
        pop = pattern_popularity(train)
        self.ranked = sorted(catalog, key=lambda s: (-pop.get(s, 0), s))

    def recommend(self, onto: Ontology, top_n: int = 10):
        return self.ranked[:top_n]


class OntologyKNNRecommender(Recommender):
    """User-based CF: neighbours = most term-similar TRAIN ontologies.

    score(pattern) = sum over k nearest train ontologies that reused it of
    their similarity to the test ontology, with a small popularity tie-breaker.
    """
    name = "ontology_knn_cf"
    uses_dataset = True
    information = "reuse_matrix"

    def __init__(self, k: int = 15, pop_weight: float = 0.01):
        self.k = k
        self.pop_weight = pop_weight

    def fit(self, train, catalog):
        self.catalog = list(catalog)
        self._catset = set(catalog)
        self.train = sorted(train, key=lambda o: o.name)
        self.pop = pattern_popularity(train)
        self._maxpop = max(self.pop.values()) if self.pop else 1

    @staticmethod
    def _jaccard(a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        inter = len(a & b)
        return inter / len(a | b) if inter else 0.0

    def recommend(self, onto: Ontology, top_n: int = 10):
        sims = []
        for tr in self.train:
            s = self._jaccard(onto.tokens, tr.tokens)
            if s > 0:
                sims.append((s, tr))
        # deterministic: equal similarities are ordered by ontology id
        sims.sort(key=lambda x: (-x[0], x[1].name))
        neighbours = sims[: self.k]
        return rank_from_neighbours(neighbours, self.catalog, self._catset,
                                    self.pop, self._maxpop, self.pop_weight, top_n)


def rank_from_neighbours(neighbours, catalog, catset, pop, maxpop, pop_weight,
                         top_n):
    """Shared CF scoring: similarity-weighted votes for the neighbours' patterns
    plus ``pop_weight`` x normalised training popularity (the tie-breaker that
    also fills the ranking when the neighbours reuse few patterns). Equal
    scores are ordered by stem, so the ranking never depends on set order."""
    score: dict[str, float] = {}
    for s, tr in neighbours:
        for stem in sorted(tr.gt_stems):
            if stem in catset:
                score[stem] = score.get(stem, 0.0) + s
    for stem in catalog:
        score[stem] = score.get(stem, 0.0) + \
            pop_weight * (pop.get(stem, 0) / (maxpop or 1))
    ranked = sorted(score, key=lambda s_: (-score[s_], s_))
    return ranked[:top_n]
