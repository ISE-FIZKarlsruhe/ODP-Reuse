"""Random reference partitions for UC1, and the seeds that make them reproducible.

``random_k``    k-matched: the entities are split uniformly at random into
                exactly k non-empty clusters, where k is the number of clusters
                the method under comparison predicted on that ontology.
``permuted``    size-matched: the method's own label vector (noise included)
                shuffled over the entities, so the number of clusters, every
                cluster size and the number of unclustered entities are kept and
                only the membership is random.  Taking the best of these over a
                configuration grid is the null of the oracle regime.

Seeds come from ``stable_seed``, a SHA-256 of the parts, never from Python's
``hash()``, whose value for a string changes with ``PYTHONHASHSEED``.
"""

from __future__ import annotations

import hashlib

import numpy as np


def stable_seed(*parts) -> int:
    h = hashlib.sha256("\x1f".join(str(p) for p in parts).encode("utf-8"))
    return int.from_bytes(h.digest()[:8], "big")


def rng_for(*parts) -> np.random.Generator:
    return np.random.default_rng(stable_seed(*parts))


def random_k_labels(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Labels 0..k'-1 over n entities, every label used, k' = min(k, n)."""
    k = max(1, min(int(k), int(n)))
    lab = np.empty(n, dtype=np.int64)
    perm = rng.permutation(n)
    lab[perm[:k]] = np.arange(k)
    lab[perm[k:]] = rng.integers(0, k, size=n - k)
    return lab


def permuted_labels(labels, rng: np.random.Generator) -> np.ndarray:
    lab = np.asarray(labels)
    return lab[rng.permutation(len(lab))]


def clusters_from_labels(entities, labels) -> dict[int, set[str]]:
    """{label: entity set}; negative labels (noise) belong to no cluster."""
    out: dict[int, set[str]] = {}
    for e, lab in zip(entities, labels):
        lab = int(lab)
        if lab >= 0:
            out.setdefault(lab, set()).add(e)
    return out
