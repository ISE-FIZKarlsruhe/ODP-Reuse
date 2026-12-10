"""Metrics for UC1: partitioning a host ontology's entities into pattern instances.

Review item M9 showed that the published metric (``evaluate.match_and_score``:
Hungarian matching on 1 - F1, mean over the matched pairs only) ignores every
unmatched cluster and every unmatched instance, so one-entity-per-cluster beats
every embedding.  This module adds the metrics the revised protocol reports.
All of them take the same inputs:

``entities``   the host's entity universe (the WIDE entity set, in order)
``clusters``   the prediction: a mapping or an iterable of entity sets.  Clusters
               may overlap and need not cover the universe; an entity in no
               cluster (HDBSCAN noise, an uncovered entity) is the method's
               "no pattern" answer.
``gt``         ground-truth instances: pattern name -> set of reused entities.

ARI WITH A "NO PATTERN" BLOCK (primary)
    Adjusted Rand index between two labelings of *all* host entities.  GT label:
    the instance the entity belongs to, the sorted tuple of instances if it is
    in several, and one shared "no pattern" label otherwise.  Predicted label:
    the cluster, the sorted tuple of clusters if it is in several, and one
    shared "none" label for unclustered entities.  Chance-corrected, so a single
    cluster and all-singletons score 0 by construction.
CEAF-e (secondary; Luo 2005, entity-based phi_4)
    phi(g, p) = 2|g & p| / (|g| + |p|); Hungarian matching maximising sum phi;
    P = sum phi / |clusters|, R = sum phi / |instances|.  Unlike the legacy
    metric, extra clusters cost precision and missed instances cost recall.
MATCHED F1, LEGACY and PENALISED
    ``legacy``: exactly ``evaluate.match_and_score`` -- mean P/R/F1 over the
    min(|G|, |P|) Hungarian pairs (cost 1 - F1).  ``penalised``: the same
    matching, but every unmatched cluster and every unmatched instance enters
    the mean with F1 0, so F1_pen = sum F1 / max(|G|, |P|),
    P_pen = sum P / |P| and R_pen = sum R / |G|.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

NONE = "\x00none"          # cannot collide with a cluster id or a pattern name

METRICS = ("ari", "ceaf_f1", "mf1_legacy", "mf1_penalised")


def _sets(clusters) -> list[set[str]]:
    vals = clusters.values() if isinstance(clusters, Mapping) else clusters
    return [set(v) for v in vals if v]


def _labels(entities: Iterable[str], groups: list[tuple[str, set[str]]]
            ) -> list[str]:
    member: dict[str, list[str]] = {}
    for name, ents in groups:
        for e in ents:
            member.setdefault(e, []).append(name)
    return ["|".join(sorted(member[e])) if e in member else NONE
            for e in entities]


def gt_labels(entities, gt: Mapping[str, set[str]]) -> list[str]:
    return _labels(entities, [(str(k), set(v)) for k, v in gt.items() if v])


def pred_labels(entities, clusters) -> list[str]:
    return _labels(entities, [(str(i), s) for i, s in enumerate(_sets(clusters))])


def ari_block(entities, clusters, gt) -> float:
    ents = list(entities)
    return float(adjusted_rand_score(gt_labels(ents, gt),
                                     pred_labels(ents, clusters)))


def ari_codes(a, b) -> float:
    """``adjusted_rand_score(a, b)`` for two vectors of non-negative int codes.

    The same pair-confusion counts and the same final expression as
    scikit-learn 1.3 (``pair_confusion_matrix``), in exact integer arithmetic,
    so the value is identical -- without the input validation that dominates
    the cost of scoring thousands of label vectors per ontology.
    """
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    n = int(a.shape[0])
    if n == 0:
        return 1.0
    nb = int(b.max()) + 1
    key = a * nb + b
    if (int(a.max()) + 1) * nb <= 1 << 22:      # dense table is cheap
        cont = np.bincount(key)
    else:                                       # many clusters on both sides
        cont = np.unique(key, return_counts=True)[1]
    sum_sq = int((cont * cont).sum())
    n_c = np.bincount(a)
    n_k = np.bincount(b)
    fp = int((n_k * n_k).sum()) - sum_sq            # C[0, 1]
    fn = int((n_c * n_c).sum()) - sum_sq            # C[1, 0]
    tp = sum_sq - n                                 # C[1, 1]
    tn = n * n - fp - fn - sum_sq                   # C[0, 0]
    if fn == 0 and fp == 0:
        return 1.0
    return 2.0 * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn)
                                        + (tp + fp) * (fp + tn))


def _matrices(clusters, gt):
    G = [set(v) for v in gt.values() if v]
    P = _sets(clusters)
    inter = np.array([[len(g & p) for p in P] for g in G], dtype=float)
    gs = np.array([len(g) for g in G], dtype=float)
    ps = np.array([len(p) for p in P], dtype=float)
    return inter.reshape(len(G), len(P)), gs, ps


def _ceaf_from_counts(inter, gs, ps) -> dict:
    if not len(gs) or not len(ps):
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    phi = 2.0 * inter / (gs[:, None] + ps[None, :])
    r, c = linear_sum_assignment(-phi)
    s = float(phi[r, c].sum())
    prec, rec = s / len(ps), s / len(gs)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}


def _matched_from_counts(inter, gs, ps) -> dict:
    out = {"n_gt": len(gs), "n_pred": len(ps), "n_matched": 0}
    if not len(gs) or not len(ps):
        out.update({f"{k}_{m}": 0.0 for k in ("legacy", "penalised")
                    for m in ("precision", "recall", "f1")})
        return out
    prec = inter / ps[None, :]
    rec = inter / gs[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(inter > 0, 2 * prec * rec / (prec + rec), 0.0)
    r, c = linear_sum_assignment(1.0 - f1)
    sp, sr, sf = (float(prec[r, c].sum()), float(rec[r, c].sum()),
                  float(f1[r, c].sum()))
    m = len(r)
    out.update({
        "legacy_precision": sp / m, "legacy_recall": sr / m,
        "legacy_f1": sf / m,
        "penalised_precision": sp / len(ps), "penalised_recall": sr / len(gs),
        "penalised_f1": sf / max(len(gs), len(ps)),
        "n_matched": int((f1[r, c] > 0).sum()),
    })
    return out


def ceaf_e(clusters, gt) -> dict:
    return _ceaf_from_counts(*_matrices(clusters, gt))


def matched_f1(clusters, gt) -> dict:
    return _matched_from_counts(*_matrices(clusters, gt))


def filter_gt(gt: Mapping[str, set[str]], min_size: int) -> dict[str, set[str]]:
    return {k: set(v) for k, v in gt.items() if len(v) >= min_size}


def restrict(clusters, entities) -> list[set[str]]:
    """Clusters cut down to the universe; clusters left empty disappear."""
    universe = set(entities)
    return [s & universe for s in _sets(clusters) if s & universe]


def score_partition(entities, clusters, gt) -> dict:
    """Every reported metric for one prediction on one ontology.

    Clusters are first restricted to the universe, so an IRI that is not a host
    entity can neither cost precision nor count as a cluster.
    """
    entities = list(entities)
    clusters = restrict(clusters, entities)
    mf = matched_f1(clusters, gt)
    return {
        "ari": ari_block(entities, clusters, gt),
        "ceaf_f1": ceaf_e(clusters, gt)["f1"],
        "mf1_legacy": mf["legacy_f1"],
        "mf1_penalised": mf["penalised_f1"],
        "n_pred": mf["n_pred"],
        "n_gt": mf["n_gt"],
    }


class LabelScorer:
    """``score_partition`` for label vectors over one fixed universe, fast.

    The scorer evaluates thousands of label vectors per ontology (every grid
    configuration and every random replicate), so the GT side is indexed once.
    A negative label means "no cluster".  Results equal ``score_partition``
    on the corresponding clusters (tests/test_metrics.py).
    """

    def __init__(self, entities, gt):
        ents = list(entities)
        pos = {e: i for i, e in enumerate(ents)}
        insts = [set(v) for v in gt.values() if v]
        self.n = len(ents)
        self.members = [np.array(sorted(pos[e] for e in g if e in pos), dtype=int)
                        for g in insts]
        self.gs = np.array([len(g) for g in insts], dtype=float)
        codes: dict[str, int] = {}
        self.gt_codes = np.array([codes.setdefault(l, len(codes))
                                  for l in gt_labels(ents, gt)], dtype=int)

    def score(self, labels) -> dict:
        lab = np.asarray(labels, dtype=int)
        uniq = np.unique(lab[lab >= 0])
        k = len(uniq)
        comp = np.full(self.n, k, dtype=int)          # k = the "none" block
        if k:
            mask = lab >= 0
            comp[mask] = np.searchsorted(uniq, lab[mask])
        ps = np.bincount(comp, minlength=k + 1)[:k].astype(float)
        inter = np.zeros((len(self.members), k))
        for i, m in enumerate(self.members):
            if len(m):
                inter[i] = np.bincount(comp[m], minlength=k + 1)[:k]
        mf = _matched_from_counts(inter, self.gs, ps)
        return {
            "ari": ari_codes(self.gt_codes, comp),
            "ceaf_f1": _ceaf_from_counts(inter, self.gs, ps)["f1"],
            "mf1_legacy": mf["legacy_f1"],
            "mf1_penalised": mf["penalised_f1"],
            "n_pred": k,
            "n_gt": len(self.members),
        }
