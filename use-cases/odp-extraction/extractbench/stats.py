"""Uncertainty for UC1 means and paired differences.

``boot_ci``    percentile bootstrap of a mean.  Without ``groups`` the ontologies
               are resampled; with ``groups`` whole groups (GitHub repositories)
               are resampled and the mean is taken over the ontologies drawn,
               because ontologies of one repository are not independent.
``sign_test``  exact two-sided sign test over the non-zero differences.
``group_sign_test``
               the same test over groups: each group votes once, with the
               sign of its mean per-ontology difference (|mean| <= 1e-12 is a
               tie).  The rule of the recommendation use case (UC2), so the
               two use cases decide a difference the same way.
``direction``  'a>b' / 'a<b' when the group interval excludes 0 and the group
               votes point the same way, '' otherwise.
``holm``       Holm--Bonferroni step-down adjustment of a family of p-values.

A difference is reported as shown (``verdict``) when ``direction`` is set and
the Holm-adjusted group sign test is below 0.05 -- UC2's rule ("Holm-adjusted
group sign test and unadjusted 95% cluster CI, pointing the same way").
"""

from __future__ import annotations

import math

import numpy as np

_EPS = 1e-12          # a group mean this close to 0 is a tie (UC2: recobench.stats)


def boot_ci(values, n_boot: int = 10000, seed: int = 0, groups=None,
            alpha: float = 0.05) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    if groups is None:
        means = x[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    else:
        index = {k: i for i, k in enumerate(sorted(set(groups)))}
        gi = np.array([index[g] for g in groups])
        G = len(index)
        sums = np.bincount(gi, weights=x, minlength=G)
        cnts = np.bincount(gi, minlength=G).astype(float)
        draws = rng.integers(0, G, size=(n_boot, G))
        flat = (np.arange(n_boot)[:, None] * G + draws).ravel()
        w = np.bincount(flat, minlength=n_boot * G).reshape(n_boot, G)
        means = (w @ sums) / (w @ cnts)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lo), float(hi))


def sign_test(diffs) -> float:
    d = np.asarray(diffs, dtype=float)
    return _sign_p(int((d > 0).sum()), int((d < 0).sum()))


def _sign_p(pos: int, neg: int) -> float:
    m = pos + neg
    if m == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2.0 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m)


def group_sign_test(diffs, groups) -> dict:
    """Exact two-sided sign test over the groups' mean differences."""
    d = np.asarray(diffs, dtype=float)
    index = {k: i for i, k in enumerate(sorted(set(groups)))}
    gi = np.array([index[g] for g in groups], dtype=int)
    G = len(index)
    sums = np.bincount(gi, weights=d, minlength=G)
    cnts = np.bincount(gi, minlength=G).astype(float)
    means = sums / np.where(cnts == 0, 1.0, cnts)
    wins = int((means > _EPS).sum())
    losses = int((means < -_EPS).sum())
    return {"wins": wins, "losses": losses, "ties": G - wins - losses,
            "n_groups": G, "p": _sign_p(wins, losses)}


def direction(ci_lo: float, ci_hi: float, wins: int, losses: int) -> str:
    """'a>b' / 'a<b' when the interval and the votes agree, '' otherwise."""
    if ci_lo > 0 and wins > losses:
        return "a>b"
    if ci_hi < 0 and losses > wins:
        return "a<b"
    return ""


def holm(pvals) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()
