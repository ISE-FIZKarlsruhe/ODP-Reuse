"""
recobench.stats  --  Phase 0: trustworthy evaluation.

The main results were computed on a single 70/30 split and the LLM rows on only
8 ontologies, so raw point estimates cannot be told apart from noise. This module
adds:

  * bootstrap_ci    -- a percentile bootstrap confidence interval for the mean of
                       any per-ontology metric (resamples ontologies with
                       replacement).
  * paired_delta    -- for two recommenders scored on the SAME ontologies, the
                       mean per-ontology difference of a metric, its bootstrap CI,
                       a two-sided bootstrap p-value, and an exact sign-test p.

Everything operates on the per-ontology dictionaries that `evaluate_*` already
returns / that are stored in `results_reco/<dataset>/<backend>.json`. No new runs
are needed to obtain CIs for results already on disk.

Grouped protocol (uc2.md section 8)
-----------------------------------
Ontologies from one repository (or one project family) are not independent, so
the unit of resampling and of the sign test is the GROUP, not the ontology:

  * cluster_bootstrap_ci    -- resample groups with replacement; each resample's
                               statistic is the ontology-level mean of the drawn
                               groups (a ratio of sums), so ontologies still count
                               once but the interval reflects between-group spread.
  * group_sign_test         -- exact two-sided sign test over the groups' mean
                               per-ontology deltas (zero-mean groups are ties).
  * paired_delta_clustered  -- both of the above for A-B, plus the ontology-level
                               sign test as a contrast, and the direction the two
                               tests agree on. The verdict rule (PROTOCOL.md):
                               the Holm-adjusted group sign test (p < alpha) and
                               the unadjusted 95% cluster CI, pointing the same
                               way; tools/make_stats.py applies Holm over the
                               fixed family.
  * holm                    -- Holm step-down adjustment over a family of p-values.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def _values(per: list[dict], metric: str) -> np.ndarray:
    return np.array([float(r.get(metric, 0.0) or 0.0) for r in per], dtype=float)


def bootstrap_ci(per: list[dict], metric: str, n_boot: int = 5000,
                 alpha: float = 0.05, seed: int = 0) -> dict:
    """Percentile bootstrap CI for the mean of `metric` over ontologies."""
    x = _values(per, metric)
    n = len(x)
    if n == 0:
        return {"mean": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = x[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": round(float(x.mean()), 4), "lo": round(float(lo), 4),
            "hi": round(float(hi), 4), "n": n}


def paired_delta(per_a: list[dict], per_b: list[dict], metric: str,
                 key: str = "ontology", n_boot: int = 5000, seed: int = 0) -> dict:
    """Paired comparison of A vs B on the ontologies both were scored on.

    Returns mean(A-B), a bootstrap CI for that mean, a two-sided bootstrap
    p-value (share of resamples whose mean delta has the opposite sign, doubled),
    and an exact two-sided sign-test p-value over the non-zero pairs.
    """
    a = {r[key]: float(r.get(metric, 0.0) or 0.0) for r in per_a if key in r}
    b = {r[key]: float(r.get(metric, 0.0) or 0.0) for r in per_b if key in r}
    common = sorted(set(a) & set(b))
    d = np.array([a[o] - b[o] for o in common], dtype=float)
    n = len(d)
    if n == 0:
        return {"metric": metric, "n": 0, "mean_delta": 0.0}
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    md = float(d.mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # two-sided bootstrap p: how often the resampled mean lands on the far side of 0
    if md >= 0:
        p_boot = 2.0 * float((boots <= 0).mean())
    else:
        p_boot = 2.0 * float((boots >= 0).mean())
    p_boot = min(1.0, p_boot)
    # exact sign test over non-zero pairs
    pos = int((d > 0).sum())
    neg = int((d < 0).sum())
    p_sign = sign_test_p(pos, neg)
    return {"metric": metric, "n": n,
            "mean_delta": round(md, 4),
            "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4),
            "p_bootstrap": round(p_boot, 4),
            "p_sign_test": round(p_sign, 4),
            "wins": pos, "losses": neg, "ties": n - pos - neg}


def sign_test_p(pos: int, neg: int) -> float:
    """Exact two-sided sign test: 2 * P(X <= min(pos, neg)), X ~ Bin(pos+neg, 1/2)."""
    m = pos + neg
    if m == 0:
        return 1.0
    k = min(pos, neg)
    cum = sum(math.comb(m, i) for i in range(0, k + 1)) / (2 ** m)
    return min(1.0, 2.0 * cum)


_EPS = 1e-12


def _group_of(row: dict, key: str, group_key: str) -> str:
    g = row.get(group_key) or ""
    return str(g) if g else f"__self__:{row[key]}"


def _cluster_arrays(values: dict[str, float], group: dict[str, str]
                    ) -> tuple[list[str], np.ndarray, np.ndarray]:
    keys = sorted(set(group[o] for o in values))
    pos = {g: i for i, g in enumerate(keys)}
    sums = np.zeros(len(keys))
    cnts = np.zeros(len(keys))
    for o in sorted(values):
        sums[pos[group[o]]] += values[o]
        cnts[pos[group[o]]] += 1
    return keys, sums, cnts


def _cluster_boot(sums: np.ndarray, cnts: np.ndarray, n_boot: int,
                  seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    return sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)


def cluster_bootstrap_ci(per: list[dict], metric: str, key: str = "ontology",
                         group_key: str = "group", n_boot: int = 5000,
                         alpha: float = 0.05, seed: int = 0) -> dict:
    """Percentile CI for the ontology-level mean of `metric`, resampling groups.

    An ontology without a group (missing or empty `group_key`) is its own group.
    """
    vals = {r[key]: float(r.get(metric, 0.0) or 0.0) for r in per}
    group = {r[key]: _group_of(r, key, group_key) for r in per}
    if not vals:
        return {"mean": 0.0, "lo": 0.0, "hi": 0.0, "n": 0, "n_groups": 0}
    _keys, sums, cnts = _cluster_arrays(vals, group)
    boots = _cluster_boot(sums, cnts, n_boot, seed)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    mean = float(sums.sum() / cnts.sum())
    return {"mean": round(mean, 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4),
            "n": len(vals), "n_groups": len(sums)}


def _paired(per_a: list[dict], per_b: list[dict], metric: str, key: str,
            group_key: str) -> tuple[dict[str, float], dict[str, str]]:
    a = {r[key]: r for r in per_a if key in r}
    b = {r[key]: r for r in per_b if key in r}
    common = sorted(set(a) & set(b))
    delta = {o: float(a[o].get(metric, 0.0) or 0.0) - float(b[o].get(metric, 0.0) or 0.0)
             for o in common}
    group = {}
    for o in common:
        ga = a[o].get(group_key) or b[o].get(group_key) or ""
        group[o] = str(ga) if ga else f"__self__:{o}"
    return delta, group


def group_sign_test(per_a: list[dict], per_b: list[dict], metric: str,
                    key: str = "ontology", group_key: str = "group") -> dict:
    """Exact sign test over groups, on each group's mean per-ontology A-B delta.
    ``p`` is not rounded: Holm multiplies it (round only for display)."""
    delta, group = _paired(per_a, per_b, metric, key, group_key)
    _keys, sums, cnts = _cluster_arrays(delta, group)
    means = sums / np.where(cnts == 0, 1, cnts)
    wins = int((means > _EPS).sum())
    losses = int((means < -_EPS).sum())
    return {"wins": wins, "losses": losses, "ties": len(means) - wins - losses,
            "n_groups": len(means), "p": sign_test_p(wins, losses)}


def direction(ci_lo: float, ci_hi: float, wins: int, losses: int) -> str:
    """Which way a CI and a sign test point when they agree.

    'a>b' when the CI lies above 0 and A wins more units than it loses, 'a<b'
    for the mirror case, '' when the CI covers 0 or the two tests disagree.
    """
    if ci_lo > 0 and wins > losses:
        return "a>b"
    if ci_hi < 0 and losses > wins:
        return "a<b"
    return ""


def paired_delta_clustered(per_a: list[dict], per_b: list[dict], metric: str,
                           key: str = "ontology", group_key: str = "group",
                           n_boot: int = 5000, seed: int = 0,
                           alpha: float = 0.05) -> dict:
    """A-B on shared ontologies with group-aware uncertainty.

    mean_delta  -- ontology-level mean of A-B
    ci_lo/ci_hi -- percentile cluster-bootstrap CI (groups resampled)
    p_bootstrap -- two-sided cluster-bootstrap p (far-side share of resamples, x2)
    p_sign_groups / group_wins/losses/ties     -- sign test over group mean deltas
    p_sign_ontologies / wins/losses/ties       -- sign test over ontologies
    direction   -- 'a>b' / 'a<b' when the cluster CI and the group sign test
                   point the same way, '' otherwise (see ``direction``)
    both_tests  -- direction is set and p_sign_groups < alpha (unadjusted;
                   apply Holm over the family of comparisons before quoting it).
                   A significant LOSS is a verdict too: read ``direction``.

    The sign-test p-values are exact and not rounded: Holm multiplies them, and
    a rounded p can move a comparison across alpha.
    """
    delta, group = _paired(per_a, per_b, metric, key, group_key)
    n = len(delta)
    if n == 0:
        return {"metric": metric, "n": 0, "n_groups": 0, "mean_delta": 0.0,
                "direction": "", "both_tests": False}
    _keys, sums, cnts = _cluster_arrays(delta, group)
    boots = _cluster_boot(sums, cnts, n_boot, seed)
    md = float(sums.sum() / cnts.sum())
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    if md >= 0:
        p_boot = 2.0 * float((boots <= 0).mean())
    else:
        p_boot = 2.0 * float((boots >= 0).mean())
    d = np.array([delta[o] for o in sorted(delta)])
    pos = int((d > _EPS).sum())
    neg = int((d < -_EPS).sum())
    g = group_sign_test(per_a, per_b, metric, key=key, group_key=group_key)
    ci_excl = bool(lo > 0 or hi < 0)
    way = direction(float(lo), float(hi), g["wins"], g["losses"])
    return {"metric": metric, "n": n, "n_groups": len(sums),
            "mean_delta": round(md, 4),
            "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4),
            "ci_excludes_0": ci_excl,
            "p_bootstrap": round(min(1.0, p_boot), 4),
            "group_wins": g["wins"], "group_losses": g["losses"], "group_ties": g["ties"],
            "p_sign_groups": g["p"],
            "wins": pos, "losses": neg, "ties": n - pos - neg,
            "p_sign_ontologies": sign_test_p(pos, neg),
            "direction": way,
            "both_tests": bool(way and g["p"] < alpha)}


def holm(pvals):
    """Holm step-down adjusted p-values; a list gives a list, a dict a dict."""
    if isinstance(pvals, dict):
        keys = list(pvals)
        return dict(zip(keys, holm([pvals[k] for k in keys])))
    p = [float(x) for x in pvals]
    m = len(p)
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda j: (p[j], j))):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def load_per(results_dir: Path, backend_file: str) -> list[dict]:
    """Load the per_ontology list from a stored <backend>.json."""
    d = json.loads((results_dir / backend_file).read_text(encoding="utf-8"))
    return d.get("per_ontology", d.get("evaluation", []))


def ci_table(results_dir: Path, backends: list[str], metric: str = "map",
             **kw) -> list[dict]:
    """Bootstrap CI of `metric` for each backend json in `backends`."""
    rows = []
    for bf in backends:
        p = results_dir / bf
        if not p.is_file():
            continue
        per = load_per(results_dir, bf)
        ci = bootstrap_ci(per, metric, **kw)
        ci["backend"] = bf[:-5]
        rows.append(ci)
    rows.sort(key=lambda r: r["mean"], reverse=True)
    return rows
