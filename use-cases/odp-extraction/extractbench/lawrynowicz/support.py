"""The minimum support of the cross-corpus fit, by the paper's rule (review C-1).

Ławrynowicz et al., SWJ 9(4) 2018, §5.2 (p.13): "An experiment with a minimal
support of 4 forests (i.e., 1% of 331 non-empty forests) ...".  The published
rule is a fraction of the *non-empty* forests of the mined population, and 4
is what it gave on that corpus.  So the support is

    min_support = ceil(pct / 100 * number of non-empty forests),  pct = 1

recomputed for every population (7 on v1.4.0, with 668 non-empty forests of
685).  The single-ontology run of the paper (p.11) uses the same "relative
support threshold of 1%".

A rule that yields less than 2 is refused: at support 1 every subtree of every
axiom is "frequent", which is no regularity across ontologies and makes the
search space explode.  Such a population (fewer than 101 non-empty forests at
1%) is a preview; pass an absolute support for it, which is recorded as such.

An absolute support (for example 4, the paper's value on its own corpus) is a
sensitivity setting and its rows are labelled (``--row-suffix :support4``).
"""

from __future__ import annotations

import math


def min_support_from_rule(forests, pct: float = 1.0,
                          absolute: int | None = None) -> dict:
    """The support to mine with, and what it was derived from.

    ``forests``: one list of axiom trees per ontology of the fit population.
    """
    n_forests = len(forests)
    n_nonempty = sum(1 for f in forests if len(f))
    if absolute is not None:
        return {"support_rule": "absolute", "support_pct": None,
                "n_forests": n_forests, "n_nonempty_forests": n_nonempty,
                "min_support": int(absolute)}
    support = math.ceil(pct / 100.0 * n_nonempty - 1e-9)
    if support < 2:
        raise ValueError(
            f"{pct}% of {n_nonempty} non-empty forests gives a minimum support "
            f"of {support}: every subtree would be frequent. The population is "
            f"too small for the paper's rule; pass --law-min-support N for a "
            f"preview (it is recorded as an absolute support)")
    return {"support_rule": "pct", "support_pct": float(pct),
            "n_forests": n_forests, "n_nonempty_forests": n_nonempty,
            "min_support": support}
