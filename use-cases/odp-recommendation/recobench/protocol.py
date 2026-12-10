"""
recobench.protocol
==================

Grouped, repeated k-fold cross-validation (default 5 folds x 5 repeats).

* ``grouped_kfold`` assigns whole groups to folds: in every repeat the groups
  are shuffled with a seeded generator (``random.Random`` seeded with a string,
  so the result does not depend on PYTHONHASHSEED or the platform), stably
  sorted by size (largest first) and each is placed in the currently smallest
  fold. Every ontology is tested exactly once per repeat; no group is ever on
  both sides of a split.
* The fold assignment is written once (``folds_<version>.csv``: ontology_id,
  group, repeat, fold), published with the release, and read back by every
  later run, so all recommenders and all reruns share identical splits.
* ``evaluate_folds`` fits a fresh recommender per (repeat, fold), scores each
  test ontology, and reports per ontology the mean of each metric over the
  repeats (plus the per-repeat MAP), so each ontology counts once.

Masking modes (what the recommender sees):
  ``query``  test ontology masked, training ontologies unmasked (headline:
             a new ontology that has not yet reused any pattern);
  ``none``   nothing masked (sensitivity check);
  ``both``   test and training ontologies masked (stricter sensitivity check).
The test ontology is always handed over with an empty ``gt_stems``.
"""
from __future__ import annotations

import csv
import random
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from .core import KS, Ontology, aggregate, ranking_metrics

MASK_MODES = ("query", "none", "both")


@dataclass(frozen=True)
class FoldRow:
    ontology_id: str
    group: str
    repeat: int
    fold: int


def grouped_kfold(ids: list[str], groups: dict[str, str], k: int = 5,
                  repeats: int = 5, seed: int = 0) -> list[FoldRow]:
    ids = sorted(ids)
    size: dict[str, int] = defaultdict(int)
    for i in ids:
        size[groups[i]] += 1
    keys = sorted(size)
    if len(keys) < k:
        raise ValueError(f"{len(keys)} groups cannot fill {k} folds")
    rows: list[FoldRow] = []
    for rep in range(repeats):
        order = list(keys)
        random.Random(f"grouped-kfold|seed={seed}|repeat={rep}").shuffle(order)
        order.sort(key=lambda g: -size[g])          # stable: ties keep shuffle
        load = [0] * k
        fold_of: dict[str, int] = {}
        for g in order:
            f = min(range(k), key=lambda j: (load[j], j))
            fold_of[g] = f
            load[f] += size[g]
        rows += [FoldRow(i, groups[i], rep, fold_of[groups[i]]) for i in ids]
    return rows


def write_folds(path: Path | str, rows: list[FoldRow]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ontology_id", "group", "repeat", "fold"])
        for r in sorted(rows, key=lambda r: (r.repeat, r.ontology_id)):
            w.writerow([r.ontology_id, r.group, r.repeat, r.fold])


def read_folds(path: Path | str) -> list[FoldRow]:
    with Path(path).open(encoding="utf-8", newline="") as fh:
        rows = [FoldRow(r["ontology_id"], r["group"], int(r["repeat"]), int(r["fold"]))
                for r in csv.DictReader(fh)]
    return sorted(rows, key=lambda r: (r.repeat, r.ontology_id))


def validate_folds(rows: list[FoldRow], ids: list[str]) -> None:
    """The fold file must cover exactly ``ids``, once per repeat, whole groups."""
    reps = sorted({r.repeat for r in rows})
    for rep in reps:
        got = [r.ontology_id for r in rows if r.repeat == rep]
        if len(got) != len(set(got)):
            raise ValueError(f"repeat {rep}: an ontology appears twice")
        if set(got) != set(ids):
            extra, lost = set(got) - set(ids), set(ids) - set(got)
            raise ValueError(
                f"fold file does not match the population (repeat {rep}): "
                f"{len(lost)} missing e.g. {sorted(lost)[:5]}, "
                f"{len(extra)} extra e.g. {sorted(extra)[:5]}")
        gf = defaultdict(set)
        for r in rows:
            if r.repeat == rep:
                gf[r.group].add(r.fold)
        split = [g for g, f in gf.items() if len(f) > 1]
        if split:
            raise ValueError(f"repeat {rep}: groups split across folds: {split[:5]}")


def iter_splits(rows: list[FoldRow]) -> Iterator[tuple[int, int, list[str], list[str]]]:
    by_rep: dict[int, list[FoldRow]] = defaultdict(list)
    for r in rows:
        by_rep[r.repeat].append(r)
    for rep in sorted(by_rep):
        rr = by_rep[rep]
        for fold in sorted({r.fold for r in rr}):
            test = sorted(r.ontology_id for r in rr if r.fold == fold)
            train = sorted(r.ontology_id for r in rr if r.fold != fold)
            yield rep, fold, train, test


def views(onts: list[Ontology], mask: str) -> tuple[dict, dict]:
    """(training views, test views) of the ontologies for a masking mode."""
    if mask not in MASK_MODES:
        raise ValueError(f"mask must be one of {MASK_MODES}, got {mask!r}")

    def masked(o: Ontology) -> Ontology:
        return replace(o, tokens=set(o.tokens_masked), text=o.text_masked)

    train = {o.name: (masked(o) if mask == "both" else o) for o in onts}
    test = {o.name: replace(masked(o) if mask in ("query", "both") else o,
                            gt_stems=set()) for o in onts}
    return train, test


def _run_split(make: Callable, rep: int, train: list[Ontology], test: list[Ontology],
               catalog: list[str], top_n: int) -> dict[str, list[str]]:
    rec = make(rep)
    rec.fit(train, catalog)
    return {t.name: [s for s in rec.recommend(t, top_n=top_n) if s][:top_n]
            for t in test}


def evaluate_folds(make: Callable[[int], object], onts: list[Ontology],
                   rows: list[FoldRow], catalog: list[str], mask: str = "query",
                   top_n: int = 10, ks: tuple[int, ...] = KS, n_jobs: int = 1
                   ) -> tuple[dict, list[dict]]:
    """Fit ``make(repeat)`` on every training fold; score every test ontology.

    ``n_jobs > 1`` runs the (repeat, fold) splits in worker processes; ``make``
    must then be picklable (a module-level function or a functools.partial).
    The workers are spawned on every platform, never forked: the driver may
    have loaded torch (and CUDA) before, which a forked child must not inherit.
    """
    by_name = {o.name: o for o in onts}
    group_of = {r.ontology_id: r.group for r in rows}
    trv, tev = views(onts, mask)
    splits = list(iter_splits(rows))
    ranked: dict[str, dict[int, list[str]]] = defaultdict(dict)
    if n_jobs > 1 and len(splits) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=n_jobs,
                                 mp_context=multiprocessing.get_context("spawn")) as ex:
            futs = [(rep, ex.submit(_run_split, make, rep, [trv[i] for i in tr],
                                    [tev[i] for i in te], catalog, top_n))
                    for rep, _f, tr, te in splits]
            for rep, fut in futs:
                for name, rk in fut.result().items():
                    ranked[name][rep] = rk
    else:
        for rep, _f, tr, te in splits:
            out = _run_split(make, rep, [trv[i] for i in tr], [tev[i] for i in te],
                             catalog, top_n)
            for name, rk in out.items():
                ranked[name][rep] = rk

    reps = sorted({r.repeat for r in rows})
    per: list[dict] = []
    for name in sorted(ranked):
        ms = [ranking_metrics(ranked[name][rep], by_name[name].gt_stems, ks=ks)
              for rep in reps]
        row: dict = {"ontology": name, "group": group_of.get(name, ""),
                     "truth": ";".join(sorted(by_name[name].gt_stems))}
        for key in ms[0]:
            row[key] = round(float(np.mean([m[key] for m in ms])), 6)
        row["map_by_repeat"] = [round(m["map"], 6) for m in ms]
        row["top_by_repeat"] = [";".join(ranked[name][rep]) for rep in reps]
        per.append(row)
    agg = aggregate([{k: v for k, v in r.items() if isinstance(v, (int, float))
                      and not isinstance(v, bool)} for r in per])
    agg["map_by_repeat"] = [round(float(np.mean([r["map_by_repeat"][i] for r in per])), 4)
                            for i in range(len(reps))]
    agg["n_groups"] = len({r["group"] for r in per})
    agg["mask"] = mask
    return agg, per
