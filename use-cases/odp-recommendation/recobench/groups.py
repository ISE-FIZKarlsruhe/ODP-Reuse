"""
recobench.groups
================

Cross-validation groups. Ontologies that share a source must fall on the same
side of every split, or a similarity-based recommender is scored on copies of
its own training data (review item M10: 56 of 89 test ontologies of the
original split had a same-repository sibling in training).

* GitHub: one group per repository (``owner/repo``), from a provenance CSV.
* Paper & Repository: one group per curated family/project
  (``groups/noOBO_families.csv``).
* Either way, groups linked by a near-duplicate pair are merged (union-find),
  because forks and mirrors live in different repositories and the gate's G3
  removes only byte-identical files.

Near-duplicate: Jaccard >= ``threshold`` (default 0.9) between the gate WIDE
entity sets (built-ins removed), or between the raw token bags. The first
catches forks that keep the IRIs; the second catches copies that re-mint them
under a new namespace.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

GROUP_COLUMNS = ("repository", "repo", "owner_repo", "group", "family", "project")


def read_groups_csv(path: Path | str, ids: Iterable[str] | None = None,
                    id_col: str = "ontology_id", group_col: str | None = None,
                    missing: str = "error", dataset: str | None = None) -> dict[str, str]:
    """ontology_id -> lower-cased group key.

    The group column is ``group_col`` if given, else the first of
    ``repository, repo, owner_repo, group, family, project`` present, else
    ``owner`` + ``/`` + ``repo``. With ``ids``, every id must be present unless
    ``missing='singleton'`` (each missing id becomes its own group). With
    ``dataset``, a file that has a ``dataset`` column (``provenance.csv``) is
    read for that dataset's rows only.
    """
    with Path(path).open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    cols = set(rows[0]) if rows else set()
    if dataset is not None and "dataset" in cols:
        rows = [r for r in rows if (r.get("dataset") or "").strip() == dataset]
    if group_col is None:
        if {"owner", "repo"} <= cols and "repository" not in cols:
            group_col = "owner+repo"
        else:
            group_col = next((c for c in GROUP_COLUMNS if c in cols), None)
    if group_col is None:
        raise ValueError(f"{path}: no group column among {sorted(cols)}")
    out: dict[str, str] = {}
    for r in rows:
        oid = (r.get(id_col) or "").strip()
        if not oid:
            continue
        if group_col == "owner+repo":
            g = f"{r['owner'].strip()}/{r['repo'].strip()}"
        else:
            g = (r.get(group_col) or "").strip()
        if g:
            out[oid] = g.lower()
    if ids is not None:
        ids = list(ids)
        lost = [i for i in ids if i not in out]
        if lost and missing != "singleton":
            raise ValueError(f"{path}: {len(lost)} ontologies have no group: {lost[:10]}")
        out = {i: out.get(i, f"singleton:{i}") for i in ids}
    return out


def jaccard(a, b) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter) if inter else 0.0


@dataclass(frozen=True)
class NearDup:
    a: str
    b: str
    entity_jaccard: float
    token_jaccard: float


def near_duplicate_pairs(onts, threshold: float = 0.9) -> list[NearDup]:
    """All pairs whose entity sets or raw token bags have Jaccard >= threshold."""
    items = sorted(onts, key=lambda o: o.name)
    out: list[NearDup] = []
    for i, x in enumerate(items):
        ex, tx = x.entities, x.tokens
        for y in items[i + 1:]:
            ey, ty = y.entities, y.tokens
            # Jaccard >= t needs min/max size >= t: skip hopeless pairs cheaply
            ok_e = ex and ey and min(len(ex), len(ey)) >= threshold * max(len(ex), len(ey))
            ok_t = tx and ty and min(len(tx), len(ty)) >= threshold * max(len(tx), len(ty))
            if not (ok_e or ok_t):
                continue
            je = jaccard(ex, ey) if ok_e else 0.0
            jt = jaccard(tx, ty) if ok_t else 0.0
            if je >= threshold or jt >= threshold:
                out.append(NearDup(x.name, y.name, round(je, 4), round(jt, 4)))
    return out


def merge_groups(base: dict[str, str], pairs: Iterable[NearDup]) -> dict[str, str]:
    """Connected components of 'same base group OR near-duplicate pair'.

    The key of a merged group is the smallest base key it contains.
    """
    parent = {g: g for g in set(base.values())}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        if p.a not in base or p.b not in base:
            continue
        ra, rb = find(base[p.a]), find(base[p.b])
        if ra != rb:
            lo, hi = sorted((ra, rb))
            parent[hi] = lo
    return {oid: find(g) for oid, g in base.items()}


def group_report(base: dict[str, str], merged: dict[str, str],
                 pairs: list[NearDup]) -> dict:
    inside = sum(1 for p in pairs if base.get(p.a) == base.get(p.b))
    members = defaultdict(set)
    for oid, g in base.items():
        members[merged[oid]].add(g)
    sizes = defaultdict(int)
    for g in merged.values():
        sizes[g] += 1
    return {
        "n_ontologies": len(base),
        "n_base_groups": len(set(base.values())),
        "n_groups": len(set(merged.values())),
        "n_near_duplicate_pairs": len(pairs),
        "n_pairs_within_group": inside,
        "n_pairs_across_groups": len(pairs) - inside,
        "n_base_groups_merged": sum(len(v) for v in members.values() if len(v) > 1),
        "n_merged_groups_from_several": sum(1 for v in members.values() if len(v) > 1),
        "n_singleton_groups": sum(1 for v in sizes.values() if v == 1),
        "largest_groups": sorted(((n, g) for g, n in sizes.items()), reverse=True)[:10],
    }


def write_groups(path: Path | str, base: dict[str, str], merged: dict[str, str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ontology_id", "base_group", "group"])
        for oid in sorted(base):
            w.writerow([oid, base[oid], merged[oid]])


def write_pairs(path: Path | str, pairs: list[NearDup], base: dict[str, str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["a", "b", "entity_jaccard", "token_jaccard", "same_base_group"])
        for p in pairs:
            w.writerow([p.a, p.b, p.entity_jaccard, p.token_jaccard,
                        "yes" if base.get(p.a) == base.get(p.b) else "no"])


# ----------------------------------------------------------------------
# frozen groups of a release (tools/build_groups.py)
# ----------------------------------------------------------------------
# One file for both datasets, published with the use case and read by UC2
# (recobench.run --groups) and UC1 (score_uc1.py --groups), so that both use
# cases resample and split by the same groups.

FROZEN_COLUMNS = ("dataset", "ontology_id", "base_group", "group")


def is_frozen_groups_file(path: Path | str) -> bool:
    """Does ``path`` hold frozen groups (dataset, ontology_id, base_group, group)?"""
    with Path(path).open(encoding="utf-8", newline="") as fh:
        header = next(csv.reader(fh), [])
    return set(FROZEN_COLUMNS) <= {h.strip() for h in header}


def read_frozen_groups(path: Path | str, dataset: str, ids: Iterable[str]
                       ) -> tuple[dict[str, str], dict[str, str]]:
    """(base, merged) group of every id of ``dataset``; a missing id is an error."""
    with Path(path).open(encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["dataset"] == dataset]
    base = {r["ontology_id"]: r["base_group"] for r in rows}
    merged = {r["ontology_id"]: r["group"] for r in rows}
    ids = list(ids)
    lost = [i for i in ids if i not in merged]
    if lost:
        raise ValueError(f"{path}: {len(lost)} {dataset} ontologies have no group: {lost[:10]}")
    return {i: base[i] for i in ids}, {i: merged[i] for i in ids}


def check_frozen(base: dict[str, str], frozen: dict[str, str],
                 pairs: Iterable[NearDup]) -> None:
    """The frozen groups must be exactly what the data gives now: the base
    groups merged by the near-duplicate pairs found in the current features.
    A pair across frozen groups, or a merge no pair justifies, means the file
    was built from other data or another parser: rebuild it."""
    want = merge_groups(base, pairs)

    def partition(groups_of: dict[str, str]) -> set[frozenset]:
        members: dict[str, set] = defaultdict(set)
        for oid, g in groups_of.items():
            members[g].add(oid)
        return {frozenset(v) for v in members.values()}

    if partition(want) != partition(frozen):
        split = [(p.a, p.b) for p in pairs
                 if p.a in frozen and p.b in frozen and frozen[p.a] != frozen[p.b]]
        raise ValueError(
            "the frozen groups are stale: they differ from the base groups merged "
            f"by the near-duplicates of the current data ({len(split)} near-duplicate "
            f"pairs cross frozen groups, e.g. {split[:3]}); rebuild them with "
            "tools/build_groups.py")


def write_frozen(path: Path | str, rows: Iterable[dict]) -> None:
    """``rows``: dicts with FROZEN_COLUMNS, written in (dataset, id) order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(FROZEN_COLUMNS), lineterminator="\n")
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["dataset"], r["ontology_id"])):
            w.writerow({k: r[k] for k in FROZEN_COLUMNS})
