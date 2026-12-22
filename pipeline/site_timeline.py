"""The site's Timeline page: WOP papers over the years and, from the dates
table on, the dataset's ontologies over the years.

The WOP charts read the curated record of the Workshop on Ontology Design and
Patterns papers (scholar/input/wop.csv), the foundational papers
(scholar/input/main_papers.csv) and the committed mapping from the names the
papers give to the patterns they mean (scholar/input/wop_odp_names.csv); which of
those patterns the dataset reuses is read from the release when the site is built.
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

from site_stats import read_csv  # noqa: F401 - one CSV reader for the site's modules

MAIN_TYPES = ("ODP", "Ontology", "Other")
OTHER_TYPES = "other types"
NOT_REUSE = "own pattern"          # wop_odp_names.csv basis: the paper's own pattern


def normalise(name: str) -> str:
    """A name as the mapping looks it up: lower case, letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def read_mapping(path: Path) -> dict[str, str | None]:
    """Normalised raw name -> the pattern stem it names, reused or not: whether a
    kept ontology reuses it is read from the release (named_patterns). "" for a
    name that names no pattern of the libraries (shown as text); None for a
    paper's own pattern, which is not a mention of reuse."""
    with open(path, encoding="utf-8", newline="") as fh:
        return {normalise(r["raw_name"]): (None if r["basis"] == NOT_REUSE else r["pattern"])
                for r in csv.DictReader(fh)}


def _year(r: dict) -> int | None:
    try:
        return int(str(r.get("year", "")).strip())
    except ValueError:
        return None


def _names(r: dict) -> list[str]:
    return [n.strip() for n in (r.get("ODP resued names") or "").split(",") if n.strip()]


def papers_per_year(rows: list[dict]) -> list[dict]:
    """Papers per year, from the first year to the last: the number, the
    number by type (ODP, Ontology, Other, the rarer types together), and those
    reporting reuse ("ODP reused?" TRUE). A year without papers is a gap."""
    years = [y for y in map(_year, rows) if y is not None]
    if not years:
        return []
    by_year: dict[int, list[dict]] = {}
    for r in rows:
        y = _year(r)
        if y is not None:
            by_year.setdefault(y, []).append(r)
    out = []
    for y in range(min(years), max(years) + 1):
        rs = by_year.get(y, [])
        types = Counter(r.get("Type", "").strip() if r.get("Type", "").strip() in MAIN_TYPES
                        else OTHER_TYPES for r in rs)
        out.append({"year": y, "n": len(rs),
                    "types": {t: types.get(t, 0) for t in (*MAIN_TYPES, OTHER_TYPES)},
                    "reuse": sum(1 for r in rs if (r.get("ODP reused?") or "").strip().upper() == "TRUE"),
                    "gap": not rs})
    return out


def named_patterns(rows: list[dict], mapping: dict[str, str | None], stems: set[str]) -> dict:
    """The ODPs the papers name as reused, by year. A mention counts as mapped
    when the mapping leads to one of ``stems`` (the patterns the site draws);
    every other mention of reuse is listed by name; a paper's own pattern is
    not a mention of reuse."""
    cells: Counter = Counter()
    unmatched, n_mentions = [], 0
    for r in rows:
        y = _year(r)
        for name in _names(r):
            pattern = mapping.get(normalise(name), "")
            if pattern is None:
                continue
            n_mentions += 1
            if pattern and pattern in stems:
                cells[(y, pattern)] += 1
            else:
                unmatched.append({"year": y, "name": name})
    return {"n_mentions": n_mentions, "n_mapped": sum(cells.values()),
            "n_patterns": len({p for _, p in cells}),
            "cells": [{"year": y, "pattern": p, "n": n} for (y, p), n in sorted(cells.items())],
            "unmatched": unmatched}


def foundational(rows: list[dict]) -> list[dict]:
    """The foundational ODP papers (main_papers.csv), oldest first."""
    return sorted(({"year": _year(r), "title": (r.get("title") or "").strip(),
                    "link": (r.get("pdf_link") or "").strip()} for r in rows),
                  key=lambda r: (r["year"] or 0, r["title"]))


def wop_payload(scholar: Path, stems: set[str]) -> dict:
    """Everything the WOP charts draw."""
    scholar = Path(scholar)
    wop = read_csv(scholar / "wop.csv")
    return {"n_papers": len(wop),
            "years": papers_per_year(wop),
            "named": named_patterns(wop, read_mapping(scholar / "wop_odp_names.csv"), stems),
            "foundational": foundational(read_csv(scholar / "main_papers.csv")),
            "source": "scholar/input/wop.csv"}


# ---------------------------------------------------------------- dataset dates

FIRST_YEAR_SOURCES = ("github", "noOBO")     # DOS-DP: creation years not collected
VERSION_SOURCES = ("github", "noOBO", "OBO")


def _year_of(date: str) -> int | None:
    try:
        return int((date or "")[:4])
    except ValueError:
        return None


def dates_payload(dates: list[dict], kept: list[dict], pairs: dict[str, list[dict]],
                  top: int = 12) -> dict:
    """The dataset charts of the Timeline page, from the dates table.

    A kept file is matched to its dates row by (dataset, ontology_id,
    content_sha256): a file without a row, or whose content changed since its
    row was collected, counts as "not yet dated" (a release can come before the
    collector is run again); a row without a date counts as "unknown"."""
    rows = {(r["dataset"], r["ontology_id"], r.get("content_sha256", "")): r for r in dates}

    def tally(sources, field):
        out = {}
        for ds in sources:
            years: Counter = Counter()
            unknown = not_yet = 0
            for k in kept:
                if k["dataset"] != ds:
                    continue
                r = rows.get((ds, k["ontology_id"], k.get("content_sha256", "")))
                if r is None:
                    not_yet += 1
                elif _year_of(r.get(field, "")) is None:
                    unknown += 1
                else:
                    years[_year_of(r[field])] += 1
            out[ds] = {"years": [{"year": y, "n": years[y]} for y in sorted(years)],
                       "unknown": unknown, "not_yet_dated": not_yet}
        return out

    # reuse per pattern over the years the ontologies first appeared
    first = {}
    for k in kept:
        r = rows.get((k["dataset"], k["ontology_id"], k.get("content_sha256", "")))
        if r is not None and _year_of(r.get("first_date", "")) is not None:
            first[(k["dataset"], k["ontology_id"])] = _year_of(r["first_date"])
    reusers: Counter = Counter()
    for ds in FIRST_YEAR_SOURCES:
        for p in {(r["ontology_id"], r["pattern"]) for r in pairs.get(ds, [])}:
            reusers[p[1]] += 1
    top_patterns = [p for p, _ in sorted(reusers.items(), key=lambda kv: (-kv[1], kv[0]))[:top]]
    cells: dict[tuple, Counter] = {}
    not_placed = {ds: 0 for ds in FIRST_YEAR_SOURCES}    # reuses by ontologies without a first date
    for ds in FIRST_YEAR_SOURCES:
        for oid, pattern in sorted({(r["ontology_id"], r["pattern"]) for r in pairs.get(ds, [])}):
            if pattern not in top_patterns:
                continue
            y = first.get((ds, oid))
            if y is None:
                not_placed[ds] += 1
            else:
                cells.setdefault((pattern, y), Counter())[ds] += 1
    # what the first dates rest on (first_basis), and how many of those taken from the
    # oldest commit under the file's path reached that path through a rename in that
    # commit (first_commit_renamed: flagged, not followed; empty when it does not say)
    basis = {ds: Counter() for ds in FIRST_YEAR_SOURCES}
    renamed: Counter = Counter()
    for k in kept:
        r = rows.get((k["dataset"], k["ontology_id"], k.get("content_sha256", "")))
        if r is None or k["dataset"] not in basis:
            continue
        basis[k["dataset"]][r.get("first_basis") or "none"] += 1
        if r.get("first_basis") == "github_first_commit":
            renamed[r.get("first_commit_renamed") or "unknown"] += 1
    collected = sorted({r.get("collected_at", "") for r in dates if r.get("collected_at")})
    return {"collected_at": collected[-1] if collected else "", "in_release": False,
            "first_year": tally(FIRST_YEAR_SOURCES, "first_date"),
            "first_basis": {ds: dict(sorted(c.items())) for ds, c in basis.items()},
            "renamed": {k: renamed.get(k, 0) for k in ("yes", "no", "unknown")},
            "version_year": tally(VERSION_SOURCES, "version_date"),
            "reuse_by_year": {"patterns": top_patterns, "not_placed": not_placed,
                              "cells": [{"pattern": p, "year": y, "github": c.get("github", 0),
                                         "noOBO": c.get("noOBO", 0)}
                                        for (p, y), c in sorted(cells.items(), key=lambda kv: (
                                            top_patterns.index(kv[0][0]), kv[0][1]))]}}


LABEL = {"github": "GitHub", "noOBO": "Paper &amp; Repository", "OBO": "DOS-DP"}
CAVEAT = ("A first-commit year says when the file first appeared under its current path, "
          "not when the pattern was added to it.")


def _unknown(tally: dict) -> str:
    return "; ".join(f"{LABEL[ds]}: {v['unknown']:,} unknown"
                     + (f" and {v['not_yet_dated']:,} not yet dated" if v["not_yet_dated"] else "")
                     for ds, v in tally.items())


def _year_table(tally: dict) -> str:
    from site_stats import _table
    years = sorted({y["year"] for v in tally.values() for y in v["years"]})
    n = {ds: {y["year"]: y["n"] for y in v["years"]} for ds, v in tally.items()}
    return _table(["Year"] + [LABEL[ds] for ds in tally],
                  [[y] + [n[ds].get(y, 0) for ds in tally] for y in years])


def dates_section(ctx: dict) -> str:
    """The dataset's ontologies over time: first years, version dates, reuse."""
    from site_stats import _table, chart, count_word, count_words, numbers, source
    d = ctx.get("dates") or {}
    if not d.get("collected_at"):
        return ("## The dataset's ontologies over time\n\n"
                "The dates of this release's ontologies have not been collected yet.\n")
    src = "data/timeline.json"
    fy, vy, rb = d["first_year"], d["version_year"], d["reuse_by_year"]
    n_kept = sum(sum(y["n"] for y in v["years"]) + v["unknown"] + v["not_yet_dated"] for v in vy.values())
    not_yet = sum(v["not_yet_dated"] for v in vy.values())
    not_yet_text = (f" {count_word(not_yet, start=True)} kept file{'s' if not_yet != 1 else ''} of this release "
                    f"{'are' if not_yet != 1 else 'is'} not yet dated: the table was collected before "
                    f"{'they were' if not_yet != 1 else 'it was'} added or changed." if not_yet else "")
    version = ctx.get("release_tag") or ctx.get("version", "")
    cells = [[c["pattern"], c["year"], c["github"], c["noOBO"]] for c in rb["cells"]]
    n_out = sum((rb.get("not_placed") or {}).values())
    not_placed_text = (f" {count_word(n_out, start=True)} "
                       + ("reuses by ontologies without a first date are" if n_out != 1 else
                          "reuse by an ontology without a first date is") + " not shown." if n_out else "")
    # Paper & Repository files with neither a paper year nor a date written in the file:
    # dated from GitHub when served from there (github_first_commit), else undated (none)
    basis = (d.get("first_basis") or {}).get("noOBO") or {}
    k, u = basis.get("github_first_commit", 0), basis.get("none", 0)
    w_ku, w_k, w_u = count_words(k + u, k, u, start=True)
    neither = (f" {w_ku} Paper &amp; Repository "
               f"file{'s have' if k + u != 1 else ' has'} neither")
    served = "served from GitHub and dated as GitHub files are"
    if k and u:
        fallback_text = (f"{neither}: {w_k} {'are' if k != 1 else 'is'} {served}, and "
                         f"{w_u} {'have' if u != 1 else 'has'} no first date.")
    elif k:
        fallback_text = f"{neither}; {'they are' if k != 1 else 'it is'} {served}."
    elif u:
        fallback_text = f"{neither}; {'they have' if u != 1 else 'it has'} no first date."
    else:
        fallback_text = ""
    rn = d.get("renamed") or {}
    n_ren, n_unk = rn.get("yes", 0), rn.get("unknown", 0)
    w_ren, w_dated, w_unk = count_words(n_ren, n_ren + rn.get("no", 0) + n_unk, n_unk, start=True)
    renamed_text = (f" {w_ren} of the {w_dated} "
                    f"files dated by their oldest commit "
                    f"reached {'their' if n_ren != 1 else 'its'} current path through a rename, so "
                    f"{'they' if n_ren != 1 else 'it'} can be older than the year shown"
                    + (f"; for {w_unk} the commit does not say" if n_unk else "") + "."
                    if n_ren else "")
    return f"""## The dataset's ontologies over time

When the {n_kept:,} kept ontologies of release **{version}** first appeared, and the
date of the version the dataset holds. The dates come from
`pipeline/out/dates/ontology_dates.csv`, collected on {d['collected_at']}; the table is
not yet part of a release.{not_yet_text}

### The year they first appeared

GitHub counts the year of the oldest commit under the file's current path. Paper &amp;
Repository counts the year of the paper that presents the ontology, else the earliest
date written in the file (`scholar/input/pr_years.csv`).{fallback_text} A paper can
appear after the file it presents, so a first year can be later than the version date
below. DOS-DP is left out: the creation years of its ontologies were not collected, and
a year such as the Gene Ontology's would suggest that its patterns were in use that early.
{CAVEAT}{renamed_text}

{chart('first-year', 'dates.first_year', src)}

{source("`pipeline/out/dates/ontology_dates.csv` (`first_date`, `first_basis`).")}

Without a first date: {_unknown(fy)}.

{numbers(_year_table(fy))}
### The date of the version in the dataset

GitHub: the newest commit that changed the file, as of the commit the release pinned
(on the default branch when that commit is gone). Paper &amp; Repository: the same for a
file served from GitHub, else a date in the source URL, else the latest date written in
the file. DOS-DP: the release date in the source URL.

{chart('version-date', 'dates.version_year', src)}

{source("`pipeline/out/dates/ontology_dates.csv` (`version_date`, `version_basis`).")}

Without a version date: {_unknown(vy)}.

{numbers(_year_table(vy))}
### Reuse per pattern over time

The {len(rb['patterns'])} patterns reused by the most GitHub and Paper &amp; Repository
ontologies, by the year each ontology first appeared; each cell counts ontologies, per
source. {CAVEAT}{not_placed_text}

{chart('reuse-year', 'dates.reuse_by_year', src)}

{source("`pipeline/out/dates/ontology_dates.csv` (`first_date`) and the release's `views/*-reuse/pairs.csv`.")}

{numbers(_table(["Pattern", "Year", "GitHub", "Paper &amp; Repository"], cells))}
"""


# ---------------------------------------------------------------- the page

def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def page_timeline(ctx: dict) -> str:
    from site_stats import _table, chart, numbers, source
    w = ctx["wop"]
    years, named = w["years"], w["named"]
    gaps = [str(y["year"]) for y in years if y["gap"]]
    first, last = (years[0]["year"], years[-1]["year"]) if years else ("", "")
    total_reuse = sum(y["reuse"] for y in years)
    year_rows = [[y["year"], y["n"], y["types"]["ODP"], y["types"]["Ontology"], y["types"]["Other"],
                  y["types"]["other types"], y["reuse"]] for y in years]
    gap_text = (f" The record lists no papers for {_join(gaps)}; the chart leaves "
                f"{'those years' if len(gaps) > 1 else 'that year'} empty." if gaps else "")
    unmatched = "; ".join(f"{u['name']} ({u['year']})" for u in named["unmatched"])
    found = "\n".join(f"- {f['year']} · [{f['title']}]({f['link']})" if f["link"] else
                      f"- {f['year']} · {f['title']}" for f in w["foundational"])
    src = "data/timeline.json"
    return f"""# Timeline

When papers on ontology design patterns appeared at the Workshop on Ontology Design
and Patterns (WOP), which patterns they name as reused, and when the dataset's own
ontologies first appeared. The dataset's figures on this page are those of release
**{ctx.get('release_tag') or ctx.get('version', '')}**.

## WOP papers per year

The {w['n_papers']:,} papers of WOP {first}–{last}, by type, as recorded by hand while
screening the proceedings for reuse.{gap_text}

{chart('wop-years', 'wop.years', src)}

{source("`scholar/input/wop.csv` (`year`, `Type`).")}

{numbers(_table(["Year", "Papers", "ODP", "Ontology", "Other", "Other types", "Reporting reuse"], year_rows))}
## Papers that report reusing a pattern

{total_reuse:,} of the {w['n_papers']:,} papers report reusing an ontology design
pattern. The bars count them per year; the line gives their share of that year's
papers.

{chart('wop-reuse', 'wop.years', src)}

{source("`scholar/input/wop.csv` (`ODP reused?`).")}

## The patterns the papers name

{named['n_mapped']:,} of the {named['n_mentions']:,} mentions of a reused pattern name one
of the patterns that the dataset's GitHub and Paper &amp; Repository ontologies reuse —
{named['n_patterns']:,} different patterns. Each links to the [Patterns](patterns.md)
page. A paper's own new pattern is not counted as reuse.

{chart('wop-names', 'wop.named', src)}

{source("`scholar/input/wop.csv` (`ODP resued names`), matched to patterns by `scholar/input/wop_odp_names.csv`.")}

{"Names that match none of those patterns: " + unmatched + "." if unmatched else ""}

{dates_section(ctx)}
## Foundational papers

Foundational papers on ontology design patterns, as recorded in
`scholar/input/main_papers.csv`:

{found}
"""
