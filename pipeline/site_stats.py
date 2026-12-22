"""Descriptive statistics of the release for the site's Statistics page.

Every figure is computed from files of the release folder (MANIFEST.csv,
provenance.csv, views/, evidence/) and is kept apart by source: GitHub
(``github``), Paper & Repository (``noOBO``) and DOS-DP (``OBO``). The site
never pools the three, because DOS-DP's generated templates and very large
ontologies are not comparable with the other two.

The page follows the newest release. It reads no ``pipeline/out/rq_v*``
table: those are made by hand for the version the paper reports.
"""
from __future__ import annotations

import csv
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

SOURCES = ("github", "noOBO", "OBO")
SOURCE_LABEL = {"github": "GitHub", "noOBO": "Paper & Repository", "OBO": "DOS-DP"}
LICENCE_LABEL = {"NONE": "no licence found", "": "no licence found",
                 "NOASSERTION": "licence not determined"}
LIBRARY_LABEL = {"ODPA": "ODP portal (ODPA)", "ATTACHED": "attached by papers only"}
NOT_CATALOGUED = "not catalogued"
BATCH_LABEL = {"github_search_original": "original search",
               "paper_and_repository": "papers and repositories",
               "dosdp_obo": "DOS-DP releases"}


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def num(v) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def kept_rows(manifest: list[dict]) -> list[dict]:
    """The rows the gate keeps (an empty ``drop_reason``)."""
    return [r for r in manifest if not r.get("drop_reason")]


def licence_label(spdx: str) -> str:
    return LICENCE_LABEL.get((spdx or "").strip(), (spdx or "").strip())


def _key(r: dict) -> tuple[str, str]:
    return r["dataset"], r["ontology_id"]


def licences(kept: list[dict], provenance: list[dict], min_n: int = 3,
             max_labels: int = 8) -> dict[str, list[dict]]:
    """Kept files by licence, per source. In a source with more than
    ``max_labels`` licences, those held by fewer than ``min_n`` files are merged
    into one last row, "other licences (<how many>)"; a source with few
    licences shows them all."""
    prov = {_key(r): r for r in provenance}
    out = {}
    for ds in SOURCES:
        c = Counter(licence_label(prov[_key(r)].get("license_spdx", "")) if _key(r) in prov
                    else "no provenance row"
                    for r in kept if r["dataset"] == ds)
        cut = min_n if len(c) > max_labels else 0
        main = sorted(({"label": k, "n": n} for k, n in c.items() if n >= cut),
                      key=lambda r: (-r["n"], r["label"].lower()))
        rare = {k: n for k, n in c.items() if n < cut}
        if rare:
            main.append({"label": f"other licences ({len(rare)})", "n": sum(rare.values())})
        out[ds] = main
    return out


def upper_median(xs: list[int]) -> int:
    """The median as the release's dataset_statistics.csv takes it: for an even
    number of values, the upper of the two middle ones."""
    return sorted(xs)[len(xs) // 2] if xs else 0


def sizes(kept: list[dict]) -> dict[str, dict]:
    """Entities (the release's wide count) and triples of every kept file, per
    source, smallest first, with their medians (``upper_median``)."""
    files = {ds: [] for ds in SOURCES}
    for r in kept:
        if r["dataset"] in files:
            files[r["dataset"]].append({"id": r["ontology_id"], "entities": num(r.get("n_entities_wide")),
                                        "triples": num(r.get("n_triples"))})
    out = {}
    for ds, rows in files.items():
        rows.sort(key=lambda r: (r["entities"], r["id"]))
        out[ds] = {"files": rows, "median": {k: upper_median([r[k] for r in rows])
                                             for k in ("entities", "triples")}}
    return out


def patterns_per_ontology(ontologies: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """How many ontologies reuse k patterns (``n_gt_patterns`` of the views'
    ontologies.csv), per source."""
    out = {}
    for ds in SOURCES:
        c = Counter(num(r.get("n_gt_patterns")) for r in ontologies.get(ds, []))
        out[ds] = [{"k": k, "n": c[k]} for k in sorted(c)]
    return out


def coverage_bins(pairs: dict[str, list[dict]], width: int = 10) -> dict[str, list[dict]]:
    """Ontology-pattern pairs by ``coverage_pct``, in bins of ``width`` points;
    complete reuse (100 %) falls into the last bin."""
    edges = list(range(0, 100, width))
    out = {}
    for ds in SOURCES:
        n = [0] * len(edges)
        for r in pairs.get(ds, []):
            try:
                v = float(r.get("coverage_pct") or 0)
            except ValueError:
                v = 0.0
            n[min(int(v // width), len(edges) - 1)] += 1
        out[ds] = [{"lo": lo, "hi": lo + width, "n": n[i]} for i, lo in enumerate(edges)]
    return out


def co_reuse(pairs: dict[str, list[dict]], top: int = 12) -> dict[str, dict]:
    """Patterns reused together: how many ontologies reuse two or more
    patterns, and the pattern pairs that most often occur in one ontology."""
    out = {}
    for ds in SOURCES:
        by_onto: dict[str, set[str]] = defaultdict(set)
        for r in pairs.get(ds, []):
            by_onto[r["ontology_id"]].add(r["pattern"])
        c: Counter = Counter()
        for pats in by_onto.values():
            c.update(itertools.combinations(sorted(pats), 2))
        # never cut inside a group of ties: an alphabetical slice of equals would
        # read as "the most frequent"; the first group that does not fit is reported
        best, cut = [], None
        ranked = sorted(c.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
        for n, group in itertools.groupby(ranked, key=lambda kv: kv[1]):
            group = list(group)
            if len(best) + len(group) > top:
                cut = {"n": n, "pairs": len(group)}
                break
            best += group
        out[ds] = {"n_ontologies": len(by_onto),
                   "n_multi": sum(1 for v in by_onto.values() if len(v) >= 2),
                   "top_pairs": [{"a": a, "b": b, "n": n} for (a, b), n in best], "cut": cut}
    return out


def pattern_libraries(evidence: list[dict], catalogue: list[dict]) -> dict[str, str]:
    """Each catalogued pattern stem's library label: the stem is joined to the
    ontology IRI its file declares (evidence/pairs_evidence.csv, the first row
    of the stem) and that IRI to evidence/catalogue.csv. Stems without a
    catalogued IRI are absent ("not catalogued")."""
    from odpqual.gate import norm_iri
    lib_of: dict[str, str] = {}
    for r in catalogue:
        for i in (r.get("iris") or "").split(";"):
            if i.strip():
                lib_of.setdefault(i.strip(), r["library"])
    iri_of: dict[str, str] = {}
    for r in evidence:
        if r.get("file_ontology_iri"):
            iri_of.setdefault(r["pattern"], norm_iri(r["file_ontology_iri"]))
    return {stem: LIBRARY_LABEL.get(lib_of[iri], lib_of[iri]) for stem, iri in iri_of.items() if iri in lib_of}


def libraries(pairs: dict[str, list[dict]], evidence: list[dict],
              catalogue: list[dict]) -> dict[str, list[dict]]:
    """Where the reused patterns come from: distinct patterns per library and
    source. A pattern's stem is joined to the ontology IRI its file declares
    (evidence/pairs_evidence.csv) and that IRI to evidence/catalogue.csv. The
    evidence folder is extended in major versions only, so a pattern first
    reused in a minor version may be "not catalogued". DOS-DP templates
    declare no ontology IRI; their library is DOS-DP by source."""
    lib_of = pattern_libraries(evidence, catalogue)
    out = {}
    for ds in SOURCES:
        c: Counter = Counter()
        for stem in {r["pattern"] for r in pairs.get(ds, [])}:
            if ds == "OBO":
                c["DOS-DP"] += 1
                continue
            c[lib_of.get(stem, NOT_CATALOGUED)] += 1
        rows = sorted(({"library": k, "n": n} for k, n in c.items() if k != NOT_CATALOGUED),
                      key=lambda r: (-r["n"], r["library"]))
        if c[NOT_CATALOGUED]:
            rows.append({"library": NOT_CATALOGUED, "n": c[NOT_CATALOGUED]})
        out[ds] = rows
    return out


def repositories(kept: list[dict], provenance: list[dict], tops=(1, 5, 10)) -> dict:
    """How the kept GitHub files are spread over repositories and owners. The
    result names no repository and no owner: many owners are personal
    accounts, and the page shows the concentration, not who."""
    prov = {_key(r): r for r in provenance}
    repos: Counter = Counter(prov[_key(r)]["repository"] for r in kept
                             if r["dataset"] == "github" and prov.get(_key(r), {}).get("repository"))
    owners: Counter = Counter()
    for repo, n in repos.items():
        owners[repo.split("/", 1)[0].lower()] += n       # GitHub logins are case-insensitive
    n_files = sum(repos.values())
    fpr = Counter(repos.values())

    def share(c: Counter, t: int) -> float:
        return round(100.0 * sum(n for _, n in c.most_common(t)) / n_files, 1) if n_files else 0.0

    return {"n_files": n_files, "n_repos": len(repos), "n_owners": len(owners),
            "files_per_repo": [{"k": k, "n": fpr[k]} for k in sorted(fpr)],
            "top_share": [{"top": t, "repos_pct": share(repos, t), "owners_pct": share(owners, t)}
                          for t in tops]}


def discovery(kept: list[dict], provenance: list[dict]) -> dict[str, list[dict]]:
    """Kept files by when and how they were found: the original search, each
    harvest run, the paper additions, the DOS-DP releases (provenance.csv
    source_kind, harvest_run, retrieved_at)."""
    prov = {_key(r): r for r in provenance}
    groups: dict[tuple, list[str]] = defaultdict(list)
    for r in kept:
        p = prov.get(_key(r))
        if p is not None:
            groups[(r["dataset"], p.get("source_kind", ""), p.get("harvest_run", ""))].append(
                p.get("retrieved_at", ""))
    out: dict[str, list[dict]] = {ds: [] for ds in SOURCES}
    for (ds, kind, _run), dates in groups.items():
        first, last = min(dates), max(dates)
        label = f"harvest of {first}" if kind == "github_search_harvest" else BATCH_LABEL.get(kind, kind)
        if ds in out:
            out[ds].append({"batch": label, "first": first, "last": last, "n": len(dates)})
    for ds in out:
        out[ds].sort(key=lambda r: (r["first"], r["batch"]))
    return out


FORMAT_LABEL = {"xml": "RDF/XML", "turtle": "Turtle", "n3": "N3", "nt": "N-Triples", "json-ld": "JSON-LD",
                "trig": "TriG", "": "not read by the site build"}


def formats(viewer: dict) -> dict[str, list[dict]]:
    """The syntax each kept GitHub and Paper & Repository file has, as the site
    build parsed it (docs/data/viewer.json, pipeline/site_graphs.py), per source;
    files the build did not read (a licence without adaptations) come last."""
    out: dict[str, Counter] = {}
    for o in (viewer.get("ontologies") or {}).values():
        out.setdefault(o.get("dataset", ""), Counter())[FORMAT_LABEL.get(o.get("format", ""), o.get("format", ""))] += 1
    last = FORMAT_LABEL[""]
    return {ds: sorted(({"label": k, "n": n} for k, n in c.items()),
                       key=lambda r: (r["label"] == last, -r["n"], r["label"]))
            for ds, c in out.items() if ds in ("github", "noOBO")}


def release_version(release: Path) -> str:
    """The release's version (archive.json ``release_tag`` without the "v")."""
    meta = json.loads((Path(release) / "archive.json").read_text(encoding="utf-8"))
    return str(meta.get("release_tag", "")).lstrip("v")


def stats_payload(release: Path) -> dict:
    """Everything the Statistics page draws, from the release folder alone."""
    release = Path(release)
    kept = kept_rows(read_csv(release / "MANIFEST.csv"))
    prov = read_csv(release / "provenance.csv")
    onts = {ds: read_csv(release / "views" / f"{ds}-reuse" / "ontologies.csv") for ds in SOURCES}
    pairs = {ds: read_csv(release / "views" / f"{ds}-reuse" / "pairs.csv") for ds in SOURCES}
    return {
        "version": release_version(release),
        "licences": licences(kept, prov),
        "sizes": sizes(kept),
        "patterns_per_ontology": patterns_per_ontology(onts),
        "coverage": coverage_bins(pairs),
        "co_reuse": co_reuse(pairs),
        "libraries": libraries(pairs, read_csv(release / "evidence" / "pairs_evidence.csv"),
                               read_csv(release / "evidence" / "catalogue.csv")),
        "repositories": repositories(kept, prov),
        "discovery": discovery(kept, prov),
    }


# ---------------------------------------------------------------- the page

def _table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def numbers(table: str) -> str:
    """A collapsed "Numbers" box holding the figures a chart draws, so they can
    be read without JavaScript."""
    return '??? note "Numbers"\n\n' + "\n".join("    " + line for line in table.splitlines()) + "\n"


def chart(cid: str, key: str, src: str = "data/stats.json") -> str:
    return f'<div id="odp-{cid}" class="odp-viz" data-src="{src}" data-key="{key}"></div>'


def source(text: str) -> str:
    return f"*Source: {text}*\n{{: .odp-source }}"


NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def count_word(n: int, start: bool = False) -> str:
    """A count as the site's prose writes it: in words below ten ("two", and "Two"
    at the start of a sentence), in digits from ten up ("43", "8,385")."""
    if 0 <= n < 10:
        return NUMBER_WORDS[n].capitalize() if start else NUMBER_WORDS[n]
    return f"{n:,}"


def count_words(*ns: int, start: bool = False) -> list[str]:
    """Counts of one kind in one sentence, written alike: in words when every one is
    below ten, else in digits ("79 classes, 112 object properties and 5 data
    properties"). With ``start`` the first count begins the sentence, where a count
    below ten is still a word ("Three of the 12 files")."""
    words = all(0 <= n < 10 for n in ns)
    out = [count_word(n) if words else f"{n:,}" for n in ns]
    if start and ns and 0 <= ns[0] < 10:
        out[0] = count_word(ns[0], start=True)
    return out


def page_stats(ctx: dict) -> str:
    p = ctx["stats_payload"]
    lab = SOURCE_LABEL
    lic_rows = [[lab[ds], r["label"], f"{r['n']:,}"] for ds in SOURCES for r in p["licences"][ds]]
    size_rows = [[lab[ds], f"{len(v['files']):,}", f"{v['median']['entities']:,}",
                  f"{max((r['entities'] for r in v['files']), default=0):,}",
                  f"{v['median']['triples']:,}"]
                 for ds in SOURCES for v in [p["sizes"][ds]]]
    k_rows = [[lab[ds], r["k"], f"{r['n']:,}"] for ds in SOURCES for r in p["patterns_per_ontology"][ds]]
    cov_rows = [[lab[ds], f"{r['lo']}–{r['hi']} %", f"{r['n']:,}"]
                for ds in SOURCES for r in p["coverage"][ds]]
    co = p["co_reuse"]
    w = count_word
    # one sentence counts the ontologies of every source: written alike
    co_n = iter(count_words(*(co[ds][k] for ds in SOURCES for k in ("n_multi", "n_ontologies"))))
    co_text = "; ".join(f"{next(co_n)} of the {next(co_n)} {lab[ds]} "
                        f"ontolog{'y' if co[ds]['n_ontologies'] == 1 else 'ies'}" for ds in SOURCES)
    co_rows = [[lab[ds], r["a"], r["b"], f"{r['n']:,}"] for ds in SOURCES for r in co[ds]["top_pairs"]]

    def cut_text(ds: str, cut: dict, listed: bool) -> str:
        onto = f"{w(cut['n'])} ontolog{'y' if cut['n'] == 1 else 'ies'}"
        if not listed:          # the first group alone is longer than the list: many pairs
            return (f"{lab[ds]}: {w(cut['pairs'])} pattern pairs occur together in {onto} each and none "
                    "more often, so none is listed.")
        if cut["pairs"] == 1:
            return f"{lab[ds]}: the next pair, found together in {onto}, is not listed."
        return f"{lab[ds]}: the next {w(cut['pairs'])} pairs, found together in {onto} each, are not listed."
    co_cut = " ".join(cut_text(ds, co[ds]["cut"], bool(co[ds]["top_pairs"])) for ds in SOURCES if co[ds]["cut"])
    lib_rows = [[lab[ds], r["library"], f"{r['n']:,}"] for ds in SOURCES for r in p["libraries"][ds]]
    rp = p["repositories"]
    fpr = {r["k"]: r["n"] for r in rp["files_per_repo"]}
    biggest = max(fpr, default=0)
    share = {r["top"]: r for r in rp["top_share"]}
    share_rows = [[f"the {t} largest" if t > 1 else "the largest", f"{r['repos_pct']} %",
                   f"{r['owners_pct']} %"] for t, r in sorted(share.items())]
    disc_rows = [[lab[ds], r["batch"], r["first"] if r["first"] == r["last"] else f"{r['first']} to {r['last']}",
                  f"{r['n']:,}"] for ds in SOURCES for r in p["discovery"][ds]]
    top1 = share.get(1, {"repos_pct": 0, "owners_pct": 0})
    formats_section = ""
    if p.get("formats"):
        fmt_rows = [[lab[ds], r["label"], f"{r['n']:,}"] for ds in ("github", "noOBO") for r in p["formats"].get(ds, [])]
        formats_section = f"""## File formats

The syntax each kept file has, as the site build read it with the release's parser.
A file's extension does not always say it: an `.owl` file can hold Turtle. DOS-DP
ontologies are not read by the site build.

{chart('formats', 'formats')}

{source("`docs/data/viewer.json` (`format`), written by `pipeline/site_graphs.py` from the release's `corpus.zip`.")}

{numbers(_table(["Source", "Syntax", "Files"], fmt_rows))}
"""

    return f"""# Statistics

Descriptive statistics of release **v{p['version']}**, computed from the files of
`release-iri/` when the site is built. Every figure keeps the three sources apart —
GitHub, Paper &amp; Repository and DOS-DP — and never pools them: the DOS-DP
ontologies are very large and their patterns are generated, so one figure over all
three would describe none of them.

Figures that other pages already show: the gate's [funnel](index.md), the six
[views](datasets.md), the most reused patterns, the reuse forms and the comparison of
constructs on [Research questions](rqs.md), and the growth per release in the
[Changelog](changelog.md).

## Licences

What the kept files say about their licence. "no licence found" means that neither
the file nor its repository states one. "licence not determined" covers three cases:
a statement that could not be identified, a file that states none when the repository
is no longer on GitHub, and a Paper &amp; Repository file that states no licence (the
publisher's web pages were not checked). The corpus distributes every file as it was
found, and [THIRD_PARTY.md](https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/blob/main/THIRD_PARTY.md)
gives the terms.

{chart('licences', 'licences')}

{source("`release-iri/provenance.csv` (`license_spdx`) for the kept files of `release-iri/MANIFEST.csv`.")}

{numbers(_table(["Source", "Licence", "Files"], lic_rows))}
## Size

Entities and triples of every kept ontology, on a logarithmic scale. GitHub and
Paper &amp; Repository share a scale; DOS-DP has a scale of its own. A median is taken
as in the release's `dataset_statistics.csv`: for an even number of ontologies, the
upper of the two middle values.

{chart('sizes', 'sizes')}

{source("`release-iri/MANIFEST.csv` (`n_entities_wide`, `n_triples`).")}

{numbers(_table(["Source", "Ontologies", "Median entities", "Largest", "Median triples"], size_rows))}
{formats_section}## Patterns per ontology

How many patterns each kept ontology reuses.

{chart('kdist', 'patterns_per_ontology')}

{source("`release-iri/views/*-reuse/ontologies.csv` (`n_gt_patterns`).")}

{numbers(_table(["Source", "Patterns", "Ontologies"], k_rows))}
## Coverage

How much of its pattern each ontology–pattern pair reuses, in steps of ten points;
complete reuse falls into the last step. [Research questions](rqs.md) gives the
share of ontologies above each threshold.

{chart('coverage', 'coverage')}

{source("`release-iri/views/*-reuse/pairs.csv` (`coverage_pct`).")}

{numbers(_table(["Source", "Coverage", "Pairs"], cov_rows))}
## Patterns reused together

Ontologies that reuse two or more patterns: {co_text}. The bars are the pattern
pairs found together most often; a group of pairs found equally often is listed whole
or not at all. {co_cut}

{chart('coreuse', 'co_reuse')}

{source("`release-iri/views/*-reuse/pairs.csv`, joined with itself on `ontology_id`.")}

{numbers(_table(["Source", "Pattern", "Pattern", "Ontologies"], co_rows))}
## Pattern libraries

Where the reused patterns come from: the ODP portal's repository, files that only
Paper &amp; Repository entries attach, and the DOS-DP templates. A pattern counts
once per source. The catalogue is extended in major versions only, so a pattern
first reused in a minor version shows as "not catalogued".

{chart('libraries', 'libraries')}

{source("`release-iri/views/*-reuse/pairs.csv`, `release-iri/evidence/pairs_evidence.csv` and `release-iri/evidence/catalogue.csv` (`library`).")}

{numbers(_table(["Source", "Library", "Patterns"], lib_rows))}
## GitHub repositories

The {rp['n_files']:,} kept GitHub files come from {rp['n_repos']:,} repositories of
{rp['n_owners']:,} owners. {fpr.get(1, 0):,} repositories hold one file each, and the
largest holds {biggest:,}. The largest repository holds {top1['repos_pct']} % of the
files, the largest owner {top1['owners_pct']} %. The chart and its table name no
repository and no owner: many are personal accounts.

{chart('repos', 'repositories')}

{source("`release-iri/provenance.csv` (`repository`) for the kept GitHub files.")}

{numbers(_table(["Repositories or owners", "Share of files (repositories)", "Share of files (owners)"], share_rows))}
## Discovery

When and how the kept files were found: the original GitHub search, each scheduled
harvest, the Paper &amp; Repository search and the DOS-DP releases. These are the
dates the files were collected, not the age of the ontologies.

{chart('discovery', 'discovery')}

{source("`release-iri/provenance.csv` (`source_kind`, `harvest_run`, `retrieved_at`).")}

{numbers(_table(["Source", "Found by", "Collected", "Files"], disc_rows))}"""
