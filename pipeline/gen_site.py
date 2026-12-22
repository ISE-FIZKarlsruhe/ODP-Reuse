#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_site.py -- generate the documentation site from the release artefacts.

The figures on the site are read from the files below, which the pipeline, the
release and the use cases write, so the site does not drift from the data and a
new release republishes its figures.

Inputs (the option that names each; parse_args has the defaults)
    --release   the release tables: MANIFEST.csv, gate_summary.csv,
                dataset_statistics.csv, history.csv, archive.json,
                provenance.csv, audit/audit_summary.csv, evidence/ and
                views/<view>/ (pairs.csv, ontologies.csv)
    --rq        the RQ tables of the version the paper reports
    --uc1       UC1 scores (score_uc1.py)
    --uc1-gt    UC1 ground truth (gt_meta.json, excluded_hosts.csv)
    --uc2       UC2 statistics (recobench make_stats.py)
    --dates     the dates of the kept ontologies (date_ontologies.py)
    --scholar   wop.csv, wop_odp_names.csv and main_papers.csv
    --out       data/viewer.json there, which pipeline/site_graphs.py writes first
    CHANGELOG.md, and the release's Zenodo record (archive sizes, read over the network)
    the reused patterns' files, from the release's corpus/ and, when given, the
    --libraries checkout; a pattern with no file there that parses keeps its copy
    under <out>/patterns/

Outputs (--out, docs/)
    the pages named in PAGES
    data/*.json                         payloads for the D3 visualisations
    patterns/*.owl, patterns/*.ttl      the reused ODPs and their Turtle twins, for ontoink

Usage
    python pipeline/site_graphs.py build --release release-iri --cache .cache/corpus --out docs
    python pipeline/gen_site.py            # defaults: release-iri -> docs
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

# pipeline/ on the path, for the site's modules and for odpqual.entities, which
# pattern_stats imports: the entity-set definition has to be the one the release
# itself used, or the per-pattern counts shown on the site would not reconcile
# with the coverage denominators in pairs.csv. Import it rather than reimplementing it.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import site_stats  # noqa: E402  (the Statistics page)
import site_timeline  # noqa: E402  (the Timeline page)

# A pattern file's extension does not say its syntax in this corpus (an ``.owl``
# file can hold Turtle), so parse_pattern tries the formats in turn.
PARSE_FORMATS = ("xml", "turtle", "n3", "nt")

RULE_LABEL = {
    "G1_parse": "Unparseable",
    "G2_pattern_copy": "Is a pattern copy",
    "G3_duplicate": "Duplicate of another",
    "G4_substantive": "Stub / too small",
    "G5_has_gt": "No pattern overlap",
    "KEPT": "Kept",
}
RULE_COLOR = {
    "G1_parse": "#8b8b9e", "G2_pattern_copy": "#ff5d73",
    "G3_duplicate": "#ff9f45", "G4_substantive": "#ffd23f",
    "G5_has_gt": "#7c5cff", "KEPT": "#00c9a7",
}
VIEW_ORDER = ["github-reuse", "github-complete", "noOBO-reuse",
              "noOBO-complete", "OBO-reuse", "OBO-complete"]

# Edge colouring for the reuse graph. Coverage is an ordered quantity, so the
# four partial bands are a sequential ramp -- paler means less of the pattern is
# present. Complete reuse gets a separate accent rather than a fifth ramp step
# because the release treats it as its own kind of thing (the `*-complete` views
# are built from exactly this predicate), not merely as the top of a continuum.
# The 10% cut is the threshold the manuscript reports against.
COVERAGE_BANDS = [
    {"band": 0, "label": "<10% of the pattern", "color": "#b9c0d4"},
    {"band": 1, "label": "10-30%", "color": "#8ecae6"},
    {"band": 2, "label": "30-50%", "color": "#4cc9f0"},
    {"band": 3, "label": "50-99%", "color": "#7c5cff"},
    {"band": 4, "label": "complete (100%)", "color": "#00c9a7"},
]


def coverage_band(pct: float) -> int:
    if pct >= 100:
        return 4
    if pct >= 50:
        return 3
    if pct >= 30:
        return 2
    if pct >= 10:
        return 1
    return 0
PORTION_LABEL = {"github": "GitHub", "noOBO": "Paper &amp; Repository",
                 "OBO": "DOS-DP"}
# Same labels without the HTML entity: PORTION_LABEL is written straight into
# Markdown tables, where the entity is required, but the JSON payloads below
# are read by viz.js and inserted as plain text, where the entity leaked
# through verbatim ("Paper &amp; Repository" in every tooltip and axis label).
PORTION_LABEL_JSON = {"github": "GitHub", "noOBO": "Paper & Repository",
                      "OBO": "DOS-DP"}
DS_ORDER = ("github", "noOBO", "OBO")

REPO_URL = "https://github.com/ISE-FIZKarlsruhe/ODP-Reuse"
BLOB = REPO_URL + "/blob/main/"
TREE = REPO_URL + "/tree/main/"

# The RQ tables the site reads. rq2_entity_forms.csv (22 MB, one row per reused
# entity) and the other row-level files are left on disk: nothing on the site
# needs them, and reading them would slow every build.
RQ_TABLES = ("rq1_extent", "rq1_top_patterns", "coverage", "beyond_pattern",
             "rq2_forms", "rq2_imports", "rq2_copied_verbatim",
             "rq3_comparison", "rq3_groups", "rq3_profiles", "rq3_hosts",
             "rq3_pairs")
RQ2_ROLES = [
    ("subclass_of_pattern", "subclass of pattern"),
    ("superclass_of_pattern", "superclass of pattern"),
    ("subproperty_of_pattern", "subproperty of pattern"),
    ("superproperty_of_pattern", "superproperty of pattern"),
    ("used_as_property", "used as property"),
    ("in_restriction", "in restriction"),
    ("equivalence", "equivalence"),
    ("any_structural", "**any role**"),
    ("direct_only", "**by name only**"),
]
RQ3_CLASSES = ("adds", "same", "fewer", "incomparable")
RQ3_ROLE_GROUPS = ("role_hierarchy", "role_inverse", "role_transitive",
                   "role_complex")
RQ3_GROUP_COLS = [("cardinality", "Card."), ("functional", "Func."),
                  ("boolean", "Bool."), ("existential", "Exist."),
                  ("universal", "Univ.")]
RQ3_GROUP_ORDER = ("boolean", "existential", "universal", "cardinality",
                   "functional", "nominals", "role_hierarchy", "role_inverse",
                   "role_transitive", "role_complex", "domain_range",
                   "datatypes")
RQ3_GROUP_LABEL = {
    "boolean": "Boolean (intersection, union, complement)",
    "existential": "existential restrictions",
    "universal": "universal restrictions",
    "cardinality": "cardinality restrictions",
    "functional": "functional properties",
    "nominals": "nominals",
    "role_hierarchy": "role hierarchy",
    "role_inverse": "inverse roles",
    "role_transitive": "transitive roles",
    "role_complex": "complex roles",
    "domain_range": "domain and range",
    "datatypes": "datatypes",
}


def read(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(v, d=0):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return d


def fnum(v, d=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


def zenodo_files(record: str, get=None, headers: dict | None = None, sleep=None) -> dict[str, int]:
    """Sizes in bytes of the files of the release's Zenodo record (a read-only
    request, see publish_harvest.record_files): the download page states them
    instead of a typed size. ``headers`` None names this project's client."""
    import publish_harvest
    return {k: v["size"] for k, v in
            publish_harvest.record_files(record, get, headers, sleep=sleep).items()}


def archive_sizes(record: str, get=None, headers: dict | None = None, sleep=None) -> dict[str, int]:
    """zenodo_files, or {} when Zenodo cannot answer after its retries: the
    download page then says "size: see the Zenodo record" (no number rather
    than a wrong one), and the build warns instead of failing, so a blip at
    Zenodo does not keep the site on the previous release."""
    try:
        return zenodo_files(record, get, headers, sleep=sleep)
    except Exception as exc:  # noqa: BLE001 - any failure degrades to the neutral text
        print(f"::warning::the Zenodo record {record} could not be read "
              f"({type(exc).__name__}: {exc}); the download page gives no archive sizes")
        return {}


def git_version() -> str:
    # only a version tag (v2.1.0) names the site: any other tag on a later commit, such
    # as one for a paper, would become the version badge and the citation key
    for cmd in (["git", "describe", "--tags", "--abbrev=0", "--match", "v[0-9]*"],
                ["git", "rev-parse", "--short", "HEAD"]):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        except Exception:  # noqa: BLE001
            pass
    return "dev"


def rel_posix(p: Path) -> str:
    """A repository-relative, forward-slash path for links (never a local one)."""
    try:
        p = p.resolve().relative_to(Path.cwd().resolve())
    except ValueError:
        return p.name
    return p.as_posix()


def load_uc1(d: Path) -> dict:
    """UC1 results as score_uc1.py writes them.

    ``blocks`` is the mean number of predicted blocks per ontology, by dataset and
    row, on the headline corpus and view (hashed, all instances), computed from
    per_ontology.csv, which the summary does not carry.
    """
    out = {"summary": read(d / "summary.csv"), "paired": read(d / "paired.csv"),
           "oracle": read(d / "oracle.csv"), "blocks": {}, "n_groups": {}}
    acc: dict[tuple, list] = defaultdict(list)
    p = d / "per_ontology.csv"
    if p.is_file():
        with p.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                # :grid_null rows are a best-of-random-draws score, not a
                # partition; n_pred there is empty or 0, so they get no block count.
                if (r["variant"] == "hashed" and r["view"] == "all"
                        and not r["row"].endswith(":grid_null")
                        and r["n_pred"].strip()):
                    acc[(r["dataset"], r["row"])].append(fnum(r["n_pred"]))
    out["blocks"] = {k: sum(v) / len(v) for k, v in acc.items() if v}
    meta = d / "score_meta.json"
    if meta.is_file():
        out["n_groups"] = json.loads(meta.read_text(encoding="utf-8")).get("n_groups", {})
    return out


# ----------------------------------------------------------------------
# pages
# ----------------------------------------------------------------------

def page_index(ctx: dict) -> str:
    g, s = ctx["gate"], ctx["stats"]
    disc = sum(num(r["discovered"]) for r in g)
    kept = sum(num(r["kept_reuse"]) for r in g)
    pairs = sum(num(r["n_pairs"]) for r in s if r["dataset"].endswith("-reuse"))
    pats = len(ctx["all_patterns"])
    cpl = sum(num(r["n_complete_pairs"]) for r in s
              if r["dataset"].endswith("-complete"))

    return f"""---
hide: [navigation]
---

<div class="odp-hero" markdown>

# Are design patterns *actually* reused in ontologies? {{ .odp-hero-title }}

We went looking, in {disc:,} ontologies harvested from code repositories,
scholarly publications and ontology portals. Most of what we found could not be
used — and **why** is the interesting part.

<div class="odp-stat-row" markdown>
<div class="odp-stat odp-stat--muted"><b>{disc:,}</b><span>ontologies harvested</span></div>
<div class="odp-stat odp-stat--hero"><b>{kept:,}</b><span>survive the quality gate</span></div>
<div class="odp-stat"><b>{pairs:,}</b><span>verified reuse pairs</span></div>
<div class="odp-stat"><b>{pats}</b><span>distinct patterns</span></div>
<div class="odp-stat"><b>{cpl:,}</b><span>fully reused</span></div>
</div>

<span class="odp-version">version {ctx['version']}</span>

</div>

## Only {100.0 * kept / max(disc, 1):.0f}% of what we harvested is usable

Every ontology is tested by six rules, in order. Each is attributed to the
**first** rule it fails, so the bands below partition the corpus exactly. Hover a
band to see what it means.

<div id="odp-funnel" class="odp-viz" data-src="data/funnel.json"></div>

!!! tip "This is the finding, not an apology"
    A benchmark built from web-harvested ontologies is only as good as its
    filtering. Publishing the corpus **unfiltered**, with the verdict and the
    evidence for every exclusion, is what makes the gate falsifiable — you can
    disagree with any rule and re-run it.

## What is here

<div class="odp-cards" markdown>

[:material-pipe: **The pipeline**<br><small>How the corpus is discovered, repaired, gated and released — with every parameter.</small>](pipeline.md){{ .odp-card }}

[:material-filter-variant: **The filters**<br><small>Six rules, what each removes and why, with the counts and the evidence.</small>](filters.md){{ .odp-card }}

[:material-chart-box: **Research questions**<br><small>How widespread reuse is, the structural roles reused entities take, and the constructs ontologies add to their patterns.</small>](rqs.md){{ .odp-card }}

[:material-rocket-launch: **Use cases**<br><small>The dataset as ground truth for pattern extraction, and as training signal for pattern recommendation.</small>](use-cases.md){{ .odp-card }}

[:material-graph: **Patterns**<br><small>Every reused pattern, rendered as an interactive graph.</small>](patterns.md){{ .odp-card }}

[:material-download: **Get the data**<br><small>Zenodo for the corpus, this repository for the tables.</small>](download.md){{ .odp-card }}

[:material-replay: **Reproduce**<br><small>Every command, in order: environment, corpus, gate, RQ tables, both use cases, this site.</small>](reproduce.md){{ .odp-card }}

</div>
"""


def page_pipeline(ctx: dict) -> str:
    return """# The pipeline

Six stages. Each writes an artefact the next reads, and each is a single command
— nothing here is done by hand.

<div class="odp-flow" markdown>

<div class="odp-step" data-n="1" markdown>
### Discover
Ontologies are found by two searches. The **GitHub search** queries GitHub's
code search for the pattern IRIs of the ODP portal's repository, and scheduled
harvests repeat it. The **Paper and Repository search** screens the WOP
proceedings and the papers citing the foundational ODP literature, and looks for
files that mention pattern IRIs on the Web, in ontology portals and in LOV. Its
ontologies form two datasets, **Paper &amp; Repository** and **DOS-DP** (OBO
ontologies whose patterns are DOS-DP templates); `provenance.csv` records the
source of every file.

`MultiSource/odp_multi_source_finder.py`
</div>

<div class="odp-step" data-n="2" markdown>
### Repair
The harvester wrote a pattern file even when the fetch returned nothing: **23.1%
of pattern files were zero bytes**, and every one of them was silently counted as
*no reuse*. They are refilled from the four pattern libraries, with a recorded
rule for every choice.

`pipeline/repair_patterns.py`
</div>

<div class="odp-step" data-n="3" markdown>
### Normalise
Annotation vocabularies (SKOS, DC, DCTERMS, CPANN, VANN, FOAF …) are stripped
from **both** the ontology and the pattern, so the two sides are treated
identically. Entities are collected under the WIDE definition.

`pipeline/odpqual/entities.py`
</div>

<div class="odp-step" data-n="4" markdown>
### Gate
Six rules decide what is usable. The corpus is **not** filtered destructively —
the verdict is recorded as metadata so any rule can be disputed and re-run.

`pipeline/odpqual/gate.py` → `MANIFEST.csv`
</div>

<div class="odp-step" data-n="5" markdown>
### Audit
Every removal is re-derived from the source files by an independent checker that
does not read the gate's verdict. A removal that cannot be reproduced is flagged
`DISPUTED` and fails the build.

`pipeline/audit_filters.py`
</div>

<div class="odp-step" data-n="6" markdown>
### Publish
The unfiltered corpus plus six views, each a filter over it rather than a copy.
Tables to this repository, the corpus to Zenodo under one concept DOI.

`pipeline/build_release.py`
</div>

</div>

## Ground truth: shared IRIs

The release counts an entity of a pattern as reused when its IRI occurs in the
ontology: the `iri` mode. Every table on this site uses that rule. The code has
two label-based modes as well, for patterns re-minted under a local namespace;
the release publishes no tables built with them.

| Mode | Rule | Catches | Blind to |
|---|---|---|---|
| `iri` (the release) | the IRI occurs in both pattern and ontology | verbatim reuse | re-modelled reuse |
| `label` | a pattern class and a host entity share a normalised label | patterns re-minted under a local namespace | renamed concepts |
| `iri+label` | the union | both | — |

!!! warning "The label modes use no similarity threshold, deliberately"
    Label matching is **exact equality on a normalised string** — CamelCase split,
    non-alphanumerics dropped, lowercased, so `AgentRole`, `Agent Role`,
    `agent_role` and `agent-role` all collapse to `agentrole`. Jaccard, edit
    distance and embedding cosine would each need a cut-off that cannot be
    justified from first principles. Two precision guards apply, both
    parameter-free: a fixed generic-label blocklist, and a structural-coherence
    check that keeps only the largest connected component of matched entities.

## Parameters

Every knob, its default, and what moves if you change it.

| Parameter | Default | Effect |
|---|---|---|
| `--min-own-entities` | `1` | G4 threshold: the entities an ontology must contribute beyond its patterns. `1` is the smallest requirement that is not vacuous; `pipeline/FILTERS.md` gives what higher values remove. |
| `--keep-annotations` | off | Reproduces the old asymmetric behaviour where annotations were stripped from patterns but not hosts. |
| `--max-mb` | `0` (no limit) | Dataset membership is never size-limited. Size constrains only embedding. |
| `--max-entities` (embedding) | `5000` | Walk count grows linearly with entities; excluded ontologies stay in the dataset and are logged. |
| `--population` | `gated` | `gated` restricts the RQ tables to what passes the gate; `all` reports the whole corpus. |
| embedding seed | `42` | Fixed. Re-running reproduces the numbers exactly. |
"""


def page_filters(ctx: dict) -> str:
    g = ctx["gate"]
    rows = []
    for r in g:
        ds = r["dataset"]
        disc = num(r["discovered"])
        for rule in ("G1_parse", "G2_pattern_copy", "G3_duplicate",
                     "G4_substantive", "G5_has_gt"):
            n = num(r.get(f"dropped_{rule}"))
            rows.append(f"| {PORTION_LABEL.get(ds, ds)} | {RULE_LABEL[rule]} | "
                        f"{n:,} | {100.0 * n / max(disc, 1):.1f}% |")
    audit = ctx["audit"]
    audit_rows = "\n".join(
        f"| {RULE_LABEL.get(a['rule'], a['rule'])} | {num(a['n_removed']):,} | "
        f"{num(a.get('ok')):,} | {num(a.get('DISPUTED'))} |" for a in audit)

    return f"""# Filters and parameters

Two kinds of filter exist here and they must not be confused.

<div class="odp-split" markdown>

<div class="odp-panel odp-panel--a" markdown>
### Dataset filters
Decide what is **in** the high-quality dataset. These are the methodological
contribution and are reported as findings, not hidden as housekeeping.
</div>

<div class="odp-panel odp-panel--b" markdown>
### Stage filters
Practical limits on **one computation**. They never remove an ontology from the
dataset — they mean "this step could not process it", and every exclusion is
recorded with its reason.
</div>

</div>

!!! success "The dataset has no size limit"
    A 1 GB ontology is a legitimate corpus member. Size constrains only the
    embedding stage. Verified: **zero** ontologies are excluded for size.

## What each rule removes

<div id="odp-rules" class="odp-viz" data-src="data/rules.json"></div>

| Portion | Rule | Removed | Share |
|---|---|---:|---:|
{chr(10).join(rows)}

## Every removal was re-verified

An independent checker re-derives each removal from the source files without
reading the gate's verdict. A removal it cannot reproduce is `DISPUTED`.

| Rule | Removed | Re-verified | Disputed |
|---|---:|---:|---:|
{audit_rows}

Per-ontology evidence ships with the release under `audit/removed_<rule>.csv`,
so any exclusion can be inspected and challenged.
"""


def md_table(head: list[str], rows: list[list], align: str | None = None) -> str:
    """A Markdown table; ``align`` is one of l/r/c per column (default: first
    column left, the rest right)."""
    if not rows:
        return "_Not computed for this release._\n"
    al = align or ("l" + "r" * (len(head) - 1))
    sep = {"l": "---", "r": "---:", "c": ":---:"}
    out = ["| " + " | ".join(head) + " |",
           "|" + "|".join(sep[a] for a in al) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def pc(v, d: int = 2) -> str:
    return f"{fnum(v):.{d}f}%"


def by_dataset(rows: list[dict]) -> dict[str, dict]:
    return {r["dataset"]: r for r in rows}


def rq3_blocks(ctx: dict) -> dict:
    """The two blocks of the paper's RQ3 table, recomputed from the row files.

    Per ontology: the comparison classes from rq3_comparison.csv, a group column
    from rq3_groups.csv (``pct_kind_added``: the ontology uses a construct of the
    group that no reused pattern uses or covers), the role column from the four
    role groups of rq3_hosts.csv, and Beyond from beyond_pattern.csv. Per pair:
    rq3_pairs.csv, with ``constructs_added`` (coverage already applied) mapped to
    the twelve groups by their construct lists. Both reproduce the paper's table.
    """
    rq = ctx["rq"]
    comp = by_dataset(rq.get("rq3_comparison", []))
    groups: dict[str, dict] = defaultdict(dict)
    for r in rq.get("rq3_groups", []):
        groups[r["dataset"]][r["group"]] = r
    beyond = by_dataset(rq.get("beyond_pattern", []))
    roles = set(RQ3_ROLE_GROUPS)
    out: dict[str, list] = {"onto": [], "pair": [], "groups": []}
    for ds in DS_ORDER:
        c = comp.get(ds)
        if not c:
            continue
        hs = [h for h in rq.get("rq3_hosts", [])
              if h["dataset"] == ds and h["comparison"] in RQ3_CLASSES]
        n = len(hs)
        row = {"dataset": ds, "n": num(c["n_hosts_compared"]),
               "n_failed": num(c["n_hosts_failed"])}
        row.update({k: fnum(c[f"pct_{k}"]) for k in RQ3_CLASSES})
        for g, _lab in RQ3_GROUP_COLS:
            row[g] = fnum(groups[ds].get(g, {}).get("pct_kind_added"))
        row["role"] = (100.0 * sum(1 for h in hs
                                   if set(h["kinds_added"].split("|")) & roles) / n
                       if n else 0.0)
        row["beyond"] = fnum(beyond.get(ds, {}).get("median_beyond_pattern_pct"))
        out["onto"].append(row)

        cons = {g: set(r["constructs"].split("|")) - {""}
                for g, r in groups[ds].items()}
        ps = [p for p in rq.get("rq3_pairs", [])
              if p["dataset"] == ds and p["comparison"] in RQ3_CLASSES]
        m = len(ps)
        if not m:
            continue
        cnt = Counter(p["comparison"] for p in ps)
        added = [{g for g, cs in cons.items()
                  if cs & set(p["constructs_added"].split("|"))} for p in ps]
        prow = {"dataset": ds, "n": m, "n_reused": num(c.get("n_reused_pairs"))}
        prow.update({k: 100.0 * cnt[k] / m for k in RQ3_CLASSES})
        for g, _lab in RQ3_GROUP_COLS:
            prow[g] = 100.0 * sum(1 for a in added if g in a) / m
        prow["role"] = 100.0 * sum(1 for a in added if a & roles) / m
        out["pair"].append(prow)
        for g in RQ3_GROUP_ORDER:
            if g not in groups[ds]:
                continue
            out["groups"].append({
                "dataset": ds, "group": g,
                "onto": fnum(groups[ds][g].get("pct_kind_added")),
                "pair": 100.0 * sum(1 for a in added if g in a) / m,
                "host_has": fnum(groups[ds][g].get("pct_host_has")),
                "patterns_have": fnum(groups[ds][g].get("pct_patterns_have"))})
    return out


def rq3_dul(ctx: dict) -> list[list]:
    rows = []
    for ds in DS_ORDER:
        ps = [p for p in ctx["rq"].get("rq3_pairs", [])
              if p["dataset"] == ds and p["pattern"] == "DUL"
              and p["comparison"] in RQ3_CLASSES]
        if ps:
            c = Counter(p["comparison"] for p in ps)
            rows.append([PORTION_LABEL[ds], len(ps)] + [c[k] for k in RQ3_CLASSES])
    return rows


def page_rqs(ctx: dict) -> str:
    rq = ctx["rq"]
    if not rq.get("rq1_extent"):
        return "# Research questions\n\n_The RQ tables are not available._\n"
    rel = ctx.get("rq_rel", "pipeline/out/rq_v2.1.0")
    ver = ctx.get("rq_version", "v2.1.0")
    src = f"[`{rel}/`]({TREE}{rel})"

    # ---- RQ1 ------------------------------------------------------------
    e = by_dataset(rq["rq1_extent"])
    rq1 = [[f"**{PORTION_LABEL[d]}**", num(r["onto_reuse"]), num(r["patterns_reuse"]),
            num(r["onto_complete"]), num(r["patterns_complete"]),
            f"{fnum(r['mean_patterns_per_onto']):.2f}"]
           + [f"{num(r[f'ge_{t}pct'])} ({fnum(r[f'ge_{t}pct_share']):.2f}%)"
              for t in (10, 30, 50, 70, 90, 100)]
           for d in DS_ORDER if (r := e.get(d))]
    cov = [[f"**{PORTION_LABEL[d]}**", num(r["n_reused_pairs"]),
            pc(r["mean_coverage_pct"]), pc(r["median_coverage_pct"]),
            f"{num(r['n_complete_pairs'])} ({pc(r['pct_complete_pairs'])})",
            f"{fnum(r['mean_n_reused_entities']):.2f}",
            f"{fnum(r['median_n_reused_entities']):g}"]
           for d in DS_ORDER if (r := by_dataset(rq.get("coverage", [])).get(d))]
    bey = [[f"**{PORTION_LABEL[d]}**", num(r["n_ontologies"]),
            pc(r["median_beyond_pattern_pct"]), pc(r["mean_beyond_pattern_pct"]),
            pc(r["pooled_beyond_pattern_pct"]),
            f"{fnum(r['mean_n_entities']):.1f}", f"{fnum(r['mean_n_reused_entities']):.1f}",
            f"{fnum(r['mean_n_own_entities']):.1f}"]
           for d in DS_ORDER if (r := by_dataset(rq.get("beyond_pattern", [])).get(d))]
    top: dict[str, dict[str, int]] = defaultdict(dict)
    for r in rq.get("rq1_top_patterns", []):
        top[r["pattern"]][r["dataset"]] = num(r["n_ontologies"])
    n_onto = {d: num(e[d]["onto_reuse"]) for d in e}
    top_rows = [[f"`{p}`"] + [
        (f"{v[d]} ({100.0 * v[d] / max(n_onto.get(d, 1), 1):.1f}%)" if d in v else "—")
        for d in ("github", "noOBO")]
        for p, v in sorted(top.items(), key=lambda kv: (-kv[1].get("github", -1),
                                                         -kv[1].get("noOBO", 0), kv[0]))
        if "github" in v or "noOBO" in v]

    # ---- RQ2 ------------------------------------------------------------
    forms: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rq.get("rq2_forms", []):
        if r.get("partner_rule") == "every_form":
            forms[r["dataset"]][r["form"]] = r

    def role_cells(ds: str, form: str, micro_only: bool = False) -> list[str]:
        r = forms.get(ds, {}).get(form)
        if r is None:
            return ["—"] if micro_only else ["—"] * 4
        if micro_only:
            return [pc(r["micro_pct"])]
        nwith = num(r["n_ontologies_with_form"])
        topv = "—" if (nwith == 0 or form in ("any_structural", "direct_only")) \
            else pc(r["largest_ontology_share_pct"])
        return [pc(r["micro_pct"]), pc(r["macro_pct"]), str(nwith), topv]

    rq2_rows = [[lab] + role_cells("github", f) + role_cells("noOBO", f)
                + role_cells("OBO", f, micro_only=True)
                for f, lab in RQ2_ROLES]
    units = {d: num(next(iter(forms[d].values()))["n_units"]) if forms.get(d) else 0
             for d in DS_ORDER}
    imp = by_dataset(rq.get("rq2_imports", []))
    cv = by_dataset(rq.get("rq2_copied_verbatim", []))
    imp_rows = [[f"**{PORTION_LABEL[d]}**",
                 f"{num(r['n_reused_pairs_importing_pattern'])} / {num(r['n_reused_pairs'])} "
                 f"({pc(r['pct_reused_pairs_importing_pattern'])})",
                 f"{num(r['n_ontologies_importing_a_reused_pattern'])} / {num(r['n_ontologies'])} "
                 f"({pc(r['pct_ontologies_importing_a_reused_pattern'])})",
                 num(r["n_ontologies_with_any_import"]),
                 num(r["n_ontologies_importing_library_namespace"])]
                for d in DS_ORDER if (r := imp.get(d))]
    cv_rows = [[f"**{PORTION_LABEL[d]}**", f"{num(r['n_units']):,}",
                f"{num(r['n_units_removed_by_partner_rule']):,} ({pc(r['pct_units_removed_by_partner_rule'])})",
                f"{num(r['n_units_copied_verbatim_only']):,} ({pc(r['pct_units_copied_verbatim_only'])})",
                num(r["n_ontologies_with_copied_verbatim_only"])]
               for d in DS_ORDER if (r := cv.get(d))]

    # ---- RQ3 ------------------------------------------------------------
    b = rq3_blocks(ctx)

    def rq3_row(r: dict, with_beyond: bool) -> list:
        return ([f"**{PORTION_LABEL[r['dataset']]}**", r["n"]]
                + [pc(r[k]) for k in RQ3_CLASSES]
                + [pc(r[g]) for g, _l in RQ3_GROUP_COLS] + [pc(r["role"])]
                + [pc(r["beyond"]) if with_beyond else "—"])
    rq3_head = (["Dataset", "n", "Adds", "Same", "Fewer", "Incomp."]
                + [lab for _g, lab in RQ3_GROUP_COLS] + ["Role", "Beyond"])
    rq3_onto = [rq3_row(r, True) for r in b["onto"]]
    rq3_pair = [rq3_row(r, False) for r in b["pair"]]
    grp: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in b["groups"]:
        grp[r["group"]][r["dataset"]] = r
    grp_rows = [[RQ3_GROUP_LABEL.get(g, g)] + [
        (f"{pc(grp[g][d]['onto'])} · {pc(grp[g][d]['pair'])}" if d in grp[g] else "—")
        for d in DS_ORDER] for g in RQ3_GROUP_ORDER if g in grp]
    prof = []
    for r in rq.get("rq3_profiles", []):
        if r["side"] not in ("host", "pattern_distinct"):
            continue
        prof.append([f"{PORTION_LABEL[r['dataset']]}",
                     "ontologies" if r["side"] == "host" else "distinct pattern files",
                     num(r["n"]), num(r["n_failed"]),
                     pc(r["pct_owl2_el"]), pc(r["pct_owl2_ql"]), pc(r["pct_owl2_rl"]),
                     pc(r["pct_owl2_dl"]), pc(r["pct_owl2_dl_strict"])])
    prof.sort(key=lambda x: (list(PORTION_LABEL.values()).index(x[0]), x[1] != "ontologies"))
    dul = rq3_dul(ctx)
    gh = next((r for r in b["onto"] if r["dataset"] == "github"), None)
    n_failed, n_compared = site_stats.count_words(gh["n_failed"], gh["n"]) if gh else ("", "")
    failed_text = (f" On GitHub {n_failed} ontology file{'s' if gh['n_failed'] != 1 else ''} could not "
                   f"be loaded, so {n_compared} {'are' if gh['n'] != 1 else 'is'} compared."
                   if gh and gh["n_failed"] else "")

    return f"""# Research questions

All figures are for dataset **{ver}**, over the ontologies that pass the quality
gate (the `*-reuse` views): {', '.join(f"{n_onto.get(d, 0):,} {PORTION_LABEL[d]}" for d in DS_ORDER)}.
They are the numbers of the paper, read from the tables in {src}, which
`pipeline/run_rq_stats.py` writes ([how to re-run it](reproduce.md#research-questions)).
The three datasets are never pooled: they were found in different ways and
differ in size by two orders of magnitude.

## RQ1 · How widespread is reuse?

An ontology *reuses* a pattern when it contains at least one of the pattern's
entities (an IRI of the pattern file); it reuses it *completely* when it contains
all of them. *Patt.* under Complete counts the distinct patterns reused in full;
a threshold column counts the ontologies whose best-covered pattern reaches it.

{md_table(["Dataset", "Onto.", "Patt.", "Complete onto.", "Complete patt.",
           "Mean patt./onto.", "≥10%", "≥30%", "≥50%", "≥70%", "≥90%", "100%"], rq1)}

<div id="odp-thresholds" class="odp-viz" data-src="data/thresholds.json"></div>

Reuse falls away as the coverage threshold rises: partial reuse is the norm and
complete reuse the exception, except in DOS-DP, where templates are instantiated
in full by construction.

### Coverage per ontology–pattern pair

Coverage is the share of the *pattern's* entities that the ontology contains.

{md_table(["Dataset", "Pairs", "Mean coverage", "Median coverage", "Complete pairs",
           "Mean reused entities", "Median reused entities"], cov)}

### How much of an ontology the patterns account for

*Beyond* is the share of an ontology's entities that are in no pattern it reuses:
per ontology (median, mean) and over all entities of the dataset together (pooled).

{md_table(["Dataset", "Ontologies", "Median beyond", "Mean beyond", "Pooled beyond",
           "Mean entities", "Mean reused", "Mean own"], bey)}

### Most reused patterns

The ten most reused patterns of each human-authored dataset (ties at the tenth
place included), with the number and share of ontologies that reuse each.
DUL is a foundational ontology rather than a content pattern; for many
ontologies it is the only pattern they reuse.

{md_table(["Pattern", f"GitHub (n = {n_onto.get('github', 0)})",
           f"Paper &amp; Repository (n = {n_onto.get('noOBO', 0)})"], top_rows)}

<div id="odp-toppat" class="odp-viz" data-src="data/top_patterns.json"></div>

## RQ2 · In which structural roles are reused entities used?

The unit is one reused entity of one ontology. For each unit we record which of
seven roles it takes, where *p* is the pattern entity and *h* an entity of the
ontology that belongs to no pattern it reuses: *subclass of pattern*
(*h* `rdfs:subClassOf` *p*), *superclass of pattern* (*p* `rdfs:subClassOf` *h* or a
class expression), the same two under `rdfs:subPropertyOf`, *used as property*
(*p* is the predicate of a statement between host entities), *in restriction*
(*p* is the property or filler of an `owl:Restriction`) and *equivalence*. A
statement between two pattern entities does not count, since the pattern itself
may have made it. The roles overlap.

*micro*: share of all the dataset's units; *macro*: mean per-ontology share;
*n>0*: ontologies in which the role occurs; *top*: share of the role's units
supplied by the single largest contributor. DOS-DP is reported micro only.
Units: {units.get('github', 0):,} GitHub, {units.get('noOBO', 0):,} Paper &amp;
Repository, {units.get('OBO', 0):,} DOS-DP.

{md_table(["Role", "GitHub micro", "macro", "n>0", "top",
           "P&amp;R micro", "macro", "n>0", "top", "DOS-DP micro"], rq2_rows)}

<div id="odp-forms" class="odp-viz" data-src="data/forms.json"></div>

### Imports

A pair *imports* its pattern when one of the ontology's `owl:imports` IRIs equals
the pattern file's ontology or version IRI (after normalising scheme, a leading
`www.`, a trailing `#` or `/` and the `.owl` suffix). Imports are measured only;
they never count as reuse.

{md_table(["Dataset", "Pairs importing their pattern", "Ontologies importing a reused pattern",
           "Ontologies with any import", "Ontologies importing a library namespace"], imp_rows)}

### Statements between pattern entities

Units that would take a role only through statements between two pattern
entities (removed by the rule above), and those whose only such statements are
copied verbatim from a reused pattern file.

{md_table(["Dataset", "Units", "Removed by the partner rule", "Copied verbatim only",
           "Ontologies with verbatim-only units"], cv_rows)}

## RQ3 · Does an ontology use constructs beyond its patterns?

Each ontology file and each pattern file is loaded on its own with the OWL API
5.5.1, without following imports. An ontology's construct set is compared with
the union of those of its reused patterns, using the OWL API's own inclusion
between constructs (a full existential covers a limited one, a cardinality
restriction covers functionality, and so on). It *adds* constructs, uses the
*same*, uses *fewer*, or the two are *incomparable*. A group column gives the
share in which the ontology uses a construct of the group that the pattern side
neither uses nor covers. *Card.* cardinality, *Func.* functional properties,
*Bool.* intersection, union and complement, *Exist.*/*Univ.* existential and
universal restrictions, *Role* role hierarchy, inverse, transitive or complex
roles. *Beyond* is the median share of an ontology's entities in no reused
pattern (RQ1).

**Per ontology** (n: ontologies compared; every ontology counts once)

{md_table(rq3_head, rq3_onto)}

<div id="odp-rq3" class="odp-viz" data-src="data/rq3.json"></div>

**Per ontology–pattern pair** (n: pairs compared, the pair's pattern in place of the union)

{md_table(rq3_head, rq3_pair)}

Files the OWL API cannot load, or that exceed a time or memory limit, are
reported as failures, not dropped: an ontology is compared only when its file and
those of all its reused patterns were measured.{failed_text}

### All twelve construct groups

Share of compared ontologies · share of compared pairs in which the ontology adds
a construct of the group.

{md_table(["Group", "GitHub", "Paper &amp; Repository", "DOS-DP"], grp_rows)}

### OWL 2 profiles

Profile membership ignores violations that only report an undeclared entity or
a relative IRI; *DL strict* counts every violation.

{md_table(["Dataset", "Files", "n", "Failed", "EL", "QL", "RL", "DL", "DL strict"], prof)}

### DUL, the richer side

DUL, the most reused pattern and a foundational ontology, is the richer side of
most of its pairs:

{md_table(["Dataset", "Pairs with DUL compared", "Adds", "Same", "Fewer", "Incomparable"], dul)}

## The tables

Every RQ table, and the row-level files they are computed from, are in
{src}: `rq1_extent.csv`, `rq1_top_patterns.csv`, `coverage.csv`,
`beyond_pattern.csv`, `rq2_forms.csv` (both partner rules), `rq2_imports.csv`,
`rq2_copied_verbatim.csv`, `rq3_comparison.csv`, `rq3_groups.csv`,
`rq3_profiles.csv`, `rq3_pairs.csv` (every ontology–pattern pair with its
comparison and the constructs the ontology adds), `rq3_hosts.csv` and
`rq3_by_pattern.csv`. `pipeline/odpstats/CAVEATS.md` lists the caveats of the
measures.
"""


UC1_ROWS = [
    ("one_cluster", "one block", "trivial"),
    ("singletons", "one block per entity", "trivial"),
    ("connected_components", "connected components", "structural"),
    ("namespace", "namespace grouping", "structural"),
    ("asprino_cc", "Asprino et al. (step 1)", "published"),
    ("law_ap", "Ławrynowicz et al. (axiom patterns)", "published"),
    ("law_cfp", "Ławrynowicz et al. (class frames)", "published"),
    ("owl2vec+kmeans", "OWL2Vec*-style + K-Means", "embedding"),
    ("rdf2vec+kmeans", "RDF2Vec-style + K-Means", "embedding"),
    ("owl2vec+hdbscan", "OWL2Vec*-style + HDBSCAN", "embedding"),
    ("rdf2vec+hdbscan", "RDF2Vec-style + HDBSCAN", "embedding"),
]
UC1_SUBROWS = [(":random_k", "random, same block count"),
               (":random_sizes", "random, same block sizes"),
               (":oracle", "oracle (grid chosen with the ground truth)"),
               (":grid_null", "best of as many random partitions")]
UC1_SENS = [("law_ap:support4", "Ławrynowicz et al. (axiom patterns), support 4"),
            ("law_cfp:support4", "Ławrynowicz et al. (class frames), support 4")]
UC2_RECO = [("random", "Random ranking", "no information"),
            ("doc2vec", "Doc2Vec content matching", "pattern documentation"),
            ("embed_item", "Embedding retrieval", "pattern documentation"),
            ("popularity", "Popularity prior", "reuse matrix"),
            ("embed_knn", "CF (embedding similarity)", "reuse matrix"),
            ("cf_jaccard", "CF (Jaccard)", "reuse matrix")]
UC2_VIEWS = [("all", "query"), ("all", "none"), ("content", "query"),
             ("content", "none"), ("nodul", "query"), ("nodul", "none")]
VERDICT_WORD = {"a>b": "beats", "a<b": "loses to"}


def uc1_left_out(rows: list[dict], labels: dict | None = None) -> tuple[str, int]:
    """The ontologies UC1 leaves out because some of their entity IRIs are file:
    IRIs that carry a local path (excluded_hosts.csv of the ground-truth folder),
    as "two GitHub ontologies", and how many they are."""
    labels = labels or PORTION_LABEL
    n = Counter(r["dataset"] for r in rows if num(r.get("n_machine_path_iris")) > 0)
    order = sorted(n, key=lambda ds: (DS_ORDER.index(ds) if ds in DS_ORDER else len(DS_ORDER), ds))
    counts = dict(zip(order, site_stats.count_words(*(n[ds] for ds in order))))
    return (" and ".join(f"{counts[ds]} {labels.get(ds, ds)} "
                         f"ontolog{'y' if n[ds] == 1 else 'ies'}" for ds in order), sum(n.values()))


def uc2_power_text(r: dict) -> str:
    """A row of reco_power.csv in the page's words, built from its columns: the
    row's own ``statement`` starts with an internal key (noOBO/all/query:) and has
    no full stop. Ontologies, groups and comparisons are counts of different kinds,
    each written by its own value; the last sentence counts comparisons twice,
    written alike ("Seven of the 10 comparisons have that many.")."""
    w = site_stats.count_word
    n, groups, family, need, can = (num(r[k]) for k in ("n", "n_groups", "holm_family_size",
                                                        "min_nontied_groups", "n_comparisons_that_can_pass"))
    comparisons = f"comparison{'s' if family != 1 else ''}"
    if can:
        a, b = site_stats.count_words(can, family, start=True)
        last = f"{a} of the {b} {comparisons} {'has' if can == 1 else 'have'} that many."
    else:
        last = f"None of the {w(family)} {comparisons} has that many."
    return (f"{PORTION_LABEL.get(r['dataset'], r['dataset'])} has {w(n)} ontolog{'y' if n == 1 else 'ies'} "
            f"in {w(groups)} group{'s' if groups != 1 else ''}. With Holm over {w(family)} {comparisons}, a "
            f"comparison needs at least {w(need)} non-tied group{'s' if need != 1 else ''}, all in one "
            f"direction, to reach p < {fnum(r['alpha']):g}, and only if its p is the smallest of the "
            f"family. {last}")


def uc1_label(row: str) -> str:
    base, _, sub = row.partition(":")
    lab = dict((k, v) for k, v, _g in UC1_ROWS).get(base, base)
    if sub:
        if row in dict(UC1_SENS):
            return dict(UC1_SENS)[row]
        lab += " · " + dict(UC1_SUBROWS).get(":" + sub, sub)
    return lab


def page_use_cases(ctx: dict) -> str:
    """UC1 = extraction, UC2 = recommendation -- the manuscript's numbering."""
    u1, u2 = ctx["uc1"], ctx["uc2"]
    f3 = lambda v: f"{fnum(v):.3f}".replace("-", "−")  # noqa: E731

    # ---- UC1 ------------------------------------------------------------
    S: dict[tuple, dict] = {}
    for r in u1.get("summary", []):
        if r["variant"] == "hashed" and r["view"] == "all":
            S[(r["dataset"], r["row"], r["metric"])] = r
    blocks = u1.get("blocks", {})
    ngroups = u1.get("n_groups", {})

    def uc1_line(ds: str, row: str, label: str) -> list | None:
        a = S.get((ds, row, "ari"))
        if a is None:
            return None
        cell = lambda m: f3(S[(ds, row, m)]["mean"]) if (ds, row, m) in S else "—"  # noqa: E731
        bl = blocks.get((ds, row))
        return [label, f"{f3(a['mean'])} [{f3(a['gci_lo'])}, {f3(a['gci_hi'])}]",
                cell("ceaf_f1"), cell("mf1_penalised"), cell("mf1_legacy"),
                f"{bl:.2f}" if bl is not None else "—"]

    def uc1_table(ds: str) -> str:
        rows = []
        for key, lab, _g in UC1_ROWS:
            ln = uc1_line(ds, key, f"**{lab}**" if _g == "embedding" else lab)
            if ln:
                rows.append(ln)
            if _g == "embedding":
                for sub, slab in UC1_SUBROWS:
                    ln = uc1_line(ds, key + sub, f"&nbsp;&nbsp;↳ {slab}")
                    if ln:
                        rows.append(ln)
        return md_table(["Row", "ARI [95% CI over groups]", "CEAF F₁", "mF₁",
                         "mF₁ (published)", "Blocks / ontology"], rows)

    def n_of(ds: str) -> int:
        r = S.get((ds, "one_cluster", "ari"))
        return num(r["n"]) if r else 0

    P = [r for r in u1.get("paired", []) if r["variant"] == "hashed"
         and r["view"] == "all" and r["metric"] == "ari"]

    def sg(v) -> str:  # signed, with a typographic minus; labels are untouched
        return f"{fnum(v):+.3f}".replace("-", "−")

    def paired_text(r: dict) -> str:
        word = VERDICT_WORD.get(r["verdict"], "is not shown to differ from")
        return (f"{uc1_label(r['a'])} **{word}** {uc1_label(r['b'])} "
                f"({sg(r['mean_delta'])} [{sg(r['gci_lo'])}, {sg(r['gci_hi'])}], "
                f"groups {r['g_wins']}/{r['g_losses']}/{r['g_ties']}, "
                f"Holm p = {fnum(r['p_holm_group']):.3g})")

    def uc1_findings(ds: str) -> str:
        rows = [r for r in P if r["dataset"] == ds and r["family"] == "main"
                and r["verdict"] in VERDICT_WORD]
        return "\n".join(f"* {paired_text(r)}" for r in rows) or \
            "* No comparison is shown to differ (both tests agreeing) in this dataset."

    def uc1_all(ds: str) -> str:
        rows = [[uc1_label(r["a"]), uc1_label(r["b"]),
                 f"{fnum(r['mean_delta']):+.3f}".replace("-", "−"),
                 f"[{fnum(r['gci_lo']):+.3f}, {fnum(r['gci_hi']):+.3f}]".replace("-", "−"),
                 f"{r['g_wins']}/{r['g_losses']}/{r['g_ties']}",
                 f"{fnum(r['p_holm_group']):.3g}",
                 VERDICT_WORD.get(r["verdict"], "not shown")]
                for r in P if r["dataset"] == ds]
        t = md_table(["A", "B", "Δ ARI", "95% CI (groups)", "Groups W/L/T",
                      "Holm p", "Verdict"], rows, "llrrrrl")
        return "\n".join("    " + ln for ln in t.splitlines())

    orc = [[PORTION_LABEL[r["dataset"]], uc1_label(r["config"]), f3(r["unsup"]),
            f3(r["oracle"]), f3(r["grid_null"]),
            f"{f3(r['gap'])} [{f3(r['gap_ci_lo'])}, {f3(r['gap_ci_hi'])}]",
            f"{f3(r['oracle_minus_null'])} [{f3(r['omn_ci_lo'])}, {f3(r['omn_ci_hi'])}]"]
           for r in u1.get("oracle", []) if r["variant"] == "hashed"
           and r["view"] == "all" and r["metric"] == "ari"]
    sens = []
    for ds in ("github", "noOBO"):
        for key, lab in UC1_SENS:
            ln = uc1_line(ds, key, f"{PORTION_LABEL[ds]} · {lab}")
            if ln:
                sens.append(ln)
    u1dir = ctx.get("uc1_rel", "use-cases/odp-extraction/stats/uc1-v210")

    # ---- UC2 ------------------------------------------------------------
    H = {(r["dataset"], r["view"], r["mask"], r["recommender"]): r
         for r in u2.get("headline", [])}

    def uc2_table(ds: str) -> str:
        rows = []
        for key, lab, info in UC2_RECO:
            r = H.get((ds, "all", "query", key))
            if r:
                rows.append([lab, info, f"{fnum(r['map']):.3f}",
                             f"[{fnum(r['cluster_ci_lo']):.3f}, {fnum(r['cluster_ci_hi']):.3f}]",
                             f"{fnum(r['p_at_1']):.3f}", f"{fnum(r['r_at_10']):.3f}",
                             f"{fnum(r['ndcg_at_10']):.3f}", f"{fnum(r['mrr']):.3f}"])
        return md_table(["Recommender", "Sees", "MAP", "95% CI (groups)", "P@1",
                         "R@10", "nDCG@10", "MRR"], rows, "llrrrrrr")

    def head_n(ds: str) -> tuple[int, int]:
        r = H.get((ds, "all", "query", "random"))
        return (num(r["n"]), num(r["n_groups"])) if r else (0, 0)

    T = [r for r in u2.get("paired", [])]

    def uc2_pairs(ds: str, view: str = "all", mask: str = "query") -> str:
        rows = [[r["comparison"], f"{fnum(r['mean_delta']):+.3f}".replace("-", "−"),
                 f"[{fnum(r['ci_lo']):+.3f}, {fnum(r['ci_hi']):+.3f}]".replace("-", "−"),
                 r["group_win_loss_tie"], f"{fnum(r['p_sign_groups_holm']):.3g}",
                 "yes" if r.get("can_reach_alpha") == "yes" else "no",
                 f"**{VERDICT_WORD[r['verdict']]}**" if r["verdict"] in VERDICT_WORD
                 else "not shown"]
                for r in T if r["dataset"] == ds and r["view"] == view and r["mask"] == mask]
        return md_table(["Comparison (A vs B)", "Δ MAP", "95% CI (groups)", "Groups W/L/T",
                         "Holm p", "Can pass", "A … B"], rows, "lrrrrcl")

    def verdict_matrix(ds: str) -> str:
        comps = [r["comparison"] for r in T if r["dataset"] == ds
                 and r["view"] == "all" and r["mask"] == "query"]
        idx = {(r["comparison"], r["view"], r["mask"]): r for r in T if r["dataset"] == ds}
        sym = {"a>b": "A ▲", "a<b": "A ▼"}
        rows = [[c] + [sym.get(idx.get((c, v, m), {}).get("verdict", ""), "·")
                       for v, m in UC2_VIEWS] for c in comps]
        return md_table(["Comparison (A vs B)"] + [f"{v} / {m}" for v, m in UC2_VIEWS],
                        rows, "l" + "c" * len(UC2_VIEWS))

    power = [r for r in u2.get("power", []) if r["view"] == "all" and r["mask"] == "query"]
    dul = {}
    for r in u2.get("dul", []):
        if r["view"] == "all" and r["mask"] == "query":
            dul[(r["dataset"], r["recommender"], r["subset"])] = r
    dul_rows = []
    for ds in ("github", "noOBO"):
        for key, lab, _i in UC2_RECO:
            w, wo = dul.get((ds, key, "truth_with_dul")), dul.get((ds, key, "truth_without_dul"))
            if w and wo:
                dul_rows.append([PORTION_LABEL[ds], lab,
                                 f"{fnum(w['map']):.3f} (n = {w['n']})",
                                 f"{fnum(wo['map']):.3f} (n = {wo['n']})"])
    u2dir = ctx.get("uc2_rel", "use-cases/odp-recommendation/results_v2.1.0/stats")
    ver = ctx.get("rq_version", "v2.1.0")
    gtdir = ctx.get("uc1_gt_rel", "use-cases/odp-extraction/benchmark/uc1/v2.1.0")
    gm = ctx.get("uc1_gt", {})
    go, gp = gm.get("n_ontologies", {}), gm.get("n_pairs", {})

    def per_onto(ds: str) -> str:
        return f"{gp.get(ds, 0) / go[ds]:.2f}" if go.get(ds) else "—"
    gh_n, gh_g = head_n("github")
    pr_n, pr_g = head_n("noOBO")
    left, n_left = uc1_left_out(ctx.get("uc1_excluded", []))
    left_text = (f" UC1 leaves out {left} because some of {'its' if n_left == 1 else 'their'} entity "
                 "IRIs are `file:` IRIs that carry a local path." if n_left else "")
    # the median as the paper takes it: the mean of the two middle ontologies of an
    # even number. The release's dataset_statistics.csv, and with it the Statistics and
    # Datasets pages, takes the upper one, so the sentence names its rule.
    dosdp = [f["entities"] for f in (((ctx.get("stats_payload") or {}).get("sizes") or {})
                                     .get("OBO") or {}).get("files", [])]
    dosdp_text = (f", and its ontologies have a median of {statistics.median(dosdp):,.0f} entities"
                  + (", the mean of the two middle ones" if len(dosdp) % 2 == 0 else "")
                  if dosdp else "")

    return f"""# Use cases

Two demonstrations that the dataset can be used, not only described. The
numbering is the paper's: **UC1** uses the dataset as *ground truth* for
extracting pattern instances, **UC2** as *training signal* for recommending
patterns. Both run on dataset {ver}, on the ontologies the gate keeps; DOS-DP
is not part of either (its templates are generated{dosdp_text}). How to re-run
both: [Reproduce](reproduce.md#use-cases).

## UC1 · Automatic ODP extraction

**Task.** Given an ontology, a method partitions all of its entities into
blocks, each meant to be one pattern instance, plus a "no pattern" block. The
ground truth of an ontology–pattern pair is the set of the pattern's entities the
ontology reuses. Methods read the **hashed twin** of the corpus, in which no
namespace reveals a pattern; the plain corpus is a sensitivity check.{left_text}

**Metrics.** The primary metric is the adjusted Rand index (ARI) over all
entities, which scores a random partition at about zero. Secondary: the
entity-based CEAF F₁, and the matched F₁ of earlier work, once with unmatched
blocks and instances scored as zero (*mF₁*) and once as published (unmatched
blocks ignored, which rewards many small blocks). Intervals are 95% bootstrap
intervals over **groups** (repositories, or curated project families, merged
when two of their ontologies are near-duplicates): {ngroups.get('github', '?')}
groups on GitHub, {ngroups.get('noOBO', '?')} in Paper &amp; Repository. A paired
difference is a finding only when the interval over groups and the exact sign
test over groups (Holm-corrected) point the same way.

**Rows.** Embedding rows choose their configuration per ontology by silhouette,
without the ground truth. Each is followed by a random partition with the same
block count, one with the same block sizes, the *oracle* (the best grid
configuration chosen with the ground truth, an upper bound) and the best of as
many random partitions, which shows what the oracle's selection alone buys.
*Blocks / ontology* is the mean number of predicted blocks.

### GitHub (n = {n_of('github')})

{uc1_table('github')}

### Paper &amp; Repository (n = {n_of('noOBO')})

{uc1_table('noOBO')}

Ground-truth instances per ontology: {per_onto('github')} on GitHub ({gp.get('github', 0)} in {go.get('github', 0)}) and {per_onto('noOBO')} in
Paper &amp; Repository ({gp.get('noOBO', 0)} in {go.get('noOBO', 0)}).

### What differs, and what does not

Findings on ARI (hashed corpus, all instances), where both tests agree:

**GitHub**

{uc1_findings('github')}

**Paper &amp; Repository**

{uc1_findings('noOBO')}

??? note "Every paired comparison on GitHub (ARI)"

{uc1_all('github')}

??? note "Every paired comparison in Paper &amp; Repository (ARI)"

{uc1_all('noOBO')}

### The oracle's advantage

Silhouette selection against the oracle and against the best of as many random
partitions, on ARI. *Gap* is oracle minus silhouette; *oracle − null* is oracle
minus the best random partition: an interval that includes zero means the
oracle's advantage is no larger than what selection alone gives.

<div id="odp-uc1" class="odp-viz" data-src="data/uc1.json"></div>

{md_table(["Dataset", "Configuration", "Silhouette", "Oracle", "Best random",
           "Gap [95% CI]", "Oracle − null [95% CI]"], orc, "llrrrrr")}

### Sensitivity

Ławrynowicz et al.'s method mined at an absolute support of 4 ontologies instead
of the paper's rule (1% of the non-empty forests):

{md_table(["Row", "ARI [95% CI over groups]", "CEAF F₁", "mF₁", "mF₁ (published)",
           "Blocks / ontology"], sens)}

The full table, the plain-corpus results and the view of instances with at
least three entities are in [`{u1dir}/`]({TREE}{u1dir}) (`summary.csv`,
`paired.csv`, `oracle.csv`, `per_ontology.csv`, `table8_*.tex`); the frozen ground
truth is in [`{gtdir}/`]({TREE}{gtdir}).

## UC2 · ODP recommendation

**Task.** A recommender sees an ontology it was not trained on and returns ten
patterns, ranked. The truth is the set of patterns the ontology reuses. Six
recommenders differ in what they may see: *random* sees nothing; *Doc2Vec* (a
re-implementation of ODPReco's content matching) and *embedding retrieval*
(`all-MiniLM-L6-v2`) see the pattern documentation and the test ontology's text;
*popularity* sees only how often each pattern is reused in the training folds;
the two collaborative filters recommend what the 15 most similar training
ontologies reuse.

**Protocol.** Frozen before the {ver} run (`PROTOCOL.md`, hash-checked by every
run). Ontologies are grouped by repository (in Paper &amp; Repository by curated
project family), groups joined by a near-duplicate are merged, and folds are
formed from whole groups: grouped five-fold cross-validation repeated five
times. In the headline **mask `query`**, the test ontology's pattern terms, with
their labels and comments, are removed, so that no recommender can read the
answer from the ontology; **mask `none`** is the unmasked sensitivity check.
View **`all`** ranks every pattern; **`content`** ranks content patterns only;
**`nodul`** removes DUL.

**Statistics.** The test metric is MAP; P@1, R@10, nDCG@10 and MRR are
descriptive. A comparison from the fixed family of ten per dataset, view and
mask is a finding only when the 95% cluster-bootstrap interval of the mean
difference and the exact sign test over groups (Holm-adjusted within the
family) point the same way.

### Headline: view `all`, mask `query`

**GitHub** (n = {gh_n}, {gh_g} groups)

{uc2_table('github')}

**Paper &amp; Repository** (n = {pr_n}, {pr_g} groups)

{uc2_table('noOBO')}

### Paired comparisons (view `all`, mask `query`)

*Can pass*: whether the comparison has enough non-tied groups for the
Holm-adjusted sign test to reach p < 0.05 at all.

**GitHub**

{uc2_pairs('github')}

<div id="odp-uc2" class="odp-viz" data-src="data/uc2.json"></div>

**Paper &amp; Repository**

{uc2_pairs('noOBO')}

{"".join(f"> {uc2_power_text(r)}" + chr(10) for r in power if r['dataset'] == 'noOBO')}
### The same comparisons in every view and mask

▲: A beats B; ▼: A loses to B; ·: not shown to differ.

**GitHub**

{verdict_matrix('github')}

**Paper &amp; Repository**

{verdict_matrix('noOBO')}

### DUL

DUL is the most reused pattern, and a recommender that ranks it first is right
for every ontology that reuses it. MAP (view `all`, mask `query`) separately for
the ontologies whose truth contains DUL and for those whose truth does not:

{md_table(["Dataset", "Recommender", "Truth with DUL", "Truth without DUL"], dul_rows)}

The per-view tables, the paired tests, the power statements and the DUL split are
in [`{u2dir}/`]({TREE}{u2dir}).

!!! note "What is *not* claimed"
    The Doc2Vec recommender is a faithful re-implementation of ODPReco's content
    matching, not the original system, so the comparison is to the *approach*,
    not to published ODPReco numbers. The figures of the submitted version came
    from one 70/30 split without groups or masking and are withdrawn.
"""


# The files `--max-mb 100` does not re-parse (the reproduce page). No table of the
# repository records file sizes (rq3_hosts.csv has the kept files only, and the
# largest file, noOBO/cco, is not kept), so their number is typed, with the release
# it was counted on; reproduce.yml's job summary lists the files by name.
OVER_100_MB = {"release": "v2.1.0", "files": "the five largest ontologies"}


def page_reproduce(ctx: dict) -> str:
    """How to re-run every number on the site, from the archived corpus."""
    rec = ctx.get("zenodo_record") or "<record>"
    doi = ctx.get("zenodo_doi") or ""
    ver = ctx.get("rq_version", "v2.1.0")
    vtag = ver.replace(".", "")          # v2.1.0 -> v210: the suffix of the UC1 raw run folders
    rq_rel = ctx.get("rq_rel", "pipeline/out/rq_" + ver)
    # The RQ and use-case results belong to the version the paper reports. After
    # a newer release, release-iri/ and archive.json hold the newer one, so the
    # commands name that version's tag and its own Zenodo record.
    rq_record = next((r.get("zenodo_record") for r in ctx.get("history", [])
                      if r.get("tag") == ver and r.get("zenodo_record")), rec)
    uc1_dir = "use-cases/odp-extraction/"
    gt_local = ctx.get("uc1_gt_rel", uc1_dir + "benchmark/uc1/" + ver).removeprefix(uc1_dir)
    stats_local = ctx.get("uc1_rel", uc1_dir + "stats/uc1-" + vtag).removeprefix(uc1_dir)
    n_uc2 = {r["dataset"]: num(r["n"]) for r in ctx.get("uc2", {}).get("headline", [])
             if r["view"] == "all" and r["mask"] == "query" and r["recommender"] == "random"}
    left, n_left = uc1_left_out(ctx.get("uc1_excluded", []), PORTION_LABEL_JSON)   # in a code block: no entity
    left_note = (f" ({left} with file: IRIs {'is' if n_left == 1 else 'are'} excluded,\n"
                 "#    see $GT/excluded_hosts.csv)" if n_left else "")
    return f"""# Reproduce the results

Everything on this site is computed from files in this repository and the corpus
archived on Zenodo{f" ([{doi}](https://doi.org/{doi}))" if doi else ""}. This page
collects the commands, in order. Each step's own README has the details; the
commands below are copied from them. Heavy steps (the OWL API measurements on
DOS-DP, the UC1 embedding grids) need a large machine; everything else runs on
a laptop.

## Environment

* **Python 3.11** with **libexpat below 2.11** — the parser version decides
  whether one ontology parses at all, so the gate's verdicts depend on it. The
  workflows pin Python 3.11.18, which bundles libexpat 2.9.0. Check yours with
  `python -c "import pyexpat; print(pyexpat.EXPAT_VERSION)"`.
* The pinned RDF stack: `pip install -r pipeline/requirements-reproduce.txt`
  (rdflib 7.6.0, pyparsing 3.0.9). `html5rdf` must not be installed.
* For RQ3: **Java 17** and **Maven 3**, to build the OWL API 5.5.1 measurement jar.
* For the use cases: their own `requirements.txt` (below). No GPU is needed.
* The corpus files are third-party downloads: run the tools with `python -I`.
* On Windows, unpack the corpus to a short path such as `C:\\c`: deep ontology
  folders exceed 260 characters and silently fail to open otherwise.

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
pip install -r pipeline/requirements-reproduce.txt
```

## Get the corpus

The tables are in this repository under `release-iri/`; the ontology files are
on Zenodo. `corpus.zip` holds the files as harvested; `corpus-hashed.zip` holds
the IRI-hashed twin that UC1's methods read.

```bash
record=$(python -c "import json; print(json.load(open('release-iri/archive.json'))['zenodo_record'])")
curl -L -o corpus.zip        "https://zenodo.org/api/records/$record/files/corpus.zip/content"
curl -L -o corpus-hashed.zip "https://zenodo.org/api/records/$record/files/corpus-hashed.zip/content"
unzip -q corpus.zip                                     # -> corpus/{{github,noOBO,OBO}}/
```

(`release-iri/archive.json` names the record: currently {rec}.)

## The release: verify and re-gate

```bash
# 1. every archived ontology file is byte-identical to the one the gate hashed
python pipeline/verify_reproduction.py hashes --manifest release-iri/MANIFEST.csv --corpus corpus

# 2. re-running the gate gives the released verdicts
mkdir regate-root
ln -s "$PWD/corpus/github" regate-root/github_dataset   # the gate's name for it
ln -s "$PWD/corpus/noOBO"  regate-root/noOBO
ln -s "$PWD/corpus/OBO"    regate-root/OBO
python pipeline/build_manifest.py --data-root regate-root --out regate --max-mb 100
python pipeline/verify_reproduction.py compare --release release-iri/MANIFEST.csv \\
    --regated regate/MANIFEST.csv --additions release-iri/additions
```

`--max-mb 100` skips re-parsing the files above 100 MB, which in {OVER_100_MB['release']} are
{OVER_100_MB['files']} (step 1 still checks their files); `--max-mb 0` re-parses
everything. The views and the audit are
rebuilt from a gated manifest with `pipeline/audit_filters.py` and
`pipeline/build_release.py`; a major version gates the whole
archive again with `pipeline/rebuild_release.py`. See the
[README]({BLOB}README.md#reproducing).

## Research questions

The commands of this section and the next reproduce the results of **{ver}**, the
version the paper reports, so they need that version's release tables and corpus,
also when a newer release exists:

```bash
git checkout {ver}                          # the release tables of {ver} in release-iri/
curl -L -o corpus.zip        "https://zenodo.org/api/records/{rq_record}/files/corpus.zip/content"
curl -L -o corpus-hashed.zip "https://zenodo.org/api/records/{rq_record}/files/corpus-hashed.zip/content"
unzip -q corpus.zip
```

`pipeline/run_rq_stats.py` computes RQ1–RQ3. RQ3 measures every file with the
OWL API 5.5.1 jar built from `pipeline/owlapi-metrics/`:

```bash
mvn -B package -f pipeline/owlapi-metrics/pom.xml       # Java 17; runs the jar's tests
JAR=pipeline/owlapi-metrics/target/owlapi-metrics-1.1.0-all.jar

# GitHub and Paper & Repository: RQ1-RQ3 in one run
python pipeline/run_rq_stats.py --manifest release-iri/MANIFEST.csv \\
    --corpus corpus --datasets github noOBO --out OUT_GH_PR \\
    --owlapi-jar $JAR --owlapi-xmx 3g --owlapi-timeout 300

# DOS-DP: one run per ontology, each in a JVM of its own; a failure is retried
# with a larger heap, then without annotation axioms (repeat for each of the 8)
python pipeline/run_rq_stats.py --manifest release-iri/MANIFEST.csv \\
    --corpus corpus --datasets OBO --ontologies maxo --out OUT_OBO_maxo \\
    --owlapi-jar $JAR --owlapi-xmx 16g --owlapi-timeout 3600 \\
    --owlapi-one-host-per-jvm --owlapi-retry-xmx 64g \\
    --owlapi-retry-without-annotations

# every table, from the row-level files of the runs (no parsing, no measuring)
python pipeline/run_rq_stats.py --rows-from OUT_GH_PR OUT_OBO_maxo ... --out OUT_ALL
```

The published tables are in [`{rq_rel}/`]({TREE}{rq_rel});
`summary.json` there keeps each source run's settings. The DOS-DP ontologies
need up to 64 GB of heap.

## Use cases

### UC1 · extraction

From `use-cases/odp-extraction`, after
`pip install -r use-cases/odp-extraction/requirements.txt` (see its
[README]({BLOB}use-cases/odp-extraction/README.md)):

```bash
REL=../../release-iri
PLAIN=C:/odp{vtag[1:]}/plain              # short link -> the corpus (github/, noOBO/)
HASHED=C:/odp{vtag[1:]}/hashed            # short link -> the hashed twin
GT={gt_local}            # committed
GROUPS=../odp-recommendation/groups/{ver}/groups.csv
RAW=results/uc1-{ver}-raw.tar.gz

# 1. re-derive the ground truth for the published population and compare it
#    with the committed files{left_note}
python -I tools/make_gt.py --release $REL --corpus-root $PLAIN \\
    --ids $GT/population_ids.txt --out gt-check
# 2. embedding grids, both corpora (resumable)
python -I tools/run_uc1.py --population $GT/gt_hosts.jsonl \\
    --corpus-root $HASHED --variant hashed --out results/uc1-{vtag}-hashed --workers 4
python -I tools/run_uc1.py --population $GT/gt_hosts.jsonl \\
    --corpus-root $PLAIN --variant plain --out results/uc1-{vtag}-plain --workers 4
# 3. published methods and structural rows, both corpora; 3b: support-4 rows
python -I tools/run_method_eval.py --manifest $REL/MANIFEST.csv \\
    --data-root $HASHED --corpus-layout release --datasets github noOBO \\
    --subset reuse --emit-predictions --corpus-name hashed \\
    --out results/uc1-{vtag}-methods-hashed
python -I tools/run_method_eval.py --manifest $REL/MANIFEST.csv \\
    --data-root $PLAIN --corpus-layout release --datasets github noOBO \\
    --subset reuse --emit-predictions --corpus-name plain \\
    --out results/uc1-{vtag}-methods-plain
python -I tools/run_method_eval.py --manifest $REL/MANIFEST.csv \\
    --data-root $HASHED --corpus-layout release --datasets github noOBO \\
    --subset reuse --emit-predictions --corpus-name hashed \\
    --methods law_ap law_cfp --law-min-support 4 --row-suffix :support4 \\
    --out results/uc1-{vtag}-methods-hashed-support4
# 4. the raw outputs as one deterministic archive; 5. every number of the table
python -I tools/pack_uc1.py --out $RAW \\
    --run hashed=results/uc1-{vtag}-hashed --run plain=results/uc1-{vtag}-plain \\
    --methods hashed=results/uc1-{vtag}-methods-hashed \\
    --methods plain=results/uc1-{vtag}-methods-plain \\
    --methods hashed=results/uc1-{vtag}-methods-hashed-support4
python -I tools/score_uc1.py --gt $GT --groups $GROUPS \\
    --run hashed=results/uc1-{vtag}-hashed --run plain=results/uc1-{vtag}-plain \\
    --methods hashed=results/uc1-{vtag}-methods-hashed/predictions.jsonl \\
    --methods hashed=results/uc1-{vtag}-methods-hashed-support4/predictions.jsonl \\
    --methods plain=results/uc1-{vtag}-methods-plain/predictions.jsonl \\
    --raw-archive $RAW --out {stats_local} --workers 4
```

Before reading a number, check `{stats_local}/score_meta.json`: `gt.consistent`
true, and no missing run record, run error, universe mismatch or unexpected twin
difference.

### UC2 · recommendation

From `use-cases/odp-recommendation`, after
`pip install -r use-cases/odp-recommendation/requirements.txt` (PowerShell; see
its [README]({BLOB}use-cases/odp-recommendation/README.md#run-it)). The run stops if
`PROTOCOL.md` differs from `PROTOCOL.sha256` or if the frozen groups are stale.

```powershell
$lib = @("--library", "odpa=<ODPA checkout, commit bab4d82>",
         "--library", "manchester=<Manchester ODP checkout>",
         "--library", "dos-dp=<DOS-DP checkout>",
         "--library", "industrial=<IS-ODP checkout>")
$common = @("--release", "..\\..\\release-iri", "--corpus", "<{ver} corpus root>",
            "--groups", "groups\\{ver}\\groups.csv", "--verify-sha",
            "--masks", "query,none", "--views", "all,content,nodul",
            "--n-jobs", "4", "--cache-dir", "<cache dir>", "--out", "<results dir>")
python -m recobench.run @common @lib --dataset noOBO --expect-n {n_uc2.get('noOBO', 0)}
python -m recobench.run @common @lib --dataset github --expect-n {n_uc2.get('github', 0)} `
    --search-set ..\\..\\MultiSource\\report\\github.csv `
    --search-set <harvest run 1>\\report\\results.csv --search-set <harvest run 2>\\report\\results.csv
python tools\\make_stats.py --results <results dir>
python tools\\make_table.py --stats-dir <results dir>\\stats
```

## This site

```bash
pip install -r pipeline/requirements-site.txt      # the versions the Pages workflow pins
python pipeline/site_graphs.py build --release release-iri --cache .cache/corpus --out docs
python pipeline/gen_site.py --release release-iri --out docs
ONTOINK_REASONER=none mkdocs build --strict
```

`site_graphs.py` draws the graphs of the patterns page from the release's
`corpus.zip`, which it downloads from the Zenodo record and checks against the
record's md5 and size; `gen_site.py` reads the release tables, the RQ tables and
the use-case results, and the page figures come from them. The build needs network
access: `site_graphs.py` downloads `corpus.zip`, `gen_site.py` reads the Zenodo
record for the archive sizes, and the privacy plugin downloads the fonts and the D3
script so that the site serves them itself.

## Tests

```bash
python -m pytest MultiSource/tests pipeline/tests
python -m pytest use-cases/odp-extraction/tests
```
"""


def page_patterns(ctx: dict) -> str:
    pats = ctx["shipped_patterns"]
    top = ctx["pattern_usage"]
    listing = "\n".join(
        f'<button class="odp-chip" data-pattern="{p}">{p} '
        f'<span>{top.get(p, 0)}</span></button>' for p in pats)
    # The most-reused pattern is the one worth rendering in full. The fence takes
    # ontoink's YAML form and points at the Turtle twin: ontoink parses with
    # format="turtle" unconditionally, and passing the RDF/XML through a
    # `--8<--` snippet include made yaml.safe_load return a string, so
    # `config["source"]` raised TypeError on every build.
    first = (max(pats, key=lambda p: top.get(p, 0)) if pats else None)
    stats = ctx.get("pattern_stats", {})
    rep = (ctx.get("viewer") or {}).get("report") or {}
    viewer = ""
    w = site_stats.count_word
    if first:
        import html
        st = stats.get(first, {})
        n_cls, n_obj, n_dat = (site_stats.count_words(st["n_classes"], st["n_object_properties"],
                                                      st["n_datatype_properties"]) if st else ("", "", ""))
        detail = (f"It declares {n_cls} class{'es' if st['n_classes'] != 1 else ''}, "
                  f"{n_obj} object "
                  f"propert{'ies' if st['n_object_properties'] != 1 else 'y'} and "
                  f"{n_dat} data "
                  f"propert{'ies' if st['n_datatype_properties'] != 1 else 'y'}."
                  if st else "")
        left = "; ".join(f"`{r['key']}` ({html.escape(r['reason'])})" for r in rep.get("left_out", []))
        counts = (f"{rep['graphs']:,} of the {rep['hosts']:,} kept GitHub and Paper &amp; Repository "
                  f"ontologies and {rep['pattern_graphs']:,} patterns can be drawn"
                  + (f"; left out: {left}" if left else "") + ". " if rep else "")
        viewer = f"""
## Draw a pattern or an ontology

The panel starts with **`{first}`**, the most reused pattern, reused by
**{top.get(first, 0)}** ontologies. {detail} Click a pattern disc or chip, or an
ontology dot, in the figure above, or search for an ontology by its identifier, and
the panel draws it. An ontology opens with the entities of the patterns it reuses
highlighted; its table narrows the highlight to one pattern and lists the reused
entities the drawing does not show, with the reason. Each drawing has its own link,
for example `#pattern=agentrole`. Click any node for its IRI, type and connected axioms.

<div id="odp-viewer" class="odp-viewer" data-src="data/viewer.json"></div>

```ontoink
source: patterns/{first}.ttl
height: 560px
editor: false
```

<div class="odp-note" markdown>
{counts}In the drawings and their Turtle, email addresses were removed; names are
kept, and each ontology's table links to its source file. DOS-DP ontologies are not
drawn: they are generated from templates and very large, and the figure above leaves
them out for the same reason.
</div>
"""

    n_reused = ctx.get("n_reused_patterns", len(pats))
    n_varying = sum(1 for c in ctx.get("pattern_denominators", {}).values() if len(c) > 1)
    vendored_mb = sum(f.stat().st_size for f in
                      (ctx["out"] / "patterns").glob("*.ttl")) / 1e6
    w_varying, w_reused = site_stats.count_words(n_varying, n_reused)
    short = n_reused - len(pats)
    shortfall = ("" if not short else
                 f" {w(short, start=True)} of them {'have' if short != 1 else 'has'} no retrievable source "
                 f"file and {'are' if short != 1 else 'is'} listed without a rendering.")

    return f"""# Patterns

The **{n_reused} patterns reused** by the GitHub and Paper &amp; Repository
portions.{shortfall}

<div class="odp-note" markdown>
The {len(pats)} patterns rendered here total {vendored_mb:.1f} MB and ship with
this site. The {len(ctx["all_patterns"]) - n_reused} DOS-DP templates reused by the
OBO portion are mechanically generated from YAML and far larger — they live on
[Zenodo](download.md) with the corpus.
</div>

## Which ontology reuses which pattern

Every edge is one ontology–pattern pair, coloured by **how much of the pattern is
present** — from under a tenth of it to the whole thing. Discs are patterns,
sized by how many ontologies reuse them; the small dots are ontologies.

**Click a pattern** for what it declares and how its reuse is distributed. Drag
to pull nodes apart, scroll to zoom, and click empty space to clear a selection.

<div id="odp-constellation" class="odp-viz odp-viz--tall" data-src="data/constellation.json"></div>

<div class="odp-note" markdown>
Coverage is measured against the entity set of the *local copy* of the pattern
that each ontology ships, which is what the release divides by to get
`coverage_pct`. Those copies are not always identical — for {w_varying} of the
{w_reused} patterns they disagree on how many entities the pattern has — so a
pattern's panel reports the range where one exists rather than a single size.
</div>

## Browse

Click a chip to isolate that pattern in the graph above and draw it in the panel below.

<div class="odp-chips">
{listing}
</div>

{viewer}
"""


def page_datasets(ctx: dict) -> str:
    s = ctx["stats"]
    med = {r["dataset"]: num(r["median_entities_per_ontology"]) for r in s}
    rows = "\n".join(
        f"| [`{r['dataset']}`](download.md) | {num(r['n_ontologies']):,} | "
        f"{num(r['n_pairs']):,} | {num(r['n_distinct_patterns']):,} | "
        f"{num(r['n_complete_pairs']):,} | "
        f"{fnum(r['mean_patterns_per_ontology']):.2f} | "
        f"{num(r['median_entities_per_ontology']):,} |"
        for r in sorted(s, key=lambda x: VIEW_ORDER.index(x["dataset"])
                        if x["dataset"] in VIEW_ORDER else 99))

    return f"""# Datasets

Three corpus portions × two reuse levels. A **view** is a filter over the
published corpus, not a copy of it — so nothing is duplicated and you can always
inspect what a view left out.

| View | Ontologies | Pairs | Patterns | Complete pairs | Mean patterns/onto | Median entities |
|---|---:|---:|---:|---:|---:|---:|
{rows}

*Median entities* is the release table's value (`dataset_statistics.csv`): for an
even number of ontologies it is the upper of the two middle ones, not their mean.

<div id="odp-views" class="odp-viz" data-src="data/views.json"></div>

## Reading a view

Each view directory contains `pairs.csv` — the ontology-to-pattern mapping, one
row per pair — plus per-ontology metadata and statistics.

| Column | Meaning |
|---|---|
| `ontology_id` | directory name under `corpus/` |
| `pattern` | pattern stem |
| `n_pattern_entities` | entities declared by the pattern |
| `n_reused_entities` | of those, how many occur in the ontology |
| `coverage_pct` | `100 × reused / pattern entities` |
| `complete_reuse` | 1 if every pattern entity occurs in the ontology |

!!! danger "DOS-DP is not comparable to the others"
    Its ontologies carry a median of tens of thousands of entities against {med.get('github-reuse', 0):,} on GitHub
    and {med.get('noOBO-reuse', 0):,} in Paper &amp; Repository, and its patterns are generated from YAML templates
    rather than chosen. Report it separately; never pool a single averaged figure
    across all three portions.
"""


def page_using(ctx: dict) -> str:
    """A task-oriented guide: pick a view, read the columns, avoid the traps."""
    s = {r["dataset"]: r for r in ctx["stats"]}
    g = {r["dataset"]: r for r in ctx["gate"]}
    kept = sum(num(r["kept_reuse"]) for r in ctx["gate"])
    disc = sum(num(r["discovered"]) for r in ctx["gate"])

    def cell(view: str, key: str) -> str:
        return f"{num(s.get(view, {}).get(key, 0)):,}"

    view_rows = "\n".join(
        f"| `{v}` | {cell(v, 'n_ontologies')} | {cell(v, 'n_pairs')} | "
        f"{cell(v, 'n_distinct_patterns')} | "
        f"{fnum(s.get(v, {}).get('mean_patterns_per_ontology', 0)):.2f} |"
        for v in VIEW_ORDER if v in s)

    gh_kept = num(g.get("github", {}).get("kept_reuse", 0))
    no_kept = num(g.get("noOBO", {}).get("kept_reuse", 0))
    ob_kept = num(g.get("OBO", {}).get("kept_reuse", 0))
    w_ob, w_gh, w_no = site_stats.count_words(ob_kept, gh_kept, no_kept)

    return f"""# Using the dataset

A practical guide: which view to load, what each column means, and the three
things that will otherwise catch you out.

## 1 · Pick a view

The release ships **six views** — three portions × two strictness levels. They
are not alternatives to be merged; each answers a different question.

| View | Ontologies | Pairs | Distinct patterns | Patterns/ontology |
|---|---:|---:|---:|---:|
{view_rows}

A `-reuse` view contains every ontology that reuses **at least one entity** of at
least one pattern. The matching `-complete` view keeps only those that reuse a
pattern **in full**, and is the stricter, smaller ground truth.

<div class="odp-note" markdown>
**Which one do I want?**

- Training a recommender, or measuring *how much* is reused → a `-reuse` view.
- Evaluating pattern *detection*, where a partial hit is not a hit → `-complete`.
- Reporting a single headline number over the whole corpus → don't. See §4.
</div>

## 2 · The files and their columns

Each view directory holds `pairs.csv`, `ontologies.csv`, `statistics.csv` and
`top_patterns.csv`. The two that matter:

=== "pairs.csv — one row per (ontology, pattern)"

    | Column | Meaning |
    |---|---|
    | `ontology_id` | stable id; also the directory name under `corpus/` |
    | `pattern` | pattern stem, e.g. `agentrole` |
    | `n_pattern_entities` | entities the **pattern** declares |
    | `n_reused_entities` | of those, how many appear in the ontology |
    | `coverage_pct` | `100 × n_reused / n_pattern_entities` — see §4 |
    | `complete_reuse` | `1` when coverage is 100% |

=== "ontologies.csv — one row per ontology"

    | Column | Meaning |
    |---|---|
    | `n_entities_wide` | all entities, including those only referenced |
    | `n_own_entities` | entities contributed **beyond** its patterns |
    | `n_gt_patterns` | patterns with a non-empty intersection |
    | `max_reuse_pct` | best coverage achieved over its patterns |

`MANIFEST.csv` at the release root is the **unfiltered** record: all {disc:,}
discovered ontologies, each with `stage_reached` and `drop_reason`. The gate is
recorded as metadata, never applied destructively — so you can disagree with any
rule and re-derive your own corpus from the manifest alone.

## 3 · Loading it

```python
import pandas as pd

pairs = pd.read_csv("release-iri/views/github-reuse/pairs.csv")

# ontology x pattern reuse matrix, the usual starting point
M = pairs.pivot_table(index="ontology_id", columns="pattern",
                      values="n_reused_entities", fill_value=0)

# ... or restrict to full reuse only
strict = pairs[pairs.complete_reuse == 1]
```

To re-derive the corpus under **your own** gate rather than ours:

```python
man = pd.read_csv("release-iri/MANIFEST.csv")
mine = man[(man.parsed == 1) & (man.n_own_entities >= 25)]   # your threshold
```

## 4 · Three things that will catch you out

!!! warning "`coverage_pct` is a share of the *pattern*, not of the ontology"
    It answers "how much of this pattern is present?", so a large ontology
    reusing one small pattern in full scores 100%. It is **not** a measure of how
    pattern-based the ontology is.

!!! danger "Never pool one average across the three portions"
    The DOS-DP portion is {w_ob} ontolog{'y' if ob_kept == 1 else 'ies'} against {w_gh} from GitHub and
    {w_no} from Paper &amp; Repository, but its ontologies carry orders of
    magnitude more entities and its patterns are generated from YAML templates
    rather than chosen by a modeller. A micro-average over the pooled corpus is
    dominated by it and reverses conclusions that hold per portion. Report the
    three separately, and say which averaging you used.

!!! note "The corpus is unfiltered by design"
    {disc:,} ontologies ship; {kept:,} pass the gate. If you load `corpus/`
    directly instead of a view, you are working with everything — including
    unparseable files, verbatim pattern copies and duplicates. Join against
    `MANIFEST.csv` on `ontology_id` and filter on `stage_reached`.

## 5 · Plain or hashed?

Each dataset has an IRI-anonymised twin (`corpus-hashed`, and `-hashed` siblings
of the views). Every IRI is replaced by a deterministic hash, so identical
entities stay aligned across files, but pattern namespaces are unrecognisable.

- **Evaluating a detection method** → use the hashed form. On the plain form a
  method can score well by recognising `ontologydesignpatterns.org` prefixes
  instead of learning structure.
- **Inspecting, curating or authoring** → use the plain form.

Hashed corpus files are N-Triples regardless of the original serialisation, and
`format_map.csv` records what each one was. Directory names are *not* hashed, so
the tree still aligns with the manifest.

## 6 · Citing it

Cite the Zenodo DOI for the data and the paper for the method — see
[Get the data](download.md).
"""


def mb(n: int | None) -> str:
    """A file size in MB, as the download page states it."""
    return f"{n / 1e6:,.0f} MB" if n else "size: see the Zenodo record"


def page_download(ctx: dict) -> str:
    zf = ctx.get("zenodo_files", {})
    hist = ctx.get("history") or []
    year = (hist[-1].get("date") or "")[:4] if hist else ""
    year_line = f"  year   = {{{year}}},\n" if year else ""
    return f"""# Get the data

<div class="odp-split" markdown>

<div class="odp-panel odp-panel--a" markdown>
### :material-database: Zenodo — the corpus
Every ontology and pattern: `corpus.zip` ({mb(zf.get('corpus.zip'))}) and its
hashed twin `corpus-hashed.zip` ({mb(zf.get('corpus-hashed.zip'))}), larger once
unpacked, versioned under one concept DOI that always resolves to the newest
release.

[:material-open-in-new: 10.5281/zenodo.17751740](https://doi.org/10.5281/zenodo.17751740){{ .md-button .md-button--primary }}
</div>

<div class="odp-panel odp-panel--b" markdown>
### :material-github: This repository — the tables
Views, manifest, audit and statistics: small, textual, diffable. Changes between
versions are reviewable as a pull request.

[:material-open-in-new: ISE-FIZKarlsruhe/ODP-Reuse](https://github.com/ISE-FIZKarlsruhe/ODP-Reuse){{ .md-button }}
</div>

</div>

## Why the split

The corpus contains single files above GitHub's 100 MB hard limit, and git would
retain every version of the corpus forever. Keeping the tables in git and
the corpus on Zenodo means a quarterly update shows up as a readable diff instead
of an opaque binary churn.

## Use it in code

```python
import csv
from collections import defaultdict
from pathlib import Path
from rdflib import Graph

ds = Path("views/github-complete")

with (ds / "pairs.csv").open(encoding="utf-8") as fh:
    pairs = list(csv.DictReader(fh))

by_onto = defaultdict(list)
for r in pairs:
    by_onto[r["ontology_id"]].append(r)

oid = next(iter(by_onto))
for r in by_onto[oid]:
    pattern = Graph().parse(ds / r["pattern_file"])
    print(oid, "reuses", r["pattern"],
          f'{{r["coverage_pct"]}}% ({{r["n_reused_entities"]}}/{{r["n_pattern_entities"]}})')
```

Two conventions are not optional if you want comparable numbers: entity sets use
the **WIDE** definition, and annotation vocabularies are stripped from **both**
sides. Both live in `pipeline/odpqual/entities.py`, which every part of the
pipeline imports — so no two components can disagree about what an entity is.

## Verify your copy

```bash
python validate_release.py
```

Checks that every `pairs.csv` row resolves, that statistics match what the tables
actually contain, and that each `*-complete` view is a subset of its `*-reuse`
sibling.

## Cite

```bibtex
@dataset{{odp_reuse_{ctx['version'].replace('.', '_').replace('v', '')},
  title  = {{ODP-Reuse: a quality-gated benchmark of Ontology Design Pattern reuse}},
  author = {{Norouzi, Ebrahim and Hertling, Sven and
            Waitelonis, J{{\\"o}}rg and Sack, Harald}},
{year_line}  doi    = {{10.5281/zenodo.17751740}},
  version = {{{ctx['version']}}}
}}
```
"""


REUSE_VIEWS = ("github-reuse", "noOBO-reuse", "OBO-reuse")


def _count(v):
    """A history.csv count, or None where the version has none (v1.0.0)."""
    return num(v) if str(v or "").strip() else None


def history_payload(rows: list[dict]) -> list[dict]:
    """One point per version, oldest first, for the changelog's charts."""
    out = []
    for r in sorted(rows, key=lambda r: r.get("date", "")):
        discovered = _count(r.get("discovered"))
        pairs = (sum(num(r.get(f"{v}_pairs")) for v in REUSE_VIEWS)
                 if discovered is not None else None)
        added = None
        if _count(r.get("added_ontologies")) is not None:
            n, k = num(r["added_ontologies"]), num(r.get("added_kept"))
            added = {"ontologies": n, "kept": k, "excluded": n - k,
                     "pairs": num(r.get("added_pairs"))}
        out.append({
            "version": r["version"], "date": r["date"], "tag": r.get("tag", ""),
            "doi": r.get("doi", ""), "summary": r.get("summary", ""),
            "comparable": discovered is not None,
            "discovered": discovered, "kept": _count(r.get("kept")), "pairs": pairs,
            "views": {v: {"ontologies": _count(r.get(f"{v}_ontologies")),
                          "pairs": _count(r.get(f"{v}_pairs"))}
                      for v in ("github-reuse", "github-complete", "noOBO-reuse",
                                "noOBO-complete", "OBO-reuse", "OBO-complete")},
            "added": added,
        })
    return out


def _release_notes(changelog: str) -> str:
    """CHANGELOG.md's version sections, one heading level down."""
    i = changelog.find("\n## ")
    if i < 0:
        return changelog.strip()
    return "\n".join(("#" + line) if line.startswith("## ") else line
                     for line in changelog[i + 1:].splitlines()).strip()


def page_changelog(ctx: dict) -> str:
    points = history_payload(ctx.get("history", []))
    rows = []
    for p in reversed(points):
        dash = "—"
        cell = (lambda v: f"{v:,}" if v is not None else dash)
        added = (f"+{p['added']['kept']} · +{p['added']['pairs']} pairs" if p["added"]
                 else ("baseline" if p["comparable"] else dash))
        doi = (f"[{p['doi'].rsplit('/', 1)[-1]}](https://doi.org/{p['doi']})"
               if p["doi"] else dash)
        rows.append(f"| **v{p['version']}** · {p['date']} | {cell(p['discovered'])} | "
                    f"{cell(p['kept'])} | {cell(p['pairs'])} | {added} | {doi} |")
    newest = points[-1] if points else None
    lead = (f"The newest version is **v{newest['version']}** ({newest['date']}); "
            f"{site_stats.count_word(len(points))} version{'s have' if len(points) != 1 else ' has'} "
            "been published." if newest else "")
    table = "\n".join(["| Version | Corpus | Gated | Pairs | Added | Zenodo |",
                       "|---|---:|---:|---:|---|---|", *rows])
    charts = "" if not points else """
<div id="odp-history" class="odp-viz" data-src="data/history.json"></div>

**Corpus** counts every ontology discovered and published, whether or not it
passes the quality gate; **pass the gate** is the union of the `*-reuse` views;
**pairs** are ontology–pattern pairs summed over the three `*-reuse` views.
Versions before the gate are marked on the axis but have no comparable counts.

## What each version added

<div id="odp-additions" class="odp-viz" data-src="data/history.json"></div>

Each bar is one version's addition to the corpus: the ontologies that pass the
gate, and the ones that were added but are excluded, each with the rule that
excluded it in `MANIFEST.csv`. A version adds; it never removes, so every
earlier version's ontologies are still in the newer ones.
"""
    return f"""# Changelog

Every version is a git tag, a GitHub Release and a Zenodo version under the
concept DOI [10.5281/zenodo.17751740](https://doi.org/10.5281/zenodo.17751740),
which always resolves to the newest. Earlier versions stay resolvable under
their own DOIs. {lead}

## The dataset over time
{charts}
## Every version

{table if points else "_No version history yet._"}

`release-iri/history.csv` holds these numbers for every version and view, and
`release-iri/additions/v<version>.csv` lists the ontologies each version added.

## Release notes

{_release_notes(ctx.get('changelog', ''))}

## Versioning

| Bump | Trigger | Comparability |
|---|---|---|
| **major** | the gate changes which ontologies are kept, or a view changes definition | earlier results **not** comparable |
| **minor** | new ontologies or pairs from a harvest; gate unchanged | earlier results valid on their subset |
| **patch** | repairs, metadata, documentation; membership unchanged | fully comparable |

## How a new version is made

```mermaid
flowchart TB
  subgraph quarter["Every quarter"]
    direction LR
    H["Harvest<br/>GitHub code search"] --> G["Download, repair,<br/>quality gate"] --> N{{"New<br/>ontologies?"}}
  end
  subgraph release["A new minor version"]
    direction LR
    M["Add only<br/>merge_harvest.py"] --> C["Checks<br/>nothing removed,<br/>hashes match"] --> Z["Zenodo draft,<br/>DOI reserved"] --> T["Commit,<br/>tag vX.Y.0"] --> P["Zenodo version,<br/>GitHub Release"]
  end
  N -- yes --> M
  N -- no --> X["Nothing is published"]
```

**The corpus grows; it never shrinks.** `harvest.yml` re-runs discovery,
repair and the gate for the GitHub portion every quarter, searching the release's
pattern IRIs plus any the ODPA has published since. A harvest queries live APIs
and is a partial sample, not a census: code search returns at most 1,000 files
per query, and a file a harvest does not return is usually still there. So a
harvest only adds. `merge_harvest.py` keeps every released row, file and verdict
as it is, gates the ontologies the release does not have against it (a new copy
of a released file is a duplicate of the released one), and re-verifies their
removals. `publish-release.yml` then checks that the update only adds, that the
gate is the released gate, and that every file in the new archive matches the
hash the gate recorded, and publishes the result as the next minor version:
a Zenodo version, a git tag and a GitHub Release. If any check fails, nothing
is published.

**The release reproduces.** `reproduce.yml` downloads the newest corpus
archived on Zenodo, checks every ontology file against the hash the gate
recorded, re-runs the gate version by version, as the release was built, and
compares every row with the `MANIFEST.csv` of the release it belongs to. It
runs monthly and on every change to the gate.
"""


# ----------------------------------------------------------------------

def build_payloads(ctx: dict, out: Path) -> None:
    d = out / "data"
    d.mkdir(parents=True, exist_ok=True)

    # funnel: one band per rule, summed across portions
    tot = Counter()
    for r in ctx["gate"]:
        for rule in ("G1_parse", "G2_pattern_copy", "G3_duplicate",
                     "G4_substantive", "G5_has_gt"):
            tot[rule] += num(r.get(f"dropped_{rule}"))
        tot["KEPT"] += num(r["kept_reuse"])
    (d / "funnel.json").write_text(json.dumps([
        {"rule": k, "label": RULE_LABEL[k], "n": v, "color": RULE_COLOR[k]}
        for k, v in tot.most_common()], indent=1), encoding="utf-8")

    # per-portion rule breakdown
    (d / "rules.json").write_text(json.dumps([
        {"portion": PORTION_LABEL_JSON.get(r["dataset"], r["dataset"]),
         "discovered": num(r["discovered"]),
         "bands": [{"rule": RULE_LABEL[k], "n": num(r.get(f"dropped_{k}")),
                    "color": RULE_COLOR[k]}
                   for k in ("G1_parse", "G2_pattern_copy", "G3_duplicate",
                             "G4_substantive", "G5_has_gt")]
         + [{"rule": "Kept", "n": num(r["kept_reuse"]),
             "color": RULE_COLOR["KEPT"]}]}
        for r in ctx["gate"]], indent=1), encoding="utf-8")

    # the dataset's history, one point per version (changelog page)
    (d / "history.json").write_text(json.dumps(
        history_payload(ctx.get("history", [])), indent=1), encoding="utf-8")

    # views
    (d / "views.json").write_text(json.dumps([
        {"view": r["dataset"], "ontologies": num(r["n_ontologies"]),
         "pairs": num(r["n_pairs"]), "patterns": num(r["n_distinct_patterns"]),
         "complete": num(r["n_complete_pairs"]),
         "median_entities": num(r["median_entities_per_ontology"])}
        for r in ctx["stats"]], indent=1), encoding="utf-8")

    # thresholds / forms from the RQ tables
    (d / "thresholds.json").write_text(json.dumps([
        {"portion": PORTION_LABEL_JSON.get(r["dataset"], r["dataset"]),
         "points": [{"t": t, "n": num(r.get(f"ge_{t}pct"))}
                    for t in (10, 30, 50, 70, 90, 100)]}
        for r in ctx["rq"].get("rq1_extent", [])], indent=1), encoding="utf-8")
    # RQ2: one entry per role, a bar per dataset. The roles overlap (one entity
    # can take several), so they are drawn side by side, never stacked.
    forms: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in ctx["rq"].get("rq2_forms", []):
        if r.get("partner_rule") == "every_form":
            forms[r["form"]][r["dataset"]] = r
    (d / "forms.json").write_text(json.dumps([
        {"role": lab.replace("*", ""),
         "bars": [{"portion": PORTION_LABEL_JSON[ds],
                   "micro": fnum(forms[f][ds]["micro_pct"]),
                   "macro": fnum(forms[f][ds]["macro_pct"]),
                   "n_with": num(forms[f][ds]["n_ontologies_with_form"]),
                   "n": num(forms[f][ds]["n_ontologies"])}
                  for ds in DS_ORDER if ds in forms.get(f, {})]}
        for f, lab in RQ2_ROLES if f in forms], indent=1), encoding="utf-8")

    # RQ3: the four comparison classes, per ontology and per pair
    b = rq3_blocks(ctx)
    (d / "rq3.json").write_text(json.dumps([
        {"portion": PORTION_LABEL_JSON[r["dataset"]], "block": blk, "n": r["n"],
         "parts": [{"k": k, "pct": round(r[k], 2)} for k in RQ3_CLASSES]}
        for blk, key in (("per ontology", "onto"), ("per pair", "pair"))
        for r in b[key]], indent=1), encoding="utf-8")

    # top patterns
    (d / "top_patterns.json").write_text(json.dumps([
        {"portion": PORTION_LABEL_JSON.get(r["dataset"], r["dataset"]),
         "pattern": r["pattern"], "n": num(r["n_ontologies"]),
         "rank": num(r["rank"])}
        for r in ctx["rq"].get("rq1_top_patterns", [])], indent=1),
        encoding="utf-8")

    # constellation: ontology <-> pattern, GitHub + Paper/Repo only.
    #
    # Every edge carries its coverage band so the figure can colour by how much
    # of the pattern is present, and every pattern node carries the counts a
    # reader needs to interpret its coverage: what the pattern declares, and the
    # entity total the coverage denominators were taken from.
    nodes, links = {}, []
    usage = ctx["pattern_usage"]
    pstats = ctx.get("pattern_stats", {})
    denom = ctx.get("pattern_denominators", {})
    per_portion: dict[str, Counter] = defaultdict(Counter)
    for view, portion in (("github-reuse", "GitHub"),
                          ("noOBO-reuse", "Paper & Repository")):
        for r in ctx["pairs"].get(view, []):
            per_portion[r["pattern"]][portion] += 1
    for view, portion in (("github-reuse", "GitHub"),
                          ("noOBO-reuse", "Paper & Repository")):
        for r in ctx["pairs"].get(view, []):
            o, p = r["ontology_id"], r["pattern"]
            nodes.setdefault(f"o:{o}", {
                "id": f"o:{o}", "label": o[:34], "kind": "ontology", "v": 1,
                "portion": portion, "dataset": view.split("-")[0]})     # the viewer's key: <dataset>/<id>
            if f"p:{p}" not in nodes:
                st = pstats.get(p, {})
                dn = denom.get(p) or Counter()
                node = {"id": f"p:{p}", "label": p, "kind": "pattern",
                        "v": usage.get(p, 1),
                        "github": per_portion[p].get("GitHub", 0),
                        "noOBO": per_portion[p].get("Paper & Repository", 0)}
                node.update({k: st[k] for k in (
                    "n_entities", "n_classes", "n_object_properties",
                    "n_datatype_properties", "n_individuals", "n_triples")
                    if k in st})
                # The denominator can vary across local copies (DUL: 195 and 196
                # entities in v2.1.0); carrying the range keeps the panel from implying a
                # single authoritative size where the release has several.
                if dn:
                    node["gt_entities"] = dn.most_common(1)[0][0]
                    node["gt_min"], node["gt_max"] = min(dn), max(dn)
                nodes[f"p:{p}"] = node
            cov = fnum(r["coverage_pct"])
            links.append({"source": f"o:{o}", "target": f"p:{p}",
                          "coverage": cov, "band": coverage_band(cov),
                          "complete": num(r["complete_reuse"])})
    (d / "constellation.json").write_text(json.dumps(
        {"nodes": list(nodes.values()), "links": links,
         "bands": COVERAGE_BANDS}), encoding="utf-8")

    # uc1 = extraction, uc2 = recommendation, as in the manuscript.
    # UC1: per embedding configuration, ARI under silhouette selection, under the
    # oracle, and for the best of as many random partitions (hashed, all).
    (d / "uc1.json").write_text(json.dumps([
        {"portion": PORTION_LABEL_JSON.get(r["dataset"], r["dataset"]),
         "label": uc1_label(r["config"]),
         "unsup": fnum(r["unsup"]), "oracle": fnum(r["oracle"]),
         "null": fnum(r["grid_null"]),
         "omn_lo": fnum(r["omn_ci_lo"]), "omn_hi": fnum(r["omn_ci_hi"])}
        for r in ctx["uc1"].get("oracle", []) if r["variant"] == "hashed"
        and r["view"] == "all" and r["metric"] == "ari"], indent=1),
        encoding="utf-8")
    # UC2: the paired comparisons of the headline view and mask, with the verdict
    # of the two tests together (a "not shown" comparison is grey).
    (d / "uc2.json").write_text(json.dumps([
        {"label": r["comparison"],
         "portion": PORTION_LABEL_JSON.get(r["dataset"], r["dataset"]),
         "delta": fnum(r["mean_delta"]), "lo": fnum(r["ci_lo"]),
         "hi": fnum(r["ci_hi"]), "n": num(r["n"]),
         "wlt": r["group_win_loss_tie"], "p": fnum(r["p_sign_groups_holm"]),
         "verdict": r["verdict"]}
        for r in ctx["uc2"].get("paired", [])
        if r["dataset"] == "github" and r["view"] == "all" and r["mask"] == "query"],
        indent=1), encoding="utf-8")
    write_page_payloads(ctx, d)


def write_page_payloads(ctx: dict, d: Path) -> None:
    """The charts of the Statistics and Timeline pages: stats.json and timeline.json."""
    (d / "stats.json").write_text(json.dumps(ctx["stats_payload"], indent=1), encoding="utf-8")
    (d / "timeline.json").write_text(json.dumps(
        {"version": ctx["stats_payload"]["version"], "wop": ctx["wop"], "dates": ctx["dates"]}, indent=1),
        encoding="utf-8")


def parse_pattern(path: Path):
    """Parse a pattern file, trying each serialisation. ``None`` if all fail.

    Relative IRIs resolve against a fixed base, never the file's location:
    the Turtle twins are published, and a base taken from the build machine's
    folder would put its path in them.
    """
    from urllib.parse import quote

    from rdflib import Graph
    base = "file:///odp-reuse/patterns/" + quote(path.name)
    for fmt in PARSE_FORMATS:
        g = Graph()
        try:
            g.parse(str(path), format=fmt, publicID=base)
            return g, fmt
        except Exception:  # noqa: BLE001 - malformed pattern files are the norm
            continue
    return None, None


def pattern_stats(graph) -> dict:
    """Per-pattern figures for the site, on the release's own entity definition.

    ``n_entities`` is ``collect_entities(strip_annotations(g), wide=True)`` -- the
    exact quantity ``build_release.py`` divides by to get ``coverage_pct``. It is
    therefore directly comparable to ``n_pattern_entities`` in ``pairs.csv``, and
    a figure that quotes both cannot contradict itself.

    The class / object-property / data-property split is the *declared* one, which
    is a subset of the wide entity set: wide additionally counts IRIs that only
    ever appear in a class or property position (restriction fillers, domains,
    ranges, subClassOf objects). So C + OP + DP <= n_entities, and the difference
    is referenced-but-undeclared vocabulary. That gap is worth showing rather than
    hiding, so both numbers are carried.
    """
    from rdflib import OWL, RDF, RDFS, URIRef
    from odpqual.entities import collect_entities, strip_annotations

    g, _ = strip_annotations(graph)

    def typed(t):
        return {s for s in g.subjects(RDF.type, t) if isinstance(s, URIRef)}

    n_c = len(typed(OWL.Class) | typed(RDFS.Class))
    return {
        "n_entities": len(collect_entities(g, wide=True)),
        "n_classes": n_c,
        "n_object_properties": len(typed(OWL.ObjectProperty)),
        "n_datatype_properties": len(typed(OWL.DatatypeProperty)),
        "n_individuals": len(typed(OWL.NamedIndividual)),
        "n_triples": len(g),
    }


def pattern_denominators(pairs: dict[str, list[dict]]) -> dict[str, Counter]:
    """The denominator the release actually used, per stem: how many pairs of
    the GitHub and Paper & Repository views divide by each entity count. The
    modal value is the representative: it is what coverage_pct was computed
    against for the plurality of that pattern's pairs."""
    denom: dict[str, Counter] = defaultdict(Counter)
    for view in ("github-reuse", "noOBO-reuse"):
        for r in pairs.get(view, []):
            denom[r["pattern"]][num(r["n_pattern_entities"])] += 1
    return denom


def n3_terms(graph) -> bool:
    """Whether ``graph`` holds a term that is not an RDF term: an N3 formula or
    variable, which rdflib reads from an N3 file. holds_email does not read such
    a term, and canonical Turtle cannot write it."""
    from rdflib import BNode, Literal, URIRef
    return any(not isinstance(t, (URIRef, BNode, Literal)) for triple in graph for t in triple)


def holds_email(graph) -> bool:
    """Whether a reader of ``graph`` gets an email address back: one that
    site_rdf.scrub_emails removes (a mailto: IRI, an address in an object
    literal), or site_rdf.EMAIL in any IRI or literal in any position, in a
    datatype, a language tag or a namespace. An N3 formula or variable counts
    as one, because it is not read here (n3_terms)."""
    import site_rdf
    from rdflib import BNode, Graph, Literal
    if n3_terms(graph):
        return True
    probe = Graph()
    probe += graph
    if site_rdf.scrub_emails(probe):                    # the rule itself, on a copy
        return True
    terms = {t for triple in graph for t in triple}
    names = [str(t) for t in terms if not isinstance(t, BNode)]
    names += [str(t.datatype) for t in terms if isinstance(t, Literal) and t.datatype is not None]
    names += [t.language for t in terms if isinstance(t, Literal) and t.language]
    names += [str(ns) for _prefix, ns in graph.namespaces()]
    return any(site_rdf.EMAIL.search(n) for n in names)


def pattern_texts(data: bytes) -> list[str]:
    """What a person who opens a pattern file reads in it, a comment included,
    which no graph holds.

    The bytes are read as UTF-8 and, when they hold a NUL byte, as UTF-16 in
    both byte orders: XML parsers and editors read UTF-16 that has no byte-order
    mark. Each text is taken as it is and with character references (&#64;)
    and Turtle escapes (\\u0040) decoded; an XML file also with the entities of
    its own DTD expanded in attribute values and text, as a browser shows them.
    """
    import html
    import re
    from xml.etree import ElementTree

    def uchar(m) -> str:
        n = int(m.group(1) or m.group(2), 16)
        return chr(n) if n <= 0x10FFFF else m.group(0)

    texts = [data.decode(enc, errors="replace")
             for enc in (("utf-8", "utf-16-le", "utf-16-be") if b"\0" in data else ("utf-8",))]
    texts += [re.sub(r"\\u([0-9A-Fa-f]{4})|\\U([0-9A-Fa-f]{8})", uchar, html.unescape(t)) for t in texts]
    try:
        root = ElementTree.fromstring(data)
        texts += [v for el in root.iter() for v in (*el.attrib.values(), el.text or "", el.tail or "")]
    except Exception:  # noqa: BLE001 - not XML (Turtle), or XML this parser does not read
        pass
    return texts


def text_holds_email(data: bytes) -> bool:
    """Whether a person who opens a pattern file reads an email address in it
    (pattern_texts: a comment included, UTF-16 and &#64; decoded)."""
    import site_rdf
    # EMAIL needs an "@" and is slow
    return any("@" in t and site_rdf.EMAIL.search(t) for t in pattern_texts(data))


# A file: IRI that carries a local path can name the account of the file's author.
# site_graphs leaves a pattern with one out of the viewer, by UC1's rule; the two
# checks below apply the same rule to the copies under docs/patterns. site_graphs is
# imported inside them, as site_rdf is elsewhere here. site_graphs does not import this
# module (its top imports rdflib and the standard library only): no import cycle.
def holds_machine_path(graph) -> bool:
    """Whether an IRI of ``graph`` is a file: IRI that carries a local path, in any
    position or as a literal's datatype (site_graphs.graph_iris). The fixed base
    parse_pattern resolves relative IRIs against, file:///odp-reuse/..., carries none."""
    from site_graphs import graph_iris, machine_path_iris
    return bool(machine_path_iris(graph_iris(graph)))


def text_holds_machine_path(data: bytes) -> bool:
    """Whether a person who opens a pattern file reads a file: IRI that carries a
    local path in it, a comment or a literal included (site_graphs.machine_paths_in
    over pattern_texts)."""
    from site_graphs import machine_paths_in
    return any(machine_paths_in(t) for t in pattern_texts(data))


def vendor_pattern(src: Path, dest: Path, name: str) -> bool:
    """Copy one pattern file to ``dest`` (docs/patterns/<stem>.owl) without an
    email address in it; True when addresses were removed.

    A file holds one when a person who opens it reads one (text_holds_email: a
    comment is in no graph, and a viewer decodes what an RDF reader drops) or
    when a reader of its graph gets one back (holds_email). A file without one
    is copied byte for byte. A file with one is published as
    site_rdf.scrub_emails leaves its graph, the rule of the Turtle twins and the
    drawings (mailto: triples dropped, an address in an object literal replaced,
    names kept), written as canonical Turtle so that a regeneration writes the
    same bytes; parse_pattern reads Turtle in an .owl file. The build stops,
    naming the file (``name``), when the rule cannot remove an address (one in
    an IRI, or in a literal that is not an object), and when the file cannot be
    checked: it does not parse (ship_patterns picks only files that do), or it
    holds an N3 formula or variable. It also stops on a file: IRI that carries a
    local path, in an IRI of the graph (holds_machine_path) or in the text
    (text_holds_machine_path): the viewer leaves such a pattern out, and the
    message does not quote the path.
    """
    import site_rdf
    from site_graphs import MACHINE_PATH_IRI

    g, _fmt = parse_pattern(src)
    if g is None or n3_terms(g):
        why = "could not be parsed" if g is None else "holds an N3 formula or variable"
        raise SystemExit(f"patterns/{dest.name}: {name} {why}, so it cannot be checked for "
                         "email addresses; not published")
    data = src.read_bytes()
    in_iri = holds_machine_path(g)
    if in_iri or text_holds_machine_path(data):
        why = MACHINE_PATH_IRI if in_iri else "its text holds a file: IRI that carries a local path"
        raise SystemExit(f"patterns/{dest.name}: {name}: {why}; not published")
    if not text_holds_email(data) and not holds_email(g):
        shutil.copyfile(src, dest)
        return False
    site_rdf.scrub_emails(g)
    site_rdf.rename_bad_prefixes(g)
    try:
        text = site_rdf.canonical_turtle(g)
    except Exception:  # noqa: BLE001 - not published: the build stops
        raise SystemExit(f"patterns/{dest.name}: {name} holds an email address and could not be "
                         "rewritten without it; not published") from None
    if text_holds_email(text.encode("utf-8")):     # the same check as the input's
        raise SystemExit(f"patterns/{dest.name}: {name} holds an email address that "
                         "site_rdf.scrub_emails cannot remove; not published")
    dest.write_text(text, encoding="utf-8")
    print(f"[..] {dest.name}: email addresses removed from {name}")
    return True


def ship_patterns(ctx: dict, out: Path, libs: Path | None) -> list[str]:
    """Vendor the reused ODPs (small) so ontoink can render them in-page.

    Sourced from the release corpus, which is always present, rather than from an
    external ``--libraries`` checkout that is not part of this repository. The old
    behaviour silently returned whatever happened to be vendored already when
    ``--libraries`` was unset -- which is the default -- so the site shipped 47 of
    the 68 reused patterns and the page then described those 47 as "the patterns
    actually reused". Sourcing from the release makes the set complete and the
    count true by construction.

    Stale files are removed: a pattern that stops being reused after a re-gate
    must not linger in the vendored set. No email address, and no file: IRI that
    carries a local path, is published: see vendor_pattern, which makes each copy.
    """
    dest = out / "patterns"
    dest.mkdir(parents=True, exist_ok=True)

    want = set()
    for view in ("github-reuse", "noOBO-reuse"):
        for r in ctx["pairs"].get(view, []):
            want.add(r["pattern"])

    # Index candidate files: the corpus's own patterns/ trees, plus an optional
    # external library checkout if one is supplied.
    roots = [ctx["release"] / "corpus"]
    if libs is not None and libs.is_dir():
        roots += [libs / n for n in
                  ("patterns-repository", "manchester",
                   "Industrial-Standard-Ontology-Design-Patterns")]
    # ALL candidates per stem, not the first one found. Each reusing ontology
    # keeps its own local copy of the pattern under its patterns/ directory, and
    # those copies are not identical: `collectionentity` appears with 3 entities
    # and with 8, DUL with 196 and 197. Taking whichever copy rglob happened to
    # yield first shipped the wrong file for at least four patterns -- the
    # vendored `agentrole.owl` was ODPA's *example ABox*
    # (cp/examples/agentrole/ex1.owl), which declares no pattern entity at all,
    # while the ground truth for that stem counts 3. The site then rendered an
    # example as if it were the pattern.
    cands: dict[str, list[Path]] = defaultdict(list)
    for root in roots:
        if not root.is_dir():
            continue
        for f in root.rglob("*"):
            if (f.is_file() and f.suffix.lower() in (".owl", ".ttl", ".rdf")
                    and 0 < f.stat().st_size < 4_000_000):
                cands[f.stem.lower()].append(f)

    denom = pattern_denominators(ctx["pairs"])

    def shown(f: Path) -> str:
        """A candidate as messages name it: relative to its root, never a local path."""
        for root in roots:
            try:
                return f.relative_to(root).as_posix()
            except ValueError:
                continue
        return f.name

    def pick(stem: str, files: list[Path]) -> tuple[Path | None, dict]:
        """Choose the local copy whose entity set matches the ground truth.

        Parsing every candidate would mean parsing 4,410 files, so identical
        bytes are collapsed first -- DUL's 208 copies reduce to a handful of
        distinct hashes. Among the distinct variants, prefer the one whose entity
        count equals the modal ``n_pattern_entities``; that is the file the
        measurement used. Fall back to the most-copied variant, then the largest,
        so a stem with no usable match still ships something.
        """
        target = (denom[stem].most_common(1)[0][0] if denom.get(stem) else None)
        by_hash: dict[str, list[Path]] = defaultdict(list)
        for f in files:
            try:
                by_hash[hashlib.sha256(f.read_bytes()).hexdigest()].append(f)
            except OSError:
                continue
        scored = []
        for _h, group in by_hash.items():
            g, _fmt = parse_pattern(group[0])
            if g is None:
                continue
            st = pattern_stats(g)
            scored.append((st["n_entities"] == target, len(group),
                           st["n_entities"], group[0], st))
        if not scored:
            return None, {}
        scored.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
        best = scored[0]
        if target is not None and not best[0]:
            print(f"[!!] {stem}: no local copy has the ground truth's "
                  f"{target} entities (variants: "
                  f"{sorted({s[2] for s in scored})}); shipping the "
                  f"most-copied one with {best[2]}")
        return best[3], best[4]

    shipped, missing = [], []
    stats: dict[str, dict] = {}
    for p in sorted(want):
        src, st = (pick(p.lower(), cands[p.lower()]) if cands.get(p.lower())
                   else (None, {}))
        if src is None:
            # Fall back to a copy already vendored here. This is the normal case
            # in CI: the corpus is a Zenodo artefact and is gitignored, so a
            # runner has no source tree to copy from -- but docs/patterns/*.owl is
            # committed, so the site can still render. Without this, `shipped`
            # would be empty on every runner and the stale-sweep below would
            # delete the whole vendored set.
            if (dest / f"{p}.owl").is_file():
                shipped.append(p)
                g, _fmt = parse_pattern(dest / f"{p}.owl")
                if g is not None:
                    stats[p] = pattern_stats(g)
                    write_pattern_turtle(g, dest / f"{p}.ttl")
            else:
                missing.append(p)
            continue
        if vendor_pattern(src, dest / f"{p}.owl", shown(src)):
            # rewritten without its email addresses: count what is published, as the
            # fallback above does on a runner without the corpus
            g, _fmt = parse_pattern(dest / f"{p}.owl")
            st = pattern_stats(g) if g is not None else st
        shipped.append(p)
        stats[p] = st
        g, _fmt = parse_pattern(src)
        if g is not None:
            write_pattern_turtle(g, dest / f"{p}.ttl")

    for stale in sorted(set(f.stem for f in dest.glob("*.owl")) - set(shipped)):
        (dest / f"{stale}.owl").unlink()
        print(f"[..] removed stale vendored pattern {stale}.owl")
    for stale in sorted(set(f.stem for f in dest.glob("*.ttl")) - set(shipped)):
        (dest / f"{stale}.ttl").unlink()

    if missing:
        print(f"[!!] {len(missing)} reused patterns have neither a source file nor "
              f"a vendored copy and are not rendered: {', '.join(missing[:8])}"
              + (" ..." if len(missing) > 8 else ""))
    if not cands:
        print("[..] no pattern source tree found (corpus is a Zenodo artefact); "
              f"reusing the {len(shipped)} committed copies under docs/patterns/")
    ctx["n_reused_patterns"] = len(want)
    ctx["pattern_stats"] = stats
    ctx["pattern_denominators"] = denom
    return shipped


def write_pattern_turtle(graph, path: Path) -> None:
    """Write a Turtle twin of a vendored pattern, for the in-page ontoink viewer.

    ontoink parses with ``format="turtle"`` unconditionally, but most vendored
    patterns are RDF/XML (55 of the 58 in v2.1.0), so pointing a fence at the
    ``.owl`` raises. The Turtle is also smaller (1.2 MB of RDF/XML becomes 0.6 MB),
    so shipping both still costs less than the RDF/XML alone did.
    """
    import site_rdf
    try:
        # no email addresses in what the site publishes (names stay), and prefix
        # names Turtle can read back; then canonical blank-node labels, so a
        # regeneration changes no committed .ttl unless its pattern changed
        site_rdf.scrub_emails(graph)
        site_rdf.rename_bad_prefixes(graph)
        path.write_text(site_rdf.canonical_turtle(graph), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 - a bad literal must not fail the build
        print(f"[!!] could not serialise {path.name} as Turtle: {exc}")


PAGES = {
    "index.md": page_index, "pipeline.md": page_pipeline,
    "filters.md": page_filters, "rqs.md": page_rqs,
    "use-cases.md": page_use_cases, "datasets.md": page_datasets,
    "patterns.md": page_patterns, "using.md": page_using,
    "download.md": page_download, "reproduce.md": page_reproduce,
    "changelog.md": page_changelog,
    "stats.md": site_stats.page_stats, "timeline.md": site_timeline.page_timeline,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, default=Path("release-iri"))
    # The RQ tables the paper reports: v2.1.0, over the gated population. The
    # site and the manuscript must not disagree (an ungated table once put 0.56
    # patterns per ontology on the site against the paper's gated figure).
    ap.add_argument("--rq", type=Path, default=Path("pipeline/out/rq_v2.1.0"))
    ap.add_argument("--rq-version", default="v2.1.0",
                    help="dataset version the RQ and use-case results were computed on")
    ap.add_argument("--uc1", type=Path,
                    default=Path("use-cases/odp-extraction/stats/uc1-v210"),
                    help="score_uc1.py output directory")
    ap.add_argument("--uc1-gt", type=Path,
                    default=Path("use-cases/odp-extraction/benchmark/uc1/v2.1.0"),
                    help="make_gt.py output directory (gt_meta.json)")
    ap.add_argument("--uc2", type=Path,
                    default=Path("use-cases/odp-recommendation/results_v2.1.0/stats"),
                    help="recobench make_stats.py output directory")
    ap.add_argument("--dates", type=Path, default=Path("pipeline/out/dates/ontology_dates.csv"),
                    help="date_ontologies.py table (the Timeline page)")
    ap.add_argument("--scholar", type=Path, default=Path("scholar/input"),
                    help="folder of wop.csv, wop_odp_names.csv and main_papers.csv")
    ap.add_argument("--out", type=Path, default=Path("docs"))
    ap.add_argument("--libraries", type=Path, default=None,
                    help="corpus root holding patterns-repository/ etc.")
    ap.add_argument("--allow-missing-results", action="store_true",
                    help="render the RQ and use-case pages even when their tables are missing")
    ap.add_argument("--user-agent", default=None,
                    help="User-Agent for the read of the Zenodo record (default: this "
                         "project's client, as the release workflows send it)")
    return ap.parse_args(argv)


def missing_results(args: argparse.Namespace) -> list[str]:
    """The result files the RQ and use-case pages need that are absent.

    R5: a missing results directory used to render empty tables silently (exit 0,
    and mkdocs --strict passes), so a wrong path would publish an empty page.
    """
    need = ([args.rq / f"{n}.csv" for n in RQ_TABLES]
            + [args.uc1 / f for f in ("summary.csv", "paired.csv", "oracle.csv",
                                      "per_ontology.csv", "score_meta.json")]
            + [args.uc1_gt / "gt_meta.json", args.dates]
            # the viewer's index: pipeline/site_graphs.py writes it before this script runs
            + [args.out / "data" / "viewer.json"]
            + [args.uc2 / f for f in ("reco_headline.csv", "reco_paired_tests.csv",
                                      "reco_power.csv", "reco_dul_split.csv")])
    return [p.as_posix() for p in need if not p.is_file()]


def build_ctx(args: argparse.Namespace) -> dict:
    """What the pages need, read from the release tables and the result folders.

    It reads files only. The corpus under the release (a junction to a multi-GB
    tree on a workstation) is listed by ship_patterns alone, never here.
    """
    pairs = {v.parent.name: read(v)
             for v in (args.release / "views").glob("*/pairs.csv")}
    usage: Counter = Counter()
    for view in ("github-reuse", "noOBO-reuse"):
        for r in pairs.get(view, []):
            usage[r["pattern"]] += 1

    audit = read(args.release / "audit" / "audit_summary.csv")

    # UC1 is extraction and UC2 is recommendation, matching the manuscript.
    uc1 = load_uc1(args.uc1)
    uc2 = {"headline": read(args.uc2 / "reco_headline.csv"),
           "paired": read(args.uc2 / "reco_paired_tests.csv"),
           "power": read(args.uc2 / "reco_power.csv"),
           "dul": read(args.uc2 / "reco_dul_split.csv")}
    archive = {}
    if (args.release / "archive.json").is_file():
        archive = json.loads((args.release / "archive.json").read_text(encoding="utf-8"))

    kept = site_stats.kept_rows(read(args.release / "MANIFEST.csv"))
    reuse = {ds: pairs.get(f"{ds}-reuse", []) for ds in ("github", "noOBO")}
    dates = read(args.dates)                     # [] before the first collection
    vpath = args.out / "data" / "viewer.json"
    viewer = json.loads(vpath.read_text(encoding="utf-8")) if vpath.is_file() else {}
    stats_payload = site_stats.stats_payload(args.release)
    if viewer:
        stats_payload["formats"] = site_stats.formats(viewer)

    return {
        "version": git_version(),
        "release_tag": archive.get("release_tag", ""),
        "stats_payload": stats_payload,
        "viewer": viewer,
        "wop": site_timeline.wop_payload(args.scholar, set(usage)),
        "dates": site_timeline.dates_payload(dates, kept, reuse),
        "release": args.release,
        "out": args.out,
        "gate": read(args.release / "gate_summary.csv"),
        "stats": read(args.release / "dataset_statistics.csv"),
        "pairs": pairs,
        "pattern_usage": usage,
        "pattern_denominators": pattern_denominators(pairs),
        "all_patterns": {r["pattern"] for v in pairs.values() for r in v},
        "audit": audit,
        "uc1": uc1,
        "uc2": uc2,
        "rq": {name: read(args.rq / f"{name}.csv") for name in RQ_TABLES},
        "rq_version": args.rq_version,
        "rq_rel": rel_posix(args.rq),
        "uc1_rel": rel_posix(args.uc1),
        "uc2_rel": rel_posix(args.uc2),
        "uc1_gt_rel": rel_posix(args.uc1_gt),
        "uc1_gt": (json.loads((args.uc1_gt / "gt_meta.json").read_text(encoding="utf-8"))
                   if (args.uc1_gt / "gt_meta.json").is_file() else {}),
        "uc1_excluded": read(args.uc1_gt / "excluded_hosts.csv"),     # [] when there is none
        "zenodo_record": archive.get("zenodo_record", ""),
        "zenodo_doi": archive.get("doi", ""),
        "history": read(args.release / "history.csv"),
        "changelog": (Path("CHANGELOG.md").read_text(encoding="utf-8")
                      if Path("CHANGELOG.md").is_file()
                      else "_No changelog yet._"),
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    missing = missing_results(args)
    if missing and not args.allow_missing_results:
        sys.exit(f"[!!] {len(missing)} result files are missing, e.g. {missing[0]} "
                 "(--allow-missing-results renders the pages without them)")
    args.out.mkdir(parents=True, exist_ok=True)

    ctx = build_ctx(args)
    # The download page states the archive sizes of the release's record; when
    # Zenodo cannot answer after its retries, the page says "see the Zenodo record".
    headers = {"User-Agent": args.user_agent} if args.user_agent else None
    ctx["zenodo_files"] = (archive_sizes(ctx["zenodo_record"], headers=headers)
                           if ctx["zenodo_record"] else {})
    ctx["shipped_patterns"] = ship_patterns(ctx, args.out, args.libraries)
    build_payloads(ctx, args.out)

    for name, fn in PAGES.items():
        (args.out / name).write_text(fn(ctx), encoding="utf-8")
        print(f"[OK] {name}")
    print(f"\nversion {ctx['version']} · {len(ctx['shipped_patterns'])} patterns "
          f"shipped · {sum(len(v) for v in ctx['pairs'].values())} pairs")


if __name__ == "__main__":
    main()
