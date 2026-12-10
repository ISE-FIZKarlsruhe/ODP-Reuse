#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
write_release_readme.py -- generate the release's top-level README, Zenodo
metadata and validator, with the statistics table filled in from the actual
built datasets (so the documentation cannot drift from the data).

    python write_release_readme.py --release ../release-iri
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

VALIDATOR = '''#!/usr/bin/env python3
"""
validate_release.py -- check this release is internally consistent.

Run it after downloading; it needs only the Python standard library.

    python validate_release.py

Checks:
  1. every view's pairs.csv and ontologies.csv agree on the ontology set
  2. statistics.csv matches what pairs.csv actually contains
  3. every *-complete view is a subset of its *-reuse sibling
  4. every ontology_id in a view resolves to a directory under corpus/
  5. every pattern_file in a view resolves to a file under corpus/
  6. MANIFEST.csv accounts for every ontology, and its kept set matches the views
     (every kept ontology is in a view, every ontology of a view is kept)
  7. corpus-hashed/, if present, holds exactly the corpus's files: every RDF
     file of corpus/ has its .nt, a row in hash_failures.csv, or a row in
     licence_exclusions.csv (left out under its licence); every file below
     corpus-hashed/'s top level has its source in corpus/; no file the gate
     parsed (MANIFEST.csv) is among the failures; and every file listed in
     licence_exclusions.csv is in corpus/ and not in corpus-hashed/
  8. provenance.csv has exactly one row per MANIFEST.csv row, and every table
     in evidence/ names only released ontologies, with their released
     verdicts, and (pairs_evidence.csv) only the pairs the views release

Exits non-zero if any check fails.
"""
import csv
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "corpus"
VIEWS = HERE / "views"
RDF = (".owl", ".ttl", ".rdf", ".xml", ".nt", ".n3", ".trig", ".jsonld")
BS = chr(92)   # a backslash: write_release_readme.py writes this file from a string
errors, warnings = [], []


def read(p):
    if not p.is_file():
        return None
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def files_under(root):
    """The files below root, as relative forward-slash paths. On Windows the
    walk goes through the extended-length prefix: a plain walk silently skips
    paths over 260 characters, and a corpus-hashed/ path is longer than its
    corpus/ source by the directory's name."""
    base = root.resolve()
    if sys.platform == "win32" and not str(base).startswith(BS * 2):
        base = Path(BS * 2 + "?" + BS + str(base))
    return {p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file()}


def hashed_name(plain):
    """hash_corpus.py's output name for a corpus file: the same path, .nt."""
    return PurePosixPath(plain).with_suffix(".nt").as_posix()


def check_hashed(hashed):
    plain = {f for f in files_under(CORPUS) if f.lower().endswith(RDF)}
    # format_map.csv, hash_failures.csv, licence_exclusions.csv and README.md sit
    # at the top level; every file below it is a hashed file
    have = {f for f in files_under(hashed) if "/" in f}
    fails = read(hashed / "hash_failures.csv") or []
    # relative to the corpus; with backslashes up to v1.4.0
    failed = {r["file"].replace(BS, "/") for r in fails}
    # files left out on purpose: their licence forbids the modified copy
    excluded = {r["path"].replace(BS, "/")
                for r in read(hashed / "licence_exclusions.csv") or []}

    def listed(f):
        return f in failed or any(x.endswith("/" + f) for x in failed)

    missing = sorted(f for f in plain
                     if hashed_name(f) not in have and not listed(f) and f not in excluded)
    extra = sorted(have - {hashed_name(f) for f in plain})
    unknown = sorted(excluded - plain)
    still = sorted(f for f in excluded & plain if hashed_name(f) in have)
    if unknown:
        errors.append(f"corpus-hashed/licence_exclusions.csv: {len(unknown)} file(s) "
                      f"not in corpus/: {', '.join(unknown[:5])}")
    if still:
        errors.append(f"corpus-hashed/licence_exclusions.csv: {len(still)} file(s) left "
                      f"out under their licence are in the twin: {', '.join(still[:5])}")
    # a file the gate parsed is parseable, so the twin must hold it (MANIFEST
    # paths are relative to corpus/ from v2.0.0 on)
    man = read(HERE / "MANIFEST.csv") or []
    parsed = {r["path"].replace(BS, "/") for r in man if r.get("parsed") == "ok" and r.get("path")}
    lost = sorted(failed & parsed)
    if missing:
        errors.append(f"corpus-hashed/: {len(missing)} file(s) of corpus/ neither hashed "
                      f"nor listed in hash_failures.csv: {', '.join(missing[:5])}")
    if extra:
        errors.append(f"corpus-hashed/: {len(extra)} file(s) with no source in corpus/: "
                      f"{', '.join(extra[:5])}")
    if lost:
        errors.append(f"corpus-hashed/: {len(lost)} file(s) the gate parsed are listed in "
                      f"hash_failures.csv, so the twin lacks them: {', '.join(lost[:5])}")
    if fails:
        warnings.append(f"corpus-hashed/: {len(fails)} file(s) could not be hashed "
                        f"(see hash_failures.csv); these are unparseable in "
                        f"the plain corpus too")
    print(f"corpus-hashed/: {len(have)} hashed files for {len(plain)} RDF files of corpus/, "
          f"{len(fails)} listed in hash_failures.csv, {len(excluded)} file(s) left out "
          f"under their licence (licence_exclusions.csv)")


def keys(rows):
    return [(r.get("dataset", ""), r.get("ontology_id", "")) for r in rows]


def label(k):
    return "/".join(k[:2]) + (f" ({k[2]})" if len(k) > 2 else "")


def verdict(r):
    return r["drop_reason"].split(":", 1)[0] if r.get("drop_reason") else "KEPT"


def check_provenance(man):
    """One row per MANIFEST.csv row: the source and licence of every corpus file."""
    prov = read(HERE / "provenance.csv")
    if prov is None:
        warnings.append("provenance.csv is absent: the source and licence of the "
                        "corpus files are not recorded in this copy")
        return
    count, want = Counter(keys(prov)), set(keys(man))
    for what, ks in (("row(s) for no MANIFEST.csv row", set(count) - want),
                     ("MANIFEST.csv row(s) without a row", want - set(count)),
                     ("ontologies with more than one row", {k for k, n in count.items() if n > 1})):
        if ks:
            errors.append(f"provenance.csv: {len(ks)} {what}: "
                          f"{', '.join(label(k) for k in sorted(ks)[:5])}")
    print(f"provenance.csv: {len(prov)} rows for {len(want)} MANIFEST.csv rows")


def check_evidence(man, pairs):
    """evidence/ (owl:imports and full-library matches, evidence only) describes
    released rows only, with their released verdicts, and released pairs only."""
    ev = HERE / "evidence"
    if not ev.is_dir():
        return
    released = {k: verdict(r) for k, r in zip(keys(man), man)}
    n = 0
    for f in sorted(ev.glob("*.csv")):
        rows = read(f) or []
        if not rows or "ontology_id" not in rows[0]:
            continue
        n += len(rows)
        ks = keys(rows)
        unknown = {k for k in ks if k not in released}
        other = {k + (r["verdict"],) for k, r in zip(ks, rows)
                 if k in released and r.get("verdict") and r["verdict"] != released[k]}
        unpaired = set()
        if f.name == "pairs_evidence.csv":
            unpaired = {k + (r.get("pattern", ""),) for k, r in zip(ks, rows)
                        if k in released and k + (r.get("pattern", ""),) not in pairs}
        for what, bad in (("ontologies not in MANIFEST.csv", unknown),
                          ("row(s) with another verdict than MANIFEST.csv", other),
                          ("pair(s) no view releases", unpaired)):
            if bad:
                errors.append(f"evidence/{f.name}: {len(bad)} {what}: "
                              f"{', '.join(label(k) for k in sorted(bad)[:5])}")
    print(f"evidence/: {n} rows, about released ontologies and pairs only")


def check_view(d):
    name = d.name
    pairs, ontos, stats = (read(d / "pairs.csv"), read(d / "ontologies.csv"),
                           read(d / "statistics.csv"))
    if pairs is None or ontos is None:
        errors.append(f"{name}: missing pairs.csv or ontologies.csv")
        return None

    pair_ids = {r["ontology_id"] for r in pairs}
    onto_ids = {r["ontology_id"] for r in ontos}
    if pair_ids != onto_ids:
        errors.append(f"{name}: pairs.csv and ontologies.csv disagree "
                      f"(+{len(pair_ids - onto_ids)} / -{len(onto_ids - pair_ids)})")

    if stats:
        s = stats[0]
        if int(s["n_ontologies"]) != len(onto_ids):
            errors.append(f"{name}: statistics says n_ontologies="
                          f"{s['n_ontologies']}, ontologies.csv has {len(onto_ids)}")
        if int(s["n_pairs"]) != len(pairs):
            errors.append(f"{name}: statistics says n_pairs={s['n_pairs']}, "
                          f"pairs.csv has {len(pairs)}")
        n_complete = sum(1 for r in pairs if r.get("complete_reuse") == "1")
        if int(s["n_complete_pairs"]) != n_complete:
            errors.append(f"{name}: statistics n_complete_pairs="
                          f"{s['n_complete_pairs']}, pairs.csv has {n_complete}")

    # The files live once, under corpus/. A view that names an ontology or a
    # pattern the corpus does not contain is the failure mode that matters most:
    # it makes the tables unusable while every count still looks right.
    if CORPUS.is_dir():
        missing_dirs = missing_pats = 0
        for r in pairs:
            # Paths in pairs.csv are relative to THIS view directory
            # ("../../corpus/<portion>/<id>"), so a view stays self-describing
            # wherever the release is unpacked.
            od = r.get("ontology_dir")
            if od and not (d / od).is_dir():
                missing_dirs += 1
            pf = r.get("pattern_file", "")
            if pf and not pf.startswith("(") and not (d / pf).is_file():
                missing_pats += 1
        if missing_dirs:
            errors.append(f"{name}: {missing_dirs} ontology_dir value(s) "
                          f"do not resolve")
        if missing_pats:
            errors.append(f"{name}: {missing_pats} pattern_file value(s) "
                          f"do not resolve")
    else:
        warnings.append("corpus/ is absent -- tables validated, files not "
                        "(download the corpus archive to check them)")

    portion = name.rsplit("-", 1)[0]
    return {"name": name, "n_ontologies": len(onto_ids), "n_pairs": len(pairs),
            "ids": onto_ids,
            "pairs": {(portion, r["ontology_id"], r.get("pattern", "")) for r in pairs}}


def main():
    if not VIEWS.is_dir():
        print("[ERROR] no views/ directory -- is this a release root?")
        sys.exit(1)

    print("view                        ontologies    pairs")
    print("-" * 52)
    built = {}
    for d in sorted(VIEWS.iterdir()):
        if not d.is_dir():
            continue
        r = check_view(d)
        if r:
            built[r["name"]] = r
            print(f"{r['name']:26s} {r['n_ontologies']:>10d} {r['n_pairs']:>8d}")

    for name, r in built.items():
        if name.endswith("-complete"):
            sib = built.get(name.replace("-complete", "-reuse"))
            if sib:
                extra = r["ids"] - sib["ids"]
                if extra:
                    errors.append(f"{name}: {len(extra)} ontologies absent from "
                                  f"its -reuse sibling")

    man = read(HERE / "MANIFEST.csv")
    if man is None:
        errors.append("MANIFEST.csv is missing")
    else:
        kept = {r["ontology_id"] for r in man if not r["drop_reason"]}
        union = set().union(*(r["ids"] for r in built.values())) if built else set()
        if union - kept:
            errors.append(f"{len(union - kept)} ontologies appear in a view but "
                          f"are marked dropped in MANIFEST.csv")
        if kept - union:
            errors.append(f"{len(kept - union)} ontologies are kept in MANIFEST.csv "
                          f"but appear in no view: {', '.join(sorted(kept - union)[:5])}")
        print(f"\\nMANIFEST.csv: {len(man)} ontologies considered, {len(kept)} kept; "
              f"{len(union)} appear in at least one view")
        check_provenance(man)
        check_evidence(man, set().union(*(r["pairs"] for r in built.values())))

    hashed = HERE / "corpus-hashed"
    if hashed.is_dir() and CORPUS.is_dir():
        check_hashed(hashed)

    print()
    for w in warnings:
        print(f"[WARN]  {w}")
    for e in errors:
        print(f"[ERROR] {e}")
    if errors:
        print(f"\\nFAILED: {len(errors)} error(s)")
        sys.exit(1)
    print(f"OK: {len(built)} views validated, no errors"
          + (f", {len(warnings)} warning(s)" if warnings else ""))


if __name__ == "__main__":
    main()
'''

README = """\
# ODP-Reuse: a quality-gated benchmark of ontology design pattern reuse

Ontologies that verifiably reuse Ontology Design Patterns (ODPs): one unfiltered
corpus, six quality-gated views over it, an IRI-anonymised twin of the corpus, the
ontology-to-pattern mapping, per-view statistics, and the complete record of how
the corpus was filtered.

Every ontology here survived a documented quality gate. Most candidates did not:
of **@@DISCOVERED@@** ontologies discovered, **@@KEPT@@** (@@PCTKEPT@@%) are usable.
That attrition is itself a finding, and `MANIFEST.csv` records the reason for
every exclusion.

## The six views

@@TABLE@@

`*-reuse` — every gated ontology with at least one verified reused pattern entity.
`*-complete` — the subset where at least one pattern is reused *in full*.

@@HASHED@@

## Versions

Every version is a Zenodo version under the concept DOI and a git tag of the
source repository. `history.csv` has one row per version, with its counts and its
DOI, and `archive.json` names the Zenodo record and the git tag of this version.

- A **minor** version only adds: the new GitHub ontologies a scheduled harvest
  found, listed in `additions/v<version>.csv`. No row, file or verdict of an
  earlier version changes.
- A **major** version changes the gate and re-gates every ontology of the
  previous version: `changes/v<version>.csv` lists every ontology whose verdict
  or pairs changed, with the cause.

`CHANGELOG.md` in the source repository describes each version.

## Layout

```
release-iri/
├── README.md                  this file
├── MANIFEST.csv               EVERY ontology considered, kept or dropped, with the reason
├── FILTERS.md                 the gate in full: every rule, threshold and count
├── gate_summary.csv/.md       attrition per rule, per portion
├── dataset_statistics.csv     the six views side by side
├── history.csv                one row per version: counts, DOI, what it added
├── archive.json               the Zenodo record and git tag of this version
├── provenance.csv             source and licence of every corpus file
├── validate_release.py        self-check (stdlib only)
├── zenodo.json                deposition metadata
├── additions/v<version>.csv   the ontologies each minor version added
├── changes/v<version>.csv     what each major version changed, and why
├── audit/
│   ├── audit_summary.csv      independent re-derivation of every removal
│   └── removed_<rule>.csv     the evidence, per rule
├── evidence/                  owl:imports and full-library matches (evidence only;
│                              the gate does not use them)
├── corpus/                    THE FILES, shared by all six views (corpus.zip)
│   └── <portion>/<id>/
│       ├── <id>.owl               the ontology
│       └── patterns/*.owl         the patterns it reuses
├── corpus-hashed/             IRI-anonymised twin of corpus/ (corpus-hashed.zip)
└── views/<portion>-<level>/
    ├── README.md              this view's description
    ├── pairs.csv              WHICH PATTERN BELONGS TO WHICH ONTOLOGY
    ├── ontologies.csv         per-ontology metadata
    ├── statistics.csv/.md     this view's numbers
    └── top_patterns.csv       most reused patterns here
```

The six views are **tables, not copies**: every one of them points into the single
`corpus/` tree, so the deposition holds one copy of each file.

## Start here: `pairs.csv`

The ontology-to-pattern relation, one row per (ontology, pattern):

| Column | Meaning |
|---|---|
| `ontology_id` | the ontology's id |
| `ontology_dir` | its directory, **relative to this view directory** |
| `pattern` | pattern stem (file name without extension) |
| `pattern_file` | path to the pattern file, relative to the view directory |
| `n_pattern_entities` | entities declared by the pattern |
| `n_reused_entities` | of those, how many occur in the ontology |
| `coverage_pct` | `100 * n_reused / n_pattern_entities` |
| `complete_reuse` | 1 if every pattern entity occurs in the ontology |
| `n_label_entities` | entities added by a human-confirmed label match (0 in this exact-IRI release) |

## Using it in code

Load the mapping and the files with nothing but the standard library plus rdflib:

```python
import csv
from pathlib import Path
from rdflib import Graph

view = Path("views/github-complete")

# 1. which pattern belongs to which ontology
with (view / "pairs.csv").open(encoding="utf-8") as fh:
    pairs = list(csv.DictReader(fh))

# 2. group patterns by ontology
from collections import defaultdict
by_onto = defaultdict(list)
for r in pairs:
    by_onto[r["ontology_id"]].append(r)

# 3. load one ontology and the patterns it reuses
oid = next(iter(by_onto))
# paths in pairs.csv are relative to the view directory
onto_dir = view / by_onto[oid][0]["ontology_dir"]
onto = Graph().parse(next(p for p in onto_dir.glob("*") if p.suffix in
                          (".owl", ".ttl", ".rdf", ".xml")))
for r in by_onto[oid]:
    pattern = Graph().parse(view / r["pattern_file"])
    print(oid, "reuses", r["pattern"],
          f'{r["coverage_pct"]}% ({r["n_reused_entities"]}/{r["n_pattern_entities"]})')
```

### Ground truth for a detection or extraction task

For each ontology, the ground-truth pattern instances are the pattern entities
that occur in it. Compute them as the gate and the use cases do, with the source
repository's `pipeline/` on the path:

```python
import sys; sys.path.insert(0, "pipeline")
from odpqual.entities import collect_entities, parse_graph, strip_annotations

g, _ = parse_graph(onto_path); g, _ = strip_annotations(g)
host = set(collect_entities(g, wide=True))

gt = {}
for r in by_onto[oid]:
    pg, _ = parse_graph(view / r["pattern_file"])
    pg, _ = strip_annotations(pg)
    pents = set(collect_entities(pg, wide=True))
    gt[r["pattern"]] = host & pents      # the instance to be recovered
```

Three conventions matter and are not optional if you want comparable numbers:
entity sets use the **WIDE** definition; IRIs of the `xsd:`, `rdf:`, `rdfs:` and
`owl:` vocabularies are **not entities**; and **annotation vocabularies are
stripped from both sides** (SKOS, DC, DCTERMS, CPANN, VANN, FOAF, …). All three
are implemented in `pipeline/odpqual/entities.py`.

### Worked examples

Two runnable use cases ship with the source repository. Each folder's README
gives the commands for this version, and its `CAVEATS.md` says which of its
numbers may be cited; no result is restated here.

- **ODP recommendation** — `use-cases/odp-recommendation/`. Given an ontology,
  recommend the ODPs it should reuse; recommenders built on the reuse relation are
  compared with ones that read only the pattern documentation, under
  repository-grouped cross-validation.
- **Automatic ODP extraction** — `use-cases/odp-extraction/`. Embeds each
  ontology (OWL2Vec\\*, RDF2Vec), clusters its entities, and scores the clusters
  against the ground truth above, on the plain and on the IRI-anonymised corpus.

## How the gate works

Each ontology is attributed to the **first** rule it fails, so the columns of
`gate_summary.md` partition the discovered total exactly.

| Rule | Test | Removed | Why |
|---|---|---:|---|
@@GATEROWS@@

`FILTERS.md` states each rule in full, with its threshold, its sub-reasons, and how
sensitive the corpus is to it.

**G2 is the one that changes the numbers.** The complete-reuse set published with
v1.0.0 (49 ontologies) contained 14 verbatim copies of `bag.owl`, `list.owl`,
`agentrole.owl`, `persons.owl`, `timeindexedsituation.owl` and others, matched
against the patterns they *are*. Up to v1.4.0, test (a) never fired, because the
gate read the ontology IRI after removing the ontology header; from v2.0.0 on it
does, and `changes/v2.0.0.csv` lists every ontology it removed (cause `G2(a)`).
The shrinkage is the correction, not a loss.

## Reproducing this release

From the source repository at the tag `archive.json` names, with this
deposition's `corpus.zip`:

```bash
pip install -r pipeline/requirements-reproduce.txt
unzip -q corpus.zip -d archive

# 1. every archived file is the one the gate hashed
python pipeline/verify_reproduction.py hashes --manifest release-iri/MANIFEST.csv \\
    --corpus archive/corpus

# 2. the gate, re-run on the archive, gives MANIFEST.csv
#    (build_manifest.py reads <root>/github_dataset, <root>/noOBO and <root>/OBO)
mkdir regate-root
ln -s "$PWD/archive/corpus/github" regate-root/github_dataset
ln -s "$PWD/archive/corpus/noOBO" regate-root/noOBO
ln -s "$PWD/archive/corpus/OBO" regate-root/OBO
python pipeline/build_manifest.py --data-root regate-root --out regate --max-mb 100
python pipeline/verify_reproduction.py compare --release release-iri/MANIFEST.csv \\
    --regated regate/MANIFEST.csv --additions release-iri/additions

# 3. the views, the statistics and the manifest agree with the corpus
ln -s "$PWD/archive/corpus" release-iri/corpus
python release-iri/validate_release.py
```

`.github/workflows/reproduce.yml` runs these steps every month against the newest
archived version. `--max-mb 100` skips re-parsing the few files above 100 MB (a
hosted runner has too little memory for noOBO/cco); step 1 still checks them, and
`--max-mb 0` re-parses everything. The gate is deterministic: the same files give
the same `MANIFEST.csv`. In an unpacked deposition, `python validate_release.py`
runs step 3 on its own.

Major versions are built by `pipeline/rebuild_release.py`, which re-gates every
file of the previous version; minor versions by `pipeline/merge_harvest.py` and
`pipeline/publish_harvest.py`, which `.github/workflows/harvest.yml` and
`publish-release.yml` run. `pipeline/README.md` describes every step, including
the research-question statistics (`pipeline/run_rq_stats.py`). The use cases fix
their random seeds; each one's `CAVEATS.md` says which of its numbers reproduce
exactly.

The corpus itself is a snapshot — discovery queries live APIs (GitHub, Google,
BioPortal, MatPortal, LOV), so re-harvesting will not reproduce it. The
reproducible artefact is this archived deposition, not a re-run of the
harvester.

## Licence and citation

The tables, views, statistics and documentation are **CC BY 4.0**. Code: **MIT**
(see `LICENSE` in the source repository). The ontology files and pattern files in
`corpus/` are third-party files, redistributed as they were found; each keeps its
own upstream licence, and many state none. `provenance.csv` gives the source and
licence of every corpus file, and `THIRD_PARTY.md` in the source repository
summarises them.

`corpus-hashed/` replaces every IRI of these files with a hash, so its copies are
adaptations. Its copies of files under a share-alike licence (CC BY-SA) or the GPL
are adaptations under those licences, not under CC BY 4.0. Files whose licence
allows no adaptations (CC BY-ND) are in `corpus/` unchanged and left out of
`corpus-hashed/`; `corpus-hashed/licence_exclusions.csv` lists them.

A rights holder who wants a file removed can open an issue at
https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/issues, naming the file by its
`dataset` and `ontology_id`.

Cite the version you used by its version DOI (`archive.json`, `history.csv`); the
concept DOI, **10.5281/zenodo.17751740**, always resolves to the newest version.
Machine-readable metadata is in `CITATION.cff` in the source repository. The
accompanying paper is under review; its citation will be added once it is
accepted.
"""


HASHED_NOTE_START = "`corpus-hashed/` is the IRI-anonymised twin"


def existing_hashed_note(readme: Path) -> str:
    """The README's current paragraph about corpus-hashed/, or "" if none."""
    if not readme.is_file():
        return ""
    for line in readme.read_text(encoding="utf-8").splitlines():
        if line.startswith(HASHED_NOTE_START):
            return line
    return ""


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True, type=Path)
    ap.add_argument("--keep-hashed-note", action="store_true",
                    help="when corpus-hashed/ is absent (it is a Zenodo-only file "
                         "tree, so it is absent in CI), keep the README's existing "
                         "paragraph about it instead of describing it as missing")
    args = ap.parse_args(argv)
    rel = args.release

    stats_path = rel / "dataset_statistics.csv"
    rows = []
    if stats_path.is_file():
        with stats_path.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))

    lines = ["| Dataset | Ontologies | Pairs | Distinct patterns | Fully reused pairs |",
             "|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| `{r['dataset']}` | {r['n_ontologies']} | {r['n_pairs']} "
                     f"| {r['n_distinct_patterns']} | {r['n_complete_pairs']} |")
    table = "\n".join(lines)

    n_discovered = n_kept = 0
    man = rel / "MANIFEST.csv"
    if man.is_file():
        with man.open(encoding="utf-8") as fh:
            mrows = list(csv.DictReader(fh))
        n_discovered = len(mrows)
        n_kept = sum(1 for r in mrows if not r["drop_reason"])

    # Per-rule attrition, read from the release rather than written by hand: a
    # gate table with hard-coded counts is the first thing to go stale after a
    # re-gate, and it is the table readers trust most.
    gsum = rel / "gate_summary.csv"
    counts: dict[str, int] = {}
    per_portion = []
    if gsum.is_file():
        with gsum.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                per_portion.append(
                    f"{r['dataset']} {r['discovered']} → "
                    f"{r['kept_reuse']}")
                for k, v in r.items():
                    if k.startswith("dropped_"):
                        counts[k] = counts.get(k, 0) + int(v or 0)
    GATE = [
        ("G1", "parses as RDF", "dropped_G1_parse",
         "an unparseable file cannot be analysed"),
        ("G2", "**is not itself a copy of a pattern**: it is removed if (a) it "
         "declares a pattern's ontology IRI as its own (one in "
         "`pipeline/odpqual/pattern_catalogue.csv`, or one its own pattern files "
         "declare), (b) it is byte-identical to one of its patterns, or (c) its "
         "entity set equals a pattern's",
         "dropped_G2_pattern_copy",
         "a 100%-reuse criterion is *tautological* on a file that **is** the pattern"),
        ("G3", "is not a byte-identical duplicate of another ontology",
         "dropped_G3_duplicate",
         "forks and mirrors inflate counts and leak across train/test splits"),
        ("G4", "contributes at least **1** entity of its own, beyond its patterns",
         "dropped_G4_substantive",
         "an ontology that adds nothing to its patterns is an aggregation of them, "
         "not a reusing ontology; every ontology dropped here contributes exactly "
         "zero"),
        ("G5", "has ≥1 pattern with a non-empty entity overlap",
         "dropped_G5_has_gt",
         "no overlap means no reuse signal and nothing to score against"),
        ("G6", "has ≥1 pattern reused *in full* (the `*-complete` views only)",
         "dropped_G6_complete_reuse",
         "applied *after* G1–G5, so it cannot be satisfied by a pattern copy"),
    ]
    gate_rows = "\n".join(
        f"| **{code}** | {test} | {counts.get(key, 0):,} | {why} |"
        for code, test, key, why in GATE)

    hashed = rel / "corpus-hashed"
    kept_note = (existing_hashed_note(rel / "README.md")
                 if args.keep_hashed_note and not hashed.is_dir() else "")
    if kept_note:
        hashed_note = kept_note
    elif hashed.is_dir():
        nfiles = sum(1 for _ in hashed.rglob("*.nt"))
        hashed_note = (
            f"`corpus-hashed/` is the IRI-anonymised twin of `corpus/`: "
            f"{nfiles:,} files, same content and same reuse relations, every IRI "
            f"replaced by a deterministic hash. Use **hashed to evaluate** a "
            f"detection method — it removes the namespace-recognition shortcut "
            f"— and **plain to inspect or curate**. Its files are N-Triples "
            f"whatever the original serialisation was; `format_map.csv` records "
            f"what each one was, and directory names are left unhashed so the tree "
            f"still aligns with `MANIFEST.csv`.")
    else:
        hashed_note = (
            "An IRI-anonymised twin of the corpus can be built with "
            "`python pipeline/hash_corpus.py --corpus <release>/corpus`; it is not "
            "included in this deposition.")

    body = README
    for token, value in (
            ("@@TABLE@@", table),
            ("@@DISCOVERED@@", f"{n_discovered:,}"),
            ("@@KEPT@@", f"{n_kept:,}"),
            ("@@PCTKEPT@@",
             f"{100.0 * n_kept / n_discovered:.1f}" if n_discovered else "0"),
            ("@@GATEROWS@@", gate_rows),
            ("@@HASHED@@", hashed_note)):
        body = body.replace(token, value)
    leftover = [tok for tok in ("@@TABLE@@", "@@DISCOVERED@@", "@@KEPT@@",
                                "@@PCTKEPT@@", "@@GATEROWS@@", "@@HASHED@@")
                if tok in body]
    assert not leftover, f"unsubstituted placeholders: {leftover}"
    (rel / "README.md").write_text(body, encoding="utf-8")
    print(f"[OK] {rel / 'README.md'}")

    (rel / "validate_release.py").write_text(VALIDATOR, encoding="utf-8")
    print(f"[OK] {rel / 'validate_release.py'}")

    zenodo = {
        "title": "ODP-Reuse: a quality-gated benchmark of Ontology Design Pattern reuse",
        "upload_type": "dataset",
        "access_right": "open",
        "license": "cc-by-4.0",
        "description": (
            f"Ontologies that verifiably reuse Ontology Design Patterns (ODPs): "
            f"one unfiltered corpus of {n_discovered:,} discovered ontologies, "
            f"six quality-gated views over it ({n_kept:,} ontologies pass the "
            f"gate), an IRI-anonymised twin of the corpus, the "
            f"ontology-to-pattern mapping with per-pair coverage, per-view "
            f"statistics, and the complete record of how the corpus was "
            f"filtered.\n\n"
            f"Every ontology carries a gate verdict and, where it was excluded, "
            f"the rule and the evidence for the exclusion, so any rule can be "
            f"disputed and re-run rather than taken on trust. The gate removes "
            f"files that are themselves copies of a pattern (which make a "
            f"100%-reuse criterion tautological), byte-identical duplicates, "
            f"ontologies that contribute no entity of their own, and ontologies "
            f"with no pattern overlap to score against. FILTERS.md states each "
            f"rule with its threshold and counts; audit/ holds an independent "
            f"re-derivation of all removals, and validate_release.py checks an "
            f"unpacked copy for internal consistency.\n\n"
            f"Also included: a reproducible six-stage pipeline "
            f"(discover, repair, normalise, gate, audit, publish); the source "
            f"repository adds two worked use cases, ODP recommendation and "
            f"automatic ODP extraction, each with its own protocol, statistics "
            f"and caveats.\n\n"
            f"Licences: the tables, views, statistics and documentation are "
            f"CC BY 4.0. The ontology files and pattern files in the corpus and "
            f"its IRI-anonymised twin are third-party files, redistributed under "
            f"their own upstream licences; many state none. provenance.csv gives "
            f"the source and licence of every corpus file. The twin's copies are "
            f"adaptations: those of files under a share-alike licence (CC BY-SA) "
            f"or the GPL are adaptations under those licences, and files whose "
            f"licence allows no adaptations (CC BY-ND) are in the corpus but not "
            f"in the twin (corpus-hashed/licence_exclusions.csv lists them).\n\n"
            f"A rights holder who wants a file removed can open an issue at "
            f"https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/issues, naming the "
            f"file by its dataset and ontology_id."),
        "keywords": ["ontology design patterns", "ontology reuse", "benchmark",
                     "knowledge graphs", "semantic web", "OWL", "data quality",
                     "reproducibility"],
        "creators": [
            {"name": "Norouzi, Ebrahim",
             "affiliation": "FIZ Karlsruhe -- Leibniz Institute for Information "
                            "Infrastructure",
             "orcid": "0000-0002-2691-6995"},
            {"name": "Hertling, Sven",
             "affiliation": "FIZ Karlsruhe / University of Mannheim",
             "orcid": "0000-0003-0333-5888"},
            {"name": "Waitelonis, Jörg", "affiliation": "FIZ Karlsruhe",
             "orcid": "0000-0001-7192-7143"},
            {"name": "Sack, Harald",
             "affiliation": "FIZ Karlsruhe / Karlsruhe Institute of Technology",
             "orcid": "0000-0001-7069-9804"},
        ],
    }
    (rel / "zenodo.json").write_text(json.dumps(zenodo, indent=2,
                                                ensure_ascii=False) + "\n",
                                     encoding="utf-8")
    print(f"[OK] {rel / 'zenodo.json'}")


if __name__ == "__main__":
    main()
