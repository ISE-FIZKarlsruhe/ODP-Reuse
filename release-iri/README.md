# ODP-Reuse: a quality-gated benchmark of ontology design pattern reuse

Ontologies that verifiably reuse Ontology Design Patterns (ODPs): one unfiltered
corpus, six quality-gated views over it, an IRI-anonymised twin of the corpus, the
ontology-to-pattern mapping, per-view statistics, and the complete record of how
the corpus was filtered.

Every ontology here survived a documented quality gate. Most candidates did not:
of **3,764** ontologies discovered, **683** (18.1%) are usable.
That attrition is itself a finding, and `MANIFEST.csv` records the reason for
every exclusion.

## The six views

| Dataset | Ontologies | Pairs | Distinct patterns | Fully reused pairs |
|---|---:|---:|---:|---:|
| `github-reuse` | 640 | 944 | 48 | 87 |
| `github-complete` | 72 | 218 | 35 | 87 |
| `noOBO-reuse` | 35 | 59 | 24 | 2 |
| `noOBO-complete` | 2 | 9 | 6 | 2 |
| `OBO-reuse` | 8 | 758 | 420 | 620 |
| `OBO-complete` | 8 | 758 | 420 | 620 |

`*-reuse` — every gated ontology with at least one verified reused pattern entity.
`*-complete` — the subset where at least one pattern is reused *in full*.

`corpus-hashed/` is the IRI-anonymised twin of `corpus/`: 9,807 files with every identifier hashed. Every IRI, as subject, predicate or object and as the datatype of a literal, is replaced by a deterministic hash, except those of the language's own vocabularies (RDF, RDFS, OWL, XSD, XML) and of the annotation vocabularies the gate strips. Literal text is not hashed, but rdflib writes a typed literal of a datatype it knows in its normalised form (`"1"^^xsd:boolean` as `"true"^^xsd:boolean`), so its text can differ from the source's. Two kinds of statement are left out: every statement that uses an IRI of CPANN, the annotation schema of ontologydesignpatterns.org (47,949 statements in 3,567 files), and every statement RDF does not allow, such as a literal as subject or a predicate that is not an IRI (183 statements in 1 file); `corpus-hashed/dropped_statements.csv` lists them per file. 15 files of `corpus/` are not in it (`corpus-hashed/licence_exclusions.csv`): 13 under CC BY-ND 3.0 by their recorded licence and 2 whose own licence statement is CC BY-NC-ND 3.0; hashing adapts a file, and these licences allow no adaptations. Use **hashed to evaluate** a detection method — no identifier names an ODP namespace, though literal text in 2,216 files still mentions ontologydesignpatterns.org — and **plain to inspect or curate**. `pipeline/hash_corpus.py` built it with Python 3.11.18, libexpat 2.9.0, rdflib 7.6.0 and pyparsing 3.0.9, without html5rdf (its `README.md` records them). Its files are N-Triples whatever the original serialisation was; `format_map.csv` records what each one was, and directory names are left unhashed so the tree still aligns with `MANIFEST.csv`.

## Versions

Every version is a Zenodo version under the concept DOI and a git tag of the
source repository. `history.csv` has one row per version, with its counts and its
DOI, and `archive.json` names the Zenodo record and the git tag of this version.

- A **minor** version only adds: the new ontologies that a scheduled GitHub
  harvest or a review of papers and repositories found, listed in
  `additions/v<version>.csv`. No row, file or verdict of an earlier version
  changes. `evidence/` is not extended: it describes the ontologies of the last
  major version.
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
  ontology (OWL2Vec\*, RDF2Vec), clusters its entities, and scores the clusters
  against the ground truth above, on the plain and on the IRI-anonymised corpus.

## How the gate works

Each ontology is attributed to the **first** rule it fails, so the columns of
`gate_summary.md` partition the discovered total exactly.

| Rule | Test | Removed | Why |
|---|---|---:|---|
| **G1** | parses as RDF | 425 | an unparseable file cannot be analysed |
| **G2** | **is not itself a copy of a pattern**: it is removed if (a) it declares a pattern's ontology IRI as its own (one in `pipeline/odpqual/pattern_catalogue.csv`, or one its own pattern files declare), (b) it is byte-identical to one of its patterns, or (c) its entity set equals a pattern's | 206 | a 100%-reuse criterion is *tautological* on a file that **is** the pattern |
| **G3** | is not a byte-identical duplicate of another ontology | 331 | forks and mirrors inflate counts and leak across train/test splits |
| **G4** | contributes at least **1** entity of its own, beyond its patterns | 1,658 | an ontology that adds nothing to its patterns is an aggregation of them, not a reusing ontology; every ontology dropped here contributes exactly zero |
| **G5** | has ≥1 pattern with a non-empty entity overlap | 461 | no overlap means no reuse signal and nothing to score against |
| **G6** | has ≥1 pattern reused *in full* (the `*-complete` views only) | 0 | applied *after* G1–G5, so it cannot be satisfied by a pattern copy |

`FILTERS.md` states each rule in full, with its threshold, its sub-reasons, and how
sensitive the corpus is to it.

**What G1 removes.** G1 removes an ontology folder whose ontology file rdflib cannot
parse, and one that holds no RDF file (`parsed` is `NoOntologyFile` in
`MANIFEST.csv`): in this version 425 folders, 372 whose file does not parse and 53
with no RDF file. A file that does not parse is an OWL ontology in a syntax rdflib
does not read (OWL/XML, functional or Manchester syntax), a file that is not RDF,
RDF inside a Markdown or JSON wrapper, or malformed RDF; `error_detail` gives the
parser's message. With libexpat before 2.11.0, the file of
`github/nakamura196_portal_pro_NHK` does not parse (*Parser version*, below). A
pattern file that does not parse removes no folder: the gate names it in its
folder's `pattern_errors` (12 files in this version), and reads no pattern file of a
folder G1 removes.

**Files that do not parse.** 396 files of `corpus/` do not parse, 372 ontology files
and 24 pattern files: 12 in folders past G1, which name them in `pattern_errors`,
and 12 in folders G1 removes, whose pattern files the gate does not read. The
IRI-anonymised twin cannot hash them either: `corpus-hashed/hash_failures.csv` lists
them, apart from 2 files left out of the twin for their licence
(`licence_exclusions.csv`). By their first bytes, 191 are OWL ontologies in a syntax
rdflib does not read, OWL/XML (138), functional syntax (50) or Manchester syntax
(3); 133 are not RDF; 14 are RDF inside Markdown or JSON wrappers; and 58 are
malformed RDF.

**Parser version.** Whether a file passes G1 also depends on the XML parser beneath
rdflib: rdflib reads RDF/XML through Python's `pyexpat`, so the libexpat that Python
uses decides which element names are well-formed. `pipeline/rebuild_release.py`
rebuilt v2.0.0's `MANIFEST.csv`, `views/`, `dataset_statistics.csv`,
`gate_summary.csv`/`.md`, `audit/` and `changes/v2.0.0.csv` with Python 3.11.18,
libexpat 2.9.0, rdflib 7.6.0 and pyparsing 3.0.9, without html5rdf;
`pipeline/evidence_imports.py` recomputed `evidence/` with the same versions (its
`summary.json` records them). The minor versions after v2.0.0 gate and hash their
additions with the Python, rdflib and pyparsing the workflows pin, and stop if
libexpat is 2.11.0 or later or html5rdf is installed (`pipeline/publish_harvest.py
environment`). libexpat 2.11.0 and later accept the larger set of name characters of
XML 1.0 (Fifth Edition); with them exactly one row of v2.0.0's `MANIFEST.csv`
differs: `github/nakamura196_portal_pro_NHK`, an element name of which holds the
full-width parentheses U+FF08 and U+FF09, parses (869 triples) and is dropped at G4
instead of G1, so GitHub's G1 and G4 counts read 423 and 1,659 instead of 424 and
1,658. No kept ontology, pair or view changes. To see which libexpat your Python
uses, run `python -c "import pyexpat; print(pyexpat.EXPAT_VERSION)"`.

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
# a Python whose libexpat is older than 2.11.0, such as CPython 3.11.18
# (check: python -c "import pyexpat; print(pyexpat.EXPAT_VERSION)")
pip install -r pipeline/requirements-reproduce.txt
unzip -q corpus.zip -d archive

# 1. every archived file is the one the gate hashed
python pipeline/verify_reproduction.py hashes --manifest release-iri/MANIFEST.csv \
    --corpus archive/corpus

# 2. the gate, re-run on the archive, gives MANIFEST.csv
#    (build_manifest.py reads <root>/github_dataset, <root>/noOBO and <root>/OBO)
mkdir regate-root
ln -s "$PWD/archive/corpus/github" regate-root/github_dataset
ln -s "$PWD/archive/corpus/noOBO" regate-root/noOBO
ln -s "$PWD/archive/corpus/OBO" regate-root/OBO
python pipeline/build_manifest.py --data-root regate-root --out regate --max-mb 100
python pipeline/verify_reproduction.py compare --release release-iri/MANIFEST.csv \
    --regated regate/MANIFEST.csv --additions release-iri/additions

# 3. the views, the statistics and the manifest agree with the corpus
ln -s "$PWD/archive/corpus" release-iri/corpus
python release-iri/validate_release.py
```

`.github/workflows/reproduce.yml` runs these steps every month against the newest
archived version. `--max-mb 100` skips re-parsing the few files above 100 MB (a
hosted runner has too little memory for noOBO/cco); step 1 still checks them, and
`--max-mb 0` re-parses everything. The gate is deterministic: the same files in
the same environment (the versions of Python, libexpat, rdflib and pyparsing; see
*Parser version* above) give the same rows of `MANIFEST.csv`
(`verify_reproduction.py compare` ignores their order). In an unpacked
deposition, `python validate_release.py` runs step 3 on its own.

Major versions are built by `pipeline/rebuild_release.py`, which re-gates every
file of the previous version; minor versions by `pipeline/merge_harvest.py` and
`pipeline/publish_harvest.py`, which `.github/workflows/harvest.yml` (a GitHub
harvest) or `add-paper-repository.yml` (a reviewed list of ontologies, which
`pipeline/stage_pr_additions.py` downloads) and then `publish-release.yml` run.
`pipeline/README.md` describes every step, including the research-question
statistics (`pipeline/run_rq_stats.py`). The use cases fix their random seeds;
each one's `CAVEATS.md` says which of its numbers reproduce exactly.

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
are adaptations under those licences, not under CC BY 4.0. A file whose recorded
licence (`provenance.csv`, column `license_spdx`) or own licence statement
(`license_in_file`) allows no adaptations, such as CC BY-ND or CC BY-NC-ND, is in
`corpus/` unchanged and left out of `corpus-hashed/`;
`corpus-hashed/licence_exclusions.csv` lists each one, with its licence and the
reason.

A rights holder who wants a file removed can open an issue at
https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/issues, naming the file by its
`dataset` and `ontology_id`.

Cite the version you used by its version DOI (`archive.json`, `history.csv`); the
concept DOI, **10.5281/zenodo.17751740**, always resolves to the newest version.
Machine-readable metadata is in `CITATION.cff` in the source repository. The
accompanying paper is under review; its citation will be added once it is
accepted.
