# Reproducible pipeline: quality gate, release, RQ1–RQ3

This directory rebuilds every ontology count and every RQ table in the paper from
the archived corpus, with no dependency on the PatternMiner repository. It exists
because the counts of the paper's first version did not reconcile: that paper
reported 1,658 GitHub ontologies while PatternMiner evaluated a differently-sized
corpus, DOS-DP results existed in the paper but not in PatternMiner's aggregates,
and the complete-reuse "gold standard" contained pattern copies matched against
themselves.

**One rule governs everything here: no count appears in any manuscript that is
not a documented filter over `MANIFEST.csv`.** Every number below is dataset
v2.0.0's unless it names another version; [`FILTERS.md`](FILTERS.md) documents
each filter with its counts.

---

## Layout

```
pipeline/
├── odpqual/                   the quality gate; a change here is a major version
│   ├── entities.py            entity sets (NARROW/WIDE), built-ins, annotation stripping, the fixed base
│   ├── gate.py                rules G1–G6
│   ├── pattern_catalogue.csv  ontology IRIs of the reference patterns (G2(a))
│   └── pattern_catalogue_sources.csv   the library versions the catalogue was read from
├── odpstats/                  RQ measures (rq_stats.py, forms.py, owlapi.py)
├── owlapi-metrics/            the OWL API tool (Java) behind RQ3
├── build_manifest.py          gate a corpus → MANIFEST.csv, gate_summary.{csv,md}
├── audit_filters.py           one removal report per filter, each removal re-verified from the files
├── build_release.py           the publishable release: views, statistics, tables
├── rebuild_release.py         a major version: re-gate the whole archive → changes/
├── merge_harvest.py           a harvest version: add a harvest's new ontologies, never remove
├── diff_release.py            what a fresh harvest changed, for the harvest's run summary
├── publish_harvest.py         the steps that turn a merged harvest into a recorded version
├── verify_reproduction.py     the archive reproduces MANIFEST.csv (hashes; re-gate and compare)
├── hash_corpus.py             the IRI-hashed twin (corpus-hashed)
├── build_provenance.py        provenance.csv: source, retrieval and licence of every corpus file
├── evidence_imports.py        evidence/: owl:imports and full-library matches, as evidence only
├── write_release_readme.py    the release README, zenodo.json and validate_release.py
├── gen_site.py                the documentation site, docs/
├── zenodo_publish.py          a new Zenodo version under the concept DOI
├── run_rq_stats.py            RQ1–RQ3 tables
├── g4_sensitivity.py          the cost of the G4 threshold (FILTERS.md §D2)
├── check_repo_claims.py       every repository path a manuscript cites exists in a clone
├── compare_tracks.py          legacy: the exact-IRI and the iri+label track side by side
└── run_uc_recommendation.py   superseded by use-cases/odp-recommendation (see its docstring)

The two use cases live outside this directory, each self-contained, and import
the gate from here so all three agree on what an entity is:

    ../use-cases/odp-recommendation/   UC2, the dataset as training signal
    ../use-cases/odp-extraction/       UC1, the dataset as ground truth
```

---

## Install

Every command in this file runs from the repository root.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r pipeline/requirements.txt
pip install -r pipeline/requirements-reproduce.txt  # the pinned RDF parser the release was gated with
```

`gensim` imports `scipy.linalg.triu`, removed in scipy ≥ 1.12. The embedders call
`_common.scipy_triu_patch()` before importing `gensim`, so no pin is needed —
but if you import `gensim` yourself first, apply the shim.

---

## Data layout

The release corpus (`corpus.zip` on Zenodo) is three sibling directories, each
holding one directory per ontology:

```
corpus/
├── github/<ontology_id>/<file> + patterns/*     GitHub portion
├── noOBO/<ontology_id>/...                      Paper & Repository portion
└── OBO/<ontology_id>/...                        DOS-DP portion
```

`MANIFEST.csv` names each ontology's file in `path`, relative to `corpus/`.
`build_manifest.py` reads the GitHub portion under the name `github_dataset/`,
so give it a root of links (the commands below). Dataset keys used everywhere:
`github`, `noOBO`, `OBO`.

---

## Step 1 — the quality gate

```bash
mkdir regate-root
ln -s "$PWD/corpus/github" regate-root/github_dataset
ln -s "$PWD/corpus/noOBO"  regate-root/noOBO
ln -s "$PWD/corpus/OBO"    regate-root/OBO
python pipeline/build_manifest.py --data-root regate-root --out regate --max-mb 100
python pipeline/verify_reproduction.py compare --release release-iri/MANIFEST.csv \
    --regated regate/MANIFEST.csv --additions release-iri/additions
```

`build_manifest.py` writes `MANIFEST.csv` (one row per ontology, every gate
column), `gate_summary.{csv,md}` and a cache that `--resume` continues from.
`--max-mb 100` skips re-parsing the five largest files (`noOBO/cco` alone is
1.1 GB); `verify_reproduction.py hashes` still checks their bytes, and
`--max-mb 0` (the default) parses everything. The `compare` step gates in the
order the release was built (`--additions`); the repository's top-level
`README.md` explains why.

### The rules, and why each exists

| Rule | Test | Justification |
|---|---|---|
| **G1** parseable | the ontology file parses as RDF | an unparseable file cannot be analysed; 424 of the 3,678 GitHub files (11.5%) fail |
| **G2** not a pattern copy | (a) its `owl:Ontology` IRI is not the ontology IRI of a reference pattern; (b) it is not byte-identical to one of its pattern files; (c) its entity set does not equal a pattern file's | **the decisive rule.** A 100%-exact-IRI criterion is tautological on a file that *is* the pattern. In the paper's first version, 14 of the 49 published complete-reuse ontologies were verbatim copies of `bag.owl`, `list.owl`, `agentrole.owl`, … |
| **G3** not a duplicate | among identical content hashes, keep the lexicographically first | 331 of the 3,678 GitHub files (9.0%) are byte-identical fork or mirror copies; duplicates inflate counts and leak across splits |
| **G4** substantive | contributes ≥ `--min-own-entities` (default 1) entities not supplied by its patterns | 1,658 of the 3,678 GitHub files (45.1%) contribute no entity of their own: configuration and metadata stubs that cannot exhibit reuse |
| **G5** has ground truth | ≥ 1 pattern with non-empty entity intersection | required for evaluation |
| **G6** complete reuse | ≥ 1 pattern fully contained, evaluated **after** G1–G5 | the original criterion, now unsatisfiable by a file being a copy of the pattern |

Each ontology is attributed to the **first** rule it fails, so the
`gate_summary` columns partition `discovered` exactly. [`FILTERS.md`](FILTERS.md)
defines the reference patterns of G2(a) and gives every count.

### Two deliberate choices

**No size limit on the dataset.** A 1 GB ontology is a legitimate corpus member,
so `--max-mb` defaults to `0` (unlimited). Size constrains only single
computations, where it is recorded as a skip reason rather than a dataset
exclusion.

**Annotations are stripped before analysis.** PatternMiner filtered
annotation vocabularies (SKOS, DC, DCTERMS, CPANN) on the *pattern* side but not
on the *host ontology* side, so `dcterms`/`skos` edges became random-walk edges
and KGE triples for hosts but not for patterns — biasing every host-vs-pattern
comparison. `odpqual.entities.strip_annotations` removes them from both sides.
Pass `--keep-annotations` to reproduce the old asymmetric behaviour.

### Entity definitions

`collect_entities` is byte-compatible with PatternMiner's
`rq_0_cache/build_cache.py::_collect_entities`, except that from v2.0.0 on the
IRIs of the `xsd:`, `rdf:`, `rdfs:` and `owl:` vocabularies are not entities.
`WIDE` (the default, matching PatternMiner's clean run which set
`ODP_WIDE_ENTITIES=1`) additionally collects IRIs occurring only in a
class/property/individual position. Relative IRIs resolve against a fixed base,
`file:///odp-reuse/corpus/<dataset>/<ontology_id>/[patterns/]<file>`, so a count
does not depend on where the corpus is unpacked. An early validation run of this
gate kept 38 Paper & Repository ontologies, matching PatternMiner's
`gt_quality_noOBO.csv` (`ok = 38`); v2.0.0 keeps 35.

---

## Step 2 — RQ1–RQ3

```bash
python pipeline/run_rq_stats.py --manifest release-iri/MANIFEST.csv \
    --corpus corpus --population gated --datasets github noOBO --out out/rq_gh_pr
```

`--population gated` (the default) analyses the `MANIFEST.csv` rows with an
empty `drop_reason`, the paper's population; `--population all` every row that
parsed. RQ3 needs the OWL API tool (`--owlapi-jar`, built from
`owlapi-metrics/`); the DOS-DP ontologies run one per JVM, and `--rows-from`
merges the runs. `python pipeline/run_rq_stats.py --help` and the script's
docstring give the full commands.

| Output | Content |
|---|---|
| `pairs.csv`, `per_ontology.csv` | one row per (ontology, pattern) and per ontology: coverage and entity counts |
| `rq2_entity_forms.csv` | row level: the reuse forms of each reused entity |
| `skipped.csv` | every ontology a run could not analyse, with the reason |
| `rq1_extent.csv`, `rq1_top_patterns.csv`, `coverage.csv`, `beyond_pattern.csv` | RQ1: extent of reuse, most reused patterns, coverage, entities added beyond the patterns |
| `rq2_forms.csv`, `rq2_copied_verbatim.csv`, `rq2_imports.csv`, `rq2_occurrences.csv` | RQ2: reuse forms under both partner rules, verbatim copies, imports |
| `owlapi_files.csv`, `owlapi_metrics.tsv`, `rq3_*.csv` | RQ3: OWL API constructs, expressivity and profiles |
| `summary.json` | the run's settings and headline values |

The final v2.0.0 run merges its runs into `pipeline/out/rq_v2.0.0/`.

---

## Step 3 — the use cases

Each use case has its own README, protocol and caveats:

- **UC1, extraction** — `../use-cases/odp-extraction/` (`tools/make_gt.py`,
  `tools/run_uc1.py`, `tools/run_method_eval.py`, `tools/score_uc1.py`).
- **UC2, recommendation** — `../use-cases/odp-recommendation/`, under the
  protocol frozen in `PROTOCOL.md` (`python -m recobench.run`,
  `tools/make_stats.py`, `tools/make_table.py`).

The earlier `run_rq5_extraction.py` no longer exists, and
`run_uc_recommendation.py` only re-reads pre-v2.0.0 results.

### Nothing is skipped silently

An ontology a step could not process is recorded with a reason — the gate's
`drop_reason`, the RQ run's `skipped.csv`, the use cases' run records (see
`FILTERS.md` §B). Silent drops are how the original count inconsistencies arose;
a skip is data, not noise.

---

## Reconciling with PatternMiner (historical)

This comparison was made before v1.2.0, with a G4 threshold of 10 own entities,
on the 1,887 GitHub ontologies of that time:

| gate rule | count | `gt_quality_github.csv` | count |
|---|---:|---|---:|
| G1 parse | 268 | `parse_error` | 234 |
| G4 substantive | 716 | `too_few_entities` | 626 |
| G5 has GT | 439 | `no_match` | 411 |
| kept | 242 | `ok` | 202 |
| G3 duplicate | 209 | *(no dedup exists upstream)* | — |

Residual differences are accounted for: PatternMiner audits 1,784 of 1,887
ontologies; it has no deduplication; and its stub criterion differs from G4's
threshold of that time.

**Before citing any PatternMiner number**, check
`PatternMiner/aggregates/PROVENANCE.md`. Note that
`per_ontology_f1_{combined,github,noOBO}.csv` currently hold +194/+164/+30 rows
more than PROVENANCE documents, so that citation gate is stale for exactly the
files it clears.

---

## Determinism

The gate, the views and the statistics are deterministic: re-running them on the
archived corpus reproduces the release (`reproduce.yml` checks it monthly). The
use cases fix their seeds (embedders 42, K-Means `random_state=42`, bootstrap
seed 0), but some results also depend on Python's hash seed: set
`PYTHONHASHSEED` as `use-cases/odp-extraction/CAVEATS.md` explains. The corpus
itself is a snapshot: the discovery pipeline queries live APIs, so
re-harvesting will not reproduce it — use the archived Zenodo release.
