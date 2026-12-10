# OBO-complete

DOS-DP portion (OBO-family ontologies built from YAML templates) — **ontologies in which at least one pattern is reused in full**

Part of the **ODP-Reuse** release. This directory holds tables only: the
ontologies and the ODP files they reuse are in the release's unfiltered corpus,
`../../corpus/<portion>/<id>/`, which the tables point into.

## Contents

| Path | What it is |
|---|---|
| `pairs.csv` | **the ontology-to-pattern mapping** — one row per (ontology, pattern) |
| `ontologies.csv` | per-ontology metadata (entity counts, reuse measures) |
| `statistics.csv`, `statistics.md` | this view's numbers (`../../dataset_statistics.csv` has all six views) |
| `top_patterns.csv` | the most frequently reused patterns here |

## `pairs.csv` columns

| Column | Meaning |
|---|---|
| `ontology_id` | directory name under `../../corpus/<portion>/` |
| `ontology_dir` | path to the ontology's directory, relative to this directory |
| `pattern` | pattern stem (its file name without extension) |
| `pattern_file` | path to the pattern file, relative to this directory |
| `n_pattern_entities` | entities declared by the pattern |
| `n_reused_entities` | of those, how many occur in the ontology |
| `coverage_pct` | `100 * n_reused / n_pattern_entities` |
| `complete_reuse` | 1 if every pattern entity occurs in the ontology |
| `n_label_entities` | entities added by a human-confirmed label match (0 in the exact-IRI release) |

## Headline statistics

| Measure | Value |
|---|---:|
| Ontologies | 8 |
| Ontology–pattern pairs | 758 |
| Distinct patterns | 420 |
| Ontologies with a fully reused pattern | 8 |
| Fully reused pairs | 620 |
| Mean patterns per ontology | 94.75 |
| Mean pattern coverage (%) | 94.19 |
| Median entities per ontology | 32095 |

## How this dataset was built

Every ontology here passed the quality gate (`pipeline/odpqual/gate.py` in the source
repository; `../../FILTERS.md` states every rule in full):

1. **G1** it parses as RDF;
2. **G2** it is *not itself a copy of a pattern* — its `owl:Ontology` IRI is not the
   ontology IRI of a known pattern (`pipeline/odpqual/pattern_catalogue.csv`, or one
   of its own pattern files), it is not byte-identical to one of its patterns, and
   its entity set does not equal a pattern's;
3. **G3** it is not a byte-identical duplicate of another ontology (forks and
   mirrors collapse to one representative: the copy published first);
4. **G4** it contributes at least 1 entity of its own beyond its patterns;
5. **G5** at least one pattern has a non-empty entity overlap.
6. **G6** at least one pattern is reused in full, evaluated after
   rules 1-5 have already removed pattern copies and duplicates.


Rule G2 matters most. A 100%-exact-IRI criterion is *tautological* on a file that
is a verbatim copy of a pattern, and the complete-reuse set published with v1.0.0
contained 14 such files out of 49. They are excluded here.

Entity sets use the WIDE definition (declared classes and properties, plus IRIs
occurring only in a class/property/individual position). IRIs of the `xsd:`, `rdf:`,
`rdfs:` and `owl:` vocabularies are not entities, so a shared datatype such as
`xsd:dateTime` is not reuse. Annotation vocabularies
(SKOS, DC, DCTERMS, CPANN, VANN, FOAF, …) are stripped from **both** the ontology
and the pattern before comparison, so the two sides are treated identically.

## Checking it

`../../MANIFEST.csv` in this release records **every** ontology considered, including
the ones the gate dropped and why — so these counts can be audited rather than
taken on trust. `../../validate_release.py` checks this view against the corpus and
the manifest, and the release's `../../README.md` shows how to re-run the gate on
the archived corpus and compare the result with `../../MANIFEST.csv`.
