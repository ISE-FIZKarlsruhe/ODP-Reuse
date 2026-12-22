# Changelog

Every version is a git tag, a GitHub Release and a Zenodo version under the
concept DOI [10.5281/zenodo.17751740](https://doi.org/10.5281/zenodo.17751740),
which always resolves to the newest. Earlier versions stay resolvable under
their own DOIs. The newest version is **v2.1.0** (2026-12-18); six versions have been published.

## The dataset over time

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

## Every version

| Version | Corpus | Gated | Pairs | Added | Zenodo |
|---|---:|---:|---:|---|---|
| **v2.1.0** · 2026-12-18 | 3,776 | 684 | 1,762 | +1 · +1 pairs | [zenodo.25396759](https://doi.org/10.5281/zenodo.25396759) |
| **v2.0.0** · 2026-12-16 | 3,764 | 683 | 1,761 | baseline | [zenodo.25288706](https://doi.org/10.5281/zenodo.25288706) |
| **v1.4.0** · 2026-12-02 | 3,779 | 693 | 1,741 | +14 · +22 pairs | [zenodo.24734140](https://doi.org/10.5281/zenodo.24734140) |
| **v1.3.0** · 2026-11-08 | 3,705 | 679 | 1,719 | +178 · +202 pairs | [zenodo.24054749](https://doi.org/10.5281/zenodo.24054749) |
| **v1.2.0** · 2026-08-05 | 1,973 | 501 | 1,517 | baseline | [zenodo.21808321](https://doi.org/10.5281/zenodo.21808321) |
| **v1.0.0** · 2025-11-28 | — | — | — | — | [zenodo.17751741](https://doi.org/10.5281/zenodo.17751741) |

`release-iri/history.csv` holds these numbers for every version and view, and
`release-iri/additions/v<version>.csv` lists the ontologies each version added.

## Release notes

### v2.1.0 — 2026-12-18

**+1 ontology · +1 ontology–pattern pair** in the quality-gated views, from the Paper & Repository review of the WOP 2025 and 2026 proceedings ([workflow run](https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/actions/runs/50273485733)). 12 ontologies were added to the corpus; 1 passes the quality gate and the other 11 are kept with the rule that excluded them.

No ontology, file or verdict of an earlier version was removed or changed.

| view | ontologies | pairs |
|---|---:|---:|
| `noOBO-reuse` | 35 → 36 (+1) | 59 → 60 (+1) |

Zenodo: [10.5281/zenodo.25396759](https://doi.org/10.5281/zenodo.25396759) · added ontologies: `release-iri/additions/v2.1.0.csv`

### v2.0.0 — 2026-12-16

A **major version**: the quality gate was corrected, so verdicts and counts are not
comparable with v1.x. v2.0.0 adds no ontology. It re-gates every ontology of
v1.4.0 except those of one excluded GitHub account, in the order the versions
added them (`pipeline/rebuild_release.py`), with the four fixes below.
`release-iri/changes/v2.0.0.csv` lists the 381 ontologies whose verdict, pairs
or completely reused patterns changed, each with the fix that changed it, and, for
the record, 1 restored file whose row did not change.

| | v1.4.0 | v2.0.0 |
|---|---:|---:|
| ontologies in the corpus | 3,779 | 3,764 |
| pass the gate | 693 (18.3%) | 683 (18.1%) |
| GitHub / Paper & Repository / DOS-DP | 634 / 51 / 8 | 640 / 35 / 8 |
| removed by G1 / G2 / G3 / G4 / G5 | 425 / 56 / 378 / 1,664 / 563 | 425 / 206 / 331 / 1,658 / 461 |
| reuse pairs (distinct patterns) | 1,741 (491) | 1,761 (478) |
| ontologies reusing a pattern in full | 59 | 82 |

| view | ontologies | pairs |
|---|---:|---:|
| `github-reuse` | 634 → 640 (+6) | 893 → 944 (+51) |
| `github-complete` | 45 → 72 (+27) | 115 → 218 (+103) |
| `noOBO-reuse` | 51 → 35 (-16) | 90 → 59 (-31) |
| `noOBO-complete` | 6 → 2 (-4) | 16 → 9 (-7) |
| `OBO-reuse` | 8 (unchanged) | 758 (unchanged) |
| `OBO-complete` | 8 (unchanged) | 758 (unchanged) |

**G2(a): an ontology that declares a pattern's ontology IRI is a pattern copy.** Up to v1.4.0 the gate read the IRIs a file declares after removing its
`owl:Ontology` header, so test (a) never fired and `declared_iris` was empty in
every row; it is now filled in 1,707 rows. A file is removed by (a) when the
IRI it declares as `owl:Ontology` is, after normalisation, the ontology IRI of a
*reference pattern*: a file of one of the four pattern libraries (ODPA, with the
ontologies it ships such as DUL and SAN; Manchester; IS-ODP; DOS-DP), a file that
a Paper & Repository ontology attaches as one of its reference patterns
(`pipeline/odpqual/pattern_catalogue.csv`), or one of the ontology's own pattern
files. 156 ontologies change verdict (GitHub 133, Paper & Repository 23; G5→G2 49, KEPT→G2 47, G3→G2 47, G4→G2 13), with
−79 pairs and −8 complete reuses. Another 47 removals keep their verdict and change only their sub-test, from `identical_file`
(20) or `identical_entities` (27) to `declares_pattern_iri`; the change
file does not list them. The tests run in the order (a), (b), (c) and the first
that holds is recorded: 203 removals by (a), 39 of them byte-identical copies of one
of their pattern files; 3 by identical entities; 0 by identical file. The removal
audit re-checks each G2 row by the test the gate recorded in `self_match_reason`,
and names (a) `declares_pattern_iri` (it was `declared_iri`).

What (a) removes, besides copies of patterns: Paper & Repository `SAN`, kept in
v1.4.0, which ODPA lists as a known use of a pattern (a library-listed known use,
not a pattern); the pattern sources in their authors' own repositories that also
reuse other patterns (`notepattern`, `spatiotemporalextent` and three CO-PLM
modules); and 13 ontologies kept in v1.4.0 whose IRI is a reference pattern only
because a Paper & Repository ontology attaches that file (d0 4, IOLite 2, ire 2,
CO-PLM 3, irw, ssn). Five Paper & Repository ontologies named "…Pattern" stay,
because no library and no ontology lists their IRIs: `ldow2irwPattern`,
`semioticsPattern`, `PermutationPattern`, `SystemsLitePattern` and
`listOfPermutationsPattern`.

**Built-in IRIs are not entities.** IRIs of the `xsd:`, `rdf:`, `rdfs:` and
`owl:` vocabularies no longer count as entities in any rule or count, so a shared
datatype such as `xsd:dateTime` is no longer reuse (up to v1.4.0 only
`owl:Thing` and `owl:Nothing` were left out). 38 ontologies change (GitHub 37, Paper & Repository 1;
KEPT→G5 33, KEPT→KEPT 2, G5→G4 2, KEPT→G4 1), −35 pairs.

**Pattern files attached by the ontology IRI they declare.** For each pattern IRI
it searched for, the harvester attached the shortest library file whose text
mentioned the IRI. That was often an example or another pattern: the `agentrole`
files were ODPA's example `ex1.owl`, the `cpannotationschema` files were
`bag.owl`, and `SAN.owl` was attached as `situation`. Every GitHub ontology's pattern files were
re-attached with the file that declares the IRI as its ontology IRI
(`MultiSource/pattern_files.py`), from ODPA commit bab4d82. 166 ontologies
change (KEPT→KEPT 82, G5→KEPT 79, G5→G4 3, KEPT→G4 2), −19 / +165 pairs and +38 complete reuses;
6 more change through the built-ins and the attachment together. 24 attachments have no file any
more, because no library file declares the IRI searched for: `Provider.owl` 22, `time.owl` 2
(the file that holds those entities declares another IRI). None of their
24 hosts was kept in v1.4.0 (G4 17, G1 5, G5 1, G2 1), and none changed verdict.

**One GitHub account excluded.** The 15 ontologies of the first author's own
GitHub account (test and generated ontologies; `MultiSource/excluded_owners.csv`)
left the corpus, with 13 pairs and 6 complete reuses
(G2→gone 6, KEPT→gone 6, G5→gone 2, G4→gone 1). The harvester skips the account from now on.

**Built from committed code, with pinned parser versions.** Every table of
v2.0.0 was rebuilt from the committed code with Python 3.11.18, libexpat 2.9.0,
rdflib 7.6.0 and pyparsing 3.0.9, without html5rdf
(`release-iri/changes/v2.0.0-summary.json` records them), on a machine with the
memory to parse every file: `noOBO/cco` and `OBO/upheno` are gated like every
other file, and their rows are those of v1.4.0 apart from `declared_iris`, now
filled. Whether a file passes G1 depends on the libexpat beneath rdflib:
libexpat 2.11.0 and later accept the name characters of XML 1.0 (Fifth
Edition), and with them `github/nakamura196_portal_pro_NHK` parses and is
removed at G4 instead of G1. The workflows pin these versions and stop on
libexpat 2.11.0 or later or on html5rdf (`pipeline/publish_harvest.py
environment`).

**Also in this version:**

- `path` in `MANIFEST.csv` is relative to the corpus root
  (`<dataset>/<ontology_id>/<file>`), no longer the build machine's absolute
  path, and `verify_reproduction.py compare` now compares it.
- 2 files that were re-serialised as RDF/XML after download carried a local
  path of the converting machine in their resolved IRIs; v2.0.0 holds their
  original Turtle bytes again (`github/Data2Semantics_raw2ld_config`, `noOBO/eventexample`; listed in
  `changes/v2.0.0-restored.csv`, and in `changes/v2.0.0.csv` as `original bytes restored`). The 70 other files changed after download (an
  `@prefix rdfs:` declaration added, or re-serialised as RDF/XML) are marked
  `content_check=modified` in `provenance.csv`.
- `corpus-hashed.zip` was hashed again from every file. Every IRI, as subject,
  predicate or object and as the datatype of a literal, is hashed, except those
  of RDF, RDFS, OWL, XSD and XML and of the annotation vocabularies the gate
  strips (SKOS, DC, DCTERMS, VANN, FOAF, …), so stripping removes the same
  triples from the twin as from the corpus. Two kinds of statement are left out
  and listed per file in `dropped_statements.csv`: the 47,949 statements, in
  3,567 files, that use an IRI of CPANN, the annotation schema of
  ontologydesignpatterns.org, whose IRIs the twin left readable up to v1.4.0; and
  the 183 statements, in 1 file, that RDF does not allow, such as a literal as
  subject. Literal text is kept, and in 2,216 files it mentions
  ontologydesignpatterns.org. Relative IRIs resolve against a fixed base,
  `file:///odp-reuse/corpus/<dataset>/<ontology_id>/<file>`, instead of the
  building machine's path, and blank nodes are labelled in order of first
  appearance, so a file always gives the same N-Triples. The hash is unsalted
  SHA-1: an IRI that is guessed can be matched. The twin holds 9,807 files; the
  394 that do not parse are listed in `hash_failures.csv`, and its `README.md`
  records the versions that built it. 15 files whose licence allows no
  adaptations are in `corpus.zip` unchanged and left out of the twin, which lists
  them in `licence_exclusions.csv`: the 13 under CC BY-ND 3.0, and 2 GitHub files
  (`fair-workflows_openpredict_plex_tbox` 0.1.1 and 0.1.2) whose repository
  licence is CC BY 4.0 but whose own licence statement is CC BY-NC-ND 3.0.
- New tables: `provenance.csv` (the source, retrieval date and licence of every
  corpus file), `evidence/` (owl:imports and full-library matches, recorded as
  evidence; neither changes a verdict) and `changes/v2.0.0.csv`.
  `validate_release.py` checks that `provenance.csv` has one row per
  `MANIFEST.csv` row, that `evidence/` names only released ontologies and pairs,
  that the twin lacks no file except those `licence_exclusions.csv` lists, and
  that this list holds exactly the files whose licence allows no adaptations.
  `THIRD_PARTY.md` in the source repository summarises the licences of the
  third-party files and how to ask for a file's removal.
- The UC2 figure "+0.805 MAP over documentation-only recommendation", quoted in
  the README, the release README and the Zenodo description up to v1.4.0, is
  withdrawn. It came from a random 70/30 split of single ontologies in which most
  test ontologies had a sibling from the same repository in training. UC2 now
  splits by repository (near-duplicate repositories merged), under the protocol
  frozen in `use-cases/odp-recommendation/PROTOCOL.md` before any run on v2.0.0;
  its results on this version are committed there once the release is published.
- `harvest.yml` runs quarterly (1 January, April, July and October; monthly up
  to v1.4.0), with the new attachment rule and the account exclusion.
  `keepalive.yml` keeps the schedule enabled through quarters that publish
  nothing.

Zenodo: [10.5281/zenodo.25288706](https://doi.org/10.5281/zenodo.25288706) · changed ontologies: `release-iri/changes/v2.0.0.csv`

### v1.4.0 — 2026-12-02

**+14 ontologies · +22 ontology–pattern pairs** in the quality-gated views, from the harvest of 2026-12-02 ([workflow run](https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/actions/runs/46741498180)). 74 ontologies were added to the corpus; 14 pass the quality gate and the other 60 are kept with the rule that excluded them.

No ontology, file or verdict of an earlier version was removed or changed.

| view | ontologies | pairs |
|---|---:|---:|
| `github-reuse` | 620 → 634 (+14) | 871 → 893 (+22) |
| `github-complete` | 42 → 45 (+3) | 108 → 115 (+7) |

**Also in this version:**

Corrected two diagnostic columns of 7 rows first released in v1.2.0
(`OBO/uberon` and 6 GitHub ontologies). `n_pattern_errors` counted the
characters of a parser message instead of the pattern files that failed to
parse (240 to 1,000 instead of 1, or 6 for uberon), and `pattern_errors` held
that message one character at a time: a defect of the cache
`build_manifest.py --resume` reads, fixed before v1.3.0. The corrected values
are those of the gate re-run on the archived files
([reproduce run 42498698949](https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/actions/runs/42498698949)).
No verdict, view or file depends on these columns, and none changed.

Zenodo: [10.5281/zenodo.24734140](https://doi.org/10.5281/zenodo.24734140) · added ontologies: `release-iri/additions/v1.4.0.csv`

### v1.3.0 — 2026-11-08

**+178 ontologies · +202 ontology–pattern pairs** in the quality-gated views, from the harvest of 2026-11-08 ([workflow run](https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/actions/runs/42466505380)). 1,732 ontologies were added to the corpus; 178 pass the quality gate and the other 1,554 are kept with the rule that excluded them.

No ontology, file or verdict of an earlier version was removed or changed.

| view | ontologies | pairs |
|---|---:|---:|
| `github-reuse` | 442 → 620 (+178) | 669 → 871 (+202) |
| `github-complete` | 37 → 42 (+5) | 100 → 108 (+8) |

Zenodo: [10.5281/zenodo.24054749](https://doi.org/10.5281/zenodo.24054749) · added ontologies: `release-iri/additions/v1.3.0.csv`

### v1.2.0 — 2026-08-05

The quality-gated release. Zenodo:
[10.5281/zenodo.21808321](https://doi.org/10.5281/zenodo.21808321).

- Every discovered ontology, **1,973**, ships unfiltered, and `MANIFEST.csv`
  records the quality gate's verdict on each (rules G1–G6); **501** pass.
- Six views over that one corpus: `*-reuse` and `*-complete` for the GitHub,
  paper/repository (noOBO) and DOS-DP (OBO) portions.
- The 1,017 zero-byte pattern files of the earlier harvest were refilled before
  gating.
- Rule G2 removes ontologies that are themselves copies of a pattern: the
  previously published complete-reuse set contained 14 such files out of 49.
- An IRI-anonymised twin of the corpus, `corpus-hashed.zip`.

### v1.0.0 — 2025-11-28

First deposit, before the quality gate: the GitHub, paper/repository and
DOS-DP datasets and the gold datasets. Zenodo:
[10.5281/zenodo.17751741](https://doi.org/10.5281/zenodo.17751741). Its counts
are not comparable with later versions.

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
    H["Harvest<br/>GitHub code search"] --> G["Download, repair,<br/>quality gate"] --> N{"New<br/>ontologies?"}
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
