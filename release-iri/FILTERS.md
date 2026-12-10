# Every filter in the pipeline

Complete inventory. Two kinds exist and they must not be confused:

- **Dataset filters** decide what is *in the high-quality dataset*. They are the
  methodological contribution and are reported as findings.
- **Stage filters** are practical limits on one computation. They never remove an
  ontology from the dataset; they only mean "this step could not process it", and
  every exclusion is recorded with a reason.

**There is no size filter on the dataset.** A 1 GB ontology is a legitimate
corpus member. Size constrains only single computations. Verified: 0 ontologies
are excluded for size. Two files were too large to parse on the machine that
built v2.0.0 (DOS-DP `upheno`, Paper & Repository `cco`); they were not gated
again and carry their v1.4.0 rows, with an empty `declared_iris` (cause
`not re-gated` in `release-iri/changes/v2.0.0.csv`).

Every number in this file is dataset v2.0.0's unless it names another version.
`release-iri/history.csv` holds the totals of every version, and
`release-iri/changes/` lists what v2.0.0 changed in the rows of v1.4.0
(`release-iri/changes/README.md` explains each file).

---

## A. Dataset filters — the quality gate

Implemented in `pipeline/odpqual/gate.py`. Applied in order; each ontology is
attributed to the **first** rule it fails, so the counts below partition the
discovered total exactly.

Corpus: **3,764 discovered → 683 kept (18.1%)**.

v2.0.0 gated every file of v1.4.0 again with four fixes (see `CHANGELOG.md`):
(1) the pattern file attached to a GitHub ontology is the library file that
declares the searched pattern IRI as its ontology IRI; (2) the IRIs of the
`xsd:`, `rdf:`, `rdfs:` and `owl:` vocabularies are not entities; (3) G2(a) is
applied as documented; (4) the 15 files of the first author's own GitHub
account are excluded. No other rule changed.

| # | Filter | Test | Threshold | Dropped | Why it exists |
|---|---|---|---|---:|---|
| **G1** | Parseable | the ontology file parses as RDF under any format | — | **425** (11.3%) | an unparseable file cannot be analysed at all |
| **G2** | Not a pattern copy | (a) its `owl:Ontology` IRI is not the ontology IRI of a reference pattern (exact after normalisation; see "G2(a): the reference patterns" below); (b) not byte-identical to one of its pattern files; (c) entity set ≠ the entity set of one of its pattern files | — | **206** (5.5%) | **the decisive rule** — a 100%-exact-IRI criterion is tautological on a file that *is* the pattern |
| **G3** | Not a duplicate | among identical SHA-256 content hashes keep the lexicographically first id; from v1.3.0 on, a copy of an already published file is a duplicate of the published one | — | **331** (8.8%) | forks and mirrors inflate every count and leak across train/test splits |
| **G4** | Substantive | entities contributed beyond its patterns ≥ threshold | **≥ 1** (`--min-own-entities`, the released value) | **1,658** (44.0%) | an ontology that adds nothing to its patterns is an aggregation of them, not a reusing ontology; all 1,658 contribute exactly zero |
| **G5** | Has ground truth | ≥1 pattern with non-empty entity intersection | ≥1 entity | **461** (12.2%) | no overlap means no reuse signal and nothing to score against |
| **G6** | Complete reuse | ≥1 pattern reused in full, evaluated **after** G1–G5 | 100% coverage | — (view membership, not a drop) | the original criterion, now unsatisfiable by a pattern copy |

Per portion — GitHub 3,678 → 640 kept · Paper & Repository (`noOBO`) 78 → 35 ·
DOS-DP (`OBO`) 8 → 8. Complete reuse (G6): 72 · 2 · 8 = **82** ontologies.
Source: `release-iri/gate_summary.csv`.

### Sub-reasons

All recomputed from `MANIFEST.csv` `drop_reason`.

**G1** — exact exception types: `ParserError` 234, `SAXParseException` 74,
`NoOntologyFile` 53, `BadSyntax` 48, `TypeError` 12, `ValueError` 4 (GitHub 424,
Paper & Repository 1). The verbatim parser message is in `error_detail` for 372
of the 425; the remaining 53 are `NoOntologyFile`, which has no message.

**G2** — `declares_pattern_iri` 203, `identical_entities` 3, `identical_file` 0;
GitHub 183, Paper & Repository 23, DOS-DP 0. The three tests run in the order
(a), (b), (c) and the first that holds is recorded: `declares_pattern_iri(<pattern>)`,
`identical_file`, `identical_entities(<pattern>)`. Test (a) compares the IRI the
file declares as `owl:Ontology` with the ontology IRI of every reference pattern
(next section). The comparison is exact after normalisation (scheme, a leading
`www.`, host case and a trailing `#` or `/` ignored). Up to v1.4.0 the declared
IRIs were read after the `owl:Ontology` header had been stripped, so (a) never
fired and `declared_iris` was empty in every row. Note the strict test is the
`owl:Ontology` declaration, not any `rdf:about`, and an IRI, not a namespace.
Testing "any rdf:about in a pattern namespace" over-counts, because it also flags
ontologies that legitimately *reference* pattern classes — which is the reuse
being studied — and a library's namespace also holds ontologies that are not
patterns (Framester on ontologydesignpatterns.org).

The order hides overlap, so here it is: 39 of the 203 `declares_pattern_iri`
rows (all GitHub) are also byte-identical to one of their pattern files, so (b)
holds for them too. Byte identity is the more specific test: a byte-identical
copy declares the same ontology IRI as its pattern. Of the rows G2 removed in
both v1.4.0 and v2.0.0, 47 now record another test: 27 `identical_entities` and
20 `identical_file` became `declares_pattern_iri`; 3 `identical_entities` rows
are unchanged, and the other 6 v1.4.0 G2 rows belong to the excluded owner.
`changes/v2.0.0.csv` lists changed verdicts only, so it does not list these 47.
The audit (`pipeline/audit_filters.py`) re-checks a G2 row with the test its
`self_match_reason` records, and falls back to (a), (b), (c) only for a row
that records none.

**G3** — all 331 in the GitHub portion. `duplicate_of` names the retained file.

**G4** — all **1,658** dropped have **exactly zero** own entities, all in the
GitHub portion; there is no 1–9 tail among the removals, because the released
threshold is 1. The cut therefore sits on a genuine discontinuity in the
distribution — "contributes nothing at all" against "contributes something" —
rather than at an arbitrary point on a continuum. For contrast, the smallest
*kept* ontology contributes 1 own entity and the median kept contributes 49, and
97 of the 683 kept sit in the 1–9 band, so the superseded threshold of 10 would
have discarded 97 reusers. §D2 prices every alternative.

**G5** — all **461** are `no_pattern_overlap`: 442 GitHub, 19 Paper &
Repository. The v1.2.0 breakdown of this rule's causes (wholly disjoint from the
pattern, renamed remodellings, a pattern with no entity to compare) has not been
recomputed for v2.0.0; `pipeline/out/g5/g5_causes.csv` is v1.2.0's.

### G2(a): the reference patterns

A **reference pattern** is a file of the four pattern libraries (the ODP portal's
`odpa/patterns-repository`, the Manchester ODP catalogue, IS-ODP and DOS-DP), or
a file that a Paper & Repository entry or the ontology's own attachment pairs as
a pattern. G2(a) removes a file whose ontology IRI is the ontology IRI of a
reference pattern. The IRIs are listed in `pipeline/odpqual/pattern_catalogue.csv`:
197 IRIs, of which ODPA 148, Manchester 17 and IS-ODP 13, and 19 that only pattern
files attached to Paper & Repository entries declare (source `attached`); DOS-DP
files declare only `urn:` IRIs. `pipeline/odpqual/pattern_catalogue_sources.csv`
records the library versions (ODPA commit `bab4d82`, IS-ODP commit `a5b2021`,
and a content hash of the unversioned Manchester and DOS-DP copies). A host's
own attached pattern files add the IRIs they declare.

Per source, of the 203 `declares_pattern_iri` removals: **167** declare the IRI
of an ODPA pattern (GitHub 149, Paper & Repository 18) and **36** an IRI that is
in the catalogue only because a Paper & Repository entry attaches the file
(GitHub 31; Paper & Repository 5: `IOLite`, `irw`, `speciesfactsheetsPattern`,
`ssn`, `TheMusicNoteOntology`). None declares a Manchester or IS-ODP IRI. A
scope limited to the libraries would keep the 36.

What this scope removes, and what it does not:

- **Library source ontologies.** Besides patterns, G2(a) removes copies of the
  ontologies the libraries ship: DUL 11, SAN 3, ontopic 2. So G2 removes copies
  of library files (patterns, their examples and the source ontologies the
  libraries list), not only "files that are a pattern".
- **SAN** is not a pattern: ODPA lists `SAN.owl` as a known use of, and the
  source of, the Actuation-Actuator-Effect pattern, whose building block is
  `AAE.owl`. The Paper & Repository entry `SAN`, kept in v1.4.0, is
  `declares_pattern_iri(SAN)` in v2.0.0: a library-listed known use.
- **Five Paper & Repository "…Pattern" hosts stay** because their ontology IRIs
  are in no library: `ldow2irwPattern`, `semioticsPattern`, `PermutationPattern`,
  `SystemsLitePattern`, `listOfPermutationsPattern`.
- **Patterns that reuse patterns.** A pattern is never a host, so
  pattern-to-pattern reuse is out of scope by construction. Five rows kept in
  v1.4.0 for real reuse of other patterns are pattern files of this kind and are
  removed: `polifonia-project_music-representation-ontology_notepattern` and
  `krisnadhi_krisnadhi.github.io_spatiotemporalextent` (ODPA IRIs), and
  `FSCHOEN_CO-PLM_ProductPartInformationEntity`, `…InformationObject` and
  `…InformationRealization` (IRIs that the Paper & Repository entry
  `ProductPart` attaches).
- **Example and template IRIs stay in the catalogue.** Each identifies one
  specific library file: `http://example.org/SoftwareRequirements` and
  `http://example.org/mmd/matlprop/mp-prop` (ODPA patterns), eight
  `http://www.ontologydesignpatterns.org/cp/examples/...` files,
  `http://ontologydesignpatterns.org/template` (the Template Instance pattern)
  and `http://dase.cs.wright.edu/ontologies/ComputationalEnvironment`. An exact
  match is evidence of copying; three v2.0.0 rows match one
  (`achiminator_TestOnto_mpprobtest6`, Paper & Repository `eventexample`,
  `Vocamp_ComputationalActivity_ComputationalEnvironment`), all G5 in v1.4.0. A
  test fails if a generic placeholder (a bare `example.org` or `example.com`,
  Protégé's `untitled-ontology-N`) ever enters the catalogue.
- **The harvest and the gate read different library versions.** The quarterly
  harvest attaches pattern files from the head of `odpa/patterns-repository`;
  the gate's catalogue stays pinned to the versions above. A host that declares
  the IRI of a pattern published later is still caught through its own attached
  file.

Other v2.0.0 corrections that touch G2 and the attachments:

- **Attachments without a file.** Fix 1 removed 24 attachments because no
  library file declares the searched IRI as its ontology IRI: `Provider` 22 (19
  OAEI jc3iedm–mio alignments, 3 Orange `noria` files) and `time` 2
  (`https://w3id.org/smartenvironment/patterns/time.owl`). In each case the
  searched IRI is the namespace or `xml:base` of the file that defines the
  pattern's entities, which declares another ontology IRI. None of the 24 hosts
  is kept in either version: G4 17 (all with zero own entities), G1 5, G5 1,
  G2 1. They are listed in `changes/v2.0.0-reattachment.csv` (`removed`).
- **v1.4.0 attached wrong files** under pattern names, for example `SAN.owl` 142
  times (130 as `situation`, 12 as `ObjectWithStates`); v2.0.0 attaches none of
  them. Two rows show the effect: `SofiBar_CulturalHeritageHistoricalContext_DUL4_2`,
  kept with a complete reuse in v1.4.0, is `declares_pattern_iri(DUL)`, and
  `delfimpandiani_ARTstract-KG_situannotate` is kept with the pattern files of
  `situation`, `cpannotationschema` and `description` instead of `SAN.owl`,
  `bag.owl` and `persons.owl`.
- **One label, two IRIs.** When a host's two searched IRIs share a label and
  resolve to different files, the harvester keeps both: the second is saved as
  `<label>-<first 8 hex digits of the SHA-256 of the normalised IRI><suffix>`.
  No v2.0.0 host has such a pair (the one label searched under two IRIs,
  `sensing`, resolves to one file).
- **IS-ODP namespace.** `PATTERN_LIBRARY_NAMESPACES` names IS-ODP as
  `http://www.hsu-ifa.de/ontologies/` (up to v1.4.0 wrongly `hsu-hh.de/aut/`).
  The gate uses it for evidence columns only, so no verdict changed.

### Two normalisations applied before any filter

These change *what an entity is*, so they affect every rule and every count:

1. **Annotation stripping** — SKOS, DC, DCTERMS, DCAM, CPANN, VANN, FOAF, CC, PAV,
   PROV, schema.org, VoID triples, all literal-valued triples, and `owl:Ontology`
   header triples are removed from **both** the ontology and the pattern.
   PatternMiner stripped them on the pattern side only, which biased every
   host-vs-pattern comparison. Disable with `--keep-annotations`. The declared
   ontology IRIs that G2(a) tests are read before this step.
2. **WIDE entity sets** — declared classes and properties, plus IRIs occurring only
   in a class/property/individual position (subClassOf objects, restriction
   fillers, domain/range, equivalence, intersection/union members, named
   individuals). Built-ins are not entities: from v2.0.0 every IRI of the `xsd:`,
   `rdf:`, `rdfs:` and `owl:` vocabularies is removed, in the WIDE and the NARROW
   set alike, so a shared datatype such as `xsd:dateTime` is not reuse and no
   rule (G2(c), G4, G5, complete reuse) or `n_*` count sees one. Up to v1.4.0
   only `owl:Thing`/`owl:Nothing` were removed. Otherwise byte-compatible with
   PatternMiner's `_collect_entities` under `ODP_WIDE_ENTITIES=1`.

Relative IRIs resolve against a fixed, machine-independent base:
`file:///odp-reuse/corpus/<dataset>/<ontology_id>/[patterns/]<file>` for a corpus
file and `file:///odp-reuse/libraries/<library>/<path>` for a library file. Up to
v1.4.0 they resolved against the file's absolute path on the machine that ran the
gate.

---

## B. Stage filters — practical limits, never dataset exclusions

### Use case 1, extraction (`use-cases/odp-extraction/tools/run_uc1.py`)

| Filter | Default | Why | Recorded as |
|---|---|---|---|
| `--max-entities` | **5000** | the walk embedders build walks per entity, so runtime and peak memory scale linearly; `upheno` has 193,638 entities. 5,000 admits every GitHub and Paper & Repository ontology and excludes only DOS-DP-scale ones. | `too_many_entities: N>5000` |
| memory | — | an embedder exhausts the machine's memory | `out_of_memory` |
| parse | — | with the **verbatim exception message** | `parse_error: ...` |
| file | — | no ontology file in the folder | `no_ontology_file` |
| entities | — | no entity to cluster | `no_entities` |

Each is recorded in the ontology's output file under `onto/<dataset>/`. The
published methods run by `tools/run_method_eval.py` record what they skip in
`methods_skipped.csv` (for example `asprino_too_many_entities`). **The ontology
remains in the dataset.**

### Statistics (`run_rq_stats.py`)

`--population gated` (default) reports the gate-passing ontologies, the paper's
population: the `MANIFEST.csv` rows with an empty `drop_reason`.
`--population all` reports every ontology that parses, gate-passing or not, with
`gate_passed` and `drop_reason` on every row. Reporting the real data matters:
that 1,658 of the 3,764 discovered ontologies contribute no entity of their own
is a finding about ODP reuse in the wild, and it vanishes if the stubs are
filtered before the statistics are computed. `--max-mb` skips files above a size
and records them as `size_limit`.

### Publication (`build_release.py`)

**No filter.** The corpus is published whole under `corpus/` (`corpus.zip`),
gate-passing or not, so a reader can check whether an exclusion was justified and
re-gate with different thresholds. The gate ships as metadata in `MANIFEST.csv`,
and the six views are filters *over* the published corpus rather than separate
copies.

The IRI-hashed twin (`corpus-hashed.zip`) leaves out the 13 files licensed under
CC-BY-ND-3.0, which forbids adaptations; it lists them in its
`licence_exclusions.csv`. `corpus.zip` holds them. See `THIRD_PARTY.md`.

---

## B2. A harvesting defect that masqueraded as a quality filter — and its repair (v1.2.0)

This section is the history of v1.2.0 and keeps v1.2.0's numbers. From v2.0.0 on
every pattern file of a GitHub ontology is the library file that declares the
searched pattern IRI as its ontology IRI; v2.0.0 replaced 2,049 GitHub pattern
files, renamed 6 and removed 24 (`changes/v2.0.0-reattachment.csv`).

**1,017 of 4,410 pattern files (23.1%) were ZERO BYTES.** 608 GitHub ontologies
had *every* one of their pattern files empty; 230 of those were counted as G5
("no ground truth") drops.

This is not a property of the ontologies — it is a defect in
`build_github_dataset.py`, which created the pattern file before the fetch and
did not delete it when the fetch returned nothing. Those ontologies may well
reuse the pattern; we simply failed to download the pattern to compare against.

Why it matters: reuse is established by intersecting the ontology's entity set
with the pattern's. A zero-byte pattern has an empty entity set, so the
intersection is necessarily empty, so G5 fires. **G5 behaved exactly as
specified. What it recorded was a fact about our network, not about the
ontology.**

### The repair

`repair_patterns.py` refills each empty file from whichever of the four pattern
libraries already on disk supplies a file with the same stem. It never touches a
non-empty file and it refuses to guess: where a stem resolves to several library
files with *differing* content, three ordered rules disambiguate and the choice
is logged with its alternatives.

**All 1,017 were refilled; 0 remain.** Rules used:

| Rule | n | |
|---|---:|---|
| `R0_single_candidate` | 639 | one distinct content among the candidates — no choice to make |
| `R3_largest_file` | 308 | several distinct versions; take the largest |
| `R1_library_precedence` | 64 | resolved by library order |
| `R2_own_directory` | 6 | a copy sits in the pattern's own directory |
| refused for want of a library match | **0** | |

R3 carries most of the ambiguous cases because of one recurring file:
`DUL.owl` appears in 26 places across the libraries in 3 distinct versions.

### Effect on the gate (v1.2.0)

Same 1,973 ontologies, same six rules; only the pattern files differ. The two
columns use a G4 threshold of 10, the value of the draft that preceded v1.2.0.

| Verdict | Before | After | Δ |
|---|---:|---:|---:|
| G1 unparseable | 269 | 269 | ±0 |
| G2 pattern copy | 13 | 36 | **+23** |
| G3 duplicate | 209 | 203 | −6 |
| G4 not substantive | 735 | 729 | −6 |
| G5 no ground truth | 459 | 307 | **−152** |
| complete reuse, GitHub | 5 | 33 | +28 |

Transitions: G5→kept 141, G4→G2 15, G5→G4 9, G3→G2 6, G5→G2 2.

The second effect is the less welcome one. With an empty pattern file you cannot
show that an ontology has the *same entity set* as its pattern, so 23 verbatim
pattern copies were being classified as stubs or duplicates instead. **The defect
had been concealing exactly the cases that motivate G2.**

### A provenance defect, declared and then repaired

The repair ran in two passes and the second overwrote the first pass's log, so
the second pass's own log recorded only 378 of the 1,017 files. The missing 639
were recovered from file mtimes — the base tree carries `2026-07-29 10:xx/11:xx`,
pass 1 `2026-07-30 13:xx`, pass 2 `2026-07-30 15:xx`, and 3,393 + 639 + 378 =
4,410 — and each recovered row was re-derived through the same library index and
`disambiguate()`, then **verified byte-identical to the library source it
names**. All 639 verified; none is a guess.

The citable record of all **1,017** is
`pipeline/out/repair/pattern_repair_log_complete.csv`.

A re-run must write to a fresh directory, or append. Overwriting a provenance log
is the same class of error as the defect it was documenting.

### What the repair still cannot fix

- **A pattern that was never fetched at all**, leaving no file, empty or
  otherwise, is invisible to this procedure and would show up as a G5 removal.
  The G5 removals are therefore an **upper bound** on genuine non-reuse (461 in
  v2.0.0).
- **Label mode cannot rescue an unfetched pattern either.** Matching by label
  needs the pattern's classes; an empty file has none.
- Any prior result computed over the affected ontologies is suspect: PatternMiner
  evaluated 184 of them and reported ground truth for some, which cannot have
  come from the empty file.

---

## C. Manifest completeness

`error_detail` carries the verbatim parser message for **372 of the 425 G1
drops**; the remaining 53 are `NoOntologyFile`, for which there is no message to
record. `duplicate_of` is populated for all 331 G3 drops and `self_match_reason`
for all 206 G2 drops. `declared_iris` holds up to five of the ontology IRIs a
file declares, `;`-separated, relative IRIs resolved against the fixed base: it
is filled in 1,705 rows and empty where a file declares none, where it does not
parse, and in the two rows carried from v1.4.0. `path` is relative to the
corpus (`<dataset>/<ontology_id>/<file>`), and the reproduction check compares
it.

---

## D. Tuning the gate

| Knob | Effect |
|---|---|
| `--min-own-entities N` | G4 threshold. Released value 1: 1,658 drop, all with zero own entities. Raising it to 10 would also drop 97 kept ontologies (kept(10) = 586). See §D2: the corpus is sensitive to this knob, the findings are not. |
| `--keep-annotations` | reproduces the old asymmetric behaviour |
| `--max-mb N` | skips ontology files above N MB (0, the default, means no limit); the reproduction check (`reproduce.yml`) uses it for the giant DOS-DP files and lists the rows it skipped instead of comparing them |
| `--datasets` | restrict which portions are gated |

Any change to these changes the population, so record which `MANIFEST.csv` a
result came from.

---

## D2. The G4 threshold, priced

**No threshold can be read off the data.** The released value, 1, separates
"contributes nothing" from "contributes something"; any other value is a choice.
Among the ontologies that survive G1–G3, the distribution of own-entity counts is
a spike at zero (1,658 ontologies) followed by a plateau of 8 to 35 ontologies at
every value from 1 to 20.

What can be done is to measure the cost. Because the rules are applied in order,
moving the G4 threshold only moves ontologies between G4 and {G5, kept}, so the
curve is computable from `MANIFEST.csv` without re-running the gate:

```
kept(T) = survives G1–G3  AND  n_own_entities >= T  AND  n_gt_patterns >= 1
```

`pipeline/g4_sensitivity.py` checks that `kept(1)` reproduces the release's kept
count (`gate_summary.csv`, 683) before reporting anything. Pair columns come from
the release views, which hold the ontologies kept at T = 1, so they are empty
for T = 0.

| T | kept | vs 1 | pairs | GitHub mean patt./onto | GitHub complete | GitHub distinct patterns |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 696 | +13 | — | — | 11.0% | — |
| **1** | **683** | — | **1,761** | **1.48** | **11.2%** | **48** |
| 2 | 678 | −5 | 1,756 | 1.48 | 11.3% | 48 |
| 5 | 652 | −31 | 1,726 | 1.49 | 11.1% | 48 |
| 10 | 586 | −97 | 1,646 | 1.53 | 11.3% | 47 |
| 15 | 527 | −156 | 1,554 | 1.52 | 12.0% | 45 |
| 20 | 478 | −205 | 1,487 | 1.55 | 12.8% | 45 |
| 50 | 340 | −343 | 1,224 | 1.41 | 12.7% | 35 |
| 100 | 227 | −456 | 1,064 | 1.42 | 12.6% | 30 |

**The corpus is sensitive to the threshold; the findings are not.** Across
T = 1…20 the corpus ranges from 683 to 478 ontologies, while the GitHub mean
number of patterns per ontology stays between 1.48 and 1.55, the GitHub share
with a complete reuse between 10.9% and 12.8%, and the number of distinct
patterns GitHub ontologies reuse between 45 and 48.

### Why the threshold is 1

A threshold of 10 would drop **97** kept ontologies — not the 217 that survive
G1–G3 with 1–9 own entities, because 120 of those share no entity with any
pattern and G5 drops them regardless. Of the 97:

- **89 contribute at least half of their own file** — small ontologies, not artefacts
- 7 contribute 25–50%
- **1 contributes under 25%** (`ldow2irwPattern`: 1 own entity of 6)

The full list, sorted by own share, is `pipeline/out/g4_band_1_to_9.csv`, and
the curve `pipeline/out/g4_threshold_sensitivity.csv`.

### The rule is expressed in the wrong units

An absolute count conflates a genuinely small ontology with a copy of a pattern
library that adds one class. In v1.2.0 two copies of DUL with one class added
(`hobbit-project_sml-benchmark-v2_DUL.owl`, `Javierbj02_INSIGHT-UCLM_DUL.owl`;
1 own entity of 188) passed G4; in v2.0.0 G2(a) removes both as
`declares_pattern_iri(DUL)`, because they declare DUL's ontology IRI. A copy
that renames its ontology IRI would still pass. Median own share is **91%** for
the 683 kept and **80%** for the 97 in the 1–9 band.

**A future release could express G4 as a share.** The manifest already carries
`n_own_entities` and `n_entities_wide`, so the alternative can be evaluated
without re-harvesting anything.

```bash
python pipeline/g4_sensitivity.py --manifest release-iri/MANIFEST.csv --out pipeline/out
```
