# RQ1-RQ3 caveats (pipeline/odpstats)

Caveats of the RQ measures that a reader of the numbers needs. Each one says
what the code does about it, so that no caveat can change a result silently.

## 1. The `<script xmlns=""/>` artefact in 68 P&R files

68 files of the noOBO (P&R) dataset, 24 host files and 44 pattern files,
contain two empty `<script xmlns=""/>` elements each, left by saving the
files from a web page. The files are third-party and are redistributed as
published; they are not edited. The list is below (paths relative to the
corpus root, as in `corpus.zip`); it is the same in v1.4.0 and in the v2.0.0
candidate corpus.

What the artefact does, and what the code does about it:

- **RQ1, RQ2 (rdflib).** rdflib reads each element as `_:b rdf:type <.../script>`,
  the name `script` resolved against the file's base: its `xml:base` where it
  declares one (`http://www.ontologydesignpatterns.org/cp/owl/script` in
  `noOBO/pwo/patterns/sequence.owl`), else the fixed corpus base of
  `odpqual.entities.base_iri`. That is a type assertion on a blank node. It
  declares no entity and names no reused entity, so entity sets, reuse,
  coverage and reuse forms are unchanged. Checked on a synthetic copy with and
  without the elements (`collect_entities(..., wide=True)` gives the same set)
  and on `noOBO/id3/id3.owl`, `noOBO/pwo/patterns/sequence.owl` and
  `noOBO/SystemsLitePattern/SystemsLitePattern.owl` (no entity is a `script` IRI).
- **RQ3 (OWL API, owlapi-metrics 1.1.0).** The OWL API reads each element as
  `ClassAssertion(<script> _:b)` with the relative IRI `script`. Left in, the
  two axioms raise `UseOfNonAbsoluteIRI` and `UseOfUndeclaredClass` in every
  profile and `UseOfAnonymousIndividual` in OWL 2 EL and QL, so ignoring the
  undeclared-entity violations alone would still flip EL and QL membership.
  The tool therefore removes every axiom whose signature has a relative IRI
  before it computes constructs, DL languages and the primary profile columns
  (`owl2_*_ignoring_decl_iri`), and counts them (`n_relative_iri_axioms`).
  The strict columns (`owl2_*`) and the v1.4.0-preview columns
  (`owl2_*_ignoring_undeclared`) are measured on the file as loaded and are
  kept in the CSVs. `rq3_profiles.csv` reports per side how many measured
  files had such axioms (`n_with_relative_iri_axioms`), and `rq3_hosts.csv`
  gives the count per host (`host_n_relative_iri_axioms`), so the files of the
  list below that a run measured can be read off its outputs. Test:
  `MetricsTest.theScriptArtefactChangesNoConstructAndNoPrimaryProfile`.
  Checked on the 68 real files of the v2.0.0 candidate corpus, each measured
  as released and as a copy with the two elements removed (owlapi-metrics
  1.1.0, 10 Dec. 2026): constructs, trimmed constructs, DL name, DL languages
  and the four primary profile columns are identical in all 68 files, and
  `n_relative_iri_axioms` is 2 as released and 0 without the elements. The
  columns measured on the file as loaded do change: strict OWL 2 DL
  membership in 40 of the 68 files, `owl2_dl_ignoring_undeclared` in 60, and
  `n_logical_axioms` (a count of the file as loaded) by the two axioms.

Host files (24):

```
noOBO/BornDigitalArchivesPattern/BornDigitalArchivesPattern.owl
noOBO/calibration/calibration.owl
noOBO/catchrecordPattern/catchrecordPattern.owl
noOBO/collectionentityPattern/collectionentityPattern.owl
noOBO/conference-ontology-alignments/conference-ontology-alignments.owl
noOBO/CulturalGemsOntology/CulturalGemsOntology.owl
noOBO/ei2a/ei2a.owl
noOBO/id3/id3.owl
noOBO/IOLite/IOLite.owl
noOBO/irw/irw.owl
noOBO/ldow2irwPattern/ldow2irwPattern.owl
noOBO/linnaeantaxonomyPattern/linnaeantaxonomyPattern.owl
noOBO/LMM_L2/LMM_L2.owl
noOBO/naryparticipation/naryparticipation.owl
noOBO/object/object.owl
noOBO/Onto4drone/Onto4drone.owl
noOBO/ontopicPattern/ontopicPattern.owl
noOBO/pgxo/pgxo.owl
noOBO/semioticsPattern/semioticsPattern.owl
noOBO/SmartEnv/SmartEnv.owl
noOBO/speciesfactsheetsPattern/speciesfactsheetsPattern.owl
noOBO/SystemsLitePattern/SystemsLitePattern.owl
noOBO/urwriters/urwriters.owl
noOBO/verification/verification.owl
```

Pattern files (44):

```
noOBO/agentrolePattern/patterns/naryclassification.owl
noOBO/arco/patterns/classification.owl
noOBO/arco/patterns/collectionentity.owl
noOBO/arco/patterns/componency.owl
noOBO/arco/patterns/partof.owl
noOBO/arco/patterns/situation.owl
noOBO/catchrecordPattern/patterns/speciesfactsheetsPattern.owl
noOBO/catchrecordPattern/patterns/waterareasfactsheets.owl
noOBO/CEONactor/patterns/cpannotationschema.owl
noOBO/CEONcvn/patterns/cpannotationschema.owl
noOBO/CEONmaterial/patterns/cpannotationschema.owl
noOBO/CEONplan/patterns/cpannotationschema.owl
noOBO/CEONprocess/patterns/cpannotationschema.owl
noOBO/CEONproduct/patterns/cpannotationschema.owl
noOBO/CEONvalue/patterns/cpannotationschema.owl
noOBO/ComponencyPattern/patterns/cpannotationschema.owl
noOBO/conference-ontology-alignments/patterns/d0.owl
noOBO/CurseOfKnowledge/patterns/participation.owl
noOBO/eventexample/patterns/cpannotationschema.owl
noOBO/HighLevelMapOntology/patterns/nary-relation.owl
noOBO/irw/patterns/ire.owl
noOBO/ldow2irwPattern/patterns/irw.owl
noOBO/LMM_L2/patterns/IOLite.owl
noOBO/naryparticipation/patterns/participation.owl
noOBO/object/patterns/geometry.owl
noOBO/ontopicPattern/patterns/IOLite.owl
noOBO/PermutationPattern/patterns/cpannotationschema.owl
noOBO/ProductPart/patterns/IOLite.owl
noOBO/pwo/patterns/basicplan.owl
noOBO/pwo/patterns/controlflow.owl
noOBO/pwo/patterns/participation.owl
noOBO/pwo/patterns/sequence.owl
noOBO/pwo/patterns/timeindexedsituation.owl
noOBO/pwo/patterns/timeinterval.owl
noOBO/SmartEnv/patterns/event.owl
noOBO/SmartEnv/patterns/geometry.owl
noOBO/SmartEnv/patterns/network.owl
noOBO/SmartEnv/patterns/object.owl
noOBO/SmartEnv/patterns/place.owl
noOBO/SmartEnv/patterns/sensing.owl
noOBO/SmartEnv/patterns/situation.owl
noOBO/SmartEnv/patterns/time.owl
noOBO/speciesfactsheetsPattern/patterns/place.owl
noOBO/SystemsLitePattern/patterns/Roles.owl
```

## 2. Imports are never loaded

Each file is measured as distributed: `owl:imports` are neither followed nor
mapped to local copies, by rdflib or by the OWL API. A host's constructs, DL
languages and profiles are those of its own axioms; what an imported pattern
contributes is counted on the pattern side of RQ3, never inside the host.

## 3. Files the OWL API cannot measure

A file is measured once per content hash. A failure is a row with its real
status: `oom`, `timeout`, `crashed` (with the file size, the heap and the
timeout it ran under) or `error`; `skipped_size` only marks a file that was
never attempted because it is larger than a declared `--owlapi-max-mb`.
`rq3_comparison.csv` says how many hosts were compared (`hosts_measured`,
"k of n"); a host is compared only when it and every pattern it reuses were
measured. A host the rdflib analysis could not read (a row of `skipped.csv`,
e.g. a DOS-DP giant left out under `--max-mb`) is still one of the n: it has
its row in `rq3_hosts.csv` with `comparison=not_analysed` and the reason in
`host_error`, and `rq3_comparison.csv` counts it in `n_hosts_not_analysed`. With `--owlapi-retry-without-annotations`, a file that failed is
measured once more without its annotation axioms; that row says
`annotations_loaded=false` and keeps the first status (`host_attempts`, e.g.
`oom|ok`). Constructs, DL languages and the logical-axiom count do not
depend on annotation axioms (test
`MetricsTest.annotationAxiomsCanBeLeftOutAndTheRowSaysSo`); profile membership
can, because a violation raised by an annotation axiom (an undeclared
annotation property, say) leaves with it. Retried rows are flagged for that
reason and can be reported apart.

## 4. Merged runs

`--rows-from` merges runs analysed separately (e.g. GitHub and P&R in one run,
each DOS-DP host in a run of its own). `summary.json` keeps each source run's
settings (`meta.sources`, `meta.owlapi.sources`). A merge refuses an ontology
found in two sources and sources analysed on different manifests or
populations.
