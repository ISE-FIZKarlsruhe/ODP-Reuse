# owlapi-metrics

Measures ontology files with the OWL API (5.5.1) for RQ3. It replaces the v1.x
rdflib labeller `dl_label()`. `pipeline/run_rq_stats.py --owlapi-jar ...` runs it
on every host file and every pattern file of a reused pair, then compares their
construct sets (`pipeline/odpstats/owlapi.py`).

## Build

Requires Java 11+ and Maven 3.6+. The dependencies come from Maven Central.

    mvn -B -f pipeline/owlapi-metrics/pom.xml package

This writes `pipeline/owlapi-metrics/target/owlapi-metrics-1.1.0-all.jar`, a
self-contained jar, and runs the tests: `MetricsTest` covers the measurements
and the offline loading, `MainTest` the batch protocol. To build under a short
path, which avoids the 260-character limit on Windows, use
`-Dowlapi.metrics.build.dir=C:/tmp/owlapi-target`.

## Run

    java -Xmx3g -jar owlapi-metrics-1.1.0-all.jar --list files.txt --out metrics.tsv \
         [--base CORPUS] [--timeout-s 300] [--max-mb 0] [--no-annotations]

`files.txt` holds one path per line. With `--base`, relative paths are
resolved against that directory but recorded as given. `run_rq_stats` passes
the corpus root and paths such as `github/<id>/patterns/DUL.owl`, so the
published TSV holds no local paths; error messages name files the same way
(the corpus location is removed from them). Each file is loaded on its own and
unstripped. `--no-annotations` leaves annotation axioms out at load time (the
retry of a file that ran out of memory or time; the row says so). A row is appended to `metrics.tsv` and flushed as soon as the
file is done, and a header is written only when the TSV is new. The exit
codes are:

| exit | meaning |
|---|---|
| 0 | every file has a row |
| 1 | usage error |
| 3 | a file exceeded `--timeout-s`: its row (`status=timeout`) is written and the batch stops, because the worker thread cannot be killed safely |
| 4 | out of memory (`-Xmx`): its row (`status=oom`) is written and the batch stops |

The Python driver (`odpstats.owlapi.run_owlapi`) restarts the tool on the
files that still have no row. If the JVM dies without writing a row, the
driver records `status=crashed` for the file it was measuring, with the
file's size and the heap and timeout of the run. A file larger than a
declared `--max-mb` is recorded as `skipped_size` without being attempted
(the row says under which limit); no other status means "not attempted".
The driver also gives files with the same content hash one measurement
between them. `odpstats.owlapi.measure_files` adds the DOS-DP mode (each host
file in a JVM of its own, smallest first) and the retry without annotation
axioms; a retried file keeps its first row, so the TSV can hold two rows for
one path, the later one winning.

## Columns

The definitions are also in the Javadoc of `Metrics.java`.

| column | definition |
|---|---|
| path, status, error | the input path; ok / error / timeout / oom / skipped_size (crashed comes from the driver); the failure message, flattened, with files named relative to `--base` |
| format, load_ms, size_bytes | the document format the OWL API recognised; the load time; the file size |
| dl_name | `DLExpressivityChecker.getDescriptionLogicName()` verbatim. In 5.5.1 this concatenates construct tokens rather than naming a logic |
| dl_languages | `expressibleInLanguages()`: the minimal named DLs (several may be minimal) |
| constructs | the checker's constructs before it trims subsumed ones. F stays visible next to N or Q, H and + next to R, and LIMITED_EXISTENTIAL next to FULL_EXISTENTIAL. **This is the set RQ3 compares** |
| constructs_trimmed | `getConstructs()`, the trimmed set the DL name is built from |
| owl2_el, owl2_ql, owl2_rl, owl2_dl | OWL 2 profile membership of the file alone, with imports not loaded |
| owl2_*_ignoring_undeclared | the same, ignoring UseOfUndeclared* violations. A file that uses entities declared only in an import it does not load fails OWL 2 DL for that reason alone (the v1.4.0-preview column) |
| owl2_*_ignoring_decl_iri | **the reported (primary) membership**: ignoring UseOfUndeclared*, UseOfNonAbsoluteIRI, and every violation raised by an axiom that names a relative IRI. Those axioms are removed from the ontology before constructs, DL name and languages are taken |
| n_relative_iri_axioms | axioms whose signature has a relative IRI, removed as above. In the corpus they come from the `<script xmlns=""/>` artefact of 68 P&R files, which the OWL API reads as two `ClassAssertion(<script> _:b)` axioms; left in, they would also raise UseOfAnonymousIndividual in EL and QL (`pipeline/odpstats/CAVEATS.md`) |
| dl_violation_types | the OWL 2 DL violation classes with their counts, top 8 |
| n_axioms, n_logical_axioms | all axioms; logical axioms only; of the file as loaded, so the axioms counted in n_relative_iri_axioms are included |
| n_classes, n_object_properties, n_data_properties, n_individuals | entities in the file's signature |
| n_imports_declared | owl:imports directives (recorded, never followed) |
| xmx, timeout_s, annotations_loaded | what the row was measured under: the JVM's -Xmx, the per-file timeout, and false for a load without annotation axioms |
| owlapi_version, tool_version | the OWL API release and the owlapi-metrics version that produced the row |

The checker has its own encodings, and a few of them matter for RQ3:

- owl:oneOf also adds CONCEPT_UNION.
- Disjoint classes count as CONCEPT_COMPLEX_NEGATION.
- An object hasValue also adds FULL_EXISTENTIAL.
- HasKey and class equivalence are not constructs.

## Safety

The corpus holds third-party files, so the tool never reaches the network
and never resolves external XML:

- Every IRI is mapped to a local file that does not exist, and missing imports are silent, so imports are never fetched. `MetricsTest` checks this with a local HTTP server that must receive no request.
- Redirects are not followed.
- The JSON-LD parser, which can fetch remote contexts, is banned.
- External DTDs, schemas and stylesheets are disabled through the JAXP `accessExternal*` properties.
- XML external entities are not expanded; `MetricsTest` checks this.
- Files are read through a stream the tool closes itself, so a failed parse leaves no open file handle.
