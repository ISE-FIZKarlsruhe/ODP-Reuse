# changes/

What a version changed in the rows of the previous version. A harvest version
only adds ontologies and lists them in `additions/v<version>.csv`; a major
version gates the whole archive again and lists here what that changed. Paths
are relative: an ontology's files are `<dataset>/<ontology_id>/...` in the
release's `corpus/` (`corpus.zip`), and library files are
`odpa/patterns-repository@<commit>:<path in the library>`. Every table is UTF-8
CSV with a header row and LF line endings.

v2.0.0 compares itself with v1.4.0. Its four fixes are: (1) the pattern file
attached to a GitHub ontology is the library file that declares the searched
pattern IRI; (2) xsd:, rdf:, rdfs: and owl: IRIs are not entities; (3) rule
G2(a) is applied as documented (an ontology whose own IRI is a pattern's
ontology IRI is a pattern copy); (4) the files of one GitHub owner, the first
author's account, are excluded. Two ontology files were also restored to the
bytes first retrieved.

## v2.0.0.csv

One row per ontology whose verdict, set of paired patterns or set of completely
reused patterns changed, and one per restored file, whether or not anything else
changed. Written by `pipeline/rebuild_release.py`.

| Column | Meaning |
|---|---|
| `dataset` | `github` (GitHub), `noOBO` (Paper & Repository) or `OBO` (DOS-DP) |
| `ontology_id` | the ontology's folder name, as in `MANIFEST.csv` |
| `old_verdict`, `new_verdict` | `KEPT`, or the rule that removed it (`G1` to `G5`), in v1.4.0 and v2.0.0; empty when the row is not in that version |
| `old_drop_reason`, `new_drop_reason` | the `drop_reason` of `MANIFEST.csv` in each version; empty for a kept row |
| `pairs_removed`, `pairs_added` | the patterns (file stems) paired with the ontology in v1.4.0 but not in v2.0.0, and the reverse; `;`-separated |
| `complete_removed`, `complete_added` | the same for completely reused patterns |
| `cause` | why, `; `-separated when several apply, in this order: `excluded owner` (fix 4: the row left the archive); `G2(a)` (fix 3: on the v1.4.0 files the new gate removes it as a pattern copy); `built-ins` (fix 2: on the v1.4.0 files the new gate gives another verdict or other pairs, and counting entities as v1.4.0 did gives the v1.4.0 row back); `attachment` (fix 1: its pattern files changed, and the new gate gives another result on the new files than on the old ones); `original bytes restored` (the file is listed in `v2.0.0-restored.csv`); `order effect` (it became, or stopped being, a G3 duplicate because another ontology changed); `not re-gated` (its v1.4.0 row was carried forward: the file is too large to analyse on the machine that built the release; no row of v2.0.0); `unexplained` (none of these; v2.0.0 has none) |

## v2.0.0-restored.csv

The ontology files whose v1.4.0 copy was not the file as first retrieved, and
which v2.0.0 restores to the first-retrieved bytes.

| Column | Meaning |
|---|---|
| `dataset`, `ontology_id` | as in `MANIFEST.csv` |
| `path` | the file in `corpus/`; the name is unchanged |
| `previous_sha256`, `sha256` | the sha256 of the v1.4.0 file and of the restored file (`content_sha256` of `MANIFEST.csv` in each version) |
| `previous_format`, `format` | the RDF syntax of each file |
| `retrieved_at` | the date the first-retrieved copy carries in the archive named in `first_copy` |
| `first_copy` | where the first-retrieved bytes were kept: a commit of this repository and the archive member |
| `reason` | why the v1.4.0 copy was replaced |

## v2.0.0-reattachment.csv

One row per pattern file of a GitHub ontology that fix 1 replaced, renamed or
removed (2,079 files of 1,115 ontologies). A pattern file attached as v1.4.0
attached it is not listed. Paper & Repository and DOS-DP pattern files did not
change.

| Column | Meaning |
|---|---|
| `dataset`, `ontology_id` | the ontology the file is attached to |
| `pattern` | the pattern label the file is saved under (the file's stem) |
| `pattern_iri` | the pattern IRI the harvest searched for this ontology |
| `change` | `replaced` (another file under the same name), `renamed` (the same bytes under another suffix) or `removed` (no file is attached any more) |
| `old_file`, `old_sha256` | the v1.4.0 file, relative to the v1.4.0 corpus, and its sha256 |
| `old_is` | the library file(s) whose bytes the old file has, in the ODPA commit v2.0.0 attaches from (`bab4d82`), or else in the earlier clone `07dce5a`; several are separated by a vertical bar |
| `new_file`, `new_sha256` | the v2.0.0 file, relative to the v2.0.0 corpus, and its sha256; empty when removed |
| `new_is` | the library file the new file copies: the file of ODPA `bab4d8293991cd5d0e0043f357abaeb8f119ece7` that declares `pattern_iri` as its ontology IRI (see `MultiSource/pattern_files.py`) |
| `reason` | `old file does not declare the IRI` (the v1.4.0 rule attached the shortest library file whose text mentions the IRI, such as an example that imports the pattern); `same bytes, saved with the library file's suffix .owl`; `no library file declares the IRI` |

## v2.0.0-counts.csv

The ontologies kept by both v1.4.0 and v2.0.0, with the same paired and the
same completely reused patterns (so `v2.0.0.csv` does not list them), whose
numbers changed: 1,845 values of 473 ontologies (GitHub 443, Paper & Repository
30; in 409 of them a pair's values changed). One row per value that differs.

| Column | Meaning |
|---|---|
| `dataset`, `ontology_id` | as in `MANIFEST.csv` |
| `table` | `MANIFEST.csv` for a column of the ontology's row; `pairs.csv` for a column of one of its rows in `views/<dataset>-reuse/pairs.csv` (the same pair in `views/<dataset>-complete/` has the same values) |
| `pattern` | for `pairs.csv`, the pattern of the pair; empty for `MANIFEST.csv` |
| `column` | the column that changed: `n_entities_narrow`, `n_entities_wide`, `n_own_entities` or `max_reuse_pct` of `MANIFEST.csv`; `n_pattern_entities`, `n_reused_entities` or `coverage_pct` of `pairs.csv` |
| `old`, `new` | the value in v1.4.0 and in v2.0.0 |
| `cause` | `built-ins` (fix 2: the value depends only on files that did not change, the ontology's own file and, for a pair, the pattern's file, so the IRIs no longer counted as entities are the difference); `attachment` (fix 1: a pattern file the value depends on was replaced or removed, see `v2.0.0-reattachment.csv`); `built-ins; attachment` (both: `n_own_entities` when the ontology's own entity count and one of its pattern files changed, `max_reuse_pct` when pairs of both kinds changed) |

## v2.0.0-summary.json

What `pipeline/rebuild_release.py` reports about the build of v2.0.0, as JSON:
the gate counts of v1.4.0 (`previous_gate`) and of v2.0.0 (`gate`), the order in
which the versions' ontologies were gated (`build_order`), the views' statistics,
the changed rows by cause and by verdict transition (`changes`), the audit
re-checks (`audit`), the sha256 of every code file the build ran (`inputs`), and
the versions of Python, rdflib, pyparsing, libexpat and html5rdf it ran with
(`environment`). `carried_forward` and `unexplained` are empty: every row was
gated again, and every change has a cause.
