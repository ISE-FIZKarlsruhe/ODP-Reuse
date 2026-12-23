# Use case: ODP recommendation

**Question this use case answers:** *does the ODP-Reuse dataset make an
ontology-design-pattern recommender better?* A recommender that may learn from
the released ontology-to-pattern reuse matrix is compared with recommenders that
see nothing or only the patterns' own documentation, on both released datasets
(GitHub and Paper & Repository).

**Status.** The analysis is fixed in [`PROTOCOL.md`](PROTOCOL.md), frozen on 10
December 2026 after a preview on v1.4.0 and before any run on v2.0.0. Its
SHA-256 is in `PROTOCOL.sha256`; `recobench.run` refuses to run when the two
differ and records the value in `run.json`. The numbers the paper reports come
from the **v2.1.0** release (`results_v2.1.0/`), run under the protocol as
frozen with the groups of `groups/v2.1.0/`; section 7 of the protocol records
this as its one deviation. The v2.0.0 results (`results_v2.0.0/`) are kept, and
runs on v1.2.0 and v1.4.0 only to describe what changed. The commands under
[Run it](#run-it) are written for v2.0.0; for v2.1.0 give the v2.1.0 corpus
and `groups\v2.1.0\groups.csv`. Earlier
results under `results/`, `results_hashed/` and `results_reco/` were produced
by the legacy driver (harvest folders, regex ground truth, one split) and are
superseded: see [`CAVEATS.md`](CAVEATS.md), the citation gate, before citing
anything.

---

## What is here

```
use-cases/odp-recommendation/
├── README.md                 this file
├── PROTOCOL.md               the frozen analysis protocol (data, recommenders, masks, views, statistics)
├── PROTOCOL.sha256           its frozen SHA-256 (of the text with LF line ends)
├── CAVEATS.md                citation gate: what may and may not be cited
├── DRAWBACKS.md              code-level critique of the prior ODPReco system
├── requirements.txt          Python dependencies
├── groups/                   cross-validation groups (see groups/README.md)
│   ├── noOBO_families.csv    Paper & Repository project families, with the basis
│   └── v2.0.0/               the frozen groups of v2.0.0, both datasets (groups.csv,
│                             near_duplicates.csv, summary.json)
├── recobench/                the benchmark (importable package)
│   ├── release.py            population + truth from a release (MANIFEST, views/*-reuse/pairs.csv)
│   ├── features.py           token bags, texts and entity sets; the pattern-vocabulary mask
│   ├── library.py            pattern libraries: stem -> the file declaring the pattern IRI,
│   │                         ODPA pages, content-ODP categories, pattern documents
│   ├── groups.py             repository / family groups, near-duplicate merging, frozen groups
│   ├── protocol.py           grouped repeated k-fold CV, fold files, masking
│   ├── baselines.py          random, popularity, Jaccard ontology-kNN CF
│   ├── content.py            embedding CF, embedding retrieval, Doc2Vec
│   ├── stats.py              cluster bootstrap, group sign test, Holm
│   ├── run.py                the driver (release mode; --legacy-loader for the old one)
│   └── llm.py, fusion.py, finetune.py, run_phases.py, report.py   legacy extensions
├── tests/                    pytest suite (python -m pytest use-cases/odp-recommendation/tests)
└── tools/
    ├── build_groups.py       the frozen groups of a release (both datasets)
    ├── make_stats.py         tidy statistics CSVs from a run
    ├── make_table.py         the paper's UC2 table (both datasets) from those CSVs
    ├── hash_reco_results.py  hashed-identifier copy of a result tree
    └── run_odpreco_eval.py   harness for the original ODPReco jar (not run at scale)
```

---

## The task

A **recommendation** is a ranked list of the top 10 pattern stems (`dul`,
`agentrole`, `partof`, ...). The **ground truth** of an ontology is its
released reuse pairs: the rows of `views/<dataset>-reuse/pairs.csv` with
`n_reused_entities > 0`. The **population** is exactly the gated ontologies of
the dataset in `MANIFEST.csv`; the loader fails if a gated ontology has no
pairs, if pairs name an ontology that is not gated, or if a file is missing
(`--verify-sha` also checks every file against `content_sha256`). The
**catalogue** is every stem that occurs in the dataset's truth. Stems are
dataset-specific: the same stem can name different patterns in the two
datasets, and `pattern_map.csv` gives each stem's IRI and file.

**Metrics.** Per ontology: MAP, P@k, R@k, nDCG@k, MRR, hits@k (k = 1, 3, 5,
10), each averaged over the CV repeats, so every ontology counts once. Every
test is on MAP; P@1, R@10, nDCG@10 and MRR are descriptive.

### What each recommender sees

| Backend | Name in tables | Test ontology | Training ontologies | Reuse matrix | Pattern documents |
|---|---|---|---|---|---|
| `random` | random | nothing | nothing | no | no |
| `popularity` | popularity | nothing | their reuse pairs | yes | no |
| `cf_jaccard` | CF (Jaccard) | token bag | token bags + reuse pairs | yes | no |
| `embed_knn` | CF (embedding) | text | texts + reuse pairs | yes | no |
| `doc2vec` | Doc2Vec | text | texts, unlabelled | no | yes |
| `embed_item` | embedding retrieval | text | nothing | no | yes |

A token bag is the set of words of the ontology's terms: every URI that is a
subject, or a predicate or object of a non-annotation triple, contributes the
words of its local name and of its `rdfs:label`, `rdfs:comment`, SKOS and
Dublin Core labels. RDF, RDFS, OWL and XSD built-ins are not terms. The file
name, which carries owner and repository names, is never a feature, and an IRI
that resolves to the file itself (a relative `<>`) contributes no words. The
text is the token bag in alphabetical order.

**Empty text.** An ontology whose masked text is empty is represented by an
empty text, never by its identifier. Doc2Vec and embedding retrieval then
return the random baseline's ranking for the same ontology and repeat: an
empty text is no evidence, and a guess is the neutral answer (the alphabetical
order used before put DUL 10th of 45 Paper & Repository stems but 17th of 49
GitHub stems, so it was not neutral). Both CF rows have no neighbours and rank
by their popularity tie-breaker (CF-Jaccard because the overlap is 0,
CF-embedding by rule, since a sentence model would embed `""` next to the
shortest training texts). Under `query` this applies to the ontologies made
only of pattern vocabulary: `run.json` gives their number
(`mask.n_empty_after_mask`).

**Doc2Vec** (`doc2vec`) is a gensim re-implementation of ODPReco's
content-matching idea, not ODPReco itself: PV-DM (`dm=1`, `window=5`), 100
dimensions, 40 epochs, one worker, seed 1 + repeat. It is trained, in every
fold, on the texts of the training ontologies (unlabelled) plus the pattern
documents. Each document is its token *set* in alphabetical order, so the
context window sees alphabetical neighbours, not word order. It ranks the
pattern documents by cosine similarity to the inferred test vector.

**Masking** (`--masks`):

* `query` (headline): in the **test** ontology, every term that is pattern
  vocabulary is removed together with its label and comment words. The
  training ontologies are unmasked. This is a new ontology that has not reused
  a pattern yet.
* `none`: nothing masked (sensitivity check).
* `both`: test and training ontologies masked (implemented; not part of the
  protocol).

Pattern vocabulary is decided by the patterns' own IRIs, never by the host's
(`library.pattern_mask`): the entity IRIs of every library file and of every
pattern file attached to the population, and every IRI in the namespace
(`<iri>#`, `<iri>/`) of an ontology IRI that such a file declares or that the
gate's pattern catalogue (`pipeline/odpqual/pattern_catalogue.csv`) lists. IRIs
are compared without scheme, `www.` and host case. No library domain is masked
wholesale: ontologydesignpatterns.org also hosts ontologies that are not
patterns (Framester, dilemmas, ...). A host's own namespace is masked only for
exact pattern entity IRIs, so such a host keeps its own vocabulary. The gate's
library namespaces (`odpqual.gate.PATTERN_LIBRARY_NAMESPACES`) are imported,
not copied, and serve diagnostics only.

### Pattern documents

`doc2vec` and `embed_item` rank stems by the similarity between the test
ontology and each pattern's own documentation. One rule for both datasets
(`library.resolve_stem`):

* The pattern's IRI is the searched IRI (`--search-set`, the harvest's
  label -> IRI searches) or, for a stem nobody searched (all Paper &
  Repository stems), the ontology IRI its attached files declare. Never a label.
* The document is the library file that declares that IRI as its ontology IRI
  (any of the four libraries; when several copies do,
  `MultiSource/pattern_files.py`, the release builder's rule, chooses),
  otherwise the attached file.
* Its text is the words of the file's local names and literals, the stem's
  words, and the ODPA submission page (name, intent, competency questions,
  solution, consequences, scenarios, elements) that lists the IRI as its
  building block, else the page in the library file's own folder named after
  the stem, when there is one.

`pattern_map.csv` records, per stem, the IRI and how it was found
(`iri_basis`), the file and its sha256, the source (`library` or `attached`),
how many attached copies declare another IRI, the page and the stem's category.

### Views

* `all` (headline): every stem of the catalogue.
* `content` (secondary analysis): content ODPs only. A stem is a content ODP
  unless its file lies in a part of the ODPA namespace that is not `/cp/owl/`
  (reference ontologies such as DUL, IOLite, d0 under `/ont/`; the annotation
  schema `cpannotationschema` under `/schemas/`; examples), or is a W3C
  standard ontology (`w3.org/ns/`). The `category` and `basis` columns of
  `pattern_map.csv` give the reason per stem.
* `nodul` (sensitivity check of the secondary analysis): the DUL stem removed.

A view keeps the ontologies with at least one of its stems in their truth, on
both sides of every split, and uses the same folds.

---

## Protocol

[`PROTOCOL.md`](PROTOCOL.md) is the reference; this is a summary.

* **Groups.** One frozen file for both datasets,
  [`groups/v2.0.0/groups.csv`](groups/README.md), built by
  `tools/build_groups.py` and read by UC2 and UC1 alike. GitHub: one group per
  repository (`repository` column of `release-iri/provenance.csv`). Paper &
  Repository: one group per project family (`groups/noOBO_families.csv`:
  shared namespace, shared authors, or one module importing another that is
  not itself a catalogue pattern; the `basis` column says which). Groups
  joined by a **near-duplicate** pair are merged: Jaccard >= 0.9 between the
  gate's WIDE entity sets (built-ins removed) or between the raw token bags.
  The run recomputes the near-duplicates and stops when the frozen file is
  stale. `--groups` also accepts a plain CSV (`ontology_id` and a group column)
  whose groups are merged at run time; that is not the protocol.
* **Folds.** Grouped 5-fold CV repeated 5 times. Each repeat shuffles the groups
  with a string-seeded generator, then places them, largest first, into the
  currently smallest fold. The assignment is written once to
  `folds_<release>.csv` (`ontology_id, group, repeat, fold`), published, and read
  back by every later run; a fold file that does not match the population is
  refused.
* **Determinism.** The driver re-launches itself with `PYTHONHASHSEED=0`; the
  random baseline is seeded per (repeat, ontology) with a string; Doc2Vec uses
  one worker, CRC-32 hashing and a hash-independent inference start; all ties
  are broken by stem or ontology id. `run.json` records the protocol's sha256,
  package versions, the git SHA, the release, the library digest, the pattern
  map's hash, the mask, the group report and the fold file's hash, all with
  repository-relative locations.

## Statistics

`tools/make_stats.py` works on per-ontology metrics, with the CV group as the
unit of every verdict (PROTOCOL.md, section 4):

* `reco_headline.csv`: MAP and P@1 with a 95 % **cluster bootstrap** CI (5,000
  resamples of groups, seed 0; the statistic is the ontology-level mean of the
  drawn groups), plus the ontology-level CI as a contrast.
* `reco_paired_tests.csv`: the fixed family of 10 comparisons for every
  (dataset, view, mask): CF (Jaccard) vs popularity, CF (embedding) vs
  popularity, CF (Jaccard) vs CF (embedding), popularity vs Doc2Vec,
  popularity vs embedding retrieval, CF (Jaccard) vs Doc2Vec, popularity vs
  random, embedding retrieval vs Doc2Vec, Doc2Vec vs random, embedding
  retrieval vs random. Each row has the mean per-ontology delta with its
  cluster CI, the exact sign test over **groups** (each group's mean delta)
  with its **Holm**-adjusted p, and the ontology-level CI and sign test as a
  contrast. Holm and the verdict use the exact p-values; the CSV shows 6
  decimals.
* **The rule.** A comparison is a finding (`verdict` `a>b` or `a<b`,
  `both_tests_holm = yes`) when the Holm-adjusted group sign test and the
  unadjusted 95 % cluster CI, pointing the same way, both hold: the CI
  excludes 0 on the side where most non-tied groups lie, and the adjusted p is
  below 0.05. Otherwise the verdict is "not shown". `a<b` is a significant loss
  of the first method. The sign test gives every group one vote and the CI
  weighs every ontology, which is why both are required.
* **Fixed family.** A missing backend stops the script; `--allow-missing`
  (previews only) writes the comparison as "missing" with p = 1, still counted
  by Holm. `--family without-popularity-vs-retrieval` gives the family of 9
  without the comparison added before the v2.0.0 run; its rows differ only by
  that comparison and the Holm multipliers.
* `reco_power.csv` and the columns `n_nontied_groups`, `best_possible_p_holm`,
  `can_reach_alpha`: with g non-tied groups all in one direction the best
  sign-test p is 2^(1−g), and Holm multiplies the smallest p of a family of 10
  by 10, so a comparison needs at least 9 non-tied groups to pass.
* Descriptive only, no test: `reco_dul_split.csv` (mean MAP and P@1 of every
  recommender on the ontologies whose truth includes DUL and on the others,
  view `all`; the strata are defined by the outcome) and `reco_dul_rank.csv`
  (the share of top-10 lists that contain DUL, and that rank it first, per
  recommender).

`tools/make_table.py` renders the paper's table for both datasets from
`reco_headline.csv` (n and number of groups in the header, read from the data).

---

## Install

```bash
pip install -r use-cases/odp-recommendation/requirements.txt
```

No GPU and, once `all-MiniLM-L6-v2` is cached, no network are needed.

The reported runs used `sentence-transformers/all-MiniLM-L6-v2` at revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, with sentence-transformers 5.0.0,
transformers 4.57.0, tokenizers 0.22.2 and huggingface-hub 0.36.2
(`results_v2.1.0/environment.txt`; `run.json` records the other versions). That model reads at most 256 word pieces of a
text (`max_seq_length`), so longer ontology texts and pattern documents are
cut: as a text is its token set in alphabetical order, the words that enter
the embedding are the alphabetically first ones.

## Run it

From `use-cases/odp-recommendation` (PowerShell; one dataset per call). The
libraries are the four pattern libraries of the release (`odpa` must be the
ODPA checkout the release names, because it also supplies the submission
pages). The run stops at once if `PROTOCOL.md` differs from `PROTOCOL.sha256`
or if the frozen groups are stale.

```powershell
$lib = @("--library", "odpa=<ODPA checkout, commit bab4d82>",
         "--library", "manchester=<Manchester ODP checkout>",
         "--library", "dos-dp=<DOS-DP checkout>",
         "--library", "industrial=<IS-ODP checkout>")
$common = @("--release", "..\..\release-iri", "--corpus", "<v2.0.0 corpus root>",
            "--groups", "groups\v2.0.0\groups.csv", "--verify-sha",
            "--masks", "query,none", "--views", "all,content,nodul",
            "--n-jobs", "4", "--cache-dir", "<cache dir>", "--out", "<results dir>")
# --expect-n: the gated count of the dataset in MANIFEST.csv, e.g.
#   (Import-Csv ..\..\release-iri\MANIFEST.csv | ? { $_.dataset -eq 'noOBO' -and -not $_.drop_reason }).Count
python -m recobench.run @common @lib --dataset noOBO --expect-n <n>
python -m recobench.run @common @lib --dataset github --expect-n <n> `
    --search-set ..\..\MultiSource\report\github.csv `
    --search-set <harvest run 1>\report\results.csv --search-set <harvest run 2>\report\results.csv
python tools\make_stats.py --results <results dir>
python tools\make_table.py --stats-dir <results dir>\stats
```

* `--corpus`: the release's complete corpus (`<corpus>/<dataset>/<id>/`). On
  Windows put it on a short path (for example `C:\tmp\v200\corpus`): deep
  ontology folders exceed 260 characters under the repository. A missing or
  changed file stops the run (`--verify-sha`); it is never skipped.
* `--search-set`: every search-result CSV the release builder used (the
  `label -> IRI` searches). A stem without a searched IRI is resolved by the
  IRI its attached files declare; `pattern_map.csv` shows the basis per stem.
* `--groups`: the frozen groups of the release. Rebuild them with
  `tools/build_groups.py` (see `groups/README.md`) whenever the release or the
  gate's parser changes.
* Splitting a run: a backend can run in its own call (for example
  `--backends doc2vec`, the slowest) with `--folds` set to the fold file of the
  first call and another `--out`; copy its JSONs into the main tree. The
  `run.json` files of the calls must agree on the fold sha256, `mask.digest`
  and `pattern_map.sha256`.

Outputs, per dataset, under `--out`: `run.json`, `pattern_map.csv`,
`groups.csv`, `near_duplicates.csv`, `folds_<release>.csv`, and
`<view>/<mask>/<backend>.json` (summary and per-ontology rows with the group,
the truth and the top-10 list of every repeat). Publish the fold files with the
results and pass them back with `--folds` on any rerun.

**Legacy driver** (pre-v2 numbers only): `python -m recobench.run
--legacy-loader --dataset noOBO --protocol split ...`; see
`python -m recobench.run --legacy-loader --help`.

### Hashed identifiers

`tools/hash_reco_results.py` applies the release's SHA-1 + URL-safe-base64
function to the ontology ids, groups and pattern stems of a result tree, so
results can be read alongside the hashed release; metric values are copied
unchanged and `id_map.csv` is the crosswalk.

### Running the original ODPReco jar

`tools/run_odpreco_eval.py` is a harness for the prior ODPReco system. It needs a
separate ODPReco checkout and a JRE; it was not run at scale, and no output of
it is part of any table (see `CAVEATS.md`).
