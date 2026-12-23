# UC2 protocol (frozen before the v2.0.0 run)

This file fixes the analysis of use case 2 (pattern recommendation) for dataset
v2.0.0. It was written on 10 December 2026, after the preview runs on v1.4.0
and before any run on v2.0.0.

**Frozen.** `PROTOCOL.sha256` holds the SHA-256 of this file's text with LF
line ends (the form git stores). `python -m recobench.run` stops before doing
any work when the two differ, and every run records the value in `run.json`
(`protocol.sha256`). A change after freezing is a deviation: it is listed in
section 7 with its date and reason, `PROTOCOL.sha256` is updated with it, and
the paper reports it next to the numbers it changes.

## 1. Data

| Item | Definition |
|---|---|
| Population | The gated ontologies of the dataset: the `MANIFEST.csv` rows of `github` or `noOBO` with an empty `drop_reason`. The run checks their number (`--expect-n`) and every file's SHA-256 (`--verify-sha`). |
| Truth | `views/<dataset>-reuse/pairs.csv`, the rows with `n_reused_entities > 0`. |
| Catalogue | Every stem that occurs in the truth of the dataset. Stems are dataset-specific. |
| Groups | The frozen file `groups/v2.0.0/groups.csv` (`tools/build_groups.py`). Base groups: for GitHub the `repository` column of `provenance.csv`; for Paper & Repository the project family of `groups/noOBO_families.csv`. Two base groups are merged when an ontology of one and an ontology of the other are near-duplicates: Jaccard >= 0.9 of their WIDE entity sets (built-ins removed) or of their raw token bags. Merging is transitive. A run stops when the current data and parser would give other groups. |
| Folds | Grouped 5-fold cross-validation, repeated 5 times, seed 0. In each repeat the groups, shuffled with the seed and sorted by size (largest first), go one by one to the fold with the fewest ontologies. A group never spans two folds. The first run of a dataset writes `folds_v2.0.0.csv`; every later run reads it. |

## 2. Recommenders

| Backend | Name in tables | Test ontology | Training ontologies | Reuse matrix | Pattern documents |
|---|---|---|---|---|---|
| `random` | random | nothing | nothing | no | no |
| `popularity` | popularity | nothing | their reuse pairs | yes | no |
| `cf_jaccard` (k = 15) | CF (Jaccard) | token bag | token bags and reuse pairs | yes | no |
| `embed_knn` (k = 15) | CF (embedding) | text | texts and reuse pairs | yes | no |
| `doc2vec` | Doc2Vec | text | texts, unlabelled | no | yes |
| `embed_item` | embedding retrieval | text | nothing | no | yes |

- **Embeddings.** The sentence-transformers model `all-MiniLM-L6-v2`.
- **Doc2Vec.** PV-DM (`dm=1`, `window=5`), 100 dimensions, 40 epochs,
  `min_count=1`, one worker, seed 1 + repeat. It is trained on the texts of the
  training folds (unlabelled) plus the pattern documents. Each document is its
  token set in alphabetical order, so the context window sees alphabetical
  neighbours, not word order.
- **Pattern documents.** One rule for both datasets.
  - The pattern's IRI is the searched IRI (the GitHub search sets) or, for a
    stem nobody searched, the ontology IRI its attached files declare. Never a
    label.
  - The document is the library file that declares that IRI as its ontology
    IRI (any of the four libraries; `MultiSource/pattern_files.py` chooses
    between copies), otherwise the attached file.
  - Its text: the words of the file's local names and literals (labels,
    comments, other annotations), the stem's words, and the ODPA submission
    page that lists the IRI as its building block (else the page in the library
    file's own folder named after the stem), when there is one.
- **Empty text.** When the test text is empty (for example, fully masked),
  Doc2Vec and embedding retrieval return the random baseline's ranking for the
  same ontology and repeat. An empty text carries no evidence, and the random
  ranking is the neutral answer: it scores what a guess scores. A fixed order
  is not neutral: the alphabetical order used before (v1.4.0 preview) put DUL
  10th of the 45 Paper & Repository stems, inside the top 10, and 17th of the
  49 GitHub stems, outside it. The CF rows rank by their popularity
  tie-breaker, as for an empty token bag.
- **Lists.** Every recommendation is a ranked list of the top 10 stems of the
  view's catalogue.

## 3. Masks and views

- **Masks.**
  - `query` (headline): the test ontology loses every pattern term, with its
    labels and comments, from its token bag and its text. Training ontologies
    are not masked.
  - `none`: nothing is masked (sensitivity check).
- **Pattern vocabulary** is decided by the patterns' own IRIs, never by the
  host's. A term is pattern vocabulary when its IRI is
  - an entity IRI of a library file or of a pattern file attached to the
    population, or
  - inside the namespace `<iri>#` or `<iri>/` of an ontology IRI that such a
    file declares or that the gate's pattern catalogue lists.

  IRIs are compared without scheme, `www.` and host case. No library domain is
  masked wholesale. A host's own namespace is masked only for exact pattern
  entity IRIs, so a host whose ontology IRI lies on ontologydesignpatterns.org
  keeps its own vocabulary. `run.json` records the mask's size and digest, the
  share of masked terms and the number of ontologies left empty.
- **Views.**
  - `all` (headline): every stem of the catalogue.
  - `content` (secondary analysis, labelled as such): content ODPs only, from
    the libraries' own categories (`content_odp` in `pattern_map.csv`).
  - `nodul` (sensitivity check of the secondary analysis): the DUL stem
    removed.

  A view keeps the ontologies with at least one of its stems in their truth,
  and the same folds.

## 4. Statistics

- **Metric.** Every test is on MAP. P@1, R@10, nDCG@10 and MRR are
  descriptive. An ontology's value is its mean over the 5 repeats.
- **Unit.** The CV group. Every verdict is on the group unit. Ontology-level
  intervals and sign tests are shown only as a contrast.
- **Family.** For every (dataset, view, mask), Holm's step-down procedure over
  a fixed family of 10 comparisons "A vs B", with delta = A − B:
  1. CF (Jaccard) vs popularity
  2. CF (embedding) vs popularity
  3. CF (Jaccard) vs CF (embedding)
  4. popularity vs Doc2Vec
  5. popularity vs embedding retrieval
  6. CF (Jaccard) vs Doc2Vec
  7. popularity vs random
  8. embedding retrieval vs Doc2Vec
  9. Doc2Vec vs random
  10. embedding retrieval vs random

  Comparison 5 was added on 10 December 2026, after the v1.4.0 preview and
  before any v2.0.0 run. Without it the only documentation baseline tested
  against the reuse data would be Doc2Vec, which scores at or below random on
  GitHub. Embedding retrieval is the stronger documentation baseline, so the
  row makes "the reuse data beats documentation" harder to claim, not easier.
  `tools/make_stats.py --family without-popularity-vs-retrieval` gives the
  family of 9 without it. Its rows differ only by that comparison and by the
  Holm multipliers.

  CF (Jaccard) vs random is not in the family: popularity vs random is its
  pre-specified equivalent.
- **Tests,** for every comparison:
  - the 95% cluster bootstrap CI of the mean delta: 5,000 resamples of the
    groups, seed 0; each resample's statistic is the mean over the ontologies
    of the drawn groups;
  - the exact two-sided sign test over the groups' mean deltas; a group whose
    mean delta is 0 is a tie;
  - Holm's adjustment of the group sign-test p-values within the family, made
    on the exact p-values (the CSVs show 6 decimals).
- **Rule.** A comparison is a finding when the Holm-adjusted group sign test
  (p < 0.05) and the unadjusted 95% cluster CI point the same way: the CI
  excludes 0 on the side where most non-tied groups lie. Otherwise it is "not
  shown". A finding "A < B" is a significant loss of A. The two tests weigh
  differently: the sign test gives every group one vote, the CI weighs every
  ontology, so a large group counts once in one and many times in the other.
  A finding needs both.
- **Missing results.** The family never shrinks. `make_stats.py` stops when a
  backend of the family has no results. `--allow-missing` (previews only, never
  for reported numbers) writes such a comparison as "missing", with p = 1,
  still counted by Holm.
- **Power.** With g non-tied groups, all in one direction, the best two-sided
  sign-test p is 2^(1−g). Holm multiplies the smallest p of a family of 10 by
  10. So a comparison needs at least 9 non-tied groups, all in one direction,
  to pass, and then only if its p is the smallest of its family.
  `reco_power.csv` states this per family, and `reco_paired_tests.csv` per
  comparison (`n_nontied_groups`, `best_possible_p_holm`, `can_reach_alpha`).
  On a dataset with few groups (Paper & Repository), "not shown" is a
  statement about power, not evidence of no difference.
- **Descriptive only (no test, no verdict).**
  - The DUL split (`reco_dul_split.csv`): the mean MAP and P@1 of every
    recommender on the ontologies whose truth includes DUL and on the others,
    view `all`. Its strata are defined by the outcome.
  - The share of top-10 lists that contain DUL, and that rank it first, per
    recommender (`reco_dul_rank.csv`).
  - Any CF − random figure.

## 5. Reporting

- **Headline.** View `all`, mask `query`, group unit. Its verdicts are reported
  as computed, whatever they are.
- **Secondary, each labelled as such.** The `content` view, with `nodul` as its
  sensitivity check; the `none` mask, as the sensitivity check of masking.
- **Sources.** The paper's UC2 numbers come from `reco_headline.csv`,
  `reco_paired_tests.csv`, `reco_power.csv`, `reco_dul_split.csv` and
  `reco_dul_rank.csv` of the v2.0.0 run. No verdict is written before the run.
  The paper says that this protocol was fixed after a preview on v1.4.0 and
  before the v2.0.0 run.

## 6. Settings

These are the defaults of `recobench.run` and `tools/make_stats.py`, except
`--views`, which the run commands set. The commands (README.md, "Run it") also
pass `--verify-sha` and `--expect-n`, and change nothing else in this table.

| Tool | Settings |
|---|---|
| `python -m recobench.run` | `--groups groups/v2.0.0/groups.csv --k 5 --repeats 5 --seed 0 --masks query,none --views all,content,nodul --backends random,popularity,cf_jaccard,doc2vec,embed_item,embed_knn --knn-k 15 --doc2vec-epochs 40 --embspec st:all-MiniLM-L6-v2 --top-n 10 --near-dup-threshold 0.9` |
| `python tools/make_stats.py` | `--n-boot 5000 --seed 0 --alpha 0.05 --family protocol` |

A run may be split into several calls, for example Doc2Vec on its own. The
calls then share the fold file, and their `run.json` files agree on the fold
sha256, the mask digest and the pattern-map sha256.

Not part of the protocol: the `both` mask, the legacy driver
(`--legacy-loader`) and the legacy backends (`llm.py`, `fusion.py`,
`finetune.py`).

## 7. Deviations

None at freezing (10 December 2026).

**22 December 2026: the analysis is reported for dataset v2.1.0.** Reason: the
dataset gained a version after the freeze, and the paper reports the latest
one. v2.1.0 is v2.0.0 plus the twelve Paper & Repository files of the WOP 2025
and 2026 papers, one of which the gate keeps (`TIpatternDUL`); no GitHub file
was added. The v2.1.0 results (`results_v2.1.0/`, committed on 20 December
2026) were run under this protocol as frozen: its four `run.json` files record
its SHA-256 at that time,
`67ee5b57df7cc84dbecfa4d9d51c68b24761c3198b8111dc07a15d6b3ce4773f`. Only the
input differs from the text above. The groups are those of
`groups/v2.1.0/groups.csv`, built for v2.1.0 by the rule of section 1 (the
GitHub groups are identical to those of v2.0.0, and the added Paper &
Repository ontology forms a group of its own), with the folds of
`folds_v2.1.0.csv`. Where sections 1, 5 and 6 name the v2.0.0 run and
`groups/v2.0.0/groups.csv`, the paper's numbers come from the v2.1.0 run and
its groups. Recommenders, masks, views, statistics and settings are
unchanged, and the v2.0.0 results stay in `results_v2.0.0/`. This entry
changes the SHA-256 of this file; `PROTOCOL.sha256` holds the new value.
