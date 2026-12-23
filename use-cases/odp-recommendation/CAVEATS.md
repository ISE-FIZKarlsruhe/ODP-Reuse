# CAVEATS — what may and may not be cited from this use case

This file is the **citation gate** for the ODP recommendation use case. If a
claim is not covered below, it must not appear in a paper, table or slide.
The analysis itself is fixed in [`PROTOCOL.md`](PROTOCOL.md), frozen before
the v2.0.0 run and applied unchanged to v2.1.0 (its section 7).

---

## 1. Which numbers may be cited at all

* **Only the grouped benchmark on release v2.1.0** (`results_v2.1.0/`; the
  v2.0.0 run in `results_v2.0.0/` is kept for comparison), run under the frozen
  protocol (README, "Run it"; `run.json` records the protocol's sha256): the
  CSVs `tools/make_stats.py` writes from that run and the table
  `tools/make_table.py` renders from them. Every number there is recomputed
  from per-ontology result files; none is typed in.
* Runs of the same protocol on **v1.2.0 and v1.4.0** may be quoted only to say
  what changed between releases, never as results. The same holds for any
  "v2.0.0 approximation" computed from v1.4.0 results.
* Everything produced by the **legacy driver** (`results/`, `results_hashed/`,
  `results_reco/iri*`, `stats/`, `stats_iri*`, `REPORT.md`, `phases_report.md`)
  is superseded and must not be cited. Its known defects:
  * the ground truth was re-derived by a regex over harvest folders, not read
    from the release (a post-hoc MANIFEST filter then left 298 of 442 gated
    GitHub ontologies, not the released view);
  * one 70/30 split at seed 13 (23 Paper & Repository and 89 GitHub test
    ontologies), with ontologies of one repository on both sides of the split:
    56 of the 89 GitHub test ontologies had a same-repository sibling in
    training, and CF (Jaccard) reached MAP 0.991 on those against 0.748 on the
    rest (review item M10);
  * up to v1.4.0 the attached pattern file was the shortest library file whose
    text mentioned the pattern IRI, so 284 of the 893 GitHub pairs of v1.4.0
    were measured on a substitute (all 18 `cpannotationschema` pairs are really
    `bag.owl`), and the documentation-only recommenders were built from those
    files;
  * significance was tested with ontologies as independent units and without a
    multiple-comparison correction.

## 2. Scope limits that apply to the v2.1.0 numbers

| Limit | Detail |
|---|---|
| **Paper & Repository is small** | v2.1.0 has 36 gated ontologies in 23 CV groups (v2.0.0: 35 in 22; v1.4.0: 51 in 26). With g non-tied groups, all in one direction, the exact two-sided sign test cannot go below 2^(1−g), and Holm multiplies the smallest p of the family of 10 by 10, so a comparison needs at least 9 non-tied groups to pass (`reco_power.csv`). There, "not shown" is a statement about power, not evidence of no difference. Quote the group count from `reco_headline.csv` and the power statement with any Paper & Repository result. |
| **Groups are approximations** | GitHub groups are repositories merged by near-duplicate files; Paper & Repository groups are curated families (`groups/noOBO_families.csv`, with the basis per row). Forks that change more than 10 % of their entities and tokens stay in different groups. |
| **What the mask removes** | `query` masking removes from the test ontology every term that is pattern vocabulary by the patterns' own IRIs: the entity IRIs of the library and attached pattern files, and the namespaces of the patterns' ontology IRIs. Words a domain ontology shares with a pattern by chance (a local class named `Role`, say) remain: they are the ontology's own terms. A host whose own ontology IRI lies on ontologydesignpatterns.org keeps its own vocabulary. The `none` mask is a sensitivity check, not a headline. |
| **Empty texts** | An ontology made only of pattern vocabulary has an empty text under `query` (`run.json`, `mask.n_empty_after_mask`). Doc2Vec and embedding retrieval then return the random baseline's ranking for that ontology and repeat; the CF rows fall back to their popularity tie-breaker. |
| **Doc2Vec is a re-implementation** | The `doc2vec` row is a gensim re-implementation of ODPReco's content-matching idea, given the dataset's own catalogue and the patterns' documentation; it is not ODPReco's output. It is trained, per fold, on the training ontologies' texts (unlabelled) plus the pattern documents, each document being its token set in alphabetical order (PV-DM sees alphabetical neighbours, not word order). Give no causal story for its score unless a test supports it. |
| **The family was fixed after a v1.4.0 preview** | The protocol, including the comparison "popularity vs embedding retrieval", was fixed after the v1.4.0 preview and before the v2.0.0 run. Say so. `make_stats.py --family without-popularity-vs-retrieval` shows the family without that comparison. |
| **The ODPReco jar was not run at scale** | `tools/run_odpreco_eval.py` exists; there are no results from it. |
| **Legacy backends** | `llm.py`, `fusion.py`, `finetune.py` and `run_phases.py` have not been ported to the grouped protocol; nothing they produced may be cited. |

## 3. How a comparison may be stated

From `reco_paired_tests.csv` of the v2.1.0 run:

* **Finding** (`verdict` `a>b` or `a<b`; `both_tests_holm = yes`): the
  Holm-adjusted group sign test and the unadjusted 95 % cluster CI, pointing
  the same way. That is, the 95 % cluster-bootstrap CI of the mean per-ontology
  delta excludes zero on the side where most non-tied groups lie, and the exact
  sign test over CV groups, Holm-adjusted within the fixed family of 10, has
  p < 0.05. `a>b` means the first-named method is better, `a<b` that it is
  significantly worse. State the delta, the CI, the group win/loss/tie count
  and the adjusted p.
* **Directional**: the CI excludes zero but the group sign test does not reach
  the adjusted threshold, or the reverse, or the two point in opposite
  directions. State both tests and say the rule is not met.
* **No difference shown**: neither test. Do not rank the two methods.

The ontology-level CI and sign test (raw and Holm) are reported only to show
how much the unit of analysis matters; they are never the rule.

What is reported where (PROTOCOL.md, section 5):

* **Headline**: view `all`, mask `query`, group unit. Report its verdicts as
  computed, whatever they are.
* **Secondary**, labelled as such: the `content` view, with `nodul` as its
  sensitivity check; the `none` mask.
* **Descriptive only**, never with a verdict: the DUL split
  (`reco_dul_split.csv`; its strata are defined by the outcome, so a ranking
  that merely demotes DUL "wins" one stratum and "loses" the other), the share
  of top-10 lists that contain DUL (`reco_dul_rank.csv`), and any CF − random
  figure (not in the family; popularity vs random is the tested equivalent).
* **"The reuse data beats the documentation"** may be claimed only from the
  comparisons of the reuse-matrix rows with *both* documentation rows (Doc2Vec
  and embedding retrieval), not from Doc2Vec alone.

Absolute values: MAP and P@1 with the cluster CI, with n and the number of
groups (`reco_headline.csv`, `table_uc2.tex`).

## 4. Claims from earlier drafts that must not be repeated

| Claim | Why not |
|---|---|
| Any number from the legacy single split (CF-Jaccard 0.863 vs Doc2Vec 0.058 on 89 GitHub test ontologies; 0.426 vs 0.026 on 23 Paper & Repository ones; "+0.805 MAP", "83 wins to 3") | Superseded; see section 1. |
| Any verdict of the v1.4.0 preview ("CF (embedding) is significantly below popularity", "on Paper & Repository only popularity − Doc2Vec meets the rule", "CF helps on the non-DUL half") | v1.4.0 verdicts; some do not survive even an approximation of v2.0.0. Write the UC2 text from the v2.0.0 `make_stats.py` output. |
| "The recommendation code applies its own overlap test, stricter than G5, so 298 of 442 ontologies enter the split" | The loader reads the released view; the population is exactly the gated set. |
| "Doc2Vec was trained over the whole gated corpus" | It is trained per fold, on the training ontologies' texts and the pattern documents. |
| "A dataset-derived catalogue beats ODPReco's fixed 73-ODP catalogue by +55 %" | Was not significant in the legacy run (delta +0.071, CI [-0.089, +0.218], sign test p = 0.189) and is not part of the grouped protocol. |
| "LLM reranking improves recommendation", "embeddinggemma CF is best (MAP 0.458)", "in-context CF reaches MAP 0.559" | Legacy backends, n = 8 or 5, or no per-ontology results archived. |
| Any number attributed to **ODPReco itself** | The jar was not run at scale. Write "a re-implementation of ODPReco's content-matching approach scores ...". |

### Catalogue coverage numbers

`pattern_catalog_map.json` (stem to ODPReco catalogue ODP) is a union across both
datasets of an earlier stem vocabulary: 38 of 74 stems (51 %) map to an ODPReco
catalogue entry. It is not a per-dataset figure, and the per-dataset ceilings in
`DRAWBACKS.md` (about 39 % of GitHub stems, 29 % of Paper & Repository stems)
come from the original analysis. Recompute both against the v2.0.0 catalogue
before citing them.

## 5. Open items

Done in the grouped protocol: the GitHub dataset is evaluated in full; repeated
grouped cross-validation replaces the single split; the unit of every verdict
is the group; Holm corrects, on the exact p-values, for a fixed family of 10
comparisons; the protocol is frozen and checked by every run.

Still open:

1. Run the real ODPReco jar on at least a sample.
2. Port or retire the legacy LLM, fusion and fine-tuning backends.
