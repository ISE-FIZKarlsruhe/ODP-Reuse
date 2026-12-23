# CAVEATS — what may and may not be cited from this use case

The citation gate for the automatic-ODP-extraction use case, in the same form as
`PROVENANCE.md` in the PatternMiner repository and `CAVEATS.md` in the
recommendation use case. **If a claim is not listed as citable below, it must not
appear in a paper, table or slide.**

---

## 1. The single most important constraint

**Every previously published F1 for this task is an oracle upper bound, not an
achievable score.**

PatternMiner selects the clustering hyper-parameters per ontology — `k` for
K-Means, `min_cluster_size` for HDBSCAN, linkage, fuzziness — by argmax of macro
entity-F1 **computed against the ground truth**
(`rq_0_cache/rich_eval.py:312/392`, `rq_3_clustering/src/clusterers.py:72`). The
selection step consults the labels the method is then scored on. There is no
unsupervised model-selection path anywhere in that codebase except `rq_4`'s
silhouette sweep.

The obvious concern is whether `k` was simply pinned to `|GT|`. It was not --
but the entire grid was chosen by the ground truth, which is a stronger form of
the same problem.

Consequences for writing:

- Any `oracle_*` figure must be labelled an upper bound. Acceptable phrasing:
  *"with clustering hyper-parameters selected per ontology against the ground
  truth (an upper bound)"*.
- The `unsup_*` figures are the achievable numbers and should carry the argument.
- `oracle_gap_f1` should be reported, because quantifying the gap is a
  contribution in itself.
- **Do not** compare a published `oracle` figure from prior work against an
  `unsup` figure here as if they were the same measurement.

---

## 2. Population caveats

| Caveat | Detail |
|---|---|
| **The complete-reuse subset is now small** | The quality gate removes ontologies that are themselves copies of patterns (14 of the previously published 49) and byte-identical duplicates. What remains per portion is single-digit. A benchmark claim cannot rest on it; use `--subset reuse` as the primary population and report complete-reuse as a strict sub-analysis. |
| **DOS-DP is not part of UC1** | Its "pattern files" are per-ontology fills generated from the host's own rows, so every instance is present by construction; there are 8 hosts (no interval is meaningful); and they are about 550 times larger at the median (v2.0.0: 31,213 WIDE entities, maximum 193,638, against a median of 57 and a maximum of 848 for GitHub and Paper & Repo). `make_gt.py` and `run_uc1.py` default to `--datasets github noOBO`. Never pool DOS-DP with the others. The one-ontology `cl` attempt in `results/iri/rq5_per_ontology.jsonl` is not citable. |
| **The corpus is a snapshot** | Discovery queried live APIs. Re-harvesting will not reproduce it; use the archived deposition. |
| **Embedding-stage limit** | `run_uc1.py --max-entities` (default 5,000) never binds on GitHub or Paper & Repo (largest v2.0.0 host: 848 entities). An ontology the runner cannot embed is kept in the denominator and scored as predicting no pattern (`abstained` in `per_ontology.csv`); check `n_abstained` in `summary.csv` before reporting a mean. |

---

## 3. Report the denominators, always

In the v2.0.0 protocol every row of `summary.csv` is computed over the same
ontologies (the frozen population of `gt_hosts.jsonl` with at least one
instance in the view), because a method that produces nothing is scored as
abstaining instead of being dropped; `n` and `n_abstained` are in every row.
The legacy `rq5_results.csv` carries `n_ontologies` per (dataset, method,
clusterer), and these can differ between methods, because an embedder may fail
on an ontology another handles. **A mean without its denominator is not
citable.** If two legacy methods are compared, either restrict to their common
ontologies or state both *n* values.

This is the same defect PatternMiner's `leaderboard_fair.csv` guards against with
its `n_ont_all` / `n_ont_common` split — where `n_ont_all` ranges 394–580 across
methods, making `mean_f1_all` non-comparable and only `mean_f1_common` (n=361)
meaningful.

---

## 4. What must never be claimed

| Claim | Why not |
|---|---|
| *"OWL2Vec\* is the best embedding method for ODP extraction."* | This was concluded from a two-method comparison. On PatternMiner's PROVENANCE-cleared 361-ontology common set, OWL2Vec\* ranks **11 of 45** and RDF2Vec **17 of 45**; region-based methods (`elbe`, `el_embeddings`, `box2el`) lead. The two-method conclusion does not survive a wider field. |
| Any absolute F1 from `PatternMiner/main_results.csv` | It contains `learned_mlp`, which trains on the ground truth of the ontology it is scored on — an oracle, not a method. PROVENANCE marks it not citable. |
| A DOS-DP number produced by the *old* pipeline | DOS-DP is entirely absent from `PatternMiner/aggregates/` (zero rows; no OBO dataset label in any CSV). The paper's DOS-DP row came from a retired run and cannot be regenerated from current artifacts. Re-run it or drop it — do not carry the old number forward. |
| A pooled figure across all three portions | See DOS-DP above. |

---

## 5. Statistical practice

`tools/score_uc1.py` implements the three points below for v2.0.0, with the
decision rule of the recommendation use case (UC2). Every mean carries a 95%
bootstrap interval over ontologies and over repository groups, whole groups
resampled (ontologies of one repository are not independent); the groups are
UC2's (`../odp-recommendation/groups/v2.0.0/groups.csv`) for both datasets.
`paired.csv` holds every paired difference with both intervals, an exact sign
test over ontologies and one over groups (each group votes once), each
Holm-adjusted within its family. **Cite a difference only when its `verdict`
is set**: the group interval excludes zero, the group votes point the same
way, and the Holm-adjusted group sign test is below 0.05. A sentence comparing
two methods (Asprino et al., Ławrynowicz et al., connected components, the
best embedding) needs that pair's row of the `main` family; all of them are
there. The legacy outputs (`results/iri*`) are point estimates. Before making
a comparative claim from them:

1. Compute a **paired** per-ontology difference, not a difference of means — the
   ontologies vary enormously in difficulty. `recobench.stats.paired_delta` in the
   recommendation use case does this and can be reused directly.
2. Report a bootstrap CI and an exact sign test, and call a difference
   significant only when the CI excludes zero **and** the sign test agrees.
3. Correct for multiple comparisons (Holm–Bonferroni) once more than a handful of
   pairs are reported.

For reference, in the recommendation use case three of five plausible-looking
point-estimate gaps did **not** survive this treatment. Expect the same here.

---

## 6. Reproducibility

Seeds are fixed: embedders `seed=42`, K-Means `random_state=42`. The manifest is
the population definition — record which `MANIFEST.csv` a result came from, since
re-gating with different thresholds changes the population.

> **CORRECTION (2026-08-04).** This section previously claimed that "re-running
> on the same corpus and manifest reproduces the same numbers". **That is true
> in aggregate and false per ontology** for the legacy runner
> `tools/run_extraction_eval.py`, which did not pin `PYTHONHASHSEED`.
>
> Measured consequence, comparing runs under different hash seeds:
>
> | | |
> |---|---|
> | aggregate macro-averaged F₁ per cell | reproduces to within **0.007** (GitHub; up to 0.025 on the 51 Paper & Repo ontologies) |
> | ontologies whose selected config changes | **31–66%** |
> | ontologies moving more than 0.10 F₁ | **3–31%** |
> | mean change in chosen cluster count | 0.5–3.1 clusters |

> **CORRECTION (2026-12-08): the mechanism.** The 2026-08-04 note blamed
> gensim's `hashfxn=hash`. That is wrong for the gensim in use (4.4): initial
> vectors come from `numpy.random.default_rng(seed)`, and `hashfxn` is used
> only by the deprecated `seeded_vector`. Given the same sentences, Word2Vec
> returns identical vectors under different hash seeds, and a deterministic
> `hashfxn` would not have changed anything. The drift comes from **rdflib**:
> its in-memory store yields `for s, p, o in graph` out of hash-ordered
> containers, so the triple order — and with it every adjacency list, every
> random walk and every embedding — changes with `PYTHONHASHSEED`. Both facts
> are pinned by `tests/test_determinism.py`
> (`test_rdflib_iteration_order_depends_on_the_hash_salt`,
> `test_word2vec_is_stable_across_hash_salts_for_fixed_sentences`).
>
> **Fix, in `tools/run_uc1.py` (the v2.0.0 runner):**
> 1. the embedders receive `extractbench/canonical.embedder_input`: the
>    entity-to-entity triples in one canonical order per corpus (§7), every
>    term replaced by an opaque token. Embeddings are then identical across hash seeds
>    (`test_embeddings_are_identical_across_hash_salts`), and no IRI, label or
>    namespace string reaches an embedder;
> 2. every runner (`run_uc1.py`, `run_method_eval.py`) re-executes itself with
>    `PYTHONHASHSEED=0` and `OMP/MKL/OPENBLAS_NUM_THREADS=1`
>    (`extractbench/runenv.py`), checking the *effective* hash seed — `python
>    -I` ignores `PYTHONHASHSEED` — and records it in `run_meta.json`. The hash
>    seed still matters for Asprino et al.'s community detection and the
>    Lawrynowicz forest, which iterate rdflib stores;
> 3. every grid configuration is persisted with its labels and silhouette, so
>    cluster counts, sizes, noise and every metric are read off the outputs,
>    never recovered by re-running.
>
> **What this licenses.** With `run_uc1.py`, per-ontology results reproduce
> exactly — on the 36-ontology v1.4.0 preview two runs (8 and 3 workers, each
> started from `python -I`) wrote identical labels for 36/36 ontologies and
> `score_uc1.py` wrote byte-identical files from them — so per-ontology
> paired tests are reported (`score_uc1.py`, `paired.csv`). The legacy runner and its `results/iri*` outputs (v1.2.0) are
> unchanged and keep the old caveat: aggregate figures only.

---

## 7. The v2.0.0 protocol (review item M9)

The published matched-pair F₁ (`evaluate.match_and_score`) ignores every
unmatched cluster and every unmatched instance and is averaged per ontology, so
one entity per cluster beat every embedding configuration (0.637 against 0.321
on v1.2.0 GitHub). From v2.0.0 on, UC1 is scored by `tools/score_uc1.py` on the
frozen ground truth of `tools/make_gt.py`:

| Rule | Detail |
|---|---|
| **The task** | Partition *all* WIDE entities of a host into pattern instances and "no pattern". The universe is `gt_hosts.jsonl`; an entity a method leaves unclustered (HDBSCAN noise, an uncovered entity) is its "no pattern" answer. |
| **Primary metric: ARI** | Adjusted Rand index over all host entities, ground truth with one "no pattern" block. Chance-corrected: one cluster and singletons score 0 by construction, random partitions ≈ 0. |
| **Secondary metrics** | CEAF-e F₁ (extra clusters cost precision, missed instances cost recall). The legacy matched-pair F₁ only **next to** its penalised version (unmatched clusters and instances count 0) — never alone. |
| **Reference rows are part of the result** | One cluster, singletons, a k-matched random partition per configuration, connected components, namespace grouping, Asprino et al. (step 1), Ławrynowicz et al. (axiom patterns, class frames). A configuration that does not beat its k-matched random partition (paired CI and Holm-adjusted sign test) has not been shown to extract anything. |
| **Oracle** | Best grid configuration per ontology against the ground truth: an upper bound, reported with its gap to silhouette selection **and** with the best-of-grid random null. An oracle that does not beat that null is explained by choosing the best of a grid. |
| **Two views** | All instances, and instances of ≥ 3 entities (ontologies without one leave that view; entities of dropped instances become "no pattern"). |
| **Corpus** | The IRI-hashed twin is the headline; the plain corpus is a sensitivity check. The embedders see opaque tokens either way (§6), so the difference between the two is the token order only. Namespace grouping is the one row that reads IRI strings: its plain score measures the namespace shortcut, and on the twin it scores ARI 0 **by construction** wherever namespaces are hashed (every hashed IRI has the namespace `http://www.mydata.org/`, so the method returns one cluster). It departs from 0 only on hosts with entities in a namespace the twin leaves readable (RDF, RDFS, OWL, XSD, XML, the annotation namespaces). `namespace_twin.csv` gives both corpora; never present the twin's 0 as a finding about the method. |
| **The twin's readable namespaces** | The twin leaves the annotation namespaces readable (dcterms, skos, foaf, prov, schema, …; about 2.7% of the v1.4.0 ground-truth entity IRIs), and its hash is unsalted SHA-1, so a guessed IRI can be matched. Neither reaches the embedders: they read opaque tokens, and on the twin a readable IRI takes the place in the token order that its hash would give it (`canonical.order_key`), so their input is that of a fully hashed graph. |
| **Twin check** | Connected components and Ławrynowicz et al. must give identical predictions on both corpora once the plain ones are mapped through the hash (`twin_check.csv`). A difference (`twin_check.n_unexpected_differences` in `score_meta.json`, the ontologies in `twin_check_differences.csv`) is a twin problem or an order dependence, to be explained before any number of either corpus is cited. In v2.0.0 and v2.1.0 the count is 4 and is explained, together with `n_universe_mismatch` 4: the twin leaves out every statement that uses a CPANN IRI, so four hosts that use `cpann:hasComponent` as an entity have one entity fewer on the twin, and connected components one block fewer (README, "v2.1.0: the two checks that are not 0"). |
| **Names** | The adapters are structural walk embedders: write "OWL2Vec*-style" and "RDF2Vec-style" walks, not OWL2Vec* or RDF2Vec — no lexical walks, no OWL axiom projection, blank nodes (so restrictions) never enter a walk. Both draw the next step uniformly among the neighbours (the vendored `rdf2vec.py` docstring says "biased"; the file is kept verbatim). |
| **Population** | The release's `views/github-reuse` and `views/noOBO-reuse` (v2.0.0: 640 GitHub and 35 Paper & Repo hosts; ≥3 view: 311 and 24); `make_gt.py` fails unless every pair's entity count equals the view's `n_reused_entities`. DOS-DP is excluded (§2). |
| **Ground truth = release** | `score_uc1.py` refuses a ground truth whose `gt_meta.json` is not `consistent_with_view: true`, or that has a host without an instance (`n_hosts_without_gt` in `score_meta.json`). Rebuild it with `make_gt.py` from the release and the corpus the methods ran on; never exclude hosts to make it pass. A score made with `--allow-inconsistent-gt` (a preview) is not citable. |
| **Token order** | One canonical order per corpus, no repeated-order runs (review C-2). On the twin the order is that of SHA-1 hashes, unrelated to pattern membership: its effect is noise, independent across ontologies, so it is inside the bootstrap intervals of the one hashed run (full v1.4.0 population: at most 0.006 ARI on a GitHub mean and 0.025 on a Paper & Repo mean, as 1.96 standard errors). The plain order is the sorted IRIs, so the entities of one namespace get consecutive tokens: plain is **not** a second order replicate and is never averaged into the headline. `plain_minus_hashed.csv` (Holm family `leakage`) tests whether the plain order carries namespace information to the embedders. The "0.075 ARI order floor" of the 36-ontology preview was a difference of two means over 8 Paper & Repo ontologies, not an order effect: do not cite it. |
| **Ławrynowicz et al.: the support** | Minimum support = ⌈1% of the non-empty forests of the fitted population⌉, the paper's rule ("4 forests (i.e., 1% of 331 non-empty forests)", SWJ 2018 §5.2): 7 on v1.4.0, recomputed for v2.0.0 and recorded in `lawrynowicz_mining_stats.json`. The size cap of 12 is an implementation guard (the paper sets none); `cap_binds` must be false, and a run where it binds must say so. Support 4 appears only as the labelled sensitivity rows `law_ap:support4` / `law_cfp:support4` (family `sensitivity`), never as the method's score: at support 4 the cap binds on most maximal patterns (v1.4.0: 62,447 of 67,860). |
| **Ławrynowicz et al.: near-duplicates** | Support counts ontologies, and one repository can hold several near-duplicate ontologies: in v2.0.0, 18 GitHub repositories hold at least 7 kept hosts each (243 hosts), so one repository can make a subtree frequent on its own. |
| **Ławrynowicz et al. is fitted on the corpus** | Its patterns are mined across all ontologies of the run, so its numbers are citable only from a run over the whole population, never from a subset run such as a preview (whose support must be given as an absolute number, because 1% of a few forests is below 2). |
| **Ławrynowicz et al.: literals** | The forests are built after `strip_annotations` removed every triple with a literal object, so cardinality numbers, literal `hasValue` fillers and datatype facets are not encoded, whereas the paper encodes them. Say so when citing the rows. With the literals kept (`law_literals.csv`, `tools/law_sensitivity.py`) the axiom patterns score ARI 0.094 instead of 0.101 on GitHub and still exceed connected components (+0.060 [+0.026, +0.089]). |
| **Ławrynowicz et al.: names** | The axiom patterns keep entity IRIs, and the twin keeps equal IRIs equal across files. Read back alone, the 172 axiom patterns that name an entity of a ground-truth instance reach ARI 0.179 on GitHub, the other 208 reach −0.006 (`law_names.csv`). The row therefore shows that reused entities can be recognised by their recurrence across the corpus. Never cite it as recovery of instances from structure alone. |
| **Inputs** | A method reads the host it is scored on and, if it is fitted on a corpus, the other hosts of the population. It never reads a pattern file: intersecting the hashed IRIs of a pattern file with those of a host reproduces the ground truth. |
| **Precision and recall** | `precision_recall.csv` (`tools/uc1_precision_recall.py`) gives the precision and recall behind each F₁. They are descriptive: no paired test is run on them, and a row that predicts no block in an ontology scores precision 0 there (`n_no_block`). |
| **Groups and verdicts** | The intervals and the verdict use UC2's repository groups (§5). Without `--groups` there is no verdict, and no comparison is citable. |
| **Provenance** | Cite only numbers whose `score_meta.json` records a clean code state (`code.dirty` false) or whose `code_sha256` matches the committed code, the committed ground truth's SHA-256 values, and the raw archive's SHA-256 (`raw_archive`). |
| **Scope of a claim** | A mean is citable with its `n`, `n_abstained`, the corpus variant, the view and the release version, and only from release v2.1.0 (or v2.0.0, whose GitHub rows are identical); v1.2.0 and v1.4.0 numbers are cited only as "what changed". The 36-ontology v1.4.0 preview that tested this protocol and the 25-ontology v2.0.0 preview are not citable. |
