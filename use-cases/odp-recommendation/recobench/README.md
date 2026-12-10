# recobench — a held-out ODP-recommender benchmark

`recobench` answers the two questions in this use-case with one evaluation
harness and swappable recommender backends:

* **Thread 1 — does using the released reuse matrix help?** Compare recommenders
  that use the GitHub / Paper & Repository reuse pairs against ones that see
  nothing or only the patterns' documentation.
* **Thread 2 — a new open-source-LLM ODP recommender.** Embedding retrieval and
  embedding-based collaborative filtering (scored on the grouped protocol), and
  local-LLM (Qwen via Ollama) rerank / generation (legacy driver only; not
  ported to the grouped protocol).

The grouped benchmark (`run.py` release mode, `release.py`, `features.py`,
`library.py`, `groups.py`, `protocol.py`, `stats.py`) reads the population and the
ground truth from a published release, so they are the released view by
construction. `../PROTOCOL.md` fixes the protocol (frozen before the v2.0.0
run; every release-mode run checks its sha256 against `../PROTOCOL.sha256`
and stops if they differ) and `../README.md` documents it. The legacy loaders
(`core.load_dataset`, vendored helpers in `_shared_utils.py`) are used only by
`--legacy-loader`.

## Problem setup

A **recommendation** is a ranked list of ODP **stems** (e.g. `dul`, `agentrole`,
`partof`). The **ground truth** for an ontology is its released reuse pairs
(`views/<dataset>-reuse/pairs.csv`, `n_reused_entities > 0`). At test time a
recommender sees only the ontology's own terms (pattern vocabulary masked in the
headline setting), never its reused patterns — i.e. realistic cold start.

## Protocols

* Release mode (default): grouped 5-fold cross-validation repeated 5 times over
  the frozen groups of the release (`../groups/v2.0.0/groups.csv`: repository /
  family groups merged by near-duplicates), with a published fold file
  (`protocol.py`, `groups.py`). The catalogue is every released stem.
* `--legacy-loader --protocol loo|split`: the old leave-one-out and single
  split over harvest folders; superseded, kept to reproduce old numbers.

## Metrics (`core.ranking_metrics`)

Macro-averaged over test ontologies (each ontology's value is its mean over the
CV repeats): `precision@k`, `recall@k`, `f1@k`, `hits@k` (k ∈ {1,3,5,10}), `MRR`,
`MAP`, `nDCG@k`, `R-precision`. Every test is on **MAP** (`../PROTOCOL.md`);
P@1, R@10, nDCG@10 and MRR are descriptive.

## Backends

The first six are the release-mode backends (`run.py --backends`, names as in
`../PROTOCOL.md`); the rest are legacy and not part of the protocol.

| module | backend | idea | reuse matrix |
|---|---|---|---|
| `baselines` | `random` | shuffle catalog (floor) | no |
| `baselines` | `popularity` | rank by train reuse frequency | yes |
| `baselines` | `cf_jaccard` | CF: patterns of the most term-similar (Jaccard) train ontologies | yes |
| `content` | `embed_knn` | CF with sentence-embedding ontology similarity | yes |
| `content` | `embed_item` | embedding retrieval: embed ontology vs each pattern document, cosine (catalog-swappable: dataset **or** ODPReco's fixed catalog) | no |
| `content` | `doc2vec` | gensim re-implementation of ODPReco's Doc2Vec idea: PV-DM trained, per fold, on the training texts (unlabelled) and the pattern documents, each a token set in alphabetical order | no |
| `llm` | `llm_rerank` | embedding-CF shortlist → Qwen reranks | yes |
| `llm` | `llm_generative` | Qwen picks from a bounded ODP menu (RAG) | yes |
| `llm` | `llm_pointwise` | Qwen scores each shortlisted ODP 0–3 (Phase 1) | yes |
| `llm` | `llm_fewshot_rerank` | rerank with reuse examples of similar ontologies = in-context CF (Phase 2) | yes |
| `llm` | `SelfConsistentRecommender` | aggregate several stochastic runs by Borda count (Phase 2) | yes |
| `fusion` | `RRFusion` | unsupervised reciprocal-rank fusion of several backends (Phase 4) | yes |
| `fusion` | `FusionRecommender` | learning-to-rank over CF/embedding/popularity features (Phase 4) | yes |

Embeddings come from `--embspec st:<model>` (sentence-transformers, default
`all-MiniLM-L6-v2`, CPU, fast) or `--embspec ollama:<model>` (e.g.
`embeddinggemma`). The LLM backends use local Ollama (`qwen2.5:7b-instruct`).

## Improvement phases (legacy: `run_phases`, `stats`, `fusion`, `finetune`)

The `run_phases` driver runs on the legacy loader only; nothing it produces is
part of the protocol or may be cited (`../CAVEATS.md`). It evaluates five
improvement directions and writes
`results_reco/phases_<dataset>/phases_report.md`:

| phase | module | what it does |
|---|---|---|
| 0 trustworthy eval | `stats` | bootstrap confidence intervals + paired significance tests (bootstrap + sign test) over the stored roster — no new runs needed |
| 1 better embedder | `content` (`--embspecs`) + `llm.LLMPointwiseScorer` | swap the embedding model; LLM-as-scorer |
| 2 hybrid LLM | `llm.LLMFewShotRerank`, `SelfConsistentRecommender` | in-context CF (few-shot with similar ontologies' reuse), self-consistency |
| 4 fusion | `fusion.RRFusion` / `FusionRecommender` | combine signals (unsupervised RRF; learned LTR) |
| 5 fine-tuning | `finetune` | contrastive domain-adaptation of the embedder on the reuse signal (train ontologies only), then re-evaluate the embedding backends |

```bash
python -m recobench.run_phases --phases 0 4 5              # CPU-fast, no LLM
python -m recobench.run_phases --phases 1 --embspecs st:all-MiniLM-L6-v2 ollama:embeddinggemma
python -m recobench.run_phases --phases 1 2 --llm-sample 8 # Qwen backends (slow, CPU)
```

Note: the Ollama models (`qwen2.5:7b-instruct`, `embeddinggemma`) must be pulled
(`ollama pull ...`); Ollama evicts models, so re-pull if `ollama list` is empty.

## Run it

```bash
cd use-cases/odp-recommendation

# the grouped benchmark (see ../README.md for the full v2.0.0 commands):
python -m recobench.run --release ../../release-iri --corpus <corpus> \
    --dataset github --expect-n <n> --verify-sha --groups groups/v2.0.0/groups.csv \
    --library odpa=<ODPA checkout> --library manchester=<checkout> \
    --library dos-dp=<checkout> --library industrial=<checkout> \
    --views all,content,nodul --search-set ../../MultiSource/report/github.csv --out <out>
python tools/make_stats.py --results <out>
python tools/make_table.py --stats-dir <out>/stats

# legacy driver (superseded; reproduces old numbers only):
python -m recobench.run --legacy-loader --dataset noOBO --protocol loo --fixed-catalog
```

Release-mode outputs land in `<out>/<dataset>/`: `run.json`, `pattern_map.csv`,
`groups.csv`, `near_duplicates.csv`, `folds_<release>.csv` and
`<view>/<mask>/<backend>.json` (summary + per-ontology rows). Library parses,
ontology features and embeddings are cached by content hash under
`--cache-dir`.

## Dependencies

`numpy`, `scipy`, `rdflib`, `sentence-transformers` + `torch`, `gensim`
(Doc2Vec; a scipy-`triu` shim is applied automatically); the legacy LLM backends
also need `ollama` with `qwen2.5:7b-instruct` + `embeddinggemma` pulled. No GPU
required; no network needed once models are cached.

See [`../DRAWBACKS.md`](../DRAWBACKS.md) for the ODPReco critique and
[`../CAVEATS.md`](../CAVEATS.md) for which numbers may be cited.
