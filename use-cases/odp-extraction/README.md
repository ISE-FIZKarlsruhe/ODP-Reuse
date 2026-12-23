# Use case: automatic ODP extraction (UC1)

**Question this use case answers:** *can the ODP-Reuse dataset serve as ground
truth for recovering design patterns from ontologies automatically?*

Given an ontology and no knowledge of which patterns it reuses, an extraction
method must propose groups of entities that correspond to reused ODP instances.
The dataset supplies the answer key: for every ontology it records which pattern
entities are actually present. That makes extraction measurable rather than
arguable.

This is the second of two reusability demonstrations. The other is
[`../odp-recommendation/`](../odp-recommendation/), which uses the dataset as
*training signal* rather than as ground truth.

> **Read [`CAVEATS.md`](CAVEATS.md) before citing any number from this
> directory.** It is the citation gate. Paper numbers come from release
> v2.1.0 (`stats/uc1-v210/`) and the protocol below (CAVEATS §7). The v2.0.0
> scores (`stats/uc1-v200/`) are kept: their GitHub rows are identical to those
> of v2.1.0, and their Paper & Repository rows are over 35 hosts instead of 36.
> Numbers of v1.2.0 / v1.4.0 and of the legacy runners are for "what changed"
> only.

---

## What is here

```
use-cases/odp-extraction/
├── README.md                     this file
├── CAVEATS.md                    citation gate — what may and may not be cited
├── requirements.txt              Python dependencies
│
├── extractbench/                 the benchmark
│   ├── metrics.py                ARI with a "no pattern" block, CEAF-e,
│   │                             matched-pair F1 (as published / penalised)
│   ├── nulls.py                  seeded random partitions (same k, same sizes)
│   ├── stats.py                  bootstrap CIs (ontologies or groups), sign
│   │                             test over ontologies and over groups, Holm
│   ├── canonical.py              what the embedders see: entity-to-entity
│   │                             triples in one canonical order per corpus,
│   │                             opaque tokens
│   ├── runenv.py                 re-exec with PYTHONHASHSEED=0, one BLAS thread
│   ├── provenance.py             path-free metadata: inputs by name + SHA-256,
│   │                             commit + dirty flag + code digest; the
│   │                             machine-path checks
│   ├── owl2vec.py                ┐ vendored verbatim from PatternMiner so both
│   ├── rdf2vec.py                │ papers use byte-identical embedders
│   ├── _common.py                ┘
│   ├── asprino.py                Asprino et al. (K-CAP 2021) step 1, adapter
│   ├── lawrynowicz/              Ławrynowicz et al. (SWJ 2018), reimplemented
│   │   ├── axiom_trees.py        §4.2  ontology → forest of labelled trees
│   │   ├── treemine.py           §4.3–4.5  frequent induced unordered subtrees
│   │   ├── cfp.py                §4.6  maximal frequent itemsets → class frames
│   │   ├── support.py            §5.2  minimum support = 1% of the non-empty
│   │   │                         forests, rounded up
│   │   └── method.py             reading a mined pattern back onto an ontology
│   ├── structural.py             namespace / connected-components / degenerate
│   └── evaluate.py               the clustering grid (K-Means, HDBSCAN)
│
├── third_party/
│   └── conceptual_components/    Asprino et al.'s own step-1 code, vendored
│       └── PROVENANCE.md         upstream commit, blob hashes, every patch
│
├── tests/                        pytest suite of the protocol
├── benchmark/uc1/<release>/      the frozen ground truth (committed)
├── stats/uc1-v200/               the score tables of v2.0.0 (committed)
├── stats/uc1-v210/               the score tables of v2.1.0 (committed)
├── results/<run>/                raw per-ontology outputs: the v2.x runs are
│                                 not committed (pack_uc1.py archives them for
│                                 the GitHub release); results/iri/ holds the
│                                 v1.x outputs
└── tools/
    ├── make_gt.py                freeze the UC1 ground truth of a release
    ├── run_uc1.py                embedding grids: sharded, resumable, deterministic
    ├── run_method_eval.py        published methods + structural reference points
    ├── score_uc1.py              every number of the UC1 table
    ├── pack_uc1.py               the raw outputs as one deterministic tar.gz
    ├── uc1_precision_recall.py   the precision and recall behind each F1
    ├── law_sensitivity.py        Ławrynowicz rows: literals kept; patterns
    │                             split by the names they carry
    ├── verify_asprino_port.py    checks the vendored port against its own
    │                             authors' published output
    ├── run_extraction_eval.py    legacy (v1.x) embedding runner; still
    │                             imported by run_method_eval.py
    └── make_uc1_tables.py        legacy (v1.x) table builder
```

---

## The task (v2.0.0 protocol, review item M9)

**Input:** one host ontology, as an RDF graph. Nothing about its patterns.
A method that is fitted on a corpus, as Ławrynowicz et al.'s is, may also read
the other hosts of the population. No method may read a pattern file: the twin
keeps equal IRIs equal across ontologies and patterns, so intersecting the
hashed IRIs of a pattern file with those of a host would reproduce the ground
truth. Every committed row reads the hosts' main files only (`run_uc1.py`,
`run_method_eval.py`).

**Output:** a partition of the host's entities into groups, each group a
candidate pattern instance; any entity may be left in no group ("no pattern").

**Ground truth:** for each (host, pattern) pair of the release's
`views/<dataset>-reuse/pairs.csv`, the reused entities = host entities ∩
pattern entities. `tools/make_gt.py` freezes them as `gt_instances.jsonl` (one
line per pair, entity IRIs) and the entity universe of every host as
`gt_hosts.jsonl`, by calling `odpqual.gate.analyse_ontology` — the function the
quality gate runs — so an entity is exactly what the gate counts: WIDE
definition, annotation vocabularies stripped, `xsd:`/`rdf:`/`rdfs:`/`owl:`
built-ins excluded. Every pair's count is checked against the view's
`n_reused_entities` and every host against `MANIFEST.n_entities_wide`; any
disagreement is written to `gt_mismatches.csv` and fails the run.

A relative IRI is resolved against odpqual's fixed base
(`file:///odp-reuse/corpus/<dataset>/<id>/<file>`), never against the file's
location on the machine, so the ground truth is the same on every machine. A
`file:` IRI that still carries a machine path is refused: `make_gt.py` writes
only `gt_meta.json` and a redacted `gt_machine_paths.csv`, exits 1, and
`score_uc1.py` never scores such a ground truth. `gt_meta.json` names its
inputs by file name and SHA-256 and records the code (commit, dirty flag,
digest of the code files); it holds no local path, so the frozen ground truth
of a release is committed as written (`benchmark/uc1/<release>/`).

### Scoring

| metric | what it measures |
|---|---|
| **ARI** (primary) | adjusted Rand index over **all** host entities. Entities of no GT instance form one "no pattern" block; entities a method leaves unclustered (HDBSCAN noise, uncovered entities) form one predicted block; an entity in two instances or two predicted groups gets its own combined label. 0 = chance, 1 = exact. |
| CEAF-e F1 | entity-level CEAF (φ4 = 2\|g∩p\|/(\|g\|+\|p\|), optimal one-to-one alignment); P divides by the number of predicted groups, R by the number of GT instances |
| mF1 (as published) | Hungarian matching on 1 − F1, mean F1 over the matched pairs only — the v1.x metric, kept for continuity |
| mF1 (penalised) | the same matching, with every unmatched group and unmatched instance counted as 0 |

The as-published mF1 rewards over-segmentation: one entity per group scores
`2/(|g|+1)` on every hit and its many unmatched groups cost nothing, so
"singletons" beats every method under it. ARI and the penalised mF1 do not.

Every metric is computed **per ontology**; a table cell is the mean over
ontologies.

### Rows of the table

| row | what it is |
|---|---|
| One cluster, Singletons | the degenerate partitions |
| Connected components, Namespace grouping | structural reference points |
| Asprino et al. (step 1), Ławrynowicz et al. (axiom patterns / class frames) | the two published methods (below) |
| `law_ap:support4`, `law_cfp:support4` | sensitivity rows: Ławrynowicz et al. mined at an absolute support of 4 ontologies instead of the paper's rule (below); in `summary.csv` and `paired.csv` only, never in the LaTeX table |
| `OWL2Vec*-style` / `RDF2Vec-style` + K-Means / HDBSCAN | embedding baselines, grid configuration chosen by **silhouette** (K-Means k = 2..10, HDBSCAN min_cluster_size ∈ {2, 3, 5}); never touches the ground truth |
| `:random_k` | uniform random partition into the same number of groups, mean of 20 seeded draws |
| `:random_sizes` | the method's own labels shuffled over the entities (same group sizes, same noise) |
| `:oracle` | per ontology and per metric, the best grid configuration **against the ground truth** — an upper bound, not an achievable score |
| `:grid_null` | per ontology, the best of the grid after shuffling every configuration's labels, mean of 20 draws — what the oracle's selection alone buys |

The embedders are walks + Word2Vec in the style of OWL2Vec\* and RDF2Vec, not
those systems: they see the graph structure only (below), never labels,
comments or IRI strings. Name them "OWL2Vec\*-style" and "RDF2Vec-style".

Two views are scored: **all** GT instances, and **≥3**: only instances of at
least three entities count, the entities of smaller instances become "no
pattern", and an ontology without such an instance leaves that view (v2.0.0:
311 of 640 GitHub and 24 of 35 Paper & Repo hosts stay).

### Statistics

Means carry 95% percentile bootstrap intervals (10,000 resamples) over
ontologies and over **repository groups**, whole groups resampled, because
ontologies of one repository are not independent. The groups are those of the
recommendation use case, `../odp-recommendation/groups/v2.0.0/groups.csv`, for
both datasets (GitHub: repositories, merged where near-duplicate files link
them; Paper & Repo: families), so the two use cases resample and test the same
units; `score_uc1.py` stops if a scored ontology has no group.

`paired.csv` holds every paired difference a − b over the ontologies both rows
scored: the mean, both intervals, wins/losses/ties over ontologies and over
groups, and two exact two-sided sign tests, over ontologies (`p_sign`) and over
groups, each group voting once with the sign of its mean difference
(`p_group`), each Holm-corrected within its family. **A difference is shown by
groups only**, by UC2's rule: `verdict` is set when the group interval excludes
0, the group votes point the same way and the Holm-adjusted group sign test is
below 0.05. The ontology-level test is kept as a contrast.

Holm families, one per variant × dataset × view × metric:

- `main`: each embedding row against its two random nulls, one cluster,
  singletons, connected components and the three published rows; each oracle
  against its silhouette selection and its grid null; the published rows and
  connected components against one another and against one cluster. These are
  the comparisons a reader of the table makes, the method-versus-method ones
  included (Asprino et al., Ławrynowicz et al., connected components, the best
  embedding; `best_embedding` names the embedding row with the highest mean in
  the cell). All four embedding rows are in the family, so it is fixed before
  any score is seen.
- `sensitivity`: `law_ap:support4 − law_ap` and `law_cfp:support4 − law_cfp`.
- `leakage` (`plain_minus_hashed.csv`): plain − hashed for every
  silhouette-selected and oracle embedding row (below).

### Which corpus

The **IRI-hashed twin is the headline**; the plain corpus is the sensitivity
check. On the plain corpus an entity's IRI namespace often names its pattern:
namespace grouping alone reached ARI 0.37–0.64 on the v1.4.0 preview, where no
content-based method exceeded 0.12.

**Namespace grouping on the twin scores ARI 0 by construction** wherever
namespaces are hashed. The twin replaces every IRI outside the protected
vocabularies by `http://www.mydata.org/<hash>`, so all hashed entities of a
host share one namespace; the method then returns one cluster, and ARI scores
one cluster 0. It can differ from 0 only on a host with entities in a
namespace the twin leaves readable: RDF, RDFS, OWL, XSD, XML and the
annotation namespaces (`hash_corpus.protected_prefixes`: dcterms, skos, foaf,
prov, schema, …; about 2.7% of the v1.4.0 ground-truth entity IRIs).
`namespace_twin.csv` reports the row on both corpora, per dataset and view:
the mean ARI on each, how many hashed hosts were left with one namespace, how
many kept readable namespaces, and their mean ARI. The plain-minus-hashed
difference of this row measures the namespace shortcut, not the method.

The readable namespaces do not reach the embedders: these read opaque tokens,
never an IRI, and on the twin an IRI left readable takes the place in the token
order that its hash would give it (next section).

`score_uc1.py` maps the plain ground truth through the twin's own hash
(`build_release.hash_iri` and `hash_corpus.protected_prefixes`, imported from
the pipeline) so both variants are scored against the same instances, and
`alignment.csv` shows, per ontology, that each run saw exactly the
ground-truth universe. Given both corpora's method predictions, `twin_check.csv`
compares the hashed predictions with the plain ones mapped through the hash.
Connected components and Ławrynowicz et al. must come out identical, because
the twin is a consistent renaming of the same graphs (review extra finding 4).
A difference is listed in `twin_check_differences.csv`, printed as a WARNING
and counted in `score_meta.json` (`twin_check.n_unexpected_differences`); it
flags a twin problem, such as a vocabulary hashed in one file and not in
another, or an order dependence in a method, and must be explained before any
number is read. Asprino et al.'s greedy modularity may break ties by node
order, and namespace grouping differs by construction.

### What the embedders see, and determinism

`run_uc1.py` passes the embedders `canonical.embedder_input(graph, entities)`:
the entity-to-entity triples of the annotation-stripped graph in the corpus's
**canonical order**, with every entity and predicate replaced by an opaque
token (`e17`, `p3`), and an empty label map. So no label, comment, literal,
IRI or namespace string reaches them, and the input does not depend on
rdflib's hash-ordered triple store — the source of the run-to-run differences
recorded in CAVEATS §6. The runner also
re-executes itself with `PYTHONHASHSEED=0` and one BLAS/OpenMP thread whatever
the caller's environment (`runenv.py`, which checks the *effective* hash seed,
so `python -I` is handled too); walks, Word2Vec and K-Means use the vendored
fixed seeds; the scorer's random draws are seeded from SHA-256 of their
identifiers. Two runs with different worker counts give byte-identical labels
and byte-identical score files (tests/test_run_uc1.py,
tests/test_score_uc1.py).

**One token order per corpus, and no repeated-order runs** (review C-2). The
tokens are numbered in one canonical order per corpus
(`canonical.order_key`): the sorted IRIs on the plain corpus; the sorted
hashes on the twin, where an IRI the twin left readable sorts where its hash
would, so the input is exactly that of a fully hashed graph. The plain and
hashed inputs are the same graph under a renaming, so an embedding row differs
between the two corpora only through the order of its tokens.

- On the twin, the order is that of SHA-1 hashes, unrelated to pattern
  membership. Its effect on one ontology's score is noise, independent across
  ontologies, so the bootstrap intervals of the one hashed run already contain
  it. On the full v1.4.0 population it is at most 0.006 ARI (1.96 standard
  errors of a mean) on GitHub and 0.025 on Paper & Repo.
- The plain order is not such a replicate. Sorted IRIs give the entities of
  one namespace consecutive tokens and the walks start in that order, so the
  plain order can carry a namespace, which often names the pattern, to the
  embedders. `plain_minus_hashed.csv` therefore reports plain − hashed for
  every embedding row as a **test of order-borne namespace leakage** (Holm
  family `leakage`), and plain is never averaged into the headline. The
  method rows are listed beside it with what to expect: 0 for connected
  components and Ławrynowicz et al., about 0 for Asprino et al., and > 0 by
  construction for namespace grouping.

### Failures and abstentions

Nothing is dropped. Every ontology of the population gets an output record;
a failure is written into it (`no_ontology_file`, `parse_error: …`,
`no_entities`, `too_many_entities: …`, an embedder's `out_of_memory` or
exception) and listed in `run_meta.json`. The scorer counts a method that
produced nothing for an ontology as predicting "no pattern", keeps it in the
denominator and reports `n_abstained` beside every mean.

**The ground truth must be the release's** (review C-3). `score_uc1.py` reads
`gt_meta.json` first and stops (exit 1) unless it says
`consistent_with_view: true`. It also stops if a host of the ground truth has
an entity universe but no instance, and records `n_hosts_without_gt` in
`score_meta.json`. Neither can happen when the ground truth and the release
were built from the same code and corpus (the gate's G5 drops a host without
ground truth), so the remedy is to rebuild the ground truth, never to score
around it. `--allow-inconsistent-gt` scores a preview anyway and says so in
`score_meta.json`; a ground truth refused for machine paths is never scored.

### Why DOS-DP is not part of UC1

The DOS-DP portion is excluded from UC1, not just reported separately:

1. its ontologies are generated from the patterns (each pattern's fillers are
   written into the ontology), so the reuse is present by construction and
   recovering it measures nothing about the method;
2. it has 8 hosts, too few for a per-ontology mean with an interval;
3. its hosts are ~550 times larger at the median (v2.0.0: 31,213 WIDE
   entities, maximum 193,638, against a median of 57 and a maximum of 848 for
   GitHub and Paper & Repo): recovering a ten-entity instance among them is a
   different task, and the walk-based embedders need hours and more memory
   than the protocol's budget per host.

`make_gt.py` and `run_uc1.py` default to `--datasets github noOBO`.

---

## The two published methods

The resource exists because {Ł}awrynowicz et al. and Asprino et al. both report
that no reference dataset of confirmed pattern reuse was available to score
against. Both are run here.

| | source | what is run | what is **not** run |
|---|---|---|---|
| **Asprino et al.** (K-CAP 2021) | the authors' own code, vendored | step 1: intensional graph → greedy modularity communities, recursively refined below average density | steps 2–7, which cluster communities *across* ontologies into a corpus-level catalogue. That is a different output from the one this benchmark scores, and needs a self-built UKB binary and a 1.6 GB Framester jar. |
| **{Ł}awrynowicz et al.** (SWJ 2018) | reimplemented — the published FF-SLEUTH URL (`bitbucket.org/leolod/jsleuth`) no longer serves it (HTTP 404 in August 2026, HTTP 410 in December 2026) | axiom-tree encoding, frequent unordered **induced** subtree mining over a family of forests (σ = 1% of the non-empty forests, rounded up: the paper's rule), maximality + axiom-operator filters, propositionalisation, maximal frequent itemsets (σ_CF=4) | decoding to Manchester syntax with variable completion — cosmetic here, since it does not change which entities a pattern matches |

Never write "Asprino et al. scores X"; write "Asprino et al. (step 1)". The port's
fidelity is checked, not asserted: `tools/verify_asprino_port.py` re-runs it on
the authors' Conference corpus and reproduces 423 communities against their
published 419, 6 of 16 ontologies exactly.

Turning either method's output into a set of entities is a reading this
benchmark fixes and neither paper does; `extractbench/lawrynowicz/method.py`
states it, and both readings are computed and released.

**Ławrynowicz et al.'s minimum support is the paper's rule** (review C-1).
The paper mines at "a minimal support of 4 forests (i.e., 1% of 331 non-empty
forests)" (SWJ 2018, §5.2): the published rule is 1% of the non-empty forests,
and 4 is what it gave on that corpus. `run_method_eval.py` applies the rule to
the population it fits (`--law-min-support-pct 1`,
`extractbench/lawrynowicz/support.py`) and records the percentage, the forest
counts and the resulting support in `lawrynowicz_mining_stats.json`. On v1.4.0
the rule gives 7 (668 non-empty forests of 685). v2.0.0 has 675 hosts, so it
gives 7 for any count of non-empty forests from 601 to 675; the run records
the value. The justification is fidelity to the paper's wording, not a score.

The size cap of 12 is an implementation guard, not a published parameter (the
paper sets none; 2–12 is the range it observed). `lawrynowicz_mining_stats.json`
records `hit_max_size` and `cap_binds`, and the runner prints a WARNING when the
cap binds; report it if it ever does. At support 7 it does not bind on v1.4.0:
2,035 frequent and 1,118 maximal subtrees, the largest of 11 nodes, a 13 s fit
and a 0.5 GB peak.

**Support 4 is a labelled sensitivity row only** (`--law-min-support 4
--row-suffix :support4` writes `law_ap:support4` and `law_cfp:support4`). At
support 4 the v1.4.0 fit finds 166,973 frequent subtrees, the cap binds on
62,447 of the 67,860 maximal ones, and mining takes 296 s and peaks at
~3.4 GB, the memory peak of the whole protocol (the miner already releases
every non-maximal pattern once the next level is known; output unchanged,
`tests/test_treemine_memory.py`). On the full v1.4.0 population, axiom
patterns then score ARI 0.051 on GitHub against 0.092 at support 7, level with
Asprino et al. (step 1, 0.046) and connected components (0.038). The support
decides how the two published methods compare, which is why the paper's rule
is used and support 4 is shown beside it.

**The forests are built after the literals are removed.** `run_method_eval.py`
builds the axiom forests from `strip_annotations(graph)`
(`pipeline/odpqual/entities.py`), which removes every triple whose object is a
literal. The number of a cardinality restriction, a literal `hasValue` filler
and the facets of a datatype restriction are such triples, so these parts of an
axiom are not encoded, whereas the paper encodes them. `tools/law_sensitivity.py`
measures the deviation on v2.1.0 (`stats/uc1-v210/law_literals.csv`): with the
forests built from the parsed graph there are 33,859 axiom trees instead of
31,478 and 418 axiom patterns instead of 380, the size cap of 12 binds on 8
subtrees, and the mean ARI of the axiom patterns falls from 0.101 to 0.094 on
GitHub (−0.007 [−0.015, −0.002] over groups; 196 of 638 hosts change) and from
0.090 to 0.083 on Paper & Repository. They still score above connected
components on GitHub (+0.060 [+0.026, +0.089]). The committed rows are the run
as it was: cite them with this deviation.

**The axiom patterns score through names that recur.** The mined patterns keep
entity IRIs, support is counted across the corpus, and the twin keeps equal
IRIs equal across files, so a pattern that names an entity several hosts reuse
can be frequent for that reason. `tools/law_sensitivity.py` splits the 380 axiom
patterns of the run (`stats/uc1-v210/law_names.csv`): the 172 that name an
entity of some host's ground-truth instance reach a mean ARI of 0.179 [0.147,
0.214] on GitHub when read back on their own, and the other 208 reach −0.006
[−0.017, 0.005] (0.171 and −0.004 on Paper & Repository). The split uses the
ground truth, so it is a diagnostic and not a method. What it shows is that the
row recognises reused entities by their recurrence across the corpus; it does
not show that instances are recovered from structure alone.

Near-duplicate files can still make a subtree frequent: in v2.0.0, 18 GitHub
repositories hold at least 7 kept hosts each (243 hosts), so one repository
can reach the support on its own (CAVEATS §7).

The quality gate and the dataset registry live in [`../../pipeline/`](../../pipeline/),
not here, because the two use cases and the RQ statistics must agree on them. The
tools add `pipeline/` to `sys.path` automatically.

---

## Install

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r use-cases/odp-extraction/requirements.txt
```

`gensim` imports `scipy.linalg.triu`, removed in scipy ≥ 1.12. The embedders call
`_common.scipy_triu_patch()` before importing gensim, so any version works.
`psutil` (optional) adds peak memory to the run records; `pytest` runs the tests.

No GPU is required; everything runs on CPU.

---

## Run the v2.0.0 protocol

The corpus files are third-party downloads: run the tools with `python -I`
(they re-execute themselves with the pinned environment). On Windows give the
corpora as **short links** (`C:\odp200\plain`, `C:\odp200\hashed`): the tools
make paths absolute but never resolve links, and skip nothing silently, but the
OS refuses paths past 260 characters.

```bash
cd use-cases/odp-extraction
REL=../../release-iri              # v2.0.0 release: MANIFEST.csv, views/
PLAIN=C:/odp200/plain              # link -> v2.0.0 corpus (github/, noOBO/)
HASHED=C:/odp200/hashed            # link -> its IRI-hashed twin
GT=benchmark/uc1/v2.0.0            # committed
GROUPS=../odp-recommendation/groups/v2.0.0/groups.csv   # UC2's groups
RAW=results/uc1-v2.0.0-raw.tar.gz  # attached to the GitHub release v2.0.0

# 1. rebuild the ground truth and compare it with the committed one in $GT
#    (exit 1 on any disagreement with the release, or on a file: IRI that
#    carries a machine path). Two GitHub hosts keep such IRIs and are left out
#    ($GT/excluded_hosts.csv); --ids limits the run to the committed population.
python -I tools/make_gt.py --release $REL --corpus-root $PLAIN \
    --ids $GT/population_ids.txt --out gt-check

# 2. embedding grids, both corpora, resumable (re-run the same command after
#    an interruption; add --retry-errors to redo failures); ~170 MB per worker
python -I tools/run_uc1.py --population $GT/gt_hosts.jsonl \
    --corpus-root $HASHED --variant hashed --out results/uc1-v200-hashed --workers 4
python -I tools/run_uc1.py --population $GT/gt_hosts.jsonl \
    --corpus-root $PLAIN --variant plain --out results/uc1-v200-plain --workers 4

# 3. published methods + structural reference points, one process at a time;
#    Ławrynowicz et al. at the paper's rule (1% of the non-empty forests)
python -I tools/run_method_eval.py --manifest $REL/MANIFEST.csv \
    --data-root $HASHED --corpus-layout release --datasets github noOBO \
    --subset reuse --emit-predictions --corpus-name hashed \
    --out results/uc1-v200-methods-hashed
python -I tools/run_method_eval.py --manifest $REL/MANIFEST.csv \
    --data-root $PLAIN --corpus-layout release --datasets github noOBO \
    --subset reuse --emit-predictions --corpus-name plain \
    --out results/uc1-v200-methods-plain

# 3b. the support-4 sensitivity rows, headline corpus (~3.5 GB peak: alone)
python -I tools/run_method_eval.py --manifest $REL/MANIFEST.csv \
    --data-root $HASHED --corpus-layout release --datasets github noOBO \
    --subset reuse --emit-predictions --corpus-name hashed \
    --methods law_ap law_cfp --law-min-support 4 --row-suffix :support4 \
    --out results/uc1-v200-methods-hashed-support4

# 4. the raw per-ontology outputs as one deterministic archive
python -I tools/pack_uc1.py --out $RAW \
    --run hashed=results/uc1-v200-hashed --run plain=results/uc1-v200-plain \
    --methods hashed=results/uc1-v200-methods-hashed \
    --methods plain=results/uc1-v200-methods-plain \
    --methods hashed=results/uc1-v200-methods-hashed-support4

# 5. every number of the table
python -I tools/score_uc1.py --gt $GT --groups $GROUPS \
    --run hashed=results/uc1-v200-hashed --run plain=results/uc1-v200-plain \
    --methods hashed=results/uc1-v200-methods-hashed/predictions.jsonl \
    --methods hashed=results/uc1-v200-methods-hashed-support4/predictions.jsonl \
    --methods plain=results/uc1-v200-methods-plain/predictions.jsonl \
    --raw-archive $RAW --out stats/uc1-v200 --workers 4
```

Before reading any number, check `stats/uc1-v200/score_meta.json`:
`gt.consistent` true, `n_hosts_without_gt`, `n_missing_run_record`,
`n_run_errors`, `n_universe_mismatch` and
`twin_check.n_unexpected_differences` all 0; `code.dirty` false (commit the
code before the runs; a dirty run is marked, and its `code_sha256` still pins
the files used). In `results/uc1-v200-methods-*/lawrynowicz_mining_stats.json`:
`support_rule` `pct` with `min_support` = ⌈1% of `n_nonempty_forests`⌉ (7
expected; `absolute` and 4 in the sensitivity run), and `cap_binds` false.

Several machines: give each `--shard i --n-shards N` (same `--out` on a shared
disk, or copy the `onto/` folders together before scoring).

**What is committed, what is archived** (review C-4). Committed:
`benchmark/uc1/v2.0.0/` (the frozen ground truth) and `stats/uc1-v200/` (every
file `score_uc1.py` writes), and the same for v2.1.0 (`benchmark/uc1/v2.1.0/`,
`stats/uc1-v210/`). Their metadata name inputs by file name and SHA-256, never
by a local path. Attached to the GitHub release of the version, with its
`.sha256` file (`uc1-v2.0.0-raw.tar.gz` to v2.0.0, `uc1-v2.1.0-raw.tar.gz` to
v2.1.0; the Zenodo records hold the dataset only): the tar.gz of
`pack_uc1.py`, holding both `run_uc1.py` trees and the
`run_method_eval.py` outputs (predictions without the one-cluster and
singleton partitions, which the scorer builds itself; run metadata; mining
statistics), with `pack_meta.json` and `SHA256SUMS` inside. `score_meta.json`
records the archive's SHA-256, `pack_meta.json` the digest of every run tree
and the hash of every scored predictions file, so each archived file can be
tied to the number it produced. The archive is byte-identical when rebuilt
from the same outputs: members sorted, fixed times and owners, a gzip header
without name or time. Packing refuses any machine path in any packed text.

Cost, measured on v1.4.0 (8 logical CPUs): `make_gt.py` 5 min for 685
ontologies; `run_uc1.py` 97 s wall for 36 ontologies (3,256 entities, 513
CPU-s, ≤ 170 MB per worker), extrapolated to ~9,500 CPU-s per corpus for a
population of v2.0.0's size (60,403 entities), i.e. ~30 min on 8 workers or
~50 min on 4; `run_method_eval.py` ~33 CPU-min on one core, 28 of them loading
with Asprino et al.'s step 1 (at support 4 the fit added 5 min and a 3.5 GB
peak; at the 1% rule it takes 13 s and 0.5 GB); `score_uc1.py` ~1.3 CPU-s per
ontology and variant plus the bootstraps; `pack_uc1.py` seconds.

### Outputs of `score_uc1.py`

| file | content |
|---|---|
| `per_ontology.csv` | every (variant, dataset, view, ontology, row): the four metrics, groups predicted, GT instances, entities, chosen configuration, abstained |
| `summary.csv` | per cell: n, mean, bootstrap CI over ontologies and over groups, n_groups, n_abstained |
| `paired.csv` | paired differences by Holm family (`main`, `sensitivity`): mean, both CIs, wins/losses/ties over ontologies and over groups, both sign tests with their Holm p, `direction`, `verdict`, `best_embedding` |
| `oracle.csv` | silhouette vs oracle (the gap, with CI) and oracle vs best-of-grid null |
| `alignment.csv` | per (variant, ontology): GT universe vs the run's entities, run errors |
| `plain_minus_hashed.csv` | with both corpora: plain − hashed per row with the statistics of `paired.csv`; Holm family `leakage` for the embedding rows, the expected value beside every method row |
| `twin_check.csv`, `twin_check_differences.csv` | with both corpora's predictions: per dataset and method, hashed predictions against the plain ones mapped through the hash, and every ontology where they differ |
| `namespace_twin.csv` | with both corpora: namespace grouping on each, and why the twin scores it 0 |
| `table8_<variant>_<view>.tex` | the LaTeX table (no sensitivity rows) |
| `score_meta.json` | inputs by name and SHA-256 (ground truth, run-tree digests, predictions, groups, raw archive), the code state, the ground-truth check, `n_hosts_without_gt`, counts (missing records, run errors, universe mismatches, twin-check differences) |

`make_gt.py` writes `gt_instances.jsonl`, `gt_hosts.jsonl`,
`gt_mismatches.csv` and `gt_meta.json` (only `gt_meta.json` and
`gt_machine_paths.csv` when it refuses); `run_uc1.py` writes one JSON per
ontology under `onto/<dataset>/` (entity universe, every grid configuration's
labels and silhouette, timings) and `run_meta.json`; `run_method_eval.py`
writes `predictions.jsonl`, `run_meta.json`, `lawrynowicz_mining_stats.json`,
`methods_skipped.csv` and the legacy matched-F1 files.

### v2.1.0: the two checks that are not 0, and three supplementary tables

`stats/uc1-v210/score_meta.json` (and `stats/uc1-v200/`) has
`n_universe_mismatch` 4 and `twin_check.n_unexpected_differences` 4. Both have
one cause and are expected. The hashed twin leaves out every statement that
uses an IRI of the annotation schema CPANN (`CHANGELOG.md`, v2.0.0). Three
GitHub hosts and one Paper & Repository host use `cpann:hasComponent` as an
entity, so on the twin each of them has one entity fewer than its ground-truth
universe (`alignment.csv`: 20 of 21 entities three times, 337 of 338 once), and
connected components give one block fewer there (`twin_check_differences.csv`:
1 against 2 blocks three times, 13 against 14 once). The entity counts as "no
pattern" for every row on the twin. The effect is at most one entity in 4 of
the 674 hosts.

Three tables are computed after the scores, from the same raw outputs:

| file | tool | content |
|---|---|---|
| `precision_recall.csv`, `precision_recall_meta.json` | `tools/uc1_precision_recall.py` | the precision and recall behind the three F1 of every row except the oracle and grid-null rows: matched-pair precision and recall with unmatched blocks and instances counted (`mp_penalised`, `mr_penalised`, each with its interval over groups), the same over the matched pairs alone, and CEAF-e precision and recall. A row that predicts no block in an ontology scores 0 there (`n_no_block`). The tool first reproduces `per_ontology.csv` from the raw archive and writes nothing unless the largest difference is 0. |
| `law_literals.csv` | `tools/law_sensitivity.py` | the Ławrynowicz rows with the literals kept in the axiom forests, against the run (above) |
| `law_names.csv` | `tools/law_sensitivity.py` | the axiom patterns split by whether they name an entity of a ground-truth instance (above) |

```bash
RAW210=results/uc1-v2.1.0-raw.tar.gz   # attached to the GitHub release v2.1.0
python -I tools/uc1_precision_recall.py --raw $RAW210 --workers 4
python -I tools/law_sensitivity.py --corpus-zip <corpus zip of v2.1.0> --raw $RAW210
```

Precision and recall are descriptive: no paired test is run on them.
`law_sensitivity.py` reads each host's main file from the corpus zip, checks
its SHA-256 against the run record, and refuses to write anything unless it
reproduces the archived mining statistics, all 1,348 archived predictions and
the committed ARI of both rows; `law_sensitivity_meta.json` records the check
and the code state.

---

## Tests

```bash
python -m pytest use-cases/odp-extraction/tests -q
```

Hand-computed metric values, the null models, the bootstrap, the group sign
test and Holm, the ground-truth freeze against a release (and its refusal of
machine paths), the scorer's refusal of an inconsistent ground truth, UC2's
groups, the Holm families, the plain-minus-hashed, twin and namespace reports,
the Ławrynowicz support rule, determinism across hash seeds and worker counts,
the canonical token order of each corpus, resuming, sharding, linked corpus
roots, the embedders' input, path-free metadata, the archive's determinism,
the miner's memory release, the precision and recall table (its check against
the committed scores) and the Ławrynowicz sensitivity tool (the literal
encoding, the name split and its replication check).

---

## Legacy protocol (v1.x)

`tools/run_extraction_eval.py` and `tools/make_uc1_tables.py` produced the
v1.x tables: matched-pair F1 over matched pairs only, the oracle/silhouette
pair per configuration, the embedders fed rdflib's store order (so runs were
not reproducible per ontology, CAVEATS §6).

**They do not reproduce v1.x in this tree** (review C-6).
`run_extraction_eval.py` calls the working tree's `odpqual`, which since
v2.0.0 resolves relative IRIs against a fixed base and no longer counts the
`xsd:`/`rdf:`/`rdfs:`/`owl:` built-ins as entities, so its entity sets differ
from those of v1.x; and its per-ontology results never reproduced anyway. To
reproduce a v1.x number, check out that release's tag (`v1.2.0`, `v1.3.0`,
`v1.4.0`) and run the runner there; to cite one, read it from the committed
outputs (`results/iri/rq5_per_ontology.jsonl`, which `make_uc1_tables.py`
renders). Both are kept, marked legacy, because `run_method_eval.py` and six
other tools still import `ground_truth` and `load_population` from
`run_extraction_eval.py`.

Two v1.2.0 observations under the old metric explain the new protocol: one
entity per cluster beat every method (F1 0.644 GitHub, 0.487 Paper & Repo),
and namespace grouping reached 0.886 on the plain corpus but 0.234 on the
anonymised twin.

---

## Relation to the released dataset

Ground truth here is recomputed from the ontology and pattern files with
`pipeline/odpqual/` — the gate's own code — and checked against the
`pairs.csv` shipped in the release, pair by pair. Three conventions are not
optional if you want comparable numbers: entity sets use the **WIDE**
definition, **annotation vocabularies are stripped** from both the ontology
and the pattern before comparison, and the **`xsd:`/`rdf:`/`rdfs:`/`owl:`
built-ins are not entities**. All three are implemented in that one package,
and both use cases plus the RQ statistics import it, so no two parts of this
repository can disagree about what an entity is.
