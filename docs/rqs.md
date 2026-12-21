# Research questions

All figures are for dataset **v2.1.0**, over the ontologies that pass the quality
gate (the `*-reuse` views): 640 GitHub, 36 Paper &amp; Repository, 8 DOS-DP.
They are the numbers of the paper, read from the tables in [`pipeline/out/rq_v2.1.0/`](https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/tree/main/pipeline/out/rq_v2.1.0), which
`pipeline/run_rq_stats.py` writes ([how to re-run it](reproduce.md#research-questions)).
The three datasets are never pooled: they were found in different ways and
differ in size by two orders of magnitude.

## RQ1 · How widespread is reuse?

An ontology *reuses* a pattern when it contains at least one of the pattern's
entities (an IRI of the pattern file); it reuses it *completely* when it contains
all of them. *Patt.* under Complete counts the distinct patterns reused in full;
a threshold column counts the ontologies whose best-covered pattern reaches it.

| Dataset | Onto. | Patt. | Complete onto. | Complete patt. | Mean patt./onto. | ≥10% | ≥30% | ≥50% | ≥70% | ≥90% | 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GitHub** | 640 | 48 | 72 | 23 | 1.48 | 387 (60.47%) | 285 (44.53%) | 158 (24.69%) | 87 (13.59%) | 73 (11.41%) | 72 (11.25%) |
| **Paper &amp; Repository** | 36 | 24 | 2 | 2 | 1.67 | 24 (66.67%) | 11 (30.56%) | 9 (25.00%) | 4 (11.11%) | 3 (8.33%) | 2 (5.56%) |
| **DOS-DP** | 8 | 420 | 8 | 290 | 94.75 | 8 (100.00%) | 8 (100.00%) | 8 (100.00%) | 8 (100.00%) | 8 (100.00%) | 8 (100.00%) |

<div id="odp-thresholds" class="odp-viz" data-src="data/thresholds.json"></div>

Reuse falls away as the coverage threshold rises: partial reuse is the norm and
complete reuse the exception, except in DOS-DP, where templates are instantiated
in full by construction.

### Coverage per ontology–pattern pair

Coverage is the share of the *pattern's* entities that the ontology contains.

| Dataset | Pairs | Mean coverage | Median coverage | Complete pairs | Mean reused entities | Median reused entities |
|---|---:|---:|---:|---:|---:|---:|
| **GitHub** | 944 | 33.23% | 33.33% | 87 (9.22%) | 5.38 | 2 |
| **Paper &amp; Repository** | 60 | 27.25% | 18.01% | 2 (3.33%) | 9.07 | 4 |
| **DOS-DP** | 758 | 94.19% | 100.00% | 620 (81.79%) | 234.59 | 39 |

### How much of an ontology the patterns account for

*Beyond* is the share of an ontology's entities that are in no pattern it reuses:
per ontology (median, mean) and over all entities of the dataset together (pooled).

| Dataset | Ontologies | Median beyond | Mean beyond | Pooled beyond | Mean entities | Mean reused | Mean own |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GitHub** | 640 | 91.67% | 86.75% | 91.60% | 87.9 | 7.4 | 80.5 |
| **Paper &amp; Repository** | 36 | 85.67% | 78.67% | 87.96% | 115.6 | 13.9 | 101.7 |
| **DOS-DP** | 8 | 79.02% | 78.25% | 74.08% | 53172.5 | 13780.5 | 39392.0 |

### Most reused patterns

The ten most reused patterns of each human-authored dataset (ties at the tenth
place included), with the number and share of ontologies that reuse each.
DUL is a foundational ontology rather than a content pattern; for many
ontologies it is the only pattern they reuse.

| Pattern | GitHub (n = 640) | Paper &amp; Repository (n = 36) |
|---|---:|---:|
| `DUL` | 304 (47.5%) | 18 (50.0%) |
| `agentrole` | 99 (15.5%) | — |
| `situation` | 62 (9.7%) | 3 (8.3%) |
| `collectionentity` | 48 (7.5%) | — |
| `objectrole` | 43 (6.7%) | — |
| `partof` | 37 (5.8%) | — |
| `participation` | 35 (5.5%) | 3 (8.3%) |
| `sequence` | 34 (5.3%) | — |
| `timeinterval` | 30 (4.7%) | 3 (8.3%) |
| `timeindexedsituation` | 25 (3.9%) | 3 (8.3%) |
| `actorODP` | — | 4 (11.1%) |
| `resourceODP` | — | 4 (11.1%) |
| `processODP` | — | 3 (8.3%) |
| `IOLite` | — | 2 (5.6%) |
| `list` | — | 2 (5.6%) |

<div id="odp-toppat" class="odp-viz" data-src="data/top_patterns.json"></div>

## RQ2 · In which structural roles are reused entities used?

The unit is one reused entity of one ontology. For each unit we record which of
seven roles it takes, where *p* is the pattern entity and *h* an entity of the
ontology that belongs to no pattern it reuses: *subclass of pattern*
(*h* `rdfs:subClassOf` *p*), *superclass of pattern* (*p* `rdfs:subClassOf` *h* or a
class expression), the same two under `rdfs:subPropertyOf`, *used as property*
(*p* is the predicate of a statement between host entities), *in restriction*
(*p* is the property or filler of an `owl:Restriction`) and *equivalence*. A
statement between two pattern entities does not count, since the pattern itself
may have made it. The roles overlap.

*micro*: share of all the dataset's units; *macro*: mean per-ontology share;
*n>0*: ontologies in which the role occurs; *top*: share of the role's units
supplied by the single largest contributor. DOS-DP is reported micro only.
Units: 4,728 GitHub, 501 Paper &amp;
Repository, 110,244 DOS-DP.

| Role | GitHub micro | macro | n>0 | top | P&amp;R micro | macro | n>0 | top | DOS-DP micro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| subclass of pattern | 28.51% | 44.22% | 448 | 1.41% | 21.96% | 42.90% | 31 | 10.00% | 30.36% |
| superclass of pattern | 2.14% | 2.85% | 51 | 10.89% | 2.20% | 2.11% | 6 | 54.55% | 20.74% |
| subproperty of pattern | 11.10% | 9.04% | 141 | 3.62% | 8.98% | 7.49% | 13 | 26.67% | 0.02% |
| superproperty of pattern | 2.37% | 0.75% | 18 | 32.14% | 0.00% | 0.00% | 0 | — | 0.03% |
| used as property | 5.65% | 7.48% | 98 | 5.62% | 0.80% | 1.85% | 1 | 100.00% | 0.00% |
| in restriction | 19.97% | 15.79% | 209 | 2.44% | 17.56% | 20.08% | 17 | 22.73% | 12.58% |
| equivalence | 5.56% | 6.80% | 69 | 12.93% | 7.19% | 9.17% | 5 | 72.22% | 1.09% |
| **any role** | 67.17% | 79.43% | 583 | — | 55.29% | 80.03% | 35 | — | 49.28% |
| **by name only** | 32.83% | 20.57% | 270 | — | 44.71% | 19.97% | 19 | — | 50.72% |

<div id="odp-forms" class="odp-viz" data-src="data/forms.json"></div>

### Imports

A pair *imports* its pattern when one of the ontology's `owl:imports` IRIs equals
the pattern file's ontology or version IRI (after normalising scheme, a leading
`www.`, a trailing `#` or `/` and the `.owl` suffix). Imports are measured only;
they never count as reuse.

| Dataset | Pairs importing their pattern | Ontologies importing a reused pattern | Ontologies with any import | Ontologies importing a library namespace |
|---|---:|---:|---:|---:|
| **GitHub** | 261 / 944 (27.65%) | 181 / 640 (28.28%) | 344 | 206 |
| **Paper &amp; Repository** | 32 / 60 (53.33%) | 22 / 36 (61.11%) | 32 | 17 |
| **DOS-DP** | 0 / 758 (0.00%) | 0 / 8 (0.00%) | 0 | 0 |

### Statements between pattern entities

Units that would take a role only through statements between two pattern
entities (removed by the rule above), and those whose only such statements are
copied verbatim from a reused pattern file.

| Dataset | Units | Removed by the partner rule | Copied verbatim only | Ontologies with verbatim-only units |
|---|---:|---:|---:|---:|
| **GitHub** | 4,728 | 360 (7.61%) | 243 (5.14%) | 22 |
| **Paper &amp; Repository** | 501 | 83 (16.57%) | 37 (7.39%) | 2 |
| **DOS-DP** | 110,244 | 50,337 (45.66%) | 2,366 (2.15%) | 5 |

## RQ3 · Does an ontology use constructs beyond its patterns?

Each ontology file and each pattern file is loaded on its own with the OWL API
5.5.1, without following imports. An ontology's construct set is compared with
the union of those of its reused patterns, using the OWL API's own inclusion
between constructs (a full existential covers a limited one, a cardinality
restriction covers functionality, and so on). It *adds* constructs, uses the
*same*, uses *fewer*, or the two are *incomparable*. A group column gives the
share in which the ontology uses a construct of the group that the pattern side
neither uses nor covers. *Card.* cardinality, *Func.* functional properties,
*Bool.* intersection, union and complement, *Exist.*/*Univ.* existential and
universal restrictions, *Role* role hierarchy, inverse, transitive or complex
roles. *Beyond* is the median share of an ontology's entities in no reused
pattern (RQ1).

**Per ontology** (n: ontologies compared; every ontology counts once)

| Dataset | n | Adds | Same | Fewer | Incomp. | Card. | Func. | Bool. | Exist. | Univ. | Role | Beyond |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GitHub** | 626 | 16.93% | 1.28% | 41.21% | 40.58% | 14.54% | 9.58% | 26.68% | 24.76% | 5.27% | 26.20% | 91.67% |
| **Paper &amp; Repository** | 36 | 5.56% | 2.78% | 50.00% | 41.67% | 8.33% | 0.00% | 30.56% | 25.00% | 8.33% | 16.67% | 85.67% |
| **DOS-DP** | 8 | 87.50% | 0.00% | 0.00% | 12.50% | 62.50% | 75.00% | 100.00% | 0.00% | 62.50% | 87.50% | 79.02% |

<div id="odp-rq3" class="odp-viz" data-src="data/rq3.json"></div>

**Per ontology–pattern pair** (n: pairs compared, the pair's pattern in place of the union)

| Dataset | n | Adds | Same | Fewer | Incomp. | Card. | Func. | Bool. | Exist. | Univ. | Role | Beyond |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GitHub** | 924 | 25.11% | 1.08% | 28.14% | 45.67% | 21.00% | 14.18% | 43.94% | 39.72% | 15.91% | 44.26% | — |
| **Paper &amp; Repository** | 60 | 18.33% | 1.67% | 36.67% | 43.33% | 11.67% | 6.67% | 43.33% | 35.00% | 20.00% | 31.67% | — |
| **DOS-DP** | 758 | 89.18% | 0.00% | 0.00% | 10.82% | 58.97% | 83.25% | 100.00% | 0.00% | 61.21% | 89.05% | — |

Files the OWL API cannot load, or that exceed a time or memory limit, are
reported as failures, not dropped: an ontology is compared only when its file and
those of all its reused patterns were measured. On GitHub 14 ontology files could not be loaded, so 626 are compared.

### All twelve construct groups

Share of compared ontologies · share of compared pairs in which the ontology adds
a construct of the group.

| Group | GitHub | Paper &amp; Repository | DOS-DP |
|---|---:|---:|---:|
| Boolean (intersection, union, complement) | 26.68% · 43.94% | 30.56% · 43.33% | 100.00% · 100.00% |
| existential restrictions | 24.76% · 39.72% | 25.00% · 35.00% | 0.00% · 0.00% |
| universal restrictions | 5.27% · 15.91% | 8.33% · 20.00% | 62.50% · 61.21% |
| cardinality restrictions | 14.54% · 21.00% | 8.33% · 11.67% | 62.50% · 58.97% |
| functional properties | 9.58% · 14.18% | 0.00% · 6.67% | 75.00% · 83.25% |
| nominals | 18.05% · 22.19% | 25.00% · 21.67% | 25.00% · 1.19% |
| role hierarchy | 13.42% · 24.78% | 11.11% · 21.67% | 87.50% · 89.05% |
| inverse roles | 3.67% · 8.55% | 0.00% · 8.33% | 87.50% · 89.05% |
| transitive roles | 5.43% · 8.98% | 0.00% · 0.00% | 87.50% · 89.05% |
| complex roles | 12.14% · 25.11% | 8.33% · 18.33% | 87.50% · 89.05% |
| domain and range | 9.58% · 12.12% | 0.00% · 6.67% | 75.00% · 83.25% |
| datatypes | 21.57% · 27.81% | 5.56% · 8.33% | 0.00% · 0.00% |

### OWL 2 profiles

Profile membership ignores violations that only report an undeclared entity or
a relative IRI; *DL strict* counts every violation.

| Dataset | Files | n | Failed | EL | QL | RL | DL | DL strict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GitHub | ontologies | 626 | 14 | 17.73% | 21.57% | 18.69% | 70.29% | 25.72% |
| GitHub | distinct pattern files | 48 | 0 | 8.33% | 25.00% | 18.75% | 91.67% | 72.92% |
| Paper &amp; Repository | ontologies | 36 | 0 | 11.11% | 16.67% | 13.89% | 69.44% | 11.11% |
| Paper &amp; Repository | distinct pattern files | 37 | 0 | 2.70% | 8.11% | 16.22% | 91.89% | 56.76% |
| DOS-DP | ontologies | 8 | 0 | 0.00% | 0.00% | 0.00% | 100.00% | 100.00% |
| DOS-DP | distinct pattern files | 758 | 0 | 99.87% | 0.92% | 0.13% | 100.00% | 100.00% |

### DUL, the richer side

DUL, the most reused pattern and a foundational ontology, is the richer side of
most of its pairs:

| Dataset | Pairs with DUL compared | Adds | Same | Fewer | Incomparable |
|---|---:|---:|---:|---:|---:|
| GitHub | 300 | 3 | 7 | 241 | 49 |
| Paper &amp; Repository | 18 | 0 | 1 | 14 | 3 |

## The tables

Every RQ table, and the row-level files they are computed from, are in
[`pipeline/out/rq_v2.1.0/`](https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/tree/main/pipeline/out/rq_v2.1.0): `rq1_extent.csv`, `rq1_top_patterns.csv`, `coverage.csv`,
`beyond_pattern.csv`, `rq2_forms.csv` (both partner rules), `rq2_imports.csv`,
`rq2_copied_verbatim.csv`, `rq3_comparison.csv`, `rq3_groups.csv`,
`rq3_profiles.csv`, `rq3_pairs.csv` (every ontology–pattern pair with its
comparison and the constructs the ontology adds), `rq3_hosts.csv` and
`rq3_by_pattern.csv`. `pipeline/odpstats/CAVEATS.md` lists the caveats of the
measures.
