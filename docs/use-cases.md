# Use cases

Two demonstrations that the dataset can be used, not only described. The
numbering is the paper's: **UC1** uses the dataset as *ground truth* for
extracting pattern instances, **UC2** as *training signal* for recommending
patterns. Both run on dataset v2.1.0, on the ontologies the gate keeps; DOS-DP
is not part of either (its templates are generated, and its ontologies have a median of 31,213 entities, the mean of the two middle ones). How to re-run
both: [Reproduce](reproduce.md#use-cases).

## UC1 · Automatic ODP extraction

**Task.** Given an ontology, a method partitions all of its entities into
blocks, each meant to be one pattern instance, plus a "no pattern" block. The
ground truth of an ontology–pattern pair is the set of the pattern's entities the
ontology reuses. Methods read the **hashed twin** of the corpus, in which no
namespace reveals a pattern; the plain corpus is a sensitivity check. UC1 leaves out two GitHub ontologies because some of their entity IRIs are `file:` IRIs that carry a local path.

**Metrics.** The primary metric is the adjusted Rand index (ARI) over all
entities, which scores a random partition at about zero. Secondary: the
entity-based CEAF F₁, and the matched F₁ of earlier work, once with unmatched
blocks and instances scored as zero (*mF₁*) and once as published (unmatched
blocks ignored, which rewards many small blocks). Intervals are 95% bootstrap
intervals over **groups** (repositories, or curated project families, merged
when two of their ontologies are near-duplicates): 197
groups on GitHub, 23 in Paper &amp; Repository. A paired
difference is a finding only when the interval over groups and the exact sign
test over groups (Holm-corrected) point the same way.

**Rows.** Embedding rows choose their configuration per ontology by silhouette,
without the ground truth. Each is followed by a random partition with the same
block count, one with the same block sizes, the *oracle* (the best grid
configuration chosen with the ground truth, an upper bound) and the best of as
many random partitions, which shows what the oracle's selection alone buys.
*Blocks / ontology* is the mean number of predicted blocks.

### GitHub (n = 638)

| Row | ARI [95% CI over groups] | CEAF F₁ | mF₁ | mF₁ (published) | Blocks / ontology |
|---|---:|---:|---:|---:|---:|
| one block | 0.000 [0.000, 0.000] | 0.177 | 0.173 | 0.193 | 1.00 |
| one block per entity | 0.006 [0.001, 0.013] | 0.070 | 0.040 | 0.619 | 87.90 |
| connected components | 0.034 [0.012, 0.059] | 0.144 | 0.123 | 0.250 | 6.49 |
| namespace grouping | −0.012 [−0.018, −0.007] | 0.168 | 0.160 | 0.192 | 1.57 |
| Asprino et al. (step 1) | 0.043 [0.025, 0.059] | 0.088 | 0.067 | 0.241 | 12.85 |
| Ławrynowicz et al. (axiom patterns) | 0.101 [0.083, 0.117] | 0.133 | 0.107 | 0.233 | 5.76 |
| Ławrynowicz et al. (class frames) | 0.001 [−0.002, 0.005] | 0.013 | 0.011 | 0.017 | 0.40 |
| **OWL2Vec*-style + K-Means** | 0.005 [−0.003, 0.012] | 0.141 | 0.105 | 0.258 | 3.23 |
| &nbsp;&nbsp;↳ random, same block count | 0.001 [−0.001, 0.002] | 0.142 | 0.106 | 0.258 | 3.23 |
| &nbsp;&nbsp;↳ random, same block sizes | 0.000 [−0.002, 0.002] | 0.139 | 0.105 | 0.254 | 3.23 |
| &nbsp;&nbsp;↳ oracle (grid chosen with the ground truth) | 0.049 [0.034, 0.065] | 0.185 | 0.135 | 0.448 | 4.97 |
| &nbsp;&nbsp;↳ best of as many random partitions | 0.060 [0.038, 0.085] | 0.196 | 0.142 | 0.475 | — |
| **RDF2Vec-style + K-Means** | −0.004 [−0.013, 0.006] | 0.137 | 0.103 | 0.245 | 3.18 |
| &nbsp;&nbsp;↳ random, same block count | −0.001 [−0.002, −0.000] | 0.141 | 0.106 | 0.251 | 3.18 |
| &nbsp;&nbsp;↳ random, same block sizes | 0.000 [−0.001, 0.002] | 0.141 | 0.106 | 0.251 | 3.18 |
| &nbsp;&nbsp;↳ oracle (grid chosen with the ground truth) | 0.046 [0.030, 0.062] | 0.187 | 0.136 | 0.445 | 4.89 |
| &nbsp;&nbsp;↳ best of as many random partitions | 0.057 [0.037, 0.079] | 0.194 | 0.141 | 0.478 | — |
| **OWL2Vec*-style + HDBSCAN** | 0.005 [−0.006, 0.014] | 0.105 | 0.078 | 0.206 | 7.67 |
| &nbsp;&nbsp;↳ random, same block count | −0.000 [−0.001, 0.001] | 0.137 | 0.107 | 0.255 | 7.71 |
| &nbsp;&nbsp;↳ random, same block sizes | −0.001 [−0.003, 0.001] | 0.103 | 0.077 | 0.204 | 7.67 |
| &nbsp;&nbsp;↳ oracle (grid chosen with the ground truth) | 0.038 [0.029, 0.047] | 0.126 | 0.095 | 0.248 | 3.29 |
| &nbsp;&nbsp;↳ best of as many random partitions | 0.036 [0.032, 0.040] | 0.125 | 0.094 | 0.246 | — |
| **RDF2Vec-style + HDBSCAN** | 0.003 [−0.002, 0.009] | 0.096 | 0.072 | 0.221 | 11.96 |
| &nbsp;&nbsp;↳ random, same block count | 0.000 [−0.000, 0.001] | 0.134 | 0.105 | 0.272 | 12.02 |
| &nbsp;&nbsp;↳ random, same block sizes | −0.001 [−0.002, 0.000] | 0.098 | 0.073 | 0.222 | 11.96 |
| &nbsp;&nbsp;↳ oracle (grid chosen with the ground truth) | 0.034 [0.029, 0.039] | 0.124 | 0.095 | 0.252 | 5.39 |
| &nbsp;&nbsp;↳ best of as many random partitions | 0.036 [0.032, 0.041] | 0.130 | 0.098 | 0.262 | — |

### Paper &amp; Repository (n = 36)

| Row | ARI [95% CI over groups] | CEAF F₁ | mF₁ | mF₁ (published) | Blocks / ontology |
|---|---:|---:|---:|---:|---:|
| one block | 0.000 [0.000, 0.000] | 0.217 | 0.197 | 0.269 | 1.00 |
| one block per entity | 0.000 [0.000, 0.000] | 0.065 | 0.038 | 0.486 | 115.58 |
| connected components | 0.035 [−0.018, 0.078] | 0.177 | 0.146 | 0.300 | 6.31 |
| namespace grouping | −0.016 [−0.029, −0.006] | 0.206 | 0.184 | 0.264 | 1.44 |
| Asprino et al. (step 1) | 0.022 [−0.010, 0.060] | 0.093 | 0.065 | 0.258 | 16.86 |
| Ławrynowicz et al. (axiom patterns) | 0.090 [0.043, 0.146] | 0.155 | 0.122 | 0.263 | 6.83 |
| Ławrynowicz et al. (class frames) | 0.005 [−0.005, 0.015] | 0.026 | 0.021 | 0.036 | 0.44 |
| **OWL2Vec*-style + K-Means** | −0.030 [−0.060, −0.009] | 0.179 | 0.144 | 0.272 | 3.28 |
| &nbsp;&nbsp;↳ random, same block count | −0.001 [−0.004, 0.001] | 0.195 | 0.159 | 0.290 | 3.28 |
| &nbsp;&nbsp;↳ random, same block sizes | 0.002 [−0.004, 0.010] | 0.191 | 0.155 | 0.287 | 3.28 |
| &nbsp;&nbsp;↳ oracle (grid chosen with the ground truth) | 0.037 [0.024, 0.048] | 0.230 | 0.180 | 0.419 | 5.28 |
| &nbsp;&nbsp;↳ best of as many random partitions | 0.075 [0.041, 0.124] | 0.238 | 0.192 | 0.443 | — |
| **RDF2Vec-style + K-Means** | 0.022 [0.001, 0.043] | 0.185 | 0.145 | 0.295 | 3.33 |
| &nbsp;&nbsp;↳ random, same block count | 0.003 [−0.000, 0.006] | 0.179 | 0.140 | 0.289 | 3.33 |
| &nbsp;&nbsp;↳ random, same block sizes | 0.001 [−0.006, 0.005] | 0.180 | 0.140 | 0.291 | 3.33 |
| &nbsp;&nbsp;↳ oracle (grid chosen with the ground truth) | 0.056 [0.027, 0.077] | 0.232 | 0.186 | 0.421 | 4.42 |
| &nbsp;&nbsp;↳ best of as many random partitions | 0.062 [0.039, 0.089] | 0.234 | 0.188 | 0.443 | — |
| **OWL2Vec*-style + HDBSCAN** | −0.020 [−0.041, −0.004] | 0.124 | 0.099 | 0.218 | 10.06 |
| &nbsp;&nbsp;↳ random, same block count | −0.003 [−0.006, 0.000] | 0.183 | 0.153 | 0.296 | 10.11 |
| &nbsp;&nbsp;↳ random, same block sizes | 0.001 [−0.006, 0.006] | 0.126 | 0.101 | 0.217 | 10.06 |
| &nbsp;&nbsp;↳ oracle (grid chosen with the ground truth) | 0.023 [0.011, 0.036] | 0.142 | 0.114 | 0.247 | 3.00 |
| &nbsp;&nbsp;↳ best of as many random partitions | 0.037 [0.029, 0.046] | 0.152 | 0.122 | 0.261 | — |
| **RDF2Vec-style + HDBSCAN** | −0.011 [−0.028, 0.003] | 0.113 | 0.091 | 0.233 | 13.81 |
| &nbsp;&nbsp;↳ random, same block count | 0.000 [−0.003, 0.003] | 0.179 | 0.153 | 0.298 | 13.89 |
| &nbsp;&nbsp;↳ random, same block sizes | −0.002 [−0.006, 0.002] | 0.114 | 0.094 | 0.213 | 13.81 |
| &nbsp;&nbsp;↳ oracle (grid chosen with the ground truth) | 0.026 [0.007, 0.044] | 0.139 | 0.113 | 0.257 | 6.50 |
| &nbsp;&nbsp;↳ best of as many random partitions | 0.039 [0.024, 0.053] | 0.147 | 0.121 | 0.245 | — |

Ground-truth instances per ontology: 1.48 on GitHub (942 in 638) and 1.67 in
Paper &amp; Repository (60 in 36).

### What differs, and what does not

Findings on ARI (hashed corpus, all instances), where both tests agree:

**GitHub**

* OWL2Vec*-style + K-Means **loses to** Ławrynowicz et al. (axiom patterns) (−0.096 [−0.114, −0.078], groups 54/142/1, Holm p = 1.11e-08)
* OWL2Vec*-style + K-Means · oracle (grid chosen with the ground truth) **beats** OWL2Vec*-style + K-Means (+0.044 [+0.031, +0.057], groups 181/0/16, Holm p = 3.33e-53)
* OWL2Vec*-style + HDBSCAN **loses to** Ławrynowicz et al. (axiom patterns) (−0.096 [−0.115, −0.080], groups 43/151/3, Holm p = 1.3e-13)
* OWL2Vec*-style + HDBSCAN · oracle (grid chosen with the ground truth) **beats** OWL2Vec*-style + HDBSCAN (+0.034 [+0.029, +0.039], groups 155/0/42, Holm p = 2.15e-45)
* RDF2Vec-style + K-Means **loses to** Ławrynowicz et al. (axiom patterns) (−0.105 [−0.126, −0.081], groups 58/138/1, Holm p = 4.22e-07)
* RDF2Vec-style + K-Means · oracle (grid chosen with the ground truth) **beats** RDF2Vec-style + K-Means (+0.050 [+0.030, +0.074], groups 178/0/19, Holm p = 2.61e-52)
* RDF2Vec-style + K-Means · oracle (grid chosen with the ground truth) **loses to** RDF2Vec-style + K-Means · best of as many random partitions (−0.011 [−0.019, −0.002], groups 75/121/1, Holm p = 0.0437)
* RDF2Vec-style + HDBSCAN **loses to** Ławrynowicz et al. (axiom patterns) (−0.098 [−0.114, −0.078], groups 44/147/6, Holm p = 1.64e-12)
* RDF2Vec-style + HDBSCAN · oracle (grid chosen with the ground truth) **beats** RDF2Vec-style + HDBSCAN (+0.031 [+0.026, +0.035], groups 152/0/45, Holm p = 1.68e-44)
* namespace grouping **loses to** one block (−0.012 [−0.018, −0.008], groups 2/89/106, Holm p = 1.59e-22)
* Ławrynowicz et al. (axiom patterns) **beats** one block (+0.101 [+0.082, +0.117], groups 117/37/43, Holm p = 3.15e-09)
* Asprino et al. (step 1) **loses to** Ławrynowicz et al. (axiom patterns) (−0.058 [−0.083, −0.032], groups 65/123/9, Holm p = 0.0011)
* Ławrynowicz et al. (axiom patterns) **beats** Ławrynowicz et al. (class frames) (+0.100 [+0.081, +0.117], groups 110/40/47, Holm p = 3.92e-07)
* Ławrynowicz et al. (axiom patterns) **beats** connected components (+0.067 [+0.033, +0.096], groups 130/49/18, Holm p = 4.92e-08)

**Paper &amp; Repository**

* OWL2Vec*-style + K-Means · oracle (grid chosen with the ground truth) **beats** OWL2Vec*-style + K-Means (+0.067 [+0.040, +0.099], groups 20/0/3, Holm p = 9.73e-05)
* OWL2Vec*-style + HDBSCAN · oracle (grid chosen with the ground truth) **beats** OWL2Vec*-style + HDBSCAN (+0.043 [+0.029, +0.063], groups 19/0/4, Holm p = 0.000191)
* RDF2Vec-style + K-Means · oracle (grid chosen with the ground truth) **beats** RDF2Vec-style + K-Means (+0.034 [+0.014, +0.050], groups 17/0/6, Holm p = 0.000748)
* RDF2Vec-style + HDBSCAN **loses to** Ławrynowicz et al. (axiom patterns) (−0.100 [−0.154, −0.059], groups 3/19/1, Holm p = 0.0402)
* RDF2Vec-style + HDBSCAN · oracle (grid chosen with the ground truth) **beats** RDF2Vec-style + HDBSCAN (+0.037 [+0.017, +0.056], groups 17/0/6, Holm p = 0.000748)

??? note "Every paired comparison on GitHub (ARI)"

    | A | B | Δ ARI | 95% CI (groups) | Groups W/L/T | Holm p | Verdict |
    |---|---|---:|---:|---:|---:|---|
    | OWL2Vec*-style + K-Means | OWL2Vec*-style + K-Means · random, same block count | +0.004 | [−0.003, +0.010] | 89/107/1 | 1 | not shown |
    | OWL2Vec*-style + K-Means | OWL2Vec*-style + K-Means · random, same block sizes | +0.005 | [−0.003, +0.011] | 87/109/1 | 1 | not shown |
    | OWL2Vec*-style + K-Means | one block | +0.005 | [−0.004, +0.012] | 85/111/1 | 1 | not shown |
    | OWL2Vec*-style + K-Means | one block per entity | −0.001 | [−0.013, +0.007] | 84/113/0 | 1 | not shown |
    | OWL2Vec*-style + K-Means | connected components | −0.029 | [−0.054, −0.006] | 98/98/1 | 1 | not shown |
    | OWL2Vec*-style + K-Means | Asprino et al. (step 1) | −0.038 | [−0.055, −0.022] | 87/109/1 | 1 | not shown |
    | OWL2Vec*-style + K-Means | Ławrynowicz et al. (axiom patterns) | −0.096 | [−0.114, −0.078] | 54/142/1 | 1.11e-08 | loses to |
    | OWL2Vec*-style + K-Means | Ławrynowicz et al. (class frames) | +0.004 | [−0.006, +0.012] | 86/110/1 | 1 | not shown |
    | OWL2Vec*-style + K-Means · oracle (grid chosen with the ground truth) | OWL2Vec*-style + K-Means | +0.044 | [+0.031, +0.057] | 181/0/16 | 3.33e-53 | beats |
    | OWL2Vec*-style + K-Means · oracle (grid chosen with the ground truth) | OWL2Vec*-style + K-Means · best of as many random partitions | −0.011 | [−0.021, +0.000] | 81/115/1 | 0.509 | not shown |
    | OWL2Vec*-style + HDBSCAN | OWL2Vec*-style + HDBSCAN · random, same block count | +0.005 | [−0.005, +0.014] | 76/118/3 | 0.0986 | not shown |
    | OWL2Vec*-style + HDBSCAN | OWL2Vec*-style + HDBSCAN · random, same block sizes | +0.006 | [−0.006, +0.016] | 75/117/5 | 0.0986 | not shown |
    | OWL2Vec*-style + HDBSCAN | one block | +0.005 | [−0.006, +0.014] | 75/119/3 | 0.0661 | not shown |
    | OWL2Vec*-style + HDBSCAN | one block per entity | −0.002 | [−0.015, +0.010] | 74/121/2 | 0.0338 | not shown |
    | OWL2Vec*-style + HDBSCAN | connected components | −0.029 | [−0.059, −0.003] | 84/110/3 | 1 | not shown |
    | OWL2Vec*-style + HDBSCAN | Asprino et al. (step 1) | −0.038 | [−0.058, −0.021] | 77/117/3 | 0.149 | not shown |
    | OWL2Vec*-style + HDBSCAN | Ławrynowicz et al. (axiom patterns) | −0.096 | [−0.115, −0.080] | 43/151/3 | 1.3e-13 | loses to |
    | OWL2Vec*-style + HDBSCAN | Ławrynowicz et al. (class frames) | +0.004 | [−0.009, +0.014] | 77/117/3 | 0.149 | not shown |
    | OWL2Vec*-style + HDBSCAN · oracle (grid chosen with the ground truth) | OWL2Vec*-style + HDBSCAN | +0.034 | [+0.029, +0.039] | 155/0/42 | 2.15e-45 | beats |
    | OWL2Vec*-style + HDBSCAN · oracle (grid chosen with the ground truth) | OWL2Vec*-style + HDBSCAN · best of as many random partitions | +0.002 | [−0.006, +0.009] | 69/124/4 | 0.0034 | not shown |
    | RDF2Vec-style + K-Means | RDF2Vec-style + K-Means · random, same block count | −0.003 | [−0.013, +0.007] | 82/114/1 | 0.717 | not shown |
    | RDF2Vec-style + K-Means | RDF2Vec-style + K-Means · random, same block sizes | −0.004 | [−0.013, +0.006] | 88/108/1 | 1 | not shown |
    | RDF2Vec-style + K-Means | one block | −0.004 | [−0.013, +0.006] | 87/109/1 | 1 | not shown |
    | RDF2Vec-style + K-Means | one block per entity | −0.010 | [−0.020, +0.001] | 86/111/0 | 1 | not shown |
    | RDF2Vec-style + K-Means | connected components | −0.038 | [−0.060, −0.016] | 94/102/1 | 1 | not shown |
    | RDF2Vec-style + K-Means | Asprino et al. (step 1) | −0.047 | [−0.063, −0.025] | 86/110/1 | 1 | not shown |
    | RDF2Vec-style + K-Means | Ławrynowicz et al. (axiom patterns) | −0.105 | [−0.126, −0.081] | 58/138/1 | 4.22e-07 | loses to |
    | RDF2Vec-style + K-Means | Ławrynowicz et al. (class frames) | −0.005 | [−0.015, +0.006] | 99/97/1 | 1 | not shown |
    | RDF2Vec-style + K-Means · oracle (grid chosen with the ground truth) | RDF2Vec-style + K-Means | +0.050 | [+0.030, +0.074] | 178/0/19 | 2.61e-52 | beats |
    | RDF2Vec-style + K-Means · oracle (grid chosen with the ground truth) | RDF2Vec-style + K-Means · best of as many random partitions | −0.011 | [−0.019, −0.002] | 75/121/1 | 0.0437 | loses to |
    | RDF2Vec-style + HDBSCAN | RDF2Vec-style + HDBSCAN · random, same block count | +0.003 | [−0.002, +0.008] | 85/107/5 | 1 | not shown |
    | RDF2Vec-style + HDBSCAN | RDF2Vec-style + HDBSCAN · random, same block sizes | +0.004 | [−0.001, +0.010] | 91/99/7 | 1 | not shown |
    | RDF2Vec-style + HDBSCAN | one block | +0.003 | [−0.002, +0.008] | 85/107/5 | 1 | not shown |
    | RDF2Vec-style + HDBSCAN | one block per entity | −0.003 | [−0.012, +0.005] | 83/110/4 | 1 | not shown |
    | RDF2Vec-style + HDBSCAN | connected components | −0.031 | [−0.057, −0.007] | 86/106/5 | 1 | not shown |
    | RDF2Vec-style + HDBSCAN | Asprino et al. (step 1) | −0.040 | [−0.058, −0.021] | 75/117/5 | 0.0986 | not shown |
    | RDF2Vec-style + HDBSCAN | Ławrynowicz et al. (axiom patterns) | −0.098 | [−0.114, −0.078] | 44/147/6 | 1.64e-12 | loses to |
    | RDF2Vec-style + HDBSCAN | Ławrynowicz et al. (class frames) | +0.002 | [−0.004, +0.009] | 88/104/5 | 1 | not shown |
    | RDF2Vec-style + HDBSCAN · oracle (grid chosen with the ground truth) | RDF2Vec-style + HDBSCAN | +0.031 | [+0.026, +0.035] | 152/0/45 | 1.68e-44 | beats |
    | RDF2Vec-style + HDBSCAN · oracle (grid chosen with the ground truth) | RDF2Vec-style + HDBSCAN · best of as many random partitions | −0.002 | [−0.007, +0.002] | 67/125/5 | 0.0013 | not shown |
    | connected components | one block | +0.034 | [+0.012, +0.060] | 65/72/60 | 1 | not shown |
    | namespace grouping | one block | −0.012 | [−0.018, −0.008] | 2/89/106 | 1.59e-22 | loses to |
    | Asprino et al. (step 1) | one block | +0.043 | [+0.025, +0.059] | 100/82/15 | 1 | not shown |
    | Ławrynowicz et al. (axiom patterns) | one block | +0.101 | [+0.082, +0.117] | 117/37/43 | 3.15e-09 | beats |
    | Ławrynowicz et al. (class frames) | one block | +0.001 | [−0.002, +0.005] | 25/41/131 | 1 | not shown |
    | Asprino et al. (step 1) | Ławrynowicz et al. (axiom patterns) | −0.058 | [−0.083, −0.032] | 65/123/9 | 0.0011 | loses to |
    | Asprino et al. (step 1) | Ławrynowicz et al. (class frames) | +0.042 | [+0.023, +0.059] | 101/83/13 | 1 | not shown |
    | Ławrynowicz et al. (axiom patterns) | Ławrynowicz et al. (class frames) | +0.100 | [+0.081, +0.117] | 110/40/47 | 3.92e-07 | beats |
    | Asprino et al. (step 1) | connected components | +0.009 | [−0.015, +0.030] | 101/86/10 | 1 | not shown |
    | Ławrynowicz et al. (axiom patterns) | connected components | +0.067 | [+0.033, +0.096] | 130/49/18 | 4.92e-08 | beats |
    | Ławrynowicz et al. (class frames) | connected components | −0.033 | [−0.059, −0.011] | 76/74/47 | 1 | not shown |
    | Ławrynowicz et al. (axiom patterns), support 4 | Ławrynowicz et al. (axiom patterns) | −0.041 | [−0.061, −0.019] | 57/105/35 | 0.000403 | loses to |
    | Ławrynowicz et al. (class frames), support 4 | Ławrynowicz et al. (class frames) | −0.003 | [−0.008, +0.001] | 26/40/131 | 0.109 | not shown |

??? note "Every paired comparison in Paper &amp; Repository (ARI)"

    | A | B | Δ ARI | 95% CI (groups) | Groups W/L/T | Holm p | Verdict |
    |---|---|---:|---:|---:|---:|---|
    | OWL2Vec*-style + K-Means | OWL2Vec*-style + K-Means · random, same block count | −0.029 | [−0.058, −0.009] | 7/16/0 | 1 | not shown |
    | OWL2Vec*-style + K-Means | OWL2Vec*-style + K-Means · random, same block sizes | −0.032 | [−0.068, −0.009] | 7/16/0 | 1 | not shown |
    | OWL2Vec*-style + K-Means | one block | −0.030 | [−0.059, −0.010] | 7/16/0 | 1 | not shown |
    | OWL2Vec*-style + K-Means | one block per entity | −0.030 | [−0.060, −0.009] | 7/16/0 | 1 | not shown |
    | OWL2Vec*-style + K-Means | connected components | −0.064 | [−0.105, −0.011] | 10/13/0 | 1 | not shown |
    | OWL2Vec*-style + K-Means | Asprino et al. (step 1) | −0.052 | [−0.092, −0.022] | 8/15/0 | 1 | not shown |
    | OWL2Vec*-style + K-Means | Ławrynowicz et al. (axiom patterns) | −0.120 | [−0.181, −0.071] | 5/18/0 | 0.467 | not shown |
    | OWL2Vec*-style + K-Means | Ławrynowicz et al. (class frames) | −0.035 | [−0.065, −0.013] | 8/15/0 | 1 | not shown |
    | OWL2Vec*-style + K-Means · oracle (grid chosen with the ground truth) | OWL2Vec*-style + K-Means | +0.067 | [+0.040, +0.099] | 20/0/3 | 9.73e-05 | beats |
    | OWL2Vec*-style + K-Means · oracle (grid chosen with the ground truth) | OWL2Vec*-style + K-Means · best of as many random partitions | −0.038 | [−0.092, −0.006] | 6/17/0 | 1 | not shown |
    | OWL2Vec*-style + HDBSCAN | OWL2Vec*-style + HDBSCAN · random, same block count | −0.017 | [−0.039, −0.001] | 7/15/1 | 1 | not shown |
    | OWL2Vec*-style + HDBSCAN | OWL2Vec*-style + HDBSCAN · random, same block sizes | −0.021 | [−0.043, −0.001] | 6/16/1 | 1 | not shown |
    | OWL2Vec*-style + HDBSCAN | one block | −0.020 | [−0.041, −0.003] | 7/15/1 | 1 | not shown |
    | OWL2Vec*-style + HDBSCAN | one block per entity | −0.020 | [−0.041, −0.003] | 7/15/1 | 1 | not shown |
    | OWL2Vec*-style + HDBSCAN | connected components | −0.055 | [−0.093, −0.007] | 6/16/1 | 1 | not shown |
    | OWL2Vec*-style + HDBSCAN | Asprino et al. (step 1) | −0.042 | [−0.086, −0.010] | 5/18/0 | 0.467 | not shown |
    | OWL2Vec*-style + HDBSCAN | Ławrynowicz et al. (axiom patterns) | −0.110 | [−0.168, −0.066] | 5/17/1 | 0.693 | not shown |
    | OWL2Vec*-style + HDBSCAN | Ławrynowicz et al. (class frames) | −0.025 | [−0.049, −0.007] | 8/14/1 | 1 | not shown |
    | OWL2Vec*-style + HDBSCAN · oracle (grid chosen with the ground truth) | OWL2Vec*-style + HDBSCAN | +0.043 | [+0.029, +0.063] | 19/0/4 | 0.000191 | beats |
    | OWL2Vec*-style + HDBSCAN · oracle (grid chosen with the ground truth) | OWL2Vec*-style + HDBSCAN · best of as many random partitions | −0.014 | [−0.028, −0.001] | 8/14/1 | 1 | not shown |
    | RDF2Vec-style + K-Means | RDF2Vec-style + K-Means · random, same block count | +0.019 | [−0.002, +0.040] | 13/10/0 | 1 | not shown |
    | RDF2Vec-style + K-Means | RDF2Vec-style + K-Means · random, same block sizes | +0.021 | [−0.001, +0.044] | 13/10/0 | 1 | not shown |
    | RDF2Vec-style + K-Means | one block | +0.022 | [+0.001, +0.044] | 13/10/0 | 1 | not shown |
    | RDF2Vec-style + K-Means | one block per entity | +0.022 | [+0.000, +0.044] | 13/10/0 | 1 | not shown |
    | RDF2Vec-style + K-Means | connected components | −0.012 | [−0.048, +0.039] | 14/9/0 | 1 | not shown |
    | RDF2Vec-style + K-Means | Asprino et al. (step 1) | −0.000 | [−0.049, +0.040] | 14/9/0 | 1 | not shown |
    | RDF2Vec-style + K-Means | Ławrynowicz et al. (axiom patterns) | −0.067 | [−0.129, −0.020] | 7/16/0 | 1 | not shown |
    | RDF2Vec-style + K-Means | Ławrynowicz et al. (class frames) | +0.017 | [−0.009, +0.043] | 14/9/0 | 1 | not shown |
    | RDF2Vec-style + K-Means · oracle (grid chosen with the ground truth) | RDF2Vec-style + K-Means | +0.034 | [+0.014, +0.050] | 17/0/6 | 0.000748 | beats |
    | RDF2Vec-style + K-Means · oracle (grid chosen with the ground truth) | RDF2Vec-style + K-Means · best of as many random partitions | −0.006 | [−0.046, +0.021] | 7/16/0 | 1 | not shown |
    | RDF2Vec-style + HDBSCAN | RDF2Vec-style + HDBSCAN · random, same block count | −0.011 | [−0.030, +0.003] | 7/14/2 | 1 | not shown |
    | RDF2Vec-style + HDBSCAN | RDF2Vec-style + HDBSCAN · random, same block sizes | −0.009 | [−0.028, +0.007] | 7/14/2 | 1 | not shown |
    | RDF2Vec-style + HDBSCAN | one block | −0.011 | [−0.029, +0.003] | 6/15/2 | 1 | not shown |
    | RDF2Vec-style + HDBSCAN | one block per entity | −0.011 | [−0.029, +0.003] | 6/15/2 | 1 | not shown |
    | RDF2Vec-style + HDBSCAN | connected components | −0.045 | [−0.087, +0.007] | 12/9/2 | 1 | not shown |
    | RDF2Vec-style + HDBSCAN | Asprino et al. (step 1) | −0.033 | [−0.074, −0.001] | 10/13/0 | 1 | not shown |
    | RDF2Vec-style + HDBSCAN | Ławrynowicz et al. (axiom patterns) | −0.100 | [−0.154, −0.059] | 3/19/1 | 0.0402 | loses to |
    | RDF2Vec-style + HDBSCAN | Ławrynowicz et al. (class frames) | −0.016 | [−0.036, −0.001] | 7/14/2 | 1 | not shown |
    | RDF2Vec-style + HDBSCAN · oracle (grid chosen with the ground truth) | RDF2Vec-style + HDBSCAN | +0.037 | [+0.017, +0.056] | 17/0/6 | 0.000748 | beats |
    | RDF2Vec-style + HDBSCAN · oracle (grid chosen with the ground truth) | RDF2Vec-style + HDBSCAN · best of as many random partitions | −0.013 | [−0.031, −0.001] | 5/16/2 | 1 | not shown |
    | connected components | one block | +0.035 | [−0.018, +0.078] | 5/10/8 | 1 | not shown |
    | namespace grouping | one block | −0.016 | [−0.029, −0.006] | 0/9/14 | 0.18 | not shown |
    | Asprino et al. (step 1) | one block | +0.022 | [−0.009, +0.060] | 11/11/1 | 1 | not shown |
    | Ławrynowicz et al. (axiom patterns) | one block | +0.090 | [+0.042, +0.148] | 17/5/1 | 0.693 | not shown |
    | Ławrynowicz et al. (class frames) | one block | +0.005 | [−0.004, +0.015] | 5/6/12 | 1 | not shown |
    | Asprino et al. (step 1) | Ławrynowicz et al. (axiom patterns) | −0.067 | [−0.116, −0.023] | 6/17/0 | 1 | not shown |
    | Asprino et al. (step 1) | Ławrynowicz et al. (class frames) | +0.017 | [−0.015, +0.055] | 13/9/1 | 1 | not shown |
    | Ławrynowicz et al. (axiom patterns) | Ławrynowicz et al. (class frames) | +0.085 | [+0.039, +0.139] | 16/4/3 | 0.496 | not shown |
    | Asprino et al. (step 1) | connected components | −0.012 | [−0.063, +0.058] | 14/9/0 | 1 | not shown |
    | Ławrynowicz et al. (axiom patterns) | connected components | +0.055 | [−0.007, +0.140] | 18/4/1 | 0.195 | not shown |
    | Ławrynowicz et al. (class frames) | connected components | −0.030 | [−0.076, +0.026] | 11/7/5 | 1 | not shown |
    | Ławrynowicz et al. (axiom patterns), support 4 | Ławrynowicz et al. (axiom patterns) | −0.006 | [−0.040, +0.025] | 8/12/3 | 0.688 | not shown |
    | Ławrynowicz et al. (class frames), support 4 | Ławrynowicz et al. (class frames) | −0.003 | [−0.016, +0.007] | 3/7/13 | 0.688 | not shown |

### The oracle's advantage

Silhouette selection against the oracle and against the best of as many random
partitions, on ARI. *Gap* is oracle minus silhouette; *oracle − null* is oracle
minus the best random partition: an interval that includes zero means the
oracle's advantage is no larger than what selection alone gives.

<div id="odp-uc1" class="odp-viz" data-src="data/uc1.json"></div>

| Dataset | Configuration | Silhouette | Oracle | Best random | Gap [95% CI] | Oracle − null [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| GitHub | OWL2Vec*-style + HDBSCAN | 0.005 | 0.038 | 0.036 | 0.034 [0.030, 0.037] | 0.002 [−0.003, 0.008] |
| GitHub | OWL2Vec*-style + K-Means | 0.005 | 0.049 | 0.060 | 0.044 [0.039, 0.050] | −0.011 [−0.019, −0.003] |
| GitHub | RDF2Vec-style + HDBSCAN | 0.003 | 0.034 | 0.036 | 0.031 [0.027, 0.034] | −0.002 [−0.006, 0.002] |
| GitHub | RDF2Vec-style + K-Means | −0.004 | 0.046 | 0.057 | 0.050 [0.044, 0.057] | −0.011 [−0.017, −0.005] |
| Paper &amp; Repository | OWL2Vec*-style + HDBSCAN | −0.020 | 0.023 | 0.037 | 0.043 [0.026, 0.060] | −0.014 [−0.028, −0.001] |
| Paper &amp; Repository | OWL2Vec*-style + K-Means | −0.030 | 0.037 | 0.075 | 0.067 [0.037, 0.101] | −0.038 [−0.073, −0.010] |
| Paper &amp; Repository | RDF2Vec-style + HDBSCAN | −0.011 | 0.026 | 0.039 | 0.037 [0.021, 0.056] | −0.013 [−0.031, 0.008] |
| Paper &amp; Repository | RDF2Vec-style + K-Means | 0.022 | 0.056 | 0.062 | 0.034 [0.018, 0.053] | −0.006 [−0.045, 0.029] |

### Sensitivity

Ławrynowicz et al.'s method mined at an absolute support of 4 ontologies instead
of the paper's rule (1% of the non-empty forests):

| Row | ARI [95% CI over groups] | CEAF F₁ | mF₁ | mF₁ (published) | Blocks / ontology |
|---|---:|---:|---:|---:|---:|
| GitHub · Ławrynowicz et al. (axiom patterns), support 4 | 0.060 [0.040, 0.078] | 0.105 | 0.085 | 0.222 | 175.14 |
| GitHub · Ławrynowicz et al. (class frames), support 4 | −0.002 [−0.004, 0.000] | 0.004 | 0.004 | 0.005 | 0.18 |
| Paper &amp; Repository · Ławrynowicz et al. (axiom patterns), support 4 | 0.084 [0.036, 0.135] | 0.117 | 0.091 | 0.222 | 9.44 |
| Paper &amp; Repository · Ławrynowicz et al. (class frames), support 4 | 0.002 [−0.012, 0.010] | 0.021 | 0.017 | 0.032 | 0.31 |

The full table, the plain-corpus results and the view of instances with at
least three entities are in [`use-cases/odp-extraction/stats/uc1-v210/`](https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/tree/main/use-cases/odp-extraction/stats/uc1-v210) (`summary.csv`,
`paired.csv`, `oracle.csv`, `per_ontology.csv`, `table8_*.tex`); the frozen ground
truth is in [`use-cases/odp-extraction/benchmark/uc1/v2.1.0/`](https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/tree/main/use-cases/odp-extraction/benchmark/uc1/v2.1.0).

## UC2 · ODP recommendation

**Task.** A recommender sees an ontology it was not trained on and returns ten
patterns, ranked. The truth is the set of patterns the ontology reuses. Six
recommenders differ in what they may see: *random* sees nothing; *Doc2Vec* (a
re-implementation of ODPReco's content matching) and *embedding retrieval*
(`all-MiniLM-L6-v2`) see the pattern documentation and the test ontology's text;
*popularity* sees only how often each pattern is reused in the training folds;
the two collaborative filters recommend what the 15 most similar training
ontologies reuse.

**Protocol.** Frozen before the v2.1.0 run (`PROTOCOL.md`, hash-checked by every
run). Ontologies are grouped by repository (in Paper &amp; Repository by curated
project family), groups joined by a near-duplicate are merged, and folds are
formed from whole groups: grouped five-fold cross-validation repeated five
times. In the headline **mask `query`**, the test ontology's pattern terms, with
their labels and comments, are removed, so that no recommender can read the
answer from the ontology; **mask `none`** is the unmasked sensitivity check.
View **`all`** ranks every pattern; **`content`** ranks content patterns only;
**`nodul`** removes DUL.

**Statistics.** The test metric is MAP; P@1, R@10, nDCG@10 and MRR are
descriptive. A comparison from the fixed family of ten per dataset, view and
mask is a finding only when the 95% cluster-bootstrap interval of the mean
difference and the exact sign test over groups (Holm-adjusted within the
family) point the same way.

### Headline: view `all`, mask `query`

**GitHub** (n = 640, 198 groups)

| Recommender | Sees | MAP | 95% CI (groups) | P@1 | R@10 | nDCG@10 | MRR |
|---|---|---:|---:|---:|---:|---:|---:|
| Random ranking | no information | 0.058 | [0.053, 0.063] | 0.026 | 0.198 | 0.097 | 0.077 |
| Doc2Vec content matching | pattern documentation | 0.045 | [0.027, 0.078] | 0.026 | 0.136 | 0.072 | 0.064 |
| Embedding retrieval | pattern documentation | 0.126 | [0.097, 0.152] | 0.081 | 0.343 | 0.185 | 0.155 |
| Popularity prior | reuse matrix | 0.528 | [0.402, 0.685] | 0.475 | 0.821 | 0.605 | 0.552 |
| CF (embedding similarity) | reuse matrix | 0.492 | [0.401, 0.609] | 0.394 | 0.754 | 0.566 | 0.520 |
| CF (Jaccard) | reuse matrix | 0.550 | [0.436, 0.688] | 0.457 | 0.794 | 0.618 | 0.568 |

**Paper &amp; Repository** (n = 36, 23 groups)

| Recommender | Sees | MAP | 95% CI (groups) | P@1 | R@10 | nDCG@10 | MRR |
|---|---|---:|---:|---:|---:|---:|---:|
| Random ranking | no information | 0.095 | [0.070, 0.116] | 0.050 | 0.366 | 0.175 | 0.145 |
| Doc2Vec content matching | pattern documentation | 0.245 | [0.085, 0.388] | 0.217 | 0.431 | 0.313 | 0.316 |
| Embedding retrieval | pattern documentation | 0.400 | [0.203, 0.570] | 0.333 | 0.747 | 0.501 | 0.455 |
| Popularity prior | reuse matrix | 0.443 | [0.239, 0.722] | 0.500 | 0.489 | 0.469 | 0.509 |
| CF (embedding similarity) | reuse matrix | 0.455 | [0.251, 0.727] | 0.500 | 0.518 | 0.487 | 0.525 |
| CF (Jaccard) | reuse matrix | 0.451 | [0.251, 0.718] | 0.489 | 0.526 | 0.487 | 0.519 |

### Paired comparisons (view `all`, mask `query`)

*Can pass*: whether the comparison has enough non-tied groups for the
Holm-adjusted sign test to reach p < 0.05 at all.

**GitHub**

| Comparison (A vs B) | Δ MAP | 95% CI (groups) | Groups W/L/T | Holm p | Can pass | A … B |
|---|---:|---:|---:|---:|:---:|---|
| CF (Jaccard) vs popularity | +0.021 | [−0.017, +0.059] | 57/57/84 | 1 | yes | not shown |
| CF (embedding) vs popularity | −0.036 | [−0.092, +0.006] | 44/86/68 | 0.000869 | yes | not shown |
| CF (Jaccard) vs CF (embedding) | +0.058 | [+0.026, +0.100] | 95/44/59 | 9.1e-05 | yes | **beats** |
| popularity vs Doc2Vec | +0.484 | [+0.360, +0.643] | 168/14/16 | 0 | yes | **beats** |
| popularity vs embedding retrieval | +0.403 | [+0.258, +0.577] | 147/25/26 | 0 | yes | **beats** |
| CF (Jaccard) vs Doc2Vec | +0.505 | [+0.398, +0.638] | 184/7/7 | 0 | yes | **beats** |
| popularity vs random | +0.470 | [+0.344, +0.626] | 172/21/5 | 0 | yes | **beats** |
| embedding retrieval vs Doc2Vec | +0.081 | [+0.030, +0.119] | 87/43/68 | 0.000568 | yes | **beats** |
| Doc2Vec vs random | −0.013 | [−0.032, +0.019] | 43/132/23 | 0 | yes | not shown |
| embedding retrieval vs random | +0.068 | [+0.036, +0.095] | 80/93/25 | 0.723 | yes | not shown |

<div id="odp-uc2" class="odp-viz" data-src="data/uc2.json"></div>

**Paper &amp; Repository**

| Comparison (A vs B) | Δ MAP | 95% CI (groups) | Groups W/L/T | Holm p | Can pass | A … B |
|---|---:|---:|---:|---:|:---:|---|
| CF (Jaccard) vs popularity | +0.007 | [−0.016, +0.027] | 5/1/17 | 0.946 | no | not shown |
| CF (embedding) vs popularity | +0.011 | [+0.000, +0.026] | 4/0/19 | 0.875 | no | not shown |
| CF (Jaccard) vs CF (embedding) | −0.004 | [−0.023, +0.006] | 5/1/17 | 0.946 | no | not shown |
| popularity vs Doc2Vec | +0.198 | [−0.129, +0.617] | 15/7/1 | 0.875 | yes | not shown |
| popularity vs embedding retrieval | +0.044 | [−0.300, +0.480] | 14/7/2 | 0.946 | yes | not shown |
| CF (Jaccard) vs Doc2Vec | +0.206 | [−0.120, +0.615] | 16/6/1 | 0.472 | yes | not shown |
| popularity vs random | +0.348 | [+0.143, +0.639] | 15/8/0 | 0.946 | yes | not shown |
| embedding retrieval vs Doc2Vec | +0.155 | [+0.063, +0.272] | 14/4/5 | 0.309 | yes | not shown |
| Doc2Vec vs random | +0.150 | [+0.008, +0.291] | 7/14/2 | 0.946 | yes | not shown |
| embedding retrieval vs random | +0.305 | [+0.118, +0.476] | 15/6/2 | 0.627 | yes | not shown |

> Paper &amp; Repository has 36 ontologies in 23 groups. With Holm over 10 comparisons, a comparison needs at least nine non-tied groups, all in one direction, to reach p < 0.05, and only if its p is the smallest of the family. Seven of the 10 comparisons have that many.

### The same comparisons in every view and mask

▲: A beats B; ▼: A loses to B; ·: not shown to differ.

**GitHub**

| Comparison (A vs B) | all / query | all / none | content / query | content / none | nodul / query | nodul / none |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| CF (Jaccard) vs popularity | · | · | A ▲ | A ▲ | A ▲ | A ▲ |
| CF (embedding) vs popularity | · | · | · | A ▲ | A ▲ | A ▲ |
| CF (Jaccard) vs CF (embedding) | A ▲ | A ▲ | A ▲ | A ▲ | A ▲ | A ▲ |
| popularity vs Doc2Vec | A ▲ | A ▲ | A ▲ | A ▲ | A ▲ | A ▲ |
| popularity vs embedding retrieval | A ▲ | A ▲ | · | · | · | · |
| CF (Jaccard) vs Doc2Vec | A ▲ | A ▲ | A ▲ | A ▲ | A ▲ | A ▲ |
| popularity vs random | A ▲ | A ▲ | A ▲ | A ▲ | A ▲ | A ▲ |
| embedding retrieval vs Doc2Vec | A ▲ | A ▲ | · | · | · | · |
| Doc2Vec vs random | · | · | · | · | · | · |
| embedding retrieval vs random | · | · | · | · | · | · |

**Paper &amp; Repository**

| Comparison (A vs B) | all / query | all / none | content / query | content / none | nodul / query | nodul / none |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| CF (Jaccard) vs popularity | · | · | · | · | · | · |
| CF (embedding) vs popularity | · | · | · | · | · | · |
| CF (Jaccard) vs CF (embedding) | · | · | · | · | · | · |
| popularity vs Doc2Vec | · | · | · | · | · | · |
| popularity vs embedding retrieval | · | · | · | · | · | · |
| CF (Jaccard) vs Doc2Vec | · | · | · | · | · | · |
| popularity vs random | · | · | · | · | A ▼ | A ▼ |
| embedding retrieval vs Doc2Vec | · | · | · | · | · | · |
| Doc2Vec vs random | · | · | · | · | · | · |
| embedding retrieval vs random | · | · | · | · | · | · |

### DUL

DUL is the most reused pattern, and a recommender that ranks it first is right
for every ontology that reuses it. MAP (view `all`, mask `query`) separately for
the ontologies whose truth contains DUL and for those whose truth does not:

| Dataset | Recommender | Truth with DUL | Truth without DUL |
|---|---:|---:|---:|
| GitHub | Random ranking | 0.056 (n = 304) | 0.060 (n = 336) |
| GitHub | Doc2Vec content matching | 0.026 (n = 304) | 0.061 (n = 336) |
| GitHub | Embedding retrieval | 0.107 (n = 304) | 0.143 (n = 336) |
| GitHub | Popularity prior | 0.980 (n = 304) | 0.119 (n = 336) |
| GitHub | CF (embedding similarity) | 0.804 (n = 304) | 0.210 (n = 336) |
| GitHub | CF (Jaccard) | 0.898 (n = 304) | 0.234 (n = 336) |
| Paper &amp; Repository | Random ranking | 0.082 (n = 18) | 0.108 (n = 18) |
| Paper &amp; Repository | Doc2Vec content matching | 0.105 (n = 18) | 0.385 (n = 18) |
| Paper &amp; Repository | Embedding retrieval | 0.205 (n = 18) | 0.594 (n = 18) |
| Paper &amp; Repository | Popularity prior | 0.872 (n = 18) | 0.015 (n = 18) |
| Paper &amp; Repository | CF (embedding similarity) | 0.872 (n = 18) | 0.037 (n = 18) |
| Paper &amp; Repository | CF (Jaccard) | 0.860 (n = 18) | 0.041 (n = 18) |

The per-view tables, the paired tests, the power statements and the DUL split are
in [`use-cases/odp-recommendation/results_v2.1.0/stats/`](https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/tree/main/use-cases/odp-recommendation/results_v2.1.0/stats).

!!! note "What is *not* claimed"
    The Doc2Vec recommender is a faithful re-implementation of ODPReco's content
    matching, not the original system, so the comparison is to the *approach*,
    not to published ODPReco numbers. The figures of the submitted version came
    from one 70/30 split without groups or masking and are withdrawn.
