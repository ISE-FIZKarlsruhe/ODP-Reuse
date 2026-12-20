View `all`, mask `query`.

| Recommender | GitHub MAP (n=640, 198 groups) | 95% cluster CI | P@1 | Paper & Repo MAP (n=36, 23 groups) | 95% cluster CI | P@1 |
|---|---|---|---|---|---|---|
| *No information* | | | | | | |
| Random ranking | 0.058 | [0.053, 0.063] | 0.026 | 0.095 | [0.070, 0.116] | 0.050 |
| *Pattern documentation only* | | | | | | |
| Doc2Vec content matching (dagger) | 0.045 | [0.027, 0.078] | 0.026 | 0.245 | [0.085, 0.388] | 0.217 |
| Embedding retrieval | 0.126 | [0.097, 0.152] | 0.081 | 0.400 | [0.203, 0.570] | 0.333 |
| *With the ODP-Reuse reuse matrix* | | | | | | |
| Popularity prior | 0.528 | [0.402, 0.685] | 0.475 | 0.443 | [0.239, 0.722] | 0.500 |
| CF (embedding similarity) | 0.492 | [0.401, 0.609] | 0.394 | 0.455 | [0.251, 0.727] | 0.500 |
| CF (Jaccard) | 0.550 | [0.436, 0.688] | 0.457 | 0.451 | [0.251, 0.718] | 0.489 |
