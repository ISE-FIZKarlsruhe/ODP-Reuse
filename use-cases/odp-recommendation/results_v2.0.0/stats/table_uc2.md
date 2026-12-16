View `all`, mask `query`.

| Recommender | GitHub MAP (n=640, 198 groups) | 95% cluster CI | P@1 | Paper & Repo MAP (n=35, 22 groups) | 95% cluster CI | P@1 |
|---|---|---|---|---|---|---|
| *No information* | | | | | | |
| Random ranking | 0.058 | [0.053, 0.063] | 0.026 | 0.098 | [0.073, 0.118] | 0.051 |
| *Pattern documentation only* | | | | | | |
| Doc2Vec content matching (dagger) | 0.045 | [0.027, 0.078] | 0.026 | 0.274 | [0.111, 0.417] | 0.240 |
| Embedding retrieval | 0.126 | [0.097, 0.152] | 0.081 | 0.411 | [0.204, 0.584] | 0.343 |
| *With the ODP-Reuse reuse matrix* | | | | | | |
| Popularity prior | 0.528 | [0.402, 0.685] | 0.475 | 0.426 | [0.219, 0.713] | 0.486 |
| CF (embedding similarity) | 0.492 | [0.401, 0.609] | 0.394 | 0.435 | [0.230, 0.717] | 0.486 |
| CF (Jaccard) | 0.550 | [0.436, 0.688] | 0.457 | 0.438 | [0.233, 0.719] | 0.486 |
