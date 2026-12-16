View `all`, mask `none`.

| Recommender | GitHub MAP (n=640, 198 groups) | 95% cluster CI | P@1 | Paper & Repo MAP (n=35, 22 groups) | 95% cluster CI | P@1 |
|---|---|---|---|---|---|---|
| *No information* | | | | | | |
| Random ranking | 0.058 | [0.053, 0.063] | 0.026 | 0.098 | [0.073, 0.118] | 0.051 |
| *Pattern documentation only* | | | | | | |
| Doc2Vec content matching (dagger) | 0.057 | [0.036, 0.090] | 0.041 | 0.294 | [0.130, 0.429] | 0.246 |
| Embedding retrieval | 0.160 | [0.111, 0.206] | 0.109 | 0.447 | [0.242, 0.616] | 0.400 |
| *With the ODP-Reuse reuse matrix* | | | | | | |
| Popularity prior | 0.528 | [0.402, 0.685] | 0.475 | 0.426 | [0.219, 0.713] | 0.486 |
| CF (embedding similarity) | 0.507 | [0.427, 0.611] | 0.399 | 0.435 | [0.230, 0.717] | 0.486 |
| CF (Jaccard) | 0.569 | [0.458, 0.704] | 0.474 | 0.437 | [0.232, 0.719] | 0.486 |
