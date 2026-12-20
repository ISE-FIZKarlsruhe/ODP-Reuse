View `all`, mask `none`.

| Recommender | GitHub MAP (n=640, 198 groups) | 95% cluster CI | P@1 | Paper & Repo MAP (n=36, 23 groups) | 95% cluster CI | P@1 |
|---|---|---|---|---|---|---|
| *No information* | | | | | | |
| Random ranking | 0.058 | [0.053, 0.063] | 0.026 | 0.095 | [0.070, 0.116] | 0.050 |
| *Pattern documentation only* | | | | | | |
| Doc2Vec content matching (dagger) | 0.057 | [0.036, 0.090] | 0.041 | 0.289 | [0.125, 0.438] | 0.267 |
| Embedding retrieval | 0.160 | [0.111, 0.206] | 0.109 | 0.434 | [0.235, 0.598] | 0.389 |
| *With the ODP-Reuse reuse matrix* | | | | | | |
| Popularity prior | 0.528 | [0.402, 0.685] | 0.475 | 0.443 | [0.239, 0.722] | 0.500 |
| CF (embedding similarity) | 0.507 | [0.427, 0.611] | 0.399 | 0.454 | [0.251, 0.726] | 0.500 |
| CF (Jaccard) | 0.569 | [0.458, 0.704] | 0.474 | 0.456 | [0.253, 0.728] | 0.500 |
