View `nodul`, mask `none`.

| Recommender | GitHub MAP (n=351, 85 groups) | 95% cluster CI | P@1 | Paper & Repo MAP (n=22, 11 groups) | 95% cluster CI | P@1 |
|---|---|---|---|---|---|---|
| *No information* | | | | | | |
| Random ranking | 0.066 | [0.061, 0.075] | 0.033 | 0.135 | [0.111, 0.162] | 0.091 |
| *Pattern documentation only* | | | | | | |
| Doc2Vec content matching (dagger) | 0.067 | [0.035, 0.137] | 0.040 | 0.381 | [0.136, 0.565] | 0.291 |
| Embedding retrieval | 0.200 | [0.131, 0.255] | 0.140 | 0.563 | [0.291, 0.756] | 0.545 |
| *With the ODP-Reuse reuse matrix* | | | | | | |
| Popularity prior | 0.161 | [0.137, 0.201] | 0.070 | 0.012 | [0.003, 0.028] | 0.000 |
| CF (embedding similarity) | 0.290 | [0.224, 0.339] | 0.199 | 0.022 | [0.004, 0.047] | 0.000 |
| CF (Jaccard) | 0.355 | [0.304, 0.432] | 0.252 | 0.028 | [0.005, 0.062] | 0.000 |
