View `nodul`, mask `query`.

| Recommender | GitHub MAP (n=351, 85 groups) | 95% cluster CI | P@1 | Paper & Repo MAP (n=22, 11 groups) | 95% cluster CI | P@1 |
|---|---|---|---|---|---|---|
| *No information* | | | | | | |
| Random ranking | 0.066 | [0.061, 0.075] | 0.033 | 0.135 | [0.111, 0.162] | 0.091 |
| *Pattern documentation only* | | | | | | |
| Doc2Vec content matching (dagger) | 0.064 | [0.033, 0.132] | 0.040 | 0.326 | [0.098, 0.493] | 0.245 |
| Embedding retrieval | 0.146 | [0.102, 0.175] | 0.105 | 0.530 | [0.245, 0.730] | 0.500 |
| *With the ODP-Reuse reuse matrix* | | | | | | |
| Popularity prior | 0.161 | [0.137, 0.201] | 0.070 | 0.015 | [0.003, 0.037] | 0.000 |
| CF (embedding similarity) | 0.260 | [0.218, 0.308] | 0.181 | 0.024 | [0.004, 0.052] | 0.000 |
| CF (Jaccard) | 0.315 | [0.268, 0.398] | 0.221 | 0.037 | [0.006, 0.081] | 0.000 |
