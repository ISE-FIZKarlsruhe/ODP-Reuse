View `content`, mask `none`.

| Recommender | GitHub MAP (n=346, 82 groups) | 95% cluster CI | P@1 | Paper & Repo MAP (n=18, 8 groups) | 95% cluster CI | P@1 |
|---|---|---|---|---|---|---|
| *No information* | | | | | | |
| Random ranking | 0.067 | [0.061, 0.075] | 0.041 | 0.148 | [0.111, 0.204] | 0.089 |
| *Pattern documentation only* | | | | | | |
| Doc2Vec content matching (dagger) | 0.069 | [0.037, 0.132] | 0.044 | 0.399 | [0.145, 0.608] | 0.356 |
| Embedding retrieval | 0.206 | [0.135, 0.259] | 0.150 | 0.687 | [0.409, 0.871] | 0.667 |
| *With the ODP-Reuse reuse matrix* | | | | | | |
| Popularity prior | 0.164 | [0.140, 0.204] | 0.070 | 0.021 | [0.005, 0.056] | 0.000 |
| CF (embedding similarity) | 0.294 | [0.228, 0.342] | 0.205 | 0.031 | [0.006, 0.074] | 0.000 |
| CF (Jaccard) | 0.352 | [0.300, 0.427] | 0.245 | 0.046 | [0.006, 0.110] | 0.000 |
