View `content`, mask `query`.

| Recommender | GitHub MAP (n=346, 82 groups) | 95% cluster CI | P@1 | Paper & Repo MAP (n=18, 8 groups) | 95% cluster CI | P@1 |
|---|---|---|---|---|---|---|
| *No information* | | | | | | |
| Random ranking | 0.067 | [0.061, 0.075] | 0.041 | 0.148 | [0.111, 0.204] | 0.089 |
| *Pattern documentation only* | | | | | | |
| Doc2Vec content matching (dagger) | 0.066 | [0.034, 0.133] | 0.046 | 0.406 | [0.150, 0.612] | 0.356 |
| Embedding retrieval | 0.152 | [0.106, 0.180] | 0.116 | 0.650 | [0.339, 0.839] | 0.611 |
| *With the ODP-Reuse reuse matrix* | | | | | | |
| Popularity prior | 0.164 | [0.140, 0.204] | 0.070 | 0.019 | [0.004, 0.047] | 0.000 |
| CF (embedding similarity) | 0.264 | [0.223, 0.316] | 0.184 | 0.026 | [0.005, 0.061] | 0.000 |
| CF (Jaccard) | 0.315 | [0.267, 0.397] | 0.222 | 0.038 | [0.006, 0.088] | 0.000 |
