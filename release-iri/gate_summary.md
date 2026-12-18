# Quality-gate attrition

Counts are per dataset; each ontology is attributed to the FIRST rule
it fails, so the columns partition `discovered`.

| dataset | discovered | dropped_G1_parse | dropped_G2_pattern_copy | dropped_G3_duplicate | dropped_G4_substantive | dropped_G5_has_gt | dropped_G6_complete_reuse | kept_reuse | kept_complete_reuse |
|---|---|---|---|---|---|---|---|---|---|
| github | 3678 | 424 | 183 | 331 | 1658 | 442 | 0 | 640 | 72 |
| noOBO | 90 | 2 | 24 | 0 | 0 | 28 | 0 | 36 | 2 |
| OBO | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 8 |

Rules: G1 parseable, G2 not a pattern copy, G3 not a duplicate,
G4 substantive (>=1 own entities), G5 has ground truth,
G6 complete reuse (variant membership). See odpqual/gate.py.
