# Filters and parameters

Two kinds of filter exist here and they must not be confused.

<div class="odp-split" markdown>

<div class="odp-panel odp-panel--a" markdown>
### Dataset filters
Decide what is **in** the high-quality dataset. These are the methodological
contribution and are reported as findings, not hidden as housekeeping.
</div>

<div class="odp-panel odp-panel--b" markdown>
### Stage filters
Practical limits on **one computation**. They never remove an ontology from the
dataset — they mean "this step could not process it", and every exclusion is
recorded with its reason.
</div>

</div>

!!! success "The dataset has no size limit"
    A 1 GB ontology is a legitimate corpus member. Size constrains only the
    embedding stage. Verified: **zero** ontologies are excluded for size.

## What each rule removes

<div id="odp-rules" class="odp-viz" data-src="data/rules.json"></div>

| Portion | Rule | Removed | Share |
|---|---|---:|---:|
| GitHub | Unparseable | 424 | 11.5% |
| GitHub | Is a pattern copy | 183 | 5.0% |
| GitHub | Duplicate of another | 331 | 9.0% |
| GitHub | Stub / too small | 1,658 | 45.1% |
| GitHub | No pattern overlap | 442 | 12.0% |
| Paper &amp; Repository | Unparseable | 1 | 1.3% |
| Paper &amp; Repository | Is a pattern copy | 23 | 29.5% |
| Paper &amp; Repository | Duplicate of another | 0 | 0.0% |
| Paper &amp; Repository | Stub / too small | 0 | 0.0% |
| Paper &amp; Repository | No pattern overlap | 19 | 24.4% |
| DOS-DP | Unparseable | 0 | 0.0% |
| DOS-DP | Is a pattern copy | 0 | 0.0% |
| DOS-DP | Duplicate of another | 0 | 0.0% |
| DOS-DP | Stub / too small | 0 | 0.0% |
| DOS-DP | No pattern overlap | 0 | 0.0% |

## Every removal was re-verified

An independent checker re-derives each removal from the source files without
reading the gate's verdict. A removal it cannot reproduce is `DISPUTED`.

| Rule | Removed | Re-verified | Disputed |
|---|---:|---:|---:|
| Unparseable | 425 | 425 | 0 |
| Is a pattern copy | 206 | 206 | 0 |
| Duplicate of another | 331 | 331 | 0 |
| Stub / too small | 1,658 | 1,658 | 0 |
| No pattern overlap | 461 | 461 | 0 |

Per-ontology evidence ships with the release under `audit/removed_<rule>.csv`,
so any exclusion can be inspected and challenged.
