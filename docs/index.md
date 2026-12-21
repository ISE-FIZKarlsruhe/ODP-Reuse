---
hide: [navigation]
---

<div class="odp-hero" markdown>

# Are design patterns *actually* reused in ontologies? { .odp-hero-title }

We went looking, in 3,776 ontologies harvested from code repositories,
scholarly publications and ontology portals. Most of what we found could not be
used — and **why** is the interesting part.

<div class="odp-stat-row" markdown>
<div class="odp-stat odp-stat--muted"><b>3,776</b><span>ontologies harvested</span></div>
<div class="odp-stat odp-stat--hero"><b>684</b><span>survive the quality gate</span></div>
<div class="odp-stat"><b>1,762</b><span>verified reuse pairs</span></div>
<div class="odp-stat"><b>478</b><span>distinct patterns</span></div>
<div class="odp-stat"><b>709</b><span>fully reused</span></div>
</div>

<span class="odp-version">version v2.1.0</span>

</div>

## Only 18% of what we harvested is usable

Every ontology is tested by six rules, in order. Each is attributed to the
**first** rule it fails, so the bands below partition the corpus exactly. Hover a
band to see what it means.

<div id="odp-funnel" class="odp-viz" data-src="data/funnel.json"></div>

!!! tip "This is the finding, not an apology"
    A benchmark built from web-harvested ontologies is only as good as its
    filtering. Publishing the corpus **unfiltered**, with the verdict and the
    evidence for every exclusion, is what makes the gate falsifiable — you can
    disagree with any rule and re-run it.

## What is here

<div class="odp-cards" markdown>

[:material-pipe: **The pipeline**<br><small>How the corpus is discovered, repaired, gated and released — with every parameter.</small>](pipeline.md){ .odp-card }

[:material-filter-variant: **The filters**<br><small>Six rules, what each removes and why, with the counts and the evidence.</small>](filters.md){ .odp-card }

[:material-chart-box: **Research questions**<br><small>How widespread reuse is, the structural roles reused entities take, and the constructs ontologies add to their patterns.</small>](rqs.md){ .odp-card }

[:material-rocket-launch: **Use cases**<br><small>The dataset as ground truth for pattern extraction, and as training signal for pattern recommendation.</small>](use-cases.md){ .odp-card }

[:material-graph: **Patterns**<br><small>Every reused pattern, rendered as an interactive graph.</small>](patterns.md){ .odp-card }

[:material-download: **Get the data**<br><small>Zenodo for the corpus, this repository for the tables.</small>](download.md){ .odp-card }

[:material-replay: **Reproduce**<br><small>Every command, in order: environment, corpus, gate, RQ tables, both use cases, this site.</small>](reproduce.md){ .odp-card }

</div>
