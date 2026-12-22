# Timeline

When papers on ontology design patterns appeared at the Workshop on Ontology Design
and Patterns (WOP), which patterns they name as reused, and when the dataset's own
ontologies first appeared. The dataset's figures on this page are those of release
**v2.1.0**.

## WOP papers per year

The 166 papers of WOP 2009–2026, by type, as recorded by hand while
screening the proceedings for reuse. The record lists no papers for 2011 and 2020; the chart leaves those years empty.

<div id="odp-wop-years" class="odp-viz" data-src="data/timeline.json" data-key="wop.years"></div>

*Source: `scholar/input/wop.csv` (`year`, `Type`).*
{: .odp-source }

??? note "Numbers"

    | Year | Papers | ODP | Ontology | Other | Other types | Reporting reuse |
    |---|---|---|---|---|---|---|
    | 2009 | 23 | 12 | 1 | 5 | 5 | 1 |
    | 2010 | 10 | 5 | 1 | 1 | 3 | 1 |
    | 2011 | 0 | 0 | 0 | 0 | 0 | 0 |
    | 2012 | 13 | 6 | 1 | 0 | 6 | 4 |
    | 2013 | 11 | 5 | 0 | 3 | 3 | 3 |
    | 2014 | 9 | 4 | 1 | 1 | 3 | 1 |
    | 2015 | 10 | 9 | 0 | 1 | 0 | 1 |
    | 2016 | 13 | 10 | 1 | 1 | 1 | 3 |
    | 2017 | 10 | 7 | 1 | 1 | 1 | 4 |
    | 2018 | 9 | 4 | 2 | 3 | 0 | 6 |
    | 2019 | 7 | 3 | 0 | 3 | 1 | 2 |
    | 2020 | 0 | 0 | 0 | 0 | 0 | 0 |
    | 2021 | 6 | 2 | 2 | 2 | 0 | 2 |
    | 2022 | 7 | 5 | 1 | 1 | 0 | 1 |
    | 2023 | 10 | 2 | 4 | 2 | 2 | 4 |
    | 2024 | 6 | 0 | 2 | 3 | 1 | 1 |
    | 2025 | 8 | 2 | 4 | 0 | 2 | 1 |
    | 2026 | 14 | 1 | 8 | 0 | 5 | 8 |

## Papers that report reusing a pattern

43 of the 166 papers report reusing an ontology design
pattern. The bars count them per year; the line gives their share of that year's
papers.

<div id="odp-wop-reuse" class="odp-viz" data-src="data/timeline.json" data-key="wop.years"></div>

*Source: `scholar/input/wop.csv` (`ODP reused?`).*
{: .odp-source }

## The patterns the papers name

39 of the 51 mentions of a reused pattern name one
of the patterns that the dataset's GitHub and Paper &amp; Repository ontologies reuse —
21 different patterns. Each links to the [Patterns](patterns.md)
page. A paper's own new pattern is not counted as reuse.

<div id="odp-wop-names" class="odp-viz" data-src="data/timeline.json" data-key="wop.named"></div>

*Source: `scholar/input/wop.csv` (`ODP resued names`), matched to patterns by `scholar/input/wop_odp_names.csv`.*
{: .odp-source }

Names that match none of those patterns: N-ary Relation (2010); Specified Values (2010); ParticipantRole (2012); Tagging (2012); EventProcessing (2013); TypesOfEntities (2016); ParticipantRole (2023); N-ary Relation (2026); SAREF property pattern (2026); SpeciesEat (2026); SpeciesHabitat (2026); NameStub (2026).

## The dataset's ontologies over time

When the 684 kept ontologies of release **v2.1.0** first appeared, and the
date of the version the dataset holds. The dates come from
`pipeline/out/dates/ontology_dates.csv`, collected on 2026-12-21; the table is
not yet part of a release.

### The year they first appeared

GitHub counts the year of the oldest commit under the file's current path. Paper &amp;
Repository counts the year of the paper that presents the ontology, else the earliest
date written in the file (`scholar/input/pr_years.csv`). Two Paper &amp; Repository files have neither: one is served from GitHub and dated as GitHub files are, and one has no first date. A paper can
appear after the file it presents, so a first year can be later than the version date
below. DOS-DP is left out: the creation years of its ontologies were not collected, and
a year such as the Gene Ontology's would suggest that its patterns were in use that early.
A first-commit year says when the file first appeared under its current path, not when the pattern was added to it. 91 of the 634 files dated by their oldest commit reached their current path through a rename, so they can be older than the year shown; for 59 the commit does not say.

<div id="odp-first-year" class="odp-viz" data-src="data/timeline.json" data-key="dates.first_year"></div>

*Source: `pipeline/out/dates/ontology_dates.csv` (`first_date`, `first_basis`).*
{: .odp-source }

Without a first date: GitHub: 7 unknown; Paper &amp; Repository: 1 unknown.

??? note "Numbers"

    | Year | GitHub | Paper &amp; Repository |
    |---|---|---|
    | 2007 | 0 | 1 |
    | 2008 | 0 | 1 |
    | 2009 | 0 | 2 |
    | 2010 | 1 | 1 |
    | 2011 | 4 | 0 |
    | 2012 | 0 | 4 |
    | 2013 | 4 | 0 |
    | 2014 | 7 | 3 |
    | 2015 | 7 | 0 |
    | 2016 | 11 | 3 |
    | 2017 | 27 | 2 |
    | 2018 | 16 | 2 |
    | 2019 | 31 | 0 |
    | 2020 | 47 | 1 |
    | 2021 | 51 | 1 |
    | 2022 | 43 | 2 |
    | 2023 | 39 | 8 |
    | 2024 | 156 | 1 |
    | 2025 | 116 | 3 |
    | 2026 | 73 | 0 |

### The date of the version in the dataset

GitHub: the newest commit that changed the file, as of the commit the release pinned
(on the default branch when that commit is gone). Paper &amp; Repository: the same for a
file served from GitHub, else a date in the source URL, else the latest date written in
the file. DOS-DP: the release date in the source URL.

<div id="odp-version-date" class="odp-viz" data-src="data/timeline.json" data-key="dates.version_year"></div>

*Source: `pipeline/out/dates/ontology_dates.csv` (`version_date`, `version_basis`).*
{: .odp-source }

Without a version date: GitHub: 7 unknown; Paper &amp; Repository: 15 unknown; DOS-DP: 0 unknown.

??? note "Numbers"

    | Year | GitHub | Paper &amp; Repository | DOS-DP |
    |---|---|---|---|
    | 2007 | 0 | 1 | 0 |
    | 2011 | 4 | 1 | 0 |
    | 2012 | 0 | 1 | 0 |
    | 2013 | 4 | 1 | 0 |
    | 2014 | 6 | 1 | 0 |
    | 2015 | 6 | 0 | 0 |
    | 2016 | 11 | 0 | 0 |
    | 2017 | 20 | 2 | 0 |
    | 2018 | 15 | 2 | 0 |
    | 2019 | 37 | 0 | 0 |
    | 2020 | 39 | 1 | 0 |
    | 2021 | 49 | 1 | 0 |
    | 2022 | 44 | 1 | 0 |
    | 2023 | 41 | 0 | 0 |
    | 2024 | 160 | 1 | 1 |
    | 2025 | 119 | 8 | 7 |
    | 2026 | 78 | 0 | 0 |

### Reuse per pattern over time

The 12 patterns reused by the most GitHub and Paper &amp; Repository
ontologies, by the year each ontology first appeared; each cell counts ontologies, per
source. A first-commit year says when the file first appeared under its current path, not when the pattern was added to it. Six reuses by ontologies without a first date are not shown.

<div id="odp-reuse-year" class="odp-viz" data-src="data/timeline.json" data-key="dates.reuse_by_year"></div>

*Source: `pipeline/out/dates/ontology_dates.csv` (`first_date`) and the release's `views/*-reuse/pairs.csv`.*
{: .odp-source }

??? note "Numbers"

    | Pattern | Year | GitHub | Paper &amp; Repository |
    |---|---|---|---|
    | DUL | 2008 | 0 | 1 |
    | DUL | 2010 | 1 | 0 |
    | DUL | 2012 | 0 | 2 |
    | DUL | 2013 | 3 | 0 |
    | DUL | 2014 | 2 | 2 |
    | DUL | 2015 | 4 | 0 |
    | DUL | 2016 | 7 | 3 |
    | DUL | 2017 | 18 | 2 |
    | DUL | 2018 | 8 | 2 |
    | DUL | 2019 | 14 | 0 |
    | DUL | 2020 | 34 | 1 |
    | DUL | 2021 | 26 | 1 |
    | DUL | 2022 | 32 | 1 |
    | DUL | 2023 | 28 | 1 |
    | DUL | 2024 | 41 | 0 |
    | DUL | 2025 | 38 | 1 |
    | DUL | 2026 | 45 | 0 |
    | agentrole | 2007 | 0 | 1 |
    | agentrole | 2015 | 1 | 0 |
    | agentrole | 2020 | 1 | 0 |
    | agentrole | 2021 | 3 | 0 |
    | agentrole | 2022 | 2 | 1 |
    | agentrole | 2024 | 52 | 0 |
    | agentrole | 2025 | 39 | 0 |
    | situation | 2007 | 0 | 1 |
    | situation | 2009 | 0 | 1 |
    | situation | 2014 | 2 | 0 |
    | situation | 2015 | 2 | 0 |
    | situation | 2016 | 1 | 0 |
    | situation | 2017 | 2 | 0 |
    | situation | 2018 | 2 | 0 |
    | situation | 2019 | 4 | 0 |
    | situation | 2020 | 5 | 0 |
    | situation | 2021 | 2 | 0 |
    | situation | 2022 | 2 | 1 |
    | situation | 2023 | 5 | 0 |
    | situation | 2024 | 24 | 0 |
    | situation | 2025 | 5 | 0 |
    | situation | 2026 | 6 | 0 |
    | collectionentity | 2011 | 1 | 0 |
    | collectionentity | 2020 | 2 | 0 |
    | collectionentity | 2022 | 1 | 0 |
    | collectionentity | 2023 | 2 | 0 |
    | collectionentity | 2024 | 18 | 0 |
    | collectionentity | 2025 | 19 | 0 |
    | collectionentity | 2026 | 5 | 0 |
    | objectrole | 2018 | 1 | 0 |
    | objectrole | 2020 | 1 | 0 |
    | objectrole | 2021 | 20 | 0 |
    | objectrole | 2024 | 16 | 0 |
    | objectrole | 2025 | 4 | 0 |
    | participation | 2012 | 0 | 1 |
    | participation | 2014 | 0 | 1 |
    | participation | 2016 | 1 | 0 |
    | participation | 2017 | 1 | 0 |
    | participation | 2018 | 1 | 0 |
    | participation | 2019 | 5 | 0 |
    | participation | 2021 | 1 | 0 |
    | participation | 2022 | 3 | 0 |
    | participation | 2024 | 19 | 1 |
    | participation | 2025 | 4 | 0 |
    | partof | 2011 | 1 | 0 |
    | partof | 2017 | 3 | 0 |
    | partof | 2018 | 2 | 0 |
    | partof | 2019 | 6 | 0 |
    | partof | 2020 | 1 | 0 |
    | partof | 2021 | 3 | 0 |
    | partof | 2022 | 1 | 0 |
    | partof | 2024 | 10 | 0 |
    | partof | 2025 | 6 | 0 |
    | partof | 2026 | 4 | 0 |
    | sequence | 2011 | 1 | 0 |
    | sequence | 2014 | 0 | 1 |
    | sequence | 2018 | 1 | 0 |
    | sequence | 2019 | 2 | 0 |
    | sequence | 2021 | 1 | 0 |
    | sequence | 2022 | 3 | 0 |
    | sequence | 2023 | 4 | 0 |
    | sequence | 2024 | 6 | 0 |
    | sequence | 2025 | 10 | 0 |
    | sequence | 2026 | 6 | 0 |
    | timeinterval | 2012 | 0 | 2 |
    | timeinterval | 2014 | 0 | 1 |
    | timeinterval | 2016 | 2 | 0 |
    | timeinterval | 2017 | 4 | 0 |
    | timeinterval | 2018 | 2 | 0 |
    | timeinterval | 2019 | 7 | 0 |
    | timeinterval | 2020 | 2 | 0 |
    | timeinterval | 2021 | 1 | 0 |
    | timeinterval | 2024 | 6 | 0 |
    | timeinterval | 2025 | 5 | 0 |
    | timeinterval | 2026 | 1 | 0 |
    | timeindexedsituation | 2012 | 0 | 2 |
    | timeindexedsituation | 2014 | 0 | 1 |
    | timeindexedsituation | 2015 | 1 | 0 |
    | timeindexedsituation | 2017 | 3 | 0 |
    | timeindexedsituation | 2018 | 3 | 0 |
    | timeindexedsituation | 2019 | 7 | 0 |
    | timeindexedsituation | 2020 | 3 | 0 |
    | timeindexedsituation | 2021 | 1 | 0 |
    | timeindexedsituation | 2024 | 2 | 0 |
    | timeindexedsituation | 2025 | 4 | 0 |
    | timeindexedsituation | 2026 | 1 | 0 |
    | bag | 2011 | 1 | 0 |
    | bag | 2021 | 1 | 0 |
    | bag | 2023 | 2 | 0 |
    | bag | 2024 | 6 | 0 |
    | bag | 2025 | 6 | 1 |
    | bag | 2026 | 5 | 0 |
    | description | 2016 | 1 | 0 |
    | description | 2022 | 1 | 1 |
    | description | 2023 | 2 | 0 |
    | description | 2024 | 13 | 0 |
    | description | 2026 | 1 | 0 |


## Foundational papers

Foundational papers on ontology design patterns, as recorded in
`scholar/input/main_papers.csv`:

- 2005 · [Ontology Design Patterns for Semantic Web Content](https://doi.org/10.1007/11574620_21)
- 2008 · [Content Ontology Design Patterns as Practical Building Blocks for Web Ontologies](https://doi.org/10.1007/978-3-540-87877-3_11)
- 2008 · [Ontology Design Patterns for bio-ontologies: a case study on the Cell Cycle Ontology](https://doi.org/10.1186/1471-2105-9-s5-s1)
- 2009 · [Ontology design patterns](https://doi.org/10.1007/978-3-540-92673-3_10)
- 2010 · [The stimulus-sensor-observation ontology design pattern and its integration into the semantic sensor network ontology](http://ceur-ws.org/Vol-668/paper12.pdf)
- 2013 · [A Geo-ontology Design Pattern for Semantic Trajectories](https://doi.org/10.1007/978-3-319-01790-7_24)
- 2016 · [Ontology engineering with ontology design patterns: foundations and applications](https://ebooks.iospress.nl/volume/ontology-engineering-with-ontology-design-patterns-foundations-and-applications)
