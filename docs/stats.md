# Statistics

Descriptive statistics of release **v2.1.0**, computed from the files of
`release-iri/` when the site is built. Every figure keeps the three sources apart —
GitHub, Paper &amp; Repository and DOS-DP — and never pools them: the DOS-DP
ontologies are very large and their patterns are generated, so one figure over all
three would describe none of them.

Figures that other pages already show: the gate's [funnel](index.md), the six
[views](datasets.md), the most reused patterns, the reuse forms and the comparison of
constructs on [Research questions](rqs.md), and the growth per release in the
[Changelog](changelog.md).

## Licences

What the kept files say about their licence. "no licence found" means that neither
the file nor its repository states one. "licence not determined" covers three cases:
a statement that could not be identified, a file that states none when the repository
is no longer on GitHub, and a Paper &amp; Repository file that states no licence (the
publisher's web pages were not checked). The corpus distributes every file as it was
found, and [THIRD_PARTY.md](https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/blob/main/THIRD_PARTY.md)
gives the terms.

<div id="odp-licences" class="odp-viz" data-src="data/stats.json" data-key="licences"></div>

*Source: `release-iri/provenance.csv` (`license_spdx`) for the kept files of `release-iri/MANIFEST.csv`.*
{: .odp-source }

??? note "Numbers"

    | Source | Licence | Files |
    |---|---|---|
    | GitHub | no licence found | 345 |
    | GitHub | CC-BY-4.0 | 69 |
    | GitHub | MIT | 61 |
    | GitHub | Apache-2.0 | 52 |
    | GitHub | CC0-1.0 | 29 |
    | GitHub | BSD-3-Clause | 21 |
    | GitHub | licence not determined | 16 |
    | GitHub | LGPL-3.0 | 12 |
    | GitHub | GPL-3.0 | 11 |
    | GitHub | AGPL-3.0 | 6 |
    | GitHub | W3C | 5 |
    | GitHub | BSD-2-Clause | 3 |
    | GitHub | other licences (7) | 10 |
    | Paper & Repository | licence not determined | 23 |
    | Paper & Repository | CC-BY-4.0 | 9 |
    | Paper & Repository | CC-BY-3.0 | 1 |
    | Paper & Repository | CC-BY-NC-4.0 | 1 |
    | Paper & Repository | CC-BY-SA-4.0 | 1 |
    | Paper & Repository | W3C | 1 |
    | DOS-DP | CC-BY-4.0 | 4 |
    | DOS-DP | CC-BY-3.0 | 2 |
    | DOS-DP | CC0-1.0 | 1 |
    | DOS-DP | licence not determined | 1 |

## Size

Entities and triples of every kept ontology, on a logarithmic scale. GitHub and
Paper &amp; Repository share a scale; DOS-DP has a scale of its own. A median is taken
as in the release's `dataset_statistics.csv`: for an even number of ontologies, the
upper of the two middle values.

<div id="odp-sizes" class="odp-viz" data-src="data/stats.json" data-key="sizes"></div>

*Source: `release-iri/MANIFEST.csv` (`n_entities_wide`, `n_triples`).*
{: .odp-source }

??? note "Numbers"

    | Source | Ontologies | Median entities | Largest | Median triples |
    |---|---|---|---|---|
    | GitHub | 640 | 58 | 564 | 277 |
    | Paper & Repository | 36 | 57 | 848 | 264 |
    | DOS-DP | 8 | 32,095 | 193,638 | 1,423,478 |

## File formats

The syntax each kept file has, as the site build read it with the release's parser.
A file's extension does not always say it: an `.owl` file can hold Turtle. DOS-DP
ontologies are not read by the site build.

<div id="odp-formats" class="odp-viz" data-src="data/stats.json" data-key="formats"></div>

*Source: `docs/data/viewer.json` (`format`), written by `pipeline/site_graphs.py` from the release's `corpus.zip`.*
{: .odp-source }

??? note "Numbers"

    | Source | Syntax | Files |
    |---|---|---|
    | GitHub | RDF/XML | 329 |
    | GitHub | Turtle | 310 |
    | GitHub | N3 | 1 |
    | Paper & Repository | RDF/XML | 26 |
    | Paper & Repository | Turtle | 10 |

## Patterns per ontology

How many patterns each kept ontology reuses.

<div id="odp-kdist" class="odp-viz" data-src="data/stats.json" data-key="patterns_per_ontology"></div>

*Source: `release-iri/views/*-reuse/ontologies.csv` (`n_gt_patterns`).*
{: .odp-source }

??? note "Numbers"

    | Source | Patterns | Ontologies |
    |---|---|---|
    | GitHub | 1 | 512 |
    | GitHub | 2 | 72 |
    | GitHub | 3 | 30 |
    | GitHub | 4 | 2 |
    | GitHub | 5 | 8 |
    | GitHub | 6 | 2 |
    | GitHub | 7 | 2 |
    | GitHub | 8 | 2 |
    | GitHub | 9 | 1 |
    | GitHub | 11 | 9 |
    | Paper & Repository | 1 | 22 |
    | Paper & Repository | 2 | 9 |
    | Paper & Repository | 3 | 3 |
    | Paper & Repository | 5 | 1 |
    | Paper & Repository | 6 | 1 |
    | DOS-DP | 4 | 1 |
    | DOS-DP | 5 | 1 |
    | DOS-DP | 37 | 1 |
    | DOS-DP | 44 | 1 |
    | DOS-DP | 83 | 1 |
    | DOS-DP | 167 | 1 |
    | DOS-DP | 184 | 1 |
    | DOS-DP | 234 | 1 |

## Coverage

How much of its pattern each ontology–pattern pair reuses, in steps of ten points;
complete reuse falls into the last step. [Research questions](rqs.md) gives the
share of ontologies above each threshold.

<div id="odp-coverage" class="odp-viz" data-src="data/stats.json" data-key="coverage"></div>

*Source: `release-iri/views/*-reuse/pairs.csv` (`coverage_pct`).*
{: .odp-source }

??? note "Numbers"

    | Source | Coverage | Pairs |
    |---|---|---|
    | GitHub | 0–10 % | 269 |
    | GitHub | 10–20 % | 94 |
    | GitHub | 20–30 % | 100 |
    | GitHub | 30–40 % | 199 |
    | GitHub | 40–50 % | 26 |
    | GitHub | 50–60 % | 78 |
    | GitHub | 60–70 % | 63 |
    | GitHub | 70–80 % | 24 |
    | GitHub | 80–90 % | 3 |
    | GitHub | 90–100 % | 88 |
    | Paper & Repository | 0–10 % | 18 |
    | Paper & Repository | 10–20 % | 13 |
    | Paper & Repository | 20–30 % | 9 |
    | Paper & Repository | 30–40 % | 6 |
    | Paper & Repository | 40–50 % | 0 |
    | Paper & Repository | 50–60 % | 5 |
    | Paper & Repository | 60–70 % | 3 |
    | Paper & Repository | 70–80 % | 3 |
    | Paper & Repository | 80–90 % | 0 |
    | Paper & Repository | 90–100 % | 3 |
    | DOS-DP | 0–10 % | 0 |
    | DOS-DP | 10–20 % | 0 |
    | DOS-DP | 20–30 % | 0 |
    | DOS-DP | 30–40 % | 0 |
    | DOS-DP | 40–50 % | 4 |
    | DOS-DP | 50–60 % | 71 |
    | DOS-DP | 60–70 % | 7 |
    | DOS-DP | 70–80 % | 2 |
    | DOS-DP | 80–90 % | 18 |
    | DOS-DP | 90–100 % | 656 |

## Patterns reused together

Ontologies that reuse two or more patterns: 128 of the 640 GitHub ontologies; 14 of the 36 Paper & Repository ontologies; 8 of the 8 DOS-DP ontologies. The bars are the pattern
pairs found together most often; a group of pairs found equally often is listed whole
or not at all. GitHub: the next five pairs, found together in 11 ontologies each, are not listed. Paper & Repository: the next 28 pairs, found together in one ontology each, are not listed. DOS-DP: 8,385 pattern pairs occur together in three ontologies each and none more often, so none is listed.

<div id="odp-coreuse" class="odp-viz" data-src="data/stats.json" data-key="co_reuse"></div>

*Source: `release-iri/views/*-reuse/pairs.csv`, joined with itself on `ontology_id`.*
{: .odp-source }

??? note "Numbers"

    | Source | Pattern | Pattern | Ontologies |
    |---|---|---|---|
    | GitHub | agentrole | objectrole | 20 |
    | GitHub | timeindexedsituation | timeinterval | 19 |
    | GitHub | bag | collectionentity | 15 |
    | GitHub | description | situation | 15 |
    | GitHub | participation | situation | 13 |
    | GitHub | agentrole | collectionentity | 12 |
    | GitHub | agentrole | situation | 12 |
    | GitHub | description | descriptionandsituation | 12 |
    | GitHub | participation | timeindexedsituation | 12 |
    | GitHub | participation | timeinterval | 12 |
    | Paper & Repository | timeindexedsituation | timeinterval | 3 |
    | Paper & Repository | DUL | IOLite | 2 |
    | Paper & Repository | actorODP | resourceODP | 2 |
    | Paper & Repository | agentrole | situation | 2 |
    | Paper & Repository | participation | timeindexedsituation | 2 |
    | Paper & Repository | participation | timeinterval | 2 |
    | Paper & Repository | processODP | resourceODP | 2 |

## Pattern libraries

Where the reused patterns come from: the ODP portal's repository, files that only
Paper &amp; Repository entries attach, and the DOS-DP templates. A pattern counts
once per source. The catalogue is extended in major versions only, so a pattern
first reused in a minor version shows as "not catalogued".

<div id="odp-libraries" class="odp-viz" data-src="data/stats.json" data-key="libraries"></div>

*Source: `release-iri/views/*-reuse/pairs.csv`, `release-iri/evidence/pairs_evidence.csv` and `release-iri/evidence/catalogue.csv` (`library`).*
{: .odp-source }

??? note "Numbers"

    | Source | Library | Patterns |
    |---|---|---|
    | GitHub | ODP portal (ODPA) | 48 |
    | Paper & Repository | ODP portal (ODPA) | 14 |
    | Paper & Repository | attached by papers only | 10 |
    | DOS-DP | DOS-DP | 420 |

## GitHub repositories

The 640 kept GitHub files come from 265 repositories of
200 owners. 164 repositories hold one file each, and the
largest holds 48. The largest repository holds 7.5 % of the
files, the largest owner 14.7 %. The chart and its table name no
repository and no owner: many are personal accounts.

<div id="odp-repos" class="odp-viz" data-src="data/stats.json" data-key="repositories"></div>

*Source: `release-iri/provenance.csv` (`repository`) for the kept GitHub files.*
{: .odp-source }

??? note "Numbers"

    | Repositories or owners | Share of files (repositories) | Share of files (owners) |
    |---|---|---|
    | the largest | 7.5 % | 14.7 % |
    | the 5 largest | 21.7 % | 24.4 % |
    | the 10 largest | 28.8 % | 33.1 % |

## Discovery

When and how the kept files were found: the original GitHub search, each scheduled
harvest, the Paper &amp; Repository search and the DOS-DP releases. These are the
dates the files were collected, not the age of the ontologies.

<div id="odp-discovery" class="odp-viz" data-src="data/stats.json" data-key="discovery"></div>

*Source: `release-iri/provenance.csv` (`source_kind`, `harvest_run`, `retrieved_at`).*
{: .odp-source }

??? note "Numbers"

    | Source | Found by | Collected | Files |
    |---|---|---|---|
    | GitHub | original search | 2025-10-30 | 474 |
    | GitHub | harvest of 2026-11-08 | 2026-11-08 | 157 |
    | GitHub | harvest of 2026-12-01 | 2026-12-01 | 9 |
    | Paper & Repository | papers and repositories | 2025-09-27 to 2026-12-18 | 36 |
    | DOS-DP | DOS-DP releases | 2025-02-19 to 2025-10-10 | 8 |
