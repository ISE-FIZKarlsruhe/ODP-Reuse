# Third-party content

The ODP-Reuse release redistributes ontology files and pattern files written by
other people. This file says which parts of the release are third-party and under
which terms each part stands. The release's `provenance.csv` records the source,
retrieval date and licence of every corpus file. `pipeline/build_provenance.py`
writes it.

## What is third-party

| Path in the release | What it holds | Whose |
|---|---|---|
| `corpus/<dataset>/<ontology_id>/<file>` | the ontology files of the three datasets: GitHub (`github`), Paper and Repository (`noOBO`) and DOS-DP (`OBO`) | their authors |
| `corpus/<dataset>/<ontology_id>/patterns/` | copies of the pattern files each ontology is compared with | the pattern libraries' authors (below) |
| `corpus-hashed/` | the corpus with every IRI replaced by a hash: adapted copies of the files above, without the 15 files whose licence allows no adaptations (its `licence_exclusions.csv` lists them) | as above |

Everything else is the authors' own work: the tables (`MANIFEST.csv`, `views/`,
`audit/`, `additions/`, `history.csv`, the gate summaries, the evidence tables and
`provenance.csv`), the documentation and the code.

The corpus files are redistributed as they were found, except for 68 that were
changed after retrieval. `provenance.csv` records this check for every row, in its
`content_check` column:

- `sha256`: the file is byte-identical to the file as retrieved.
- `modified`: the file was changed after retrieval. This applies to 68 files
  (57 GitHub, 11 Paper and Repository):
  - 40 had a missing `@prefix rdfs:` declaration added;
  - 28 were re-serialised as RDF/XML from Turtle, N-Triples or OWL functional syntax.

  v2.0.0 restored two more such files, `github/Data2Semantics_raw2ld_config` and
  `noOBO/eventexample`, to the bytes first retrieved: their earlier copies were
  re-serialisations that named the directory they were made in
  (`changes/v2.0.0-restored.csv`).
- `no_file`: the download failed, so the corpus holds no ontology file for the row
  (53 GitHub rows, all dropped by the quality gate at G1).

## Licences of the ontology files

Each file keeps its upstream licence. Putting it in this release does not change
that licence, and the CC BY 4.0 licence of the release does not apply to it.

`provenance.csv` gives each file's licence in two columns:

- `license_spdx`: the licence as an SPDX identifier.
- `license_source`: where that licence comes from.
  - For a GitHub file, it is the repository's licence, read from the GitHub API on
    8 and 9 December 2026, one call per repository.
  - If the repository has no licence, GitHub cannot identify it, or the repository
    is gone, it is the licence the file states in its header (`dcterms:license`,
    `cc:license` and the like).
  - For the other datasets, it is always the licence the file states.

The values `NONE` and `NOASSERTION` mean:

- `NONE`: neither the repository nor the file states a licence.
- `NOASSERTION`, in one of three cases:
  - a licence is stated but could not be identified (`license_in_file` holds the
    file's statement);
  - the repository is no longer on GitHub and the file states no licence;
  - a Paper and Repository file states no licence. The publisher's web pages were
    not checked for these files.

The table counts the 3,711 ontology files of v2.0.0. Its MANIFEST has 3,764 rows:
the 3,779 of v1.4.0 without the 15 that v2.0.0 excludes. The 53 `no_file` rows hold
no file and are not counted.

| Licence | GitHub (3,625 files, 603 repositories) | Paper and Repository (78) | DOS-DP (8) |
|---|---:|---:|---:|
| none stated (`NONE`) | 1,806 | – | – |
| none stated in the file, publisher not checked (`NOASSERTION`) | – | 56 | – |
| CC BY 2.0–4.0 | 822 | 12 | 6 |
| CC BY-SA 3.0–4.0 | 40 | 4 | – |
| CC0 1.0 | 62 | 1 | 1 |
| Apache-2.0, MIT, BSD, W3C, ODC-By, ISC | 565 | 2 | – |
| GPL, AGPL, LGPL, EUPL, EPL | 230 | – | – |
| CC BY-NC or CC BY-ND (any version) | 25 | 1 | – |
| stated, not identified (`NOASSERTION`) | 69 | 2 | 1 |
| repository gone, none in the file (`NOASSERTION`) | 6 | – | – |

- **GitHub:** the commonest licences are CC-BY-4.0 (803), Apache-2.0 (251), MIT (221),
  GPL-3.0 (174), CC0-1.0 (62) and BSD-3-Clause (57).
- **DOS-DP:** the eight OBO ontologies state their own licences:
  - CC BY 4.0: cl, go, maxo and mondo;
  - CC BY 3.0: uberon and zp;
  - CC0: upheno;
  - HPO's own licence (https://hpo.jax.org/app/license): hp.

### Terms that limit reuse

- **No licence (1,806 GitHub files from 253 repositories):** no licence grants
  rights to reuse these files.
- **Non-commercial (13 files: 12 GitHub, 1 Paper and Repository):** these files may
  not be used commercially.
- **No derivatives (13 GitHub files, CC BY-ND 3.0; all are VoID descriptions of
  the openphacts platform, removed by the gate at G4):** these files may be shared
  only unchanged. `corpus.zip` holds them unchanged; from v2.0.0 on the hashed
  twin (`corpus-hashed.zip`) leaves them out, and its `licence_exclusions.csv`
  lists them. Up to v1.4.0 the twin held hashed copies of them. The twin also
  leaves out 2 GitHub files, `fair-workflows_openpredict_plex_tbox` 0.1.1 and
  0.1.2: their repository licence is CC BY 4.0, but the files themselves state
  CC BY-NC-ND 3.0.
- **Share-alike and copyleft (44 CC BY-SA files; 230 under GPL, AGPL, LGPL, EUPL or
  EPL):** changed versions must be shared under the same terms. The hashed twin's
  copies of these files are adaptations: each stays under the licence of the file
  it was made from (CC BY-SA, GPL and the like), not under CC BY 4.0.

To list the files of any group, filter `provenance.csv` on `license_spdx`.

## Pattern libraries

| Library | Source | Licence | How it was determined |
|---|---|---|---|
| ODP portal, ODPA patterns-repository | github.com/odpa/patterns-repository, commit bab4d82 | none declared. 7 of its 278 RDF files state a licence: CC BY 4.0 (4), CC BY-SA 4.0 (2) and Apache-2.0 (1) | GitHub API (no licence), no LICENSE file, file headers |
| Manchester ODP Public Catalog | www.gong.manchester.ac.uk/odp/ (ontology IRIs); 12 of the 17 files name their entities under odps.sourceforge.net/odp/ | GPLv2, declared by the SourceForge project "odps" (Ontology Design Patterns). The 17 files state none | sourceforge.net/projects/odps, 9 December 2026; the catalogue site did not respond |
| DOS-DP | the templates come from the OBO ontologies' own repositories (for example purl.obolibrary.org/obo/uberon/patterns/). The DOS-DP specification and tools are at github.com/INCATools/dead_simple_owl_design_patterns | the OWL files state none, and the templates' licences were not checked. The INCATools repository is GPL-3.0 | file headers; GitHub API for INCATools |
| IS-ODP | github.com/hsu-aut/Industrial-Standard-Ontology-Design-Patterns (archived; last push December 2021) | MIT | LICENSE file, GitHub API |

The release copies pattern files into `patterns/` as follows:

- **GitHub ontologies:** every attached pattern file is a file of the ODPA library.
- **Paper and Repository ontologies:**
  - ODPA files;
  - one Manchester file;
  - patterns from outside the four libraries, for example the CEON ODPs (CC BY 4.0),
    W3C SSN (W3C licence) and musicalobject (CC BY-SA 4.0). Most of these state no
    licence.
- **DOS-DP ontologies:** OWL files generated from the DOS-DP templates the ontology
  uses. Some also hold the ontology's own classes made with the template, for
  example HP or ZP classes, so their content comes from the OBO ontologies above.
  The files state no licence.

## Third-party files in this repository

The git repository does not hold the corpus: `release-*/corpus/` and
`release-*/corpus-hashed/` are git-ignored. It does hold two sets of third-party
files, each under its own licence as stated in the file:

- **`docs/patterns/`:** the 58 patterns reused by the GitHub and Paper and Repository
  ontologies (v2.1.0), each in OWL and Turtle (116 files), rendered on the documentation site.
  - 108 files state no licence.
  - 6 state CC BY 4.0 (the CEON actor, process and resource patterns) and 2 CC BY-SA 4.0
    (notepattern).
- **`use-cases/odp-extraction/stats/mseo/_download/`:** the 29 materials-science
  ontologies on which the extraction use case's statistics are computed,
  downloaded by `use-cases/odp-extraction/tools/update_corpus.py`.
  - 12 state CC BY 4.0, 3 CC BY 3.0, 3 CC0, 1 MIT and 1 CC BY-SA 4.0.
  - 3 state a licence without an SPDX identifier:
    - CCO names the BSD 3-Clause licence in words;
    - OM names "Creative Common License, version 4.0" without saying which one;
    - SAREF links to the ETSI software licence.
  - 6 state none.

The documentation site also serves, from its own host, files that its build
downloads (MkDocs Material's privacy plugin): the Outfit and JetBrains Mono fonts
(SIL Open Font License 1.1), D3 v7 (ISC licence) and Mermaid (MIT licence). They
are not in the repository.

The site's graph viewer also serves drawings of the kept GitHub and Paper and
Repository ontologies (`docs/graphs/`, with the index `docs/data/viewer.json`). The
site build makes them from the release's `corpus.zip` on Zenodo
(`pipeline/site_graphs.py`); they are not in the repository. Each drawing carries the
file's triples as Turtle, without email addresses, and links to the file's source.
A file whose licence allows no adaptations is not drawn, by the same rule that keeps
such files out of the hashed twin.

## The authors' own material

- **Data:** the tables, views, statistics, evidence tables, `provenance.csv` and
  documentation are licensed under CC BY 4.0.
- **Code:** MIT (`LICENSE`).

## Removal requests

A rights holder who wants a file removed can open an issue at
https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/issues. Name the file by its
`dataset` and `ontology_id`. The same notice is in the repository's `README.md`,
the release's `README.md` and the Zenodo description.
