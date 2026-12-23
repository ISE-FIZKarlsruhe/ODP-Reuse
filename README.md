# ODP-Reuse — a quality-gated benchmark of Ontology Design Pattern reuse

Which ontologies **actually** reuse Ontology Design Patterns, and how much of each
pattern do they reuse? This repository harvests candidate ontologies from code
repositories, publications and ontology portals, verifies reuse entity by entity,
and publishes the result as an **unfiltered corpus plus six quality-gated views**.

Every ontology carries a gate verdict and, where it was excluded, the rule and the
evidence for the exclusion — so any rule can be disputed and re-run rather than
taken on trust.

| | |
|---|---|
| Ontologies in the corpus | **3,776** |
| Pass the quality gate | **684** (18.1%) — GitHub 640 · Paper & Repository 36 · DOS-DP 8 |
| Verified reuse pairs | **1,762** over **478** distinct patterns |
| Reuse a pattern *in full* | **82** ontologies |

These are the numbers of dataset v2.1.0. v2.0.0 corrected the gate and re-gated
every file ([`CHANGELOG.md`](CHANGELOG.md)); `release-iri/history.csv` has the
totals of every version.

📖 **[Full documentation](https://ise-fizkarlsruhe.github.io/ODP-Reuse/)** ·
💾 **[Data on Zenodo](https://doi.org/10.5281/zenodo.17751740)** ·
🚀 **[How to use the dataset](https://ise-fizkarlsruhe.github.io/ODP-Reuse/using/)**

## Get the data

The corpus itself (several GiB of OWL) lives on Zenodo. The **tables** — the
ontology-to-pattern mapping, per-view statistics, the manifest and the audit — are
in this repository under `release-iri/` and are what most users need:

```python
import pandas as pd
pairs = pd.read_csv("release-iri/views/github-reuse/pairs.csv")
M = pairs.pivot_table(index="ontology_id", columns="pattern",
                      values="n_reused_entities", fill_value=0)
```

`release-iri/MANIFEST.csv` is the unfiltered record of every discovered ontology
(3,776 in v2.1.0) with `stage_reached` and `drop_reason`, so you can re-derive a corpus under your own
gate instead of ours. See [Using the dataset](https://ise-fizkarlsruhe.github.io/ODP-Reuse/using/)
for the column reference and the three traps worth knowing about — chiefly that
`coverage_pct` is a share of the *pattern*, and that the three portions must never
be pooled into one average.

## Layout

| Path | What it is |
|---|---|
| `release-iri/` | the release: manifest, six views, gate summary, audit evidence, provenance (`provenance.csv`, `evidence/`) and what each version changed (`additions/`, `changes/`) |
| `pipeline/` | the six-stage pipeline — discover · repair · normalise · gate · audit · publish |
| `use-cases/odp-extraction/` | UC1 — the corpus as **ground truth** for unsupervised ODP extraction |
| `use-cases/odp-recommendation/` | UC2 — the corpus as **training signal** for ODP recommendation |
| `MultiSource/`, `scholar/` | the harvesters: ontology discovery, and the ODP literature survey |
| `docs/` | the documentation site (MkDocs), generated from the release |
| `mse-release/` | a separate release (MSE-ODP): candidate ODPs extracted from materials-science ontologies, with its own README and changelog |
| `THIRD_PARTY.md` | which files of the release are third-party, and under which licences |

## Reproducing

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### The release reproduces from the archive

What reproduces exactly is the release: the corpus archived on Zenodo, run
through the released gate, yields `release-iri/MANIFEST.csv` row for row.
[`reproduce.yml`](.github/workflows/reproduce.yml) checks this monthly and on
every change to the gate. A value corrected after its release (CHANGELOG.md
names each correction) is checked as corrected: the job compares the published
version's rows and lists those that main has since corrected to exactly what
the re-run gives.

The gate runs in the order the release was built. Each version after v1.2.0
added ontologies and gated them against those already published, so a new copy
of a published file is a duplicate of the published row even when its id sorts
first. `--additions` replays that: first the ontologies no
`release-iri/additions/v*.csv` lists, then each version's additions in turn.
Without it, 41 rows of v1.3.0 would differ: they are 15 groups of identical
files, and run all at once the gate would keep the new copy's id. By hand:

```bash
pip install -r pipeline/requirements-reproduce.txt     # the pinned RDF parser
record=$(python -c "import json; print(json.load(open('release-iri/archive.json'))['zenodo_record'])")
curl -L -o corpus.zip "https://zenodo.org/api/records/$record/files/corpus.zip/content"
unzip -q corpus.zip                                     # -> corpus/{github,noOBO,OBO}/

# 1. every archived ontology file is byte-identical to the one the gate hashed
python pipeline/verify_reproduction.py hashes --manifest release-iri/MANIFEST.csv --corpus corpus

# 2. re-running the gate gives the released verdicts
mkdir regate-root
ln -s "$PWD/corpus/github" regate-root/github_dataset   # the gate's name for it
ln -s "$PWD/corpus/noOBO"  regate-root/noOBO
ln -s "$PWD/corpus/OBO"    regate-root/OBO
python pipeline/build_manifest.py --data-root regate-root --out regate --max-mb 100
python pipeline/verify_reproduction.py compare --release release-iri/MANIFEST.csv \
    --regated regate/MANIFEST.csv --additions release-iri/additions
```

`--max-mb 100` skips re-parsing the five largest ontologies (`noOBO/cco` alone is
1.1 GB and 15.7 M triples, far more than a 16 GB machine can hold in rdflib);
step 1 still checks their files. `--max-mb 0` re-parses everything. On Windows,
unpack to a short path such as `C:\c`: without long-path support, ontology paths
under a deep folder exceed 260 characters and silently fail to open.

v1.2.0, the last version gated all at once, is rebuilt from a gated manifest
with the commands below; harvest versions add to it with `merge_harvest.py`
(see [Re-harvesting](#re-harvesting-finds-what-is-new-it-does-not-reproduce)).
A major version, such as v2.0.0, gates the whole archive again, in the order it
was built, with `pipeline/rebuild_release.py`, and lists what that changed in
`release-iri/changes/`.

```bash
python pipeline/audit_filters.py --manifest regate/MANIFEST.csv --data-root regate-root --out regate/audit
python pipeline/build_release.py --manifest regate/MANIFEST.csv --data-root regate-root --out release-iri
python pipeline/site_graphs.py build --release release-iri --cache .cache/corpus --out docs   # the viewer's graphs (downloads corpus.zip)
python pipeline/gen_site.py                             # regenerate docs/ from the release
```

The harvester and the reproduction checks have tests:

```bash
python -m pytest MultiSource/tests pipeline/tests
```

### Re-harvesting finds what is new; it does not reproduce

Harvesting is **not** re-runnable to the same result: it queries live APIs
(GitHub, BioPortal, MatPortal, LOV), so the reproducible artefact is the
archived Zenodo deposition, not a re-run of the harvester.
[`harvest.yml`](.github/workflows/harvest.yml) re-harvests
the GitHub portion every quarter (1 January, April, July and October; monthly
up to v1.4.0), searching the release's 144 pattern IRIs plus
any the ODPA repository has published since, labelled separately. Files in the
pattern libraries themselves (`odpa/patterns-repository`, and this repository's
own pattern copies under `docs/patterns/`) are not kept: they publish the
patterns rather than reuse them, and the release holds none of them. Nor are the
files of the GitHub owners listed in `MultiSource/excluded_owners.csv` (from
v2.0.0 on, the first author's own account, whose test and generated ontologies
v2.0.0 removed).

A harvest only **adds** to the release. Code search returns at most 1,000 files
per query and ranks them differently on every run, so a harvest that does not
return a released ontology says nothing about it: after the first full harvest,
88 of 100 sampled "missing" files were still at the same path.
[`pipeline/merge_harvest.py`](pipeline/merge_harvest.py) keeps every released
row, file and verdict, and gates only the ontologies the release does not have
(against the release, so a new copy of a released file is a duplicate of the
released row):

```bash
cd pipeline
python merge_harvest.py --release ../release-iri \
    --harvest-manifest ../harvest/out/MANIFEST.csv --harvest-root ../harvest \
    --additions ../harvest/corpus-additions --report ../harvest/merge
python write_release_readme.py --release ../release-iri --keep-hashed-note
```

When a quarterly harvest adds something,
[`publish-release.yml`](.github/workflows/publish-release.yml) publishes it as
the next minor version with no manual step: a Zenodo version under the concept
DOI, a git tag, a GitHub Release, and an entry in [`CHANGELOG.md`](CHANGELOG.md)
and `release-iri/history.csv`, from which the
[changelog page](https://ise-fizkarlsruhe.github.io/ODP-Reuse/changelog/) draws
the dataset's history. It publishes nothing unless every check passes: the
update only adds, the gate is the released gate, the new version builds on the
archived one, and every file in the new archive matches the hash in
`MANIFEST.csv`. A dry run checks and assembles everything and publishes
nothing:

```bash
gh workflow run publish-release.yml -f run_id=<harvest run id> -f dry_run=true
```

Ontologies found by reading papers (the Paper and Repository search) are added the
same way, as a minor version, from a reviewed list instead of a harvest. Each row of
the list (`scholar/input/pr_additions_v2.1.0.csv` is the first) names an ontology
file and the pattern files the paper says it reuses, each by a URL (pinned to a
commit where the host has commits, otherwise to a Web Archive snapshot) and the
sha256 of the reviewed copy;
[`pipeline/stage_pr_additions.py`](pipeline/stage_pr_additions.py) downloads them
and stops, staging nothing, if any file differs from its hash.
[`add-paper-repository.yml`](.github/workflows/add-paper-repository.yml) then
gates, merges and checks the additions exactly as `harvest.yml` does, and hands
them to `publish-release.yml`:

```bash
gh workflow run add-paper-repository.yml --ref main \
  -f list=scholar/input/pr_additions_v2.1.0.csv \
  -f origin="the Paper & Repository review of the WOP 2025 and 2026 proceedings" \
  -f publish=dry-run        # then publish=yes
```

Google's Custom Search JSON API, used for the original harvest, shuts down on
2027-01-01. Credentials for a fresh harvest go in `.env` — see `env.example`.

## Use cases

Two demonstrations that the corpus is *consumable*, not merely descriptive:

- **UC1 · extraction** — recover ODP instances from an ontology with no
  knowledge of which patterns it reuses: structural walk embedders
  (OWL2Vec\*-style and RDF2Vec-style) with clustering, the two published
  extraction methods (Asprino et al., step 1; Ławrynowicz et al.) and structural
  reference points, scored by ARI over all host entities, with the IRI-hashed
  twin as the headline. See
  [`use-cases/odp-extraction/`](use-cases/odp-extraction/README.md).
- **UC2 · recommendation** — recommend the ODPs a new ontology should reuse,
  under the protocol frozen in
  [`use-cases/odp-recommendation/PROTOCOL.md`](use-cases/odp-recommendation/PROTOCOL.md)
  before the v2.0.0 run: grouped cross-validation, so that no repository or
  near-duplicate spans training and test, recommenders with and without the
  reuse matrix, and Holm-corrected tests.

The results of both use cases are computed on v2.1.0:
`use-cases/odp-extraction/stats/uc1-v210/` and
`use-cases/odp-recommendation/results_v2.1.0/stats/`. The UC2 figure that earlier versions gave here (+0.805 MAP over
documentation-only recommendation, n = 89) is withdrawn: it was measured with a
split that put same-repository siblings of most test ontologies into training
([`CHANGELOG.md`](CHANGELOG.md), v2.0.0).

Read `use-cases/*/CAVEATS.md` **before citing any number** — each records which
claims survive a paired significance test and which do not.

## Citation

Cite the dataset via its Zenodo concept DOI, which always resolves to the latest
version: [10.5281/zenodo.17751740](https://doi.org/10.5281/zenodo.17751740).
Machine-readable metadata is in [`CITATION.cff`](CITATION.cff). The accompanying
paper reports v2.1.0: to refer to its numbers, or to reproduce them, use that
version by its version DOI,
[10.5281/zenodo.25396759](https://doi.org/10.5281/zenodo.25396759) (the DOI of
every version is in `release-iri/history.csv`). The paper's citation will be
added here once it is published.

## License

Code is [MIT](LICENSE). The authors' **data** — the views, the derived tables,
the statistics and the documentation — is **CC BY 4.0**, as recorded in
`CITATION.cff` and on Zenodo.

The corpus (`corpus.zip` on Zenodo) redistributes third-party ontology and
pattern files as they were found; each keeps its own upstream licence, and many
state none. [`THIRD_PARTY.md`](THIRD_PARTY.md) says which files are third-party
and summarises their licences; the release's `provenance.csv` gives the source and
licence of every corpus file. The IRI-hashed twin (`corpus-hashed.zip`) holds
adaptations of these files: its copies of share-alike (CC BY-SA) and GPL-licensed
files are adaptations under those licences, not under CC BY 4.0, and the 15 files
whose licence allows no adaptations (13 under CC BY-ND 3.0, 2 whose own licence
statement is CC BY-NC-ND 3.0) are in `corpus.zip` but not in the twin.

**Removal on request.** A rights holder who wants a file removed can open an
issue at https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/issues, naming the file by
its `dataset` and `ontology_id`.
