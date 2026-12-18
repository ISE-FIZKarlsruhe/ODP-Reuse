# Cross-validation groups

Ontologies that share a source must fall on the same side of every split and
be resampled together. Otherwise a similarity-based recommender is scored on
copies of its own training data: in the original split, 56 of the 89 GitHub
test ontologies had a same-repository sibling in training (review item M10).
UC2 (`recobench.run`) and UC1 (`score_uc1.py --groups`) read the same frozen
file, so both use cases split and resample by the same groups.

## Files

| File | What it is |
|---|---|
| `noOBO_families.csv` | Curated input: every Paper & Repository id (all 90 rows of the dataset in v2.1.0, gated or not; v2.0.0 had 78) and its project family, with the `basis` for each row. A family is a shared namespace or project, shared authors, or one module importing another module that is not itself a catalogue pattern. Pattern imports are the reuse signal, so they never link two ontologies. |
| `<version>/groups.csv` | The frozen groups of a release (`v2.0.0/`, `v2.1.0/`). Columns: `dataset, ontology_id, base_group, group`. One row per gated ontology of `github` and `noOBO`. `group` is the cross-validation group. |
| `<version>/near_duplicates.csv` | The near-duplicate pairs behind the merges. Columns: `dataset, a, b, entity_jaccard, token_jaccard, same_base_group`. |
| `<version>/summary.json` | The inputs by file name and sha256 (no paths), the parser fingerprint, the threshold and the counts per dataset. |

## How the groups are built (`tools/build_groups.py`)

1. **Base groups.**
   - GitHub: one per repository, from the `repository` column (`owner/repo`) of the release's `provenance.csv`.
   - Paper & Repository: one per family in `noOBO_families.csv`. Only 2 of the 78 Paper & Repository rows of `provenance.csv` have a repository, so the curated families replace it.
2. **Near-duplicates.** Within a dataset, two gated ontologies are near-duplicates when either Jaccard similarity is at least 0.9:
   - of the gate's WIDE entity sets, built-ins removed; this catches forks that keep the IRIs;
   - of the raw token bags; this catches copies that re-mint the IRIs under a new namespace.
3. **Merge.** Base groups linked by a near-duplicate pair are merged, transitively (union-find). The key of a merged group is the smallest base key it contains.
4. The population is not deduplicated. Near-duplicates inside one group always sit in the same fold.

Every gated ontology must have a base group, otherwise the tool stops. A rebuild
from the same inputs is byte-identical, on every platform: the files are
written with LF line ends, and `.gitattributes` keeps them LF in every checkout,
so the sha256 values recorded in `summary.json` and `run.json` hold everywhere.

## Counts (v2.1.0, built 2026-12-18)

v2.1.0 adds one gated Paper & Repository ontology, `TIpatternDUL` (family
`temporal_indirection`), which forms a group of its own. The GitHub rows of
`groups.csv` and all of `near_duplicates.csv` are identical to those of v2.0.0
(same parser, fingerprint `ba7920ef5caa8de3`).

| Dataset | Gated ontologies | Base groups | Near-duplicate pairs (across base groups) | CV groups | Singleton groups | Largest groups |
|---|---|---|---|---|---|---|
| GitHub | 640 | 265 repositories | 349 (249) | **198** | 106 | as in v2.0.0 |
| Paper & Repository | 36 | 23 families | 0 | **23** | 18 | `ceon` 7, `spar` 4, `datacron_kotis` 3 |

## Counts (v2.0.0 candidate, built 2026-12-10)

Rebuilt on 10 December 2026 with the gate's parser that resolves relative IRIs
against a fixed base (parser fingerprint `ba7920ef5caa8de3`): `groups.csv` and
`near_duplicates.csv` are byte-identical to the build made before that parser
change.

| Dataset | Gated ontologies | Base groups | Near-duplicate pairs (across base groups) | CV groups | Singleton groups | Largest groups |
|---|---|---|---|---|---|---|
| GitHub | 640 | 265 repositories | 349 (249) | **198** | 106 | `dersuchendee/oe-assist` 93 (two repositories of one owner), `api4kbs/kmdp-models` 52 (SPAR ontology copies across 27 repositories), `alex23013/ontoslam` 28 (6 repositories) |
| Paper & Repository | 35 | 22 families | 0 | **22** | 17 | `ceon` 7, `spar` 4, `datacron_kotis` 3 |

**Freezing.** `recobench.run --groups v2.1.0/groups.csv` uses the groups as
they are. It first recomputes the near-duplicates from the current features and
stops if they no longer give exactly these groups ("stale"). The features come
from the gate's parser (`pipeline/odpqual/entities.py`), and `summary.json`
records its fingerprint. When the parser changes (for example, the base that
relative IRIs resolve against), or the release changes, rebuild the groups with
the command below before any final run, and give UC1 the rebuilt file.

## Rebuild

From `use-cases/odp-recommendation` (PowerShell):

```powershell
python -I tools\build_groups.py --release ..\..\release-iri --corpus <corpus> `
    --release-version v2.1.0 --cache-dir <cache> --out groups\v2.1.0
```

`<corpus>` is the `corpus/` folder of the release's `corpus.zip`, unpacked;
`<cache>` is any folder for the feature cache.

The run parses 640 + 36 files (38.9 MB, at most 0.5 MB each), one at a time:
about 70 s without a cache on an idle machine (3.5 min on a fully loaded one),
and under a minute with the feature cache. With the cache the process peaks at
about 150 MB working set and 330 MB committed memory.
