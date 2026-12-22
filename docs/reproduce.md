# Reproduce the results

Everything on this site is computed from files in this repository and the corpus
archived on Zenodo ([10.5281/zenodo.25396759](https://doi.org/10.5281/zenodo.25396759)). This page
collects the commands, in order. Each step's own README has the details; the
commands below are copied from them. Heavy steps (the OWL API measurements on
DOS-DP, the UC1 embedding grids) need a large machine; everything else runs on
a laptop.

## Environment

* **Python 3.11** with **libexpat below 2.11** — the parser version decides
  whether one ontology parses at all, so the gate's verdicts depend on it. The
  workflows pin Python 3.11.18, which bundles libexpat 2.9.0. Check yours with
  `python -c "import pyexpat; print(pyexpat.EXPAT_VERSION)"`.
* The pinned RDF stack: `pip install -r pipeline/requirements-reproduce.txt`
  (rdflib 7.6.0, pyparsing 3.0.9). `html5rdf` must not be installed.
* For RQ3: **Java 17** and **Maven 3**, to build the OWL API 5.5.1 measurement jar.
* For the use cases: their own `requirements.txt` (below). No GPU is needed.
* The corpus files are third-party downloads: run the tools with `python -I`.
* On Windows, unpack the corpus to a short path such as `C:\c`: deep ontology
  folders exceed 260 characters and silently fail to open otherwise.

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r pipeline/requirements-reproduce.txt
```

## Get the corpus

The tables are in this repository under `release-iri/`; the ontology files are
on Zenodo. `corpus.zip` holds the files as harvested; `corpus-hashed.zip` holds
the IRI-hashed twin that UC1's methods read.

```bash
record=$(python -c "import json; print(json.load(open('release-iri/archive.json'))['zenodo_record'])")
curl -L -o corpus.zip        "https://zenodo.org/api/records/$record/files/corpus.zip/content"
curl -L -o corpus-hashed.zip "https://zenodo.org/api/records/$record/files/corpus-hashed.zip/content"
unzip -q corpus.zip                                     # -> corpus/{github,noOBO,OBO}/
```

(`release-iri/archive.json` names the record: currently 25396759.)

## The release: verify and re-gate

```bash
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

`--max-mb 100` skips re-parsing the files above 100 MB, which in v2.1.0 are
the five largest ontologies (step 1 still checks their files); `--max-mb 0` re-parses
everything. The views and the audit are
rebuilt from a gated manifest with `pipeline/audit_filters.py` and
`pipeline/build_release.py`; a major version gates the whole
archive again with `pipeline/rebuild_release.py`. See the
[README](https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/blob/main/README.md#reproducing).

## Research questions

The commands of this section and the next reproduce the results of **v2.1.0**, the
version the paper reports, so they need that version's release tables and corpus,
also when a newer release exists:

```bash
git checkout v2.1.0                          # the release tables of v2.1.0 in release-iri/
curl -L -o corpus.zip        "https://zenodo.org/api/records/25396759/files/corpus.zip/content"
curl -L -o corpus-hashed.zip "https://zenodo.org/api/records/25396759/files/corpus-hashed.zip/content"
unzip -q corpus.zip
```

`pipeline/run_rq_stats.py` computes RQ1–RQ3. RQ3 measures every file with the
OWL API 5.5.1 jar built from `pipeline/owlapi-metrics/`:

```bash
mvn -B package -f pipeline/owlapi-metrics/pom.xml       # Java 17; runs the jar's tests
JAR=pipeline/owlapi-metrics/target/owlapi-metrics-1.1.0-all.jar

# GitHub and Paper & Repository: RQ1-RQ3 in one run
python pipeline/run_rq_stats.py --manifest release-iri/MANIFEST.csv \
    --corpus corpus --datasets github noOBO --out OUT_GH_PR \
    --owlapi-jar $JAR --owlapi-xmx 3g --owlapi-timeout 300

# DOS-DP: one run per ontology, each in a JVM of its own; a failure is retried
# with a larger heap, then without annotation axioms (repeat for each of the 8)
python pipeline/run_rq_stats.py --manifest release-iri/MANIFEST.csv \
    --corpus corpus --datasets OBO --ontologies maxo --out OUT_OBO_maxo \
    --owlapi-jar $JAR --owlapi-xmx 16g --owlapi-timeout 3600 \
    --owlapi-one-host-per-jvm --owlapi-retry-xmx 64g \
    --owlapi-retry-without-annotations

# every table, from the row-level files of the runs (no parsing, no measuring)
python pipeline/run_rq_stats.py --rows-from OUT_GH_PR OUT_OBO_maxo ... --out OUT_ALL
```

The published tables are in [`pipeline/out/rq_v2.1.0/`](https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/tree/main/pipeline/out/rq_v2.1.0);
`summary.json` there keeps each source run's settings. The DOS-DP ontologies
need up to 64 GB of heap.

## Use cases

### UC1 · extraction

From `use-cases/odp-extraction`, after
`pip install -r use-cases/odp-extraction/requirements.txt` (see its
[README](https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/blob/main/use-cases/odp-extraction/README.md)):

```bash
REL=../../release-iri
PLAIN=C:/odp210/plain              # short link -> the corpus (github/, noOBO/)
HASHED=C:/odp210/hashed            # short link -> the hashed twin
GT=benchmark/uc1/v2.1.0            # committed
GROUPS=../odp-recommendation/groups/v2.1.0/groups.csv
RAW=results/uc1-v2.1.0-raw.tar.gz

# 1. re-derive the ground truth for the published population and compare it
#    with the committed files (two GitHub ontologies with file: IRIs are excluded,
#    see $GT/excluded_hosts.csv)
python -I tools/make_gt.py --release $REL --corpus-root $PLAIN \
    --ids $GT/population_ids.txt --out gt-check
# 2. embedding grids, both corpora (resumable)
python -I tools/run_uc1.py --population $GT/gt_hosts.jsonl \
    --corpus-root $HASHED --variant hashed --out results/uc1-v210-hashed --workers 4
python -I tools/run_uc1.py --population $GT/gt_hosts.jsonl \
    --corpus-root $PLAIN --variant plain --out results/uc1-v210-plain --workers 4
# 3. published methods and structural rows, both corpora; 3b: support-4 rows
python -I tools/run_method_eval.py --manifest $REL/MANIFEST.csv \
    --data-root $HASHED --corpus-layout release --datasets github noOBO \
    --subset reuse --emit-predictions --corpus-name hashed \
    --out results/uc1-v210-methods-hashed
python -I tools/run_method_eval.py --manifest $REL/MANIFEST.csv \
    --data-root $PLAIN --corpus-layout release --datasets github noOBO \
    --subset reuse --emit-predictions --corpus-name plain \
    --out results/uc1-v210-methods-plain
python -I tools/run_method_eval.py --manifest $REL/MANIFEST.csv \
    --data-root $HASHED --corpus-layout release --datasets github noOBO \
    --subset reuse --emit-predictions --corpus-name hashed \
    --methods law_ap law_cfp --law-min-support 4 --row-suffix :support4 \
    --out results/uc1-v210-methods-hashed-support4
# 4. the raw outputs as one deterministic archive; 5. every number of the table
python -I tools/pack_uc1.py --out $RAW \
    --run hashed=results/uc1-v210-hashed --run plain=results/uc1-v210-plain \
    --methods hashed=results/uc1-v210-methods-hashed \
    --methods plain=results/uc1-v210-methods-plain \
    --methods hashed=results/uc1-v210-methods-hashed-support4
python -I tools/score_uc1.py --gt $GT --groups $GROUPS \
    --run hashed=results/uc1-v210-hashed --run plain=results/uc1-v210-plain \
    --methods hashed=results/uc1-v210-methods-hashed/predictions.jsonl \
    --methods hashed=results/uc1-v210-methods-hashed-support4/predictions.jsonl \
    --methods plain=results/uc1-v210-methods-plain/predictions.jsonl \
    --raw-archive $RAW --out stats/uc1-v210 --workers 4
```

Before reading a number, check `stats/uc1-v210/score_meta.json`: `gt.consistent`
true, and no missing run record, run error, universe mismatch or unexpected twin
difference.

### UC2 · recommendation

From `use-cases/odp-recommendation`, after
`pip install -r use-cases/odp-recommendation/requirements.txt` (PowerShell; see
its [README](https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/blob/main/use-cases/odp-recommendation/README.md#run-it)). The run stops if
`PROTOCOL.md` differs from `PROTOCOL.sha256` or if the frozen groups are stale.

```powershell
$lib = @("--library", "odpa=<ODPA checkout, commit bab4d82>",
         "--library", "manchester=<Manchester ODP checkout>",
         "--library", "dos-dp=<DOS-DP checkout>",
         "--library", "industrial=<IS-ODP checkout>")
$common = @("--release", "..\..\release-iri", "--corpus", "<v2.1.0 corpus root>",
            "--groups", "groups\v2.1.0\groups.csv", "--verify-sha",
            "--masks", "query,none", "--views", "all,content,nodul",
            "--n-jobs", "4", "--cache-dir", "<cache dir>", "--out", "<results dir>")
python -m recobench.run @common @lib --dataset noOBO --expect-n 36
python -m recobench.run @common @lib --dataset github --expect-n 640 `
    --search-set ..\..\MultiSource\report\github.csv `
    --search-set <harvest run 1>\report\results.csv --search-set <harvest run 2>\report\results.csv
python tools\make_stats.py --results <results dir>
python tools\make_table.py --stats-dir <results dir>\stats
```

## This site

```bash
pip install -r pipeline/requirements-site.txt      # the versions the Pages workflow pins
python pipeline/site_graphs.py build --release release-iri --cache .cache/corpus --out docs
python pipeline/gen_site.py --release release-iri --out docs
ONTOINK_REASONER=none mkdocs build --strict
```

`site_graphs.py` draws the graphs of the patterns page from the release's
`corpus.zip`, which it downloads from the Zenodo record and checks against the
record's md5 and size; `gen_site.py` reads the release tables, the RQ tables and
the use-case results, and the page figures come from them. The build needs network
access: `site_graphs.py` downloads `corpus.zip`, `gen_site.py` reads the Zenodo
record for the archive sizes, and the privacy plugin downloads the fonts and the D3
script so that the site serves them itself.

## Tests

```bash
python -m pytest MultiSource/tests pipeline/tests
python -m pytest use-cases/odp-extraction/tests
```
