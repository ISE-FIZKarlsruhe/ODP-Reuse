"""tools/run_uc1.py: the sharded, resumable, deterministic UC1 embedding runner."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from conftest import USECASE
from test_make_gt import DUL, O1, O1_ENTS, O2, O2_ENTS, PA, _write

RUNNER = USECASE / "tools" / "run_uc1.py"
PINNED = {"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
          "OPENBLAS_NUM_THREADS": "1"}


def make_corpus(tmp_path: Path) -> tuple[Path, Path]:
    corpus = tmp_path / "corpus"
    _write(corpus / "github" / "alice_repo_o1" / "alice_repo_o1.ttl", O1)
    _write(corpus / "github" / "alice_repo_o1" / "patterns" / "agentrole.ttl", PA)
    _write(corpus / "noOBO" / "o2" / "o2.ttl", O2)
    pop = tmp_path / "hosts.jsonl"
    pop.write_text("\n".join(json.dumps(r) for r in (
        {"dataset": "github", "ontology_id": "alice_repo_o1", "n_entities": 5},
        {"dataset": "noOBO", "ontology_id": "o2", "n_entities": 3},
        {"dataset": "github", "ontology_id": "not_there", "n_entities": 1},
    )) + "\n", encoding="utf-8")
    return corpus, pop


def run(corpus, pop, out, *extra, env_over=None):
    env = dict(os.environ, **PINNED)
    if env_over is not None:
        env = dict(os.environ, **env_over)
        for k in PINNED:
            if k not in env_over:
                env.pop(k, None)
    r = subprocess.run([sys.executable, str(RUNNER), "--population", str(pop),
                        "--corpus-root", str(corpus), "--variant", "plain",
                        "--out", str(out), *extra],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    return r


def outputs(out: Path) -> dict:
    res = {}
    for p in (out / "onto").rglob("*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        res[(d["dataset"], d["ontology_id"])] = d
    return res


def test_writes_every_grid_configuration_per_ontology(tmp_path):
    corpus, pop = make_corpus(tmp_path)
    run(corpus, pop, tmp_path / "out")
    got = outputs(tmp_path / "out")
    o1 = got[("github", "alice_repo_o1")]
    assert o1["entities"] == O1_ENTS
    km = o1["embedders"]["owl2vec"]["clusterers"]["kmeans"]
    # K-Means grid k = 2..10 with k < n: n = 5 -> k = 2, 3, 4.
    assert [c["config"] for c in km] == ["kmeans_k2", "kmeans_k3", "kmeans_k4"]
    assert all(len(c["labels"]) == 5 and -1 <= c["silhouette"] <= 1 for c in km)
    hd = o1["embedders"]["rdf2vec"]["clusterers"]["hdbscan"]
    assert {c["config"] for c in hd} <= {"hdbscan_mcs2", "hdbscan_mcs3"}
    assert got[("noOBO", "o2")]["entities"] == O2_ENTS


def test_missing_ontology_is_recorded_not_dropped(tmp_path):
    corpus, pop = make_corpus(tmp_path)
    run(corpus, pop, tmp_path / "out")
    rec = outputs(tmp_path / "out")[("github", "not_there")]
    assert rec["error"] == "no_ontology_file" and rec["embedders"] == {}


def test_environment_is_pinned_by_the_runner(tmp_path):
    corpus, pop = make_corpus(tmp_path)
    run(corpus, pop, tmp_path / "out", "--limit", "1",
        env_over={"PYTHONHASHSEED": "7"})
    meta = json.loads((tmp_path / "out" / "run_meta.json").read_text())
    assert meta["env"]["PYTHONHASHSEED"] == "0"
    assert meta["env"]["OMP_NUM_THREADS"] == "1"


def test_isolated_interpreter_still_runs_with_hash_seed_zero(tmp_path):
    # python -I implies -E: PYTHONHASHSEED in the environment is ignored, so
    # checking os.environ is not enough -- the effective flag must be 0.
    corpus, pop = make_corpus(tmp_path)
    env = dict(os.environ, **PINNED)
    r = subprocess.run([sys.executable, "-I", str(RUNNER), "--population",
                        str(pop), "--corpus-root", str(corpus), "--variant",
                        "plain", "--out", str(tmp_path / "out"), "--limit", "1"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    meta = json.loads((tmp_path / "out" / "run_meta.json").read_text())
    assert meta["hash_randomization"] == 0
    assert meta["isolated_flags"] is True


def test_resume_skips_finished_ontologies(tmp_path):
    corpus, pop = make_corpus(tmp_path)
    out = tmp_path / "out"
    run(corpus, pop, out, "--limit", "1")
    first = {p: p.read_bytes() for p in (out / "onto").rglob("*.json")}
    assert len(first) == 1
    run(corpus, pop, out)
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["n_already_done"] == 1 and meta["n_processed"] == 2
    assert all(p.read_bytes() == b for p, b in first.items())


def test_shards_partition_the_population(tmp_path):
    corpus, pop = make_corpus(tmp_path)
    out = tmp_path / "out"
    run(corpus, pop, out, "--shard", "0", "--n-shards", "2")
    a = set(outputs(out))
    run(corpus, pop, out, "--shard", "1", "--n-shards", "2")
    b = set(outputs(out)) - a
    assert a and b and not (a & b)
    assert a | b == {("github", "alice_repo_o1"), ("noOBO", "o2"),
                     ("github", "not_there")}


def _labels(rec):
    return {(e, c, x["config"]): x["labels"]
            for e, v in rec["embedders"].items()
            for c, xs in v["clusterers"].items() for x in xs}


def test_two_runs_with_a_worker_pool_give_identical_clusterings(tmp_path):
    corpus, pop = make_corpus(tmp_path)
    run(corpus, pop, tmp_path / "a", "--workers", "2")
    run(corpus, pop, tmp_path / "b", "--workers", "1")
    a, b = outputs(tmp_path / "a"), outputs(tmp_path / "b")
    assert set(a) == set(b)
    for k in a:
        assert _labels(a[k]) == _labels(b[k])
        assert a[k]["embedders"].keys() == b[k]["embedders"].keys()


def test_embedders_receive_opaque_tokens_and_no_labels(tmp_path):
    import run_uc1
    corpus, _pop = make_corpus(tmp_path)
    seen = []

    def spy(graph, entities, labels):
        seen.append(([tuple(map(str, t)) for t in graph],
                     [str(e) for e in entities], labels))
        return np.zeros((len(entities), 4), dtype=np.float32)

    rec = run_uc1.process_ontology(
        {"dataset": "github", "ontology_id": "alice_repo_o1"},
        corpus_root=corpus, variant="plain", embedders={"spy": spy},
        clusterers=("kmeans",), max_entities=0)
    assert rec["entities"] == O1_ENTS and seen
    triples, ents, labels = seen[0]
    assert labels == {}
    terms = {t for tr in triples for t in tr} | set(ents)
    assert not any(DUL in t or "example.org" in t or ":" in t for t in terms)


def test_hashed_run_feeds_the_embedders_the_input_of_a_fully_hashed_file(tmp_path):
    # Review C-7: the twin leaves the annotation namespaces (foaf, prov, skos,
    # schema, ...) readable.  The embedders must get exactly the input they
    # would get if the twin had hashed those IRIs too, or the namespace would
    # reach them through the token order.
    import run_uc1
    from test_canonical_order import _twin
    seen = {}

    def spy(tag):
        def embed(graph, entities, labels):
            seen[tag] = ([tuple(map(str, t)) for t in graph],
                         [str(e) for e in entities])
            return np.zeros((len(entities), 4), dtype=np.float32)
        return embed

    recs = {}
    for tag, full in (("twin", False), ("full", True)):
        g, _ents = _twin(hash_protected_too=full)
        root = tmp_path / tag
        (root / "github" / "h").mkdir(parents=True)
        g.serialize(destination=str(root / "github" / "h" / "h.ttl"),
                    format="turtle")
        recs[tag] = run_uc1.process_ontology(
            {"dataset": "github", "ontology_id": "h"}, corpus_root=root,
            variant="hashed", embedders={"spy": spy(tag)},
            clusterers=("kmeans",), max_entities=0)
    assert recs["twin"]["error"] == "" and len(recs["twin"]["entities"]) == 15
    assert seen["twin"] == seen["full"]


def test_relative_iris_are_resolved_under_the_gates_name_for_the_file(
        tmp_path, monkeypatch):
    # The gate parses <dataset>/<id>/<file> (analyse_ontology passes that name
    # to odpqual.parse_graph); once odpqual resolves relative IRIs against a
    # fixed base built from the name (review C-7 item 4), the run must pass
    # the same name or its universe differs from the frozen ground truth.
    import odpqual.entities as ent
    from rdflib import Graph

    import run_uc1
    names = []

    def fixed_base_parse(path, name=None):
        names.append(name)
        g = Graph()
        g.parse(str(path), format="turtle",
                publicID="file:///corpus/" + (name or Path(path).name))
        return g, ""

    monkeypatch.setattr(ent, "parse_graph", fixed_base_parse)
    _write(tmp_path / "c" / "github" / "rel" / "rel.ttl",
           "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
           "<#Local> a owl:Class .\n")
    rec = run_uc1.process_ontology(
        {"dataset": "github", "ontology_id": "rel"}, corpus_root=tmp_path / "c",
        variant="plain", embedders={}, clusterers=(), max_entities=0)
    assert names == ["github/rel/rel.ttl"]
    assert rec["entities"] == ["file:///corpus/github/rel/rel.ttl#Local"]


def test_a_linked_corpus_root_is_used_as_given(tmp_path):
    # C:/tmp/uc1_dev/h -> release-iri/corpus-hashed: resolving the link put one
    # hashed ontology at 264 characters, past MAX_PATH -> "no_ontology_file".
    from conftest import dir_link
    corpus, pop = make_corpus(tmp_path)
    short = dir_link(tmp_path / "short", corpus)
    run(short, pop, tmp_path / "out", "--limit", "1")
    meta = json.loads((tmp_path / "out" / "run_meta.json").read_text())
    assert meta["corpus_root"] == "short"            # by name, never the path
    assert outputs(tmp_path / "out")[("github", "alice_repo_o1")]["error"] == ""


def test_run_meta_is_path_free_and_records_the_code_state(tmp_path):
    # Review C-4: run_meta.json is archived with the raw outputs, so it names
    # its inputs by name and SHA-256 and says which code ran, dirty or not.
    import hashlib

    from extractbench.provenance import absolute_paths_in
    corpus, pop = make_corpus(tmp_path)
    run(corpus, pop, tmp_path / "out", "--limit", "1")
    meta = json.loads((tmp_path / "out" / "run_meta.json").read_text())
    assert absolute_paths_in(meta) == []
    assert str(tmp_path) not in json.dumps(meta)
    assert meta["population"] == {
        "name": "hosts.jsonl",
        "sha256": hashlib.sha256(pop.read_bytes()).hexdigest()}
    assert len(meta["code"]["commit"]) == 40
    assert isinstance(meta["code"]["dirty"], bool)
    assert len(meta["code"]["code_sha256"]["sha256"]) == 64
    assert meta["token_order"] == "sorted IRIs"


def test_retry_errors_reruns_only_the_failed_records(tmp_path):
    # Resuming skips every ontology with an output file, failed or not; a
    # failure caused by the machine (a path the OS refused, memory taken by
    # another job) is re-run with --retry-errors, and only those are.
    corpus, pop = make_corpus(tmp_path)
    out = tmp_path / "out"
    run(corpus, pop, out)
    ok_files = {p: p.read_bytes() for p in (out / "onto").rglob("*.json")
                if not json.loads(p.read_text(encoding="utf-8"))["error"]}
    _write(corpus / "github" / "not_there" / "not_there.ttl", O2)
    run(corpus, pop, out)
    assert outputs(out)[("github", "not_there")]["error"] == "no_ontology_file"
    run(corpus, pop, out, "--retry-errors")
    assert outputs(out)[("github", "not_there")]["error"] == ""
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["n_processed"] == 1
    assert all(p.read_bytes() == b for p, b in ok_files.items())
