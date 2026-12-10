"""Grouped, repeated k-fold cross-validation with frozen fold files."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import pytest

from recobench import protocol
from recobench.core import Ontology, Recommender


def _groups(n_groups=12, sizes=(1, 2, 3, 5)):
    g = {}
    k = 0
    for i in range(n_groups):
        for _ in range(sizes[i % len(sizes)]):
            g[f"o{k:03d}"] = f"g{i:02d}"
            k += 1
    return g


def test_every_ontology_is_tested_exactly_once_per_repeat():
    g = _groups()
    rows = protocol.grouped_kfold(sorted(g), g, k=5, repeats=3, seed=0)
    c = Counter((r.ontology_id, r.repeat) for r in rows)
    assert set(c.values()) == {1}
    assert {r.repeat for r in rows} == {0, 1, 2}
    assert {r.fold for r in rows} == set(range(5))


def test_a_group_never_straddles_train_and_test():
    g = _groups()
    rows = protocol.grouped_kfold(sorted(g), g, k=5, repeats=3, seed=0)
    folds_of = defaultdict(set)
    for r in rows:
        folds_of[(r.group, r.repeat)].add(r.fold)
    assert all(len(v) == 1 for v in folds_of.values())


def test_folds_are_size_balanced():
    g = _groups(n_groups=40)
    rows = protocol.grouped_kfold(sorted(g), g, k=5, repeats=1, seed=0)
    sizes = Counter(r.fold for r in rows)
    assert max(sizes.values()) - min(sizes.values()) <= 5     # largest group size


def test_folds_are_deterministic_and_repeats_differ():
    g = _groups(n_groups=40)
    a = protocol.grouped_kfold(sorted(g), g, k=5, repeats=2, seed=0)
    b = protocol.grouped_kfold(sorted(g), g, k=5, repeats=2, seed=0)
    assert a == b
    r0 = {(r.ontology_id, r.fold) for r in a if r.repeat == 0}
    r1 = {(r.ontology_id, r.fold) for r in a if r.repeat == 1}
    assert r0 != r1
    c = protocol.grouped_kfold(sorted(g), g, k=5, repeats=2, seed=1)
    assert a != c


def test_too_few_groups_is_an_error():
    with pytest.raises(ValueError, match="groups"):
        protocol.grouped_kfold(["a", "b"], {"a": "x", "b": "y"}, k=5, repeats=1)


def test_fold_file_round_trip_and_validation(tmp_path):
    g = _groups()
    rows = protocol.grouped_kfold(sorted(g), g, k=5, repeats=2, seed=0)
    p = tmp_path / "folds_v9.csv"
    protocol.write_folds(p, rows)
    back = protocol.read_folds(p)
    assert back == rows
    protocol.validate_folds(back, sorted(g))                    # no error
    with pytest.raises(ValueError, match="population"):
        protocol.validate_folds(back, sorted(g) + ["new_one"])


def test_splits_partition_the_population():
    g = _groups()
    rows = protocol.grouped_kfold(sorted(g), g, k=5, repeats=2, seed=0)
    for rep, fold, train, test in protocol.iter_splits(rows):
        assert not set(train) & set(test)
        assert set(train) | set(test) == set(g)


class _EchoRec(Recommender):
    """Recommends the first token of what it is shown, to observe masking."""
    name = "echo"

    def __init__(self, repeat=0):
        self.repeat = repeat

    def fit(self, train, catalog):
        self.catalog = list(catalog)
        self.seen_train = sorted(t for o in train for t in o.tokens)

    def recommend(self, onto, top_n=10):
        return sorted(onto.tokens)[:top_n]


def _onts():
    out = []
    for i in range(10):
        out.append(Ontology(name=f"o{i}", owl_path=Path("x"), gt_stems={"raw"},
                            tokens={"raw"}, text="raw",
                            tokens_masked={"masked"}, text_masked="masked"))
    return out


def test_query_mask_applies_to_the_test_ontology_only():
    onts = _onts()
    g = {o.name: o.name for o in onts}
    rows = protocol.grouped_kfold(sorted(g), g, k=5, repeats=1, seed=0)
    agg, per = protocol.evaluate_folds(lambda r: _EchoRec(r), onts, rows,
                                       ["raw", "masked"], mask="query")
    assert all(p["map"] == 0.0 for p in per)                  # saw masked tokens
    agg, per = protocol.evaluate_folds(lambda r: _EchoRec(r), onts, rows,
                                       ["raw", "masked"], mask="none")
    assert all(p["map"] == 1.0 for p in per)


def test_per_ontology_metric_is_the_mean_over_repeats():
    onts = _onts()
    g = {o.name: o.name for o in onts}
    rows = protocol.grouped_kfold(sorted(g), g, k=5, repeats=2, seed=0)

    class Alternating(_EchoRec):
        def recommend(self, onto, top_n=10):
            return ["raw"] if self.repeat == 0 else ["nothing"]

    agg, per = protocol.evaluate_folds(lambda r: Alternating(r), onts, rows,
                                       ["raw"], mask="none")
    assert all(p["map"] == 0.5 for p in per)
    assert all(p["map_by_repeat"] == [1.0, 0.0] for p in per)
    assert agg["mean_map"] == 0.5
    assert agg["map_by_repeat"] == [1.0, 0.0]
    assert agg["n_ontologies"] == 10


def test_groups_are_recorded_per_ontology():
    onts = _onts()
    g = {o.name: ("a" if int(o.name[1:]) < 5 else "b") + o.name for o in onts}
    rows = protocol.grouped_kfold(sorted(g), g, k=5, repeats=1, seed=0)
    agg, per = protocol.evaluate_folds(lambda r: _EchoRec(r), onts, rows,
                                       ["raw"], mask="none")
    assert {p["ontology"]: p["group"] for p in per} == g


def test_truth_is_recorded_per_ontology():
    # the DUL split and other subset analyses need each ontology's released stems
    onts = _onts()
    onts[0].gt_stems = {"raw", "dul"}
    g = {o.name: o.name for o in onts}
    rows = protocol.grouped_kfold(sorted(g), g, k=5, repeats=1, seed=0)
    agg, per = protocol.evaluate_folds(lambda r: _EchoRec(r), onts, rows,
                                       ["raw", "dul"], mask="none")
    truth = {p["ontology"]: p["truth"] for p in per}
    assert truth["o0"] == "dul;raw" and truth["o1"] == "raw"
    assert "truth" not in agg


def test_rankings_do_not_depend_on_the_number_of_worker_processes():
    # The final run uses another --n-jobs than the preview or a rerun on another
    # machine; --n-jobs is not a protocol setting, so it must not change a ranking.
    # The backend is built as recobench.run builds it for worker processes.
    # Doc2Vec only: it is the seeded, order-sensitive backend, and every worker
    # pool costs a process start per worker (minutes on a loaded Windows machine);
    # random and CF (Jaccard) have their own seed and tie-order tests.
    import functools
    from recobench.run import make_backend
    words = ["agent", "role", "event", "time", "place", "bag", "item", "member",
             "person", "situation", "part", "whole"]
    docs = {"agentrole": "agent role person", "event": "event time place",
            "bag": "bag item member", "partof": "part whole"}
    onts = []
    for i in range(12):
        toks = {words[(i + j) % len(words)] for j in range(4)}
        stems = {sorted(docs)[i % 4]} | ({"event"} if i % 3 == 0 else set())
        text = " ".join(sorted(toks))
        onts.append(Ontology(name=f"o{i:02d}", owl_path=Path(f"o{i:02d}"),
                             gt_stems=stems, tokens=toks, text=text,
                             tokens_masked=toks - {"agent", "event"},
                             text_masked=" ".join(sorted(toks - {"agent", "event"}))))
    g = {o.name: f"g{int(o.name[1:]) // 2}" for o in onts}
    rows = protocol.grouped_kfold(sorted(g), g, k=3, repeats=2, seed=0)
    opts = {"knn_k": 3, "doc2vec_epochs": 5, "embspec": "st:unused",
            "pattern_docs": docs, "emb_cache": None}
    make = functools.partial(make_backend, "doc2vec", opts=opts)
    _a, serial = protocol.evaluate_folds(make, onts, rows, sorted(docs),
                                         mask="query", n_jobs=1)
    _b, parallel = protocol.evaluate_folds(make, onts, rows, sorted(docs),
                                           mask="query", n_jobs=2)
    assert serial == parallel
    assert len({p["top_by_repeat"][0] for p in serial}) > 1   # not a constant ranking


def test_worker_processes_are_spawned_on_every_platform(monkeypatch):
    # Before the parallel backends run, the driver has loaded torch (and CUDA on
    # a GPU server) to embed the texts; forking such a process is unsafe. The
    # workers are spawned everywhere, as on Windows, where the n-jobs
    # characterisation test above runs.
    import concurrent.futures as cf
    seen = []

    class InProcess(cf.ThreadPoolExecutor):
        def __init__(self, max_workers=None, mp_context=None):
            seen.append(mp_context)
            super().__init__(max_workers=max_workers)

    monkeypatch.setattr(cf, "ProcessPoolExecutor", InProcess)
    onts = _onts()
    g = {o.name: o.name for o in onts}
    rows = protocol.grouped_kfold(sorted(g), g, k=5, repeats=1, seed=0)
    _agg, per = protocol.evaluate_folds(lambda r: _EchoRec(r), onts, rows, ["raw"],
                                        mask="none", n_jobs=2)
    assert len(per) == 10
    assert len(seen) == 1 and seen[0] is not None
    assert seen[0].get_start_method() == "spawn"
