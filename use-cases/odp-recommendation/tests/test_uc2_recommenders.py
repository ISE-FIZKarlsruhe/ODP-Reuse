"""Recommenders: deterministic, platform- and hash-seed-independent, fair."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np

from recobench.baselines import (OntologyKNNRecommender, PopularityRecommender,
                                 RandomRecommender)
from recobench.content import (Doc2VecRecommender, EmbeddingItemRecommender,
                               EmbeddingOntologyKNN)
from recobench.core import Ontology

UC = Path(__file__).resolve().parents[1]


def _o(name, stems=(), toks=(), text=None):
    toks = set(toks)
    return Ontology(name=name, owl_path=Path(name), gt_stems=set(stems),
                    tokens=toks, text=text if text is not None else " ".join(sorted(toks)))


def _run_with_hashseed(code: str, seed: str) -> str:
    env = dict(os.environ, PYTHONHASHSEED=seed)
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=str(UC),
                       env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


RANDOM_CODE = """
from pathlib import Path
from recobench.baselines import RandomRecommender
from recobench.core import Ontology
r = RandomRecommender(seed=3)
r.fit([], [f"p{i}" for i in range(30)])
print(r.recommend(Ontology(name="some_ontology", owl_path=Path("x"), gt_stems=set()), 10))
"""


def test_random_ranking_does_not_depend_on_the_hash_seed():
    assert _run_with_hashseed(RANDOM_CODE, "1") == _run_with_hashseed(RANDOM_CODE, "2")


def test_random_ranking_changes_with_the_repeat_seed():
    cat = [f"p{i}" for i in range(30)]
    a, b = RandomRecommender(seed=0), RandomRecommender(seed=1)
    a.fit([], cat)
    b.fit([], cat)
    o = _o("x")
    assert a.recommend(o, 30) != b.recommend(o, 30)
    assert sorted(a.recommend(o, 30)) == sorted(cat)


def test_popularity_breaks_ties_by_stem():
    rec = PopularityRecommender()
    # zeta 2, alpha 1, mid 1, none 0; the catalogue order must not matter
    rec.fit([_o("a", {"zeta", "alpha"}), _o("b", {"mid", "zeta"})],
            ["mid", "zeta", "alpha", "none"])
    assert rec.recommend(_o("q"), 4) == ["zeta", "alpha", "mid", "none"]


def test_cf_jaccard_orders_equal_scores_by_stem_and_neighbours_by_name():
    train = [_o("n1", {"b", "a"}, {"x", "y"}), _o("n2", {"c"}, {"x", "y"})]
    rec = OntologyKNNRecommender(k=15, pop_weight=0.0)
    rec.fit(train, ["a", "b", "c", "d"])
    assert rec.recommend(_o("q", (), {"x", "y"}), 4) == ["a", "b", "c", "d"]


class FakeEmbedder:
    """Deterministic bag-of-letters embedding, for tests without a model."""

    def embed(self, texts):
        out = []
        for t in texts:
            v = np.zeros(26, dtype=np.float32)
            for ch in t.lower():
                if "a" <= ch <= "z":
                    v[ord(ch) - 97] += 1
            n = np.linalg.norm(v)
            out.append(v / n if n else v)
        return np.vstack(out)


def test_cf_embedding_fills_the_ranking_like_cf_jaccard():
    # the two CF rows must differ only in the similarity: both add the same
    # popularity tie-breaker, so both rank the whole catalogue
    train = [_o("n1", {"a"}, text="aaaa"), _o("n2", {"b"}, text="bbbb"),
             _o("n3", {"b"}, text="bbbc")]
    rec = EmbeddingOntologyKNN(k=1, embedder=FakeEmbedder())
    rec.fit(train, ["a", "b", "c"])
    got = rec.recommend(_o("q", text="aaab"), 3)
    assert got[0] == "a"
    assert got == ["a", "b", "c"]               # b more popular than c


def test_embedding_retrieval_uses_the_given_pattern_documents():
    rec = EmbeddingItemRecommender(pattern_docs={"bag": "bbbb", "agentrole": "aaaa"},
                                   embedder=FakeEmbedder())
    rec.fit([], ["agentrole", "bag", "zzz"])
    assert rec.recommend(_o("q", text="aaaa"), 3)[0] == "agentrole"
    assert set(rec.recommend(_o("q", text="aaaa"), 3)) == {"agentrole", "bag", "zzz"}


def test_documentation_only_recommenders_do_not_use_the_reuse_matrix():
    assert not EmbeddingItemRecommender(pattern_docs={}, embedder=FakeEmbedder()).uses_dataset
    assert not Doc2VecRecommender(pattern_docs={}).uses_dataset
    assert PopularityRecommender().uses_dataset


DOC2VEC_CODE = """
from pathlib import Path
from recobench.content import Doc2VecRecommender
from recobench.core import Ontology
def o(n, t):
    return Ontology(name=n, owl_path=Path(n), gt_stems=set(), text=t, tokens=set(t.split()))
train = [o(f"t{i}", " ".join(f"word{j}" for j in range(i, i + 12))) for i in range(30)]
docs = {"agentrole": "agent role plays person", "bag": "bag item collection member",
        "event": "event time participant place"}
r = Doc2VecRecommender(pattern_docs=docs, epochs=5)
r.fit(train, sorted(docs))
print(r.recommend(o("q", "agent person role word3 word4"), 3))
"""


def test_doc2vec_does_not_depend_on_the_hash_seed():
    assert _run_with_hashseed(DOC2VEC_CODE, "1") == _run_with_hashseed(DOC2VEC_CODE, "7")


class RecordingEmbedder(FakeEmbedder):
    def __init__(self):
        self.seen = []

    def embed(self, texts):
        self.seen += list(texts)
        return super().embed(texts)


class BiasedEmbedder(FakeEmbedder):
    """Like a sentence model, the empty text gets a non-zero vector, closest to
    the shortest texts (raw letter counts plus a constant component)."""

    def embed(self, texts):
        out = []
        for t in texts:
            v = np.zeros(27, dtype=np.float32)
            v[26] = 1.0
            for ch in t.lower():
                if "a" <= ch <= "z":
                    v[ord(ch) - 97] += 1
            out.append(v / np.linalg.norm(v))
        return np.vstack(out)


def test_an_empty_query_text_gives_cf_embedding_no_neighbours():
    # an empty text is similar to nothing: like CF (Jaccard) with an empty bag,
    # CF (embedding) then ranks by the popularity tie-breaker alone (the model
    # would put n1, the shortest text, nearest to it)
    train = [_o("n1", {"rare"}, text="a"), _o("n2", {"common"}, text="bbbb"),
             _o("n3", {"common"}, text="bbbc")]
    cat = ["common", "other", "rare"]
    emb = EmbeddingOntologyKNN(k=1, embedder=BiasedEmbedder())
    emb.fit(train, cat)
    jac = OntologyKNNRecommender(k=1)
    jac.fit(train, cat)
    pop = PopularityRecommender()
    pop.fit(train, cat)
    for q in (_o("q", text=""), _o("q", text="  ")):
        assert pop.recommend(q, 3) == ["common", "rare", "other"]
        assert emb.recommend(q, 3) == jac.recommend(q, 3) == pop.recommend(q, 3)


def test_an_empty_query_text_gets_the_random_baselines_ranking():
    # review extra finding 5: an empty (fully masked) text is no evidence, so the
    # documentation recommenders answer as the random baseline of the same
    # repeat does -- not with the catalogue in stem order, an arbitrary ranking
    # that put dul inside the Paper & Repository top 10
    cat = [f"p{i:02d}" for i in range(30)]
    docs = {s: f"{s} words" for s in cat}
    for rep in (0, 3):
        rnd = RandomRecommender(seed=rep)
        rnd.fit([], cat)
        item = EmbeddingItemRecommender(pattern_docs=docs, embedder=BiasedEmbedder(),
                                        fallback_seed=rep)
        item.fit([], cat)
        d2v = Doc2VecRecommender(epochs=2, seed=1 + rep, pattern_docs=docs,
                                 fallback_seed=rep)
        d2v.fit([_o("t", {"p00"}, text="alpha beta")], list(reversed(cat)))
        for q in (_o("q", text=""), _o("q", text="  "), _o("other", text="")):
            want = rnd.recommend(q, 10)
            assert item.recommend(q, 10) == want
            assert d2v.recommend(q, 10) == want
        assert want != sorted(cat)[:10]
    # a text still decides when there is one
    item = EmbeddingItemRecommender(pattern_docs={"zeta": "z", "bag": "bbbb"},
                                    embedder=BiasedEmbedder(), fallback_seed=0)
    item.fit([], ["zeta", "bag"])
    assert item.recommend(_o("q", text="zz"), 1) == ["zeta"]


def test_the_driver_gives_the_documentation_recommenders_the_repeat_as_fallback_seed():
    from recobench.run import make_backend
    opts = {"knn_k": 15, "doc2vec_epochs": 2, "embspec": "st:all-MiniLM-L6-v2",
            "pattern_docs": {"a": "a"}, "emb_cache": None}
    assert make_backend("doc2vec", 3, opts).fallback_seed == 3
    assert make_backend("embed_item", 4, opts).fallback_seed == 4


def test_an_empty_masked_text_is_not_replaced_by_the_ontology_id():
    # the id carries the owner and repository names: it must never be a feature
    emb = RecordingEmbedder()
    item = EmbeddingItemRecommender(pattern_docs={"a": "aaaa", "b": "bbbb"}, embedder=emb)
    item.fit([_o("acme_repo_one", {"a"}, text="")], ["a", "b"])
    item.recommend(_o("zzz_owner_repo", text=""), 2)
    knn = EmbeddingOntologyKNN(k=1, embedder=emb)
    knn.fit([_o("acme_repo_one", {"a"}, text="")], ["a", "b"])
    knn.recommend(_o("zzz_owner_repo", text=""), 2)
    assert not any("acme" in t or "zzz" in t for t in emb.seen)
    d2v = Doc2VecRecommender(epochs=2, pattern_docs={"a": "alpha", "b": "beta"})
    d2v.fit([_o("acme_repo_one", {"a"}, text="")], ["b", "a"])
    assert "acme" not in d2v.model.wv.key_to_index
    rnd = RandomRecommender(seed=0)
    rnd.fit([], ["a", "b"])
    q = _o("zzz_owner_repo", text="")
    assert d2v.recommend(q, 2) == rnd.recommend(q, 2)
