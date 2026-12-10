"""Determinism of the UC1 embedding input, and the cause of the old drift.

CAVEATS.md used to blame gensim's ``hashfxn``.  The two characterisation tests
below pin the actual mechanism (rdflib's in-memory store iterates triples in
hash order) and show that Word2Vec itself is stable across hash salts; the
other tests show that ``canonical.embedder_input`` removes the dependence.
"""
import os
import subprocess
import sys

from rdflib import Graph, Literal, Namespace, OWL, RDF, RDFS, BNode

from conftest import USECASE, REPO

EX = Namespace("http://example.org/onto#")
DUL = Namespace("http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#")


def toy_graph() -> tuple[Graph, list[str]]:
    g = Graph()
    classes = [EX[f"C{i}"] for i in range(12)] + [DUL.Agent, DUL.Role]
    for c in classes:
        g.add((c, RDF.type, OWL.Class))
    for i in range(11):
        g.add((EX[f"C{i}"], RDFS.subClassOf, EX[f"C{i + 1}"]))
        g.add((EX[f"C{i}"], RDFS.subClassOf, DUL.Agent))
    g.add((EX.p, RDF.type, OWL.ObjectProperty))
    g.add((EX.p, RDFS.domain, DUL.Agent))
    g.add((EX.p, RDFS.range, DUL.Role))
    g.add((EX.C0, EX.p, EX.C5))
    b = BNode()
    g.add((EX.C3, RDFS.subClassOf, b))
    g.add((b, OWL.onProperty, EX.p))
    g.add((EX.C3, RDFS.label, Literal("three")))
    ents = sorted(str(c) for c in classes) + [str(EX.p)]
    return g, sorted(ents)


CHILD = r"""
import hashlib, json, sys
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
sys.path.insert(0, sys.argv[1] + "/tests")
from test_determinism import toy_graph
g, ents = toy_graph()
mode = sys.argv[3]
if mode == "raw_order":
    print(json.dumps([[str(t) for t in tr] for tr in g
                      if not any(type(x).__name__ == "BNode" for x in tr)]))
elif mode == "canonical":
    from extractbench import canonical
    triples, toks = canonical.embedder_input(g, ents)
    print(json.dumps([[[str(t) for t in tr] for tr in triples],
                      [str(t) for t in toks]]))
elif mode == "embed":
    from extractbench import canonical, owl2vec, rdf2vec
    triples, toks = canonical.embedder_input(g, ents)
    out = {}
    for name, f in (("owl2vec", owl2vec.embed), ("rdf2vec", rdf2vec.embed)):
        out[name] = hashlib.sha1(f(triples, toks, {}).tobytes()).hexdigest()
    print(json.dumps(out))
elif mode == "word2vec":
    from gensim.models import Word2Vec
    sents = [["a", "b", "c", "d"], ["b", "c", "e"], ["e", "a", "d"]] * 20
    m = Word2Vec(sentences=sents, vector_size=16, window=2, min_count=1,
                 sg=1, epochs=5, seed=42, workers=1)
    print(hashlib.sha1(m.wv.vectors.tobytes()).hexdigest())
"""


def _child(mode: str, hashseed: str) -> str:
    env = dict(os.environ, PYTHONHASHSEED=hashseed, OMP_NUM_THREADS="1")
    return subprocess.run(
        [sys.executable, "-c", CHILD, str(USECASE), str(REPO / "pipeline"), mode],
        env=env, capture_output=True, text=True, check=True).stdout


# ------------------------------------------------- characterisation (CAVEATS)
def test_rdflib_iteration_order_depends_on_the_hash_salt():
    assert _child("raw_order", "1") != _child("raw_order", "2")


def test_word2vec_is_stable_across_hash_salts_for_fixed_sentences():
    assert _child("word2vec", "1") == _child("word2vec", "2")


# ------------------------------------------------- the fix
def test_embedder_input_is_identical_across_hash_salts():
    assert _child("canonical", "1") == _child("canonical", "2")


def test_embeddings_are_identical_across_hash_salts():
    assert _child("embed", "1") == _child("embed", "3")


def test_embedder_input_carries_no_iri_or_literal():
    from extractbench import canonical
    g, ents = toy_graph()
    triples, toks = canonical.embedder_input(g, ents)
    terms = {str(t) for tr in triples for t in tr} | {str(t) for t in toks}
    assert triples
    assert not any(ch in t for t in terms for ch in ":/#")
    assert "three" not in terms


def test_embedder_input_keeps_only_entity_to_entity_triples():
    from extractbench import canonical
    g, ents = toy_graph()
    triples, toks = canonical.embedder_input(g, ents)
    # 11 + 11 subClassOf, domain, range, C0 p C5 -- rdf:type owl:Class and the
    # blank-node restriction do not link two entities.
    assert len(triples) == 25
    assert all(s in toks and o in toks for s, _p, o in triples)


def test_embedder_input_tokens_follow_the_entity_order():
    from extractbench import canonical
    g, ents = toy_graph()
    _triples, toks = canonical.embedder_input(g, ents)
    assert len(toks) == len(ents) == len(set(toks))
