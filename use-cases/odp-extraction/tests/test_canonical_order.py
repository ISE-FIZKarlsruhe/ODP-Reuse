"""The canonical token order of the embedders' input, one per corpus variant.

Review C-2 (one canonical token order per corpus, no repeated-order runs) and
C-7 item 3: the hashed twin keeps the annotation namespaces readable (dcterms,
skos, foaf, prov, schema, ...), and an entity in one of them sorts by its
readable IRI.  Sorted by the IRI string, those entities would get consecutive
tokens, grouped by namespace -- the namespace would reach the embedders through
the order of their input although they never read a string.  On the twin the
order must therefore be the order the IRIs would have if the twin had hashed
them too: the input is then identical to that of a fully hashed graph.

The plain corpus keeps its sorted-IRI order on purpose: plain minus hashed is
the test of order-borne namespace leakage (review C-2).
"""
from rdflib import OWL, RDF, RDFS, Graph, URIRef

import pytest

from build_release import hash_iri  # pipeline/ is on sys.path (conftest)
from extractbench import canonical

FOAF = "http://xmlns.com/foaf/0.1/"
PROV = "http://www.w3.org/ns/prov#"
SKOS = "http://www.w3.org/2004/02/skos/core#"
SCHEMA = "http://schema.org/"
EX = "http://example.org/host#"

PROTECTED_ENTS = [f"{FOAF}Person", f"{FOAF}Agent", f"{PROV}Entity",
                  f"{PROV}Activity", f"{SKOS}Concept", f"{SCHEMA}Thing"]
OWN_ENTS = [f"{EX}C{i}" for i in range(8)] + [f"{EX}relatesTo"]


def _twin(hash_protected_too: bool):
    """A host as the twin holds it: own IRIs hashed, annotation-namespace IRIs
    readable -- or, with ``hash_protected_too``, hashed as well."""
    def t(iri):
        if iri in PROTECTED_ENTS:
            return URIRef(hash_iri(iri) if hash_protected_too else iri)
        return URIRef(hash_iri(iri))
    g = Graph()
    for e in OWN_ENTS[:-1] + PROTECTED_ENTS:
        g.add((t(e), RDF.type, OWL.Class))
    g.add((t(OWN_ENTS[-1]), RDF.type, OWL.ObjectProperty))
    for i in range(8):
        g.add((t(f"{EX}C{i}"), RDFS.subClassOf, t(PROTECTED_ENTS[i % 6])))
    g.add((t(f"{FOAF}Person"), RDFS.subClassOf, t(f"{FOAF}Agent")))
    g.add((t(f"{PROV}Activity"), RDFS.subClassOf, t(f"{PROV}Entity")))
    g.add((t(f"{EX}C0"), t(f"{EX}relatesTo"), t(f"{EX}C1")))
    g.add((t(f"{EX}C2"), t(f"{EX}relatesTo"), t(f"{SKOS}Concept")))
    g.add((t(f"{EX}relatesTo"), RDFS.domain, t(f"{EX}C3")))
    ents = sorted(str(t(e)) for e in OWN_ENTS + PROTECTED_ENTS)
    return g, ents


def _input(graph, ents, variant):
    key = canonical.order_key(variant)
    ordered = canonical.canonical_entities(ents, key)
    return canonical.embedder_input(graph, ordered, order_key=key)


def test_plain_order_is_the_sorted_iri_order():
    ents = ["http://b.org/x", "http://a.org/y", "http://a.org/x"]
    key = canonical.order_key("plain")
    assert canonical.canonical_entities(ents, key) == sorted(ents)


def test_twin_input_does_not_depend_on_the_readable_namespaces():
    g_twin, e_twin = _twin(hash_protected_too=False)
    g_full, e_full = _twin(hash_protected_too=True)
    # Precondition: sorting the IRI strings orders the two graphs' entities
    # differently, so the test can fail.
    naive_twin = canonical.embedder_input(g_twin, sorted(e_twin))
    naive_full = canonical.embedder_input(g_full, sorted(e_full))
    assert naive_twin != naive_full
    assert _input(g_twin, e_twin, "hashed") == _input(g_full, e_full, "hashed")


def test_twin_order_places_a_readable_iri_where_its_hash_would_sort():
    key = canonical.order_key("hashed")
    ents = [hash_iri(f"{EX}C{i}") for i in range(5)] + PROTECTED_ENTS
    got = canonical.canonical_entities(ents, key)
    as_if_hashed = sorted(ents, key=lambda e: e if e not in PROTECTED_ENTS
                          else hash_iri(e))
    assert got == as_if_hashed
    assert got != sorted(ents)


def test_triples_follow_the_token_order_not_the_iri_strings():
    g = Graph()
    a, b, c = (URIRef(f"http://z.org/{x}") for x in "abc")
    g.add((a, RDFS.subClassOf, b))
    g.add((c, RDFS.subClassOf, a))
    ents = [str(c), str(b), str(a)]                  # tokens e0=c, e1=b, e2=a
    triples, toks = canonical.embedder_input(g, ents)
    assert [str(t) for t in toks] == ["e0", "e1", "e2"]
    assert [tuple(map(str, t)) for t in triples] == [("e0", "p0", "e2"),
                                                     ("e2", "p0", "e1")]


def test_unknown_variant_is_refused():
    with pytest.raises(ValueError):
        canonical.order_key("anonymised")
