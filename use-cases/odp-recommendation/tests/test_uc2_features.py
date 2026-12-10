"""Ontology features from the parsed graph, with pattern-vocabulary masking."""
from __future__ import annotations

from recobench import features
from recobench.features import PatternMask

DUL_NS = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#"


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


TTL = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix dul: <http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#> .
@prefix ex: <http://example.org/robots#> .
<http://example.org/robots> a owl:Ontology .
ex:Robot a owl:Class ; rdfs:subClassOf dul:Agent ; rdfs:label "Mechanical servant" .
dul:Agent rdfs:label "Agentive entity" .
ex:serialNumber a owl:DatatypeProperty ; rdfs:range xsd:integer .
"""

RDFXML = """<?xml version="1.0"?>
<!DOCTYPE rdf:RDF [
  <!ENTITY dul "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#" >
]>
<rdf:RDF xmlns="http://example.org/robots#"
     xml:base="http://example.org/robots"
     xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
     xmlns:owl="http://www.w3.org/2002/07/owl#"
     xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
  <owl:Ontology rdf:about="http://example.org/robots"/>
  <owl:Class rdf:about="http://example.org/robots#Robot">
    <rdfs:subClassOf rdf:resource="&dul;Agent"/>
    <rdfs:label>Mechanical servant</rdfs:label>
  </owl:Class>
</rdf:RDF>
"""


def test_turtle_prefixed_names_are_features(tmp_path):
    f = features.extract_features(_write(tmp_path, "a.ttl", TTL), PatternMask.empty())
    assert {"robot", "agent", "mechanical", "servant", "serial", "number"} <= f.tokens_raw
    assert f.parsed


def test_rdfxml_entity_references_are_expanded(tmp_path):
    mask = PatternMask(namespaces=[DUL_NS], iris=[])
    f = features.extract_features(_write(tmp_path, "a.owl", RDFXML), mask)
    assert "agent" in f.tokens_raw
    assert "agent" not in f.tokens_masked
    assert "robot" in f.tokens_masked


def test_mask_drops_pattern_iris_together_with_their_labels(tmp_path):
    mask = PatternMask(namespaces=[DUL_NS], iris=[])
    f = features.extract_features(_write(tmp_path, "a.ttl", TTL), mask)
    assert "agentive" in f.tokens_raw            # the label of dul:Agent
    assert "agentive" not in f.tokens_masked
    assert "agent" not in f.tokens_masked
    assert {"robot", "mechanical", "servant"} <= f.tokens_masked
    assert f.n_terms_masked == 1                 # one pattern IRI was masked


def test_mask_by_exact_iri(tmp_path):
    mask = PatternMask(namespaces=[], iris=[DUL_NS + "Agent"])
    f = features.extract_features(_write(tmp_path, "a.ttl", TTL), mask)
    assert "agent" not in f.tokens_masked


def test_builtin_vocabulary_is_neither_feature_nor_entity(tmp_path):
    f = features.extract_features(_write(tmp_path, "a.ttl", TTL), PatternMask.empty())
    assert "integer" not in f.tokens_raw
    assert not any(e.startswith("http://www.w3.org/2001/XMLSchema#") for e in f.entities)
    assert DUL_NS + "Agent" in f.entities
    assert "http://example.org/robots#Robot" in f.entities


def test_file_name_is_not_a_feature(tmp_path):
    # GitHub file names carry owner and repository names; they must not leak
    # repository identity into the similarity feature.
    f = features.extract_features(
        _write(tmp_path, "someowner_secretrepo_file.ttl", TTL), PatternMask.empty())
    assert "someowner" not in f.tokens_raw
    assert "secretrepo" not in f.tokens_raw


def test_a_reference_to_the_document_itself_is_not_a_feature(tmp_path):
    # `<>` (Turtle) or rdf:about="" without xml:base resolves to the file's own
    # location, whose last segment is the file name -- on GitHub the owner and
    # repository (v2.0.0: 3 gated hosts). It must not leak into the features.
    body = TTL.replace("<http://example.org/robots> a owl:Ontology .",
                       "<> a owl:Ontology .")
    f = features.extract_features(
        _write(tmp_path, "someowner_secretrepo_file.ttl", body), PatternMask.empty())
    assert {"robot", "mechanical", "servant"} <= f.tokens_raw
    assert not {"someowner", "secretrepo"} & f.tokens_raw
    xml = RDFXML.replace(' xml:base="http://example.org/robots"', "").replace(
        'rdf:about="http://example.org/robots"', 'rdf:about=""')
    g = features.extract_features(
        _write(tmp_path, "otherowner_hiddenrepo_onto.owl", xml), PatternMask.empty())
    assert "robot" in g.tokens_raw
    assert not {"otherowner", "hiddenrepo"} & g.tokens_raw


def test_text_is_the_sorted_token_bag(tmp_path):
    f = features.extract_features(_write(tmp_path, "a.ttl", TTL), PatternMask.empty())
    assert f.text_raw.split() == sorted(f.tokens_raw)


def test_mask_namespace_needs_a_separator(tmp_path):
    # the namespace of <http://x.org/onto> masks <http://x.org/onto#A> and
    # <http://x.org/onto/A> but not <http://x.org/ontology#A>
    mask = PatternMask.from_ontology_iris(["http://x.org/onto"])
    assert mask("http://x.org/onto#A")
    assert mask("http://x.org/onto/A")
    assert mask("http://x.org/onto")
    assert not mask("http://x.org/ontology#A")


def test_mask_round_trips_through_json(tmp_path):
    m = PatternMask(namespaces=["http://a.org/"], iris=["http://b.org/x#Y"])
    m2 = PatternMask.from_json(m.to_json())
    assert m2("http://a.org/z") and m2("http://b.org/x#Y") and not m2("http://c.org/")
    assert m.digest() == m2.digest()


def test_feature_cache_reuses_results_by_content_hash(tmp_path):
    p = _write(tmp_path, "a.ttl", TTL)
    cache = features.FeatureCache(tmp_path / "cache.json", PatternMask.empty())
    f1 = cache.get(p, "abc")
    cache.save()
    cache2 = features.FeatureCache(tmp_path / "cache.json", PatternMask.empty())
    assert "abc" in cache2
    assert cache2.get(p, "abc").tokens_raw == f1.tokens_raw
    # a different mask invalidates the cache
    cache3 = features.FeatureCache(tmp_path / "cache.json",
                                   PatternMask(namespaces=[DUL_NS], iris=[]))
    assert "abc" not in cache3


def test_feature_cache_is_invalidated_by_a_new_parser_or_extractor(tmp_path, monkeypatch):
    # features are keyed by content hash; a change of the extraction code or of
    # the gate's parser (pipeline/odpqual/entities.py, e.g. the base relative
    # IRIs resolve against) must not reuse features computed by the old one
    p = _write(tmp_path, "a.ttl", TTL)
    cache = features.FeatureCache(tmp_path / "cache.json", PatternMask.empty())
    cache.get(p, "abc")
    cache.save()
    assert "abc" in features.FeatureCache(tmp_path / "cache.json", PatternMask.empty())
    monkeypatch.setattr(features, "parser_fingerprint", lambda: "another-parser")
    assert "abc" not in features.FeatureCache(tmp_path / "cache.json", PatternMask.empty())


def test_the_parser_fingerprint_does_not_depend_on_the_checkouts_line_ends(
        tmp_path, monkeypatch):
    # git checks entities.py out with CRLF on Windows (core.autocrlf) and with LF
    # elsewhere; the same parser must give the same fingerprint, which the frozen
    # groups' summary.json records. A real change still changes it.
    import types
    src = open(features.odpqual_entities().__file__, "rb").read().replace(b"\r\n", b"\n")
    fps = {}
    for name, body in (("lf", src), ("crlf", src.replace(b"\n", b"\r\n")),
                       ("changed", src + b"# a change\n")):
        p = tmp_path / name / "entities.py"
        p.parent.mkdir()
        p.write_bytes(body)
        monkeypatch.setattr(features, "odpqual_entities",
                            lambda p=p: types.SimpleNamespace(__file__=str(p)))
        fps[name] = features.parser_fingerprint()
    assert fps["lf"] == fps["crlf"]
    assert fps["changed"] != fps["lf"]


def test_a_hosts_own_namespace_is_never_masked_wholesale(tmp_path):
    # the host's ontology IRI lies inside a pattern namespace: its own terms stay,
    # exact pattern entity IRIs still go
    body = TTL.replace("<http://example.org/robots> a owl:Ontology .",
                       "<http://www.ontologydesignpatterns.org/ont/dilemmas/core.owl> "
                       "a owl:Ontology .").replace(
        "ex:Robot", "<http://www.ontologydesignpatterns.org/ont/dilemmas/core.owl#Robot>")
    mask = PatternMask(namespaces=["http://www.ontologydesignpatterns.org/ont/"],
                       iris=[DUL_NS + "Agent"])
    f = features.extract_features(_write(tmp_path, "a.ttl", body), mask)
    assert "robot" in f.tokens_masked                     # own namespace
    assert "agent" not in f.tokens_masked                 # exact pattern entity
    assert "serial" in f.tokens_masked                    # not pattern vocabulary
    # an exact pattern entity inside the host's namespace is still masked
    own = "http://www.ontologydesignpatterns.org/ont/dilemmas/core.owl#Robot"
    g = features.extract_features(_write(tmp_path, "b.ttl", body),
                                  PatternMask(namespaces=[], iris=[own]))
    assert "robot" not in g.tokens_masked


def test_mask_form_ignores_scheme_www_and_host_case_only():
    mf = features.mask_form
    assert mf("http://www.A.org/Path#X") == mf("https://a.org/Path#X") == "a.org/Path#X"
    assert mf("http://a.org/path#X") != mf("http://a.org/Path#X")     # path keeps case
    assert mf("urn:x:y") == "urn:x:y"
    m = PatternMask(namespaces=["http://www.a.org/ns#"], iris=["https://b.org/x#Y"])
    assert m("https://a.org/ns#Z") and m("http://www.b.org/x#Y") and not m("http://a.org/ns2#Z")
