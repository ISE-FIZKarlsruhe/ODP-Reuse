"""Built-in IRIs of the xsd:, rdf:, rdfs: and owl: vocabularies are not entities.

The WIDE set takes the objects of rdfs:domain and rdfs:range, so datatypes such
as xsd:integer became "entities" a host could share with a pattern: in v1.4.0, 36
kept GitHub ontologies and 1 Paper & Repo ontology passed G5 through datatypes
alone. Only owl:Thing and owl:Nothing were dropped. Every rule that reads an
entity set -- G2(c), G4, G5, complete reuse -- and every n_* column must now
ignore them.
"""
from pathlib import Path

from rdflib import Graph

from odpqual.entities import collect_entities
from odpqual.gate import analyse_ontology, apply_gate

PRE = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix p: <http://odp.org/p#> .
@prefix o: <http://ex.org/o#> .
"""


def graph(body: str) -> Graph:
    return Graph().parse(data=PRE + body, format="turtle")


def gate(tmp_path: Path, onto: str, pattern: str):
    """Gate one ontology with one attached pattern; return its record."""
    d = tmp_path / "github_dataset" / "onto"
    (d / "patterns").mkdir(parents=True)
    (d / "onto.ttl").write_text(PRE + "<http://ex.org/o> a owl:Ontology .\n" + onto, encoding="utf-8")
    (d / "patterns" / "p.ttl").write_text(PRE + "<http://odp.org/p> a owl:Ontology .\n" + pattern,
                                          encoding="utf-8")
    rec = analyse_ontology(d, "github")
    return apply_gate([rec])[0]


# ---------------------------------------------------------------- entity sets

def test_a_datatype_range_is_not_an_entity():
    g = graph("o:age a owl:DatatypeProperty ; rdfs:range xsd:integer .")

    assert collect_entities(g, wide=True) == ["http://ex.org/o#age"]


def test_rdf_rdfs_and_owl_terms_are_not_entities_wide_or_narrow():
    g = graph("""
o:A a owl:Class ; rdfs:subClassOf owl:Thing , rdfs:Resource .
rdfs:Literal a rdfs:Class .
owl:Thing a owl:Class .
o:p a owl:ObjectProperty ; rdfs:range rdf:List ; rdfs:domain rdfs:Resource .
o:q a owl:DatatypeProperty ; rdfs:range rdfs:Literal .
o:B owl:equivalentClass [ a owl:Restriction ; owl:onProperty o:q ; owl:someValuesFrom xsd:string ] .
""")

    assert collect_entities(g, wide=True) == ["http://ex.org/o#A", "http://ex.org/o#B",
                                             "http://ex.org/o#p", "http://ex.org/o#q"]
    assert collect_entities(g, wide=False) == ["http://ex.org/o#A", "http://ex.org/o#p",
                                              "http://ex.org/o#q"]


# --------------------------------------------------------------- gate rules

def test_sharing_only_a_datatype_is_no_ground_truth(tmp_path):
    # G5: the only IRI host and pattern share is xsd:string
    rec = gate(tmp_path,
               "o:name a owl:DatatypeProperty ; rdfs:range xsd:string .",
               "p:label a owl:DatatypeProperty ; rdfs:range xsd:string .")

    assert rec.n_entities_wide == 1
    assert rec.n_gt_patterns == 0
    assert rec.drop_reason == "G5_has_gt:no_pattern_overlap"


def test_a_datatype_is_not_an_entity_the_ontology_contributes(tmp_path):
    # G4: everything but xsd:dateTime comes from the pattern
    rec = gate(tmp_path,
               "p:A a owl:Class . p:at a owl:DatatypeProperty ; rdfs:range xsd:dateTime .",
               "p:A a owl:Class . p:B a owl:Class . p:at a owl:DatatypeProperty .")

    assert rec.n_own_entities == 0
    assert rec.drop_reason == "G4_substantive:own_entities=0<1"


def test_entity_sets_differing_only_in_datatypes_are_identical(tmp_path):
    # G2(c): {A, v} versus {A, v}, once xsd:string and xsd:integer are set aside
    rec = gate(tmp_path,
               "p:A a owl:Class . p:v a owl:DatatypeProperty ; rdfs:range xsd:string .",
               "p:A a owl:Class . p:v a owl:DatatypeProperty ; rdfs:range xsd:integer .")

    assert rec.drop_reason == "G2_pattern_copy:identical_entities(p)"


def test_a_pattern_is_complete_without_its_datatypes(tmp_path):
    # complete reuse: the pattern's own entities are all present; its xsd range is not
    rec = gate(tmp_path,
               "p:A a owl:Class . p:at a owl:DatatypeProperty . o:Mine a owl:Class .",
               "p:A a owl:Class . p:at a owl:DatatypeProperty ; rdfs:range xsd:dateTime .")

    assert rec.n_complete_patterns == 1
    assert rec.max_reuse_pct == 100.0
    assert rec.stage_reached == "complete_reuse"


def test_a_pattern_of_datatypes_only_has_no_entities(tmp_path):
    rec = gate(tmp_path,
               "o:A a owl:Class ; rdfs:subClassOf [ owl:onProperty o:v ; owl:allValuesFrom xsd:string ] .",
               "<http://odp.org/p#x> rdfs:range xsd:string .")

    assert rec.patterns == {}
    assert rec.n_complete_patterns == 0 and rec.n_gt_patterns == 0
