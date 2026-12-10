"""RQ2 in one unit: which forms does each reused pattern entity take in its host?

The unit is a reused entity of one ontology (an IRI in host ∩ the union of the
ontology's reused patterns). Forms are detected once per ontology, against that
union, so an axiom between two reused patterns is never mistaken for the host
extending a pattern, and an IRI shared by many patterns (the DOS-DP relations)
is looked at once rather than once per pattern.
"""
from rdflib import Graph

from odpstats.forms import (
    axiom_keys,
    entity_form_variants,
    entity_forms,
    imports_pattern,
    imported_iris,
    norm_iri,
    ontology_iris,
)

PFX = """
@prefix p: <http://pat.example/p#> .
@prefix q: <http://pat.example/q#> .
@prefix h: <http://host.example/h#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""

P = "http://pat.example/p#"
Q = "http://pat.example/q#"


def g_of(ttl: str) -> Graph:
    g = Graph()
    g.parse(data=PFX + ttl, format="turtle")
    return g


def test_subclass_and_superclass_need_a_non_pattern_partner():
    g = g_of("""
        h:A rdfs:subClassOf p:Agent .
        p:Person rdfs:subClassOf p:Agent .
        p:Agent rdfs:subClassOf h:Thing .
        p:Person rdfs:subClassOf [ a owl:Restriction ;
                                   owl:onProperty p:hasRole ;
                                   owl:someValuesFrom h:Role ] .
    """)
    reused = {P + "Agent", P + "Person", P + "hasRole"}
    p_union = reused | {P + "Role"}

    forms = entity_forms(g, reused, p_union)

    # h:A below p:Agent is the host extending the pattern; p:Person below
    # p:Agent is the pattern's own axiom and adds nothing.
    assert forms[P + "Agent"] == {"subclass_of_pattern", "superclass_of_pattern"}
    # p:Person's only non-pattern superclass is an anonymous restriction.
    assert forms[P + "Person"] == {"superclass_of_pattern",
                                   "superclass_of_pattern_anonymous"}
    assert forms[P + "hasRole"] == {"in_restriction"}


def test_property_forms_and_equivalence():
    g = g_of("""
        h:hasPart rdfs:subPropertyOf p:isRelatedTo .
        p:hasRole rdfs:subPropertyOf h:rel .
        p:isRelatedTo rdfs:subPropertyOf p:hasRole .
        h:x p:hasRole h:y .
        h:Agent2 owl:equivalentClass p:Agent .
    """)
    reused = {P + "isRelatedTo", P + "hasRole", P + "Agent"}

    forms = entity_forms(g, reused, set(reused))

    assert forms[P + "isRelatedTo"] == {"subproperty_of_pattern"}
    assert forms[P + "hasRole"] == {"superproperty_of_pattern", "used_as_property"}
    assert forms[P + "Agent"] == {"equivalence"}


def test_axiom_between_two_reused_patterns_is_not_a_host_extension():
    # p:Agent (pattern p) below q:Object (pattern q). Per pair, the old count
    # credited q:Object with a subclass for pattern q, because p:Agent is not in
    # q. Once per ontology, both are pattern entities and nothing is credited.
    g = g_of("p:Agent rdfs:subClassOf q:Object .")
    reused = {P + "Agent", Q + "Object"}

    forms = entity_forms(g, reused, set(reused))

    assert forms.get(Q + "Object", set()) == set()
    assert forms.get(P + "Agent", set()) == set()


def test_entities_outside_the_reused_set_get_no_forms():
    # p:Role is a pattern entity the host never uses as an entity, so it is not
    # a unit, even though it fills a restriction here.
    g = g_of("""
        h:A rdfs:subClassOf [ a owl:Restriction ; owl:onProperty h:r ;
                              owl:someValuesFrom p:Role ] .
    """)

    forms = entity_forms(g, {P + "Agent"}, {P + "Agent", P + "Role"})

    assert P + "Role" not in forms


def test_norm_iri_ignores_scheme_www_trailing_separator_and_owl_suffix():
    want = "http://ontologydesignpatterns.org/cp/owl/agentrole"
    for iri in ("http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl",
                "https://www.ontologydesignpatterns.org/cp/owl/agentrole.owl#",
                "http://ontologydesignpatterns.org/cp/owl/agentrole/",
                " http://www.ontologydesignpatterns.org/cp/owl/agentrole.OWL "):
        assert norm_iri(iri) == want
    assert norm_iri("http://ex.org/a/b") != norm_iri("http://ex.org/a/c")


def test_ontology_and_import_iris_are_read_from_the_raw_graph():
    raw = g_of("""
        <http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl> a owl:Ontology ;
            owl:versionIRI <http://www.ontologydesignpatterns.org/cp/owl/agentrole/1.1> .
        <http://host.example/h> a owl:Ontology ;
            owl:imports <https://www.ontologydesignpatterns.org/cp/owl/agentrole.owl> ,
                        <http://other.example/x.owl> .
    """)

    assert ontology_iris(raw) == {
        "http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl",
        "http://www.ontologydesignpatterns.org/cp/owl/agentrole/1.1",
        "http://host.example/h",
    }
    assert imported_iris(raw) == {
        "https://www.ontologydesignpatterns.org/cp/owl/agentrole.owl",
        "http://other.example/x.owl",
    }


# ----------------------------------------------------------------------
# One partner rule for every form (review B-2, B-3, extra finding 1)
#
# "every_form" (the default): an axiom whose IRIs all come from the host's
# reused patterns is pattern content, not a reuse form, whatever the form.
# "named_only": the v1.x / v1.4.0-preview rule, where only a NAMED sub- or
# superclass / -property partner is tested against p_union. Both variants are
# computed; owl:sameAs is in neither.
# ----------------------------------------------------------------------

def test_sameas_is_not_an_equivalence_form():
    g = g_of("h:x owl:sameAs p:Agent .")
    reused = {P + "Agent"}

    for rule in ("every_form", "named_only"):
        assert entity_forms(g, reused, set(reused), partner_rule=rule) == {}, rule


def test_equivalence_between_two_pattern_entities_is_pattern_content():
    g = g_of("p:Agent owl:equivalentClass q:Object .")
    reused = {P + "Agent", Q + "Object"}

    assert entity_forms(g, reused, set(reused)) == {}
    assert entity_forms(g, reused, set(reused), partner_rule="named_only") == {
        P + "Agent": {"equivalence"}, Q + "Object": {"equivalence"}}


def test_a_pattern_axiom_restated_in_the_host_takes_no_form():
    # p:Person ⊑ ∃p:hasRole.p:Role: every IRI comes from the reused pattern
    g = g_of("""
        p:Person rdfs:subClassOf [ a owl:Restriction ; owl:onProperty p:hasRole ;
                                   owl:someValuesFrom p:Role ] .
    """)
    reused = {P + "Person", P + "hasRole", P + "Role"}

    assert entity_forms(g, reused, set(reused)) == {}
    named = entity_forms(g, reused, set(reused), partner_rule="named_only")
    assert named == {
        P + "Person": {"superclass_of_pattern", "superclass_of_pattern_anonymous"},
        P + "hasRole": {"in_restriction"}, P + "Role": {"in_restriction"}}


def test_a_restriction_counts_when_its_axiom_names_a_host_iri():
    # the restriction itself holds pattern IRIs only; the axiom it sits in is
    # the host's (h:A ⊑ ...), so the host builds on the pattern here
    g = g_of("""
        h:A rdfs:subClassOf [ a owl:Restriction ; owl:onProperty p:rel ;
                              owl:someValuesFrom p:C ] .
    """)
    reused = {P + "rel", P + "C"}

    assert entity_forms(g, reused, set(reused)) == {
        P + "rel": {"in_restriction"}, P + "C": {"in_restriction"}}


def test_builtin_iris_are_not_host_iris():
    g = g_of("""
        p:Agent rdfs:subClassOf owl:Thing .
        p:rel rdfs:subPropertyOf owl:topObjectProperty .
    """)
    reused = {P + "Agent", P + "rel"}

    assert entity_forms(g, reused, set(reused)) == {}
    assert entity_forms(g, reused, set(reused), partner_rule="named_only") == {
        P + "Agent": {"superclass_of_pattern"}, P + "rel": {"superproperty_of_pattern"}}


def test_property_use_needs_a_host_iri_in_the_triple():
    reused = {P + "hasRole"}
    only_pattern = g_of("p:x p:hasRole p:y .")
    with_host = g_of("p:x p:hasRole p:y . h:z p:hasRole p:y .")
    pattern_iris = reused | {P + "x", P + "y"}

    assert entity_forms(only_pattern, reused, set(reused), pattern_iris=pattern_iris) == {}
    assert entity_forms(only_pattern, reused, set(reused), partner_rule="named_only") == {
        P + "hasRole": {"used_as_property"}}
    assert entity_forms(with_host, reused, set(reused), pattern_iris=pattern_iris) == {
        P + "hasRole": {"used_as_property"}}


def test_every_iri_of_a_reused_pattern_counts_as_pattern_content():
    # p:john and p:student occur in the pattern file without being entities of
    # it (no declaration, no class position): they still come from the pattern
    g = g_of("p:john p:hasRole p:student .")
    reused = {P + "hasRole"}

    assert entity_forms(g, reused, set(reused)) == {P + "hasRole": {"used_as_property"}}
    assert entity_forms(g, reused, set(reused),
                        pattern_iris={P + "hasRole", P + "john", P + "student"}) == {}


def test_a_gci_gives_its_named_superclass_a_form_only_with_a_host_iri():
    reused = {P + "rel", P + "A", P + "B"}
    host_gci = g_of("""
        [ a owl:Restriction ; owl:onProperty p:rel ; owl:someValuesFrom h:X ]
            rdfs:subClassOf p:A .
    """)
    pattern_gci = g_of("""
        [ a owl:Restriction ; owl:onProperty p:rel ; owl:someValuesFrom p:B ]
            rdfs:subClassOf p:A .
    """)

    assert entity_forms(host_gci, reused, set(reused)) == {
        P + "A": {"subclass_of_pattern"}, P + "rel": {"in_restriction"}}
    assert entity_forms(pattern_gci, reused, set(reused)) == {}
    assert entity_forms(pattern_gci, reused, set(reused), partner_rule="named_only")[
        P + "A"] == {"subclass_of_pattern"}


def test_both_variants_and_the_copied_verbatim_flag_per_unit():
    host = g_of("""
        p:Person rdfs:subClassOf [ a owl:Restriction ; owl:onProperty p:hasRole ;
                                   owl:someValuesFrom p:Role ] .
        p:Agent owl:equivalentClass q:Object .
        h:A rdfs:subClassOf p:Thing2 .
    """)
    # the same restriction axiom, written in another order with another blank node
    pattern = g_of("""
        p:Person rdfs:subClassOf [ owl:someValuesFrom p:Role ; a owl:Restriction ;
                                   owl:onProperty p:hasRole ] .
    """)
    reused = {P + "Person", P + "hasRole", P + "Role", P + "Agent", Q + "Object",
              P + "Thing2"}

    v = entity_form_variants(host, reused, set(reused), pattern_axioms=axiom_keys(pattern))

    # p:Person's only form comes from an axiom copied verbatim from the pattern
    assert v[P + "Person"] == {
        "every_form": set(),
        "named_only": {"superclass_of_pattern", "superclass_of_pattern_anonymous"},
        "copied_verbatim_only": True}
    assert v[P + "hasRole"]["copied_verbatim_only"] is True
    # p:Agent ≡ q:Object holds pattern IRIs only but is not in the pattern file:
    # the rule removes it, yet it is not a verbatim copy
    assert v[P + "Agent"] == {"every_form": set(), "named_only": {"equivalence"},
                              "copied_verbatim_only": False}
    assert v[P + "Thing2"] == {"every_form": {"subclass_of_pattern"},
                               "named_only": {"subclass_of_pattern"},
                               "copied_verbatim_only": False}


def test_axiom_identity_ignores_blank_nodes_set_order_and_symmetry_but_not_chain_order():
    a = axiom_keys(g_of("""
        p:A owl:equivalentClass [ owl:intersectionOf ( p:B p:C ) ] .
        p:D owl:equivalentClass p:E .
        p:r owl:propertyChainAxiom ( p:s p:t ) .
    """))
    b = axiom_keys(g_of("""
        p:A owl:equivalentClass [ owl:intersectionOf ( p:C p:B ) ] .
        p:E owl:equivalentClass p:D .
        p:r owl:propertyChainAxiom ( p:t p:s ) .
    """))

    assert len(a) == len(b) == 3
    assert len(a & b) == 2            # the chains differ, the rest is the same


def test_imports_pattern_matches_after_normalisation_only():
    pattern = {"http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl"}

    assert imports_pattern(
        {"https://ontologydesignpatterns.org/cp/owl/agentrole"}, pattern)
    # A prefix is not the pattern: importing the library root or a sibling
    # pattern must not count.
    assert not imports_pattern(
        {"http://www.ontologydesignpatterns.org/cp/owl/"}, pattern)
    assert not imports_pattern(
        {"http://www.ontologydesignpatterns.org/cp/owl/agentrole-ext.owl"}, pattern)
    # DOS-DP fills carry the OWL API's anonymous ontology IRI: never a match.
    assert not imports_pattern({"urn:unnamed:ontology#ont1"},
                               {"urn:unnamed:ontology#ont1"})
    assert not imports_pattern(set(), pattern)
