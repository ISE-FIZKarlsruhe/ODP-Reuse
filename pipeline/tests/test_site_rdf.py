"""RDF written for the site: byte-stable Turtle (no noise diffs on regeneration)."""
from pathlib import Path

from rdflib import Graph
from rdflib.compare import isomorphic

import gen_site
import site_rdf

DUL = Path(__file__).resolve().parents[2] / "docs" / "patterns" / "DUL.owl"


def test_pattern_turtle_is_byte_stable(tmp_path):
    out = []
    for i in (1, 2):                                   # two independent parses
        g, _fmt = gen_site.parse_pattern(DUL)
        gen_site.write_pattern_turtle(g, tmp_path / f"{i}.ttl")
        out.append((tmp_path / f"{i}.ttl").read_bytes())
    assert out[0] == out[1]


def test_canonical_turtle_keeps_the_triples():
    g, _fmt = gen_site.parse_pattern(DUL)
    assert isomorphic(g, Graph().parse(data=site_rdf.canonical_turtle(g), format="turtle"))


def test_relative_iris_of_a_pattern_do_not_name_the_machine(tmp_path):
    # rdflib resolves "#X" against the file's location, which would publish the
    # build machine's path in docs/patterns/*.ttl
    f = tmp_path / "rel.owl"
    f.write_text('<?xml version="1.0"?>\n<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
                 'xmlns:owl="http://www.w3.org/2002/07/owl#"><owl:Class rdf:about="#X"/></rdf:RDF>\n',
                 encoding="utf-8")
    g, _fmt = gen_site.parse_pattern(f)
    assert {str(s) for s in g.subjects()} == {"file:///odp-reuse/patterns/rel.owl#X"}
