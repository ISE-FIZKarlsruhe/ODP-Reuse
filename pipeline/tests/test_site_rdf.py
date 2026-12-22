"""RDF written for the site: byte-stable Turtle (no noise diffs on regeneration)."""
import re
from pathlib import Path

from rdflib import Graph
from rdflib.compare import isomorphic

import gen_site
import site_rdf

REPO = Path(__file__).resolve().parents[2]
DUL = REPO / "docs" / "patterns" / "DUL.owl"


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


def test_emails_are_removed_and_names_kept():
    from rdflib import Literal, Namespace, URIRef
    from rdflib.namespace import DC, FOAF, RDF, RDFS, XSD
    ex = Namespace("http://example.org/")
    g = Graph()
    g.add((ex.o, DC.creator, Literal("Jane Doe <jane.doe@uni.example>")))
    g.add((ex.o, FOAF.mbox, URIRef("mailto:jane@uni.example")))
    g.add((URIRef("MAILTO:x@example.net"), RDF.type, FOAF.Agent))
    g.add((ex.o, RDFS.comment, Literal("Contact\nA.B@EXAMPLE.COM, thanks", lang="en")))
    g.add((ex.o, DC.contributor, Literal("x.y@lab.example.org", datatype=XSD.string)))
    g.add((ex.o, RDFS.label, Literal("kept as it is")))
    assert site_rdf.scrub_emails(g) == 5
    ttl = site_rdf.canonical_turtle(g)
    for s in ("@uni.example", "@EXAMPLE.COM", "@example.net", "@lab.example.org", "mailto:", "MAILTO:"):
        assert s not in ttl, s
    assert "Jane Doe <[email removed]>" in ttl
    assert (ex.o, RDFS.comment, Literal("Contact\n[email removed], thanks", lang="en")) in g
    assert (ex.o, DC.contributor, Literal("[email removed]", datatype=XSD.string)) in g
    assert (ex.o, RDFS.label, Literal("kept as it is")) in g and len(g) == 4


def test_illegal_prefixes_are_renamed_not_the_iris():
    from rdflib import URIRef
    from rdflib.compare import isomorphic
    from rdflib.namespace import OWL, RDF
    g = Graph(bind_namespaces="none")
    g.bind("DUL", "http://example.com/#")                 # the plain name is taken
    g.bind("DUL.", "http://example.org/d#")
    g.bind("9lives", "http://example.net/#")
    g.add((URIRef("http://example.org/d#A"), RDF.type, OWL.Class))
    g.add((URIRef("http://example.net/#B"), RDF.type, URIRef("http://example.com/#C")))
    assert sorted(site_rdf.rename_bad_prefixes(g)) == ["9lives", "DUL."]
    names = {str(ns): p for p, ns in g.namespaces()}
    assert names["http://example.com/#"] == "DUL"
    assert (names["http://example.org/d#"] not in ("DUL", "DUL.")
            and site_rdf.PN_PREFIX.fullmatch(names["http://example.org/d#"]))
    assert site_rdf.PN_PREFIX.fullmatch(names["http://example.net/#"])
    ttl = site_rdf.canonical_turtle(g)
    assert isomorphic(Graph().parse(data=ttl, format="turtle"), g)


def test_vendored_patterns_contain_no_email():
    # a guard: no vendored file shows an address to a reader of its text, by the build's own
    # rule (UTF-16 and &#64; decoded; a literal that only names the mailto: scheme is no address)
    files = sorted((REPO / "docs" / "patterns").iterdir())
    assert files
    for f in files:
        assert not gen_site.text_holds_email(f.read_bytes()), f.name


# real vocabularies and services the site tests name on purpose (namespaces, the
# pattern catalogue, the links in ontoink's script); every other host must be
# reserved for examples (RFC 2606: example.org, example.com, example.net, .example)
REAL_HOSTS = {"www.w3.org", "purl.org", "xmlns.com", "www.ontologydesignpatterns.org",
              "ontologydesignpatterns.org", "w3id.org", "github.com", "doi.org"}
RESERVED = re.compile(r"(?:^|\.)(?:example\.(?:org|com|net)|example|test|invalid|localhost)$", re.I)


def test_site_test_fixtures_name_no_real_domain():
    # the repository is public: an address or host in a fixture must not be anyone's
    here = Path(__file__).resolve().parent
    files = sorted({f for pat in ("test_site_*.py", "test_viewer_*.py", "test_viz_*.py", "test_ship_patterns.py",
                                  "data/*")
                    for f in here.glob(pat) if f.is_file()})
    assert Path(__file__).resolve() in files and here / "test_ship_patterns.py" in files
    found = []
    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace")
        hosts = [m.rsplit("@", 1)[1] for m in site_rdf.EMAIL.findall(text)]
        hosts += re.findall(r"//(?:[A-Za-z0-9._%+-]+@)?([A-Za-z0-9.-]+\.[A-Za-z]{2,})", text)
        hosts += re.findall(r"\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:org|com|net)\b", text, re.I)
        found += sorted({f"{f.name}: {h}" for h in hosts
                         if not RESERVED.search(h) and h.lower() not in REAL_HOSTS})
    assert not found, "hosts that are not reserved for examples:\n" + "\n".join(found)


def test_pattern_turtle_has_no_email_and_reads_back(tmp_path):
    from rdflib import Literal, URIRef
    from rdflib.namespace import FOAF, RDFS
    g = Graph(bind_namespaces="none")
    g.bind("DUL.", "http://example.org/d#")                  # rdflib would write "@prefix DUL.: <...>"
    g.add((URIRef("http://example.org/d#A"), RDFS.comment, Literal("Ask A. B <a.b@example.com>")))
    g.add((URIRef("http://example.org/d#A"), FOAF.mbox, URIRef("mailto:a.b@example.com")))
    gen_site.write_pattern_turtle(g, tmp_path / "p.ttl")
    text = (tmp_path / "p.ttl").read_text(encoding="utf-8")
    assert "example.com" not in text and "mailto:" not in text and "Ask A. B <[email removed]>" in text
    assert len(Graph().parse(data=text, format="turtle")) == 1


SYMMETRIC = REPO / "pipeline" / "tests" / "data" / "symmetric_bnodes.nt"


def test_canonical_turtle_is_fast_on_symmetric_blank_nodes():
    # the shape of a kept GitHub file (every IRI and literal replaced by a placeholder),
    # on which rdflib's exact canonicalisation ran for more than ten minutes
    import subprocess
    import sys
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import site_rdf; from rdflib import Graph; "
            "print(len(site_rdf.canonical_turtle(Graph().parse(sys.argv[2], format='nt'))))")
    try:
        r = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(REPO / "pipeline"), str(SYMMETRIC)],
                           capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        raise AssertionError("canonical_turtle took more than 30 s on 1,565 triples")
    assert r.returncode == 0, r.stderr[-1500:]


def test_canonical_turtle_of_symmetric_blank_nodes_is_stable():
    from rdflib import BNode
    g1, g2 = (Graph().parse(SYMMETRIC, format="nt") for _ in range(2))   # new blank-node labels each time
    t1, t2 = site_rdf.canonical_turtle(g1), site_rdf.canonical_turtle(g2)
    assert t1 == t2
    back = Graph().parse(data=t1, format="turtle")
    named = {tr for tr in g1 if not any(isinstance(x, BNode) for x in tr)}
    assert len(back) == len(g1) and named <= set(back)
    assert len({x for tr in back for x in tr if isinstance(x, BNode)}) == \
        len({x for tr in g1 for x in tr if isinstance(x, BNode)})


def test_generated_prefixes_do_not_depend_on_the_order_of_the_triples():
    # rdflib's Turtle writer names the namespaces of predicates it cannot shorten ns1,
    # ns2, ... in the order it meets them, which follows the store's order
    from rdflib import URIRef
    s, o = URIRef("http://s.example/x"), URIRef("http://s.example/y")
    preds = [URIRef(f"http://{h}.example/onto#rel") for h in ("zeta", "alpha", "mid")]
    g1, g2 = Graph(bind_namespaces="none"), Graph(bind_namespaces="none")
    for p in preds:
        g1.add((s, p, o))
    for p in reversed(preds):
        g2.add((s, p, o))
    t1, t2 = site_rdf.canonical_turtle(g1), site_rdf.canonical_turtle(g2)
    assert t1 == t2
    assert t1.index("http://alpha.example") < t1.index("http://mid.example") < t1.index("http://zeta.example")


def test_equal_valued_literals_keep_one_order():
    # "64"^^xsd:long and 64 compare equal in rdflib's sort, so the writer kept the
    # store's order for them, which follows the hash seed
    import os
    import subprocess
    import sys
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import site_rdf; "
            "from rdflib import Graph, Literal, URIRef; from rdflib.namespace import XSD; g = Graph(); "
            "s = URIRef('http://s.example/x'); "
            "[g.add((s, URIRef('http://s.example/p%d' % i), o)) for i in range(8) for o in "
            "(Literal('64', datatype=XSD.long), Literal(64), Literal('64', datatype=XSD.short), Literal(64.0))]; "
            "sys.stdout.write(site_rdf.canonical_turtle(g))")
    outs = set()
    for seed in ("1", "2", "3", "4", "5"):
        r = subprocess.run([sys.executable, "-s", "-B", "-c", code, str(REPO / "pipeline")], capture_output=True,
                           text=True, timeout=60, env=dict(os.environ, PYTHONHASHSEED=seed))
        assert r.returncode == 0, r.stderr[-1000:]
        outs.add(r.stdout)
    assert len(outs) == 1
