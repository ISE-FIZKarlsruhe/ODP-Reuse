"""Tests for hash_corpus: the hashed twin's side files name files portably.

format_map.csv and hash_failures.csv are published with the twin. They name
every file relative to the corpus with forward slashes (as MANIFEST.csv does
from v2.0.0 on), and a parser message never names the machine the twin was
built on.
"""
import csv
import sys
from pathlib import Path

import pytest

import hash_corpus as hc

# main() refuses to run where the twin's bytes would differ (html5rdf
# importable, Python before 3.11; test_main_refuses_...). The Python that runs
# these tests may have html5rdf, so every other test lets main() run.
REAL_ENVIRONMENT_PROBLEMS = getattr(hc, "environment_problems", None)


@pytest.fixture(autouse=True)
def _any_environment(monkeypatch):
    monkeypatch.setattr(hc, "environment_problems", lambda: [], raising=False)


GOOD = ("@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "<http://ex.org/a> a owl:Ontology .\n<http://ex.org/a#X> a owl:Class .\n")
BROKEN_XML = ('<?xml version="1.0"?>\n<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
              '<rdf:Description rdf:about="x">\n</rdf:RDF>\n')


def corpus(tmp_path: Path) -> Path:
    c = tmp_path / "corpus"
    (c / "github" / "a" / "patterns").mkdir(parents=True)
    (c / "github" / "a" / "a.ttl").write_text(GOOD, encoding="utf-8")
    (c / "github" / "a" / "patterns" / "p.ttl").write_text(GOOD, encoding="utf-8")
    (c / "github" / "b").mkdir(parents=True)
    (c / "github" / "b" / "b.owl").write_text(BROKEN_XML, encoding="utf-8")
    return c


def run(c: Path, out: Path, monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["hash_corpus.py", "--corpus", str(c), "--out", str(out)])
    hc.main()


def rows(p: Path) -> list[dict]:
    with p.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_files_are_named_relative_to_the_corpus_with_forward_slashes(tmp_path, monkeypatch):
    c, out = corpus(tmp_path), tmp_path / "corpus-hashed"
    run(c, out, monkeypatch)

    fm = rows(out / "format_map.csv")
    assert [(r["file_plain"], r["file_hashed"], r["original_format"]) for r in fm] == [
        ("github/a/a.ttl", "github/a/a.nt", "ttl"),
        ("github/a/patterns/p.ttl", "github/a/patterns/p.nt", "ttl"),
        ("github/b/b.owl", "github/b/b.nt", "owl"),
    ]
    assert [r["file"] for r in rows(out / "hash_failures.csv")] == ["github/b/b.owl"]
    assert (out / "github" / "a" / "a.nt").is_file()


N3_ONLY = GOOD + "<http://ex.org/a#X> = <http://ex.org/b#Y> .\n"     # `=` is N3, not Turtle


def test_the_walk_hashes_a_file_only_n3_can_read(tmp_path, monkeypatch):
    # The sink is not context-aware, so rdflib's N3 parser refuses it, and
    # hash_one reads such a file in memory, as the gate does. The walk hands it
    # each file through the long-path prefix on Windows, which
    # odpqual.parse_graph cannot open: the v2.0.0 twin lost the file of a kept
    # ontology (github/Llambi_Web_Semantica_FredText2) that v1.4.0's twin had.
    c = tmp_path / "corpus"
    (c / "github" / "n").mkdir(parents=True)
    (c / "github" / "n" / "n.ttl").write_text(N3_ONLY, encoding="utf-8")
    out = tmp_path / "corpus-hashed"

    run(c, out, monkeypatch)

    assert not (out / "hash_failures.csv").exists()
    assert (out / "github" / "n" / "n.nt").read_text(encoding="utf-8").count("\n") == 3


def test_a_parser_message_names_the_file_by_its_place_in_the_corpus(tmp_path, monkeypatch):
    c, out = corpus(tmp_path), tmp_path / "corpus-hashed"
    run(c, out, monkeypatch)

    detail = rows(out / "hash_failures.csv")[0]["detail"]
    assert detail.startswith("SAXParseException: github/b/b.owl:")
    for machine in (str(tmp_path), tmp_path.as_posix(), str(tmp_path).replace("\\", "/"),
                    "\\\\?\\", "file:"):
        assert machine not in detail, machine


def test_the_side_rows_are_what_the_walk_writes(tmp_path):
    c = corpus(tmp_path)
    src = c / "github" / "b" / "b.owl"
    rel = src.relative_to(c)

    assert hc.map_row(src, rel) == {"file_hashed": "github/b/b.nt", "file_plain": "github/b/b.owl",
                                    "original_format": "owl", "bytes_plain": src.stat().st_size}
    row = hc.failure_row(src, rel, f"SAXParseException: {src}:4:2: mismatched tag")
    assert row == {"file": "github/b/b.owl", "reason": "parse_error",
                   "detail": "SAXParseException: github/b/b.owl:4:2: mismatched tag"}


@pytest.mark.parametrize("where", [
    "file:///elsewhere/corpus/github/b/b.owl",
    "/elsewhere/corpus/github/b/b.owl",
    "D:\\elsewhere\\corpus\\github\\b\\b.owl",
    "\\\\?\\D:\\elsewhere\\corpus\\github\\b\\b.owl",
])
def test_a_failure_row_quoting_the_file_under_another_root_names_its_place(tmp_path, where):
    # the last resort, as parse_graph_format's: a location relative_location
    # cannot foresee (another checkout, a resolved link) is not published either
    c = corpus(tmp_path)
    src = c / "github" / "b" / "b.owl"

    row = hc.failure_row(src, src.relative_to(c),
                         f"SAXParseException: {where}:4:2: mismatched tag")

    assert row["detail"] == "SAXParseException: github/b/b.owl:4:2: mismatched tag"


def test_a_failure_row_quoting_a_long_path_by_repr_names_its_place(tmp_path):
    # hash_one opens a file by its long path on Windows (\\?\C:\...), and an OSError
    # writes that path with repr, which doubles every backslash
    c = corpus(tmp_path)
    src = c / "github" / "b" / "b.owl"
    for where in ("\\\\?\\D:\\Users\\someone\\corpus\\github\\b\\b.owl",
                  "\\\\?\\UNC\\example\\share\\corpus\\github\\b\\b.owl"):
        err = f"PermissionError: [Errno 13] Permission denied: {where!r}"
        row = hc.failure_row(src, src.relative_to(c), err)
        assert row["detail"] == "PermissionError: [Errno 13] Permission denied: 'github/b/b.owl'", where


def test_a_failure_row_without_a_machine_path_keeps_its_message(tmp_path):
    c = corpus(tmp_path)
    src = c / "github" / "b" / "b.owl"
    err = "BadSyntax: at line 3 of <>: Bad syntax (expected directive or statement)"

    assert hc.failure_row(src, src.relative_to(c), err)["detail"] == err


# ---- annotation vocabularies are left intact (review C-7) -------------------
#
# odpqual strips a triple as annotation by its predicate's namespace
# (entities.ANNOTATION_NAMESPACES) and every triple whose object is a literal.
# A hashed predicate is no longer in its namespace, so on the hashed side the
# gate would keep what it strips on the plain side: dcterms:source <iri>,
# skos:broader <iri>, dc:creator <iri>. The twin therefore leaves those
# namespaces intact, as it leaves rdf:, rdfs:, owl: and xsd:, and takes the list
# from odpqual so that the two cannot drift apart.

ANNOTATED = """\
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix dc: <http://purl.org/dc/elements/1.1/> .
@prefix dcterms: <http://purl.org/dc/terms/> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix ex: <http://ex.org/o#> .
<http://ex.org/o> a owl:Ontology ; dc:title "O" ; dcterms:description "an ontology" .
ex:A a owl:Class ; skos:prefLabel "A" ; skos:broader ex:B ; dcterms:source ex:Source .
ex:B a owl:Class ; dc:creator ex:alice ; dcterms:description "B" .
ex:C a owl:Class ; rdfs:subClassOf ex:A .
"""
DC_TITLE = "http://purl.org/dc/elements/1.1/title"
DCT_DESCRIPTION = "http://purl.org/dc/terms/description"
SKOS_PREFLABEL = "http://www.w3.org/2004/02/skos/core#prefLabel"


def hash_file(tmp_path: Path, text: str = ANNOTATED) -> tuple[Path, Path]:
    src = tmp_path / "plain" / "o.ttl"
    src.parent.mkdir(parents=True)
    src.write_text(text, encoding="utf-8")
    dst = tmp_path / "hashed" / "o.nt"
    _n, err = hc.hash_one(src, dst, hc.make_sink_class())
    assert err == ""
    return src, dst


def test_annotation_predicates_survive_the_hash(tmp_path):
    _src, dst = hash_file(tmp_path)

    text = dst.read_text(encoding="utf-8")
    for p in (DC_TITLE, DCT_DESCRIPTION, SKOS_PREFLABEL):
        assert f"<{p}>" in text, p
    assert "http://ex.org/" not in text          # the ontology's own IRIs are hashed


def test_odpqual_strips_the_same_triples_from_the_plain_and_the_hashed_file(tmp_path):
    from rdflib import Graph, URIRef

    from build_release import hash_iri
    from odpqual.entities import collect_entities, parse_graph, strip_annotations

    src, dst = hash_file(tmp_path)
    plain, _err = parse_graph(src)
    hashed = Graph().parse(dst.as_posix(), format="nt")

    plain_kept, plain_removed = strip_annotations(plain)
    hashed_kept, hashed_removed = strip_annotations(hashed)

    assert (plain_removed, len(plain_kept)) == (hashed_removed, len(hashed_kept)) == (8, 4)
    keep = hc.protected_prefixes()

    def h(t):
        return t if not isinstance(t, URIRef) or str(t).startswith(keep) else URIRef(hash_iri(str(t)))
    assert {(h(s), h(p), h(o)) for s, p, o in plain_kept} == set(hashed_kept)
    assert len(collect_entities(plain_kept)) == len(collect_entities(hashed_kept)) == 3


def test_the_list_is_odpquals_own(monkeypatch):
    from odpqual import entities

    keep = hc.protected_prefixes()
    assert all(ns.startswith(keep) for ns in entities.ANNOTATION_NAMESPACES)
    assert all(str(p).startswith(keep) for p in entities.ANNOTATION_PREDICATES)
    monkeypatch.setattr(entities, "ANNOTATION_NAMESPACES",
                        entities.ANNOTATION_NAMESPACES + ("http://annotations.example/ns#",))
    assert "http://annotations.example/ns#" in hc.protected_prefixes()


def test_the_self_test_reference_leaves_the_same_namespaces_intact(tmp_path):
    # --self-test compares the streaming transform with an in-memory one; both
    # must apply the same rule, or every annotated file reads as a divergence
    d = tmp_path / "corpus" / "github" / "o"
    d.mkdir(parents=True)
    (d / "o.ttl").write_text(ANNOTATED + "".join(
        f'ex:K{i} a owl:Class ; skos:prefLabel "K{i}" ; skos:broader ex:A .\n' for i in range(40)),
        encoding="utf-8")

    assert hc.self_test(tmp_path / "corpus", hc.make_sink_class(), n=1)


def test_the_self_test_reads_its_reference_as_odpqual_does(tmp_path):
    # odpqual.parse_graph, like hash_one, tries several formats: a Turtle file
    # named .rdf (github/333-333-333_text-2-rdf_output in v2.0.0) is read by
    # both, so the self-test must compare it, not report a divergence
    d = tmp_path / "corpus" / "github" / "t"
    d.mkdir(parents=True)
    (d / "t.rdf").write_text(GOOD + "".join(
        f"<http://ex.org/a#K{i}> a owl:Class .\n" for i in range(60)), encoding="utf-8")

    assert hc.self_test(tmp_path / "corpus", hc.make_sink_class(), n=1)


# ---- statements the twin leaves out (decisions D2 and D4, 14 Dec 2026) -------
#
# D2: CPANN, the annotation schema of ontologydesignpatterns.org, was kept
# readable as one of the annotation namespaces above, so 42 of the 683 kept
# ontologies still named ontologydesignpatterns.org in an identifier of the
# twin. Every statement that uses a CPANN IRI -- as subject, predicate, object
# or a literal's datatype -- is now left out and counted.

CPANN = "http://www.ontologydesignpatterns.org/schemas/cpannotationschema.owl#"
CPANN_TTL = """\
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix cp: <http://www.ontologydesignpatterns.org/schemas/cpannotationschema.owl#> .
@prefix ex: <http://ex.org/o#> .
<http://ex.org/o> a owl:Ontology ; cp:hasIntent "to model roles" .
cp:hasIntent a owl:AnnotationProperty .
ex:A a owl:Class ; rdfs:seeAlso cp:coversRequirements .
ex:B a owl:Class ; rdfs:comment "typed"^^cp:Text .
ex:C a owl:Class ; rdfs:subClassOf ex:A .
"""


def test_a_statement_that_uses_the_cpann_vocabulary_is_left_out(tmp_path):
    # as predicate, subject, object and datatype: 4 of the 9 statements
    _src, dst = hash_file(tmp_path, CPANN_TTL)

    text = dst.read_text(encoding="utf-8")
    assert "cpannotationschema" not in text
    assert text.count("\n") == 5


def test_hash_one_counts_the_statements_it_leaves_out_by_reason(tmp_path):
    from collections import Counter
    src = tmp_path / "o.ttl"
    src.write_text(CPANN_TTL, encoding="utf-8")
    dropped: Counter = Counter()

    n, err = hc.hash_one(src, tmp_path / "o.nt", hc.make_sink_class(), dropped=dropped)

    assert (n, err, dropped) == (5, "", {"cpann": 4})


def test_the_in_memory_fallback_leaves_out_the_same_statements(tmp_path):
    # the fallback writes through the same sink; the CPANN statement comes
    # first, so the streaming attempts that fail later have seen it too and
    # must not add to the count
    from collections import Counter
    src = tmp_path / "n.ttl"
    src.write_text(f'<http://ex.org/a#X> <{CPANN}hasIntent> "i" .\n' + N3_ONLY, encoding="utf-8")
    dropped: Counter = Counter()

    n, err = hc.hash_one(src, tmp_path / "n.nt", hc.make_sink_class(), dropped=dropped)

    assert (n, err, dropped) == (3, "", {"cpann": 1})
    assert "cpannotationschema" not in (tmp_path / "n.nt").read_text(encoding="utf-8")


def test_the_self_test_reference_leaves_out_the_same_statements(tmp_path):
    d = tmp_path / "corpus" / "github" / "o"
    d.mkdir(parents=True)
    (d / "o.ttl").write_text(CPANN_TTL + "".join(
        f'ex:K{i} a owl:Class ; cp:hasIntent "K{i}" ; rdfs:subClassOf ex:A .\n' for i in range(40)),
        encoding="utf-8")

    assert hc.self_test(tmp_path / "corpus", hc.make_sink_class(), n=1)


# D4: rdflib's Turtle parser accepts statements RDF does not allow -- a literal
# as subject, a blank node or a literal as predicate -- and the sink wrote them:
# github/shangjung1012_group10-semantic-affordance-grounding_inferred-results.nt
# had 183 lines ("2026-05-22"^^xsd:date a xsd:date .) that no N-Triples parser
# reads. They are left out and counted (reason not_rdf). A blank node that
# only a left-out statement uses takes no number.

NOT_RDF_TTL = """\
@prefix ex: <http://ex.org/o#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
ex:A a owl:Class .
"2026-05-22"^^xsd:date a xsd:date .
"2026-05-22"^^xsd:date owl:sameAs "2026-05-22"^^xsd:date .
ex:A _:p ex:B .
ex:A [] ex:B .
ex:A "label" ex:B .
ex:A ex:r [ ex:v ex:B ] .
"""


def test_a_statement_rdf_does_not_allow_is_left_out(tmp_path):
    from collections import Counter

    from rdflib import Graph
    src = tmp_path / "o.ttl"
    src.write_text(NOT_RDF_TTL, encoding="utf-8")
    dropped: Counter = Counter()

    n, err = hc.hash_one(src, tmp_path / "o.nt", hc.make_sink_class(), dropped=dropped)

    assert (n, err, dropped) == (3, "", {"not_rdf": 5})
    nt = (tmp_path / "o.nt").read_bytes()
    assert len(Graph().parse(data=nt.decode("utf-8"), format="nt")) == 3   # N-Triples, every line
    assert labels(nt) == ["b1"]


N3_NOT_RDF = N3_ONLY + ("?x <http://ex.org/a#p> <http://ex.org/a#o> .\n"
                        "{ <http://ex.org/a#a> <http://ex.org/a#b> <http://ex.org/a#c> } "
                        "<http://ex.org/a#p> <http://ex.org/a#o> .\n"
                        "<http://ex.org/a#s> <http://ex.org/a#p> { <http://ex.org/a#a> "
                        "<http://ex.org/a#b> <http://ex.org/a#c> } .\n")


def test_an_n3_variable_or_formula_is_left_out_by_the_fallback(tmp_path):
    # a statement with an N3 variable or formula as a term is not RDF either
    from collections import Counter
    src = tmp_path / "n.ttl"
    src.write_text(N3_NOT_RDF, encoding="utf-8")
    dropped: Counter = Counter()

    n, err = hc.hash_one(src, tmp_path / "n.nt", hc.make_sink_class(), dropped=dropped)

    assert (n, err, dropped) == (3, "", {"not_rdf": 3})


# D4: a literal's datatype IRI is an IRI like any other: hashed unless it is in
# a protected vocabulary (29 datatype IRIs on 2,776 literals of 170 twin files
# stayed readable, http://qudt.org/vocab/unit#Kilogram among them). The
# lexical form is kept as rdflib read it.

DATATYPES_TTL = """\
@prefix ex: <http://ex.org/o#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
ex:A ex:mass "1.50"^^<http://qudt.org/vocab/unit#Kilogram> .
ex:A ex:padded "  1.50 "^^<http://qudt.org/vocab/unit#Kilogram> .
ex:A ex:curie "2.5"^^<xsd:float> .
ex:A ex:when "2021-04-03T14:11:01Z"^^xsd:dateTime .
ex:A ex:small "1.0E-5"^^xsd:float .
ex:A ex:html "<p>x</p>"^^rdf:HTML .
ex:A ex:xml "<a>x</a>"^^rdf:XMLLiteral .
"""


def test_a_datatype_outside_the_protected_vocabularies_is_hashed(tmp_path):
    from build_release import hash_iri
    _src, dst = hash_file(tmp_path, DATATYPES_TTL)

    text = dst.read_text(encoding="utf-8")
    assert f'"1.50"^^<{hash_iri("http://qudt.org/vocab/unit#Kilogram")}>' in text
    # the lexical form byte for byte, its leading and trailing spaces too
    assert f'"  1.50 "^^<{hash_iri("http://qudt.org/vocab/unit#Kilogram")}>' in text
    assert f'"2.5"^^<{hash_iri("xsd:float")}>' in text      # "xsd:float" is an IRI of scheme xsd
    assert "qudt.org" not in text and "<xsd:float>" not in text
    xsd, rdf = "http://www.w3.org/2001/XMLSchema#", "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
    for dt in (xsd + "dateTime", xsd + "float", rdf + "HTML", rdf + "XMLLiteral"):
        assert f"^^<{dt}>" in text, dt


# The statements a file leaves out are listed in dropped_statements.csv in the
# twin's root (file,reason,statements; LF; the twin's file order, then by
# reason), written only when there is one. A resumed walk cannot recount a file
# it skips, so it takes that file's rows from the dropped_statements.csv it
# finds; a file hashed afresh is counted afresh, and the file holds rows for
# the files of the current run's list only. The server builds the twin in
# parts, merges the parts' files and resumes over the whole corpus: the result
# must be the file one process writes.

DROP_TREE = {"github/a/a.ttl": CPANN_TTL,
             "github/a/patterns/p.ttl": NOT_RDF_TTL + f'<http://ex.org/o#A> <{CPANN}hasIntent> "i" .\n',
             "github/Z/Z.ttl": CPANN_TTL,
             "github/B/B.ttl": GOOD,
             "github/c/c.owl": BROKEN_XML}
DROP_ROWS = [{"file": "github/Z/Z.ttl", "reason": "cpann", "statements": "4"},
             {"file": "github/a/a.ttl", "reason": "cpann", "statements": "4"},
             {"file": "github/a/patterns/p.ttl", "reason": "cpann", "statements": "1"},
             {"file": "github/a/patterns/p.ttl", "reason": "not_rdf", "statements": "5"}]


def test_the_walk_lists_the_statements_it_leaves_out(tmp_path, monkeypatch, capsys):
    out = build(tmp_path, monkeypatch, DROP_TREE)

    data = (out / "dropped_statements.csv").read_bytes()
    assert data.startswith(b"file,reason,statements\n") and b"\r\n" not in data
    assert rows(out / "dropped_statements.csv") == DROP_ROWS
    log = capsys.readouterr().out
    assert "github/a/patterns/p.ttl: cpann 1, not_rdf 5" in log         # one line per file
    assert "github/B/B.ttl:" not in log
    assert "14 statements left out (cpann 9, not_rdf 5)" in log          # and the total


def test_without_a_left_out_statement_there_is_no_list(tmp_path, monkeypatch):
    out = build(tmp_path, monkeypatch)

    assert not (out / "dropped_statements.csv").exists()


def test_a_resumed_walk_takes_the_rows_of_the_files_it_skips(tmp_path, monkeypatch):
    out = build(tmp_path, monkeypatch, DROP_TREE)
    first = (out / "dropped_statements.csv").read_bytes()
    (out / "github" / "a" / "a.nt").unlink()                 # hashed afresh: counted afresh

    build(tmp_path, monkeypatch, DROP_TREE)

    assert (out / "dropped_statements.csv").read_bytes() == first


def test_a_resumed_walk_does_not_recount_a_file_it_skips(tmp_path, monkeypatch):
    # the count of a skipped file is the one the list holds; --force recounts
    out = build(tmp_path, monkeypatch, DROP_TREE)
    listed = out / "dropped_statements.csv"
    listed.write_bytes(listed.read_bytes().replace(b"github/Z/Z.ttl,cpann,4", b"github/Z/Z.ttl,cpann,7"))

    build(tmp_path, monkeypatch, DROP_TREE)
    assert rows(listed)[0] == {"file": "github/Z/Z.ttl", "reason": "cpann", "statements": "7"}

    build(tmp_path, monkeypatch, DROP_TREE, extra=["--force"])
    assert rows(listed) == DROP_ROWS


def test_the_list_holds_the_files_of_the_current_run_only(tmp_path, monkeypatch):
    out = build(tmp_path, monkeypatch, DROP_TREE)
    listed = out / "dropped_statements.csv"
    listed.write_text(listed.read_text(encoding="utf-8") + "github/gone/gone.ttl,cpann,3\n",
                      encoding="utf-8", newline="\n")
    ex = tmp_path / "exclusions.csv"
    ex.write_text("path,licence,reason\ngithub/Z/Z.ttl,CC-BY-ND-3.0,no adaptations\n", encoding="utf-8")

    build(tmp_path, monkeypatch, DROP_TREE, extra=["--exclude", str(ex)])

    assert rows(listed) == DROP_ROWS[1:]


def test_a_list_without_rows_is_not_left_behind(tmp_path, monkeypatch):
    # a later run that leaves nothing out removes the list an earlier run wrote
    files = {"github/a/a.ttl": CPANN_TTL, "github/B/B.ttl": GOOD}
    out = build(tmp_path, monkeypatch, files)
    assert (out / "dropped_statements.csv").is_file()
    ex = tmp_path / "exclusions.csv"
    ex.write_text("path,licence,reason\ngithub/a/a.ttl,CC-BY-ND-3.0,no adaptations\n", encoding="utf-8")

    build(tmp_path, monkeypatch, files, extra=["--exclude", str(ex)])

    assert not (out / "dropped_statements.csv").exists()


# ---- an interrupted walk continues where it stopped (the journal) ------------
#
# dropped_statements.csv was written at the end of a walk only. A walk killed
# after k files lost the counts of all k, and the resumed run, which skips
# their .nt files, counted 0 statements left out for them. The rows of each
# file hashed afresh now go to dropped_statements.journal (file,reason,
# statements; LF), flushed before the file's .nt is moved into place; a resumed
# run reads the list and then the journal (the journal's rows for a file
# replace the list's), and the end of a run writes the list and deletes the
# journal.

JOURNAL = "dropped_statements.journal"
REAL_HASH_ONE = hc.hash_one


def interrupt_after(monkeypatch, k: int) -> None:
    """The walk hashes k files, then stops as a killed process does, before
    its (k+1)-th file."""
    calls: list = []

    def cut(*a, **kw):
        calls.append(a[0])
        if len(calls) > k:
            raise KeyboardInterrupt
        return REAL_HASH_ONE(*a, **kw)
    monkeypatch.setattr(hc, "hash_one", cut)


def build_cut(root: Path, monkeypatch, k: int, files: dict = DROP_TREE, extra=None) -> Path:
    interrupt_after(monkeypatch, k)
    with pytest.raises(KeyboardInterrupt):
        build(root, monkeypatch, files, extra)
    monkeypatch.setattr(hc, "hash_one", REAL_HASH_ONE)
    return root / "corpus-hashed"


def test_an_interrupted_walk_resumed_is_the_twin_of_one_walk(tmp_path, monkeypatch):
    # B, Z and a are hashed (Z and a leave statements out), p.ttl is not
    whole = tree(build(tmp_path / "whole", monkeypatch, DROP_TREE))
    out = build_cut(tmp_path / "cut", monkeypatch, 3)

    build(tmp_path / "cut", monkeypatch, DROP_TREE)

    assert tree(out) == whole
    assert rows(out / "dropped_statements.csv") == DROP_ROWS


def test_a_walk_interrupted_twice_is_the_twin_of_one_walk(tmp_path, monkeypatch):
    # B and Z; then, resumed, a; then the rest
    whole = tree(build(tmp_path / "whole", monkeypatch, DROP_TREE))
    build_cut(tmp_path / "cut", monkeypatch, 2)
    out = build_cut(tmp_path / "cut", monkeypatch, 1)

    build(tmp_path / "cut", monkeypatch, DROP_TREE)

    assert tree(out) == whole


def test_the_journal_holds_the_rows_of_the_files_hashed_so_far(tmp_path, monkeypatch):
    # Z is excluded and c.owl fails: neither has rows; B leaves nothing out
    ex = tmp_path / "exclusions.csv"
    ex.write_text("path,licence,reason\ngithub/Z/Z.ttl,CC-BY-ND-3.0,no adaptations\n", encoding="utf-8")
    files = {**DROP_TREE, "github/d/d.ttl": CPANN_TTL}

    out = build_cut(tmp_path, monkeypatch, 4, files, ["--exclude", str(ex)])      # B a p c, not d

    assert (out / JOURNAL).read_bytes() == (b"file,reason,statements\n"
                                            b"github/a/a.ttl,cpann,4\n"
                                            b"github/a/patterns/p.ttl,cpann,1\n"
                                            b"github/a/patterns/p.ttl,not_rdf,5\n")
    assert not (out / "dropped_statements.csv").exists()


def test_a_files_rows_are_on_disk_before_its_nt_is_in_place(tmp_path, monkeypatch):
    # killed after the journal got Z's rows and before Z.nt was moved into
    # place: Z is hashed again and its rows are those of one walk
    whole = tree(build(tmp_path / "whole", monkeypatch, DROP_TREE))
    seen: list = []

    def spy(src, dst, *a, **kw):
        given = kw.pop("before_replace", None)

        def killed():
            given()
            if Path(dst).name == "Z.nt":
                journal = (tmp_path / "cut" / "corpus-hashed" / JOURNAL).read_bytes()
                seen.append((Path(dst).exists(), journal))
                raise KeyboardInterrupt
        if given is not None:
            kw["before_replace"] = killed
        return REAL_HASH_ONE(src, dst, *a, **kw)
    monkeypatch.setattr(hc, "hash_one", spy)
    with pytest.raises(KeyboardInterrupt):
        build(tmp_path / "cut", monkeypatch, DROP_TREE)
    assert seen == [(False, b"file,reason,statements\ngithub/Z/Z.ttl,cpann,4\n")]
    monkeypatch.setattr(hc, "hash_one", REAL_HASH_ONE)

    build(tmp_path / "cut", monkeypatch, DROP_TREE)

    assert tree(tmp_path / "cut" / "corpus-hashed") == whole


def test_hash_one_counts_a_file_before_it_moves_it_into_place(tmp_path):
    # on both paths, streaming and in memory; a file that fails is not counted
    from collections import Counter
    sink = hc.make_sink_class()
    for name, text, want in (("s", CPANN_TTL, {"cpann": 4}),
                             ("f", f'<http://ex.org/a#X> <{CPANN}hasIntent> "i" .\n' + N3_ONLY,
                              {"cpann": 1}),
                             ("b", BROKEN_XML, None)):
        src, dst = tmp_path / f"{name}.ttl", tmp_path / f"{name}.nt"
        src.write_text(text, encoding="utf-8")
        dropped: Counter = Counter()
        seen: list = []

        _n, err = hc.hash_one(src, dst, sink, dropped=dropped,
                              before_replace=lambda: seen.append((dst.exists(), dict(dropped))))

        assert seen == ([] if want is None else [(False, want)]), name
        assert dst.is_file() == (want is not None) == (err == ""), name


def test_a_resumed_walk_takes_a_files_rows_from_the_journal_before_the_list(tmp_path, monkeypatch):
    out = build(tmp_path, monkeypatch, DROP_TREE)
    (out / JOURNAL).write_bytes(b"file,reason,statements\n"
                                b"github/Z/Z.ttl,cpann,7\ngithub/a/a.ttl,not_rdf,2\n")

    build(tmp_path, monkeypatch, DROP_TREE)

    assert rows(out / "dropped_statements.csv") == [
        {"file": "github/Z/Z.ttl", "reason": "cpann", "statements": "7"},
        {"file": "github/a/a.ttl", "reason": "not_rdf", "statements": "2"}] + DROP_ROWS[2:]
    assert not (out / JOURNAL).exists()


def test_the_last_rows_of_a_file_in_the_journal_are_its_rows(tmp_path, monkeypatch):
    # a file hashed again after a kill: its later rows replace the earlier.
    # They begin where a row names the file again with a reason not after
    # the one before (Z, a), or after another file's rows (a again).
    out = build(tmp_path, monkeypatch, DROP_TREE)
    (out / JOURNAL).write_bytes(b"file,reason,statements\n"
                                b"github/Z/Z.ttl,cpann,7\ngithub/Z/Z.ttl,not_rdf,1\n"
                                b"github/Z/Z.ttl,cpann,8\n"
                                b"github/a/a.ttl,cpann,5\ngithub/a/a.ttl,cpann,6\n"
                                b"github/a/patterns/p.ttl,cpann,3\n"
                                b"github/a/a.ttl,not_rdf,2\n")

    build(tmp_path, monkeypatch, DROP_TREE)

    assert rows(out / "dropped_statements.csv") == [
        {"file": "github/Z/Z.ttl", "reason": "cpann", "statements": "8"},
        {"file": "github/a/a.ttl", "reason": "not_rdf", "statements": "2"},
        {"file": "github/a/patterns/p.ttl", "reason": "cpann", "statements": "3"}]


def test_force_ignores_and_deletes_the_journal(tmp_path, monkeypatch):
    out = build(tmp_path, monkeypatch, DROP_TREE)
    (out / JOURNAL).write_bytes(b"file,reason,statements\ngithub/Z/Z.ttl,cpann,7\n")

    build(tmp_path, monkeypatch, DROP_TREE, extra=["--force"])

    assert rows(out / "dropped_statements.csv") == DROP_ROWS
    assert not (out / JOURNAL).exists()


def test_a_killed_force_walk_keeps_the_rows_of_the_files_it_did_not_reach(tmp_path, monkeypatch):
    # B, Z and a are hashed and the walk is killed; --force hashes B again
    # and is killed too: Z.nt and a.nt are still the first walk's, so their
    # rows must still be in the journal when the walk is resumed
    whole = tree(build(tmp_path / "whole", monkeypatch, DROP_TREE))
    build_cut(tmp_path / "cut", monkeypatch, 3)
    out = build_cut(tmp_path / "cut", monkeypatch, 1, extra=["--force"])

    build(tmp_path / "cut", monkeypatch, DROP_TREE)

    assert tree(out) == whole


def test_a_force_walk_appends_its_rows_after_the_line_a_kill_cut(tmp_path, monkeypatch):
    whole = tree(build(tmp_path / "whole", monkeypatch, DROP_TREE))
    out = build_cut(tmp_path / "cut", monkeypatch, 3)
    with (out / JOURNAL).open("ab") as fh:
        fh.write(b"github/a/patterns/p.ttl,cpann,1")
    build_cut(tmp_path / "cut", monkeypatch, 3, extra=["--force"])

    build(tmp_path / "cut", monkeypatch, DROP_TREE)

    assert tree(out) == whole


def test_a_cut_last_line_of_the_journal_is_ignored(tmp_path, monkeypatch):
    # killed while it wrote p.ttl's rows: the cut line is ignored, and the
    # rows the resumed run appends start on a line of their own
    whole = tree(build(tmp_path / "whole", monkeypatch, DROP_TREE))
    out = build_cut(tmp_path / "cut", monkeypatch, 3)
    with (out / JOURNAL).open("ab") as fh:
        fh.write(b"github/a/patterns/p.ttl,cpann,1")
    build_cut(tmp_path / "cut", monkeypatch, 1)               # p.ttl, not c.owl
    assert (out / JOURNAL).read_bytes().endswith(
        b"github/a/a.ttl,cpann,4\ngithub/a/patterns/p.ttl,cpann,1\n"
        b"github/a/patterns/p.ttl,not_rdf,5\n")

    build(tmp_path / "cut", monkeypatch, DROP_TREE)

    assert tree(out) == whole


def test_a_journal_line_that_is_not_a_row_stops_the_walk(tmp_path, monkeypatch):
    # only the last line can be cut by a kill; any other is not the journal's
    out = build(tmp_path, monkeypatch, DROP_TREE)
    (out / JOURNAL).write_bytes(b"file,reason,statements\ngithub/Z/Z.ttl,cpann\n"
                                b"github/a/a.ttl,cpann,4\n")

    with pytest.raises(SystemExit) as err:
        build(tmp_path, monkeypatch, DROP_TREE)

    assert JOURNAL in str(err.value.code) and "--force" in str(err.value.code)


def test_a_walk_killed_while_it_writes_the_list_loses_nothing(tmp_path, monkeypatch):
    # the list is written to a .part file and moved into place: a kill while
    # it is written leaves the earlier list whole, beside the journal
    import csv as csv_module
    whole = tree(build(tmp_path / "whole", monkeypatch, DROP_TREE))
    out = build(tmp_path / "cut", monkeypatch, DROP_TREE)
    (out / "github" / "Z" / "Z.nt").unlink()                  # hashed again below
    real = csv_module.DictWriter.writerows

    def killed(self, rowdicts):
        if self.fieldnames == ["file", "reason", "statements"]:
            self.writerow(next(iter(rowdicts)))
            raise KeyboardInterrupt
        return real(self, rowdicts)
    monkeypatch.setattr(csv_module.DictWriter, "writerows", killed)
    with pytest.raises(KeyboardInterrupt):
        build(tmp_path / "cut", monkeypatch, DROP_TREE)
    monkeypatch.setattr(csv_module.DictWriter, "writerows", real)

    build(tmp_path / "cut", monkeypatch, DROP_TREE)

    assert tree(out) == whole


def test_a_file_journaled_twice_in_a_row_keeps_one_row_per_reason(tmp_path, monkeypatch):
    # killed after the journal got Z's rows and before Z.nt was in place, then
    # resumed and killed after Z.nt was in place: the journal holds Z's rows
    # twice in a row. A row that repeats the file and reason of the row before
    # it begins the file's rows anew; read as one more row of Z, it listed Z
    # twice (review-code-r2, mutation J5)
    whole = tree(build(tmp_path / "whole", monkeypatch, DROP_TREE))

    def spy(src, dst, *a, **kw):
        given = kw.get("before_replace")
        if given is not None and Path(dst).name == "Z.nt":
            def killed():
                given()
                raise KeyboardInterrupt
            kw["before_replace"] = killed
        return REAL_HASH_ONE(src, dst, *a, **kw)
    monkeypatch.setattr(hc, "hash_one", spy)
    with pytest.raises(KeyboardInterrupt):
        build(tmp_path / "cut", monkeypatch, DROP_TREE)
    out = build_cut(tmp_path / "cut", monkeypatch, 1)              # Z again, not a
    assert (out / "github" / "Z" / "Z.nt").is_file()
    assert (out / JOURNAL).read_bytes() == (b"file,reason,statements\n"
                                            b"github/Z/Z.ttl,cpann,4\ngithub/Z/Z.ttl,cpann,4\n")

    build(tmp_path / "cut", monkeypatch, DROP_TREE)

    assert rows(out / "dropped_statements.csv") == DROP_ROWS
    assert tree(out) == whole


def test_a_walk_killed_while_it_writes_its_side_files_keeps_the_journal(tmp_path, monkeypatch):
    # killed after B, Z and a, then resumed and killed while it writes the
    # list: no list holds Z's and a's rows, only the journal. The journal is
    # deleted once the list and README are in place; deleted before the side
    # files were written, it took those rows with it (review-code-r2, J2b)
    import csv as csv_module
    whole = tree(build(tmp_path / "whole", monkeypatch, DROP_TREE))
    out = build_cut(tmp_path / "cut", monkeypatch, 3)
    real = csv_module.DictWriter.writerows

    def killed(self, rowdicts):
        if self.fieldnames == ["file", "reason", "statements"]:
            self.writerow(next(iter(rowdicts)))
            raise KeyboardInterrupt
        return real(self, rowdicts)
    monkeypatch.setattr(csv_module.DictWriter, "writerows", killed)
    with pytest.raises(KeyboardInterrupt):
        build(tmp_path / "cut", monkeypatch, DROP_TREE)
    monkeypatch.setattr(csv_module.DictWriter, "writerows", real)
    assert (out / "format_map.csv").is_file() and not (out / "dropped_statements.csv").exists()
    assert (out / JOURNAL).is_file()

    build(tmp_path / "cut", monkeypatch, DROP_TREE)

    assert tree(out) == whole


def test_a_walk_killed_while_it_writes_the_readme_leaves_none_or_the_earlier_one(tmp_path,
                                                                                  monkeypatch):
    # README.md is written to README.md.part and moved into place, as the side
    # files are: a kill while it is written leaves no README.md, or the
    # earlier one whole, never a cut one where a finished twin's would be
    # (review-code-r2, J18: written in place)
    whole = tree(build(tmp_path / "whole", monkeypatch, DROP_TREE))
    out = tmp_path / "cut" / "corpus-hashed"
    real = Path.write_text

    def killed(self, data, *a, **kw):
        if self.name.startswith("README.md"):
            real(self, data[:len(data) // 2], *a, **kw)            # the kill cuts the write
            raise KeyboardInterrupt
        return real(self, data, *a, **kw)

    def cut_walk() -> None:
        monkeypatch.setattr(Path, "write_text", killed)
        with pytest.raises(KeyboardInterrupt):
            build(tmp_path / "cut", monkeypatch, DROP_TREE)
        monkeypatch.setattr(Path, "write_text", real)

    cut_walk()                                      # the first walk: no README yet
    assert not (out / "README.md").exists()
    build(tmp_path / "cut", monkeypatch, DROP_TREE)
    assert tree(out) == whole

    cut_walk()                                      # a walk over the finished twin
    assert (out / "README.md").read_bytes() == whole["README.md"]
    build(tmp_path / "cut", monkeypatch, DROP_TREE)
    assert tree(out) == whole


def test_a_finished_walk_leaves_no_part_file(tmp_path, monkeypatch):
    # hash_one writes <file>.nt.part and moves it into place; a run killed
    # meanwhile leaves it, and a later run that does not hash the file again
    # (now excluded) removed nothing
    out = build(tmp_path, monkeypatch, DROP_TREE)
    (out / "github" / "a" / "patterns" / "p.nt").replace(out / "github" / "a" / "patterns" / "p.nt.part")
    (out / "dropped_statements.csv.part").write_bytes(b"file,reason,stat")
    ex = tmp_path / "exclusions.csv"
    ex.write_text("path,licence,reason\ngithub/a/patterns/p.ttl,CC-BY-ND-3.0,no adaptations\n",
                  encoding="utf-8")

    build(tmp_path, monkeypatch, DROP_TREE, extra=["--exclude", str(ex)])

    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*.part")) == []
    assert not (out / JOURNAL).exists()


def test_the_self_test_reference_applies_the_same_rules(tmp_path):
    # statements RDF does not allow are left out and datatypes hashed in the
    # in-memory reference too
    d = tmp_path / "corpus" / "github" / "o"
    d.mkdir(parents=True)
    (d / "o.ttl").write_text(NOT_RDF_TTL + "".join(
        f'ex:K{i} a owl:Class ; ex:mass "{i}.50"^^<http://qudt.org/vocab/unit#Kilogram> .\n'
        f'"{i}"^^xsd:integer a xsd:integer .\n' for i in range(40)), encoding="utf-8")

    assert hc.self_test(tmp_path / "corpus", hc.make_sink_class(), n=1)


def test_the_hashed_views_leave_the_same_namespaces_intact(tmp_path):
    # build_release --hash hashes an RDF file of a view with the twin's own
    # function, so an identifier is the same in a hashed view and in the twin
    from rdflib import Graph

    import build_release

    plain = tmp_path / "github-reuse"
    (plain / "ontologies" / "o").mkdir(parents=True)
    (plain / "ontologies" / "o" / "o.ttl").write_text(ANNOTATED, encoding="utf-8")

    build_release.hash_dataset(plain, tmp_path / "github-reuse-hashed")

    g = Graph().parse((tmp_path / "github-reuse-hashed" / "ontologies" / "o" / "o.nt").as_posix(),
                      format="nt")
    assert {DC_TITLE, DCT_DESCRIPTION, SKOS_PREFLABEL} <= {str(p) for p in g.predicates()}
    assert build_release.hash_protected() == hc.protected_prefixes()


# ---- the hashed views (build_release.py --hash) ------------------------------
#
# A view holds tables only, pointing into corpus/; its hashed sibling hashes the
# ontology ids and pattern stems of those tables (id_map.csv is the crosswalk).
# Up to v2.0.0's candidate the hashed tables still pointed into the PLAIN corpus
# (ontology_dir) or into a tree the view no longer holds (pattern_file), an RDF
# file was hashed in memory with random blank-node labels and kept its format,
# and the side files ended lines with CRLF. A hashed view now points into the
# twin, corpus-hashed/, whose names are those of corpus/ with .nt files; an RDF
# file is hashed by hash_corpus.hash_one, so it is the twin's bytes.

def release(root: Path) -> Path:
    """A release root: corpus/ with one ontology and its pattern, one view."""
    import build_release
    c = root / "corpus" / "github" / "o"
    (c / "patterns").mkdir(parents=True)
    (c / "o.ttl").write_text(RELATIVE, encoding="utf-8")
    (c / "patterns" / "p.ttl").write_text(RELATIVE, encoding="utf-8")
    view = root / "views" / "github-reuse"
    pair = {"ontology_id": "o", "ontology_dir": "../../corpus/github/o", "pattern": "p",
            "pattern_file": "../../corpus/github/o/patterns/p.ttl", "n_pattern_entities": 2,
            "n_reused_entities": 2, "coverage_pct": 100.0, "complete_reuse": 1,
            "n_label_entities": 0}
    onto = {"ontology_id": "o", "dataset": "github", "n_pattern_files": 1, "n_triples": 9,
            "n_entities_narrow": 2, "n_entities_wide": 3, "n_own_entities": 1,
            "n_gt_patterns": 1, "n_complete_patterns": 1, "max_reuse_pct": 100.0}
    build_release.write_csv(view / "pairs.csv", [pair], eol="\n")
    build_release.write_csv(view / "ontologies.csv", [onto], eol="\n")
    build_release.write_csv(view / "top_patterns.csv",
                            [{"pattern": "p", "n_ontologies": 1, "n_complete": 1}], eol="\n")
    build_release.write_csv(view / "statistics.csv", [{"dataset": "github-reuse", "n_pairs": 1}],
                            eol="\n")
    return root


def test_a_hashed_view_points_into_the_hashed_corpus(tmp_path):
    import build_release
    root = release(tmp_path)

    build_release.hash_dataset(root / "views" / "github-reuse", root / "views" / "github-reuse-hashed")

    pair, = rows(root / "views" / "github-reuse-hashed" / "pairs.csv")
    assert pair["ontology_id"] == build_release.hash_token("o")
    assert pair["pattern"] == build_release.hash_token("p")
    assert pair["ontology_dir"] == "../../corpus-hashed/github/o"
    assert pair["pattern_file"] == "../../corpus-hashed/github/o/patterns/p.nt"
    text = "".join(f.read_text(encoding="utf-8")
                   for f in (root / "views" / "github-reuse-hashed").glob("*.csv"))
    assert "../../corpus/" not in text


def test_every_path_of_a_hashed_view_is_a_file_of_the_twin(tmp_path, monkeypatch):
    import build_release
    root = release(tmp_path)
    monkeypatch.setattr(sys, "argv", ["hash_corpus.py", "--corpus", str(root / "corpus"),
                                      "--out", str(root / "corpus-hashed")])
    hc.main()
    hashed = root / "views" / "github-reuse-hashed"

    build_release.hash_dataset(root / "views" / "github-reuse", hashed)

    pair, = rows(hashed / "pairs.csv")
    assert (hashed / pair["ontology_dir"]).is_dir()
    assert (hashed / pair["pattern_file"]).is_file()


def test_a_hashed_view_holds_the_plain_views_numbers(tmp_path):
    import build_release
    root = release(tmp_path)
    hashed = root / "views" / "github-reuse-hashed"

    build_release.hash_dataset(root / "views" / "github-reuse", hashed)

    back = {(r["kind"], r["hashed"]): r["original"] for r in rows(hashed / "id_map.csv")}
    for name in ("pairs.csv", "ontologies.csv", "top_patterns.csv"):
        plain, hashed_rows = rows(root / "views" / "github-reuse" / name), rows(hashed / name)
        for p, h in zip(plain, hashed_rows):
            for c, v in p.items():
                if c == "ontology_id":
                    assert back[("ontology", h[c])] == v
                elif c == "pattern":
                    assert back[("pattern", h[c])] == v
                elif c not in ("ontology_dir", "pattern_file"):
                    assert h[c] == v, (name, c)
    assert (hashed / "statistics.csv").read_bytes() == \
        (root / "views" / "github-reuse" / "statistics.csv").read_bytes()


def test_the_hashed_views_files_end_their_lines_with_lf(tmp_path):
    import build_release
    root = release(tmp_path)
    (root / "views" / "github-reuse" / "broken.owl").write_text(BROKEN_XML, encoding="utf-8")
    hashed = root / "views" / "github-reuse-hashed"

    build_release.hash_dataset(root / "views" / "github-reuse", hashed)

    for name in ("pairs.csv", "ontologies.csv", "top_patterns.csv", "id_map.csv",
                 "hash_failures.csv", "README.md"):
        assert b"\r\n" not in (hashed / name).read_bytes(), name
    failure, = rows(hashed / "hash_failures.csv")
    assert failure["file"] == "broken.owl"
    assert str(tmp_path) not in failure["detail"] and tmp_path.as_posix() not in failure["detail"]
    readme = (hashed / "README.md").read_text(encoding="utf-8")
    assert "corpus-hashed" in readme and "hashed deterministically" not in readme


def test_an_rdf_file_of_a_view_is_hashed_into_the_twins_bytes(tmp_path):
    import build_release
    src = tmp_path / "view" / "github" / "o" / "o.ttl"
    src.parent.mkdir(parents=True)
    src.write_text(RELATIVE, encoding="utf-8")
    twin = tmp_path / "twin.nt"
    assert hc.hash_one(src, twin, hc.make_sink_class())[1] == ""

    build_release.hash_dataset(tmp_path / "view", tmp_path / "one")
    build_release.hash_dataset(tmp_path / "view", tmp_path / "two")

    one = (tmp_path / "one" / "github" / "o" / "o.nt").read_bytes()
    assert one == twin.read_bytes() == (tmp_path / "two" / "github" / "o" / "o.nt").read_bytes()
    assert labels(one) == ["b1", "b2"]


# The README of a hashed view describes the twin it points into. Up to the
# decisions of 14 Dec 2026 (D2, D4) it said that CPANN was left intact so that
# stripping removed the same triples (every CPANN statement is now left out),
# that every IRI was replaced without naming datatype IRIs, that the hashed
# form had no ODP shortcut (literal text still names ontologydesignpatterns.org)
# and that the function was MultiSource/hash_iris.py's (not in the repository).

def hashed_view_readme(tmp_path: Path) -> str:
    import build_release
    root = release(tmp_path)
    hashed = root / "views" / "github-reuse-hashed"
    build_release.hash_dataset(root / "views" / "github-reuse", hashed)
    return " ".join((hashed / "README.md").read_text(encoding="utf-8").split())


def test_a_hashed_views_readme_says_every_iri_is_hashed_with_build_release_hash_iri(tmp_path):
    text = hashed_view_readme(tmp_path)

    assert ("every IRI, as subject, predicate or object and as the datatype of a literal, is "
            "replaced by `http://www.mydata.org/` + URL-safe base64 of its SHA-1 "
            "(`build_release.hash_iri`)") in text
    assert "MultiSource/hash_iris.py" not in text
    assert "(SKOS, DC, DCTERMS, CPANN," not in text
    assert ("so that the gate strips a statement whose predicate is in one of them from a "
            "hashed file as from its plain original") in text
    assert "so that stripping removes the same triples" not in text


def test_a_hashed_views_failures_are_in_the_twins_order_on_every_os(tmp_path):
    # the twin's order (rdf_files: the path's components as strings), not the
    # order of sorted paths, which Windows compares without regard to case
    import build_release
    view = tmp_path / "view"
    for rel in ("github/a/a.owl", "github/B/B.owl", "c.owl", "D.owl"):
        f = view.joinpath(*rel.split("/"))
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(BROKEN_XML, encoding="utf-8")

    build_release.hash_dataset(view, tmp_path / "hashed")

    assert [r["file"] for r in rows(tmp_path / "hashed" / "hash_failures.csv")] == [
        "D.owl", "c.owl", "github/B/B.owl", "github/a/a.owl"]


def test_a_hashed_views_readme_says_its_paths_are_not_hashed(tmp_path):
    # pairs.csv holds the hashed pattern next to pattern_file
    # ../../corpus-hashed/github/o/patterns/p.nt: the twin's paths are the
    # corpus's, as the twin's README warns (review-twin finding 9)
    text = hashed_view_readme(tmp_path)

    assert "the same tables, with the ontology ids and pattern stems hashed and" not in text
    assert ("**Paths are not hashed.** `ontology_dir` and `pattern_file` point into "
            "`corpus-hashed/`, whose directory and file names are those of `corpus/`, so they "
            "still carry the ontology ids and pattern stems that `ontology_id` and `pattern` "
            "hash. If an experiment must not see ontology identity, drop these two columns, or "
            "read the files through `corpus-hashed/format_map.csv` and rename them.") in text


def test_a_hashed_views_readme_says_what_the_twin_leaves_out_and_keeps(tmp_path):
    text = hashed_view_readme(tmp_path)

    assert ("every statement that uses an IRI of CPANN, the annotation schema of "
            "ontologydesignpatterns.org") in text
    assert "every statement that RDF does not allow" in text
    assert "Literal text is kept" in text
    assert "that shortcut is unavailable" not in text
    assert ("literal text is kept and can still mention ontologydesignpatterns.org") in text
    assert "`odpqual.entities.strip_annotations` drops every statement with a literal object" in text


# ---- a resumed walk describes the whole twin ---------------------------------
#
# The walk is resumable: a file whose output exists is skipped. The README it
# writes at the end must still count every file's triples, not only those of
# the last run: the v2.0.0 twin, finished by a resumed run, said "0 triples".

def files_line(out: Path) -> str:
    return next(line for line in (out / "README.md").read_text(encoding="utf-8").splitlines()
                if line.startswith("Files:"))


def test_the_readme_names_the_label_rule_and_the_rdflib_version(tmp_path, monkeypatch):
    # blank nodes are numbered per file in order of first appearance, which
    # depends on the order the parser emits the triples in: the README says
    # which rdflib built the twin
    import rdflib

    c, out = corpus(tmp_path), tmp_path / "corpus-hashed"
    run(c, out, monkeypatch)
    readme = " ".join((out / "README.md").read_text(encoding="utf-8").split())
    assert "differ from run to run" not in readme
    assert "order of first appearance" in readme
    assert f"rdflib {rdflib.__version__}" in readme
    assert "file:///odp-reuse/corpus/" in readme


def test_a_resumed_walk_counts_the_triples_of_the_files_it_resumed(tmp_path, monkeypatch):
    c, out = corpus(tmp_path), tmp_path / "corpus-hashed"
    run(c, out, monkeypatch)
    first = files_line(out)
    readme = (out / "README.md").read_bytes()
    assert first == ("Files: 2 of the 3 RDF files of `../corpus` are rewritten here; 1 could not "
                     "be parsed (see `hash_failures.csv`). Statements: 4 are written (lines; a "
                     "statement repeated in a file is written each time), and 0 are left out."), first

    run(c, out, monkeypatch)      # resumes: both outputs exist

    assert files_line(out) == first
    # the whole README: the v2.0.0 twin's is written by a resumed run, and
    # "the plain files hashed here are up to ..." counts the files it skips
    assert (out / "README.md").read_bytes() == readme


# ---- the README states only what holds (verification of 14 Dec 2026) --------
#
# The v2.0.0 twin's README said "Literals are untouched" (rdflib writes a typed
# literal in its canonical form), "Every IRI is replaced" (datatype IRIs were
# not), "Here that shortcut is gone" (99 kept ontologies still showed
# ontologydesignpatterns.org), that the OBO portion holds single files of up
# to 1.1 GiB (noOBO/cco is that file), that format_map.csv lists the twin's
# files (it lists the failed ones too), that it counts triples (it counts
# lines), and named rdflib as the only dependency of its bytes.

ENV = {"python": "3.11.18", "rdflib": "7.6.0", "pyparsing": "3.0.9", "libexpat": "2.9.0",
       "html5rdf": ""}


def readme_of(out: Path) -> str:
    return " ".join((out / "README.md").read_text(encoding="utf-8").split())


def test_the_readme_names_the_vocabularies_it_leaves_readable(tmp_path, monkeypatch):
    out = build(tmp_path, monkeypatch)

    text = readme_of(out)
    assert ("Every IRI, as subject, predicate or object and as the datatype of a literal, "
            "is replaced") in text
    listed = [line.rsplit("`", 2)[1] for line in
              (out / "README.md").read_text(encoding="utf-8").splitlines() if line.startswith("- ")]
    assert listed == [ns for ns in hc.protected_prefixes() if ns != CPANN]
    assert "Literals are untouched" not in text


def test_the_readme_names_the_hash_function_and_no_hashed_view(tmp_path, monkeypatch):
    # v2.0.0's views/ holds CSV tables only: no hashed view shares the hash
    out = build(tmp_path, monkeypatch)

    text = readme_of(out)
    assert ("is replaced by `http://www.mydata.org/` + the SHA-1 of the IRI's UTF-8 bytes in "
            "URL-safe base64 without `=` padding, 27 characters (`build_release.hash_iri`, "
            "`pipeline/build_release.py`), so an entity reused by two ontologies keeps one "
            "identifier. Only the IRIs of these vocabularies are left as they are:") in text
    assert "hashed views" not in text and "interoperate" not in text


def test_the_readmes_account_of_the_hash_is_build_release_hash_iri():
    # a reader recomputes an identifier from the README's words
    import base64
    import hashlib

    from build_release import HASH_PREFIX, hash_iri
    for iri in ("http://ex.org/a#X", "http://例え.jp/ä#Ü", "xsd:float"):
        words = base64.urlsafe_b64encode(hashlib.sha1(iri.encode("utf-8")).digest()).decode("ascii")
        assert HASH_PREFIX + words.rstrip("=") == hash_iri(iri)
        assert len(words.rstrip("=")) == 27 and words.endswith("=")


def test_the_readme_says_how_rdflib_writes_a_literal(tmp_path, monkeypatch):
    # the README's examples are what the twin writes
    out = build(tmp_path, monkeypatch, {"github/d/d.ttl": DATATYPES_TTL})

    text = readme_of(out)
    nt = (out / "github" / "d" / "d.nt").read_text(encoding="utf-8")
    assert "Literal text is not hashed" in text
    for source, written, dt in (("2021-04-03T14:11:01Z", "2021-04-03T14:11:01+00:00", "dateTime"),
                                ("1.0E-5", "1e-05", "float")):
        assert f'`"{source}"^^xsd:{dt}` is written `"{written}"^^xsd:{dt}`' in text
        assert f'"{written}"^^<http://www.w3.org/2001/XMLSchema#{dt}>' in nt


def test_the_readme_calls_rdflibs_form_of_a_literal_its_normalised_form(tmp_path, monkeypatch):
    # XSD's canonical forms of the two examples are "...Z" and "1.0E-5"; what
    # rdflib writes is its own normalised form (review-twin finding 8a)
    out = build(tmp_path, monkeypatch)

    text = readme_of(out)
    assert "its canonical form" not in text and "canonical form of literals" not in text
    assert ("rdflib writes a literal of a datatype it knows in rdflib's normalised form, which "
            "is not XSD's canonical form, so its lexical form here can differ from the "
            "source's") in text
    assert "and the normalised form of literals" in text


def test_the_readme_names_the_command_that_reproduces_it(tmp_path, monkeypatch):
    # with --exclude, else the twin holds the excluded files too; README.md's
    # own bytes depend on the two folder names it quotes (review-twin 8c). The
    # command writes a new folder: run next to an unpacked twin, it resumed
    # that twin, hashed nothing and reproduced nothing (review-code-r2)
    resumed = ("The command resumes an existing `corpus-hashed`: it hashes only the files that "
               "have no `.nt` there (`--force` hashes every file again).")
    out = build(tmp_path, monkeypatch)
    assert ("in a folder that holds `corpus` but no `corpus-hashed`, run `python "
            "pipeline/hash_corpus.py --corpus corpus --out corpus-hashed` (`pipeline/` of the "
            "source repository). " + resumed) in readme_of(out)
    ex = tmp_path / "exclusions.csv"
    ex.write_text(EXCLUDED, encoding="utf-8")

    out = build(tmp_path, monkeypatch, extra=["--exclude", str(ex)])

    text = readme_of(out)
    assert ("hashing the same corpus again gives byte-identical files on any machine: in a "
            "folder that holds `corpus` and a copy of this tree's `licence_exclusions.csv` but no "
            "`corpus-hashed`, run `python pipeline/hash_corpus.py --corpus corpus --out "
            "corpus-hashed --exclude licence_exclusions.csv` (`pipeline/` of the source "
            "repository). " + resumed) in text
    assert ("This README quotes the two folder names, in its title and its links, so its own "
            "bytes depend on them too.") in text


def test_the_files_line_separates_thousands():
    # "9807 of 10203" stood next to "37,516,311 statements" (review-twin 8d)
    excluded = [{"path": f"github/n{i}/n{i}.ttl", "licence": "CC-BY-ND-3.0", "reason": RECORDED}
                for i in range(1_000)]
    text = hc.readme("corpus-hashed", "corpus", n_hashed=9_807, n_files=11_203,
                     n_statements=37_516_311, n_failed=1_396, excluded=excluded,
                     dropped={"cpann": (1_000, 2)}, n_odp=0, largest=1, env=ENV)

    line = next(ln for ln in text.splitlines() if ln.startswith("Files:"))
    assert line == ("Files: 9,807 of the 12,203 RDF files of `../corpus` are rewritten here; 1,396 "
                    "could not be parsed (see `hash_failures.csv`), and 1,000 are left out for "
                    "their licence (see `licence_exclusions.csv`). Statements: 37,516,311 are "
                    "written (lines; a statement repeated in a file is written each time), and "
                    "1,000 are left out (see `dropped_statements.csv`).")


# The expected v2.0.0 twin under D1+D5 (item c, 15 Dec 2026): 10,216 RDF files,
# 15 left out for their licence, 394 that do not parse with libexpat 2.9.0,
# 9,807 hashed; the 11 Dec server twin with D2 and D4 applied, without NHK,
# gives the statements, those left out and the 2,216 files that mention ODP.
V2_TWIN = {"n_hashed": 9_807, "n_files": 10_201, "n_statements": 37_516_311, "n_failed": 394,
           "dropped": {"cpann": (47_949, 3_567), "not_rdf": (183, 1)}, "n_odp": 2_216,
           "largest": 1_179_480_928}


def test_the_files_line_accounts_for_every_rdf_file_of_the_corpus():
    # it read "9,807 of 10,201 rewritten, ..., 48,132 statements left out (...),
    # 394 could not be parsed (...), 15 left out for their licence (...)": the
    # 15 are not among the 10,201, so 9,807 + 394 + 15 gave the corpus's 10,216
    # RDF files, not the 10,201 the line named, and "15 left out" followed a
    # count of statements left out
    text = hc.readme("corpus-hashed", "corpus", **V2_TWIN, excluded=V2_EXCLUDED, env=ENV)

    line = next(ln for ln in text.splitlines() if ln.startswith("Files:"))
    assert line == ("Files: 9,807 of the 10,216 RDF files of `../corpus` are rewritten here; 394 "
                    "could not be parsed (see `hash_failures.csv`), and 15 are left out for their "
                    "licence (see `licence_exclusions.csv`). Statements: 37,516,311 are written "
                    "(lines; a statement repeated in a file is written each time), and 48,132 are "
                    "left out (see `dropped_statements.csv`).")


def test_the_files_line_names_only_what_happened_and_agrees_in_number():
    def line(**kw) -> str:
        args = {"n_hashed": 1, "n_files": 1, "n_statements": 1, "n_failed": 0, "excluded": [],
                "dropped": {}, "n_odp": 0, "largest": 1, **kw}
        text = hc.readme("corpus-hashed", "corpus", **args, env=ENV)
        return next(ln for ln in text.splitlines() if ln.startswith("Files:"))

    assert line() == ("Files: 1 of the 1 RDF file of `../corpus` is rewritten here. Statements: 1 "
                      "is written (lines; a statement repeated in a file is written each time), "
                      "and 0 are left out.")
    assert line(n_hashed=2, n_files=2, n_statements=5, excluded=V2_EXCLUDED[13:14],
                dropped={"not_rdf": (1, 1)}) == (
        "Files: 2 of the 3 RDF files of `../corpus` are rewritten here; 1 is left out for its "
        "licence (see `licence_exclusions.csv`). Statements: 5 are written (lines; a statement "
        "repeated in a file is written each time), and 1 is left out (see "
        "`dropped_statements.csv`).")


def test_the_first_lines_say_how_many_of_the_corpus_files_are_here():
    # "its files as N-Triples" while 409 of v2.0.0's 10,216 RDF files are not
    def intro(**kw) -> str:
        text = hc.readme("corpus-hashed", "corpus", **{**V2_TWIN, **kw}, env=ENV)
        lines = text.split("\n\n")[1].splitlines()
        assert max(len(ln) for ln in lines) <= 79, lines
        return " ".join(" ".join(lines).split())

    assert intro(excluded=V2_EXCLUDED) == (
        "IRI-anonymised twin of [`corpus`](../corpus): 9,807 of its 10,216 RDF files as "
        "N-Triples, with every identifier hashed; the last line says why the other 409 are not "
        "here. Literal text is kept, and two kinds of statement are left out (below).")
    assert intro(n_hashed=3, n_files=4, n_failed=1, excluded=[]) == (
        "IRI-anonymised twin of [`corpus`](../corpus): 3 of its 4 RDF files as N-Triples, with "
        "every identifier hashed; the last line says why the other is not here. Literal text is "
        "kept, and two kinds of statement are left out (below).")
    assert intro(n_hashed=4, n_files=4, n_failed=0, excluded=[]) == (
        "IRI-anonymised twin of [`corpus`](../corpus): its RDF files as N-Triples, with every "
        "identifier hashed. Literal text is kept, and two kinds of statement are left out "
        "(below).")


# ---- files left out for their licence (decision D5, 14 Dec 2026) ------------
#
# A file is left out of the twin when its recorded licence (provenance.csv,
# license_spdx) or its own licence statement (license_in_file) allows no
# adaptations: in v2.0.0 the 13 CC BY-ND 3.0 files, and two files of a CC BY
# 4.0 repository that state CC BY-NC-ND 3.0. licence_exclusions.csv gives each
# file's licence and reason (publish_harvest writes them); the README counts
# the files by reason and then by licence, under the licence's usual name.

RECORDED = "the licence allows no adaptations, and hashing adapts the file"
STATED = "the file's own licence statement allows no adaptations, and hashing adapts the file"
PLEX = "http://rdflicense.appspot.com/rdflicense/cc-by-nc-nd3.0"
V2_EXCLUDED = ([{"path": f"github/openphacts_{i:02d}/openphacts_{i:02d}.ttl",
                 "licence": "CC-BY-ND-3.0", "reason": RECORDED} for i in range(13)]
               + [{"path": f"github/fair-workflows_openpredict_plex_tbox_{v}/x.owl",
                   "licence": PLEX, "reason": STATED} for v in ("0.1.1", "0.1.2")])


def licence_paragraph(excluded: list) -> str:
    text = hc.readme("corpus-hashed", "corpus", n_hashed=1, n_files=1, n_statements=1,
                     n_failed=0, excluded=excluded, dropped={}, n_odp=0, largest=1, env=ENV)
    lines = text.splitlines()
    assert [ln for ln in lines if len(ln) > 90 and not ln.startswith("Files: ")] == []
    para = [ln for ln in text.split("\n\n") if ln.startswith("**Left out for their licence.**")]
    return " ".join(para[0].split()) if para else ""


def test_the_readme_counts_the_files_left_out_by_reason_and_licence():
    # "because their licence allows no adaptations" was false for the two
    # files whose recorded licence is CC BY 4.0 (provenance.csv), and the
    # paragraph above names that column as a file's own licence (item c)
    text = licence_paragraph(V2_EXCLUDED)

    assert text.startswith(
        "**Left out for their licence.** 15 files of `../corpus` are not here, because their "
        "recorded licence or their own licence statement allows no adaptations and hashing "
        "adapts a file: 13 under CC BY-ND 3.0 by their "
        "recorded licence and 2 whose own licence statement is CC BY-NC-ND 3.0. The recorded "
        "licence is the column `license_spdx` of `../provenance.csv`, the own licence statement "
        "its column `license_in_file`. `licence_exclusions.csv` lists each one (path, licence, "
        "reason);"), text


def test_the_readme_names_only_the_reasons_its_rows_give():
    recorded = licence_paragraph(V2_EXCLUDED[:13])
    assert ("13 files of `../corpus` are not here, because their recorded licence allows no "
            "adaptations and hashing adapts a file: 13 under CC BY-ND 3.0 by their recorded "
            "licence. The recorded licence is the column `license_spdx` of "
            "`../provenance.csv`.") in recorded
    assert "statement" not in recorded

    stated = licence_paragraph(V2_EXCLUDED[13:14])
    assert ("1 file of `../corpus` is not here, because its own licence statement allows no "
            "adaptations and hashing adapts a file: 1 whose own licence statement is CC BY-NC-ND "
            "3.0. The own licence statement is the column `license_in_file` of "
            "`../provenance.csv`.") in stated
    assert "recorded" not in stated
    assert licence_paragraph([]) == ""


def test_the_readme_groups_the_files_left_out_by_their_licences_usual_name():
    # an SPDX id, a Creative Commons URL and an rdflicense URL of one licence
    # are counted together; a licence of another form is given as recorded,
    # and a reason of another wording is counted without one
    rows = [{"path": "github/a/a.ttl", "licence": "CC-BY-NC-ND-4.0", "reason": RECORDED},
            {"path": "github/b/b.ttl", "licence": "https://creativecommons.org/licenses/by-nc-nd/4.0/",
             "reason": RECORDED},
            {"path": "github/c/c.ttl", "licence": "CC-BY-ND-3.0", "reason": RECORDED},
            {"path": "github/d/d.ttl", "licence": PLEX, "reason": STATED},
            {"path": "github/e/e.ttl", "licence": "no derivatives  allowed", "reason": "asked"},
            {"path": "github/f/f.ttl", "licence": "CC-BY-ND-3.0", "reason": "asked"}]

    text = licence_paragraph(rows)

    assert ("6 files of `../corpus` are not here, because their licence allows no adaptations "
            "and hashing adapts a file: 2 under CC BY-NC-ND 4.0 by their recorded licence, 1 under "
            "CC BY-ND 3.0 by its recorded licence, 1 whose own licence statement is CC BY-NC-ND "
            "3.0, 1 under CC BY-ND 3.0 and 1 under `no derivatives allowed`.") in text
    assert licence_paragraph(list(reversed(rows))) == text


def test_the_readme_counts_what_is_left_out(tmp_path, monkeypatch):
    out = build(tmp_path, monkeypatch, DROP_TREE)

    text = readme_of(out)
    assert f"`{CPANN}`" in text and "(reason `cpann`)" in text and "(reason `not_rdf`)" in text
    assert ("This tree leaves out 9 statements of the first kind in 3 files and 5 of the "
            "second in 1 file; `dropped_statements.csv` lists them per file and reason.") in text
    line = files_line(out)
    assert line == ("Files: 4 of the 5 RDF files of `../corpus` are rewritten here; 1 could not be "
                    "parsed (see `hash_failures.csv`). Statements: 15 are written (lines; a "
                    "statement repeated in a file is written each time), and 14 are left out (see "
                    "`dropped_statements.csv`)."), line


def test_the_readme_says_when_nothing_is_left_out(tmp_path, monkeypatch):
    out = build(tmp_path, monkeypatch)

    assert "No file of this tree has either kind, so there is no `dropped_statements.csv`." \
        in readme_of(out)


def test_the_readme_says_the_gate_strips_a_hashed_file_as_its_original(tmp_path, monkeypatch):
    # the annotation statements stay in the files; "stripped here" read as if
    # the twin had removed them
    out = build(tmp_path, monkeypatch)

    text = readme_of(out)
    assert "is stripped here as in the plain corpus" not in text
    assert ("they stay readable, so that the gate strips a statement whose predicate is in "
            "one of them from a file here as from its plain original") in text


def test_the_readme_is_wrapped_for_a_reader_of_the_raw_file(tmp_path, monkeypatch):
    # the counts line is one line by design; every other line fits 90 columns
    monkeypatch.setattr(hc, "build_environment", lambda: dict(ENV))
    out = build(tmp_path, monkeypatch, DROP_TREE)

    lines = (out / "README.md").read_text(encoding="utf-8").splitlines()
    assert [ln for ln in lines if len(ln) > 90 and not ln.startswith("Files: ")] == []


ODP_TREE = {
    "github/m/m.ttl": GOOD + ('<http://ex.org/a#X> <http://www.w3.org/2000/01/rdf-schema#comment> '
                              '"from OntologyDesignPatterns.org" .\n'),
    "github/i/i.ttl": GOOD + ('<http://www.ontologydesignpatterns.org/cp/owl/objectrole.owl#Role> '
                              'a <http://www.w3.org/2002/07/owl#Class> .\n'),
    "github/c/c.ttl": CPANN_TTL,
}


def test_the_readme_counts_the_files_whose_literals_mention_odp(tmp_path, monkeypatch):
    # an ODP IRI is hashed and a CPANN statement left out; literal text is
    # kept, so a mention there remains, in any letter case
    out = build(tmp_path, monkeypatch, ODP_TREE)

    text = readme_of(out)
    assert "Here that shortcut is gone" not in text
    assert "in 1 file of this tree it still mentions ontologydesignpatterns.org" in text
    assert "`odpqual.entities.strip_annotations` drops every statement with a literal object" in text
    build(tmp_path, monkeypatch, ODP_TREE)            # resumed: counted from the files it skips
    assert "in 1 file of this tree it still mentions ontologydesignpatterns.org" in readme_of(out)


def test_the_readme_gives_the_largest_plain_file_without_naming_a_portion(tmp_path, monkeypatch):
    # the size of a plain file: the hashed one differs (cco.owl is 1.1 GiB,
    # its .nt 1.7 GiB), so the README says which one it gives
    out = build(tmp_path, monkeypatch)

    largest = (tmp_path / "corpus" / "github" / "o" / "o.ttl").stat().st_size
    largest_nt = (out / "github" / "o" / "o.nt").stat().st_size
    assert largest != largest_nt
    text = readme_of(out)
    assert f"the plain files hashed here are up to {hc.human_size(largest)}" in text
    assert hc.human_size(largest_nt) not in text
    assert "single files here are up to" not in text
    assert "OBO" not in text


def test_scan_nt_finds_a_mention_across_two_of_its_reads(tmp_path):
    # scan_nt reads 1 MiB at a time and carries the end of each read into the
    # next, so a mention cut by the boundary is found, in any letter case
    mention = b"OntologyDesignPatterns.org"
    for cut in range(1, len(mention)):
        nt = tmp_path / f"m{cut}.nt"
        start = (1 << 20) - cut                    # cut bytes in the first read
        nt.write_bytes(b"<a> <b> <c> .\n" + b"y" * (start - 14) + mention + b"\" .\n")
        assert nt.read_bytes().index(mention) == start

        assert hc.scan_nt(nt) == (2, True), cut
    nt.write_bytes(b"<a> <b> <c> .\n" + b"y" * ((1 << 20) - 20) + mention.replace(b".", b"_"))
    assert hc.scan_nt(nt) == (1, False)


def test_sizes_are_written_in_binary_units():
    assert hc.human_size(1_179_480_928) == "1.1 GiB"        # noOBO/cco/cco.owl
    assert hc.human_size(416_268_904) == "397.0 MiB"        # OBO/upheno/upheno.owl
    assert hc.human_size(512) == "512 B"


def test_the_readme_says_format_map_lists_the_failed_files_too(tmp_path, monkeypatch):
    out = build(tmp_path, monkeypatch)

    assert ("those that could not be parsed included: they have no `.nt` here, and "
            "`hash_failures.csv` lists them") in readme_of(out)


def test_the_readme_records_the_environment_and_why_it_matters(tmp_path, monkeypatch):
    monkeypatch.setattr(hc, "build_environment", lambda: dict(ENV))
    out = build(tmp_path, monkeypatch)

    text = readme_of(out)
    assert ("This tree was built with Python 3.11.18, rdflib 7.6.0, pyparsing 3.0.9 and libexpat "
            "2.9.0 (`pyexpat.EXPAT_VERSION`), without html5rdf.") in text
    for why in ("libexpat decides which RDF/XML names are well-formed",
                "with html5rdf installed, rdflib rewrites rdf:HTML literals",
                "before Python 3.11, rdflib parses dates through isodate"):
        assert why in text, why


def test_the_environment_record_is_this_pythons():
    import importlib.metadata
    import importlib.util
    import platform
    import pyexpat

    import pyparsing
    import rdflib

    assert hc.build_environment() == {
        "python": platform.python_version(), "rdflib": rdflib.__version__,
        "pyparsing": pyparsing.__version__, "libexpat": pyexpat.EXPAT_VERSION.removeprefix("expat_"),
        "html5rdf": (importlib.metadata.version("html5rdf")
                     if importlib.util.find_spec("html5rdf") else "")}


# provenance.csv's share-alike and copyleft licences, by family; any other
# licence of the release must be one of the permissive ones here, so that a new
# family (MPL, ODbL, CeCILL, ...) cannot reach the corpus unnamed in the README
COPYLEFT = {"CC-BY-SA": "CC BY-SA", "CC-BY-NC-SA": "CC BY-NC-SA", "GPL": "GPL", "AGPL": "AGPL",
            "LGPL": "LGPL", "EUPL": "EUPL", "EPL": "EPL", "MPL": "MPL", "ODbL": "ODbL",
            "CECILL": "CeCILL", "GFDL": "GFDL", "OSL": "OSL", "CDDL": "CDDL", "CPL": "CPL"}
PERMISSIVE = r"(NONE|NOASSERTION|CC0-1\.0|CC-BY-[0-9.]+|CC-BY-NC-[0-9.]+|CC-BY-ND-[0-9.]+|Apache-.+|MIT|BSD-.+|W3C(-.+)?|ISC|ODC-By-.+)"


def test_the_readmes_copyleft_families_are_those_of_the_release():
    import re
    present = set()
    provenance = Path(__file__).resolve().parents[2] / "release-iri" / "provenance.csv"
    for r in rows(provenance):
        spdx = r["license_spdx"]
        family = next((f for k, f in COPYLEFT.items() if spdx == k or spdx.startswith(k + "-")), None)
        if family:
            present.add(family)
        else:
            assert re.fullmatch(PERMISSIVE, spdx), f"{spdx}: share-alike or copyleft?"

    assert set(hc.COPYLEFT_FAMILIES) == present


# ---- one twin on every machine (gate review C-7 item 4; A2 open questions 2, 3)
#
# hash_one parsed with the file's absolute URI as base, so an IRI written
# relative to its file hashed with the machine's path in it (the v1.4.0 twin
# was built against three bases), and rdflib mints blank-node labels afresh on
# every parse: no two builds were alike. Relative IRIs now resolve against the
# file's fixed base (odpqual.entities.base_iri), blank nodes are numbered per
# file in order of first appearance, and the side files end lines with LF.

RELATIVE = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
<> a owl:Ontology .
<#A> a owl:Class ;
    rdfs:subClassOf [ a owl:Restriction ; owl:onProperty <#p> ; owl:someValuesFrom <#B> ] .
<#B> a owl:Class ;
    rdfs:subClassOf [ a owl:Restriction ; owl:onProperty <#p> ; owl:allValuesFrom <#A> ] .
"""
TREE = {"github/o/o.ttl": RELATIVE, "github/o/patterns/p.ttl": RELATIVE,
        "github/b/b.owl": BROKEN_XML}


def build(root: Path, monkeypatch, files: dict | None = None, extra: list | None = None) -> Path:
    c = root / "corpus"
    for rel, text in (files or TREE).items():
        f = c.joinpath(*rel.split("/"))
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text, encoding="utf-8")
    out = root / "corpus-hashed"
    monkeypatch.setattr(sys, "argv", ["hash_corpus.py", "--corpus", str(c), "--out", str(out)]
                        + (extra or []))
    hc.main()
    return out


def tree(out: Path) -> dict:
    return {p.relative_to(out).as_posix(): p.read_bytes()
            for p in sorted(out.rglob("*")) if p.is_file()}


def labels(nt: bytes) -> list:
    """Blank-node labels in order of first appearance."""
    import re
    seen: dict = {}
    for m in re.finditer(rb"_:([A-Za-z0-9]+)", nt):
        seen.setdefault(m.group(1).decode(), None)
    return list(seen)


def test_the_twin_is_the_same_bytes_from_any_root(tmp_path, monkeypatch):
    one = build(tmp_path / "one", monkeypatch)
    two = build(tmp_path / "two" / "a deeper folder", monkeypatch)

    assert tree(one) == tree(two)
    for name, data in tree(one).items():
        for machine in (str(tmp_path), tmp_path.as_posix(), tmp_path.as_uri()):
            assert machine.encode() not in data, (name, machine)


# A parser message is cut to 300 characters. The cut was made before the
# machine's path in the message was replaced, so it fell at another place under
# every root: two builds of one corpus gave other hash_failures.csv bytes, and
# under a deep root (the ~100-character ids repeat in the path) the cut went
# through the path and left part of it. The message here quotes a 300-character
# namespace, so it is over the cap under any root.
REPEATED_NODES = ('<?xml version="1.0"?>\n'
                  '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"\n'
                  '         xmlns:owl="http://www.w3.org/2002/07/owl#"\n'
                  '         xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"\n'
                  '         xmlns:x="http://example.org/' + "c" * 300 + '#">\n'
                  '  <owl:Class rdf:about="http://example.org/A">\n'
                  '    <rdfs:subClassOf>\n'
                  '      <owl:Class rdf:about="http://example.org/B"/>\n'
                  '      <x:C rdf:about="http://example.org/C"/>\n'
                  '    </rdfs:subClassOf>\n'
                  '  </owl:Class>\n'
                  '</rdf:RDF>\n')


def test_a_long_parser_message_is_the_same_from_any_root(tmp_path, monkeypatch):
    files = {"github/b/b.owl": REPEATED_NODES}
    one = build(tmp_path / "one", monkeypatch, files)
    two = build(tmp_path / "two" / "a deeper folder", monkeypatch, files)

    detail = rows(one / "hash_failures.csv")[0]["detail"]
    assert detail == rows(two / "hash_failures.csv")[0]["detail"]
    assert detail.startswith("ParserError: github/b/b.owl:")
    assert len(detail) == len("ParserError: ") + 300      # the cap still holds


def test_a_long_parser_message_of_a_view_is_the_same_from_any_root(tmp_path):
    import build_release
    details = []
    for root in (tmp_path / "one", tmp_path / "two" / "a deeper folder"):
        src = root / "view" / "github" / "b" / "b.owl"
        src.parent.mkdir(parents=True)
        src.write_text(REPEATED_NODES, encoding="utf-8")
        build_release.hash_dataset(root / "view", root / "hashed")
        details.append(rows(root / "hashed" / "hash_failures.csv")[0]["detail"])

    assert details[0] == details[1]
    assert details[0].startswith("ParserError: github/b/b.owl:")
    assert len(details[0]) == len("ParserError: ") + 300


def test_hashing_a_file_twice_gives_the_same_bytes(tmp_path):
    src = tmp_path / "corpus" / "github" / "o" / "o.ttl"
    src.parent.mkdir(parents=True)
    src.write_text(RELATIVE, encoding="utf-8")
    sink = hc.make_sink_class()

    a, b = tmp_path / "a.nt", tmp_path / "b.nt"
    assert hc.hash_one(src, a, sink)[1] == hc.hash_one(src, b, sink)[1] == ""

    assert a.read_bytes() == b.read_bytes()


def test_relative_iris_are_hashed_under_the_fixed_base(tmp_path, monkeypatch):
    from build_release import hash_iri

    out = build(tmp_path, monkeypatch)

    main = (out / "github" / "o" / "o.nt").read_text(encoding="utf-8")
    pattern = (out / "github" / "o" / "patterns" / "p.nt").read_text(encoding="utf-8")
    assert f"<{hash_iri('file:///odp-reuse/corpus/github/o/o.ttl#A')}>" in main
    assert f"<{hash_iri('file:///odp-reuse/corpus/github/o/o.ttl')}>" in main
    assert f"<{hash_iri('file:///odp-reuse/corpus/github/o/patterns/p.ttl#A')}>" in pattern


def test_blank_nodes_are_numbered_in_order_of_first_appearance(tmp_path, monkeypatch):
    out = build(tmp_path, monkeypatch)

    assert labels((out / "github" / "o" / "o.nt").read_bytes()) == ["b1", "b2"]


def test_the_in_memory_fallback_numbers_blank_nodes_too(tmp_path):
    # a file only N3 can read is hashed from an in-memory graph (see above)
    src = tmp_path / "corpus" / "github" / "n" / "n.ttl"
    src.parent.mkdir(parents=True)
    src.write_text(N3_ONLY + "<http://ex.org/a#X> <http://ex.org/a#r> [ <http://ex.org/a#v> 1 ] , "
                   "[ <http://ex.org/a#v> 2 ] .\n", encoding="utf-8")
    sink = hc.make_sink_class()

    a, b = tmp_path / "a.nt", tmp_path / "b.nt"
    assert hc.hash_one(src, a, sink)[1] == hc.hash_one(src, b, sink)[1] == ""

    assert a.read_bytes() == b.read_bytes()
    assert labels(a.read_bytes()) == ["b1", "b2"]


# ---- the environment (decision D1 and the cross-platform check, 14 Dec 2026) -
#
# The twin's bytes depend on more than rdflib: with html5rdf importable,
# rdflib rewrites rdf:HTML literals (7 files of v2.0.0 differ), and before
# Python 3.11 it parses dates with isodate (1 file differs). main() refuses to
# run there. libexpat decides which RDF/XML names are well-formed (the NHK
# file): the server scripts and CI pin it, and the README records it.

def test_the_environment_check_names_html5rdf_and_an_old_python():
    problems = REAL_ENVIRONMENT_PROBLEMS(version_info=(3, 10, 12), html5rdf_found=True,
                                         expat_version="expat_2.9.0")

    assert len(problems) == 2
    assert "html5rdf" in problems[0] and "3.10.12" in problems[1] and "3.11" in problems[1]
    assert REAL_ENVIRONMENT_PROBLEMS(version_info=(3, 11, 0), html5rdf_found=False,
                                     expat_version="expat_2.9.0") == []


def test_the_environment_check_refuses_libexpat_2_11_and_a_version_it_cannot_read():
    # decision D1: from 2.11.0 on, libexpat reads RDF/XML names that earlier
    # versions reject, so the twin got a file the gate records as G1 (NHK)
    ok = {"version_info": (3, 11, 18), "html5rdf_found": False}
    for fine in ("expat_2.9.0", "expat_2.10.9", "expat_2.4.7"):
        assert REAL_ENVIRONMENT_PROBLEMS(**ok, expat_version=fine) == [], fine
    for late in ("expat_2.11.0", "expat_2.11.1", "expat_3.0.0"):
        (problem,) = REAL_ENVIRONMENT_PROBLEMS(**ok, expat_version=late)
        assert f"libexpat {late.removeprefix('expat_')} is 2.11.0 or later" in problem, problem
        assert "D1" in problem
    for odd in ("expat_2.9", "expat_", "expat_2.x.0", "expat_2.9.0.1", ""):
        (problem,) = REAL_ENVIRONMENT_PROBLEMS(**ok, expat_version=odd)
        assert f"libexpat version {odd!r} does not give three numbers" in problem, problem
    (*_, last) = REAL_ENVIRONMENT_PROBLEMS(version_info=(3, 10, 12), html5rdf_found=True,
                                           expat_version="expat_2.11.0")
    assert "libexpat 2.11.0" in last


def test_the_libexpat_limit_is_the_one_the_publication_checks():
    import publish_harvest

    assert hc.EXPAT_LIMIT == publish_harvest.EXPAT_LIMIT == (2, 11, 0)


def test_the_exclusion_reasons_are_the_ones_the_publication_writes():
    # the README counts the rows of licence_exclusions.csv by these reasons
    # (licence_left_out), and publish_harvest's exclusions command writes them
    # (decision D5): a row of another wording would be counted without its reason
    import publish_harvest

    assert (hc.EXCLUDED_BY_LICENCE, hc.EXCLUDED_BY_STATEMENT) == (
        publish_harvest.NO_ADAPTATIONS, publish_harvest.NO_ADAPTATIONS_IN_FILE)


def test_the_environment_check_looks_at_this_python_by_default():
    import importlib.util
    import pyexpat
    import re
    m = re.fullmatch(r"expat_(\d+)\.(\d+)\.(\d+)", pyexpat.EXPAT_VERSION)
    expected = ((importlib.util.find_spec("html5rdf") is not None) + (sys.version_info < (3, 11))
                + (m is None or tuple(map(int, m.groups())) >= (2, 11, 0)))

    assert len(REAL_ENVIRONMENT_PROBLEMS()) == expected


def test_main_refuses_to_run_in_another_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(hc, "environment_problems", lambda: ["html5rdf can be imported: ..."])

    with pytest.raises(SystemExit) as err:
        build(tmp_path, monkeypatch)

    assert err.value.code not in (0, None) and "html5rdf can be imported" in str(err.value.code)
    assert not (tmp_path / "corpus-hashed").exists()


def test_a_repeated_statement_is_written_each_time_on_both_paths(tmp_path):
    # the README counts lines and says so; the in-memory fallback wrote a
    # statement the file repeats once, the streaming path each time
    sink = hc.make_sink_class()
    streamed, fallback = tmp_path / "s.ttl", tmp_path / "f.ttl"
    streamed.write_text(GOOD + "<http://ex.org/a#X> a owl:Class .\n", encoding="utf-8")
    fallback.write_text(N3_ONLY + "<http://ex.org/a#X> = <http://ex.org/b#Y> .\n", encoding="utf-8")

    assert hc.hash_one(streamed, tmp_path / "s.nt", sink) == (3, "")
    assert hc.hash_one(fallback, tmp_path / "f.nt", sink) == (4, "")
    assert (tmp_path / "f.nt").read_text(encoding="utf-8").count("\n") == 4


def test_the_walk_leaves_no_folder_without_a_file(tmp_path, monkeypatch):
    # hash_one makes a file's folder before it parses the file, so a file that
    # failed left an empty folder (33 in v2.0.0's twin zip)
    files = {"github/a/a.ttl": GOOD, "github/b/b.owl": BROKEN_XML,
             "github/c/c.ttl": GOOD, "github/c/patterns/p.owl": BROKEN_XML}

    out = build(tmp_path, monkeypatch, files)

    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_dir()) == [
        "github", "github/a", "github/c"]


def test_pruning_keeps_the_root_and_every_folder_with_a_file(tmp_path):
    root = tmp_path / "twin"
    (root / "x" / "y" / "z").mkdir(parents=True)
    (root / "k" / "patterns").mkdir(parents=True)
    (root / "k" / "k.nt").write_text("", encoding="utf-8")

    hc.prune_empty_dirs(root)

    assert sorted(p.relative_to(root).as_posix() for p in root.rglob("*")) == ["k", "k/k.nt"]
    (root / "k" / "k.nt").unlink()
    hc.prune_empty_dirs(root)
    assert root.is_dir() and not any(root.iterdir())        # never the root itself


def test_the_self_test_writes_nothing_next_to_the_corpus_files(tmp_path, monkeypatch):
    # its output went to <stem>.selftest.nt beside the source: an interrupted
    # self-test left a file that a later walk would hash as a corpus file
    d = tmp_path / "corpus" / "github" / "t"
    d.mkdir(parents=True)
    (d / "t.ttl").write_text(GOOD + "".join(
        f"<http://ex.org/a#K{i}> a owl:Class .\n" for i in range(60)), encoding="utf-8")
    written: list = []
    real = hc.hash_one

    def spy(src, dst, *a, **k):
        written.append(Path(dst))
        return real(src, dst, *a, **k)
    monkeypatch.setattr(hc, "hash_one", spy)

    assert hc.self_test(tmp_path / "corpus", hc.make_sink_class(), n=1)

    assert written and not any(tmp_path / "corpus" in p.parents for p in written)
    assert [p.name for p in d.iterdir()] == ["t.ttl"]


def test_the_self_test_draws_the_same_sample_on_every_os(tmp_path, monkeypatch):
    # its candidates come in the twin's order (rdf_files), not in the order of
    # sorted paths, which Windows compares without regard to case: of four
    # files it compares every second one, B and a, on every OS
    body = GOOD + "".join(f"<http://ex.org/a#K{i}> a owl:Class .\n" for i in range(60))
    for name in ("a", "B", "C", "d"):
        (tmp_path / "corpus" / "github" / name).mkdir(parents=True)
        (tmp_path / "corpus" / "github" / name / f"{name}.ttl").write_text(body, encoding="utf-8")
    compared: list = []
    real = hc.hash_one

    def spy(src, dst, *a, **k):
        compared.append(Path(src).relative_to(tmp_path / "corpus").as_posix())
        return real(src, dst, *a, **k)
    monkeypatch.setattr(hc, "hash_one", spy)

    assert hc.self_test(tmp_path / "corpus", hc.make_sink_class(), n=2)

    assert compared == ["github/B/B.ttl", "github/a/a.ttl"]


def test_the_side_files_end_their_lines_with_lf(tmp_path, monkeypatch):
    out = build(tmp_path, monkeypatch)

    for name in ("format_map.csv", "hash_failures.csv", "README.md"):
        data = (out / name).read_bytes()
        assert b"\n" in data and b"\r\n" not in data, name


def test_the_side_rows_are_in_the_same_order_on_every_os(tmp_path, monkeypatch):
    # Windows sorts paths without regard to case, POSIX by code point. The rows
    # of format_map.csv and hash_failures.csv follow the path's components as
    # strings (POSIX order), so a twin built on either has the same side files.
    files = {"github/B/B.ttl": GOOD, "github/a/a.ttl": GOOD,
             "github/E/E.owl": BROKEN_XML, "github/c/c.owl": BROKEN_XML}

    out = build(tmp_path, monkeypatch, files=files)

    assert [r["file_plain"] for r in rows(out / "format_map.csv")] == [
        "github/B/B.ttl", "github/E/E.owl", "github/a/a.ttl", "github/c/c.owl"]
    assert [r["file"] for r in rows(out / "hash_failures.csv")] == [
        "github/E/E.owl", "github/c/c.owl"]


# ---- files a licence keeps out of the twin --------------------------------------
#
# Hashing adapts a file. A licence that allows no adaptations (CC BY-ND 3.0:
# 13 openphacts VoID files of v2.0.0) keeps the file out of the twin; the
# plain corpus holds it unchanged. hash_corpus.py is given the list, leaves
# those files out, and writes licence_exclusions.csv, so that a validator can
# tell a deliberate exclusion from a lost file.

EXCLUDED = ("path,licence,reason\n"
            "github/o/o.ttl,CC-BY-ND-3.0,the licence allows no adaptations and hashing adapts the file\n")


def test_a_licence_exclusion_is_listed_and_not_hashed(tmp_path, monkeypatch):
    ex = tmp_path / "exclusions.csv"
    ex.write_text(EXCLUDED, encoding="utf-8")

    out = build(tmp_path, monkeypatch, extra=["--exclude", str(ex)])

    assert not (out / "github" / "o" / "o.nt").exists()
    assert (out / "github" / "o" / "patterns" / "p.nt").is_file()      # its pattern file stays
    assert rows(out / "licence_exclusions.csv") == [{
        "path": "github/o/o.ttl", "licence": "CC-BY-ND-3.0",
        "reason": "the licence allows no adaptations and hashing adapts the file"}]
    assert b"\r\n" not in (out / "licence_exclusions.csv").read_bytes()
    assert "github/o/o.ttl" not in {r["file_plain"] for r in rows(out / "format_map.csv")}
    assert "github/o/o.ttl" not in {r["file"] for r in rows(out / "hash_failures.csv")}
    readme = " ".join((out / "README.md").read_text(encoding="utf-8").split())
    assert "licence_exclusions.csv" in readme and "1 under CC BY-ND 3.0" in readme
    assert "share-alike" in readme and "GPL" in readme


def test_the_readme_states_the_adaptations_without_exclusions_too(tmp_path, monkeypatch):
    out = build(tmp_path, monkeypatch)

    readme = " ".join((out / "README.md").read_text(encoding="utf-8").split())
    assert "share-alike" in readme and "GPL" in readme
    assert not (out / "licence_exclusions.csv").exists()


def test_the_readme_names_every_share_alike_and_gpl_family_licence_of_the_corpus(tmp_path, monkeypatch):
    # provenance.csv of v2.0.0: CC-BY-SA-3.0/4.0, CC-BY-NC-SA-2.0/3.0/4.0,
    # GPL-2.0/3.0, AGPL-3.0, LGPL-3.0, EUPL-1.2 and EPL-2.0 (2 hashed files
    # each, missing from the v2.0.0 candidate's README)
    out = build(tmp_path, monkeypatch)

    readme = " ".join((out / "README.md").read_text(encoding="utf-8").split())
    assert ("in this release CC BY-SA, CC BY-NC-SA, GPL, AGPL, LGPL, EUPL and EPL -- are "
            "adaptations under those same licences") in readme


def test_an_exclusion_that_names_no_corpus_file_stops_the_walk(tmp_path, monkeypatch):
    import pytest

    ex = tmp_path / "exclusions.csv"
    ex.write_text(EXCLUDED.replace("github/o/o.ttl", "github/o/nope.ttl"), encoding="utf-8")

    with pytest.raises(SystemExit) as err:
        build(tmp_path, monkeypatch, extra=["--exclude", str(ex)])
    assert "github/o/nope.ttl" in str(err.value)
    assert not (tmp_path / "corpus-hashed" / "format_map.csv").exists()


def test_a_resumed_walk_removes_the_output_of_a_file_it_now_excludes(tmp_path, monkeypatch):
    out = build(tmp_path, monkeypatch)
    assert (out / "github" / "o" / "o.nt").is_file()
    ex = tmp_path / "exclusions.csv"
    ex.write_text(EXCLUDED, encoding="utf-8")

    build(tmp_path, monkeypatch, extra=["--exclude", str(ex)])

    assert not (out / "github" / "o" / "o.nt").exists()
