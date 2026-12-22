"""MANIFEST paths and messages name files relative to the corpus root.

Up to v1.4.0 the ``path`` column held the absolute directory the gate ran on
(``C:\\Users\\...\\MultiSource_server\\github_dataset\\<id>`` for 1,973 rows and
``../harvest/github_dataset/<id>`` for 1,806), and ``error_detail`` and
``pattern_errors`` quoted rdflib's message with the file's absolute URI
(``file:///C:/Users/...``, ``file:///home/runner/work/...``): a private path in a
published table, and three columns verify_reproduction.py could not compare.
From v2.0.0 every writer names a file ``<dataset>/<ontology_id>/<file>``.
"""
import csv
import sys
from pathlib import Path

import pytest
from rdflib import Graph
from rdflib.exceptions import ParserError

import build_manifest
import merge_harvest
from odpqual.entities import (CORPUS_BASE, LIBRARY_BASE, base_iri, collect_entities,
                              corpus_name, declared_ontology_iris, parse_graph,
                              relative_location)
from odpqual.gate import analyse_ontology

GOOD = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
<http://ex.org/o> a owl:Ontology .
<http://ex.org/o#A> a owl:Class .
"""
BAD_TTL = ("@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
           "<http://ex.org/o#A> a owl:Class\n<http://ex.org/o#B> a owl:Class .\n")  # no "."
BAD_XML = '<?xml version="1.0"?>\n<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n<x\n'
RELATIVE_IRI = '''<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
    xmlns:owl="http://www.w3.org/2002/07/owl#">
  <owl:Ontology rdf:about=""/>
  <owl:Class rdf:about="http://ex.org/o#A"/>
</rdf:RDF>
'''


def onto(root: Path, oid: str, main: str, text: str, patterns: dict | None = None) -> Path:
    d = root / "github_dataset" / oid
    d.mkdir(parents=True)
    (d / main).write_text(text, encoding="utf-8")
    for name, body in (patterns or {}).items():
        (d / "patterns").mkdir(exist_ok=True)
        (d / "patterns" / name).write_text(body, encoding="utf-8")
    return d


def no_machine_path(text: str, root: Path) -> bool:
    absolute = root.resolve()
    return all(s not in text for s in (str(absolute), absolute.as_posix(), absolute.as_uri(),
                                       "file:"))


def machine_free(text: str, root: Path) -> bool:
    """No spelling of ``root``'s absolute location (a fixed-base file: IRI is fine)."""
    absolute = root.resolve()
    return all(s not in text for s in (str(absolute), absolute.as_posix(), absolute.as_uri()))


def test_the_path_is_dataset_id_and_file(tmp_path):
    rec = analyse_ontology(onto(tmp_path, "a_b_o", "o.ttl", GOOD), "github")

    assert rec.path == "github/a_b_o/o.ttl"


def test_a_folder_without_an_ontology_file_is_named_by_dataset_and_id(tmp_path):
    d = tmp_path / "github_dataset" / "a_b_empty"
    d.mkdir(parents=True)

    rec = analyse_ontology(d, "github")

    assert (rec.path, rec.drop_reason) == ("github/a_b_empty", "G1_parse:NoOntologyFile")


def test_a_parse_error_names_the_file_relative_to_the_corpus(tmp_path):
    # the XML parser quotes the file's URI
    rec = analyse_ontology(onto(tmp_path, "a_b_o", "o.owl", BAD_XML), "github")

    assert rec.drop_reason == "G1_parse:SAXParseException"
    assert "github/a_b_o/o.owl:" in rec.error_detail
    assert no_machine_path(rec.error_detail, tmp_path)


def test_a_turtle_parse_error_keeps_its_message(tmp_path):
    # rdflib's Turtle parser names no file ("at line 3 of <>"); nothing to replace
    rec = analyse_ontology(onto(tmp_path, "a_b_o", "o.ttl", BAD_TTL), "github")

    assert rec.drop_reason == "G1_parse:BadSyntax"
    assert rec.error_detail.startswith("BadSyntax: at line 3 of <>")
    assert no_machine_path(rec.error_detail, tmp_path)


def test_a_pattern_parse_error_names_the_pattern_file_relative_to_the_corpus(tmp_path):
    rec = analyse_ontology(onto(tmp_path, "a_b_o", "o.ttl", GOOD, {"bad.owl": BAD_XML}), "github")

    assert len(rec.pattern_errors) == 1
    assert rec.pattern_errors[0].startswith("bad.owl: ")
    assert "github/a_b_o/patterns/bad.owl" in rec.pattern_errors[0]
    assert no_machine_path(rec.pattern_errors[0], tmp_path)


def test_a_relative_ontology_iri_is_not_resolved_to_a_machine_path(tmp_path):
    # rdf:about="" names the file itself: the fixed base of its place in the
    # corpus (below), never the folder the gate ran in
    rec = analyse_ontology(onto(tmp_path, "a_b_o", "o.owl", RELATIVE_IRI), "github")

    assert rec.declared_iris == "file:///odp-reuse/corpus/github/a_b_o/o.owl"
    assert machine_free(rec.declared_iris, tmp_path)


def test_parse_graph_names_a_file_by_the_name_given(tmp_path):
    # rdflib percent-encodes the URI it quotes: spaces and non-ASCII letters
    d = tmp_path / "a dir with spaces" / "ünï"
    d.mkdir(parents=True)
    (d / "x y.owl").write_text(BAD_XML, encoding="utf-8")

    g, err = parse_graph(d / "x y.owl", name="github/x/x y.owl")

    assert g is None
    assert err.startswith("SAXParseException: github/x/x y.owl:3:0:")
    assert no_machine_path(err, tmp_path)
    assert "%20" not in err and "%C3" not in err.upper()


def test_parse_graph_names_a_file_by_its_file_name_by_default(tmp_path):
    (tmp_path / "x.owl").write_text(BAD_XML, encoding="utf-8")

    g, err = parse_graph(tmp_path / "x.owl")

    assert g is None
    assert err.startswith("SAXParseException: x.owl:3:0:")
    assert no_machine_path(err, tmp_path)


def run_build_manifest(tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["build_manifest.py", "--data-root", str(tmp_path),
                                      "--out", str(out), "--datasets", "github"])
    build_manifest.main()
    with (out / "MANIFEST.csv").open(encoding="utf-8", newline="") as fh:
        return {r["ontology_id"]: r for r in csv.DictReader(fh)}


def test_the_manifest_holds_relative_paths_only(tmp_path, monkeypatch):
    onto(tmp_path, "a_b_good", "a_b_good.ttl", GOOD)
    onto(tmp_path, "a_b_bad", "a_b_bad.owl", BAD_XML)

    rows = run_build_manifest(tmp_path, monkeypatch)

    assert rows["a_b_good"]["path"] == "github/a_b_good/a_b_good.ttl"
    assert rows["a_b_bad"]["path"] == "github/a_b_bad/a_b_bad.owl"
    text = (tmp_path / "out" / "MANIFEST.csv").read_text(encoding="utf-8")
    assert no_machine_path(text, tmp_path)


def test_a_row_whose_analysis_raised_has_a_relative_path(tmp_path, monkeypatch):
    onto(tmp_path, "a_b_boom", "a_b_boom.ttl", GOOD)

    def boom(*_a, **_k):
        raise RuntimeError("analysis failed")
    monkeypatch.setattr(build_manifest, "analyse_ontology", boom)

    rows = run_build_manifest(tmp_path, monkeypatch)

    assert rows["a_b_boom"]["path"] == "github/a_b_boom"
    assert rows["a_b_boom"]["drop_reason"] == "G1_parse:RuntimeError"


# ---- a fixed base for relative IRIs (gate review C-7 item 4) -----------------
#
# rdflib resolves an IRI written relative to its file ("#x", "x", "../x",
# rdf:about="") against the file's location. Up to the v2.0.0 candidate that
# was the absolute path of the machine that parsed it, so one file gave other
# IRIs on every machine and in every folder: v1.4.0's UC1 ground truth carried
# file:///C:/tmp/v140/corpus/... IRIs, and its hashed twin was built against
# three bases. Every file is now parsed against a base built from its place in
# the corpus alone: file:///odp-reuse/corpus/<dataset>/<id>/[patterns/]<file>.

RELATIVE_TTL = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
<> a owl:Ontology .
<#A> a owl:Class .
<B> a owl:Class ; rdfs:subClassOf <#A> .
<../shared#C> a owl:Class .
<http://ex.org/o#D> a owl:Class ;
    rdfs:subClassOf [ a owl:Restriction ; owl:onProperty <#p> ; owl:someValuesFrom <#A> ] .
"""
HERE_BASE = "file:///odp-reuse/corpus/github/a_b_o/"


def corpus_file(root: Path, rel: str, text: str) -> Path:
    f = root.joinpath(*rel.split("/"))
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text, encoding="utf-8")
    return f


def test_relative_iris_resolve_against_the_files_place_in_the_corpus(tmp_path):
    f = corpus_file(tmp_path / "corpus", "github/a_b_o/o.ttl", RELATIVE_TTL)

    g, err = parse_graph(f)

    assert err == ""
    assert set(collect_entities(g)) == {
        HERE_BASE + "o.ttl#A", HERE_BASE + "B", HERE_BASE + "o.ttl#p",
        "file:///odp-reuse/corpus/github/shared#C", "http://ex.org/o#D"}
    assert declared_ontology_iris(g) == [HERE_BASE + "o.ttl"]


def test_the_same_file_under_two_roots_gives_the_same_entities(tmp_path):
    one = corpus_file(tmp_path / "one" / "corpus", "github/a_b_o/o.ttl", RELATIVE_TTL)
    two = corpus_file(tmp_path / "two" / "a deeper folder" / "release-iri" / "corpus",
                      "github/a_b_o/o.ttl", RELATIVE_TTL)

    e1, e2 = (collect_entities(parse_graph(f)[0]) for f in (one, two))

    assert e1 == e2
    assert machine_free(" ".join(e1), tmp_path)


def test_the_gate_reads_build_manifests_github_folder_as_github(tmp_path):
    # build_manifest reads the GitHub portion from github_dataset/ and names it
    # github/ (its DATASETS); the release corpus calls the folder github/
    a = corpus_file(tmp_path / "corpus", "github/a_b_o/o.ttl", RELATIVE_TTL).parent
    b = corpus_file(tmp_path / "data", "github_dataset/a_b_o/o.ttl", RELATIVE_TTL).parent

    ra, rb = analyse_ontology(a, "github"), analyse_ontology(b, "github")

    assert ra.entities == rb.entities and HERE_BASE + "o.ttl#A" in ra.entities
    assert ra.declared_iris == rb.declared_iris == HERE_BASE + "o.ttl"
    assert corpus_name(b / "o.ttl") == "github/a_b_o/o.ttl"


def test_a_pattern_file_reaches_its_hosts_entities_as_before(tmp_path):
    # "../x" resolves relative to the file's position, exactly as against the
    # real path: a pattern file naming its host's entity still shares it
    host = corpus_file(tmp_path / "corpus", "github/a_b_o/o.ttl", RELATIVE_TTL)
    corpus_file(tmp_path / "corpus", "github/a_b_o/patterns/p.ttl",
                "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n<../o.ttl#A> a owl:Class .\n")

    rec = analyse_ontology(host.parent, "github", pattern_catalogue={})

    assert rec.patterns == {"p": {HERE_BASE + "o.ttl#A"}}
    assert rec.n_gt_patterns == 1


def test_corpus_name_reads_the_release_layout(tmp_path):
    assert corpus_name(tmp_path / "x" / "OBO" / "go" / "go.owl") == "OBO/go/go.owl"
    assert corpus_name(tmp_path / "noOBO" / "o" / "patterns" / "p.owl") == "noOBO/o/patterns/p.owl"
    assert corpus_name(tmp_path / "data" / "github_dataset" / "a" / "a.owl") == "github/a/a.owl"


@pytest.mark.skipif(sys.platform != "win32", reason="the long-path prefix is Windows' only")
def test_corpus_name_reads_a_long_path():
    # hash_corpus walks the corpus through build_release.longpath, which adds
    # the \\?\ prefix on Windows only; a POSIX system reads the string as one name
    assert corpus_name(Path(r"\\?\C:\tmp\corpus\github\a\a.owl")) == "github/a/a.owl"


def test_the_base_is_percent_encoded_as_a_file_uri_is(tmp_path):
    # the tail is encoded as pathlib encodes a path, so an IRI resolved against
    # the fixed base differs from one resolved against the path by its prefix
    name = "github/x y/ünï.owl"
    f = tmp_path / "corpus" / "github" / "x y" / "ünï.owl"

    assert base_iri(name) == CORPUS_BASE + "github/x%20y/%C3%BCn%C3%AF.owl"
    assert f.absolute().as_uri().endswith("/corpus/" + base_iri(name)[len(CORPUS_BASE):])
    assert base_iri("ODPA/AgentRole/agentrole.owl", LIBRARY_BASE) == \
        "file:///odp-reuse/libraries/ODPA/AgentRole/agentrole.owl"


def test_parse_graph_takes_an_explicit_base(tmp_path):
    f = corpus_file(tmp_path, "AgentRole/agentrole.ttl", RELATIVE_TTL)

    g, _err = parse_graph(f, base=base_iri("ODPA/AgentRole/agentrole.ttl", LIBRARY_BASE))

    assert declared_ontology_iris(g) == ["file:///odp-reuse/libraries/ODPA/AgentRole/agentrole.ttl"]


# ---- a gate run from pipeline/ on ../harvest (v2.1.0, PIIRRITE) ---------------
#
# add-paper-repository.yml and harvest.yml gate from pipeline/ with --data-root
# ../harvest. rdflib opens the file at its URI resolved against the working
# folder's, which drops the "..", and quotes it so in a message:
# file:///home/runner/work/ODP-Reuse/ODP-Reuse/harvest/noOBO/PIIRRITE/PIIRRITE.owl.
# relative_location knew the location only as .../pipeline/../harvest/..., so it
# replaced nothing, and v2.1.0 published the runner's path in MANIFEST.csv,
# additions/v2.1.0.csv and audit/removed_G1_parse.csv.

# a property element holding two node elements, as PIIRRITE.owl's line 31 does
REPEAT_NODES = '''<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
    xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
    xmlns:owl="http://www.w3.org/2002/07/owl#">
  <owl:DatatypeProperty rdf:about="http://example.org/p">
    <rdfs:range>
      <owl:Literal/>
      <owl:Literal/>
    </rdfs:range>
  </owl:DatatypeProperty>
</rdf:RDF>
'''
REPEAT = ("8:20: Repeat node-elements inside property elements: "
          "http://www.w3.org/2002/07/owl#Literal")


def harvest_checkout(tmp_path: Path, monkeypatch) -> Path:
    """A checkout with harvest/noOBO/PIIRRITE/PIIRRITE.owl, working in pipeline/."""
    repo = tmp_path / "repo"
    corpus_file(repo / "harvest", "noOBO/PIIRRITE/PIIRRITE.owl", REPEAT_NODES)
    (repo / "pipeline").mkdir()
    monkeypatch.chdir(repo / "pipeline")
    return repo


def test_a_gate_run_from_pipeline_on_the_harvest_names_no_machine_path(tmp_path, monkeypatch):
    repo = harvest_checkout(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["build_manifest.py", "--data-root", "../harvest",
                                      "--out", "../harvest/out", "--datasets", "noOBO"])

    build_manifest.main()

    text = (repo / "harvest" / "out" / "MANIFEST.csv").read_text(encoding="utf-8")
    with (repo / "harvest" / "out" / "MANIFEST.csv").open(encoding="utf-8", newline="") as fh:
        row = next(csv.DictReader(fh))
    assert row["error_detail"] == "ParserError: noOBO/PIIRRITE/PIIRRITE.owl:" + REPEAT
    assert no_machine_path(text, tmp_path)


def test_the_merge_audit_of_a_parse_failure_names_no_machine_path(tmp_path, monkeypatch):
    # merge_harvest.py, also run from pipeline/, re-parses the file for the audit
    harvest_checkout(tmp_path, monkeypatch)
    row = {"dataset": "noOBO", "ontology_id": "PIIRRITE", "drop_reason": "G1_parse:ParserError",
           "duplicate_of": "", "n_entities_wide": "0", "n_pattern_files": "0",
           "n_own_entities": "0", "path": "noOBO/PIIRRITE/PIIRRITE.owl"}

    audit = merge_harvest.audit_additions([row], [], Path("../harvest"))

    ev = audit["G1_parse"][0]
    assert ev["verified"] == "ok"
    assert ev["evidence"] == "ParserError: PIIRRITE.owl:" + REPEAT


def test_relative_location_knows_the_file_as_rdflib_quotes_it(tmp_path, monkeypatch):
    # the cause, fixed: the location without the "..". The audit's errors and
    # hash_corpus's failure rows use relative_location alone
    repo = harvest_checkout(tmp_path, monkeypatch)
    real = (repo / "harvest" / "noOBO" / "PIIRRITE" / "PIIRRITE.owl").absolute()
    text = f"{real.as_uri()}:8:20: x; {real.parent.as_posix()}/patterns/p.owl"

    out = relative_location(text, Path("../harvest/noOBO/PIIRRITE/PIIRRITE.owl"),
                            "noOBO/PIIRRITE/PIIRRITE.owl")

    assert out == "noOBO/PIIRRITE/PIIRRITE.owl:8:20: x; noOBO/PIIRRITE/patterns/p.owl"


# ---- the last resort: no spelling of a machine location survives -------------
#
# Whatever location a parser quotes the file by, its message names the file by
# its place in the corpus: any file: URI or absolute path ending in the file's
# name is replaced, the rest of the message is kept.

@pytest.mark.parametrize("file, message, expected", [
    ("o.owl", "file:///home/runner/work/ODP-Reuse/ODP-Reuse/harvest/noOBO/o/o.owl:" + REPEAT,
     "noOBO/o/o.owl:" + REPEAT),
    ("o.owl", "file:/C:/tmp/a%20b/noOBO/o/o.owl:1:0: not well-formed (invalid token)",
     "noOBO/o/o.owl:1:0: not well-formed (invalid token)"),
    ("o.owl", "C:\\Users\\some one\\corpus\\noOBO\\o\\o.owl:1:0: not well-formed (invalid token)",
     "noOBO/o/o.owl:1:0: not well-formed (invalid token)"),
    ("o.owl", "\\\\example\\share\\corpus\\noOBO\\o\\o.owl:2:0: junk after document element",
     "noOBO/o/o.owl:2:0: junk after document element"),
    # the long form of a UNC path (UNC in either letter case)
    ("o.owl", "\\\\?\\UNC\\example\\share\\noOBO\\o\\o.owl:2:0: junk after document element",
     "noOBO/o/o.owl:2:0: junk after document element"),
    ("o.owl", "cannot read \\\\?\\unc\\example\\share\\some folder\\noOBO\\o\\o.owl: denied",
     "cannot read noOBO/o/o.owl: denied"),
    # an OSError writes the path with repr, which doubles every backslash
    ("o.owl", "[Errno 13] Permission denied: " + repr("\\\\?\\C:\\Users\\some one\\noOBO\\o\\o.owl"),
     "[Errno 13] Permission denied: 'noOBO/o/o.owl'"),
    ("o.owl", "[Errno 2] No such file or directory: " + repr("\\\\?\\UNC\\example\\share\\noOBO\\o\\o.owl"),
     "[Errno 2] No such file or directory: 'noOBO/o/o.owl'"),
    ("o.owl", "[Errno 13] Permission denied: '/home/someone/corpus/noOBO/o/o.owl'",
     "[Errno 13] Permission denied: 'noOBO/o/o.owl'"),
    ("o.owl", "at line 3 of <file:///home/someone/corpus/noOBO/o/o.owl>: Bad syntax",
     "at line 3 of <noOBO/o/o.owl>: Bad syntax"),
    ("o.owl", "cannot read /home/someone/corpus/noOBO/o/o.owl.",
     "cannot read noOBO/o/o.owl."),
    ("ünï o.owl", "file:///home/someone/noOBO/o/%C3%BCn%C3%AF%20o.owl:1:0: not well-formed",
     "noOBO/o/ünï o.owl:1:0: not well-formed"),
    # a word of one letter before a colon is no drive: the words before the path stay
    ("o.owl", "a: see /x/o.owl", "a: see noOBO/o/o.owl"),
    # a quoted POSIX path can hold spaces
    ("o.owl", "cannot read '/srv/some folder/corpus/noOBO/o/o.owl': denied",
     "cannot read 'noOBO/o/o.owl': denied"),
    # and quotes of the other kind: Python's repr puts a path holding ' in "..."
    ("o.owl", "cannot read \"/srv/some one's folder/corpus/noOBO/o/o.owl\": denied",
     "cannot read \"noOBO/o/o.owl\": denied"),
    ("o.owl", "cannot read '/srv/some \"x\" folder/corpus/noOBO/o/o.owl': denied",
     "cannot read 'noOBO/o/o.owl': denied"),
    # the quote of a bytes repr (b'...' in rdflib's BadSyntax snippet) quotes
    # no path: the words before the path stay
    ("o.owl", "at line 2 of <>: Bad syntax (expected directive or statement) at ^ in: "
     "\"...b'/ a b /o.owl> .'^b'x'\"",
     "at line 2 of <>: Bad syntax (expected directive or statement) at ^ in: "
     "\"...b'/ a b noOBO/o/o.owl> .'^b'x'\""),
    ("o.owl", "at line 2 of <>: Bad syntax (expected directive or statement) at ^ in: "
     "\"...b\"/ a b's /o.owl> .\"^b'x'\"",
     "at line 2 of <>: Bad syntax (expected directive or statement) at ^ in: "
     "\"...b\"/ a b's noOBO/o/o.owl> .\"^b'x'\""),
    # a file: URI that names a drive without slashes before it
    ("o.owl", "file:C:/tmp/corpus/noOBO/o/o.owl:2:0: junk after document element",
     "noOBO/o/o.owl:2:0: junk after document element"),
])
def test_a_parser_message_names_no_machine_location_in_any_spelling(
        tmp_path, monkeypatch, file, message, expected):
    f = corpus_file(tmp_path / "corpus", "noOBO/o/" + file, REPEAT_NODES)

    def quoting(self, *_a, **_k):
        raise ParserError(message)
    monkeypatch.setattr(Graph, "parse", quoting)

    g, err = parse_graph(f, name="noOBO/o/" + file)

    assert g is None
    assert err == "ParserError: " + expected


@pytest.mark.parametrize("message", [
    "at line 3 of <>: Bad syntax (expected directive or statement)",
    "Repeat node-elements inside property elements: http://example.org/noOBO/o/o.owl",
    "Repeat node-elements inside property elements: file:///odp-reuse/corpus/noOBO/o/o.owl#A",
    "noOBO/o/o.owl:" + REPEAT,
    # relative file: URIs the file itself writes, quoted by a Turtle message
    "at line 2 of <>: Bad syntax (expected directive or statement) at ^ in: "
    "\"...@prefix log: <file://./o.owl#> . ^x\"",
    "at line 2 of <>: Bad syntax (expected directive or statement) at ^ in: "
    "\"...@prefix log: <file:./o.owl#> . ^x\"",
    "at line 2 of <>: Bad syntax (expected directive or statement) at ^ in: "
    "\"...@prefix log: <file:../o.owl#> . ^x\"",
    "at line 2 of <>: Bad syntax (expected directive or statement) at ^ in: "
    "\"...@prefix log: <file:o/o.owl#> . ^x\"",
    # a word of one letter before a colon, then a relative path: no drive, no location
    "Prefix x: not bound at ../o.owl",
    "a: see x/o.owl",
])
def test_a_parser_message_without_the_machine_location_is_kept(tmp_path, monkeypatch, message):
    f = corpus_file(tmp_path / "corpus", "noOBO/o/o.owl", REPEAT_NODES)

    def quoting(self, *_a, **_k):
        raise ParserError(message)
    monkeypatch.setattr(Graph, "parse", quoting)

    assert parse_graph(f, name="noOBO/o/o.owl") == (None, "ParserError: " + message)
