"""Tests for hash_corpus: the hashed twin's side files name files portably.

format_map.csv and hash_failures.csv are published with the twin. They name
every file relative to the corpus with forward slashes (as MANIFEST.csv does
from v2.0.0 on), and a parser message never names the machine the twin was
built on.
"""
import csv
import sys
from pathlib import Path

import hash_corpus as hc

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
    assert first.startswith("Files: 2 of 3 rewritten, 4 triples, 1 could not be parsed"), first

    run(c, out, monkeypatch)      # resumes: both outputs exist

    assert files_line(out) == first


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
    assert "licence_exclusions.csv" in readme and "CC-BY-ND-3.0" in readme
    assert "share-alike" in readme and "GPL" in readme


def test_the_readme_states_the_adaptations_without_exclusions_too(tmp_path, monkeypatch):
    out = build(tmp_path, monkeypatch)

    readme = " ".join((out / "README.md").read_text(encoding="utf-8").split())
    assert "share-alike" in readme and "GPL" in readme
    assert not (out / "licence_exclusions.csv").exists()


def test_the_readme_names_every_share_alike_and_gpl_family_licence_of_the_corpus(tmp_path, monkeypatch):
    # provenance.csv of v2.0.0: CC-BY-SA-3.0/4.0, CC-BY-NC-SA-2.0/3.0/4.0,
    # GPL-2.0/3.0, AGPL-3.0, LGPL-3.0
    out = build(tmp_path, monkeypatch)

    readme = " ".join((out / "README.md").read_text(encoding="utf-8").split())
    for family in ("CC BY-SA", "CC BY-NC-SA", "GPL", "AGPL", "LGPL"):
        assert family in readme, family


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
