"""The reused patterns the site vendors (docs/patterns/*.owl) publish no email address
and no file: IRI that carries a local path.

ship_patterns copies each pattern from the release corpus. A file without an
address, in its text as a reader decodes it or in its graph, is copied byte for
byte; a file with one is published as site_rdf.scrub_emails leaves it (the rule
of the Turtle twins), and an address that rule cannot remove stops the build,
naming the file. So does a file whose graph cannot be checked, and a file with a
file: IRI that carries a local path (site_graphs' rule, UC1's).
"""
import html
import re
from pathlib import Path
from xml.etree import ElementTree

import pytest
from rdflib import Graph, Literal, URIRef

import gen_site
from site_graphs import graph_iris, machine_path_iris
from site_rdf import EMAIL

REPO = Path(__file__).resolve().parents[2]

PATTERN = """<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:owl="http://www.w3.org/2002/07/owl#"
         xmlns:dc="http://purl.org/dc/elements/1.1/"
         xmlns:foaf="http://xmlns.com/foaf/0.1/">
  <!-- {comment} -->
  <owl:Ontology rdf:about="http://example.org/{stem}">
    {creator}
  </owl:Ontology>
  <owl:Class rdf:about="{cls}"/>
  <owl:ObjectProperty rdf:about="http://example.org/{stem}#hasPart"/>
</rdf:RDF>
"""

# Turtle in an .owl file, as some patterns of the corpus are
TURTLE = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix dc: <http://purl.org/dc/elements/1.1/> .
<http://example.org/{stem}> a owl:Ontology ; dc:creator {creator} .
<http://example.org/{stem}#Thing> a owl:Class .
<http://example.org/{stem}#hasPart> a owl:ObjectProperty .
"""

AT = "\\u0040"            # "@" as a Turtle escape: a reader decodes it, the text shows no address


def corpus(tmp_path, files: dict[str, str], encoding: str = "utf-8"):
    """A release whose corpus holds one ontology with the given pattern files, and
    the context ship_patterns reads: every pattern reused by that ontology."""
    release = tmp_path / "release"
    d = release / "corpus" / "github" / "o1" / "patterns"
    d.mkdir(parents=True)
    for stem, text in files.items():
        (d / f"{stem}.owl").write_bytes(text.encode(encoding))
    pairs = [{"ontology_id": "o1", "pattern": stem, "n_pattern_entities": "2"} for stem in files]
    return {"pairs": {"github-reuse": pairs, "noOBO-reuse": []}, "release": release}, d


def has_email(text: str) -> bool:
    return bool(EMAIL.search(text)) or "mailto:" in text.lower()


def addresses(g) -> list[str]:
    """The literals, IRIs and namespaces of graph ``g`` that hold an address: what a
    reader of the file gets back, whatever the file's text shows."""
    terms = {t for triple in g for t in triple} | {ns for _p, ns in g.namespaces()}
    return sorted(str(t) for t in terms if EMAIL.search(str(t)))


def seen(data: bytes) -> str:
    """What a person who opens a file reads: its text in the encoding an XML parser
    detects (UTF-16 after a byte-order mark or with a NUL byte first or second, else
    UTF-8), with character references and Turtle escapes decoded, and in XML the
    attribute values and text with the file's own DTD entities expanded, as a browser
    shows them."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = data.decode("utf-16")
    elif data[:1] == b"\0":
        text = data.decode("utf-16-be")
    elif data[1:2] == b"\0":
        text = data.decode("utf-16-le")
    else:
        text = data.decode("utf-8")
    shown = [text, re.sub(r"\\u([0-9A-Fa-f]{4})", lambda m: chr(int(m.group(1), 16)), html.unescape(text))]
    try:
        root = ElementTree.fromstring(data)
    except ElementTree.ParseError:                                     # not XML: Turtle
        return "\n".join(shown)
    return "\n".join(shown + [v for el in root.iter() for v in (*el.attrib.values(), el.text or "", el.tail or "")])


def test_a_pattern_without_an_email_is_copied_byte_for_byte(tmp_path):
    clean = PATTERN.format(comment="a pattern", stem="clean", creator="<dc:creator>Jane Doe</dc:creator>",
                           cls="http://example.org/clean#Thing")
    ctx, src = corpus(tmp_path, {"clean": clean})
    assert gen_site.ship_patterns(ctx, tmp_path / "docs", None) == ["clean"]
    assert (tmp_path / "docs" / "patterns" / "clean.owl").read_bytes() == (src / "clean.owl").read_bytes()


def test_no_email_address_reaches_a_vendored_pattern(tmp_path):
    mail = PATTERN.format(
        comment="questions to jane@example.org", stem="mail",
        creator=('<dc:creator>Jane Doe &lt;jane@example.org&gt;</dc:creator>\n'
                 '    <foaf:maker rdf:resource="mailto:jane@example.org"/>'),
        cls="http://example.org/mail#Thing")
    ctx, src = corpus(tmp_path, {"mail": mail})
    assert has_email((src / "mail.owl").read_text(encoding="utf-8"))
    assert gen_site.ship_patterns(ctx, tmp_path / "docs", None) == ["mail"]
    out = tmp_path / "docs" / "patterns"
    for f in ("mail.owl", "mail.ttl"):
        text = (out / f).read_text(encoding="utf-8")
        assert not has_email(text), f
        assert "Jane Doe" in text, f                              # names stay
    g, _fmt = gen_site.parse_pattern(out / "mail.owl")            # the copy is read as the CI fallback reads it
    assert g is not None and URIRef("http://example.org/mail#Thing") in set(g.subjects())
    assert ctx["pattern_stats"]["mail"]["n_classes"] == 1


def test_a_utf16_pattern_is_read_as_utf16_for_the_check(tmp_path):
    # the address is in an XML comment only, so only the check of the file's text sees it
    wide = PATTERN.format(comment="questions to jane@example.org", stem="wide",
                          creator="<dc:creator>Jane Doe</dc:creator>", cls="http://example.org/wide#Thing")
    ctx, src = corpus(tmp_path, {"wide": wide}, encoding="utf-16")        # with a BOM
    assert (src / "wide.owl").read_bytes()[:2] in (b"\xff\xfe", b"\xfe\xff")
    assert gen_site.ship_patterns(ctx, tmp_path / "docs", None) == ["wide"]
    data = (tmp_path / "docs" / "patterns" / "wide.owl").read_bytes()
    text = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8")
    assert not has_email(text) and "Jane Doe" in text


def test_an_email_the_rule_cannot_remove_stops_the_build(tmp_path):
    iri = PATTERN.format(comment="a pattern", stem="iri", creator="<dc:creator>Jane Doe</dc:creator>",
                         cls="http://example.org/people/jane@example.org#Thing")
    ctx, _src = corpus(tmp_path, {"iri": iri})
    with pytest.raises(SystemExit, match="github/o1/patterns/iri.owl") as stop:
        gen_site.ship_patterns(ctx, tmp_path / "docs", None)
    assert "cannot remove" in str(stop.value)                     # why it stops
    assert not (tmp_path / "docs" / "patterns" / "iri.owl").exists()


def test_an_address_the_text_hides_is_found_in_the_graph(tmp_path):
    # RDF/XML decodes the character reference &#64; and Turtle the escape \u0040: the text
    # of these files holds no address, but a reader of each gets jane@example.org back, in a
    # literal (enc, esc) or in a namespace that no IRI uses (ns)
    enc = PATTERN.format(comment="a pattern", stem="enc",
                         creator="<dc:creator>Jane Doe &lt;jane&#64;example.org&gt;</dc:creator>",
                         cls="http://example.org/enc#Thing")
    esc = TURTLE.format(stem="esc", creator=f'"Jane Doe <jane{AT}example.org>"')
    ns = PATTERN.format(comment="a pattern", stem="ns", creator="<dc:creator>Jane Doe</dc:creator>",
                        cls="http://example.org/ns#Thing").replace(
        "<rdf:RDF ", '<rdf:RDF xmlns:j="http://example.org/jane&#64;example.org/" ')
    ctx, src = corpus(tmp_path, {"enc": enc, "esc": esc, "ns": ns})
    for stem in ("enc", "esc", "ns"):
        assert not has_email((src / f"{stem}.owl").read_text(encoding="utf-8")), stem
        g, _fmt = gen_site.parse_pattern(src / f"{stem}.owl")
        assert addresses(g) == ["http://example.org/jane@example.org/" if stem == "ns"
                                else "Jane Doe <jane@example.org>"], stem
    assert gen_site.ship_patterns(ctx, tmp_path / "docs", None) == ["enc", "esc", "ns"]
    out = tmp_path / "docs" / "patterns"
    shipped = {f: gen_site.parse_pattern(out / f)[0]
               for f in ("enc.owl", "enc.ttl", "esc.owl", "esc.ttl", "ns.owl", "ns.ttl")}
    assert None not in shipped.values()
    assert {f: addresses(g) for f, g in shipped.items() if addresses(g)} == {}
    for f, g in shipped.items():
        assert any("Jane Doe" in o for o in g.objects() if isinstance(o, Literal)), f   # names stay


def test_a_literal_that_only_names_the_mailto_scheme_is_no_address(tmp_path):
    # "mailto:" with no address after it: nothing to remove, so the file is copied as it is
    note = PATTERN.format(comment="a pattern", stem="note",
                          creator="<dc:description>Links use the mailto: scheme.</dc:description>",
                          cls="http://example.org/note#Thing")
    ctx, src = corpus(tmp_path, {"note": note})
    assert gen_site.ship_patterns(ctx, tmp_path / "docs", None) == ["note"]
    assert (tmp_path / "docs" / "patterns" / "note.owl").read_bytes() == (src / "note.owl").read_bytes()


def test_a_utf16_pattern_without_a_byte_order_mark_is_read_as_utf16(tmp_path):
    # XML parsers read UTF-16 with no byte-order mark, and so do editors; the address is in
    # a comment, which only the check of the file's text sees
    wide = PATTERN.format(comment="questions to jane@example.org", stem="wide",
                          creator="<dc:creator>Jane Doe</dc:creator>", cls="http://example.org/wide#Thing").replace(
        '<?xml version="1.0"?>', '<?xml version="1.0" encoding="UTF-16LE"?>')
    ctx, src = corpus(tmp_path, {"wide": wide}, encoding="utf-16-le")          # no byte-order mark
    assert (src / "wide.owl").read_bytes()[:2] == b"<\x00"
    assert gen_site.ship_patterns(ctx, tmp_path / "docs", None) == ["wide"]
    shown = seen((tmp_path / "docs" / "patterns" / "wide.owl").read_bytes())
    assert EMAIL.findall(shown) == [] and "Jane Doe" in shown


def test_a_character_reference_the_graph_drops_is_decoded_for_the_check(tmp_path):
    # rdflib keeps "#Thing" under a mailto: base and drops xml:space and the text of a node
    # element, so no graph holds these addresses; but a reader that resolves IRIs as RDF/XML
    # requires, or a browser's view of the XML, shows each one decoded
    base = PATTERN.format(comment="a pattern", stem="base", creator="<dc:creator>Jane Doe</dc:creator>",
                          cls="#Thing").replace("<rdf:RDF ", '<rdf:RDF xml:base="mailto:jane&#64;example.org" ')
    space = PATTERN.format(comment="a pattern", stem="space", creator="<dc:creator>Jane Doe</dc:creator>",
                           cls='http://example.org/space#Thing" xml:space="jane&#64;example.org')
    text = PATTERN.format(comment="a pattern", stem="text", creator="<dc:creator>Jane Doe</dc:creator>",
                          cls="http://example.org/text#Thing").replace(
        '#Thing"/>', '#Thing">jane&#64;example.org</owl:Class>')
    ctx, src = corpus(tmp_path, {"base": base, "space": space, "text": text})
    for stem in ("base", "space", "text"):
        assert not EMAIL.search((src / f"{stem}.owl").read_text(encoding="utf-8")), stem
        assert not addresses(gen_site.parse_pattern(src / f"{stem}.owl")[0]), stem
    assert gen_site.ship_patterns(ctx, tmp_path / "docs", None) == ["base", "space", "text"]
    shown = {stem: seen((tmp_path / "docs" / "patterns" / f"{stem}.owl").read_bytes())
             for stem in ("base", "space", "text")}
    assert {stem: EMAIL.findall(s) for stem, s in shown.items() if EMAIL.findall(s)} == {}
    assert all("Jane Doe" in s for s in shown.values())


def test_an_entity_of_the_files_own_dtd_is_expanded_for_the_check(tmp_path):
    # html.unescape does not know &at;, but an XML parser, and a browser, expand it
    dtd = PATTERN.format(comment="a pattern", stem="dtd", creator="<dc:creator>Jane Doe</dc:creator>",
                         cls="#Thing").replace(
        "<rdf:RDF ", '<!DOCTYPE rdf:RDF [<!ENTITY at "&#64;">]>\n<rdf:RDF xml:base="mailto:jane&at;example.org" ')
    ctx, src = corpus(tmp_path, {"dtd": dtd})
    assert not EMAIL.search(html.unescape((src / "dtd.owl").read_text(encoding="utf-8")))
    assert not addresses(gen_site.parse_pattern(src / "dtd.owl")[0])
    assert gen_site.ship_patterns(ctx, tmp_path / "docs", None) == ["dtd"]
    shown = seen((tmp_path / "docs" / "patterns" / "dtd.owl").read_bytes())
    assert EMAIL.findall(shown) == [] and "Jane Doe" in shown


@pytest.mark.parametrize("stem,triple", [
    ("subject", f'"jane{AT}example.org" a owl:Thing .'),
    ("predicate", f'<http://example.org/a> "jane{AT}example.org" <http://example.org/b> .'),
    ("plain", '"jane@example.org" a owl:Thing .'),
], ids=["subject", "predicate", "plain"])
def test_an_address_in_a_literal_that_is_no_object_stops_the_build(tmp_path, stem, triple):
    # rdflib's Turtle reader takes a literal as subject or predicate, and scrub_emails
    # rewrites object literals only, so it cannot remove such an address
    ctx, _src = corpus(tmp_path, {stem: TURTLE.format(stem=stem, creator='"Jane Doe"') + triple + "\n"})
    with pytest.raises(SystemExit, match=f"github/o1/patterns/{stem}.owl") as stop:
        gen_site.ship_patterns(ctx, tmp_path / "docs", None)
    assert "in an IRI" not in str(stop.value)                       # it is in a literal
    assert not (tmp_path / "docs" / "patterns" / f"{stem}.owl").exists()


@pytest.mark.parametrize("text", [
    '"jane@example.org" a <http://www.w3.org/2002/07/owl#Thing> .',
    '<http://example.org/a> "jane@example.org" <http://example.org/b> .',
    '{ <http://example.org/a> <http://example.org/b> "jane@example.org" . } <http://example.org/c> <http://example.org/d> .',
], ids=["subject", "predicate", "formula"])
def test_holds_email_reads_every_term_in_every_position(text):
    assert gen_site.holds_email(Graph().parse(data=text, format="n3"))


@pytest.mark.parametrize("stem,formula", [
    ("formula", f'{{ <http://example.org/a> <http://example.org/b> "jane{AT}example.org" . }} '
                '<http://example.org/c> <http://example.org/d> .'),
    ("clean", '{ <http://example.org/a> <http://example.org/b> "x" . } <http://example.org/c> <http://example.org/d> .'),
], ids=["address", "clean"])
def test_an_n3_formula_stops_the_build(tmp_path, stem, formula):
    # neither the check nor the Turtle writer reads inside a formula, so a file with one is
    # not published, with an address or without
    ctx, _src = corpus(tmp_path, {stem: TURTLE.format(stem=stem, creator='"Jane Doe"') + formula + "\n"})
    with pytest.raises(SystemExit, match=f"github/o1/patterns/{stem}.owl"):
        gen_site.ship_patterns(ctx, tmp_path / "docs", None)
    assert not (tmp_path / "docs" / "patterns" / f"{stem}.owl").exists()


def test_a_file_that_does_not_parse_is_not_published(tmp_path):
    # its graph cannot be checked, so its text alone does not clear it; ship_patterns picks
    # only files that parse, and any other caller gets the same answer
    bad = PATTERN.format(comment="a pattern", stem="bad", creator="<dc:creator>jane&#64;example.org</dc:creator>",
                         cls="http://example.org/bad#Thing").replace("</rdf:RDF>", "<owl:Class>")
    src = tmp_path / "bad.owl"
    src.write_text(bad, encoding="utf-8")
    (tmp_path / "docs").mkdir()
    with pytest.raises(SystemExit, match="github/o1/patterns/bad.owl"):
        gen_site.vendor_pattern(src, tmp_path / "docs" / "bad.owl", "github/o1/patterns/bad.owl")
    assert not (tmp_path / "docs" / "bad.owl").exists()


def committed_problems(folder: Path) -> list[str]:
    """The .owl files of ``folder`` that do not pass vendor_pattern's check as they are,
    by the build's own rule; a folder with no .owl file is reported too, so that the
    check cannot pass on nothing."""
    files = sorted(folder.glob("*.owl"))
    if not files:
        return ["no .owl file"]
    bad = []
    for f in files:
        g, _fmt = gen_site.parse_pattern(f)
        data = f.read_bytes()
        if (g is None or gen_site.holds_email(g) or gen_site.text_holds_email(data)
                or gen_site.holds_machine_path(g) or gen_site.text_holds_machine_path(data)):
            bad.append(f.name)
    return bad


def test_no_committed_pattern_holds_an_address():
    # a runner without the corpus publishes the committed copies as they are: no email
    # address, and no file: IRI that carries a local path
    assert committed_problems(REPO / "docs" / "patterns") == []


def test_the_check_of_the_committed_patterns_sees_an_empty_folder_and_a_hidden_address(tmp_path):
    # wide.owl shows its address in its text only (a comment, in UTF-16 with no byte-order
    # mark), split.owl in its graph only (a prefix and a local name make one IRI)
    empty, some = tmp_path / "empty", tmp_path / "some"
    empty.mkdir()
    some.mkdir()
    clean = PATTERN.format(comment="a pattern", stem="clean", creator="<dc:creator>Jane Doe</dc:creator>",
                           cls="http://example.org/clean#Thing")
    wide = PATTERN.format(comment="questions to jane@example.org", stem="wide",
                          creator="<dc:creator>Jane Doe</dc:creator>", cls="http://example.org/wide#Thing")
    (some / "clean.owl").write_text(clean, encoding="utf-8")
    (some / "wide.owl").write_bytes(wide.replace('"1.0"?>', '"1.0" encoding="UTF-16LE"?>', 1).encode("utf-16-le"))
    (some / "split.owl").write_text(TURTLE.format(stem="split", creator='"Jane Doe"')
                                    + "@prefix j: <http://example.org/jane@> .\nj:example.org a owl:Class .\n",
                                    encoding="utf-8")
    assert {"empty": committed_problems(empty), "some": committed_problems(some)} == {
        "empty": ["no .owl file"], "some": ["split.owl", "wide.owl"]}


# a file: IRI that carries a local path can name the account of the file's author;
# site_graphs leaves such a pattern out of the viewer, and UC1 refuses such a file
LOCAL_PATH = {
    # absolute file: IRIs in a user folder, as a tool that saves to a local file writes them
    "drive": PATTERN.format(comment="a pattern", stem="drive", creator="<dc:creator>Jane Doe</dc:creator>",
                            cls="file:///C:/Users/x/Documents/drive.owl#Thing"),
    # a home folder as the base of a relative rdf:about
    "base": PATTERN.format(comment="a pattern", stem="base", creator="<dc:creator>Jane Doe</dc:creator>",
                           cls="#Thing").replace("<rdf:RDF ", '<rdf:RDF xml:base="file:/home/x/odp/base.owl" '),
    # the path in a comment, which no graph holds
    "note": PATTERN.format(comment="saved from file:///C:/Users/x/Desktop/note.owl", stem="note",
                           creator="<dc:creator>Jane Doe</dc:creator>", cls="http://example.org/note#Thing"),
}
# the comment again, in UTF-16 with no byte-order mark
WIDE = PATTERN.format(comment="saved from file:///C:/Users/x/Desktop/wide.owl", stem="wide",
                      creator="<dc:creator>Jane Doe</dc:creator>", cls="http://example.org/wide#Thing").replace(
    '<?xml version="1.0"?>', '<?xml version="1.0" encoding="UTF-16LE"?>')


@pytest.mark.parametrize("stem,text,encoding,where", [
    ("drive", LOCAL_PATH["drive"], "utf-8", "an IRI"),
    ("base", LOCAL_PATH["base"], "utf-8", "an IRI"),
    ("note", LOCAL_PATH["note"], "utf-8", "its text"),
    ("wide", WIDE, "utf-16-le", "its text"),
], ids=["entity-iri", "xml-base", "comment", "utf16-comment"])
def test_a_file_iri_that_carries_a_local_path_stops_the_build(tmp_path, stem, text, encoding, where):
    # the copy and its Turtle twin would publish the path that the viewer leaves out
    ctx, src = corpus(tmp_path, {stem: text}, encoding=encoding)
    in_graph = machine_path_iris(graph_iris(gen_site.parse_pattern(src / f"{stem}.owl")[0]))
    assert bool(in_graph) == (where == "an IRI")                    # a comment is in no graph
    with pytest.raises(SystemExit, match=f"github/o1/patterns/{stem}.owl") as stop:
        gen_site.ship_patterns(ctx, tmp_path / "docs", None)
    why = str(stop.value)
    assert f"{where} " in why and "a file: IRI that carries a local path" in why and "not published" in why
    assert "Users" not in why and "/home/" not in why               # the path itself is not quoted
    assert sorted(f.name for f in (tmp_path / "docs" / "patterns").iterdir()) == []


def test_a_file_iri_on_the_corpus_base_still_ships(tmp_path):
    # file:///odp-reuse/..., the base parse_pattern resolves relative IRIs against, names no
    # machine: such a pattern ships as it is, beside a clean one
    clean = PATTERN.format(comment="a pattern", stem="clean", creator="<dc:creator>Jane Doe</dc:creator>",
                           cls="http://example.org/clean#Thing")
    fixed = PATTERN.format(comment="a copy of file:///odp-reuse/patterns/fixed.owl", stem="fixed",
                           creator="<dc:creator>Jane Doe</dc:creator>",
                           cls="file:///odp-reuse/patterns/fixed.owl#Thing")
    rel = PATTERN.format(comment="a pattern", stem="rel", creator="<dc:creator>Jane Doe</dc:creator>", cls="#Thing")
    ctx, src = corpus(tmp_path, {"clean": clean, "fixed": fixed, "rel": rel})
    assert "file:///odp-reuse/patterns/rel.owl#Thing" in graph_iris(gen_site.parse_pattern(src / "rel.owl")[0])
    assert gen_site.ship_patterns(ctx, tmp_path / "docs", None) == ["clean", "fixed", "rel"]
    out = tmp_path / "docs" / "patterns"
    for stem in ("clean", "fixed", "rel"):
        assert (out / f"{stem}.owl").read_bytes() == (src / f"{stem}.owl").read_bytes(), stem
        assert (out / f"{stem}.ttl").is_file(), stem


def test_the_check_of_the_committed_patterns_sees_a_local_path(tmp_path):
    # in an IRI (drive, base) or in the text only (note, and wide in UTF-16 with no
    # byte-order mark); the corpus base (rel) and a clean file pass
    some = tmp_path / "some"
    some.mkdir()
    for stem, text in LOCAL_PATH.items():
        (some / f"{stem}.owl").write_text(text, encoding="utf-8")
    (some / "wide.owl").write_bytes(WIDE.encode("utf-16-le"))
    (some / "rel.owl").write_text(PATTERN.format(comment="a pattern", stem="rel", cls="#Thing",
                                                 creator="<dc:creator>Jane Doe</dc:creator>"), encoding="utf-8")
    (some / "clean.owl").write_text(PATTERN.format(comment="a pattern", stem="clean", cls="http://example.org/c#T",
                                                   creator="<dc:creator>Jane Doe</dc:creator>"), encoding="utf-8")
    assert committed_problems(some) == ["base.owl", "drive.owl", "note.owl", "wide.owl"]
