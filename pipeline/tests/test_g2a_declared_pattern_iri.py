"""G2(a): an ontology whose own IRI is a pattern's ontology IRI is a pattern copy.

The documented rule never fired: the gate read the declared ontology IRIs from
the graph AFTER strip_annotations had removed the owl:Ontology header, so
``declared_iris`` was empty in all 3,779 rows of v1.4.0 and 33 kept GitHub and 15
kept Paper & Repo ontologies that declare a pattern's IRI went through. The test
is equality of normalised IRIs, never a namespace prefix: Framester and other
ontologies hosted on ontologydesignpatterns.org are not patterns.

A pattern's ontology IRI is one the committed catalogue lists
(odpqual/pattern_catalogue.csv: what the files of the four libraries and the
pattern files attached to the Paper & Repository and DOS-DP entries declare;
its sources are pinned in pattern_catalogue_sources.csv) or one that the
ontology's own attached pattern files declare.
"""
import csv
import re
from collections import Counter
from pathlib import Path

from odpqual.gate import (PATTERN_CATALOGUE_CSV, PATTERN_LIBRARY_NAMESPACES,
                          analyse_ontology, apply_gate, in_pattern_library,
                          load_pattern_catalogue, norm_iri, pattern_copy_by_iri)

PRE = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix ar: <http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl#> .
@prefix o: <http://ex.org/o#> .
"""
AGENTROLE = "http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl"
PATTERN = PRE + f"""<{AGENTROLE}> a owl:Ontology .
ar:Agent a owl:Class . ar:Role a owl:Class . ar:hasRole a owl:ObjectProperty .
"""


def ontology(iri: str, *classes: str) -> str:
    body = "".join(f"<{c}> a owl:Class .\n" for c in classes)
    return PRE + (f"<{iri}> a owl:Ontology .\n" if iri else "") + body


def gate(tmp_path: Path, text: str, patterns: dict | None = None, catalogue=None):
    d = tmp_path / "github_dataset" / "onto"
    (d / "patterns").mkdir(parents=True)
    (d / "onto.ttl").write_text(text, encoding="utf-8")
    for name, body in (patterns if patterns is not None else {"agentrole": PATTERN}).items():
        (d / "patterns" / f"{name}.ttl").write_text(body, encoding="utf-8")
    rec = analyse_ontology(d, "github", pattern_catalogue=catalogue if catalogue is not None else {})
    return apply_gate([rec])[0]


REUSE = ("http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl#Agent", "http://ex.org/o#Mine")


def test_declaring_the_attached_patterns_iri_is_a_pattern_copy(tmp_path):
    rec = gate(tmp_path, ontology(AGENTROLE, *REUSE))

    assert rec.drop_reason == "G2_pattern_copy:declares_pattern_iri(agentrole)"
    assert rec.self_match_reason == "declares_pattern_iri"
    assert rec.stage_reached == "parsed"


def test_declared_iris_are_read_before_the_header_is_stripped(tmp_path):
    rec = gate(tmp_path, ontology("http://ex.org/o", *REUSE))

    assert rec.declared_iris == "http://ex.org/o"
    assert rec.drop_reason == ""


def test_the_iris_are_compared_after_normalisation(tmp_path):
    rec = gate(tmp_path, ontology("https://ontologydesignpatterns.org/cp/owl/agentrole.owl#", *REUSE))

    assert rec.drop_reason == "G2_pattern_copy:declares_pattern_iri(agentrole)"


def test_a_catalogued_pattern_iri_counts_even_when_not_attached(tmp_path):
    dul = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl"
    cat = {"ontologydesignpatterns.org/ont/dul/dul.owl": "DUL"}

    rec = gate(tmp_path, ontology(dul, *REUSE), catalogue=cat)

    # the path is case-sensitive: DUL.owl != dul.owl
    assert rec.drop_reason == ""
    rec = gate(tmp_path / "2", ontology(dul, *REUSE),
               catalogue={"ontologydesignpatterns.org/ont/dul/DUL.owl": "DUL"})
    assert rec.drop_reason == "G2_pattern_copy:declares_pattern_iri(DUL)"


def test_an_ontology_in_a_pattern_librarys_namespace_is_not_a_copy(tmp_path):
    # Framester lives on ontologydesignpatterns.org but is not a pattern
    rec = gate(tmp_path, ontology("http://www.ontologydesignpatterns.org/ont/framester/framester.owl",
                                  *REUSE))

    assert rec.declared_iris == "http://www.ontologydesignpatterns.org/ont/framester/framester.owl"
    assert rec.drop_reason == ""


def test_declaring_a_pattern_iri_comes_before_the_identical_file_test(tmp_path):
    # the documented order is (a), (b), (c)
    rec = gate(tmp_path, PATTERN)

    assert rec.drop_reason == "G2_pattern_copy:declares_pattern_iri(agentrole)"


def test_an_entity_iri_in_the_patterns_namespace_is_not_a_declaration(tmp_path):
    # ar:Agent is reuse, not the ontology declaring itself to be agentrole.owl
    rec = gate(tmp_path, ontology("", *REUSE))

    assert rec.declared_iris == ""
    assert rec.drop_reason == ""


# --------------------------------------------------- the committed catalogue

def test_the_catalogue_lists_the_iris_of_library_and_attached_pattern_files():
    cat = load_pattern_catalogue()

    assert cat["ontologydesignpatterns.org/cp/owl/agentrole.owl"] == "agentrole"
    assert cat["ontologydesignpatterns.org/schemas/cpannotationschema.owl"] == "cpannotationschema"
    assert "ontologydesignpatterns.org/ont/dul/DUL.owl" in cat
    # IS-ODP files declare http://www.hsu-ifa.de/ontologies/..., not hsu-hh.de
    assert any(k.startswith("hsu-ifa.de/ontologies/") for k in cat)
    assert not any(k.startswith("hsu-hh.de/") for k in cat)
    # an example is a library file too; a namespace is not an IRI
    assert "ontologydesignpatterns.org/cp/examples/agentrole/ex1.owl" in cat
    assert "ontologydesignpatterns.org" not in cat
    # Paper & Repo patterns are attached files, in no library
    assert cat["w3.org/ns/ssn"] == "ssn"
    assert cat["ontologydesignpatterns.org/ont/dul/IOLite.owl"] == "IOLite"
    # DOS-DP files declare urn:unnamed:ontology#ont1, which names no pattern
    assert not any(k.startswith("urn:") for k in cat)


def test_in_pattern_library_is_exact_membership():
    assert in_pattern_library(AGENTROLE)
    assert in_pattern_library("https://www.ontologydesignpatterns.org/cp/owl/agentrole.owl#")
    assert not in_pattern_library(AGENTROLE + "#Agent")
    assert not in_pattern_library("http://www.ontologydesignpatterns.org/ont/framester/framester.owl")


# ------------------------------------------------- the re-check from the files

def make(tmp_path: Path, text: str, patterns: dict) -> Path:
    d = tmp_path / "github_dataset" / "onto"
    (d / "patterns").mkdir(parents=True)
    (d / "onto.ttl").write_text(text, encoding="utf-8")
    for name, body in patterns.items():
        (d / "patterns" / f"{name}.ttl").write_text(body, encoding="utf-8")
    return d


def test_the_recheck_from_the_files_finds_the_declared_pattern(tmp_path):
    # what audit_filters.verify_g2 needs to confirm a G2(a) removal
    d = make(tmp_path, ontology("https://ontologydesignpatterns.org/cp/owl/agentrole.owl", *REUSE),
             {"agentrole": PATTERN})

    assert pattern_copy_by_iri(d, catalogue={}) == (
        "agentrole", ["https://ontologydesignpatterns.org/cp/owl/agentrole.owl"])


def test_the_recheck_from_the_files_finds_no_pattern_for_a_namespace_neighbour(tmp_path):
    framester = "http://www.ontologydesignpatterns.org/ont/framester/framester.owl"
    d = make(tmp_path, ontology(framester, *REUSE), {"agentrole": PATTERN})

    assert pattern_copy_by_iri(d) == ("", [framester])


def test_the_library_namespaces_hold_every_manchester_and_is_odp_pattern_iri():
    # PATTERN_LIBRARY_NAMESPACES is evidence only (rq_stats: imports of a library
    # namespace). Up to v1.4.0 it named http://www.hsu-hh.de/aut/ontologies/ for
    # IS-ODP, a namespace no IS-ODP file declares (they declare hsu-ifa.de).
    # ODPA is not covered by design: its files also declare IRIs elsewhere.
    with open(PATTERN_CATALOGUE_CSV, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for source in ("ISODP", "MANCHESTER"):
        iris = [r["iri"] for r in rows if r["source"] == source]
        assert iris, source
        assert [i for i in iris if not i.startswith(PATTERN_LIBRARY_NAMESPACES)] == [], source


def test_the_gate_normalises_an_iri_as_the_catalogue_was_written():
    # MultiSource/pattern_files.py::norm_iri wrote the catalogue's norm_iri
    # column and gate.norm_iri looks IRIs up in it: the two copies must agree,
    # or G2(a) silently misses the IRIs where they differ.
    with open(PATTERN_CATALOGUE_CSV, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows
    assert [r["iri"] for r in rows if norm_iri(r["iri"]) != r["norm_iri"]] == []


def test_a_pattern_iri_is_found_whatever_the_case_of_its_host(tmp_path):
    # the host is case-insensitive; the path is not (DUL.owl != dul.owl above)
    rec = gate(tmp_path, ontology("http://www.OntologyDesignPatterns.ORG/cp/owl/agentrole.owl", *REUSE))

    assert rec.drop_reason == "G2_pattern_copy:declares_pattern_iri(agentrole)"


# ------------------------------------------ no placeholder IRI in the catalogue
#
# An exact match on a catalogued IRI drops an ontology as a pattern copy. A
# placeholder that editors write into ontologies nobody named (example.org,
# Protege's untitled-ontology-N, ...) would drop unrelated ontologies. Every
# current row is one library file's own IRI -- example.org/SoftwareRequirements
# and example.org/mmd/matlprop/mp-prop are the real IRIs of two ODPA patterns,
# .../template is the Template Instance pattern's -- so they stay, and a
# regenerated catalogue must not bring a bare placeholder in.

PLACEHOLDERS = (
    # example.org/.com/.net with no path, or a generic one
    re.compile(r"^https?://(www\.)?example\.(org|com|net)"
               r"(/(ontology|ontologies|onto|untitled|test)?(\.owl)?)?[#/]?$", re.I),
    re.compile(r"untitled-ontology-\d+", re.I),                       # Protege 4/5
    re.compile(r"^https?://(www\.)?owl-ontologies\.com/(Ontology\d+|unnamed)\.owl[#/]?$", re.I),  # Protege 3
    re.compile(r"/ontologies/\d{4}/\d{1,2}/Ontology\d+\.owl[#/]?$", re.I),  # Protege 4.0
    re.compile(r"^https?://(www\.)?co-ode\.org/ontologies/ont\.owl[#/]?$", re.I),
    re.compile(r"^https?://(localhost|127\.0\.0\.1)([:/]|$)", re.I),
)


def placeholder_iris(iris):
    return [i for i in iris if any(rx.search(i) for rx in PLACEHOLDERS)]


def test_the_placeholder_guard_recognises_editor_defaults():
    bad = ["http://example.org", "https://www.example.com/", "http://example.org/ontology#",
           "http://example.net/onto.owl",
           "http://www.semanticweb.org/someone/ontologies/2024/1/untitled-ontology-17",
           "http://www.owl-ontologies.com/Ontology1234567890.owl",
           "http://www.semanticweb.org/ontologies/2010/0/Ontology1263480389359.owl",
           "http://www.co-ode.org/ontologies/ont.owl", "http://localhost:8080/onto"]
    real = ["http://example.org/SoftwareRequirements", "http://example.org/mmd/matlprop/mp-prop",
            "http://ontologydesignpatterns.org/template", AGENTROLE,
            "http://www.semanticweb.org/hirtq/ontologies/2018/5/uip"]

    assert placeholder_iris(bad) == bad
    assert placeholder_iris(real) == []


def catalogue_rows():
    with open(PATTERN_CATALOGUE_CSV, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_the_catalogue_holds_no_placeholder_iri():
    rows = catalogue_rows()

    assert rows
    assert placeholder_iris(r["iri"] for r in rows) == []
    assert placeholder_iris("http://" + r["norm_iri"] for r in rows) == []


def test_the_example_and_template_rows_stay():
    # each names one library file; an exact match on one is evidence of copying
    cat = load_pattern_catalogue()
    for n in ("example.org/SoftwareRequirements", "example.org/mmd/matlprop/mp-prop",
              "ontologydesignpatterns.org/template",
              "dase.cs.wright.edu/ontologies/ComputationalEnvironment",
              "ontologydesignpatterns.org/cp/examples/eventprocessing/eventexample"):
        assert n in cat, n
    assert sum(1 for k in cat if k.startswith("ontologydesignpatterns.org/cp/examples/")) == 8


# ------------------------------------------------- what the gate reads of it

def test_the_gate_reads_only_the_normalised_iri_and_the_pattern(tmp_path):
    # n_library_files, iri, source and file document the catalogue; no gate rule
    # reads them, so changing them changes no verdict
    rows = catalogue_rows()
    two = tmp_path / "two_columns.csv"
    with two.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["norm_iri", "pattern"], lineterminator="\n")
        w.writeheader()
        w.writerows({"norm_iri": r["norm_iri"], "pattern": r["pattern"]} for r in rows)

    assert load_pattern_catalogue(two) == load_pattern_catalogue()
    assert len(load_pattern_catalogue()) == len(rows)


def test_every_source_of_the_catalogue_is_pinned():
    side = PATTERN_CATALOGUE_CSV.with_name("pattern_catalogue_sources.csv")
    with open(side, encoding="utf-8", newline="") as fh:
        sources = list(csv.DictReader(fh))
    rows = catalogue_rows()

    named = {s["source"]: s for s in sources}
    assert set(Counter(r["source"] for r in rows)) <= set(named)
    assert {"ODPA", "MANCHESTER", "DOSDP", "ISODP", "attached"} == set(named)
    for s in sources:
        assert s["version"].strip(), s["source"]
        assert re.fullmatch(r"[0-9a-f]{64}", s["files_sha256"]), s["source"]
        assert int(s["n_iris"]) == sum(1 for r in rows if r["source"] == s["source"]), s["source"]
    assert named["ODPA"]["version"] == "commit bab4d8293991cd5d0e0043f357abaeb8f119ece7"
    assert named["ISODP"]["version"] == "commit a5b202164f0fdce41b14d48c99b59ded8d82f1f0"
    # no row is counted from a corpus attachment any more
    assert "n_files" not in rows[0] and "n_library_files" in rows[0]
    assert all(r["n_library_files"] == "0" for r in rows if r["source"] == "attached")
    assert all(int(r["n_library_files"]) >= 1 for r in rows if r["source"] != "attached")
