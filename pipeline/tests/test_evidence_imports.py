"""evidence_imports.py: owl:imports and full-library matches, recorded as evidence.

Neither changes a verdict (review item M5; the authors chose to measure, not to
change the gate). The script reads the corpus with the gate's own code, so its
entity sets must replicate the MANIFEST; it names a pattern by the library file
that DECLARES the pattern's IRI (the v2.0.0 attachment rule), and it counts a
full-library match only through an entity in the pattern's OWN namespace.

The fixture library mirrors the four cases the investigation found in v1.4.0:
  * ex1.owl, the ODPA example that imports agentrole.owl, attached as "agentrole";
  * bag.owl, which imports collectionentity.owl, attached as "collectionentity";
  * countingas.owl, whose entities are mostly situation.owl's (its modal
    namespace is situation's, but only countingas.owl#CountingAs is its own);
  * a datatype (xsd:dateTime) shared with a pattern, which is not an entity.
"""
import csv
import logging
import shutil
from pathlib import Path

import pytest

import evidence_imports as ev
from odpqual import gate
from odpqual.gate import analyse_ontology, apply_gate

PRE = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix ar: <http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl#> .
@prefix ce: <http://www.ontologydesignpatterns.org/cp/owl/collectionentity.owl#> .
@prefix bag: <http://www.ontologydesignpatterns.org/cp/owl/bag.owl#> .
@prefix sit: <http://www.ontologydesignpatterns.org/cp/owl/situation.owl#> .
@prefix ca: <http://www.ontologydesignpatterns.org/cp/owl/countingas.owl#> .
@prefix cl: <http://www.ontologydesignpatterns.org/cp/owl/classification.owl#> .
@prefix o: <http://ex.org/o#> .
@prefix time: <http://www.w3.org/2006/time#> .
@prefix pt: <http://ex.org/patterns/time#> .
"""
CP = "http://www.ontologydesignpatterns.org/cp/owl/"
AGENTROLE = CP + "agentrole.owl"
EX1 = "http://www.ontologydesignpatterns.org/cp/examples/agentrole/ex1.owl"
CPANN = "http://www.ontologydesignpatterns.org/schemas/cpannotationschema.owl"
COLLECTIONENTITY = CP + "collectionentity.owl"
BAG = CP + "bag.owl"
SITUATION = CP + "situation.owl"
COUNTINGAS = CP + "countingas.owl"
TIME = "http://ex.org/patterns/time.owl"
AONLY = "http://ex.org/aonly.owl"
BONLY = "http://ex.org/bonly.owl"


def onto(iri: str, body: str, imports=()) -> str:
    head = ""
    if iri:
        head = f"<{iri}> a owl:Ontology" + "".join(f" ; owl:imports <{i}>" for i in imports) + " .\n"
    return PRE + head + body


LIBRARY = {
    "AgentRole/agentrole.ttl": onto(AGENTROLE, """
ar:Agent a owl:Class . ar:Role a owl:Class .
ar:hasRole a owl:ObjectProperty ; rdfs:domain ar:Agent ; rdfs:range ar:Role .
"""),
    # the ODPA example: imports agentrole, declares no entity of its own
    "AgentRole/ex1.ttl": onto(EX1, "<http://ex.org/ex1#Mary> a ar:Agent .\n",
                              imports=(AGENTROLE, CPANN)),
    "Place/cpannotationschema.ttl": onto(CPANN, """
<http://www.ontologydesignpatterns.org/schemas/cpannotationschema.owl#hasIntent> a owl:AnnotationProperty .
"""),
    "CollectionEntity/collectionentity.ttl": onto(COLLECTIONENTITY, """
ce:Collection a owl:Class . ce:hasMember a owl:ObjectProperty ; rdfs:domain ce:Collection .
"""),
    # imports collectionentity and refers to its Collection class
    "Bag/bag.ttl": onto(BAG, "bag:Bag a owl:Class ; rdfs:subClassOf ce:Collection .\n",
                        imports=(COLLECTIONENTITY, CPANN)),
    "Situation/situation.ttl": onto(SITUATION, """
sit:Situation a owl:Class .
sit:isSettingFor a owl:ObjectProperty ; rdfs:domain sit:Situation .
sit:hasTime a owl:DatatypeProperty ; rdfs:domain sit:Situation ; rdfs:range xsd:dateTime .
"""),
    # four WIDE entities: one in its own namespace, two of situation's, one of classification's
    "CountingAs/countingas.ttl": onto(COUNTINGAS, """
ca:CountingAs a owl:Class ; rdfs:subClassOf sit:Situation ,
    [ a owl:Restriction ; owl:onProperty sit:isSettingFor ; owl:someValuesFrom cl:Concept ] .
""", imports=(SITUATION, CP + "classification.owl")),
    # like ecareathome's patterns/time.owl: its classes are in pt: (not under its IRI) and
    # it mostly refers to OWL-Time, so OWL-Time is its modal WIDE namespace but not its own
    "Time/time.ttl": onto(TIME, """
pt:TimeSlot a owl:Class ; rdfs:subClassOf time:Interval .
pt:Schedule a owl:Class .
time:Instant a owl:Class .
pt:TimeSlot rdfs:subClassOf [ a owl:Restriction ; owl:onProperty time:hasBeginning ; owl:someValuesFrom time:Instant ] ,
    [ a owl:Restriction ; owl:onProperty time:hasEnd ; owl:someValuesFrom time:Instant ] .
"""),
}

MAIN = """
o:Mine a owl:Class .
o:Person a owl:Class ; rdfs:subClassOf ar:Agent .
o:Team a owl:Class ; rdfs:subClassOf ce:Collection .
"""

# ontology id -> (main file text, {attached stem: library file it is a copy of})
CORPUS = {
    # the v1.4.0 attachment: ex1 stands in for agentrole, bag for collectionentity
    "o_mislabel": (onto("http://ex.org/o_mislabel", MAIN, imports=(AGENTROLE,)),
                   {"agentrole": "AgentRole/ex1.ttl", "collectionentity": "Bag/bag.ttl"}),
    # the v2.0.0 attachment: the file that declares the searched IRI
    "o_fixed": (onto("http://ex.org/o_fixed", MAIN, imports=(AGENTROLE, BONLY)),
                {"agentrole": "AgentRole/agentrole.ttl",
                 "collectionentity": "CollectionEntity/collectionentity.ttl"}),
    # reuses situation (and only shares sit:Situation with countingas), and a datatype
    "o_sit": (onto("http://ex.org/o_sit", """
o:Mine a owl:Class .
o:Event a owl:Class ; rdfs:subClassOf sit:Situation , time:Interval , <http://ex.org/aonly.owl#Thing> .
o:at a owl:DatatypeProperty ; rdfs:range xsd:dateTime .
""", imports=("https://ontologydesignpatterns.org/cp/owl/situation.owl#",
              CP + "Situation.owl")),
              {}),
    # imports a pattern, shares no entity with any pattern: a G5 removal
    "o_import_only": (onto("http://ex.org/o_import_only", "o:Mine a owl:Class .\n",
                           imports=(COLLECTIONENTITY, "http://ex.org/other")),
                      {"collectionentity": "CollectionEntity/collectionentity.ttl"}),
}

# attached patterns no library file declares (like CEON's actorODP, IOLite): {ontology id: {stem: text}}
ATTACHED_ONLY = {"o_fixed": {"aonly": onto(AONLY, f"<{AONLY}#Thing> a owl:Class .")},
                 "o_import_only": {"bonly": onto(BONLY, f"<{BONLY}#Other> a owl:Class .")}}

LABEL_IRIS = [("agentrole", AGENTROLE), ("collectionentity", COLLECTIONENTITY)]


def build(tmp_path: Path) -> dict:
    """Write library, corpus, a MANIFEST made by the real gate, views and label IRIs."""
    lib = tmp_path / "lib" / "ODPA"
    for rel, text in LIBRARY.items():
        (lib / rel).parent.mkdir(parents=True, exist_ok=True)
        (lib / rel).write_text(text, encoding="utf-8")
    corpus = tmp_path / "corpus"
    records = []
    for oid, (text, attached) in CORPUS.items():
        d = corpus / "github" / oid
        (d / "patterns").mkdir(parents=True)
        (d / f"{oid}.ttl").write_text(text, encoding="utf-8")
        for stem, rel in attached.items():
            shutil.copyfile(lib / rel, d / "patterns" / f"{stem}.ttl")
        for stem, text_ in ATTACHED_ONLY.get(oid, {}).items():
            (d / "patterns" / f"{stem}.ttl").write_text(text_, encoding="utf-8")
        records.append(analyse_ontology(d, "github", pattern_catalogue={}))
    rows = [r.csv_row() for r in apply_gate(records)]
    manifest = tmp_path / "MANIFEST.csv"
    with manifest.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    views = tmp_path / "views" / "github-reuse"
    views.mkdir(parents=True)
    pairs = [("o_mislabel", "collectionentity", 2, 1), ("o_fixed", "agentrole", 3, 1),
             ("o_fixed", "collectionentity", 2, 1)]
    with (views / "pairs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ontology_id", "ontology_dir", "pattern", "pattern_file", "n_pattern_entities",
                    "n_reused_entities", "coverage_pct", "complete_reuse", "n_label_entities"])
        for oid, stem, n_pat, n_reused in pairs:
            w.writerow([oid, f"../../corpus/github/{oid}", stem,
                        f"../../corpus/github/{oid}/patterns/{stem}.ttl", n_pat, n_reused,
                        round(100 * n_reused / n_pat, 2), 0, 0])
    labels = tmp_path / "results.csv"
    with labels.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "pattern_label", "pattern_iri", "url", "match_label"])
        w.writerows(["github", lab, iri, "https://github.com/x/y/blob/0/z.owl", "x/y"] for lab, iri in LABEL_IRIS)
    with manifest.open(encoding="utf-8", newline="") as fh:
        written = {r["ontology_id"]: r for r in csv.DictReader(fh)}
    return {"corpus": corpus, "manifest": manifest, "lib": lib, "views": tmp_path / "views",
            "labels": labels, "rows": written}


def run(tmp_path: Path, fx: dict, *extra) -> dict:
    out = tmp_path / "out"
    rc = ev.main(["--corpus", str(fx["corpus"]), "--manifest", str(fx["manifest"]),
                  "--library", f"ODPA={fx['lib']}", "--views", str(fx["views"]),
                  "--label-iris", str(fx["labels"]), "--out", str(out), "--workers", "1", *extra])
    assert rc == 0
    tables = {}
    for name in ("imports", "fulllib_pairs", "pairs_evidence", "ontology_flags"):
        with (out / f"{name}.csv").open(encoding="utf-8", newline="") as fh:
            tables[name] = list(csv.DictReader(fh))
    return tables


@pytest.fixture()
def built(tmp_path):
    fx = build(tmp_path)
    return fx, run(tmp_path, fx)


def by(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


# ------------------------------------------------------------- replication

def test_the_fixture_manifest_has_the_verdicts_the_cases_need(built):
    fx, _ = built
    assert fx["rows"]["o_fixed"]["drop_reason"] == ""
    assert fx["rows"]["o_mislabel"]["drop_reason"] == ""
    assert fx["rows"]["o_sit"]["drop_reason"].startswith("G5_has_gt")
    assert fx["rows"]["o_import_only"]["drop_reason"].startswith("G5_has_gt")


def test_entity_sets_replicate_the_manifest(built):
    fx, t = built
    flags = {r["ontology_id"]: r for r in t["ontology_flags"]}
    assert set(flags) == set(CORPUS)
    for oid, m in fx["rows"].items():
        assert flags[oid]["n_entities_wide"] == m["n_entities_wide"]
        assert flags[oid]["manifest_n_entities_wide"] == m["n_entities_wide"]
        assert flags[oid]["n_gt_patterns"] == m["n_gt_patterns"]


def test_a_manifest_the_corpus_does_not_replicate_is_reported(tmp_path):
    fx = build(tmp_path)
    rows = list(csv.DictReader(fx["manifest"].open(encoding="utf-8", newline="")))
    for r in rows:
        if r["ontology_id"] == "o_fixed":
            r["n_entities_wide"] = str(int(r["n_entities_wide"]) + 1)
    with fx["manifest"].open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    run(tmp_path, fx)

    summary = ev.read_summary(tmp_path / "out")
    assert summary["replication"]["n_entities_wide_mismatch"] == ["github/o_fixed"]
    assert summary["replication"]["n_gt_patterns_mismatch"] == []


# ------------------------------------------------------------- norm_iri

def test_imports_match_pattern_iris_after_normalisation_but_keep_path_case(built):
    _, t = built
    imp = {r["imported_iri"]: r for r in by(t["imports"], ontology_id="o_sit")}

    norm = imp["https://ontologydesignpatterns.org/cp/owl/situation.owl#"]
    assert norm["match"] == "normalised"
    assert norm["pattern_iri"] == SITUATION
    # the path keeps its case: Situation.owl is not situation.owl
    assert imp[CP + "Situation.owl"]["match"] == ""
    assert imp[CP + "Situation.owl"]["pattern_identity"] == ""
    exact = by(t["imports"], ontology_id="o_fixed", imported_iri=AGENTROLE)[0]
    assert exact["match"] == "exact"


def test_an_import_written_relative_to_the_file_names_no_machine_path(tmp_path):
    # rdflib resolves <lib/Situation.owl> against the file's location; a v1.4.0
    # run wrote file:///C:/tmp/v140/corpus/github/... into imports.csv
    fx = build(tmp_path)
    main = fx["corpus"] / "github" / "o_sit" / "o_sit.ttl"
    main.write_text(main.read_text(encoding="utf-8").replace(f"<{CP}Situation.owl>", "<lib/Situation.owl>"),
                    encoding="utf-8")

    t = run(tmp_path, fx)

    assert {r["imported_iri"] for r in by(t["imports"], ontology_id="o_sit")} == \
        {"https://ontologydesignpatterns.org/cp/owl/situation.owl#", "github/o_sit/lib/Situation.owl"}
    machine = {str(tmp_path), tmp_path.as_posix(), tmp_path.as_uri(), "file:"}
    for name in ("imports", "fulllib_pairs", "pairs_evidence", "ontology_flags", "catalogue"):
        text = (tmp_path / "out" / f"{name}.csv").read_text(encoding="utf-8")
        assert [m for m in machine if m in text] == [], name


def test_norm_iri_is_the_gates():
    # one normalisation for G2(a), the catalogue and this evidence, not a third copy
    assert ev.norm_iri is gate.norm_iri
    assert ev.norm_iri("HTTPS://WWW.OntologyDesignPatterns.org/cp/owl/DUL.owl#") == \
        "ontologydesignpatterns.org/cp/owl/DUL.owl"


# ------------------------------------------------------------- own namespace

def test_own_entities_are_in_the_patterns_own_namespace_not_its_modal_one():
    ents = {COUNTINGAS + "#CountingAs", SITUATION + "#Situation", SITUATION + "#isSettingFor",
            CP + "classification.owl#Concept"}
    others = {ev.norm_iri(SITUATION), ev.norm_iri(CP + "classification.owl")}

    assert ev.own_entities(ents, {ev.norm_iri(COUNTINGAS)}, others) == {COUNTINGAS + "#CountingAs"}


def test_the_fallback_namespace_counts_unless_it_is_another_patterns_iri():
    ents = {"http://ex.org/p/A", "http://ex.org/p/B", SITUATION + "#Situation"}
    a_b = {"http://ex.org/p/A", "http://ex.org/p/B"}

    assert ev.own_entities(ents, {"ex.org/pattern.owl"}, set(), "http://ex.org/p/") == a_b
    assert ev.own_entities(ents, {"ex.org/pattern.owl"}, {"ex.org/p"}, "http://ex.org/p/") == set()
    assert ev.own_entities(ents, {"ex.org/pattern.owl"}, set(), "") == set()    # no fallback given


def test_the_fallback_namespace_is_the_modal_declared_one_and_never_a_vocabulary_root(tmp_path):
    # patternstats' own_ns: declared classes and properties, OWL-Time and the like skipped
    f = tmp_path / "time.ttl"
    f.write_text(LIBRARY["Time/time.ttl"], encoding="utf-8")
    assert ev.read_rdf(f)["fallback_ns"] == "http://ex.org/patterns/time#"

    f.write_text(onto(TIME, "time:Instant a owl:Class . time:Interval a owl:Class ." + chr(10)), encoding="utf-8")
    assert ev.read_rdf(f)["fallback_ns"] == TIME + "#"


def test_the_catalogue_lists_every_identity_the_tables_refer_to(built, tmp_path):
    _, t = built
    with (tmp_path / "out" / "catalogue.csv").open(encoding="utf-8", newline="") as fh:
        cat = {r["pattern_identity"]: r for r in csv.DictReader(fh)}

    used = {r["pattern_identity"] for r in t["imports"] + t["fulllib_pairs"] if r["pattern_identity"]}
    assert used <= set(cat)
    assert cat["ODPA|ontologydesignpatterns.org/cp/owl/countingas.owl"]["n_own_entities"] == "1"
    assert (cat["ATTACHED|ex.org/aonly.owl"]["library"], cat["ATTACHED|ex.org/aonly.owl"]["iris"]) ==         ("ATTACHED", "ex.org/aonly.owl")


def test_attached_only_patterns_are_read_from_every_row_not_only_the_analysed_ones(tmp_path):
    fx = build(tmp_path)
    t = run(tmp_path, fx, "--verdicts", "KEPT")       # o_import_only, which holds bonly, is G5

    imp = by(t["imports"], ontology_id="o_fixed", imported_iri=BONLY)[0]
    assert (imp["pattern_identity"], imp["pattern_category"]) == ("ATTACHED|ex.org/bonly.owl", "attached-only")
    assert imp["is_attached"] == "0"


def test_an_attached_only_pattern_is_catalogued_but_makes_no_full_library_pair(built):
    _, t = built
    # o_sit uses o_fixed's attached-only pattern's own class: evidence of nothing in the libraries
    assert by(t["fulllib_pairs"], ontology_id="o_sit", pattern_iri=AONLY) == []
    assert by(t["fulllib_pairs"], library="ATTACHED") == []


def test_a_vocabulary_a_pattern_merely_uses_does_not_make_a_full_library_match(built):
    _, t = built
    # o_sit uses time:Interval, as the time pattern does; the pattern's own classes are pt:
    assert by(t["fulllib_pairs"], ontology_id="o_sit", pattern_iri=TIME) == []


def test_sharing_only_an_imported_patterns_entity_is_no_full_library_match(built):
    _, t = built
    extra = {r["pattern_iri"]: r for r in by(t["fulllib_pairs"], ontology_id="o_sit")}

    # o_sit shares sit:Situation with situation (its own) and with countingas (not its own)
    assert set(extra) == {SITUATION}
    assert extra[SITUATION]["n_overlap_own_ns"] == "1"
    assert extra[SITUATION]["kind"] == "new"
    assert extra[SITUATION]["imported"] == "1"


def test_a_shared_datatype_is_not_an_overlap(built):
    _, t = built
    # o_sit and situation both use xsd:dateTime as a range: not an entity, so the
    # overlap is sit:Situation alone
    row = by(t["fulllib_pairs"], ontology_id="o_sit", pattern_iri=SITUATION)[0]
    assert row["n_overlap_wide"] == "1"


# ------------------------------------------------------------- ex1 and bag

def test_ex1_attached_as_agentrole_is_flagged_and_agentrole_found_in_the_library(built):
    _, t = built
    imp = by(t["imports"], ontology_id="o_mislabel", imported_iri=AGENTROLE)[0]
    assert imp["pattern_iri"] == AGENTROLE
    assert imp["is_attached"] == "0"          # patterns/agentrole.ttl is really ex1
    assert imp["n_overlap_own_ns"] == "1"

    extra = {r["pattern_iri"]: r for r in by(t["fulllib_pairs"], ontology_id="o_mislabel")}
    assert extra[AGENTROLE]["kind"] == "repair"
    assert extra[AGENTROLE]["imported"] == "1"


def test_bag_attached_as_collectionentity_does_not_match_its_label(built):
    _, t = built
    pair = by(t["pairs_evidence"], ontology_id="o_mislabel", pattern="collectionentity")[0]

    assert pair["file_ontology_iri"] == BAG
    assert pair["label_iri"] == COLLECTIONENTITY
    assert pair["label_matches_file"] == "0"
    # the overlap is collectionentity's Collection, which bag only refers to
    assert pair["n_reused_entities"] == "1"
    assert pair["n_reused_own_ns"] == "0"
    extra = {r["pattern_iri"]: r for r in by(t["fulllib_pairs"], ontology_id="o_mislabel")}
    assert extra[COLLECTIONENTITY]["kind"] == "repair"


def test_with_the_declaring_file_attached_every_label_matches_its_file(built):
    _, t = built
    fixed = by(t["pairs_evidence"], ontology_id="o_fixed")

    assert {r["pattern"] for r in fixed} == {"agentrole", "collectionentity"}
    assert all(r["label_matches_file"] == "1" for r in fixed)
    agentrole = by(fixed, pattern="agentrole")[0]
    assert agentrole["imported"] == "1"
    assert agentrole["evidence"] == "iri+imports"
    assert by(fixed, pattern="collectionentity")[0]["evidence"] == "iri"
    assert by(t["fulllib_pairs"], ontology_id="o_fixed") == []
    imp = by(t["imports"], ontology_id="o_fixed", imported_iri=AGENTROLE)[0]
    assert imp["is_attached"] == "1" and imp["is_released_pair"] == "1"


def test_the_searched_iri_is_the_rows_own_when_two_iris_share_a_label(tmp_path):
    # "situation" names ODPA's situation.owl and smartenvironment's: a row found for one
    # but given the other's file must not pass the check because the label is shared
    smartenv = "https://w3id.org/smartenvironment/patterns/situation.owl"
    fx = build(tmp_path)
    shutil.copyfile(fx["lib"] / "Situation" / "situation.ttl",
                    fx["corpus"] / "github" / "o_fixed" / "patterns" / "situation.ttl")
    with (fx["views"] / "github-reuse" / "pairs.csv").open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(["o_fixed", "../../corpus/github/o_fixed", "situation",
                                 "../../corpus/github/o_fixed/patterns/situation.ttl", 3, 0, 0, 0, 0])
    with fx["labels"].open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)        # the builder's folder: <owner_repo>_<file stem>
        w.writerow(["github", "situation", smartenv, "https://github.com/o/r/blob/0/fixed.owl", "o"])
        w.writerow(["github", "situation", SITUATION, "https://github.com/p/r/blob/0/other.owl", "p"])

    t = run(tmp_path, fx)

    pair = by(t["pairs_evidence"], ontology_id="o_fixed", pattern="situation")[0]
    assert (pair["label_iri"], pair["file_ontology_iri"], pair["label_matches_file"]) == (
        smartenv, SITUATION, "0")
    # a row the label sources do not name keeps every IRI searched under its label
    assert by(t["pairs_evidence"], ontology_id="o_fixed", pattern="agentrole")[0]["label_iri"] == AGENTROLE


def test_every_released_pair_has_a_row_even_when_its_ontology_is_only_header_scanned(tmp_path):
    # v1.4.0: the seven OBO giants and cco are too large to parse; their 721 released
    # pairs must still be keyed in pairs_evidence, with the entity counts left blank
    fx = build(tmp_path)

    t = run(tmp_path, fx, "--max-mb", "0.00001")

    assert {r["status"] for r in t["ontology_flags"]} == {"header_scan"}
    rows = {(r["ontology_id"], r["pattern"]): r for r in t["pairs_evidence"]}
    assert set(rows) == {("o_mislabel", "collectionentity"), ("o_fixed", "agentrole"),
                         ("o_fixed", "collectionentity")}
    for r in rows.values():
        assert (r["n_reused_entities"], r["n_reused_own_ns"]) == ("", "")
    agentrole = rows[("o_fixed", "agentrole")]           # the imports come from the header
    assert (agentrole["file_ontology_iri"], agentrole["label_matches_file"]) == (AGENTROLE, "1")
    assert (agentrole["imported"], agentrole["evidence"]) == ("1", "iri+imports")
    assert rows[("o_mislabel", "collectionentity")]["label_matches_file"] == "0"
    summary = ev.read_summary(tmp_path / "out")
    assert summary["replication"]["pairs_compared"] == 0


def test_a_released_pair_whose_pattern_file_is_missing_is_reported(tmp_path):
    fx = build(tmp_path)
    (fx["corpus"] / "github" / "o_fixed" / "patterns" / "collectionentity.ttl").unlink()

    t = run(tmp_path, fx)

    assert by(t["pairs_evidence"], ontology_id="o_fixed", pattern="collectionentity") == []
    summary = ev.read_summary(tmp_path / "out")
    assert summary["replication"]["pairs_without_pattern_file"] == ["github/o_fixed/collectionentity"]


# ------------------------------------------------------------- G5 removals

def test_a_g5_removal_that_imports_a_pattern_is_recorded_without_overlap(built):
    _, t = built
    imp = {r["imported_iri"]: r for r in by(t["imports"], ontology_id="o_import_only")}

    assert imp[COLLECTIONENTITY]["verdict"] == "G5_has_gt"
    assert imp[COLLECTIONENTITY]["is_attached"] == "1"
    assert imp[COLLECTIONENTITY]["n_overlap_wide"] == "0"
    assert imp["http://ex.org/other"]["pattern_identity"] == ""
    flags = by(t["ontology_flags"], ontology_id="o_import_only")[0]
    assert flags["n_imports"] == "2"
    assert flags["imports_pattern"] == "1"
    assert flags["imports_attached_pattern"] == "1"


def test_no_kept_or_g5_ontology_of_the_fixture_is_a_pattern_copy(built):
    _, t = built
    for r in t["ontology_flags"]:
        assert r["declares_pattern_iri"] == "0"
        assert r["byte_identical_to_library"] == "0"


def test_an_ontology_declaring_a_pattern_iri_is_flagged(tmp_path):
    fx = build(tmp_path)
    d = fx["corpus"] / "github" / "o_sit"
    text = (d / "o_sit.ttl").read_text(encoding="utf-8").replace("<http://ex.org/o_sit>", f"<{SITUATION}>")
    (d / "o_sit.ttl").write_text(text, encoding="utf-8")

    t = run(tmp_path, fx)

    flags = by(t["ontology_flags"], ontology_id="o_sit")[0]
    assert flags["declares_pattern_iri"] == "1"
    assert by(t["imports"], ontology_id="o_sit")[0]["ontology_is_pattern_copy"] == "1"


@pytest.mark.parametrize("label", ["Agent Role", "agentrole", "o'brien/a b", "__x__", "", "café/r", "a//b"])
def test_label_folders_are_sanitised_as_the_builder_does(label, monkeypatch):
    # the results.csv label IRIs are keyed by the builder's sanitised pattern label
    pytest.importorskip("requests")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "MultiSource"))
    import build_github_dataset as bgd

    assert ev.sanitize_label(label) == bgd.sanitize_label(label)


def test_rdflib_warnings_about_ill_typed_literals_stay_out_of_the_log(tmp_path, caplog):
    # a v1.4.0 run logged 70 such tracebacks ("se-place"^^xsd:date); the literal is no entity
    f = tmp_path / "bad.ttl"
    f.write_text(PRE + 'o:x a owl:Class ; rdfs:comment "se-place"^^xsd:date .' + chr(10), encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        info = ev.read_rdf(f)

    assert info["status"] == "ok"
    assert [r.getMessage()[:40] for r in caplog.records if r.name.startswith("rdflib")] == []


def test_every_output_ends_its_lines_with_lf_on_every_os(tmp_path):
    # the tables are written with "\n"; summary.json must not take the OS's line end
    fx = build(tmp_path)
    run(tmp_path, fx)
    for f in sorted((tmp_path / "out").iterdir()):
        assert b"\r\n" not in f.read_bytes(), f.name


def test_the_summary_records_the_environment_it_ran_in(tmp_path):
    # rdflib, pyparsing and the libexpat beneath rdflib decide what a file
    # parses to; the release README states the versions evidence/ was computed
    # with only from this record, the one rebuild_release.py writes for the tables
    import verify_reproduction
    fx = build(tmp_path)
    run(tmp_path, fx)

    summary = ev.read_summary(tmp_path / "out")
    assert summary["environment"] == verify_reproduction.build_environment()
    assert set(summary["environment"]) >= {"python", "rdflib", "pyparsing", "libexpat", "html5rdf"}
