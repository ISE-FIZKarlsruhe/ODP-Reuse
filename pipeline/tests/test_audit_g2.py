"""audit_filters.verify_g2 re-confirms every G2 removal from the files, G2(a) included.

Up to v1.4.0 verify_g2 read the declared ontology IRIs from the stripped graph,
where the owl:Ontology header is gone, so test (a) never fired: on the v2.0.0
release it called 141 of the 203 G2(a) removals DISPUTED. merge_harvest.py and
harvest.yml stop on DISPUTED, so the first harvest on top of v2.0.0 would have
failed. rebuild_release.py worked around it with its own copy of test (a); there
is now one implementation, which both call.

A row that records the test that removed it (MANIFEST.csv's self_match_reason)
is re-checked on that test alone, as rebuild_release.py's own re-check did: a
removal recorded as one test and confirmed by another is a disagreement to
inspect, not a confirmation. A row without a recorded test is re-checked on (a),
(b), (c) in the gate's order.
"""
from pathlib import Path

import audit_filters
import rebuild_release

PRE = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix ar: <http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl#> .
"""
AGENTROLE = "http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl"
PATTERN = PRE + f"<{AGENTROLE}> a owl:Ontology .\nar:Agent a owl:Class . ar:Role a owl:Class .\n"
HEADERLESS = PRE + "ar:Agent a owl:Class . ar:Role a owl:Class .\n"


def onto(iri: str) -> str:
    return (PRE + f"<{iri}> a owl:Ontology .\n"
            "ar:Agent a owl:Class .\n<http://ex.org/o#Mine> a owl:Class .\n")


def host(tmp_path: Path, text: str, pattern: str = PATTERN) -> Path:
    d = tmp_path / "github_dataset" / "o"
    (d / "patterns").mkdir(parents=True)
    (d / "o.ttl").write_text(text, encoding="utf-8")
    (d / "patterns" / "agentrole.ttl").write_text(pattern, encoding="utf-8")
    return d


def test_a_g2a_removal_is_reconfirmed_from_the_files(tmp_path):
    d = host(tmp_path, onto("https://ontologydesignpatterns.org/cp/owl/agentrole.owl"))

    v, ev = audit_filters.verify_g2(d, {"self_match_reason": "declares_pattern_iri"})

    assert (v, ev["test"], ev["evidence"]) == ("ok", "declares_pattern_iri", "agentrole")
    assert ev["declared_iris"] == "https://ontologydesignpatterns.org/cp/owl/agentrole.owl"


def test_an_ontology_on_the_pattern_portal_that_is_no_pattern_is_disputed(tmp_path):
    d = host(tmp_path, onto("http://www.ontologydesignpatterns.org/ont/framester/framester.owl"))

    v, ev = audit_filters.verify_g2(d, {})

    assert v == "DISPUTED"
    assert ev["declared_iris"] == "http://www.ontologydesignpatterns.org/ont/framester/framester.owl"


def test_the_byte_and_entity_tests_still_reconfirm_a_copy(tmp_path):
    same = host(tmp_path / "b", HEADERLESS, pattern=HEADERLESS)
    ents = host(tmp_path / "c", HEADERLESS + "\n# reordered copy\n", pattern=HEADERLESS)

    assert audit_filters.verify_g2(same, {})[1]["test"] == "identical_file"
    assert audit_filters.verify_g2(ents, {})[1]["test"] == "identical_entities"


def test_the_merge_audit_and_the_rebuild_audit_run_one_implementation(tmp_path, monkeypatch):
    d = host(tmp_path, onto(AGENTROLE))
    row = {"self_match_reason": "declares_pattern_iri", "drop_reason": "G2_pattern_copy"}
    calls = []
    monkeypatch.setattr(audit_filters, "verify_g2",
                        lambda d_, r_: calls.append(d_) or ("ok", {"test": "sentinel"}))

    got = rebuild_release.reverify("G2_pattern_copy", d, row, None, 1)

    assert got == ("ok", {"test": "sentinel"}) and calls == [d]


def test_a_row_is_reconfirmed_by_the_test_it_records(tmp_path):
    # declares the pattern's IRI AND has the pattern's entity set: (a) holds, but
    # the row records (c), so (c) is what is re-checked and reported
    text = (PRE + f"<{AGENTROLE}> a owl:Ontology .\n"
            "ar:Agent a owl:Class . ar:Role a owl:Class .\n# mine\n")
    d = host(tmp_path, text)

    v, ev = audit_filters.verify_g2(d, {"self_match_reason": "identical_entities"})

    assert (v, ev["test"]) == ("ok", "identical_entities")


def test_a_recorded_test_that_no_longer_holds_is_disputed_even_if_another_does(tmp_path):
    # byte-identical to its pattern, so (b) holds; but the row says (a), and the
    # file declares no ontology IRI at all
    d = host(tmp_path, HEADERLESS, pattern=HEADERLESS)

    v, ev = audit_filters.verify_g2(d, {"self_match_reason": "declares_pattern_iri"})

    assert v == "DISPUTED" and ev["test"] == ""
    assert "declares_pattern_iri" in ev["evidence"] and "identical_file" in ev["evidence"]
