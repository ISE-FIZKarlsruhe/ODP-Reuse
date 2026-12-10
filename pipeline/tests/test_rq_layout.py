"""run_rq_stats on the release layout: <corpus>/<dataset>/<ontology_id>/.

A tiny corpus built in tmp_path. One GitHub ontology reuses two patterns that
share a relation (the DOS-DP situation in miniature): the host restricts that
relation three times, which v1.x counted once per pattern (6) and which must now
be counted once per ontology (3).
"""
import csv
import json

import pytest

import run_rq_stats
from odpstats.forms import forms_table, unit_column
from odpstats.rq_stats import analyse

PFX = """@prefix p: <http://pat.example/p#> .
@prefix q: <http://pat.example/q#> .
@prefix h: <http://host.example/h#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""

HOST = PFX + """
<http://host.example/h> a owl:Ontology ; owl:imports <https://pat.example/pa.owl> .
h:A a owl:Class ; rdfs:subClassOf p:Agent .
h:B a owl:Class ; rdfs:subClassOf [ a owl:Restriction ; owl:onProperty p:rel ; owl:someValuesFrom h:A ] .
h:C a owl:Class ; rdfs:subClassOf [ a owl:Restriction ; owl:onProperty p:rel ; owl:someValuesFrom h:B ] .
h:D a owl:Class ; rdfs:subClassOf [ a owl:Restriction ; owl:onProperty p:rel ; owl:someValuesFrom h:C ] .
p:Agent a owl:Class .
p:rel a owl:ObjectProperty .
"""
PA = PFX + """
<http://pat.example/pa.owl> a owl:Ontology .
p:Agent a owl:Class . p:Person a owl:Class ; rdfs:subClassOf p:Agent .
p:rel a owl:ObjectProperty .
"""
PB = PFX + """
<http://pat.example/pb.owl> a owl:Ontology .
p:rel a owl:ObjectProperty . q:Thing2 a owl:Class .
"""
OTHER = PFX + "h:X a owl:Class ; rdfs:subClassOf p:Agent .\n"

P = "http://pat.example/p#"


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def manifest(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["ontology_id", "dataset", "path", "drop_reason"])
        w.writeheader()
        for oid, ds, drop in rows:
            w.writerow({"ontology_id": oid, "dataset": ds, "path": "unused", "drop_reason": drop})
    return path


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    write(root / "github" / "onto1" / "onto1.ttl", HOST)
    write(root / "github" / "onto1" / "patterns" / "pa.ttl", PA)
    write(root / "github" / "onto1" / "patterns" / "pb.ttl", PB)
    write(root / "github" / "onto2" / "onto2.ttl", OTHER)
    write(root / "github" / "onto2" / "patterns" / "pa.ttl", PA)
    # the legacy layout must not be read any more
    write(tmp_path / "corpus" / "github_dataset" / "onto9" / "onto9.ttl", OTHER)
    return root


def man(tmp_path, extra=()):
    return manifest(tmp_path / "MANIFEST.csv", [
        ("onto1", "github", ""),
        ("onto2", "github", "G5_has_gt:no_pattern_overlap"),
        *extra,
    ])


def test_analyse_reads_the_release_layout_gated_rows_only(tmp_path, corpus):
    res = analyse(man(tmp_path), corpus)

    assert [o["ontology"] for o in res["per_onto"]] == ["onto1"]
    assert res["skipped"] == []
    assert sorted(p["pattern"] for p in res["pairs"]) == ["pa", "pb"]


def test_missing_directory_is_recorded_not_skipped_silently(tmp_path, corpus):
    res = analyse(man(tmp_path, [("ghost", "github", "")]), corpus)

    assert [(s["ontology"], s["reason"]) for s in res["skipped"]] == [("ghost", "missing_dir")]


def test_pairs_carry_coverage_and_imports(tmp_path, corpus):
    res = analyse(man(tmp_path), corpus)
    pairs = {p["pattern"]: p for p in res["pairs"]}

    # pa: {Agent, Person, rel}, host has Agent and rel; pb: {rel, Thing2}
    assert (pairs["pa"]["n_pattern_entities"], pairs["pa"]["n_reused"],
            pairs["pa"]["coverage_pct"]) == (3, 2, 66.67)
    assert (pairs["pb"]["n_reused"], pairs["pb"]["coverage_pct"]) == (1, 50.0)
    # the host imports https://pat.example/pa.owl, which pa declares (as http)
    assert (pairs["pa"]["imports_pattern"], pairs["pb"]["imports_pattern"]) == (1, 0)
    assert pairs["pa"]["pattern_has_iri"] == 1


def test_relation_shared_by_two_patterns_is_counted_once_per_ontology(tmp_path, corpus):
    res = analyse(man(tmp_path), corpus)
    (onto,) = res["per_onto"]

    # three host restrictions on p:rel; v1.x counted 3 for pa plus 3 for pb
    assert onto["occ_in_restriction"] == 3
    assert (onto["occ_direct"], onto["occ_subclass_of_pattern"]) == (2, 1)
    # one unit per (ontology, entity): Agent and rel, rel listed under both patterns
    assert sorted((u["pattern"], u["entity"]) for u in res["units"]) == [
        ("pa", P + "Agent"), ("pa", P + "rel"), ("pb", P + "rel")]
    t = {r["form"]: r for r in forms_table(res["units"])}
    assert (t["in_restriction"]["n_units"], t["in_restriction"]["n_units_with_form"],
            t["subclass_of_pattern"]["n_units_with_form"]) == (2, 1, 1)


def test_beyond_pattern_uses_the_union_of_reused_patterns(tmp_path, corpus):
    res = analyse(man(tmp_path), corpus)
    (onto,) = res["per_onto"]

    # host WIDE set: h:A h:B h:C h:D p:Agent p:rel; reused: p:Agent p:rel
    assert (onto["n_entities"], onto["n_reused_entities"], onto["n_own_entities"],
            onto["beyond_pattern_pct"]) == (6, 2, 4, 66.67)
    assert (onto["n_C"], onto["added_C"], onto["n_OP"], onto["added_OP"]) == (5, 4, 1, 0)
    assert (onto["n_patterns_reused"], onto["n_imports"]) == (2, 1)


def test_cli_defaults_to_gated_and_writes_tables_and_summary(tmp_path, corpus):
    out = tmp_path / "out"

    rc = run_rq_stats.main(["--manifest", str(man(tmp_path)), "--corpus", str(corpus),
                            "--out", str(out)])

    assert rc == 0
    for name in ("pairs.csv", "per_ontology.csv", "rq2_entity_forms.csv",
                 "rq2_forms.csv", "rq2_imports.csv", "rq2_occurrences.csv",
                 "coverage.csv", "beyond_pattern.csv", "rq1_extent.csv",
                 "rq1_top_patterns.csv", "skipped.csv", "summary.json"):
        assert (out / name).is_file(), name
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["meta"]["population"] == "gated"
    assert s["counts"]["github"] == {"n_manifest_rows": 1, "n_analysed": 1, "n_skipped": 0}
    assert s["rq2_forms"]["github"]["forms"]["in_restriction"]["micro_pct"] == 50.0
    assert s["rq2_imports"]["github"]["n_reused_pairs_importing_pattern"] == 1
    assert s["rq1"]["github"]["onto_reuse"] == 1
    assert s["beyond_pattern"]["github"]["mean_beyond_pattern_pct"] == 66.67


def test_cli_fails_loudly_when_a_gated_row_cannot_be_analysed(tmp_path, corpus):
    out = tmp_path / "out"

    rc = run_rq_stats.main(["--manifest", str(man(tmp_path, [("ghost", "github", "")])),
                            "--corpus", str(corpus), "--out", str(out)])

    assert rc == 2
    with (out / "skipped.csv").open(encoding="utf-8") as fh:
        assert [(r["ontology"], r["reason"]) for r in csv.DictReader(fh)] == [
            ("ghost", "missing_dir")]


def test_cli_rejects_the_legacy_data_root_option(tmp_path, corpus):
    with pytest.raises(SystemExit):
        run_rq_stats.main(["--manifest", str(man(tmp_path)), "--data-root", str(corpus),
                           "--out", str(tmp_path / "out")])


def test_dataset_filter(tmp_path, corpus):
    write(corpus / "noOBO" / "n1" / "n1.ttl", HOST)
    write(corpus / "noOBO" / "n1" / "patterns" / "pa.ttl", PA)
    m = man(tmp_path, [("n1", "noOBO", "")])

    res = analyse(m, corpus, datasets=["noOBO"])

    assert [(o["dataset"], o["ontology"]) for o in res["per_onto"]] == [("noOBO", "n1")]


def test_rows_from_earlier_runs_give_identical_tables(tmp_path, corpus):
    first, second = tmp_path / "first", tmp_path / "second"
    run_rq_stats.main(["--manifest", str(man(tmp_path)), "--corpus", str(corpus),
                       "--out", str(first)])

    rc = run_rq_stats.main(["--rows-from", str(first), "--out", str(second)])

    assert rc == 0
    for name in ("rq2_forms.csv", "rq2_imports.csv", "rq2_occurrences.csv",
                 "coverage.csv", "beyond_pattern.csv", "rq1_extent.csv"):
        assert (first / name).read_text(encoding="utf-8") == \
            (second / name).read_text(encoding="utf-8"), name


def test_rows_from_writes_the_combined_row_level_files(tmp_path, corpus):
    write(corpus / "noOBO" / "n1" / "n1.ttl", HOST)
    write(corpus / "noOBO" / "n1" / "patterns" / "pa.ttl", PA)
    m = man(tmp_path, [("n1", "noOBO", "")])
    gh, no, both, again = (tmp_path / d for d in ("gh", "no", "both", "again"))
    for ds, out in (("github", gh), ("noOBO", no)):
        run_rq_stats.main(["--manifest", str(m), "--corpus", str(corpus), "--out", str(out),
                           "--datasets", ds])

    assert run_rq_stats.main(["--rows-from", str(gh), str(no), "--out", str(both)]) == 0
    assert run_rq_stats.main(["--rows-from", str(both), "--out", str(again)]) == 0

    with (both / "per_ontology.csv").open(encoding="utf-8") as fh:
        assert sorted((r["dataset"], r["ontology"]) for r in csv.DictReader(fh)) == [
            ("github", "onto1"), ("noOBO", "n1")]
    for name in ("pairs.csv", "per_ontology.csv", "rq2_entity_forms.csv", "skipped.csv",
                 "rq2_forms.csv", "coverage.csv", "beyond_pattern.csv", "rq1_extent.csv"):
        assert (both / name).read_text(encoding="utf-8") == \
            (again / name).read_text(encoding="utf-8"), name


# ----------------------------------------------------------------------
# RQ2: both partner rules per unit, and the switch that picks the primary one
# ----------------------------------------------------------------------

# The host copies one pattern axiom verbatim (p:Person ⊑ ∃p:rel.p:Agent) and
# builds on the pattern once (h:A ⊑ ∃p:rel.p:Agent).
COPY_HOST = PFX + """
<http://host.example/c> a owl:Ontology .
p:Person a owl:Class ; rdfs:subClassOf [ a owl:Restriction ; owl:onProperty p:rel ;
                                          owl:someValuesFrom p:Agent ] .
h:A a owl:Class ; rdfs:subClassOf [ a owl:Restriction ; owl:onProperty p:rel ;
                                     owl:someValuesFrom p:Agent ] .
"""
COPY_PATTERN = PFX + """
<http://pat.example/pc.owl> a owl:Ontology .
p:Agent a owl:Class . p:rel a owl:ObjectProperty .
p:Person a owl:Class ; rdfs:subClassOf [ a owl:Restriction ; owl:onProperty p:rel ;
                                          owl:someValuesFrom p:Agent ] .
"""


@pytest.fixture
def copy_corpus(tmp_path):
    root = tmp_path / "corpus"
    write(root / "github" / "c1" / "c1.ttl", COPY_HOST)
    write(root / "github" / "c1" / "patterns" / "pc.ttl", COPY_PATTERN)
    return root, manifest(tmp_path / "MANIFEST.csv", [("c1", "github", "")])


def test_units_carry_both_partner_rules_and_the_copied_verbatim_flag(copy_corpus):
    corpus, m = copy_corpus
    res = analyse(m, corpus)
    u = {r["entity"]: r for r in res["units"]}

    # p:Person's only form comes from the copied axiom: credited by named_only,
    # not by every_form, and flagged as copied verbatim
    person = u[P + "Person"]
    assert (person[unit_column("superclass_of_pattern", "named_only")],
            person[unit_column("superclass_of_pattern", "every_form")],
            person["copied_verbatim_only"]) == (1, 0, 1)
    # p:rel and p:Agent also sit in h:A's axiom, which names a host IRI
    for e in ("rel", "Agent"):
        assert u[P + e][unit_column("in_restriction", "every_form")] == 1, e
        assert u[P + e]["copied_verbatim_only"] == 0, e


def test_cli_labels_both_variants_and_the_switch_picks_the_primary(tmp_path, copy_corpus):
    corpus, m = copy_corpus
    out, flipped = tmp_path / "out", tmp_path / "flipped"

    assert run_rq_stats.main(["--manifest", str(m), "--corpus", str(corpus),
                              "--out", str(out)]) == 0
    assert run_rq_stats.main(["--manifest", str(m), "--corpus", str(corpus),
                              "--out", str(flipped), "--partner-rule", "named_only"]) == 0

    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["meta"]["partner_rule"] == "every_form"
    assert s["rq2_forms"]["github"]["partner_rule"] == "every_form"
    assert s["rq2_forms_appendix"]["github"]["partner_rule"] == "named_only"
    # every_form: Person has no form (1 of 3 units without a form)
    assert s["rq2_forms"]["github"]["forms"]["direct_only"]["n_units_with_form"] == 1
    assert s["rq2_forms_appendix"]["github"]["forms"]["direct_only"]["n_units_with_form"] == 0
    assert s["rq2_copied_verbatim"]["github"]["n_units_copied_verbatim_only"] == 1
    with (out / "rq2_forms.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert {(r["partner_rule"], r["variant"]) for r in rows} == {
        ("every_form", "primary"), ("named_only", "appendix")}

    f = json.loads((flipped / "summary.json").read_text(encoding="utf-8"))
    assert f["rq2_forms"]["github"]["partner_rule"] == "named_only"
    assert f["rq2_forms"]["github"]["forms"]["direct_only"]["n_units_with_form"] == 0


def test_rows_from_refuses_unit_rows_without_the_partner_rule_columns(tmp_path, corpus):
    old = tmp_path / "old"
    run_rq_stats.main(["--manifest", str(man(tmp_path)), "--corpus", str(corpus),
                       "--out", str(old)])
    # rewrite the unit file the way v1.4.0-preview runs wrote it (one variant)
    with (old / "rq2_entity_forms.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    with (old / "rq2_entity_forms.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "ontology", "pattern", "entity",
                                           "in_restriction"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in ("dataset", "ontology", "pattern", "entity")}
                       | {"in_restriction": 1})

    with pytest.raises(SystemExit):
        run_rq_stats.main(["--rows-from", str(old), "--out", str(tmp_path / "again")])



# ----------------------------------------------------------------------
# outputs name no local paths; a merge refuses double counting
# ----------------------------------------------------------------------

def _spellings(root):
    s = str(root.resolve())
    return {s, s.replace("\\", "/"), s.replace("\\", "\\\\")}


def test_outputs_name_no_local_paths(tmp_path, corpus):
    out, merged = tmp_path / "out", tmp_path / "merged"
    m = man(tmp_path, [("ghost", "github", "")])

    assert run_rq_stats.main(["--manifest", str(m), "--corpus", str(corpus),
                              "--out", str(out)]) == 2
    assert run_rq_stats.main(["--rows-from", str(out), "--out", str(merged)]) == 2

    with (out / "skipped.csv").open(encoding="utf-8") as fh:
        assert [(r["reason"], r["detail"]) for r in csv.DictReader(fh)] == [
            ("missing_dir", "github/ghost")]
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert (s["meta"]["manifest"], s["meta"]["corpus"]) == ("MANIFEST.csv", "corpus")
    for d in (out, merged):
        for f in d.iterdir():
            text = f.read_text(encoding="utf-8")
            assert not [x for x in _spellings(tmp_path) if x in text], f.name


def test_rows_from_refuses_an_ontology_found_in_two_sources(tmp_path, corpus):
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        run_rq_stats.main(["--manifest", str(man(tmp_path)), "--corpus", str(corpus),
                           "--out", str(d)])

    with pytest.raises(SystemExit, match="github/onto1"):
        run_rq_stats.main(["--rows-from", str(a), str(b), "--out", str(tmp_path / "ab")])


def test_rows_from_refuses_runs_on_different_manifests(tmp_path, corpus):
    write(corpus / "noOBO" / "n1" / "n1.ttl", HOST)
    write(corpus / "noOBO" / "n1" / "patterns" / "pa.ttl", PA)
    a, b = tmp_path / "a", tmp_path / "b"
    m1 = man(tmp_path, [("n1", "noOBO", "")])
    run_rq_stats.main(["--manifest", str(m1), "--corpus", str(corpus), "--out", str(a),
                       "--datasets", "github"])
    m2 = manifest(tmp_path / "MANIFEST_other.csv", [("onto1", "github", ""),
                                                    ("n1", "noOBO", "")])
    run_rq_stats.main(["--manifest", str(m2), "--corpus", str(corpus), "--out", str(b),
                       "--datasets", "noOBO"])

    with pytest.raises(SystemExit, match="manifest"):
        run_rq_stats.main(["--rows-from", str(a), str(b), "--out", str(tmp_path / "ab")])


# ----------------------------------------------------------------------
# the v2.0.0 manifest names each main file, relative to the corpus root
# ----------------------------------------------------------------------

def manifest_with_paths(path, rows):
    """rows: (ontology_id, dataset, path, drop_reason), as in the release MANIFEST."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["ontology_id", "dataset", "path", "drop_reason"])
        w.writeheader()
        for oid, ds, p, drop in rows:
            w.writerow({"ontology_id": oid, "dataset": ds, "path": p, "drop_reason": drop})
    return path


def test_the_main_file_is_the_one_the_manifest_names(tmp_path, corpus):
    # the folder rule would pick onto3.ttl (the folder's name); the gate read real.ttl
    write(corpus / "github" / "onto3" / "onto3.ttl", OTHER)
    write(corpus / "github" / "onto3" / "real.ttl", HOST)
    write(corpus / "github" / "onto3" / "patterns" / "pa.ttl", PA)
    m = manifest_with_paths(tmp_path / "MANIFEST.csv",
                            [("onto3", "github", "github/onto3/real.ttl", "")])

    res = analyse(m, corpus)

    (onto,) = res["per_onto"]
    assert onto["main_file"] == "github/onto3/real.ttl"
    assert onto["n_entities"] == 6          # HOST's WIDE set, not OTHER's two


def test_a_main_file_the_manifest_names_but_the_corpus_lacks_is_never_replaced(
        tmp_path, corpus):
    m = manifest_with_paths(tmp_path / "MANIFEST.csv",
                            [("onto1", "github", "github/onto1/renamed.ttl", "")])

    res = analyse(m, corpus)

    assert res["per_onto"] == []
    assert [(s["ontology"], s["reason"], s["detail"]) for s in res["skipped"]] == [
        ("onto1", "missing_file", "github/onto1/renamed.ttl")]
    assert run_rq_stats.main(["--manifest", str(m), "--corpus", str(corpus),
                              "--out", str(tmp_path / "out")]) == 2


def test_a_manifest_path_outside_the_release_layout_leaves_the_folder_rule(tmp_path, corpus):
    # v1.x manifests held the build machine's folder, not a corpus-relative file
    m = manifest_with_paths(tmp_path / "MANIFEST.csv", [
        ("onto1", "github", "C:\build\MultiSource_server\github_dataset\onto1", "")])

    res = analyse(m, corpus)

    assert [o["main_file"] for o in res["per_onto"]] == ["github/onto1/onto1.ttl"]
