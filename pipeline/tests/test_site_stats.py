"""Statistics page: descriptive statistics of the release, per source.

Synthetic rows test the logic; the tests on the committed release check
invariants that hold for any version (sums against MANIFEST and the views),
so a new release does not break them.
"""
import json
from pathlib import Path

import site_stats

REPO = Path(__file__).resolve().parents[2]
REL = REPO / "release-iri"


def row(ds, oid, drop="", **kw):
    return {"dataset": ds, "ontology_id": oid, "drop_reason": drop, **kw}


def test_licences_label_group_and_follow_the_kept_rows():
    kept = [row("github", f"g{i}") for i in range(12)]
    spdx = ["NONE"] * 4 + ["MIT"] * 3 + ["NOASSERTION"] * 3 + ["CC-BY-ND-4.0", "GPL-3.0"]
    prov = [{"dataset": "github", "ontology_id": f"g{i}", "license_spdx": s} for i, s in enumerate(spdx)]
    prov.append({"dataset": "github", "ontology_id": "dropped", "license_spdx": "MIT"})
    assert site_stats.licences(kept, prov, max_labels=4)["github"] == [
        {"label": "no licence found", "n": 4},
        {"label": "licence not determined", "n": 3},
        {"label": "MIT", "n": 3},
        {"label": "other licences (2)", "n": 2}]


def test_a_source_with_few_licences_shows_them_all():
    # DOS-DP has 8 files under 4 licences: grouping would hide three of them
    kept = [row("OBO", f"o{i}") for i in range(8)]
    spdx = ["CC-BY-4.0"] * 4 + ["CC-BY-3.0"] * 2 + ["CC0-1.0", "NOASSERTION"]
    prov = [{"dataset": "OBO", "ontology_id": f"o{i}", "license_spdx": s} for i, s in enumerate(spdx)]
    assert [r["label"] for r in site_stats.licences(kept, prov)["OBO"]] == [
        "CC-BY-4.0", "CC-BY-3.0", "CC0-1.0", "licence not determined"]


def test_release_counts_sum_to_the_kept_files():
    kept = site_stats.kept_rows(site_stats.read_csv(REL / "MANIFEST.csv"))
    lic = site_stats.licences(kept, site_stats.read_csv(REL / "provenance.csv"))
    for ds in site_stats.SOURCES:
        assert sum(r["n"] for r in lic[ds]) == sum(r["dataset"] == ds for r in kept)
        onts = {ds: site_stats.read_csv(REL / "views" / f"{ds}-reuse" / "ontologies.csv")}
        pairs = site_stats.read_csv(REL / "views" / f"{ds}-reuse" / "pairs.csv")
        k = site_stats.patterns_per_ontology(onts)[ds]
        assert sum(r["k"] * r["n"] for r in k) == len(pairs)


def test_sizes_are_per_source_and_sorted():
    kept = [row("github", "a", n_entities_wide="9", n_triples="90"),
            row("OBO", "b", n_entities_wide="30000", n_triples="1"),
            row("github", "c", n_entities_wide="3", n_triples="20")]
    s = site_stats.sizes(kept)
    assert [r["id"] for r in s["github"]["files"]] == ["c", "a"]
    assert s["OBO"]["files"][0]["entities"] == 30000 and s["noOBO"]["files"] == []


def test_size_medians_take_the_upper_middle_value():
    # the release's dataset_statistics.csv rule, so the Datasets and Statistics pages agree
    kept = [row("noOBO", o, n_entities_wide=str(e), n_triples=str(t))
            for o, e, t in (("a", 10, 100), ("b", 20, 300), ("c", 50, 200), ("d", 90, 400))]
    assert site_stats.sizes(kept)["noOBO"]["median"] == {"entities": 50, "triples": 300}
    assert site_stats.sizes(kept[:3])["noOBO"]["median"] == {"entities": 20, "triples": 200}
    assert site_stats.sizes([])["github"]["median"] == {"entities": 0, "triples": 0}


def test_patterns_per_ontology_distribution():
    onts = {"github": [{"n_gt_patterns": "1"}, {"n_gt_patterns": "1"}, {"n_gt_patterns": "3"}]}
    assert site_stats.patterns_per_ontology(onts)["github"] == [{"k": 1, "n": 2}, {"k": 3, "n": 1}]


def test_coverage_bins_put_100_in_the_last_bin():
    pairs = {"github": [{"coverage_pct": v} for v in ("0", "9.99", "10", "100")]}
    bins = site_stats.coverage_bins(pairs)["github"]
    assert len(bins) == 10 and bins[0] == {"lo": 0, "hi": 10, "n": 2}
    assert bins[1]["n"] == 1 and bins[9] == {"lo": 90, "hi": 100, "n": 1}


def test_co_reuse_counts_pattern_pairs_within_ontologies():
    pairs = {"github": [{"ontology_id": o, "pattern": p} for o, p in
                        [("o1", "A"), ("o1", "B"), ("o1", "C"), ("o2", "A"), ("o2", "B"), ("o3", "A")]]}
    r = site_stats.co_reuse(pairs)["github"]
    assert (r["n_ontologies"], r["n_multi"]) == (3, 2)
    assert r["top_pairs"] == [{"a": "A", "b": "B", "n": 2}, {"a": "A", "b": "C", "n": 1},
                              {"a": "B", "b": "C", "n": 1}]
    assert r["cut"] is None


def test_co_reuse_never_cuts_inside_a_tie():
    pairs = {"github": [{"ontology_id": o, "pattern": p} for o, p in
                        [("o1", "A"), ("o1", "B"), ("o2", "A"), ("o2", "B"), ("o3", "C"), ("o3", "D"),
                         ("o3", "E")]]}
    r = site_stats.co_reuse(pairs, top=2)["github"]
    assert r["top_pairs"] == [{"a": "A", "b": "B", "n": 2}]      # C+D, C+E, D+E tie at 1: none is picked
    assert r["cut"] == {"n": 1, "pairs": 3}
    r = site_stats.co_reuse({"github": pairs["github"][4:]}, top=2)["github"]
    assert r["top_pairs"] == [] and r["cut"] == {"n": 1, "pairs": 3}


def test_libraries_join_patterns_through_the_evidence():
    pairs = {"github": [{"ontology_id": "o1", "pattern": "DUL"}, {"ontology_id": "o2", "pattern": "DUL"},
                        {"ontology_id": "o2", "pattern": "mystery"}],
             "noOBO": [{"ontology_id": "p1", "pattern": "actorODP"}],
             "OBO": [{"ontology_id": "cl", "pattern": "cellBearerOfQuality"}]}
    ev = [{"dataset": "github", "ontology_id": "o1", "pattern": "DUL",
           "file_ontology_iri": "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl"},
          {"dataset": "noOBO", "ontology_id": "p1", "pattern": "actorODP",
           "file_ontology_iri": "http://w3id.org/CEON/ontology/actorODP/"}]
    cat = [{"library": "ODPA", "iris": "ontologydesignpatterns.org/ont/dul/DUL.owl"},
           {"library": "ATTACHED", "iris": "w3id.org/CEON/ontology/actorODP;w3id.org/CEON/ontology/actorODP/0.4"}]
    lib = site_stats.libraries(pairs, ev, cat)
    assert lib["github"] == [{"library": "ODP portal (ODPA)", "n": 1}, {"library": "not catalogued", "n": 1}]
    assert lib["noOBO"] == [{"library": "attached by papers only", "n": 1}]
    assert lib["OBO"] == [{"library": "DOS-DP", "n": 1}]


def test_release_libraries_count_every_reused_pattern_once():
    pairs = {ds: site_stats.read_csv(REL / "views" / f"{ds}-reuse" / "pairs.csv") for ds in site_stats.SOURCES}
    lib = site_stats.libraries(pairs, site_stats.read_csv(REL / "evidence" / "pairs_evidence.csv"),
                               site_stats.read_csv(REL / "evidence" / "catalogue.csv"))
    for ds in site_stats.SOURCES:
        assert sum(r["n"] for r in lib[ds]) == len({r["pattern"] for r in pairs[ds]})


def test_repositories_never_name_owners():
    kept = [row("github", i) for i in "abcd"]
    prov = [{"dataset": "github", "ontology_id": i, "repository": r}
            for i, r in [("a", "alice/x"), ("b", "alice/x"), ("c", "alice/y"), ("d", "bob/z")]]
    r = site_stats.repositories(kept, prov)
    assert (r["n_files"], r["n_repos"], r["n_owners"]) == (4, 3, 2)
    assert r["files_per_repo"] == [{"k": 1, "n": 2}, {"k": 2, "n": 1}]
    assert r["top_share"][0] == {"top": 1, "repos_pct": 50.0, "owners_pct": 75.0}
    assert "alice" not in json.dumps(r) and "bob" not in json.dumps(r)


def test_discovery_batches():
    kept = [row("github", i) for i in "abc"] + [row("noOBO", "p"), row("OBO", "cl")]
    prov = [{"dataset": "github", "ontology_id": "a", "source_kind": "github_search_original",
             "harvest_run": "", "retrieved_at": "2025-10-30"}]
    prov += [{"dataset": "github", "ontology_id": i, "source_kind": "github_search_harvest",
              "harvest_run": "42466505380", "retrieved_at": "2026-11-08"} for i in "bc"]
    prov += [{"dataset": "noOBO", "ontology_id": "p", "source_kind": "paper_and_repository",
              "harvest_run": "", "retrieved_at": "2025-09-27"},
             {"dataset": "OBO", "ontology_id": "cl", "source_kind": "dosdp_obo",
              "harvest_run": "", "retrieved_at": "2025-10-10"}]
    d = site_stats.discovery(kept, prov)
    assert d["github"] == [
        {"batch": "original search", "first": "2025-10-30", "last": "2025-10-30", "n": 1},
        {"batch": "harvest of 2026-11-08", "first": "2026-11-08", "last": "2026-11-08", "n": 2}]
    assert d["noOBO"][0]["n"] == 1 and d["OBO"][0]["batch"] == "DOS-DP releases"


def test_counts_below_ten_are_words_and_from_ten_up_digits():
    # the site's prose: "two GitHub ontologies", "Two ..." at the start of a sentence,
    # and "43 of the 166 papers"
    w = site_stats.count_word
    assert [w(n) for n in (0, 1, 2, 9)] == ["zero", "one", "two", "nine"]
    assert (w(1, start=True), w(9, start=True)) == ("One", "Nine")
    assert (w(10), w(10, start=True), w(43), w(8385)) == ("10", "10", "43", "8,385")


def test_counts_of_one_kind_in_a_sentence_are_written_alike():
    # "79 classes, 112 object properties and 5 data properties", not "... and five data
    # properties": words only when every count of the kind is below ten (Chicago 9.7);
    # a sentence still starts with a word below ten ("Three of the 12 files")
    ws = site_stats.count_words
    assert ws(79, 112, 5) == ["79", "112", "5"]
    assert ws(3, 7, 1) == ["three", "seven", "one"]
    assert ws(3, 7, 1, start=True) == ["Three", "seven", "one"]
    assert ws(3, 12, 2, start=True) == ["Three", "12", "2"]
    assert ws(91, 634, 59, start=True) == ["91", "634", "59"]
    assert ws(8385) == ["8,385"] and ws() == []


def test_pattern_libraries_label_each_catalogued_stem():
    evidence = [{"pattern": "DUL", "file_ontology_iri": "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl"},
                {"pattern": "x", "file_ontology_iri": "http://nowhere.example/x"}]
    catalogue = [{"library": "ODPA", "iris": "ontologydesignpatterns.org/ont/dul/DUL.owl"}]   # norm_iri form
    assert site_stats.pattern_libraries(evidence, catalogue) == {"DUL": "ODP portal (ODPA)"}
