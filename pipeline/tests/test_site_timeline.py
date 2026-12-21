"""Timeline page: WOP papers per year and the ODPs they name as reused."""
from pathlib import Path

import site_timeline

REPO = Path(__file__).resolve().parents[2]
SCH = REPO / "scholar" / "input"


def paper(year, typ="ODP", reused="FALSE", names=""):
    return {"year": str(year), "Type": typ, "ODP reused?": reused, "ODP resued names": names,
            "title": "t", "pdf_link": "l"}


def test_years_without_papers_are_gaps():
    years = site_timeline.papers_per_year([paper(2009), paper(2009), paper(2012)])
    assert [(y["year"], y["n"], y["gap"]) for y in years] == [
        (2009, 2, False), (2010, 0, True), (2011, 0, True), (2012, 1, False)]


def test_rare_types_are_grouped_and_reuse_counts_true_only():
    y = site_timeline.papers_per_year([paper(2020, "ODP", "TRUE"), paper(2020, "Ontology"),
                                       paper(2020, "Other", ""), paper(2020, "Vision", "FALSE")])[0]
    assert y["types"] == {"ODP": 1, "Ontology": 1, "Other": 1, "other types": 1} and y["reuse"] == 1


def test_names_map_through_the_committed_table():
    # None: the paper's own pattern, not a mention of reuse; "": a pattern that is
    # not among the reused ones, shown as text
    mapping = {"collection": "collectionentity", "agentrole": "agentrole",
               "productpartinformationentitypattern": None, "eventprocessing": ""}
    rows = [paper(2017, names="Collection, AgentRole,Product Part Information Entity Pattern, Foo, "
                              "EventProcessing")]
    r = site_timeline.named_patterns(rows, mapping, {"agentrole", "collectionentity"})
    assert (r["n_mentions"], r["n_mapped"]) == (4, 2)
    assert {c["pattern"] for c in r["cells"]} == {"agentrole", "collectionentity"}
    assert r["unmatched"] == [{"year": 2017, "name": "Foo"}, {"year": 2017, "name": "EventProcessing"}]


def test_every_named_odp_has_a_mapping_row():
    mapping = site_timeline.read_mapping(SCH / "wop_odp_names.csv")
    for r in site_timeline.read_csv(SCH / "wop.csv"):
        for name in filter(None, (n.strip() for n in r["ODP resued names"].split(","))):
            assert site_timeline.normalise(name) in mapping, name


def test_wop_years_sum_to_the_rows():
    rows = site_timeline.read_csv(SCH / "wop.csv")
    assert sum(y["n"] for y in site_timeline.papers_per_year(rows)) == len(rows)


# ---- the dataset's ontologies over time (dates table) ----------------------------

def test_files_newer_than_the_table_count_as_not_yet_dated():
    kept = [{"dataset": "github", "ontology_id": i, "drop_reason": ""} for i in ("old", "new")]
    dates = [{"dataset": "github", "ontology_id": "old", "first_date": "2019-03-01",
              "version_date": "2020-01-01", "collected_at": "2026-12-22"}]
    d = site_timeline.dates_payload(dates, kept, {})
    assert d["first_year"]["github"] == {"years": [{"year": 2019, "n": 1}], "unknown": 0, "not_yet_dated": 1}


def test_dos_dp_has_no_first_year_but_has_release_years():
    kept = [{"dataset": "OBO", "ontology_id": "cl", "drop_reason": ""}]
    dates = [{"dataset": "OBO", "ontology_id": "cl", "first_date": "", "version_date": "2025-07-30",
              "collected_at": "2026-12-22"}]
    d = site_timeline.dates_payload(dates, kept, {})
    assert "OBO" not in d["first_year"]
    assert d["version_year"]["OBO"]["years"] == [{"year": 2025, "n": 1}]


def test_unknown_first_dates_are_counted():
    kept = [{"dataset": "noOBO", "ontology_id": "p", "drop_reason": ""}]
    dates = [{"dataset": "noOBO", "ontology_id": "p", "first_date": "", "version_date": "",
              "collected_at": "2026-12-22"}]
    assert site_timeline.dates_payload(dates, kept, {})["first_year"]["noOBO"]["unknown"] == 1


def test_reuse_by_year_uses_the_most_reused_patterns():
    kept = [{"dataset": "github", "ontology_id": o, "drop_reason": ""} for o in ("a", "b", "c")]
    dates = [{"dataset": "github", "ontology_id": o, "first_date": f"{y}-01-01", "version_date": "",
              "collected_at": "x"} for o, y in (("a", 2015), ("b", 2015), ("c", 2020))]
    pairs = {"github": [{"ontology_id": o, "pattern": p} for o, p in
                        (("a", "DUL"), ("b", "DUL"), ("c", "DUL"), ("c", "time"))]}
    r = site_timeline.dates_payload(dates, kept, pairs, top=1)["reuse_by_year"]
    assert r["patterns"] == ["DUL"]
    assert {(c["year"], c["github"]) for c in r["cells"]} == {(2015, 2), (2020, 1)}


def test_a_changed_file_is_not_dated_by_its_old_version():
    # the table is keyed by content: a file whose content changed waits for a new row
    kept = [{"dataset": "github", "ontology_id": "o", "content_sha256": "new", "drop_reason": ""}]
    dates = [{"dataset": "github", "ontology_id": "o", "content_sha256": "old", "first_date": "2019-03-01",
              "version_date": "2020-01-01", "collected_at": "x"}]
    assert site_timeline.dates_payload(dates, kept, {})["first_year"]["github"]["not_yet_dated"] == 1


def test_pr_years_has_one_row_per_kept_paper_and_repository_file():
    import re
    kept = {r["ontology_id"] for r in site_timeline.read_csv(REPO / "release-iri" / "MANIFEST.csv")
            if r["dataset"] == "noOBO" and not r["drop_reason"]}
    rows = site_timeline.read_csv(SCH / "pr_years.csv")
    assert pr_rows_problems(rows, kept) == []          # a release may add a file without a row
    for r in rows:
        assert r["dataset"] == "noOBO"
        assert r["checked"] in ("yes", "no")
        assert re.fullmatch(r"(\d{4})?", r["paper_year"]), r
        assert re.fullmatch(r"(\d{4}(-\d{2}(-\d{2})?)?)?", r["file_date"]), r
        assert "@" not in "".join(r.values())


def test_accepted_pr_years_are_the_rows_with_a_date():
    # the owner accepted the table as listed (2026-12-21); a row with nothing to accept stays unchecked
    rows = site_timeline.read_csv(SCH / "pr_years.csv")
    for r in rows:
        assert (r["checked"] == "yes") == bool(r["paper_year"] or r["file_date"] or r["file_version_date"]), \
            r["ontology_id"]
    decided = {r["ontology_id"]: r for r in rows if r["note"].startswith("Decided 2026-12-21:")}
    assert set(decided) == {"BCI", "MONaction", "cito", "ei2a", "openiot", "semioticsPattern"}
    assert [decided[o]["paper_year"] for o in ("BCI", "MONaction", "cito", "ei2a", "openiot")] == \
        ["2014", "2016", "2009", "2018", "2012"]
    assert decided["semioticsPattern"]["paper_year"] == "" and decided["semioticsPattern"]["file_date"] == "2007"


def test_pr_version_dates_are_the_latest_date_in_the_file():
    rows = {r["ontology_id"]: r for r in site_timeline.read_csv(SCH / "pr_years.csv")}
    assert rows["BCI"]["file_version_date"] == "2018-06-07"          # dcterms:modified, not created
    assert rows["CEONactor"]["file_version_date"] == "2025-06-30"    # dcterms:issued
    for r in rows.values():
        assert r["file_version_date"] >= r["file_date"], r["ontology_id"]
        assert bool(r["file_version_date"]) == bool(r["file_version_date_source"]), r["ontology_id"]


def test_reuse_by_year_counts_what_it_cannot_place():
    kept = [{"dataset": "github", "ontology_id": o, "drop_reason": ""} for o in ("a", "b", "c")]
    dates = [{"dataset": "github", "ontology_id": "a", "first_date": "2015-01-01", "version_date": "",
              "collected_at": "x"},
             {"dataset": "github", "ontology_id": "b", "first_date": "", "version_date": "", "collected_at": "x"}]
    pairs = {"github": [{"ontology_id": o, "pattern": "DUL"} for o in ("a", "b", "c")]}
    r = site_timeline.dates_payload(dates, kept, pairs)["reuse_by_year"]
    assert r["not_placed"] == {"github": 2, "noOBO": 0}      # b: no first date; c: not yet dated
    assert [(c["year"], c["github"]) for c in r["cells"]] == [(2015, 1)]


def pr_rows_problems(rows, kept):
    """What is wrong with pr_years.csv against the kept Paper & Repository ids: rows
    for files no release keeps, or duplicates. A kept file without a row is fine (it
    counts as unknown), so a release that adds one does not turn the suite red."""
    ids = [r["ontology_id"] for r in rows]
    return sorted(set(ids) - kept) + sorted({i for i in ids if ids.count(i) > 1})


def test_pr_years_check_survives_a_new_paper_and_repository_file():
    rows = site_timeline.read_csv(SCH / "pr_years.csv")
    kept = {r["ontology_id"] for r in site_timeline.read_csv(REPO / "release-iri" / "MANIFEST.csv")
            if r["dataset"] == "noOBO" and not r["drop_reason"]}
    assert pr_rows_problems(rows, kept) == []
    assert pr_rows_problems(rows, kept | {"a_file_of_the_next_release"}) == []
    assert pr_rows_problems(rows + rows[:1], kept) == [rows[0]["ontology_id"]]


def test_pr_years_notes_and_dates_say_only_what_is_known():
    import re
    rows = {r["ontology_id"]: r for r in site_timeline.read_csv(SCH / "pr_years.csv")}
    # a public file: no first person (whose "I"?); quotations of papers may say "we"
    for r in rows.values():
        assert not re.search(r"\bI (opened|found|could|checked)\b", r["note"]), r["ontology_id"]
    assert rows["persp"]["file_version_date"] == "2024"           # "2024-05-08 (or 2024-08-05)"
    assert "title matches" not in rows["openiot"]["note"]
