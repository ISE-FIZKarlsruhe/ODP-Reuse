"""The Statistics and Timeline pages, and their place in the site."""
from pathlib import Path

import pytest

import gen_site
import site_stats
import site_timeline

REPO = Path(__file__).resolve().parents[2]


def flat(s: str) -> str:
    return " ".join(s.split())


def ctx():
    return {"stats_payload": site_stats.stats_payload(REPO / "release-iri"),
            "wop": site_timeline.wop_payload(REPO / "scholar" / "input", {"agentrole"}),
            "version": "v2.1.0"}


def test_stats_page_names_its_sources_and_version():
    c = ctx()
    page = site_stats.page_stats(c)
    for f in ("provenance.csv", "MANIFEST.csv", "pairs.csv", "ontologies.csv", "catalogue.csv"):
        assert f in page, f
    assert c["stats_payload"]["version"] in page and 'data-key="licences"' in page
    first = c["stats_payload"]["licences"]["github"][0]
    assert f"| {first['label']} | {first['n']:,} |" in page


def test_stats_page_names_no_repository_owner():
    page = site_stats.page_stats(ctx())
    prov = site_stats.read_csv(REPO / "release-iri" / "provenance.csv")
    owners = {r["repository"].split("/", 1)[0] for r in prov if r.get("repository")}
    owners.discard("ISE-FIZKarlsruhe")          # the site's own organisation, named on every page
    assert not [o for o in owners if f"{o}/" in page]


def test_timeline_page_marks_years_without_papers():
    page = flat(site_timeline.page_timeline(ctx()))
    assert "2011" in page and "2020" in page and "scholar/input/wop.csv" in page
    assert 'data-key="wop.years"' in page and 'data-key="wop.named"' in page


def release_tag():
    import json
    return json.loads((REPO / "release-iri" / "archive.json").read_text(encoding="utf-8"))["release_tag"]


def dates_ctx(dates=None):
    c = ctx()
    kept = site_stats.kept_rows(site_stats.read_csv(REPO / "release-iri" / "MANIFEST.csv"))
    if dates is None:
        dates = site_stats.read_csv(REPO / "pipeline" / "out" / "dates" / "ontology_dates.csv")
    pairs = {ds: site_stats.read_csv(REPO / "release-iri" / "views" / f"{ds}-reuse" / "pairs.csv")
             for ds in ("github", "noOBO")}
    c["dates"] = site_timeline.dates_payload(dates, kept, pairs)
    return c


def test_pages_and_payloads_are_registered(tmp_path, monkeypatch):
    import json
    assert {"stats.md", "timeline.md"} <= set(gen_site.PAGES)
    nav = (REPO / "mkdocs.yml").read_text(encoding="utf-8")
    assert "Statistics: stats.md" in nav and "Timeline: timeline.md" in nav
    assert nav.index("Patterns: patterns.md") < nav.index("Statistics: stats.md") < nav.index("Timeline: timeline.md")
    monkeypatch.chdir(REPO)
    c = gen_site.build_ctx(gen_site.parse_args([]))
    gen_site.write_page_payloads(c, tmp_path)
    stats = json.loads((tmp_path / "stats.json").read_text(encoding="utf-8"))
    timeline = json.loads((tmp_path / "timeline.json").read_text(encoding="utf-8"))
    assert stats == json.loads(json.dumps(c["stats_payload"]))
    assert c["release_tag"] == release_tag()
    assert stats["version"] == timeline["version"] == release_tag().lstrip("v")   # as stats.json has it
    assert set(timeline) == {"version", "wop", "dates"}
    assert set(timeline["dates"]["first_year"]) == {"github", "noOBO"}
    assert set(timeline["dates"]["version_year"]) == {"github", "noOBO", "OBO"}


def test_timeline_page_states_the_dates_caveats():
    c = dates_ctx()
    page = flat(site_timeline.page_timeline(c))
    d = c["dates"]
    assert f"collected on {d['collected_at']}" in page and "not yet part of a release" in page
    assert ("says when the file first appeared under its current path, not when the pattern "
            "was added to it") in page
    for key in ("dates.first_year", "dates.version_year", "dates.reuse_by_year"):
        assert f'data-key="{key}"' in page, key
    for ds, label in (("github", "GitHub"), ("noOBO", "Paper &amp; Repository")):
        assert f"{label}: {d['first_year'][ds]['unknown']:,} unknown" in page, ds
    assert "pipeline/out/dates/ontology_dates.csv" in page and "scholar/input/pr_years.csv" in page


def fixture_dates_ctx(renamed=("yes", "yes", "yes", "no", ""), n_fallback=2, n_undated=0, n_new=0):
    """A Timeline context whose dates table is a fixture: GitHub files dated by their
    oldest commit, flagged as given (``first_commit_renamed``), one Paper & Repository
    file dated by its paper, ``n_fallback`` with neither a paper year nor a date in the
    file that are dated from GitHub, ``n_undated`` with neither that have no first date
    (``first_basis`` none), and ``n_new`` kept GitHub files the table does not cover yet."""
    kept, dates = [], []

    def add(ds, oid, basis, flag=""):
        kept.append({"dataset": ds, "ontology_id": oid, "drop_reason": ""})
        dates.append({"dataset": ds, "ontology_id": oid, "first_date": "" if basis == "none" else "2019",
                      "first_basis": basis, "first_commit_renamed": flag, "version_date": "2020",
                      "collected_at": "2026-12-21"})
    for i, flag in enumerate(renamed):
        add("github", f"g{i}", "github_first_commit", flag)
    add("noOBO", "paper", "paper_year")
    for i in range(n_fallback):
        add("noOBO", f"served{i}", "github_first_commit", "no")
    for i in range(n_undated):
        add("noOBO", f"undated{i}", "none")
    kept += [{"dataset": "github", "ontology_id": f"new{i}", "drop_reason": ""} for i in range(n_new)]
    c = ctx()
    c["dates"] = site_timeline.dates_payload(dates, kept, {})
    return c


def test_timeline_page_says_a_paper_year_can_follow_the_version_date():
    # the first year of a Paper & Repository file is the year of its paper, which can
    # be later than the file's version date (three files in the table of 2026-12-21)
    page = flat(site_timeline.page_timeline(dates_ctx()))
    assert ("counts the year of the paper that presents the ontology, else the earliest date written "
            "in the file") in page
    assert ("A paper can appear after the file it presents, so a first year can be later than the "
            "version date below.") in page


METHOD = "else the earliest date written in the file (`scholar/input/pr_years.csv`)."


def timeline(**kw) -> str:
    return flat(site_timeline.page_timeline(fixture_dates_ctx(**kw)))


def test_timeline_page_names_the_github_fallback_of_paper_and_repository():
    # directly after the paper year and the file's date, which "neither" refers to
    assert (f"{METHOD} Two Paper &amp; Repository files have neither; they are served from GitHub and "
            "dated as GitHub files are.") in timeline(n_fallback=2)
    assert (f"{METHOD} One Paper &amp; Repository file has neither; it is served from GitHub and dated "
            "as GitHub files are.") in timeline(n_fallback=1)
    assert (f"{METHOD} 12 Paper &amp; Repository files have neither; they are served from GitHub and "
            "dated as GitHub files are.") in timeline(n_fallback=12)
    assert "neither" not in timeline(n_fallback=0)


def test_timeline_page_counts_every_paper_and_repository_file_with_neither_date():
    # a file with neither a paper year nor a date in the file is dated from GitHub when it is
    # served from there, else it has no first date (first_basis none): both have neither
    assert (f"{METHOD} Two Paper &amp; Repository files have neither: one is served from GitHub and dated "
            "as GitHub files are, and one has no first date.") in timeline(n_fallback=1, n_undated=1)
    assert (f"{METHOD} Five Paper &amp; Repository files have neither: two are served from GitHub and dated "
            "as GitHub files are, and three have no first date.") in timeline(n_fallback=2, n_undated=3)
    assert f"{METHOD} One Paper &amp; Repository file has neither; it has no first date." in timeline(
        n_fallback=0, n_undated=1)
    assert f"{METHOD} Two Paper &amp; Repository files have neither; they have no first date." in timeline(
        n_fallback=0, n_undated=2)
    assert (f"{METHOD} 12 Paper &amp; Repository files have neither: 10 are served from GitHub and dated "
            "as GitHub files are, and 2 have no first date.") in timeline(n_fallback=10, n_undated=2)
    # and the list of files without a first date says the same
    assert "Without a first date: GitHub: 0 unknown; Paper &amp; Repository: 3 unknown." in timeline(
        n_fallback=2, n_undated=3)


def test_timeline_page_counts_the_files_renamed_into_their_path():
    # 3 renamed + 2 Paper & Repository files flagged "no" + 1 "no" + 1 unknown: 7 dated by a commit
    # "can be": a file renamed in the year it was made is not older than the year shown
    text = ("Three of the seven files dated by their oldest commit reached their current path through a "
            "rename, so they can be older than the year shown; for one the commit does not say.")
    assert text in timeline()
    assert ("One of the two files dated by their oldest commit reached its current path through a rename, "
            "so it can be older than the year shown.") in timeline(renamed=("yes", "no"), n_fallback=0)
    assert ("12 of the 17 files dated by their oldest commit reached their current path through a rename, "
            "so they can be older than the year shown; for 2 the commit does not say.") in timeline(
        renamed=("yes",) * 12 + ("no",) * 3 + ("",) * 2, n_fallback=0)
    assert ("Three of the 14 files dated by their oldest commit reached their current path through a rename, "
            "so they can be older than the year shown; for 2 the commit does not say.") in timeline(
        renamed=("yes",) * 3 + ("no",) * 9 + ("",) * 2, n_fallback=0)
    assert "through a rename" not in timeline(renamed=("no", ""), n_fallback=0)


def test_a_few_files_not_yet_dated_are_counted_in_words():
    assert ("One kept file of this release is not yet dated: the table was collected before it was added "
            "or changed.") in timeline(n_new=1)
    assert ("Three kept files of this release are not yet dated: the table was collected before they were "
            "added or changed.") in timeline(n_new=3)


def test_timeline_page_renames_and_fallback_come_from_the_dates_table():
    c = dates_ctx()
    kept = {(r["dataset"], r["ontology_id"], r["content_sha256"])
            for r in site_stats.kept_rows(site_stats.read_csv(REPO / "release-iri" / "MANIFEST.csv"))}
    rows = [r for r in site_stats.read_csv(REPO / "pipeline" / "out" / "dates" / "ontology_dates.csv")
            if (r["dataset"], r["ontology_id"], r["content_sha256"]) in kept]
    by_commit = [r for r in rows if r["first_basis"] == "github_first_commit"]
    n = sum(r["first_commit_renamed"] == "yes" for r in by_commit)
    page = flat(site_timeline.page_timeline(c))
    # the Paper & Repository files with neither a paper year nor a date written in the file,
    # counted in the table itself: those with a first date have it from GitHub
    neither = [r for r in rows if r["dataset"] == "noOBO" and r["first_basis"] not in ("paper_year", "file_date")]
    assert (len(neither), sum(bool(r["first_date"]) for r in neither)) == (2, 1), \
        "the table of 2026-12-21 changed: write the sentence below for the new table"
    assert ("Two Paper &amp; Repository files have neither: one is served from GitHub and dated as GitHub "
            "files are, and one has no first date.") in page
    a, b = site_stats.count_words(n, len(by_commit), start=True)
    assert f"{a} of the {b} files dated by their oldest commit reached" in page


def test_timeline_page_counts_files_the_dates_table_does_not_cover_yet():
    c = dates_ctx(dates=[{"dataset": "github", "ontology_id": "x", "content_sha256": "", "first_date": "2020",
                          "version_date": "2021", "collected_at": "2026-12-21"}])
    n = sum(v["not_yet_dated"] for v in c["dates"]["version_year"].values())    # all three sources
    assert n > 600
    assert f"{n:,} kept files of this release are not yet dated" in flat(site_timeline.page_timeline(c))


def test_timeline_page_without_a_dates_table_says_so():
    page = flat(site_timeline.page_timeline(dates_ctx(dates=[])))
    assert "The dates of this release's ontologies have not been collected yet." in page
    assert 'data-key="dates.first_year"' not in page


def test_the_dates_table_is_committed():
    # pipeline/out/** is ignored wholesale; the Timeline's input must be re-included
    import shutil
    import subprocess
    if not shutil.which("git"):
        pytest.skip("git not found")
    for f in ("pipeline/out/dates/ontology_dates.csv", "pipeline/out/dates/README.md"):
        assert subprocess.run(["git", "check-ignore", "-q", f], cwd=REPO).returncode == 1, f


def test_a_missing_dates_table_stops_the_build(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)
    args = gen_site.parse_args(["--dates", str(tmp_path / "none.csv")])
    assert (tmp_path / "none.csv").as_posix() in gen_site.missing_results(args)


def test_reuse_chart_says_what_it_cannot_place():
    c = dates_ctx()
    n = c["dates"]["reuse_by_year"]["not_placed"]
    page = flat(site_timeline.page_timeline(c))
    w = site_stats.count_word
    assert f"{w(sum(n.values()), start=True)} reuses by ontologies without a first date are not shown" in page


def test_reuses_that_cannot_be_placed_are_counted_in_words():
    c = fixture_dates_ctx()
    for not_placed, text in (({"github": 1, "noOBO": 0}, "One reuse by an ontology without a first date is not shown."),
                             ({"github": 5, "noOBO": 1}, "Six reuses by ontologies without a first date are not shown."),
                             ({"github": 9, "noOBO": 3}, "12 reuses by ontologies without a first date are not shown.")):
        c["dates"]["reuse_by_year"]["not_placed"] = not_placed
        assert text in flat(site_timeline.page_timeline(c)), text


def test_unknown_and_not_yet_dated_are_given_per_source():
    c = dates_ctx(dates=[{"dataset": "github", "ontology_id": "x", "content_sha256": "", "first_date": "2020",
                          "version_date": "2021", "collected_at": "2026-12-21"}])
    page = flat(site_timeline.page_timeline(c))
    fy = c["dates"]["first_year"]["github"]
    assert f"GitHub: {fy['unknown']:,} unknown and {fy['not_yet_dated']:,} not yet dated" in page


def test_size_medians_are_named_and_match_the_payload():
    c = ctx()
    page = flat(site_stats.page_stats(c))
    assert "for an even number of ontologies, the upper of the two middle values" in page
    for ds in ("github", "noOBO", "OBO"):
        m = c["stats_payload"]["sizes"][ds]["median"]
        assert f"| {m['entities']:,} |" in site_stats.page_stats(c), ds


def test_licence_text_names_the_three_undetermined_cases():
    page = flat(site_stats.page_stats(ctx()))
    for phrase in ("could not be identified", "the repository is no longer on GitHub",
                   "a Paper &amp; Repository file that states no licence"):
        assert phrase in page, phrase


def test_the_no_owner_claim_is_limited_to_the_repositories_chart():
    page = flat(site_stats.page_stats(ctx()))
    assert "The page names no repository" not in page
    assert "The chart and its table name no repository and no owner" in page


def test_tied_pattern_pairs_are_reported_not_cut():
    c = ctx()
    page = flat(site_stats.page_stats(c))
    w = site_stats.count_word
    for ds, label in site_stats.SOURCE_LABEL.items():
        cut = c["stats_payload"]["co_reuse"][ds]["cut"]
        if cut is None:
            continue
        if c["stats_payload"]["co_reuse"][ds]["top_pairs"]:
            assert f"{label}: the next {w(cut['pairs'])} pairs, found together in {w(cut['n'])}" in page, ds
        else:
            assert f"{label}: {w(cut['pairs'])} pattern pairs occur together in {w(cut['n'])}" in page, ds


def test_pairs_found_together_are_counted_in_words_and_one_is_singular():
    # the release's figures of 2026-12-18 (v2.1.0), and the cases a count of one brings
    c = ctx()
    co = c["stats_payload"]["co_reuse"]
    pair = [{"a": "A", "b": "B", "n": 12}]
    co["github"] = {"n_ontologies": 640, "n_multi": 128, "top_pairs": pair, "cut": {"n": 11, "pairs": 5}}
    co["noOBO"] = {"n_ontologies": 36, "n_multi": 14, "top_pairs": pair, "cut": {"n": 1, "pairs": 28}}
    co["OBO"] = {"n_ontologies": 8, "n_multi": 8, "top_pairs": [], "cut": {"n": 3, "pairs": 8385}}
    page = flat(site_stats.page_stats(c))
    assert ("Ontologies that reuse two or more patterns: 128 of the 640 GitHub ontologies; 14 of the 36 "
            "Paper & Repository ontologies; 8 of the 8 DOS-DP ontologies.") in page
    assert ("GitHub: the next five pairs, found together in 11 ontologies each, are not listed. "
            "Paper & Repository: the next 28 pairs, found together in one ontology each, are not listed. "
            "DOS-DP: 8,385 pattern pairs occur together in three ontologies each and none more often, so "
            "none is listed.") in page
    co["github"]["cut"] = {"n": 2, "pairs": 1}
    co["OBO"] = {"n_ontologies": 1, "n_multi": 1, "top_pairs": [], "cut": {"n": 1, "pairs": 20}}
    page = flat(site_stats.page_stats(c))
    assert "GitHub: the next pair, found together in two ontologies, is not listed." in page
    assert ("DOS-DP: 20 pattern pairs occur together in one ontology each and none more often, so none "
            "is listed.") in page
    assert "; 1 of the 1 DOS-DP ontology." in page
    for ds, (n, m) in (("github", (9, 3)), ("noOBO", (7, 2)), ("OBO", (1, 1))):
        co[ds] = {"n_ontologies": n, "n_multi": m, "top_pairs": pair, "cut": None}
    assert ("Ontologies that reuse two or more patterns: three of the nine GitHub ontologies; two of the "
            "seven Paper & Repository ontologies; one of the one DOS-DP ontology.") in flat(site_stats.page_stats(c))
