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
    assert f"{sum(n.values()):,} reuses by ontologies without a first date are not shown" in page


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
    for ds, label in site_stats.SOURCE_LABEL.items():
        cut = c["stats_payload"]["co_reuse"][ds]["cut"]
        if cut is None:
            continue
        if c["stats_payload"]["co_reuse"][ds]["top_pairs"]:
            assert f"{label}: the next {cut['pairs']:,} pairs, found together in {cut['n']:,}" in page, ds
        else:
            assert f"{label}: {cut['pairs']:,} pattern pairs occur together in {cut['n']:,}" in page, ds
