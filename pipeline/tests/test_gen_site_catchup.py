"""The RQ and use-case pages show the version the paper reports (v2.1.0).

The fixture builds the site's context from the committed release tables and
result folders. It reads CSV and JSON files only: ``build_ctx`` never lists
``release-iri/corpus``, the junction to the multi-GB corpus.
"""
from pathlib import Path

import pytest

import gen_site

REPO = Path(__file__).resolve().parents[2]


def flat(s: str) -> str:
    return " ".join(s.split())


@pytest.fixture(scope="module")
def ctx():
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(REPO)                 # defaults and CHANGELOG.md are repo-relative
        c = gen_site.build_ctx(gen_site.parse_args([]))
    dn = c["pattern_denominators"]
    c.update(out=REPO / "docs", shipped_patterns=sorted(dn), n_reused_patterns=len(dn),
             zenodo_files={"corpus.zip": 222216003, "corpus-hashed.zip": 431212427})
    return c


def test_defaults_point_at_the_paper_version():
    a = gen_site.parse_args([])
    assert (a.rq, a.rq_version) == (Path("pipeline/out/rq_v2.1.0"), "v2.1.0")
    assert a.uc1 == Path("use-cases/odp-extraction/stats/uc1-v210")
    assert a.uc1_gt == Path("use-cases/odp-extraction/benchmark/uc1/v2.1.0")
    assert a.uc2 == Path("use-cases/odp-recommendation/results_v2.1.0/stats")


def test_a_missing_result_file_stops_the_build(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)
    # --release elsewhere: if the guard ever failed, main() must not walk the
    # corpus junction under release-iri/
    argv = ["--rq", str(tmp_path), "--out", str(tmp_path / "out"),
            "--release", str(tmp_path / "release")]
    assert gen_site.missing_results(gen_site.parse_args(argv))[0].endswith("rq1_extent.csv")
    with pytest.raises(SystemExit, match="result files are missing"):
        gen_site.main(argv)
    assert not (tmp_path / "out").exists()


def test_use_cases_page_reports_the_v210_ground_truth(ctx):
    page = flat(gen_site.page_use_cases(ctx))
    assert "1.48 on GitHub (942 in 638)" in page
    assert "1.67 in Paper &amp; Repository (60 in 36)" in page
    assert "dataset v2.1.0" in page


def test_reproduce_page_follows_the_version(ctx):
    page = gen_site.page_reproduce(ctx)
    assert "--dataset noOBO --expect-n 36" in page and "--expect-n 640" in page
    assert "pipeline/out/rq_v2.1.0" in page


def test_patterns_page_counts_the_patterns_whose_copies_disagree(ctx):
    dn = ctx["pattern_denominators"]
    n_varying = sum(1 for c in dn.values() if len(c) > 1)
    assert f"for {n_varying} of the {len(dn)} patterns they disagree" in flat(gen_site.page_patterns(ctx))


def test_no_old_version_strings_outside_the_changelog(ctx):
    for name, fn in gen_site.PAGES.items():
        if name == "changelog.md":
            continue
        text = fn(ctx)
        for old in ("2.0.0", "v200", "odp200"):
            assert old not in text, (name, old)


# ---- Task A2: known errors on the live site ----------------------------------

import zenodo_publish  # noqa: E402


def test_parameter_table_matches_the_scripts(ctx):
    page = gen_site.page_pipeline(ctx)
    assert "| `--min-own-entities` | `1` |" in page          # build_manifest.py:110
    assert "| `--population` | `gated` |" in page            # run_rq_stats.py:122
    assert "--gt-mode" not in page                           # no script has it


def test_discovery_names_the_three_sources(ctx):
    page = flat(gen_site.page_pipeline(ctx))
    assert "four independent channels" not in page
    assert all(s in page for s in ("GitHub", "Paper &amp; Repository", "DOS-DP"))


def test_ground_truth_section_says_what_the_release_reports(ctx):
    page = flat(gen_site.page_pipeline(ctx))
    assert "All three are computed and reported" not in page
    assert "`iri`" in page


def test_entity_medians_come_from_the_statistics(ctx):
    med = {r["dataset"]: gen_site.num(r["median_entities_per_ontology"]) for r in ctx["stats"]}
    page = flat(gen_site.page_datasets(ctx))
    assert "~70" not in page
    # DOS-DP stays unnumbered here: the release table's value (the upper of the
    # two middle ontologies) is not the paper's median of 31,213
    assert (f"a median of tens of thousands of entities against {med['github-reuse']:,} on GitHub "
            f"and {med['noOBO-reuse']:,} in Paper &amp; Repository") in page
    assert "upper of the two middle" in page


def test_archive_sizes_come_from_the_zenodo_record(ctx):
    page = gen_site.page_download(ctx)
    assert "2.8 GB" not in page
    assert "222 MB" in page and "431 MB" in page


def test_zenodo_files_names_the_client():
    calls = []

    class Answer:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"files": [{"key": "corpus.zip", "size": 5}, {"key": "a.tar.gz", "size": 7}]}

    def get(url, **kw):
        calls.append((url, kw))
        return Answer()

    assert gen_site.zenodo_files("42", get) == {"corpus.zip": 5, "a.tar.gz": 7}
    assert calls[0][0] == "https://zenodo.org/api/records/42"
    assert calls[0][1]["headers"]["User-Agent"] == zenodo_publish.USER_AGENT


def test_bibtex_year_follows_the_release_date(ctx):
    hist = ctx["history"][:-1] + [dict(ctx["history"][-1], date="2027-01-02")]
    assert "year   = {2027}" in gen_site.page_download(dict(ctx, history=hist))


def test_no_stale_pattern_count():
    for rel in ("THIRD_PARTY.md", "mkdocs.yml", "docs/javascripts/viz.js", "pipeline/gen_site.py"):
        assert "68 pattern" not in (REPO / rel).read_text(encoding="utf-8"), rel


def test_zenodo_files_can_name_another_client():
    seen = []

    class Answer:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"files": []}

    gen_site.zenodo_files("42", lambda url, **kw: seen.append(kw) or Answer(),
                          headers={"User-Agent": "generic-client/1.0"})
    assert seen[0]["headers"] == {"User-Agent": "generic-client/1.0"}
    assert gen_site.parse_args(["--user-agent", "x/1"]).user_agent == "x/1"
    assert gen_site.parse_args([]).user_agent is None


# ---- Part A review: fix pass ----------------------------------------------------


def test_reproduce_commands_name_the_paper_version_after_a_newer_release(ctx):
    # the quarterly harvest may publish v2.2.0 by itself; the RQ and use-case
    # commands must still reproduce the version the paper reports
    hist = ctx["history"] + [dict(ctx["history"][-1], version="2.2.0", tag="v2.2.0",
                                  zenodo_record="99999999", date="2027-01-01")]
    page = gen_site.page_reproduce(dict(ctx, history=hist, zenodo_record="99999999"))
    rq = page[page.index("## Research questions"):page.index("## This site")]
    assert "git checkout v2.1.0" in rq
    assert "records/25396759/files/corpus.zip" in rq
    assert "currently 99999999" in page


def test_this_site_section_installs_the_pinned_requirements(ctx):
    page = gen_site.page_reproduce(ctx)
    site = page[page.index("## This site"):page.index("## Tests")]
    assert "pip install -r pipeline/requirements-site.txt" in site
    assert "ONTOINK_REASONER=none" in site
    assert "network" in site


def test_reproduce_uses_the_result_folders_it_was_given(ctx):
    page = gen_site.page_reproduce(dict(ctx, uc1_rel="use-cases/odp-extraction/stats/uc1-x",
                                        uc1_gt_rel="use-cases/odp-extraction/benchmark/uc1/y"))
    assert "GT=benchmark/uc1/y" in page and "--out stats/uc1-x" in page


def test_missing_uc1_files_are_named(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)
    for f in ("summary.csv", "paired.csv", "oracle.csv"):
        (tmp_path / f).write_text("x\n", encoding="utf-8")
    site = tmp_path / "site"                      # holds the viewer's index, another required input
    (site / "data").mkdir(parents=True)
    (site / "data" / "viewer.json").write_text("{}", encoding="utf-8")
    missing = gen_site.missing_results(gen_site.parse_args(["--uc1", str(tmp_path), "--out", str(site)]))
    assert {Path(m).name for m in missing} == {"per_ontology.csv", "score_meta.json"}


def test_archive_sizes_fall_back_when_zenodo_cannot_answer(capsys):
    import requests

    def get(url, **kw):
        raise requests.ConnectionError("down")

    assert gen_site.archive_sizes("42", get, sleep=lambda s: None) == {}
    assert "::warning::" in capsys.readouterr().out


def test_build_instructions_draw_the_graphs_before_the_pages(ctx):
    # gen_site.py stops without docs/data/viewer.json, which site_graphs.py writes
    page = gen_site.page_reproduce(ctx)
    assert page.index("site_graphs.py build --release release-iri") < page.index("gen_site.py --release release-iri")
    assert "corpus.zip" in page[page.index("## This site"):]
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert readme.index("pipeline/site_graphs.py build") < readme.index("python pipeline/gen_site.py")
