"""The RQ and use-case pages show the version the paper reports (v2.1.0).

The fixture builds the site's context from the committed release tables and
result folders. It reads CSV and JSON files only: ``build_ctx`` never lists
``release-iri/corpus``, the junction to the multi-GB corpus.
"""
import subprocess
from pathlib import Path

import pytest

import gen_site
import site_stats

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


GT = REPO / "use-cases" / "odp-extraction" / "benchmark" / "uc1" / "v2.1.0"


def test_left_out_uc1_ontologies_follow_the_ground_truth_folder(ctx):
    rows = gen_site.read(GT / "excluded_hosts.csv")
    n = sum(1 for r in rows if r["dataset"] == "github")
    assert n == 2 and {r["dataset"] for r in rows} == {"github"}
    assert ("UC1 leaves out two GitHub ontologies because some of their entity IRIs are `file:` "
            "IRIs that carry a local path.") in flat(gen_site.page_use_cases(ctx))
    assert "(two GitHub ontologies with file: IRIs are excluded," in gen_site.page_reproduce(ctx)
    one = dict(ctx, uc1_excluded=rows[:1])
    assert ("UC1 leaves out one GitHub ontology because some of its entity IRIs"
            in flat(gen_site.page_use_cases(one)))
    assert "(one GitHub ontology with file: IRIs is excluded," in gen_site.page_reproduce(one)
    both = dict(ctx, uc1_excluded=rows + [dict(rows[0], dataset="noOBO")])
    assert ("UC1 leaves out two GitHub ontologies and one Paper &amp; Repository ontology because some of "
            "their entity IRIs" in flat(gen_site.page_use_cases(both)))
    assert ("(two GitHub ontologies and one Paper & Repository ontology with file: IRIs are excluded,"
            in gen_site.page_reproduce(both))
    mixed = dict(ctx, uc1_excluded=rows + [dict(rows[0], dataset="noOBO")] * 12)
    assert ("UC1 leaves out 2 GitHub ontologies and 12 Paper &amp; Repository ontologies because some of "
            "their entity IRIs" in flat(gen_site.page_use_cases(mixed)))
    many = dict(ctx, uc1_excluded=rows * 6)
    assert "UC1 leaves out 12 GitHub ontologies because" in flat(gen_site.page_use_cases(many))
    none = dict(ctx, uc1_excluded=[])
    assert "UC1 leaves out" not in flat(gen_site.page_use_cases(none))
    assert "file: IRIs" not in gen_site.page_reproduce(none)


def test_the_dos_dp_median_follows_the_release(ctx):
    import statistics
    onts = gen_site.read(REPO / "release-iri" / "views" / "OBO-reuse" / "ontologies.csv")
    assert statistics.median(int(r["n_entities_wide"]) for r in onts) == 31213   # the paper's figure (UC1)
    # the mean of the two middle ones, as the paper takes it; the Statistics and Datasets
    # pages take the upper one (32,095 for the same eight ontologies) and say so, so this
    # sentence names its rule too
    assert ("its ontologies have a median of 31,213 entities, the mean of the two middle ones)"
            in flat(gen_site.page_use_cases(ctx)))
    sizes = {"sizes": {"OBO": {"files": [{"entities": e} for e in (7, 10, 30, 90)]}}}
    assert ("its ontologies have a median of 20 entities, the mean of the two middle ones)"
            in flat(gen_site.page_use_cases(dict(ctx, stats_payload=sizes))))
    # an odd number has one middle ontology, on which both rules agree: no rule to name
    odd = {"sizes": {"OBO": {"files": [{"entities": e} for e in (7, 10, 30)]}}}
    assert "its ontologies have a median of 10 entities)" in flat(gen_site.page_use_cases(dict(ctx, stats_payload=odd)))


def test_holm_adjusted_is_one_word_on_the_use_cases_page(ctx):
    # a line break inside the word is a space on the page: "the Holm -adjusted sign test"
    page = flat(gen_site.page_use_cases(ctx))
    assert "enough non-tied groups for the Holm-adjusted sign test to reach p < 0.05 at all." in page
    assert "Holm -adjusted" not in page


UC2 = REPO / "use-cases" / "odp-recommendation" / "results_v2.1.0" / "stats"
POWER_TAIL = "all in one direction, to reach p < 0.05, and only if its p is the smallest of the family."


def test_the_power_statement_is_written_in_the_pages_words(ctx):
    # reco_power.csv's own statement starts with an internal key (noOBO/all/query:) and has
    # no full stop: the page builds the sentence from the table's columns
    row = next(r for r in gen_site.read(UC2 / "reco_power.csv")
               if (r["dataset"], r["view"], r["mask"]) == ("noOBO", "all", "query"))
    cols = ("n", "n_groups", "holm_family_size", "alpha", "min_nontied_groups", "n_comparisons_that_can_pass")
    assert [row[c] for c in cols] == ["36", "23", "10", "0.05", "9", "7"], \
        "reco_power.csv changed: write the sentence below for the new table"
    page = gen_site.page_use_cases(ctx)
    text = ("Paper &amp; Repository has 36 ontologies in 23 groups. With Holm over 10 comparisons, a "
            f"comparison needs at least nine non-tied groups, {POWER_TAIL} Seven of the 10 comparisons "
            "have that many.")
    assert f"> {text}\n" in page
    # under the Paper & Repository table only, as before
    pr = page.index("**Paper &amp; Repository**", page.index("### Paired comparisons"))
    assert pr < page.index(text) < page.index("### The same comparisons in every view and mask")
    assert page.count("comparisons have that many") == 1
    assert "noOBO/" not in page and "github/all" not in page


def test_the_power_statement_counts_below_ten_in_words(ctx):
    row = {"dataset": "noOBO", "view": "all", "mask": "query", "n": "8", "n_groups": "5",
           "holm_family_size": "3", "alpha": "0.05", "min_nontied_groups": "4",
           "n_comparisons_that_can_pass": "2", "statement": "noOBO/all/query: the table's own words"}

    def page(**kw):
        power = [dict(row, **kw), dict(row, dataset="github"), dict(row, view="content")]
        return flat(gen_site.page_use_cases(dict(ctx, uc2=dict(ctx["uc2"], power=power))))
    assert ("Paper &amp; Repository has eight ontologies in five groups. With Holm over three comparisons, a "
            f"comparison needs at least four non-tied groups, {POWER_TAIL} Two of the three comparisons have "
            "that many.") in page()
    assert ("Paper &amp; Repository has one ontology in one group. With Holm over one comparison, a comparison "
            f"needs at least one non-tied group, {POWER_TAIL} One of the one comparison has that many.") in page(
        n="1", n_groups="1", holm_family_size="1", min_nontied_groups="1", n_comparisons_that_can_pass="1")
    assert "One of the three comparisons has that many." in page(n_comparisons_that_can_pass="1")
    assert "None of the three comparisons has that many." in page(n_comparisons_that_can_pass="0")
    # digits from ten up, at the start of a sentence too; the threshold comes from the table
    assert ("With Holm over 12 comparisons, a comparison needs at least 10 non-tied groups, all in one direction, "
            "to reach p < 0.01, and only if its p is the smallest of the family. 11 of the 12 comparisons have "
            "that many.") in page(holm_family_size="12", min_nontied_groups="10", n_comparisons_that_can_pass="11",
                                  alpha="0.01")
    # the GitHub row and the other views are not shown, nor is the table's own statement
    shown = page()
    assert shown.count("comparisons have that many") == 1 and "GitHub has" not in shown
    assert "the table's own words" not in shown


def test_the_count_of_files_above_100_mb_names_its_release(ctx):
    # no table of the repository records file sizes: the count is typed, with the
    # release it was counted on, and a newer release or paper version does not move it
    text = ("`--max-mb 100` skips re-parsing the files above 100 MB, which in v2.1.0 are the "
            "five largest ontologies")
    assert text in flat(gen_site.page_reproduce(ctx))
    hist = ctx["history"] + [dict(ctx["history"][-1], version="2.2.0", tag="v2.2.0",
                                  zenodo_record="99999999", date="2027-01-01")]
    newer = dict(ctx, history=hist, zenodo_record="99999999", rq_version="v2.2.0")
    assert text in flat(gen_site.page_reproduce(newer))


def test_reproduce_page_follows_the_version(ctx):
    page = gen_site.page_reproduce(ctx)
    assert "--dataset noOBO --expect-n 36" in page and "--expect-n 640" in page
    assert "pipeline/out/rq_v2.1.0" in page


def test_patterns_page_counts_the_patterns_whose_copies_disagree(ctx):
    dn = ctx["pattern_denominators"]
    n_varying = sum(1 for c in dn.values() if len(c) > 1)
    a, b = site_stats.count_words(n_varying, len(dn))
    assert (f"for {a} of the {b} patterns they disagree"
            in flat(gen_site.page_patterns(ctx)))


def test_patterns_page_counts_below_ten_in_words(ctx):
    from collections import Counter
    pats, n = ctx["shipped_patterns"], ctx["n_reused_patterns"]
    first = max(pats, key=lambda p: ctx["pattern_usage"].get(p, 0))

    def page(**kw):
        return flat(gen_site.page_patterns(dict(ctx, **kw)))
    dul = {first: {"n_classes": 79, "n_object_properties": 112, "n_datatype_properties": 5}}
    assert "It declares 79 classes, 112 object properties and 5 data properties." in page(pattern_stats=dul)
    few = {first: {"n_classes": 3, "n_object_properties": 2, "n_datatype_properties": 1}}
    assert "It declares three classes, two object properties and one data property." in page(pattern_stats=few)
    ones = {first: {"n_classes": 1, "n_object_properties": 1, "n_datatype_properties": 1}}
    assert "It declares one class, one object property and one data property." in page(pattern_stats=ones)
    assert ("One of them has no retrievable source file and is listed without a rendering."
            in page(n_reused_patterns=len(pats) + 1))
    assert ("Three of them have no retrievable source file and are listed without a rendering."
            in page(n_reused_patterns=len(pats) + 3))
    one_varies = {"a": Counter({3: 2, 4: 1}), "b": Counter({2: 1})}
    assert n >= 10 and f"for 1 of the {n} patterns they disagree" in page(pattern_denominators=one_varies)


def test_changelog_counts_its_versions_in_words(ctx):
    def page(history):
        return flat(gen_site.page_changelog(dict(ctx, history=history)))
    assert "; one version has been published." in page(ctx["history"][:1])
    assert "; three versions have been published." in page(ctx["history"][:3])
    twelve = [dict(ctx["history"][0], version=f"1.{i}.0", date=f"2026-01-{i + 1:02d}") for i in range(12)]
    assert "; 12 versions have been published." in page(twelve)


def test_using_page_counts_below_ten_in_words(ctx):
    def page(n_obo):
        gate = [{"dataset": ds, "kept_reuse": k, "discovered": "100"}
                for ds, k in (("github", "640"), ("noOBO", "36"), ("OBO", n_obo))]
        return flat(gen_site.page_using(dict(ctx, gate=gate)))
    assert ("The DOS-DP portion is 8 ontologies against 640 from GitHub and 36 from Paper &amp; "
            "Repository") in page("8")
    assert "The DOS-DP portion is 1 ontology against 640 from GitHub" in page("1")

    def small(n_obo):
        gate = [{"dataset": ds, "kept_reuse": k, "discovered": "100"}
                for ds, k in (("github", "9"), ("noOBO", "3"), ("OBO", n_obo))]
        return flat(gen_site.page_using(dict(ctx, gate=gate)))
    assert "The DOS-DP portion is one ontology against nine from GitHub and three from Paper &amp; " in small("1")


def test_rq3_failures_are_counted_in_words(ctx):
    def page(failed, compared):
        comp = [dict(r, n_hosts_failed=str(failed), n_hosts_compared=str(compared)) if r["dataset"] == "github"
                else r for r in ctx["rq"]["rq3_comparison"]]
        return flat(gen_site.page_rqs(dict(ctx, rq=dict(ctx["rq"], rq3_comparison=comp))))
    assert "On GitHub 1 ontology file could not be loaded, so 639 are compared." in page(1, 639)
    assert "On GitHub 3 ontology files could not be loaded, so 637 are compared." in page(3, 637)
    assert "On GitHub two ontology files could not be loaded, so seven are compared." in page(2, 7)
    assert "On GitHub 14 ontology files could not be loaded, so 626 are compared." in page(14, 626)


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


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.org",
                    *args], check=True, capture_output=True)


@pytest.fixture()
def tagged_repo(tmp_path, monkeypatch):
    """A repository with v2.1.0 on its first commit and a second commit after it;
    git reads none of the user's own settings."""
    empty = tmp_path / "empty.gitconfig"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "release")
    _git(repo, "tag", "v2.1.0")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "results")
    monkeypatch.chdir(repo)
    return repo


@pytest.mark.parametrize("kind", [[], ["-a", "-m", "paper"]], ids=["lightweight", "annotated"])
def test_a_tag_that_is_not_a_version_does_not_name_the_site(tagged_repo, kind):
    # a tag such as tgdk-revision-1 on a later commit would otherwise become the home
    # page's version badge and the citation key ("odp_reuse_tgdk-reision-1")
    _git(tagged_repo, "tag", *kind, "tgdk-revision-1")
    assert gen_site.git_version() == "v2.1.0"
