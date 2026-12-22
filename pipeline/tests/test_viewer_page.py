"""The graph viewer on the patterns page, and the file formats on the Statistics page."""
import json
from pathlib import Path

import pytest

import gen_site
import site_stats

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def ctx(monkeypatch):
    monkeypatch.chdir(REPO)
    c = gen_site.build_ctx(gen_site.parse_args(["--allow-missing-results"]))
    c.update(shipped_patterns=["DUL", "agentrole", "culturalheritagesurvey.owl"], pattern_stats={},
             n_reused_patterns=3)
    return c


def flat(s: str) -> str:
    return " ".join(s.split())


def test_patterns_page_keeps_dul_first_and_adds_the_viewer(ctx):
    page = gen_site.page_patterns(ctx)
    assert page.index('id="odp-viewer"') < page.index("```ontoink") < page.index("source: patterns/DUL.ttl")
    text = flat(page)
    assert "email addresses were removed" in text and "DOS-DP ontologies are not drawn" in text


def test_a_chip_is_said_to_draw_its_pattern_in_the_panel_too(ctx):
    # viz.js: a chip isolates its pattern in the graph above and sends "odp:select",
    # on which the panel below draws it
    page = gen_site.page_patterns(ctx)
    assert page.index('id="odp-constellation"') < page.index('class="odp-chip"') < page.index('id="odp-viewer"')
    assert ("Click a chip to isolate that pattern in the graph above and draw it in the panel below."
            in flat(page))


def test_constellation_ontology_nodes_carry_their_dataset(ctx, tmp_path):
    gen_site.build_payloads(ctx, tmp_path)
    nodes = json.loads((tmp_path / "data" / "constellation.json").read_text(encoding="utf-8"))["nodes"]
    onto = [n for n in nodes if n["kind"] == "ontology"]
    assert onto and {n["dataset"] for n in onto} == {"github", "noOBO"}


def test_formats_come_from_the_viewer_index():
    viewer = {"ontologies": {
        "github/a": {"dataset": "github", "format": "xml"}, "github/b": {"dataset": "github", "format": "turtle"},
        "github/c": {"dataset": "github", "format": "xml"}, "github/d": {"dataset": "github", "format": ""},
        "noOBO/p": {"dataset": "noOBO", "format": "turtle"}}}
    f = site_stats.formats(viewer)
    assert f["github"] == [{"label": "RDF/XML", "n": 2}, {"label": "Turtle", "n": 1},
                           {"label": "not read by the site build", "n": 1}]
    assert f["noOBO"] == [{"label": "Turtle", "n": 1}] and "OBO" not in f


def test_stats_page_shows_formats_when_the_viewer_index_exists(ctx):
    ctx["stats_payload"]["formats"] = site_stats.formats({"ontologies": {"github/a": {"dataset": "github",
                                                                                      "format": "xml"}}})
    page = site_stats.page_stats(ctx)
    assert 'data-key="formats"' in page and "docs/data/viewer.json" in page
    ctx["stats_payload"].pop("formats")
    assert 'data-key="formats"' not in site_stats.page_stats(ctx)


def test_viewer_index_is_a_required_input(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)
    args = gen_site.parse_args(["--out", str(tmp_path)])
    assert (tmp_path / "data" / "viewer.json").as_posix() in gen_site.missing_results(args)
