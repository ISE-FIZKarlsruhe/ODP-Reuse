"""The site's configuration and its Pages workflow."""
import re
from pathlib import Path

import publish_harvest

REPO = Path(__file__).resolve().parents[2]
MK = (REPO / "mkdocs.yml").read_text(encoding="utf-8")
WF = (REPO / ".github/workflows/pages.yml").read_text(encoding="utf-8")


def test_instant_navigation_is_off_while_ontoink_is_on():
    # ontoink mounts graphs on DOMContentLoaded only, so a graph on a page
    # reached by an in-site click was never drawn (ontoboard made the same call)
    assert re.search(r"^\s*-\s*ontoink\b", MK, re.M)
    assert not re.search(r"^\s*-\s*navigation\.instant\s*$", MK, re.M)


def test_fonts_and_scripts_are_served_from_the_site():
    assert re.search(r"^\s*-\s*privacy\b", MK, re.M)


def test_the_pages_workflow_pins_guards_and_watches_the_new_inputs():
    assert not re.search(r"^\s*release:", WF, re.M)       # never fired: workflow-token releases
    assert "pip install -r pipeline/requirements-site.txt" in WF
    assert "navigation.instant" in WF                     # the guard step
    for p in ("scholar/input/*.csv", "pipeline/out/dates/**", "pipeline/site_*.py",
              "pipeline/requirements-site.txt", "pipeline/publish_harvest.py",
              "pipeline/zenodo_publish.py"):
        assert f"'{p}'" in WF, p


def test_graphs_are_built_without_reasoning():
    # OWL-RL inferences in DUL's graph took 23 s and are not part of the release
    assert WF.count("ONTOINK_REASONER: none") >= 2        # generate and build steps


def test_site_requirements_are_pinned():
    pins = publish_harvest.read_pins(REPO / "pipeline/requirements-site.txt")
    assert pins["mkdocs-material"] == "9.8.3" and pins["rdflib"] == "7.6.0"
    assert pins["ontoink"] == "0.9.0"                      # deref switch, destroy(), members


def test_the_workflow_builds_graphs_before_the_pages():
    assert WF.index("site_graphs.py build") < WF.index("gen_site.py --release")
    assert "site_graphs.py md5 --release release-iri >> \"$GITHUB_OUTPUT\"" in WF
    assert "key: corpus-zip-${{ steps.corpus.outputs.md5 }}" in WF
    for p in ("pipeline/odpqual/**", "pipeline/odpstats/**"):
        assert f"'{p}'" in WF, p


def test_the_built_graphs_are_not_committed():
    import shutil
    import subprocess
    if not shutil.which("git"):
        import pytest
        pytest.skip("git not found")
    for f in ("docs/graphs/hosts/github/x.json", "docs/graphs/patterns/DUL.json", "docs/data/viewer.json"):
        assert subprocess.run(["git", "check-ignore", "-q", f], cwd=REPO).returncode == 0, f


def test_ontoink_sends_nothing_to_other_sites_and_the_viewer_is_loaded():
    import yaml
    cfg = yaml.load((REPO / "mkdocs.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    plugin = next(p["ontoink"] for p in cfg["plugins"] if isinstance(p, dict) and "ontoink" in p)
    assert (plugin["deref"], plugin["browser_reasoning"]) == ("false", "false")
    assert "javascripts/viewer.js" in cfg["extra_javascript"]


def test_the_graphs_are_rebuilt_only_when_what_they_come_from_changes():
    # building all graphs takes ~20 minutes: a docs-only push reuses them, and asks
    # nothing of Zenodo (the md5 step, the zip's cache and the build run on a miss only)
    assert "id: graphs" in WF
    key = WF[WF.index("key: graphs-"):].split("\n", 1)[0]
    assert "steps.corpus.outputs.md5" not in key
    for f in ("pipeline/site_graphs.py", "pipeline/site_rdf.py", "pipeline/site_stats.py", "pipeline/odpqual/**",
              "pipeline/odpstats/**", "pipeline/publish_harvest.py", "pipeline/requirements-site.txt",
              "docs/patterns/*.ttl", "release-iri/MANIFEST.csv", "release-iri/provenance.csv",
              "release-iri/archive.json", "release-iri/views/**", "release-iri/evidence/**"):
        assert f"'{f}'" in key, f
    assert WF.index("id: graphs") < WF.index("id: corpus")
    miss = "if: steps.graphs.outputs.cache-hit != 'true'"
    for step in ("id: corpus", "key: corpus-zip-", "site_graphs.py build"):
        i = WF.index(step)
        block = WF[WF.rfind("- ", 0, i):WF.find("\n      - ", i)]
        assert miss in block, step


def test_deep_links_survive_scrolling():
    # Material's navigation.tracking rewrites the hash with the heading in view after
    # every scroll, which replaced #ontology=... within a second
    import yaml
    cfg = yaml.load((REPO / "mkdocs.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert "navigation.tracking" not in cfg["theme"]["features"]
