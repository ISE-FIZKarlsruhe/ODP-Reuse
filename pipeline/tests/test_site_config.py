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
    assert pins["ontoink"] == "0.8.2"
