"""The README written into every view states the gate as it is applied.

Every view's README.md is regenerated with each release (build_release.write_view),
so a wrong statement in the template is published six times per version.
"""
import pytest

import build_release


@pytest.fixture(params=["reuse", "complete"])
def text(request, tmp_path):
    level = request.param
    build_release.write_view(tmp_path, "github", level, [], [], eol="\n")
    # Markdown reflows a paragraph: compare with the line breaks folded
    return " ".join((tmp_path / "README.md").read_text(encoding="utf-8").split())


def test_g4_is_stated_with_the_released_threshold(text):
    assert "at least 10 entities" not in text
    assert "at least 1 entity of its own" in text


def test_g2a_is_stated_as_the_gate_applies_it(text):
    assert "pattern-library namespace" not in text
    assert "its `owl:Ontology` IRI is not the ontology IRI of a known pattern" in text


def test_built_ins_are_said_not_to_be_entities(text):
    assert "`xsd:`, `rdf:`, `rdfs:` and `owl:`" in text


def test_the_view_points_into_the_shared_corpus(text):
    # a view holds tables only; its pairs point at ../../corpus
    assert "self-contained" not in text
    assert "`ontologies/<id>/" not in text
    assert "`../../corpus/<portion>/<id>/`" in text
    assert "`../../MANIFEST.csv`" in text and "`../MANIFEST.csv`" not in text
