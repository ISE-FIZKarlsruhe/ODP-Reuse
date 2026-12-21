"""The site's header and tabs stay visible when scrolling (the owner's request, 2026-12-21)."""
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def test_the_header_and_tabs_stay_visible_when_scrolling():
    cfg = yaml.load((REPO / "mkdocs.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    features = cfg["theme"]["features"]
    assert "navigation.tabs.sticky" in features and "header.autohide" not in features
