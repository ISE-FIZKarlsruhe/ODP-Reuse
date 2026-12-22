"""Every chart container on the generated pages (docs/*.md) has a renderer in viz.js CHARTS,
and every renderer in CHARTS has a container on some page."""
import re
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "docs"
VIZ = DOCS / "javascripts" / "viz.js"

# Containers that load a payload (data-src) but are not viz.js charts:
# id -> (the script that draws it, the code in that script that finds the container)
NOT_CHARTS = {"odp-viewer": ("viewer.js", "document.getElementById('odp-viewer')")}


def pages() -> dict:
    """{page name: text} of the generated pages."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(DOCS.glob("*.md"))}


def containers(texts: dict) -> list:
    """(page, id) of every element that is a chart (class odp-viz) or loads a payload (data-src)."""
    out = []
    for page, text in texts.items():
        for tag in re.findall(r"<div\b[^>]*>", text):
            a = dict(re.findall(r'([\w-]+)="([^"]*)"', tag))
            if "odp-viz" in a.get("class", "").split() or "data-src" in a:
                out.append((page, a.get("id", "")))
    return out


def renderers(src: str) -> dict:
    """{container id: function name} of viz.js CHARTS."""
    block = re.search(r"const CHARTS = \{(.*?)\};", src, re.S).group(1)
    return dict(re.findall(r"'([\w-]+)'\s*:\s*(\w+)", block))


def problems(texts: dict, src: str) -> list:
    found, charts = containers(texts), renderers(src)
    ids = {i for _, i in found}
    out = [f"{page}: a chart container without an id" for page, i in found if not i]
    out += [f"{page}: #{i} has no renderer in viz.js CHARTS" for page, i in found
            if i and i not in charts and i not in NOT_CHARTS]
    out += [f"{page}: #{i} appears {n} times; viz.js draws only the first"
            for (page, i), n in sorted(Counter(found).items()) if i and n > 1]
    out += [f"viz.js CHARTS['{k}'] is on no page" for k in sorted(charts) if k not in ids]
    out += [f"viz.js CHARTS['{k}'] names {fn}, which viz.js does not define"
            for k, fn in sorted(charts.items()) if not re.search(rf"\bfunction {fn}\(", src)]
    return out


def test_every_chart_on_a_page_has_a_renderer_and_every_renderer_a_page():
    assert renderers(VIZ.read_text(encoding="utf-8")), "CHARTS not found in viz.js"
    assert problems(pages(), VIZ.read_text(encoding="utf-8")) == []


def test_containers_that_viz_js_does_not_draw_are_drawn_elsewhere():
    ids = {i for _, i in containers(pages())}
    charts = renderers(VIZ.read_text(encoding="utf-8"))
    for cid, (script, lookup) in NOT_CHARTS.items():
        assert cid in ids, f"#{cid} is on no page: drop it from NOT_CHARTS"
        assert cid not in charts, f"#{cid} is a viz.js chart: drop it from NOT_CHARTS"
        assert lookup in (DOCS / "javascripts" / script).read_text(encoding="utf-8"), (cid, script)


def swap(text: str, old: str, new: str) -> str:
    assert old in text, old            # a negative case must change something
    return text.replace(old, new, 1)


# Each case breaks a copy of the real pages or of viz.js; the guard must name the break.
BREAKS = {
    "a renderer removed": (None, ("'odp-kdist': kHist,", ""),
                           ["stats.md: #odp-kdist has no renderer in viz.js CHARTS"]),
    "a wrong id on a page": (("stats.md", 'id="odp-kdist"', 'id="odp-kdsit"'), None,
                             ["stats.md: #odp-kdsit has no renderer in viz.js CHARTS",
                              "viz.js CHARTS['odp-kdist'] is on no page"]),
    "a renderer for no page": (None, ("'odp-kdist': kHist,", "'odp-kdist': kHist, 'odp-gone': kHist,"),
                               ["viz.js CHARTS['odp-gone'] is on no page"]),
    "a renderer that is not defined": (None, ("async function kHist(", "async function kHistogram("),
                                       ["viz.js CHARTS['odp-kdist'] names kHist, which viz.js does not define"]),
    "a payload container without the chart class": (
        ("stats.md", '<div id="odp-kdist" class="odp-viz"', '<div id="odp-kd" class="viz"'), None,
        ["stats.md: #odp-kd has no renderer in viz.js CHARTS", "viz.js CHARTS['odp-kdist'] is on no page"]),
    "a chart twice on one page": (
        ("stats.md", "## Coverage", '<div id="odp-licences" class="odp-viz"></div>\n\n## Coverage'), None,
        ["stats.md: #odp-licences appears 2 times; viz.js draws only the first"]),
}


@pytest.mark.parametrize("case", sorted(BREAKS))
def test_the_guard_names_a_break(case):
    page_edit, viz_edit, expected = BREAKS[case]
    texts, src = pages(), VIZ.read_text(encoding="utf-8")
    if page_edit:
        name, old, new = page_edit
        texts[name] = swap(texts[name], old, new)
    if viz_edit:
        src = swap(src, *viz_edit)
    assert problems(texts, src) == expected
