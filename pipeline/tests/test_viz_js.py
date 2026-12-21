"""Pure parts of docs/javascripts/viz.js, run in Node against small stubs."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

VIZ = Path(__file__).resolve().parents[2] / "docs" / "javascripts" / "viz.js"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node not found")


def js_function(name: str) -> str:
    src = VIZ.read_text(encoding="utf-8")
    i = src.index(f"function {name}(")
    depth = 0
    for k in range(src.index("{", i), len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i:k + 1]
    raise AssertionError(name)


def run_node(code: str):
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_source_panels_exist_before_the_first_one_is_drawn():
    # a panel measures its width when it is drawn; drawn alone in its row, it took the full width
    code = """
    function sel(tag) { const s = {tag, children: [],
        append(t) { const c = sel(t); s.children.push(c); return c; },
        attr() { return s; }, html() { return s; }, node() { return s; }}; return s; }
    const root = sel('div');
    const d3 = {select() { return root; }};
    const sourceColor = () => '#000', esc = s => s;
    """ + js_function("sourcePanels") + """
    const seen = [];
    sourcePanels({}, [['github', 'GitHub'], ['noOBO', 'P'], ['OBO', 'D']],
                 () => seen.push(root.children[0].children.length));
    console.log(JSON.stringify(seen));
    """
    assert run_node(code) == [3, 3, 3]


def test_github_and_paper_repository_share_a_size_scale():
    code = js_function("sizeDomain") + """
    const d = {github: {files: [{entities: 5}, {entities: 50}]},
               noOBO: {files: [{entities: 20}, {entities: 900}]},
               OBO: {files: [{entities: 30000}, {entities: 90000}]}};
    console.log(JSON.stringify(['github', 'noOBO', 'OBO'].map(ds => sizeDomain(d, 'entities', ds))));
    """
    assert run_node(code) == [[5, 900], [5, 900], [30000, 90000]]
