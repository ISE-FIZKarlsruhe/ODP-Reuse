"""The pure helpers of docs/javascripts/viewer.js, run in Node."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

VIEWER = Path(__file__).resolve().parents[2] / "docs" / "javascripts" / "viewer.js"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node not found")


def node(expr: str):
    code = f"const v = require({json.dumps(str(VIEWER))}); console.log(JSON.stringify({expr}));"
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_hash_round_trip_keeps_dotted_stems():
    assert node('v.parseHash(v.hashFor("pattern", "culturalheritagesurvey.owl"))') == \
        {"kind": "pattern", "key": "culturalheritagesurvey.owl"}
    assert node('v.parseHash(v.hashFor("ontology", "github/a b&c.owl"))') == \
        {"kind": "ontology", "key": "github/a b&c.owl"}
    assert node('[v.parseHash("#nothing"), v.parseHash(""), v.parseHash("#pattern=%E0%A4%A")]') == [None, None, None]


def test_highlight_targets_include_edges_and_expression_members():
    graph = {"nodes": [{"data": {"id": "http://x/A", "iri": "http://x/A"}},
                       {"data": {"id": "expr_1", "iri": "", "members": ["http://x/B", "http://x/C"]}},
                       {"data": {"id": "lit_1", "iri": ""}}],
             "edges": [{"data": {"id": "e_0", "iri": "http://x/p", "source": "http://x/A", "target": "expr_1"}},
                       {"data": {"id": "e_1", "iri": "http://x/q", "source": "http://x/A", "target": "lit_1"}}]}
    got = node(f'v.highlightTargets({json.dumps(graph)}, ["http://x/A", "http://x/C", "http://x/p"])')
    assert got == {"nodes": ["http://x/A", "expr_1"], "edges": ["e_0"]}


def test_keys_outside_the_viewer_explain_themselves():
    index = {"ontologies": {"github/a": {"graph": "graphs/hosts/github/a.json", "left_out": ""},
                            "github/w": {"graph": None, "left_out": "turtle: bad IRI"}},
             "patterns": {"DUL": {"graph": "graphs/patterns/DUL.json"}}}
    got = node(f'["ontology OBO/cl", "ontology github/zz", "ontology github/w", "pattern nope", '
               f'"ontology github/a", "pattern DUL"].map(s => v.entryFor({json.dumps(index)}, ...s.split(" ")))')
    assert [g["reason"] for g in got[:4]] == ["DOS-DP ontologies are not drawn here", "not in this release",
                                             "turtle: bad IRI", "not in this release"]
    assert all(g["entry"] is None for g in got[:4])
    assert got[4]["entry"]["graph"] == "graphs/hosts/github/a.json" and got[5]["reason"] == ""


def node_async(body: str):
    code = (f"const v = require({json.dumps(str(VIEWER))});\n(async () => {{\n{body}\n}})()"
            ".catch(e => { console.error(e); process.exit(1); });")
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


STUBS = """
const calls = [];
let finishSlow;
const index = {ontologies: {"github/slow": {graph: "graphs/hosts/github/slow.json"},
                            "github/gone": {graph: "graphs/hosts/github/gone.json"},
                            "github/w": {graph: null, left_out: "turtle: bad IRI"}},
               patterns: {DUL: {graph: "graphs/patterns/DUL.json"}}};
const deps = {
  index: () => index, name: (kind, key) => key,
  status: (text, err) => calls.push(["status", text, Boolean(err)]),
  scroll: () => calls.push(["scroll"]),
  load: rel => rel.includes("slow") ? new Promise(r => { finishSlow = () => r({id: "slow"}); })
       : rel.includes("gone") ? Promise.reject(new Error("404")) : Promise.resolve({id: rel}),
  mount: (kind, key) => calls.push(["mount", key]),
  setHash: h => calls.push(["hash", h]),
};
const show = v.createShow(deps);
"""


def test_only_the_latest_selection_is_drawn():
    got = node_async(STUBS + """
    const first = show("ontology", "github/slow", {scroll: true});
    const second = await show("pattern", "DUL", {scroll: true});
    finishSlow();
    const late = await first;
    const again = await show("pattern", "DUL", {});
    console.log(JSON.stringify({late, second, again, mounts: calls.filter(c => c[0] === "mount").map(c => c[1]),
                                hashes: calls.filter(c => c[0] === "hash").map(c => c[1])}));
    """)
    assert got["late"] == "superseded" and got["second"] == "drawn" and got["again"] == "same"
    assert got["mounts"] == ["DUL"] and got["hashes"] == ["#pattern=DUL"]


def test_a_refused_or_missing_selection_scrolls_to_its_message_first():
    got = node_async(STUBS + """
    const refused = await show("ontology", "github/w", {scroll: true});
    const missing = await show("ontology", "github/gone", {scroll: true});
    console.log(JSON.stringify({refused, missing, calls}));
    """)
    assert got["refused"] == "refused" and got["missing"] == "missing"
    c = got["calls"]
    assert c[0] == ["scroll"] and c[1] == ["status", "github/w: turtle: bad IRI.", True]
    assert c[2] == ["scroll"] and c[-1][0] == "status" and c[-1][2] is True and "missing" in c[-1][1]
    assert not [x for x in c if x[0] == "mount"]


def test_the_graph_cache_keeps_only_the_most_recent_files():
    got = node_async("""
    const fetched = [];
    const get = v.createCache(2, url => { fetched.push(url); return Promise.resolve(url); });
    for (const u of ["a", "b", "a", "c", "a", "b"]) await get(u);
    console.log(JSON.stringify(fetched));
    """)
    assert got == ["a", "b", "c", "b"]           # b was dropped when c came; a stayed recent
