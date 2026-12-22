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
    # no hash, or a heading's anchor: nothing for the viewer
    assert node('["#nothing", "", "#", "#draw-a-pattern-or-an-ontology"].map(v.parseHash)') == [None] * 4


# links the viewer cannot read: no key, a broken %-escape, an ontology key
# without "<dataset>/<id>", an unknown name
BAD_LINKS = ["#pattern=", "#pattern=%E0%A4%A", "#pattern=%20", "#ontology=github", "#ontology=github/",
             "#ontology=/x", "#foo=bar"]


def test_links_the_viewer_cannot_read_are_told_apart():
    assert node(f'{json.dumps(BAD_LINKS)}.map(v.parseHash)') == [{"bad": True}] * len(BAD_LINKS)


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
             "patterns": {"DUL": {"graph": "graphs/patterns/DUL.json", "left_out": ""},
                          "chs": {"graph": None, "left_out": "a fixture reason"}}}
    got = node(f'["ontology OBO/cl", "ontology github/zz", "ontology github/w", "pattern nope", "pattern chs", '
               f'"ontology github/a", "pattern DUL"].map(s => v.entryFor({json.dumps(index)}, ...s.split(" ")))')
    assert [g["reason"] for g in got[:5]] == ["DOS-DP ontologies are not drawn here", "not in this release",
                                             "turtle: bad IRI", "not in this release", "a fixture reason"]
    assert all(g["entry"] is None for g in got[:5])
    assert got[5]["entry"]["graph"] == "graphs/hosts/github/a.json" and got[6]["reason"] == ""


def node_async(body: str):
    code = (f"const v = require({json.dumps(str(VIEWER))});\n(async () => {{\n{body}\n}})()"
            ".catch(e => { console.error(e); process.exit(1); });")
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


STUBS = """
const calls = [];
let finishSlow, mountedIsCurrent, address = "";
const index = {ontologies: {"github/slow": {graph: "graphs/hosts/github/slow.json"},
                            "github/gone": {graph: "graphs/hosts/github/gone.json"},
                            "github/w": {graph: null, left_out: "turtle: bad IRI"}},
               patterns: {DUL: {graph: "graphs/patterns/DUL.json"}}};
const deps = {
  index: () => index, name: (kind, key) => key,
  status: v.createStatus((text, err) => calls.push(["status", text, Boolean(err)])),
  scroll: () => calls.push(["scroll"]),
  load: rel => rel.includes("slow") ? new Promise(r => { finishSlow = () => r({id: "slow"}); })
       : rel.includes("gone") ? Promise.reject(new Error("404")) : Promise.resolve({id: rel}),
  mount: (kind, key, entry, graph, isCurrent) => { calls.push(["mount", key]); mountedIsCurrent = isCurrent; },
  setHash: h => { calls.push(["hash", h]); address = h; },
};
const show = v.createShow(deps);
const follow = link => { address = link; return v.followHash(link, show, deps); };   // the visitor follows a link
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
    assert got["mounts"] == ["DUL"] and got["hashes"] == ["#pattern=DUL", "#pattern=DUL"]


def test_asking_again_for_the_graph_drawn_puts_its_link_in_the_address_bar():
    """After a link that drew nothing (one the viewer cannot read, a refused key, a slow
    graph the visitor does not wait for), a click on the graph drawn puts its link back
    in the address bar. Asking again from the address bar sets nothing."""
    got = node_async(STUBS + """
    await show("pattern", "DUL", {});
    const runs = {};
    for (const link of ["#foo=bar", "#ontology=github/w", "#ontology=github/slow"]) {
      const first = follow(link);
      const again = await show("pattern", "DUL", {});   // a click on DUL
      if (link.endsWith("slow")) finishSlow();
      runs[link] = {first: await first, again, address, current: mountedIsCurrent(),
                    drawn: calls.filter(c => c[0] === "mount").map(c => c[1])};
    }
    calls.length = 0;
    runs.back = {back: await follow("#pattern=DUL"), hashes: calls.filter(c => c[0] === "hash")};
    console.log(JSON.stringify(runs));
    """)
    after = {"again": "same", "address": "#pattern=DUL", "current": True, "drawn": ["DUL"]}
    assert got["#foo=bar"] == dict(after, first="not understood")
    assert got["#ontology=github/w"] == dict(after, first="refused")
    assert got["#ontology=github/slow"] == dict(after, first="superseded")
    assert got["back"] == {"back": "same", "hashes": []}


def test_asking_again_for_the_graph_drawn_drops_an_earlier_selection():
    """Draw DUL, pick another graph, then DUL again: everything is as it was right after DUL's draw.
    A graph still loading is not drawn over it, a file that fails to load says nothing,
    the status line is clear, and DUL's draw is the current request again."""
    got = node_async(STUBS + """
    await show("pattern", "DUL", {});
    const runs = {};
    for (const other of ["github/w", "github/gone", "github/slow"]) {   // refused, missing, still loading
      calls.length = 0;
      const first = show("ontology", other, {scroll: true});
      const again = await show("pattern", "DUL", {});
      if (other === "github/slow") finishSlow();
      runs[other] = {first: await first, again, drawn: calls.filter(c => c[0] === "mount").map(c => c[1]),
                     last: calls[calls.length - 1], current: mountedIsCurrent()};
    }
    console.log(JSON.stringify(runs));
    """)
    after = {"again": "same", "drawn": [], "last": ["status", "", False], "current": True}
    assert got == {"github/w": dict(after, first="refused"), "github/gone": dict(after, first="missing"),
                   "github/slow": dict(after, first="superseded")}


def test_a_graph_that_cannot_be_mounted_keeps_its_message_and_is_tried_again():
    """The page's mount says why it cannot draw (no graph panel) and returns false: the
    message stays, nothing counts as drawn, the address bar is left alone, and asking
    for the same graph again tries again."""
    got = node_async(STUBS + """
    let panel = false;
    const page = v.createShow(Object.assign({}, deps, {mount: (kind, key, entry, graph, isCurrent) => {
      if (!panel) { deps.status("The graph panel is not available on this page.", true); return false; }
      deps.mount(kind, key, entry, graph, isCurrent);
    }}));
    const first = await page("pattern", "DUL", {});
    const told = calls.splice(0);
    panel = true;
    const second = await page("pattern", "DUL", {});
    console.log(JSON.stringify({first, told, second, calls}));
    """)
    assert got["first"] == "not mounted"
    assert got["told"][-1] == ["status", "The graph panel is not available on this page.", True]
    assert not [c for c in got["told"] if c[0] in ("mount", "hash")]
    assert got["second"] == "drawn" and got["calls"][-3:] == [["mount", "DUL"], ["hash", "#pattern=DUL"],
                                                              ["status", "", False]]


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


def test_a_link_the_viewer_cannot_read_gets_a_message_and_the_graph_stays():
    got = node_async(STUBS + """
    await show("pattern", "DUL", {});
    calls.length = 0;
    const bad = [];
    for (const h of BAD_LINKS) bad.push(await v.followHash(h, show, deps));
    const told = calls.splice(0);
    const back = await v.followHash("#pattern=DUL", show, deps);   // Back, to the link of the graph drawn
    const backCalls = calls.splice(0);
    const quiet = [await v.followHash("", show, deps), await v.followHash("#browse", show, deps)];
    console.log(JSON.stringify({bad, told, back, backCalls, quiet, quietCalls: calls.length}));
    """.replace("BAD_LINKS", json.dumps(BAD_LINKS)))
    assert got["bad"] == ["not understood"] * len(BAD_LINKS)
    told = got["told"]
    assert told[0::2] == [["scroll"]] * len(BAD_LINKS)               # each message is scrolled into view
    assert [(c[0], c[1].split(" is not understood.")[0], c[2]) for c in told[1::2]] == \
        [("status", "The link " + h, True) for h in BAD_LINKS]
    # Back to DUL's link: DUL is still the graph drawn, and the message about #foo=bar goes
    assert got["back"] == "same" and got["backCalls"] == [["scroll"], ["status", "", False]]
    assert got["quiet"] == ["ignored", "ignored"] and got["quietCalls"] == 0   # no hash, or a heading's anchor


def test_leaving_a_link_for_a_hash_the_viewer_ignores_clears_the_message_it_caused():
    """A link the viewer cannot read, an unknown key, a refused key or a missing file,
    reached through a link: once the address bar moves on to a heading's anchor (or no
    hash), the message goes. A second such hash finds nothing to clear."""
    got = node_async(STUBS + """
    await show("pattern", "DUL", {});
    const out = {};
    for (const link of ["#foo=bar", "#pattern=nope", "#ontology=github/w", "#ontology=github/gone"]) {
      await follow(link);
      calls.length = 0;
      out[link] = [await follow("#browse"), await follow(""), calls.splice(0)];
    }
    console.log(JSON.stringify(out));
    """)
    assert got == {link: ["ignored", "ignored", [["status", "", False]]]
                   for link in ["#foo=bar", "#pattern=nope", "#ontology=github/w", "#ontology=github/gone"]}


def test_a_loading_line_and_the_message_of_a_click_stay_when_the_hash_moves_on():
    got = node_async(STUBS + """
    await show("pattern", "DUL", {});
    const quiet = async () => { calls.length = 0; await follow("#browse"); return calls.splice(0); };
    const out = {};
    const slow = follow("#ontology=github/slow");            // a link whose graph is still loading
    out.loading = await quiet();
    finishSlow();
    out.slow = await slow;
    await show("ontology", "github/w", {scroll: true});      // a click: refused
    out.refused = await quiet();
    await show("ontology", "github/gone", {scroll: true});   // a click: the file is missing
    out.missing = await quiet();
    await follow("#foo=bar");
    await show("ontology", "github/w", {scroll: true});      // a click after a link the viewer cannot read
    out.clickAfterLink = await quiet();
    console.log(JSON.stringify(out));
    """)
    assert got == {"loading": [], "slow": "drawn", "refused": [], "missing": [], "clickAfterLink": []}


INHERITED = ["constructor", "toString", "__proto__", "hasOwnProperty", "valueOf"]


def test_inherited_object_keys_are_unknown_keys():
    """#pattern=constructor and the like name no graph: they get the message of any unknown key."""
    got = node_async(STUBS + """
    const out = {links: [], reasons: [], names: [], searches: []};
    for (const k of INHERITED) {
      out.links.push(await v.followHash("#pattern=" + k, show, deps));
      out.reasons.push(v.entryFor(index, "ontology", k).reason, v.entryFor(index, "ontology", "github/" + k).reason);
      out.names.push(v.nameOf("ontology", k + "/x"));
      out.searches.push(v.searchKey(index, k, "") || null);
    }
    out.messages = calls.filter(c => c[0] === "status").map(c => c[1]);
    console.log(JSON.stringify(out));
    """.replace("INHERITED", json.dumps(INHERITED)))
    assert got["links"] == ["refused"] * len(INHERITED)
    assert got["messages"] == [k + ": not in this release." for k in INHERITED]
    assert set(got["reasons"]) == {"not in this release"}
    assert got["names"] == [k + " ontology x" for k in INHERITED]
    assert got["searches"] == [None] * len(INHERITED)


def test_dos_dp_keys_are_named_as_every_page_names_that_source():
    """A link to an OBO key is refused under the name DOS-DP; a link the viewer cannot
    read still lists only the sources it draws."""
    got = node_async(STUBS + """
    const names = ["OBO/go", "github/a", "noOBO/p"].map(k => v.nameOf("ontology", k));
    const named = v.createShow(Object.assign({}, deps, {name: v.nameOf}));
    await named("ontology", "OBO/go", {});
    const refused = calls[calls.length - 1][1];
    await v.followHash("#foo=bar", show, deps);
    console.log(JSON.stringify({names, refused, told: calls[calls.length - 1][1]}));
    """)
    assert got["names"] == ["DOS-DP ontology go", "GitHub ontology a", "Paper & Repository ontology p"]
    assert got["refused"] == "DOS-DP ontology go: DOS-DP ontologies are not drawn here."
    assert got["told"] == ("The link #foo=bar is not understood. Links look like #pattern=<name>, "
                           "#ontology=github/<identifier> or #ontology=noOBO/<identifier>.")


def test_the_graph_cache_keeps_only_the_most_recent_files():
    got = node_async("""
    const fetched = [];
    const get = v.createCache(2, url => { fetched.push(url); return Promise.resolve(url); });
    for (const u of ["a", "b", "a", "c", "a", "b"]) await get(u);
    console.log(JSON.stringify(fetched));
    """)
    assert got == ["a", "b", "c", "b"]           # b was dropped when c came; a stayed recent


FAKE_CY = """
// A Cytoscape core as far as the highlight's stylesheet goes. As in Cytoscape,
// cy.style(json) puts a new stylesheet in place and updates it, and update()
// emits one 'style' event per element on the core. Classes are left out:
// Cytoscape keeps them on the elements when the stylesheet is replaced.
function fakeCy(elements) {
  const listeners = [], scratch = {};
  let depth = 0;
  const emit = () => {
    if (++depth > 20) throw new Error("'style' events that call each other without end");
    try { for (let i = 0; i < elements; i++) listeners.slice().forEach(fn => fn({type: "style"})); }
    finally { depth--; }
  };
  const sheetOf = rules => ({
    rules: rules.map(r => ({selector: r.selector, style: Object.assign({}, r.style)})),
    selector(s) { this.rules.push({selector: s, style: {}}); return this; },
    style(props) { Object.assign(this.rules[this.rules.length - 1].style, props); return this; },
    update() { emit(); return this; },
  });
  let sheet = sheetOf([{selector: "node", style: {"background-color": "#eeeeee"}}]);
  const cy = {
    style(json) { if (json) { sheet = sheetOf(json); sheet.update(); } return sheet; },
    scratch(k, v) { if (v === undefined) return scratch[k]; scratch[k] = v; return cy; },
    on(type, fn) { if (type === "style") listeners.push(fn); return cy; },
    listeners: () => listeners.length,
    selectors: () => sheet.rules.map(r => r.selector),
  };
  return cy;
}
"""


def test_the_highlight_survives_a_new_stylesheet():
    """ontoink's Style select replaces the whole stylesheet (applyStylePreset calls
    cy.style(sheet)): the highlight's rules come back in the new sheet, once."""
    got = node_async(FAKE_CY + """
    const cy = fakeCy(3), color = () => "#ff2e63";
    v.ensureHighlightStyle(cy, color);
    v.ensureHighlightStyle(cy, color);                 // a second highlight: a pattern of the table
    const first = cy.selectors();
    cy.style([{selector: "node", style: {"background-color": "#ffffff"}}, {selector: "edge", style: {}}]);
    const swapped = cy.selectors();
    cy.style().update();                                // a later change of classes
    v.ensureHighlightStyle(cy, color);
    const hl = cy.style().rules.find(r => r.selector === "node.odp-hl");
    console.log(JSON.stringify({first, swapped, later: cy.selectors(), listeners: cy.listeners(),
                                colour: hl ? hl.style["border-color"] : null}));
    """)
    rules = ["node.odp-hl", "edge.odp-hl", ".odp-dim"]
    assert got["first"] == ["node"] + rules
    assert got["swapped"] == ["node", "edge"] + rules
    assert got["later"] == got["swapped"] and got["listeners"] <= 1
    assert got["colour"] == "#ff2e63"


def ontology(patterns):
    return {"dataset": "github", "id": "x", "source_url": "https://example.org/x.owl", "repository": "",
            "licence": "MIT", "format": "xml", "entities": 12, "triples": 40,
            "graph": "graphs/hosts/github/x.json", "patterns": patterns}


def reuse(pattern, iris, not_drawn):
    return {"pattern": pattern, "coverage_pct": 25.0, "complete": False, "imports": False,
            "iris": iris, "not_drawn": [{"iri": i, "reason": r} for i, r in not_drawn]}


A, R, S = "https://example.org/x#Agent", "https://example.org/x#hasRole", "https://example.org/x#Situation"
NONE_DRAWN = ontology([reuse("agentrole", [A, R], [(A, "declared_only"), (R, "property_axioms_only")]),
                       reuse("situation", [S], [(S, "in_class_expression")])])
SOME_DRAWN = ontology([reuse("agentrole", [A, R], [(R, "property_axioms_only")]), reuse("situation", [S], [])])
ALL_DRAWN = ontology([reuse("agentrole", [A, R], []), reuse("situation", [S], [])])
ONE_UNDRAWN = ontology([reuse("agentrole", [A, R], [(A, "declared_only"), (R, "property_axioms_only")]),
                        reuse("situation", [S], [])])


def test_an_ontology_whose_reused_entities_are_not_drawn_says_so():
    """Nothing to highlight: the panel says so in one sentence and opens the list of
    the reused entities the drawing does not show, with their reasons."""
    got = node(f'{json.dumps([NONE_DRAWN, SOME_DRAWN, ALL_DRAWN])}.map(e => v.infoHtml("ontology", "github/x", e))')
    none, some, every = (" ".join(h.split()) for h in got)
    said = "The drawing shows none of the reused entities, so nothing is highlighted"
    assert said in none and "<details open>" in none and none.count("<li>") == 3
    assert "only declared or annotated" in none and "only inside a class expression" in none
    assert said not in some and "<details>" in some and some.count("<li>") == 1
    assert said not in every and "<details" not in every


def pattern_rows(html: str) -> dict:
    """{pattern: its row} of the table in an ontology's info panel."""
    return {r.split('data-pattern="')[1].split('"')[0]: r for r in html.split("<tr>")[2:]}


def test_a_pattern_whose_reused_entities_are_not_drawn_says_so():
    """A pattern none of whose reused entities the drawing shows says so in its row, its
    button (which would highlight nothing) is off, and the list of the entities the
    drawing does not show is open. Patterns with some entities drawn are unchanged."""
    got = node(f'{json.dumps([ONE_UNDRAWN, SOME_DRAWN, ALL_DRAWN, NONE_DRAWN])}'
               '.map(e => v.infoHtml("ontology", "github/x", e))')
    one, some, every, none = (" ".join(h.split()) for h in got)
    note = "(the drawing shows none of them)"
    rows = pattern_rows(one)
    assert "disabled" in rows["agentrole"] and note in rows["agentrole"]
    assert "disabled" not in rows["situation"] and note not in rows["situation"]
    assert "<details open>" in one and one.count("<li>") == 2
    assert "The drawing shows none of the reused entities" not in one     # the ontology's sentence (V3)
    assert all("disabled" not in h and note not in h for h in (some, every))
    assert all("disabled" in row and note in row for row in pattern_rows(none).values())
