"""The page half of docs/javascripts/viewer.js (links, events and the panel), run in
Node in a small fake DOM: the viewer's box, one ontoink container and a stand-in for
ontoink. Animation frames wait in a queue that the test runs, so no run depends on
timers. test_viewer_js.py tests the pure helpers."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

VIEWER = Path(__file__).resolve().parents[2] / "docs" / "javascripts" / "viewer.js"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node not found")

PAGE = r"""
const fs = require("fs"), vm = require("vm");
const log = [], frames = [];
let ready = true;    // false: ontoink has not built the graph's instance yet
let panels = 1;      // ontoink containers on the page
const el = props => Object.assign({
  dataset: {}, textContent: "", innerHTML: "", value: "", listeners: {},
  addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); },
  querySelector: () => null, querySelectorAll: () => [],
  scrollIntoView() { log.push(["scroll"]); }, compareDocumentPosition: () => 4,
}, props);
const line = el({error: false});
line.classList = {toggle: (name, on) => { line.error = on; }};
const info = el(), input = el(), source = el(), list = el();
const form = el({querySelector: s => ({input, select: source, datalist: list})[s]});
const box = el({querySelector: s => ({".odp-viewer-status": line, ".odp-viewer-info": info,
                                      ".odp-viewer-search": form})[s]});
box.dataset.src = "data/viewer.json";
const container = el({id: "ontoink-1"});
// a Cytoscape core as far as the highlight goes: a highlight logs the ids it reaches
const elements = ids => ({ids, length: ids.length, union: o => elements(ids.concat(o.ids)),
  difference: () => elements([]), removeClass() { return this; },
  addClass(c) { if (c === "odp-hl") log.push(["highlight", ids.join(" ")]); return this; }});
const sheet = {selector() { return this; }, style() { return this; }, update() { return this; }};
const fakeCy = (scratch = {}) => ({style: () => sheet, on() {}, batch: fn => fn(), animate() {}, fit() {},
  scratch(k, x) { if (x === undefined) return scratch[k]; scratch[k] = x; return this; },
  collection: () => elements([]), getElementById: id => elements([id]), elements: () => elements([])});
const instances = {};
const ontoink = {
  embed(target, opts) { log.push(["embed", opts.graph.file]); instances[target.id] = fakeCy(); return target.id; },
  destroy() {},
  getInstance: id => (ready && instances[id] ? {cy: instances[id]} : null),
};
const A = "https://example.org/x#Agent";
const index = {
  ontologies: {
    "github/x": {dataset: "github", id: "x", source_url: "https://example.org/x.owl", licence: "MIT", format: "xml",
                 entities: 2, triples: 3, graph: "graphs/hosts/github/x.json",
                 patterns: [{pattern: "agentrole", coverage_pct: 10, complete: false, imports: false,
                             iris: [A], not_drawn: []}]},
    "github/w": {dataset: "github", id: "w", graph: null, left_out: "turtle: bad IRI"},
  },
  patterns: {DUL: {library: "ODP", entities: 3, github: 1, noOBO: 0, graph: "graphs/patterns/DUL.json"}},
};
const reply = body => Promise.resolve({ok: true, json: () => Promise.resolve(body)});
const listen = to => (type, fn) => { (to[type] = to[type] || []).push(fn); };
const winListeners = {}, docListeners = {};
const ctx = {
  console, URL, Node: {DOCUMENT_POSITION_FOLLOWING: 4},
  location: {hash: "", href: "https://example.org/site/patterns/"},
  history: {replaceState: (state, title, hash) => { log.push(["address", hash]); ctx.location.hash = hash; }},
  requestAnimationFrame: fn => { frames.push(fn); },
  getComputedStyle: () => ({getPropertyValue: () => ""}),
  fetch: url => reply(url.endsWith("/data/viewer.json") ? index
                      : {file: url.split("/").pop(), nodes: [{data: {id: A, iri: A}}], edges: []}),
  document: {
    currentScript: {src: "https://example.org/site/javascripts/viewer.js"}, readyState: "complete", body: {},
    getElementById: id => (id === "odp-viewer" ? box : null),
    querySelectorAll: s => (s === ".ontoink-container" && panels ? [container] : []),
    addEventListener: listen(docListeners),
  },
  window: {ontoink, addEventListener: listen(winListeners)},
};
const tick = () => new Promise(r => setImmediate(r));     // every pending promise callback has run
const frame = async () => { await tick(); frames.splice(0).forEach(fn => fn()); await tick(); };
async function settle() {                                   // frames until none is asked for
  for (let i = 0; i < 200; i++) {
    await tick();
    if (!frames.length) return;
    frames.splice(0).forEach(fn => fn());
  }
  throw new Error("animation frames without end");
}
const open = hash => {                                      // the page loads with this hash
  ctx.location.hash = hash;
  vm.runInContext(fs.readFileSync(VIEWER, "utf8"), vm.createContext(ctx), {filename: "viewer.js"});
};
const hashTo = hash => { ctx.location.hash = hash; (winListeners.hashchange || []).forEach(fn => fn()); };
const pick = (kind, key) => (docListeners["odp:select"] || []).forEach(fn => fn({detail: {kind, key}}));
const search = q => { input.value = q; form.listeners.submit.forEach(fn => fn({preventDefault() {}})); };
const seen = () => ({status: line.textContent, error: line.error, address: ctx.location.hash,
                     drawn: log.filter(x => x[0] === "embed").map(x => x[1]),
                     highlights: log.filter(x => x[0] === "highlight").map(x => x[1]),
                     addresses: log.filter(x => x[0] === "address").map(x => x[1]),
                     info: info.innerHTML.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim()});
"""


def page(body: str):
    code = (f"const VIEWER = {json.dumps(str(VIEWER))};\n{PAGE}\n(async () => {{\n{body}\n}})()"
            ".catch(e => { console.error(e); process.exit(1); });")
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


A = "https://example.org/x#Agent"
TOLD = ("The link #foo=bar is not understood. Links look like #pattern=<name>, "
        "#ontology=github/<identifier> or #ontology=noOBO/<identifier>.")


def test_a_link_the_viewer_cannot_read_is_told_as_the_page_opens():
    """A bad link gets its message at once, before ontoink has loaded; a link to a
    graph waits for ontoink, then draws it."""
    bad = page("""
    ctx.window.ontoink = undefined;          // ontoink's script has not run yet
    open("#foo=bar");
    await settle();
    console.log(JSON.stringify(Object.assign(seen(), {scrolled: log.some(x => x[0] === "scroll")})));
    """)
    assert bad["status"] == TOLD and bad["error"] is True and bad["scrolled"] is True
    assert bad["drawn"] == [] and bad["address"] == "#foo=bar"
    good = page("""
    ctx.window.ontoink = undefined;
    open("#ontology=github/x");
    await frame();
    const waiting = seen();
    ctx.window.ontoink = ontoink;            // now it has
    await settle();
    console.log(JSON.stringify({waiting, drawn: seen()}));
    """)
    assert good["waiting"]["drawn"] == [] and good["waiting"]["status"] == ""
    drawn = good["drawn"]
    assert drawn["drawn"] == ["x.json"] and drawn["status"] == "" and drawn["highlights"] == [A]
    assert drawn["address"] == "#ontology=github/x" and drawn["addresses"] == []


def test_a_hashchange_to_a_link_of_the_viewer_draws_that_graph():
    """A link followed on the page (or Back) draws its graph and leaves the address
    bar to the link; a heading's anchor draws nothing."""
    got = page("""
    open("#pattern=DUL");
    await settle();
    const opened = seen();
    hashTo("#ontology=github/x");
    await settle();
    const moved = seen();
    hashTo("#browse");
    await settle();
    console.log(JSON.stringify({opened, moved, anchor: seen()}));
    """)
    assert got["opened"]["drawn"] == ["DUL.json"] and got["opened"]["status"] == ""
    moved = got["moved"]
    assert moved["drawn"] == ["DUL.json", "x.json"] and moved["status"] == "" and moved["highlights"] == [A]
    assert moved["address"] == "#ontology=github/x" and moved["addresses"] == []
    assert moved["info"].startswith("GitHub ontology x ")
    assert got["anchor"]["drawn"] == moved["drawn"] and got["anchor"]["status"] == ""


def test_without_a_graph_panel_the_message_stays_and_a_later_click_tries_again():
    """No ontoink container on the page: the viewer says so and draws nothing; once
    there is one, a click on the same pattern draws it."""
    got = page("""
    open("");
    await settle();
    panels = 0;                              // no ontoink container on the page
    pick("pattern", "DUL");
    await settle();
    const none = seen();
    panels = 1;
    pick("pattern", "DUL");
    await settle();
    console.log(JSON.stringify({none, later: seen()}));
    """)
    none, later = got["none"], got["later"]
    assert none["status"] == "The graph panel is not available on this page." and none["error"] is True
    assert none["drawn"] == [] and none["addresses"] == []
    assert later["drawn"] == ["DUL.json"] and later["status"] == "" and later["address"] == "#pattern=DUL"


def test_a_heading_anchor_clears_the_message_of_a_bad_link_but_not_of_a_search():
    """A bad link's message goes when the visitor moves on to a heading's anchor; the
    message of a search that found nothing stays."""
    got = page("""
    open("#foo=bar");
    await settle();
    const told = seen();
    hashTo("#browse");
    await settle();
    const left = seen();
    hashTo("#foo=bar");
    await settle();
    search("zz");
    await settle();
    hashTo("#intro");
    await settle();
    console.log(JSON.stringify({told, left, searched: seen()}));
    """)
    assert got["told"]["status"] == TOLD
    assert got["left"]["status"] == "" and got["left"]["error"] is False
    assert got["searched"]["status"] == "No ontology with the identifier zz." and got["searched"]["error"] is True


WAIT = """
open("");
await settle();
ready = false;                               // ontoink builds the instance a few frames after the draw
pick("ontology", "github/x");
await frame();
THEN
const before = seen();
ready = true;
await settle();
console.log(JSON.stringify({before, after: seen()}));
"""
REFUSED = 'pick("ontology", "github/w");\nawait frame();'      # refused: nothing else is drawn
AGAIN = 'pick("ontology", "github/x");\nawait frame();'
OTHER = 'pick("pattern", "DUL");\nawait frame();'


def test_the_highlight_of_the_graph_drawn_waits_out_a_selection_that_draws_nothing():
    """A refused selection that comes while the graph drawn waits for ontoink does not
    stop that wait, whether or not the visitor then asks for the graph again. The draw
    of another graph does stop it: the first graph's highlight never lands on the second."""
    for then in (REFUSED, REFUSED + "\n" + AGAIN):
        got = page(WAIT.replace("THEN", then))
        assert got["before"]["drawn"] == ["x.json"] and got["before"]["highlights"] == [], then
        assert got["after"]["drawn"] == ["x.json"] and got["after"]["highlights"] == [A], then
    got = page(WAIT.replace("THEN", OTHER))      # every graph file of the fake has the node A
    assert got["after"]["drawn"] == ["x.json", "DUL.json"] and got["after"]["highlights"] == []
