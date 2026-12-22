"""Pure parts of docs/javascripts/viz.js, run in Node against small stubs, and whole charts
drawn in Node with a recording stand-in for d3 and the DOM."""
import functools
import html
import itertools
import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import unquote

import pytest

import site_stats

REPO = Path(__file__).resolve().parents[2]
VIZ = REPO / "docs" / "javascripts" / "viz.js"
CSS = REPO / "docs" / "stylesheets" / "odp.css"
TIMELINE = json.loads((REPO / "docs" / "data" / "timeline.json").read_text(encoding="utf-8"))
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


# ---- whole charts, drawn in Node ------------------------------------------------------
# viz.js runs unchanged against a stand-in for the DOM and for the parts of d3 it calls.
# The stand-in records what each chart draws (tag, attributes, style, text) and, for every
# mark with a hover handler, the tooltip the handler shows. Its scales do real arithmetic,
# so positions and sizes can be checked; a container's width is set per chart, and a box
# inside it gets the container's width less its padding (none unless a test sets it).
# Payloads come from docs/data unless a test gives its own, colours from odp.css.
HARNESS = r"""
const fs = require('fs'), path = require('path'), vm = require('vm');
const cfg = JSON.parse(fs.readFileSync(0, 'utf8'));

class El {
  constructor(tag) {
    Object.assign(this, { tag, parent: null, attrs: {}, style: {}, children: [], listeners: {},
                          dataset: {}, text: null, innerHTML: '', className: '', width: null, pad: 0 });
  }
  // clientWidth counts the padding, as in a browser; a box inside gets the width within it
  get clientWidth() {
    return this.width != null ? this.width : this.parent ? this.parent.clientWidth - 2 * this.parent.pad : 0;
  }
  appendChild(c) { c.parent = this; this.children.push(c); return c; }
  getBoundingClientRect() { return { width: 0, height: 0 }; }
  getBBox() { return { x: 0, y: 0, width: 0, height: 0 }; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k]; }
}

class Sel {
  constructor(nodes, parents, pending) {
    this.nodes = nodes; this.parents = parents || []; this.pending = pending;
  }
  value(v, n, i) { return typeof v === 'function' ? v.call(n, n.__data__, i) : v; }
  append(tag) {
    return new Sel(this.nodes.map(n => {
      const c = n.appendChild(new El(tag)); c.__data__ = n.__data__; return c;
    }));
  }
  attr(k, v) {
    if (arguments.length < 2) return this.nodes.length ? this.nodes[0].attrs[k] : undefined;
    this.nodes.forEach((n, i) => {
      const x = this.value(v, n, i);
      if (x == null) delete n.attrs[k]; else n.attrs[k] = x;
    });
    return this;
  }
  style(k, v) { this.nodes.forEach((n, i) => { n.style[k] = this.value(v, n, i); }); return this; }
  text(v) { this.nodes.forEach((n, i) => { n.text = String(this.value(v, n, i)); }); return this; }
  html(v) { this.nodes.forEach((n, i) => { n.innerHTML = String(this.value(v, n, i)); }); return this; }
  on(type, f) { this.nodes.forEach(n => { n.listeners[type] = f; }); return this; }
  call(f, ...a) { f(this, ...a); return this; }
  each(f) { this.nodes.forEach((n, i) => f.call(n, n.__data__, i)); return this; }
  datum(d) { this.nodes.forEach(n => { n.__data__ = d; }); return this; }
  node() { return this.nodes[0] || null; }
  select() { return new Sel([]); }
  selectAll() { return new Sel([], this.nodes); }
  data(arr) { return new Sel([], this.parents, arr); }
  join(tag) {
    const p = this.parents[0];
    return new Sel(this.pending.map(d => { const c = p.appendChild(new El(tag)); c.__data__ = d; return c; }));
  }
  lower() { return this; }
  raise() { return this; }
  remove() { this.nodes.forEach(n => { const s = n.parent.children; s.splice(s.indexOf(n), 1); }); return this; }
}

const acc = (a, f) => (f ? a.map((d, i) => f(d, i)) : a.slice()).filter(v => v != null && !Number.isNaN(+v));
const max = (a, f) => { const v = acc(a, f); return v.length ? v.reduce((m, x) => (x > m ? x : m)) : undefined; };
const min = (a, f) => { const v = acc(a, f); return v.length ? v.reduce((m, x) => (x < m ? x : m)) : undefined; };
const rollup = (a, red, key) => {
  const m = new Map();
  a.forEach(d => { const k = key(d); if (!m.has(k)) m.set(k, []); m.get(k).push(d); });
  m.forEach((v, k) => m.set(k, red(v)));
  return m;
};
function tickIncrement(a, b, n) {
  const step = (b - a) / Math.max(0, n), power = Math.floor(Math.log10(step)), err = step / Math.pow(10, power);
  const f = err >= Math.sqrt(50) ? 10 : err >= Math.sqrt(10) ? 5 : err >= Math.sqrt(2) ? 2 : 1;
  return power >= 0 ? f * Math.pow(10, power) : -Math.pow(10, -power) / f;
}
function ticks(a, b, n) {
  if (!(b > a)) return [a];
  const inc = tickIncrement(a, b, n), out = [];
  if (inc > 0) for (let i = Math.ceil(a / inc); i <= Math.floor(b / inc); i++) out.push(i * inc);
  else for (let i = Math.ceil(a * -inc); i <= Math.floor(b * -inc); i++) out.push(i / -inc);
  return out;
}
function linear() {
  let d = [0, 1], r = [0, 1];
  const t = (x, a, b) => (b - a ? (x - a) / (b - a) : 0.5);
  const s = x => r[0] + (r[1] - r[0]) * t(+x, d[0], d[1]);
  s.domain = v => (v ? ((d = v.map(Number)), s) : d.slice());
  s.range = v => (v ? ((r = v.slice()), s) : r.slice());
  s.invert = y => d[0] + (d[1] - d[0]) * t(y, r[0], r[1]);
  s.ticks = (n = 10) => ticks(d[0], d[1], n);
  s.nice = (n = 10) => {                       // d3's: widen to whole steps until the step settles
    let [a, b] = d, prev;
    for (let k = 0; k < 10; k++) {
      const step = tickIncrement(a, b, n);
      if (step === prev) { d = [a, b]; break; }
      if (step > 0) { a = Math.floor(a / step) * step; b = Math.ceil(b / step) * step; }
      else if (step < 0) { a = Math.ceil(a * step) / step; b = Math.floor(b * step) / step; }
      else break;
      prev = step;
    }
    return s;
  };
  return s;
}
function log() {
  let d = [1, 10], r = [0, 1];
  const L = Math.log10, t = x => (L(x) - L(d[0])) / (L(d[1]) - L(d[0]));
  const s = x => r[0] + (r[1] - r[0]) * t(+x);
  s.domain = v => (v ? ((d = v.map(Number)), s) : d.slice());
  s.range = v => (v ? ((r = v.slice()), s) : r.slice());
  s.nice = () => { d = [Math.pow(10, Math.floor(L(d[0]))), Math.pow(10, Math.ceil(L(d[1])))]; return s; };
  s.invert = y => Math.pow(10, L(d[0]) + (L(d[1]) - L(d[0])) * (y - r[0]) / (r[1] - r[0]));
  s.ticks = () => {
    const o = [];
    for (let p = Math.ceil(L(d[0])); p <= Math.floor(L(d[1])); p++) o.push(Math.pow(10, p));
    return o;
  };
  return s;
}
function sqrt() {
  let d = [0, 1], r = [0, 1];
  const s = x => {
    const a = Math.sqrt(d[0]), b = Math.sqrt(d[1]);
    return r[0] + (r[1] - r[0]) * (b - a ? (Math.sqrt(x) - a) / (b - a) : 0.5);
  };
  s.domain = v => (v ? ((d = v.map(Number)), s) : d.slice());
  s.range = v => (v ? ((r = v.slice()), s) : r.slice());
  return s;
}
function time() {                              // d3's time scale: linear over milliseconds. d3 labels
  const s = linear();                          // its ticks with dates ("2026", "April"), which the
  s.isTime = true;                             // stand-in does not write: its axis says it is a time axis
  return s;
}
function band(inner) {                         // d3's band; a point scale is a band with inner padding 1
  let dom = [], r = [0, 1], pi = inner, po = 0, step = 1, start = 0;
  const s = v => {
    const i = dom.findIndex(x => String(x) === String(v));
    return i < 0 ? undefined : start + step * i;
  };
  const rescale = () => {
    const n = dom.length;
    step = (r[1] - r[0]) / Math.max(1, n - pi + po * 2);
    start = r[0] + (r[1] - r[0] - step * (n - pi)) * 0.5;
    return s;
  };
  s.domain = v => (v ? ((dom = v.slice()), rescale()) : dom.slice());
  s.range = v => (v ? ((r = v.slice()), rescale()) : r.slice());
  s.padding = p => { if (!inner) pi = p; po = p; return rescale(); };
  s.paddingInner = p => { pi = p; return rescale(); };
  s.paddingOuter = p => { po = p; return rescale(); };
  s.bandwidth = () => step * (1 - pi);
  s.step = () => step;
  return s;
}
function ordinal() {
  let dom = [], rng = [];
  const s = v => { let i = dom.indexOf(v); if (i < 0) i = dom.push(v) - 1; return rng[i % rng.length]; };
  s.domain = v => (v ? ((dom = v.slice()), s) : dom.slice());
  s.range = v => (v ? ((rng = v.slice()), s) : rng.slice());
  return s;
}
function format(spec) {                        // the two specifiers viz.js uses
  return v => {
    if (spec === '~s') {
      const a = Math.abs(v), trim = x => String(+x.toFixed(3));
      if (a === 0) return '0';
      if (a < 1) return trim(v * 1e3) + 'm';
      if (a >= 1e6) return trim(v / 1e6) + 'M';
      if (a >= 1e3) return trim(v / 1e3) + 'k';
      return trim(v);
    }
    if (spec === '+.2f') return (v >= 0 ? '+' : '') + v.toFixed(2);
    return String(v);
  };
}
const axis = orient => scale => {               // records the tick values and labels it would draw
  const a = sel => {
    const values = a.values || (scale.ticks ? scale.ticks(...a.counts) : scale.domain());
    // and where each tick sits: a band's middle, else the scale's value
    const at = v => { const x = scale(v) + (scale.bandwidth ? scale.bandwidth() / 2 : 0);
                      return Number.isFinite(x) ? x : null; };
    // ticks(count, specifier) formats the labels as d3's axis does ("10k", not "10000")
    const f = a.fmt || (typeof a.counts[1] === 'string' ? format(a.counts[1]) : String);
    sel.nodes.forEach(n => { n.axis = { orient, values, labels: values.map(v => f(v)),
                                        positions: values.map(at), time: Boolean(scale.isTime) }; });
  };
  a.counts = [];
  a.ticks = (...c) => { a.counts = c; return a; };
  a.tickValues = v => { a.values = v; return a; };
  a.tickFormat = f => { a.fmt = f; return a; };
  a.tickSize = () => a;
  a.tickSizeOuter = () => a;
  a.tickPadding = () => a;
  return a;
};
const line = () => {
  const l = () => 'M0,0';
  ['x', 'y', 'curve', 'defined'].forEach(k => { l[k] = () => l; });
  return l;
};

globalThis.d3 = {
  select: n => new Sel([n]), selectAll: () => new Sel([]),
  max, min, sum: (a, f) => acc(a, f).reduce((s, x) => s + +x, 0), extent: (a, f) => [min(a, f), max(a, f)],
  range: (a, b, st = 1) => {
    if (b === undefined) { b = a; a = 0; }
    const o = [];
    for (let x = a; x < b; x += st) o.push(x);
    return o;
  },
  rollup, rollups: (a, red, key) => [...rollup(a, red, key)],
  median: a => {
    const s = a.slice().sort((x, y) => x - y), n = s.length;
    return n ? (n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2) : undefined;
  },
  bisector: f => ({
    center: (arr, x) => arr.reduce((b, d, i) => (Math.abs(f(d) - x) < Math.abs(f(arr[b]) - x) ? i : b), 0),
  }),
  scaleLinear: linear, scaleTime: time, scaleLog: log, scaleSqrt: sqrt, scaleBand: () => band(0),
  scalePoint: () => band(1), scaleOrdinal: ordinal,
  axisBottom: axis('bottom'), axisLeft: axis('left'), format, line, curveMonotoneX: {}, pointer: () => [0, 0],
};

const body = new El('body'), els = {};
globalThis.document = {
  currentScript: { src: 'https://example.org/site/javascripts/viz.js' },
  body, documentElement: new El('html'),
  getElementById: id => els[id] || null, querySelector: () => null, querySelectorAll: () => [],
  createElement: tag => new El(tag), addEventListener() {}, dispatchEvent() {},
};
globalThis.location = { href: 'https://example.org/site/' };
globalThis.innerWidth = 1280;
globalThis.innerHeight = 800;
globalThis.getComputedStyle = () => ({ getPropertyValue: v => cfg.vars[v] || '' });
globalThis.CustomEvent = class { constructor(type, o) { this.type = type; this.detail = o && o.detail; } };
globalThis.fetch = async url => {
  const rel = decodeURIComponent(new URL(url).pathname.replace(/^\/site\//, ''));
  const text = rel in cfg.payloads ? JSON.stringify(cfg.payloads[rel])
    : fs.readFileSync(path.join(cfg.docs, rel), 'utf8');
  return { ok: true, status: 200, json: async () => JSON.parse(text) };
};
const warnings = [];
console.warn = (...a) => warnings.push(a.map(x => (x && x.stack) || String(x)).join(' '));
globalThis.document$ = { subscribe(f) { globalThis.renderCharts = f; } };

cfg.charts.forEach(c => {
  const el = new El('div');
  el.attrs.id = c.id;
  el.width = c.width;
  el.pad = c.pad;
  Object.assign(el.dataset, c.dataset);
  els[c.id] = el;
});
vm.runInThisContext(fs.readFileSync(cfg.viz, 'utf8'), { filename: cfg.viz });
renderCharts();
setTimeout(() => {
  const all = n => [n, ...n.children.flatMap(all)];
  Object.values(els).forEach(el => all(el).forEach(n => {
    if (!n.listeners.mousemove) return;
    try {
      n.listeners.mousemove.call(n, { clientX: 0, clientY: 0 }, n.__data__);
      n.tip = body.children.find(c => c.className === 'odp-tip').innerHTML;
    } catch (e) { warnings.push('hover: ' + e.stack); }
  }));
  const ser = n => ({ tag: n.tag, attrs: n.attrs, style: n.style, text: n.text, html: n.innerHTML || null,
                      tip: n.tip || null, axis: n.axis || null, children: n.children.map(ser) });
  const charts = {};
  Object.entries(els).forEach(([id, el]) => { charts[id] = ser(el); });
  process.stdout.write(JSON.stringify({ warnings, charts }));
}, 30);
"""


def containers() -> dict:
    """The attributes of every chart container on the generated pages, by id."""
    out = {}
    for page in sorted((REPO / "docs").glob("*.md")):
        for tag in re.findall(r"<div\b[^>]*>", page.read_text(encoding="utf-8")):
            a = dict(re.findall(r'([\w-]+)="([^"]*)"', tag))
            if "odp-viz" in a.get("class", "").split():
                out[a["id"]] = a
    return out


def css_vars(scheme: str) -> dict:
    """The custom properties odp.css gives a colour scheme; a later declaration wins."""
    text = re.sub(r"/\*.*?\*/", "", CSS.read_text(encoding="utf-8"), flags=re.S)
    out = {}
    for name, body in re.findall(r"\[data-md-color-scheme='([\w-]+)'\]\s*\{([^}]*)\}", text):
        if name == scheme:
            out.update((k, v.strip()) for k, v in re.findall(r"(--[\w-]+)\s*:\s*([^;]+);", body))
    return out


def draw(widths: dict, scheme: str = "odp-bright", payloads: dict | None = None, pad: float = 0) -> dict:
    """Draw the charts {container id: width in px} as viz.js does; return each chart's tree.
    payloads {path under docs: JSON} replace files of docs/data; pad is each container's
    padding on either side."""
    pages = containers()
    cfg = {"viz": str(VIZ), "docs": str(REPO / "docs"), "vars": css_vars(scheme), "payloads": payloads or {},
           "charts": [{"id": i, "width": w, "pad": pad,
                       "dataset": {k[5:]: v for k, v in pages[i].items() if k.startswith("data-")}}
                      for i, w in widths.items()]}
    r = subprocess.run(["node", "-e", HARNESS], input=json.dumps(cfg), capture_output=True,
                       text=True, encoding="utf-8", timeout=120)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["warnings"] == []
    return out["charts"]


def walk(n):
    yield n
    for c in n["children"]:
        yield from walk(c)


def source_of(text) -> str | None:
    t = html.unescape(text or "")
    if "Paper & Repository" in t or "noOBO" in t:
        return "noOBO"
    if "DOS-DP" in t or re.search(r"\bOBO\b", t):
        return "OBO"
    if "GitHub" in t or "github" in t:
        return "github"
    return None


# ---- C1: the year x pattern dot matrices on a phone ------------------------------------
MATRICES = {"odp-wop-names": TIMELINE["wop"]["named"]["cells"],
            "odp-reuse-year": TIMELINE["dates"]["reuse_by_year"]["cells"]}


def n_years(chart: str) -> int:
    years = [c["year"] for c in MATRICES[chart]]
    return max(years) - min(years) + 1


def is_scroll_box(n) -> bool:
    return "odp-scroll" in str(n["attrs"].get("class", "")).split()


def dot_matrices(tree) -> list:
    """Each dot matrix in a chart: its SVG and the box around it (the nearest box of class
    odp-scroll, else the SVG's parent), the label column, the end of the rows, the labels
    (pattern, text, title, x) and the dots (cx, r, tooltip)."""
    out = []

    def visit(box, scroll):
        for svg in (c for c in box["children"] if c["tag"] == "svg"):
            rows = [n for n in walk(svg) if n["tag"] == "line"]
            labels = []
            for a in (n for n in walk(svg) if n["tag"] == "a"):
                text = next(c for c in a["children"] if c["tag"] == "text")
                title = next((c["text"] for c in a["children"] if c["tag"] == "title"), None)
                labels.append((unquote(a["attrs"]["href"].split("#pattern=")[1]), text["text"], title,
                               float(text["attrs"]["x"])))
            out.append({"svg": svg, "box": scroll or box, "width": float(svg["attrs"]["viewBox"].split()[2]),
                        "left": float(rows[0]["attrs"]["x1"]), "end": float(rows[0]["attrs"]["x2"]),
                        "labels": labels,
                        "dots": [(float(c["attrs"]["cx"]), float(c["attrs"]["r"]), c["tip"])
                                 for c in walk(svg) if c["tag"] == "circle"]})
        for c in box["children"]:
            if c["tag"] != "svg":
                visit(c, c if is_scroll_box(c) else scroll)

    visit(tree, None)
    return out


@pytest.mark.parametrize("width", [390, 320])
@pytest.mark.parametrize("chart", sorted(MATRICES))
def test_dot_matrix_stays_readable_on_a_phone(chart, width):
    matrices = dot_matrices(draw({chart: width})[chart])
    radii = [r for m in matrices for _, r, _ in m["dots"]]
    # one size scale for every panel: 6 px across at the least, the largest dot 6 px wider
    assert min(radii) >= 3 and max(radii) - min(radii) >= 3 - 1e-9, (min(radii), max(radii))
    for m in matrices:
        # the label column is a share of the width, not a fixed 168 px
        assert m["left"] <= 0.35 * width + 1, m["left"]
        for pattern, text, title, _ in m["labels"]:
            assert len(text) <= m["left"] / 6.4, text           # about 6.4 px a character
            assert text == pattern or (text.endswith("…") and title == pattern), (pattern, text, title)
        # no dot, with its 2 px ring, is wider than its year column
        col = (m["end"] - m["left"]) / n_years(chart)
        assert 2 * max(r for _, r, _ in m["dots"]) + 2 <= col + 1e-9, col
        # a chart wider than its box keeps its size and scrolls sideways in the box
        assert m["end"] <= m["width"]
        if m["width"] > width:
            assert m["svg"]["style"].get("width") == f"{m['width']:g}px"
            assert m["svg"]["style"].get("max-width") == "none"
            assert m["box"]["attrs"].get("class") == "odp-scroll" and m["box"]["attrs"].get("tabindex") == 0


@pytest.mark.parametrize("width", [316, 390, 800])
def test_the_two_reuse_year_panels_scroll_as_one(width):
    # the two panels share rows, columns and dot scale; wider than a phone's box, they scroll in
    # one box, so a year keeps one column down both panels. A desktop has room: nothing scrolls
    tree = draw({"odp-reuse-year": width})["odp-reuse-year"]
    svgs = [n for n in walk(tree) if n["tag"] == "svg"]
    sizes = {(s["attrs"]["viewBox"], s["style"].get("width")) for s in svgs}
    assert len(svgs) == 2 and len(sizes) == 1, sizes                # both SVGs equally wide
    boxes = [n for n in walk(tree) if is_scroll_box(n)]
    shown = float(svgs[0]["attrs"]["viewBox"].split()[2])
    if width == 800:
        assert boxes == [] and shown == width and "width" not in svgs[0]["style"], [b["attrs"] for b in boxes]
        return
    assert len(boxes) == 1, [b["attrs"] for b in boxes]
    (box,) = boxes
    assert shown > width and svgs[0]["style"].get("width") == f"{shown:g}px" and box["attrs"].get("tabindex") == 0
    assert all(any(s is n for n in walk(box)) for s in svgs)


def test_dot_matrices_keep_their_desktop_layout():
    w = 800
    trees = draw({"odp-wop-names": w, "odp-reuse-year": w})
    for chart, right, radii in (("odp-wop-names", 6, None), ("odp-reuse-year", 8, (4, 9))):
        first = min(c["year"] for c in MATRICES[chart])
        col = (w - 168 - right) / n_years(chart)
        for m in dot_matrices(trees[chart]):
            assert (m["left"], m["end"], m["width"]) == (168, w - right, w) and "width" not in m["svg"]["style"]
            assert {x for *_, x in m["labels"]} == {160}
            assert all(text == pattern and title is None for pattern, text, title, _ in m["labels"])
            for cx, _, tip in m["dots"]:
                year = int(re.search(r"(?:of|in) (\d{4})", tip).group(1))
                assert cx == pytest.approx(168 + (year - first + .5) * col)
        dots = [d for m in dot_matrices(trees[chart]) for d in m["dots"]]
        if radii is None:              # papers naming a pattern in a year: 1 or 2, dots of 4 and 7.5
            assert sorted({r for _, r, _ in dots}) == [4, 7.5]
        else:                          # ontologies: from 1 to the most, dots from 4 to 9 by area
            top = max(max(c["github"], c["noOBO"]) for c in MATRICES[chart])
            for _, r, tip in dots:
                n = int(re.search(r"reused by (\d+)", tip).group(1))
                assert r == pytest.approx(4 + 5 * (math.sqrt(n) - 1) / (math.sqrt(top) - 1))
            assert (min(r for _, r, _ in dots), max(r for _, r, _ in dots)) == pytest.approx(radii)


def css_rules() -> dict:
    """{selector: {property: value}} of the rules in odp.css, comments stripped; a later
    declaration wins."""
    text = re.sub(r"/\*.*?\*/", "", CSS.read_text(encoding="utf-8"), flags=re.S)
    out = {}
    for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", text):
        for s in selectors.split(","):
            out.setdefault(" ".join(s.split()), {}).update(
                (k, v.strip()) for k, v in re.findall(r"([\w-]+)\s*:\s*([^;]+)", body))
    return out


def test_a_dot_matrix_wider_than_its_box_scrolls_in_it():
    # viz.js keeps a dot matrix too wide for a phone at its own width, in div.odp-scroll (the
    # phone test above); without this rule the SVG spills out of the chart panel instead
    rule = css_rules().get(".odp-scroll", {})
    assert rule.get("overflow-x") == "auto", rule


def test_stacked_panels_are_as_tall_as_their_charts():
    # the two reuse-year panels stack in .odp-panels-stack. As a column flex box it made each
    # panel's flex-basis, 230 px, its height: on a desktop each SVG (278 px) ran 77 px over the
    # next panel or the source line under the chart. Stacked as blocks, a panel is as tall as
    # its chart, with the gap of panels in rows between the two
    rules = css_rules()
    assert rules.get(".odp-panels-stack", {}).get("display") == "block", rules.get(".odp-panels-stack")
    row_gap = rules[".odp-panels"]["gap"].split()[0]
    gap = rules.get(".odp-panels-stack > .odp-panel-src + .odp-panel-src", {})
    assert gap.get("margin-top") == row_gap, gap


def test_a_disabled_pattern_button_does_not_look_clickable():
    # viewer.js disables the button of a pattern none of whose reused entities is drawn;
    # odp.css gives .odp-viewer-pat a pointer and colours, which beat the browser's own
    # :disabled look, so the button needs a rule of its own
    rule = css_rules().get(".md-typeset .odp-viewer-pat:disabled", {})
    assert rule.get("cursor") == "default" and float(rule.get("opacity", "1")) < 1, rule


def test_a_long_name_does_not_widen_the_patterns_page_on_a_phone():
    # the chip of "informationobjectsandrepresentationlanguages" was 472 px wide, so the
    # Patterns page scrolled sideways on a phone; so did ontoink's reasoner menu, by 13 px
    rules = css_rules()
    chip = rules.get(".odp-chip", {})
    assert chip.get("max-width") == "100%" and chip.get("overflow-wrap") == "anywhere", chip
    assert rules.get(".md-typeset .ov-reasoner-select", {}).get("max-width") == "100%"


def test_a_long_name_in_the_viewer_table_does_not_widen_the_patterns_page():
    # the same name on a pattern button of the viewer's table: drawn on a 390 px phone, a host that
    # reuses it made the page 505 px wide. The buttons break a name as the chips do
    rule = css_rules().get(".md-typeset .odp-viewer-pat", {})
    assert rule.get("overflow-wrap") == "anywhere" and rule.get("text-align") == "left", rule


# ---- C2: patterns per ontology on a numeric axis ----------------------------------------
def k_panels(tree) -> dict:
    """Per source: bar centres by number of patterns, tick labels by value, the words
    under the axis and the count axis."""
    out = {}
    for panel in walk(tree):
        if panel["attrs"].get("class") != "odp-panel-src":
            continue
        svg = next(n for n in walk(panel) if n["tag"] == "svg")
        bars, ticks, words = {}, {}, []
        for n in walk(svg):
            if n["tag"] == "rect" and n["attrs"].get("fill") == "transparent":
                k = int(re.search(r"reuses? (\d+) pattern", n["tip"]).group(1))
                bars[k] = float(n["attrs"]["x"]) + float(n["attrs"]["width"]) / 2
            elif n["tag"] == "text" and re.fullmatch(r"[\d,]+", n["text"]):
                ticks[int(n["text"].replace(",", ""))] = float(n["attrs"]["x"])
            elif n["tag"] == "text":
                words.append(n["text"])
        out[source_of(panel["children"][0]["html"])] = {
            "bars": bars, "ticks": ticks, "words": " ".join(words),
            "axes": [n["axis"] for n in walk(svg) if n["axis"]]}
    return out


def axis_map(points: dict, f):
    """(a, b) with x = a + b f(k) through every point, or None if a point is off that line."""
    ks = sorted(points)
    b = (points[ks[-1]] - points[ks[0]]) / (f(ks[-1]) - f(ks[0]))
    a = points[ks[0]] - b * f(ks[0])
    return (a, b) if all(abs(points[k] - a - b * f(k)) < 1e-6 for k in ks) else None


def test_patterns_per_ontology_are_placed_by_their_number():
    panels = k_panels(draw({"odp-kdist": 800})["odp-kdist"])
    assert set(panels) == {"github", "noOBO", "OBO"}
    maps = {}
    for ds, p in panels.items():
        assert len(p["bars"]) >= 3, ds
        lin, log = axis_map(p["bars"], float), axis_map(p["bars"], math.log10)
        # the distance between two bars is the distance between their numbers (or their logs)
        assert lin or log, (ds, p["bars"])
        (a, b), f = (lin, float) if lin else (log, math.log10)
        assert len(p["ticks"]) >= 2 and all(abs(x - a - b * f(v)) < 1e-6 for v, x in p["ticks"].items()), \
            (ds, p["ticks"])
        assert ("log scale" in p["words"]) == (not lin), p["words"]
        # the count axis counts ontologies: whole numbers only
        assert all(re.fullmatch(r"\d+k?", label) for ax in p["axes"] for label in ax["labels"]), p["axes"]
        maps[ds] = lin, log
    # GitHub and Paper & Repository share one linear axis; DOS-DP, up to 234 patterns, a log axis
    assert maps["github"][0] and maps["github"][0] == pytest.approx(maps["noOBO"][0])
    assert maps["OBO"][0] is None


def test_k_scale_spaces_numbers_of_patterns_by_value():
    code = js_function("kScale") + """
    const lin = kScale(11, 34, 296), log = kScale(234, 34, 796);
    console.log(JSON.stringify({lin: [lin.log, [1, 8, 9, 11].map(lin.x), lin.ticks, lin.barW],
                                log: [log.log, [1, 10, 100, 4, 44, 234].map(log.x), log.ticks]}));
    """
    got = run_node(code)
    is_log, (x1, x8, x9, x11), ticks, bar = got["lin"]
    assert not is_log and x11 - x9 == pytest.approx(2 * (x9 - x8)) and 34 < x1 < x11 < 296
    assert ticks[0] == 1 and ticks[-1] <= 11 and all(isinstance(t, int) for t in ticks) and bar <= 24
    is_log, (l1, l10, l100, l4, l44, l234), ticks = got["log"]
    assert is_log and l100 - l10 == pytest.approx(l10 - l1)
    assert (l234 - l44) / (l44 - l4) == pytest.approx(math.log10(234 / 44) / math.log10(44 / 4))
    assert ticks == [1, 10, 100, 1000] and 34 <= l1 < l234 <= 796


def x_extent(d: str) -> tuple:
    """The leftmost and rightmost x of a path drawn with M, h, v, a and z, as vbarPath draws a
    bar (its arcs are quarter circles, so their ends are their extremes)."""
    x, xs = 0.0, []
    for cmd, args in re.findall(r"([MhvaZz])([^MhvaZz]*)", d):
        n = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", args)]
        x = n[0] if cmd == "M" else x + n[0] if cmd == "h" else x + n[5] if cmd == "a" else x
        xs.append(x)
    return min(xs), max(xs)


@pytest.mark.parametrize("width", [200, 240])
def test_neighbouring_bars_and_hover_areas_never_overlap(width):
    # three panels side by side are 200-270 px wide; on the DOS-DP log axis, 167 and 184 patterns
    # then sit 2-3 px apart
    tree = draw({"odp-kdist": width})["odp-kdist"]
    for panel in (n for n in walk(tree) if n["attrs"].get("class") == "odp-panel-src"):
        svg = next(n for n in walk(panel) if n["tag"] == "svg")
        bars = sorted(x_extent(n["attrs"]["d"]) for n in walk(svg) if n["attrs"].get("class") == "odp-band")
        hits = sorted((float(n["attrs"]["x"]), float(n["attrs"]["x"]) + float(n["attrs"]["width"]))
                      for n in walk(svg) if n["tag"] == "rect" and n["attrs"].get("fill") == "transparent")
        assert len(bars) == len(hits) >= 3
        # neighbouring bars keep a gap, however thin; hover areas may touch, never overlap
        assert all(a[1] < b[0] for a, b in zip(bars, bars[1:])), bars
        assert all(a[1] <= b[0] + 1e-9 for a, b in zip(hits, hits[1:])), hits
        # and a bar's hover area covers the bar
        assert all(h[0] - 1e-9 <= b[0] and b[1] <= h[1] + 1e-9 for b, h in zip(bars, hits)), (bars, hits)


# ---- C3: one colour per source, on every chart, in both colour schemes -------------------
# The charts that colour by source. The constellation on the Patterns page is not among them:
# its violet and mint already mean pattern discs and coverage bands (data/constellation.json),
# so its Paper & Repository dots are amber.
SOURCE_CHARTS = ("odp-views", "odp-thresholds", "odp-forms", "odp-toppat",
                 "odp-licences", "odp-sizes", "odp-formats", "odp-kdist", "odp-coverage",
                 "odp-coreuse", "odp-libraries", "odp-repos", "odp-discovery",
                 "odp-first-year", "odp-version-date", "odp-reuse-year")
# the colours the dataviz palette validator passed, every pair side by side (the thresholds
# lines and the topPatterns columns show all three at once): light on #ffffff, dark on the
# slate chart surface #272a32
VALIDATED = {"odp-bright": {"github": "#ff2e63", "noOBO": "#7c5cff", "OBO": "#00c9a7"},
             "slate": {"github": "#ff5d7e", "noOBO": "#9479ff", "OBO": "#0aa5a0"}}


def source_marks(tree) -> list:
    """(source, colour, fill-opacity, tag) of every mark a chart draws in a source's colour:
    the swatch and marks of a per-source panel, and elsewhere each mark whose tooltip names
    one source."""
    out = []

    def visit(n, panel):
        if n["attrs"].get("class") == "odp-panel-src":
            title = n["children"][0]["html"]
            panel = source_of(title)
            swatch = re.search(r"background:\s*([^;\"]+)", title).group(1)
            out.append((panel, swatch.strip().lower(), None, "swatch"))
        fill = n["attrs"].get("fill")
        if n["tag"] != "text" and fill not in (None, "none", "transparent"):
            src = panel or source_of(n["tip"])
            if src:
                out.append((src, fill.lower(), n["attrs"].get("fill-opacity"), n["tag"]))
        for c in n["children"]:
            visit(c, panel)

    visit(tree, None)
    return out


@pytest.mark.parametrize("scheme", sorted(VALIDATED))
def test_a_source_keeps_one_colour_on_every_chart(scheme):
    seen, tinted = {}, set()
    for chart, tree in draw({c: 800 for c in SOURCE_CHARTS}, scheme).items():
        marks = source_marks(tree)
        assert marks, chart
        for src, colour, opacity, tag in marks:
            seen.setdefault(src, {}).setdefault(colour, set()).add(chart)
            if tag in ("rect", "path") and opacity not in (None, 1):
                tinted.add(chart)           # a bar in a tint of its colour reads as another colour
    assert {src: set(c) for src, c in seen.items()} == {src: {c} for src, c in VALIDATED[scheme].items()}, seen
    assert not tinted, tinted


# ---- the RQ thresholds chart ----------------------------------------------------------------
RELEASE_THRESHOLDS = json.loads((REPO / "docs" / "data" / "thresholds.json").read_text(encoding="utf-8"))


def threshold_chart(payload=None, width=800) -> dict:
    """The RQ thresholds chart: its dots {line: {threshold: (x, y)}}, its x axis and the y of
    that axis, and its line labels [(line, x, y, font size, dy)]."""
    tree = draw({"odp-thresholds": width},
                payloads=None if payload is None else {"data/thresholds.json": payload})["odp-thresholds"]
    dots, labels = {}, []
    for n in walk(tree):
        if n["tag"] == "circle":
            name = html.unescape(re.search(r"<b>(.*?)</b>", n["tip"]).group(1))
            t = int(re.search(r"≥(\d+)%", n["tip"]).group(1))
            dots.setdefault(name, {})[t] = (float(n["attrs"].get("cx", "nan")), float(n["attrs"]["cy"]))
        elif n["tag"] == "text":
            labels.append((n["text"], float(n["attrs"]["x"]), float(n["attrs"]["y"]),
                           float(n["attrs"]["font-size"]), n["attrs"].get("dy")))
    (axis,) = [n for n in walk(tree) if n["axis"] and n["axis"]["orient"] == "bottom"]
    base = float(re.fullmatch(r"translate\(0,([\d.]+)\)", axis["attrs"]["transform"]).group(1))
    return {"dots": dots, "axis": axis["axis"], "base": base, "labels": labels}


# uneven steps between the thresholds, and only the last of them one the release measures
UNEVEN = [{"portion": "GitHub", "points": [{"t": t, "n": n} for t, n in
                                           ((5, 300), (20, 210), (25, 190), (60, 90), (100, 40))]},
          {"portion": "DOS-DP", "points": [{"t": t, "n": 8} for t in (5, 20, 25, 60, 100)]}]


@pytest.mark.parametrize("payload", [None, UNEVEN], ids=["release", "uneven thresholds"])
def test_reuse_thresholds_are_placed_by_their_value(payload):
    chart, data = threshold_chart(payload), payload or RELEASE_THRESHOLDS
    ts = sorted({p["t"] for s in data for p in s["points"]})
    assert set(chart["dots"]) == {s["portion"] for s in data}
    maps = []
    for name, pts in chart["dots"].items():
        assert sorted(pts) == ts, name
        # the distance between two dots is the distance between their thresholds: the step from
        # 90 to 100 % is half as wide as the one from 10 to 30 %
        lin = axis_map({t: x for t, (x, _) in pts.items()}, float)
        assert lin and lin[1] > 0, (name, pts)
        maps.append(lin)
    assert all(m == pytest.approx(maps[0]) for m in maps)       # one x axis for every line
    # a tick at each threshold of the payload, and nowhere else
    assert chart["axis"]["values"] == ts and chart["axis"]["labels"] == [f"{t}%" for t in ts]


@pytest.mark.parametrize("width", [280, 300])
def test_threshold_tick_labels_never_collide(width):
    # on a phone the step from 90 to 100 % is about 25 px; "90%" and "100%" need 30 between centres
    chart = threshold_chart(width=width)
    a, b = axis_map({t: x for t, (x, _) in next(iter(chart["dots"].values())).items()}, float)
    shown = [(a + b * t, label) for t, label in zip(chart["axis"]["values"], chart["axis"]["labels"]) if label]
    assert shown[0][1] == "10%" and shown[-1][1] == "100%", shown
    assert all(q[0] - p[0] >= 30 - 1e-9 for p, q in zip(shown, shown[1:])), shown


def lines_ending_at(ends: dict) -> list:
    """A thresholds payload: lines falling evenly from 300 at 10 % to their end value at 100 %."""
    ts = (10, 30, 50, 70, 90, 100)
    return [{"portion": name, "points": [{"t": t, "n": round(300 + (end - 300) * i / 5)}
                                         for i, t in enumerate(ts)]} for name, end in ends.items()]


@pytest.mark.parametrize("ends", [
    None,                                                       # the release: DOS-DP ends at 8, Paper & Repository at 2
    {"GitHub": 60, "Paper & Repository": 60, "DOS-DP": 61},     # the same end, and nearly the same
    {"GitHub": 0, "DOS-DP": 0},                                 # both at the foot of the plot
    {"GitHub": 300, "DOS-DP": 300},                             # both flat along its top
], ids=["release", "same and nearly the same end", "both end at 0", "both stay at the top"])
def test_line_labels_never_overlap(ends):
    payload = None if ends is None else lines_ending_at(ends)
    chart, data = threshold_chart(payload), payload or RELEASE_THRESHOLDS
    end = {s["portion"]: s["points"][-1] for s in data}
    assert sorted(name for name, *_ in chart["labels"]) == sorted(end)

    def box(label):
        """Top and bottom of a label 1.2 times its font size high: centred on y with dy .32em,
        else standing on y."""
        _, _, y, size, dy = label
        return (y - .6 * size, y + .6 * size) if dy == ".32em" else (y - size, y + .2 * size)

    boxes = sorted((box(label), label) for label in chart["labels"])
    # no two labels overlap
    assert all(a[1] <= b[0] + 1e-9 for (a, _), (b, _) in zip(boxes, boxes[1:])), boxes
    # a line that ends higher has its label higher up
    assert all(end[upper[0]]["n"] >= end[lower[0]]["n"] for (_, upper), (_, lower) in
               itertools.combinations(boxes, 2)), boxes
    for (top, bottom), (name, x, _, size, _) in boxes:
        ex, ey = chart["dots"][name][end[name]["t"]]
        # inside the plot, above its x axis
        assert 0 <= top and bottom <= chart["base"], (name, top, bottom, chart["base"])
        # next to its line's end: just left of the end dot, within two label heights of it
        assert ex - 12 <= x <= ex and max(top - ey, ey - bottom, 0) <= 2 * 1.2 * size, (name, x, top, ex, ey)


def test_line_labels_let_the_pointer_through_to_the_dots():
    # moved apart, a label can sit over a dot of another line (in the release, Paper & Repository
    # over the DOS-DP dot at 90 %); hovering that dot must still show its tooltip
    tree = draw({"odp-thresholds": 800})["odp-thresholds"]
    labels = [n for n in walk(tree) if n["tag"] == "text"]
    assert labels and all(n["attrs"].get("pointer-events") == "none" for n in labels), [n["attrs"] for n in labels]


# ---- the Datasets chart ---------------------------------------------------------------------
RELEASE_VIEWS = json.loads((REPO / "docs" / "data" / "views.json").read_text(encoding="utf-8"))


def views_note(payload=None) -> str:
    """The note under the Datasets chart."""
    tree = draw({"odp-views": 800}, payloads=None if payload is None else {"data/views.json": payload})["odp-views"]
    (note,) = [n["text"] for n in walk(tree) if n["tag"] == "text" and (n["text"] or "").startswith("Median")]
    return note


def with_obo_medians(*medians) -> list:
    """The release's views, the OBO views given these medians in turn."""
    views = [dict(v) for v in RELEASE_VIEWS]
    for v, m in zip((v for v in views if v["view"].startswith("OBO-")), medians):
        v["median_entities"] = m
    return views


def test_the_datasets_chart_note_takes_its_number_from_the_payload():
    # after a harvest the note follows the payload
    assert "the OBO views’ 41,234 would flatten every other bar" in views_note(with_obo_medians(41234, 41234))
    assert "the OBO views’ 39,000–41,234 would flatten" in views_note(with_obo_medians(41234, 39000))
    release = sorted({v["median_entities"] for v in RELEASE_VIEWS if v["view"].startswith("OBO-")})
    assert f"the OBO views’ {'–'.join(f'{m:,}' for m in release)} would flatten" in views_note()
    # no OBO view, no number
    note = views_note([v for v in RELEASE_VIEWS if not v["view"].startswith("OBO-")])
    assert not re.search(r"\d", note), note


# ---- the notes of the co-reuse chart ---------------------------------------------------------
RELEASE_CO_REUSE = json.loads((REPO / "docs" / "data" / "stats.json").read_text(encoding="utf-8"))["co_reuse"]


def coreuse_notes(co_reuse=None) -> dict:
    """The notes under each panel of the co-reuse chart, by source: from the release's stats.json,
    or from these co_reuse figures."""
    payload = None if co_reuse is None else {"data/stats.json": {"co_reuse": co_reuse}}
    tree = draw({"odp-coreuse": 800}, payloads=payload)["odp-coreuse"]
    return {source_of(p["children"][0]["html"]):
            [n["text"] for n in walk(p) if n["attrs"].get("class") == "odp-panel-note"]
            for p in walk(tree) if p["attrs"].get("class") == "odp-panel-src"}


def worded_notes(c: dict) -> list:
    """The notes a source's figures make by the page's number rules (site_stats.count_word and
    count_words): its two counts of ontologies written alike, the first, which begins the note, a
    word below ten; the pairs not shown and their ontologies each by its own value; one in the
    singular."""
    w = site_stats.count_word
    multi, total = site_stats.count_words(c["n_multi"], c["n_ontologies"], start=True)
    notes = [f"{multi.lower()} of {total} ontolog{'y' if c['n_ontologies'] == 1 else 'ies'} "
             f"reuse{'s' if c['n_multi'] == 1 else ''} two or more patterns"]
    cut = c["cut"]
    if cut:
        onto, pairs = f"{w(cut['n'])} ontolog{'y' if cut['n'] == 1 else 'ies'}", cut["pairs"]
        if not c["top_pairs"]:
            notes.append(f"one pair occurs together in {onto}, none more often" if pairs == 1 else
                         f"{w(pairs)} pairs occur together in {onto} each, none more often")
        else:
            notes.append(f"the next pair, found together in {onto}, is not shown" if pairs == 1 else
                         f"the next {w(pairs)} pairs, found together in {onto} each, are not shown")
    return notes


def test_the_co_reuse_notes_write_their_numbers_as_the_page_does():
    # the paragraph above the chart says 'the next five pairs' and 'one ontology each'; the
    # notes under it said 'the next 5 pairs' and 'found together in 1 ontologies each'
    assert coreuse_notes() == {ds: worded_notes(c) for ds, c in RELEASE_CO_REUSE.items()}


def test_the_co_reuse_notes_use_the_singular_for_one():
    pair = [{"a": "agentrole", "b": "objectrole", "n": 2}]
    assert coreuse_notes({
        "github": {"n_multi": 1, "n_ontologies": 1, "top_pairs": pair, "cut": {"n": 2, "pairs": 1}},
        "noOBO": {"n_multi": 8, "n_ontologies": 8, "top_pairs": pair, "cut": {"n": 1, "pairs": 28}},
        "OBO": {"n_multi": 3, "n_ontologies": 36, "top_pairs": [], "cut": {"n": 1, "pairs": 1}},
    }) == {
        "github": ["one of one ontology reuses two or more patterns",
                   "the next pair, found together in two ontologies, is not shown"],
        "noOBO": ["eight of eight ontologies reuse two or more patterns",
                  "the next 28 pairs, found together in one ontology each, are not shown"],
        "OBO": ["three of 36 ontologies reuse two or more patterns",
                "one pair occurs together in one ontology, none more often"],
    }


# ---- the Timeline charts draw at the width of their box -----------------------------------
TIMELINE_CHARTS = ("odp-wop-years", "odp-wop-reuse", "odp-wop-names",
                   "odp-first-year", "odp-version-date", "odp-reuse-year")


@pytest.mark.parametrize("width", [800, 356])
def test_timeline_charts_draw_one_to_one_in_a_padded_box(width):
    # .odp-viz has 1rem of padding on either side (20 px on the site) and a container's
    # clientWidth counts it: a viewBox that wide is squeezed into the box within the padding
    pad = 20
    for chart, tree in draw({c: width for c in TIMELINE_CHARTS}, pad=pad).items():
        svgs = [n for n in walk(tree) if n["tag"] == "svg"]
        assert svgs, chart
        for svg in svgs:
            # a dot matrix too wide for the box keeps its own width, and the box scrolls
            shown = float(svg["style"]["width"][:-2]) if "width" in svg["style"] else width - 2 * pad
            assert float(svg["attrs"]["viewBox"].split()[2]) == shown, (chart, svg["attrs"]["viewBox"], shown)


def wop_years(width: float) -> dict:
    """The chart of WOP papers per year in a container with 20 px of padding: the width of its
    SVG, its legend labels [(x, y, text)] and its plot's top and height (from the hover areas)."""
    tree = draw({"odp-wop-years": width}, pad=20)["odp-wop-years"]
    (svg,) = [n for n in walk(tree) if n["tag"] == "svg"]
    (plot,) = {(float(n["attrs"]["y"]), float(n["attrs"]["height"])) for n in walk(svg)
               if n["tag"] == "rect" and n["attrs"].get("fill") == "transparent"}
    return {"width": float(svg["attrs"]["viewBox"].split()[2]), "plot": plot,
            "legend": [(float(n["attrs"]["x"]), float(n["attrs"]["y"]), n["text"]) for n in walk(svg)
                       if n["tag"] == "text" and not re.fullmatch(r"\d{4}", n["text"])]}  # years label the axis


@pytest.mark.parametrize("width", [286, 326, 356, 800])
def test_the_wop_years_legend_stays_inside_the_chart(width):
    # drawn 1:1 within the padding, the chart is 246-316 px wide on a 320-390 px phone: too
    # narrow for its legend in one row, and text past the SVG's edge is cut off
    chart, desktop = wop_years(width), wop_years(800)
    rows = {}
    for x, y, text in chart["legend"]:
        rows.setdefault(y, []).append((x, x + 5.8 * len(text)))  # about 5.8 px a character, as legend() reckons
    assert sum(map(len, rows.values())) >= 2, chart["legend"]
    # every label ends inside the SVG, and before the swatch of the next entry in its row
    assert all(end <= chart["width"] for row in rows.values() for _, end in row), (chart["width"], rows)
    assert all(a[1] <= b[0] - 15 for row in rows.values() for a, b in zip(sorted(row), sorted(row)[1:])), rows
    # the lowest row stands at least 10 px above the plot, and the plot keeps its height
    assert max(rows) + 10 <= chart["plot"][0], (sorted(rows), chart["plot"])
    assert chart["plot"][1] == desktop["plot"][1], (chart["plot"], desktop["plot"])
    if width == 800:
        assert len(rows) == 1, rows                                # a desktop has room for one row


# ---- no text runs past the edge of its chart -------------------------------------------------
# odp.css cuts an SVG off at its edge (overflow hidden). Every chart the harness can draw: all
# but the constellation, whose force layout needs d3-force, which the stand-in does not have.
# Widths: the chart box of a 320, 360 and 390 px phone, of a desktop, and of the home page on a
# wide screen (1100: no navigation beside it, larger type from 1600 px), with 20 px of padding a
# side (1rem on the site), which the box's width counts. Axis tick labels are not checked: the
# stand-in records an axis's values, it draws no text for them.
DRAWN = tuple(sorted(set(containers()) - {"odp-constellation"}))
PHONES = (286, 326, 356)
WIDE = 1100


@functools.lru_cache(maxsize=None)
def in_padded_box(width: int) -> dict:
    """Every chart the harness can draw, each in a container this wide with 20 px of padding."""
    return draw({c: width for c in DRAWN}, pad=20)


def placed(n, dx=0.0, dy=0.0):
    """(node, dx, dy) of n and of every node under it, offset by the translate() of its groups."""
    m = re.fullmatch(r"translate\(([-\d.e]+)(?:[ ,]+([-\d.e]+))?\)", str(n["attrs"].get("transform", "")))
    if m:
        dx, dy = dx + float(m.group(1)), dy + float(m.group(2) or 0)
    yield n, dx, dy
    for c in n["children"]:
        yield from placed(c, dx, dy)


def text_box(n, dx=0.0, dy=0.0) -> tuple:
    """(left, right, top, bottom) of a text in its SVG's units, estimated: a character 0.552 x the
    font size wide (legend() reckons 5.8 px at 10.5 px), the line from 0.75 x the font size above
    its baseline to 0.25 below it; placed by its anchor and its dy."""
    size = float(n["attrs"]["font-size"])
    w, x = 0.552 * size * len(n["text"]), dx + float(n["attrs"].get("x", 0))
    left = {"end": x - w, "middle": x - w / 2}.get(n["attrs"].get("text-anchor"), x)
    shift = str(n["attrs"].get("dy", 0))
    base = dy + float(n["attrs"].get("y", 0)) + (float(shift[:-2]) * size if shift.endswith("em") else float(shift))
    return left, left + w, base - .75 * size, base + .25 * size


@pytest.mark.parametrize("width", PHONES + (800, WIDE))
@pytest.mark.parametrize("chart", DRAWN)
def test_no_text_runs_past_the_edge_of_its_chart(chart, width):
    svgs = [n for n in walk(in_padded_box(width)[chart]) if n["tag"] == "svg"]
    assert svgs, chart
    past = []
    for svg in svgs:
        _, _, w, h = map(float, svg["attrs"]["viewBox"].split())
        for n, dx, dy in placed(svg):
            if n["tag"] == "text" and n["text"]:
                left, right, top, bottom = text_box(n, dx, dy)
                if left < -.5 or right > w + .5 or top < -.5 or bottom > h + .5:
                    past.append(f"{n['text']!r}: x {left:.1f} to {right:.1f} of {w:g}, "
                                f"y {top:.1f} to {bottom:.1f} of {h:g}")
    assert not past, "\n".join(past)


@pytest.mark.parametrize("width", PHONES)
@pytest.mark.parametrize("chart", ("odp-uc1", "odp-uc2"))
def test_the_use_case_plots_keep_their_room_on_a_phone(chart, width):
    # their 300 px label column left a phone's plot no room: its axis ran backwards or over
    # a few pixels, under the row labels. On a phone the chart keeps its room and scrolls
    tree = in_padded_box(width)[chart]
    (ax,) = [n["axis"] for n in walk(tree) if n["axis"] and n["axis"]["orient"] == "bottom"]
    xs = [x for x in ax["positions"] if x is not None]
    assert xs == sorted(xs) and xs[-1] - xs[0] >= 150, xs          # its ticks, over a plot of 200 px
    assert [n for n in walk(tree) if n["attrs"].get("class") == "odp-scroll"]


# An axis's tick labels, from the place, value and label the stand-in records for each tick.
# In Chrome the axis's 11 px Outfit digits are about 7.7 px wide ("100k" measured 31 px),
# wider than text_box's estimate for words; a label sits in the middle of its tick.
TICK_CHAR = 7.7


def axis_labels(tree) -> list:
    """The tick labels of each horizontal axis of a chart, left to right: (label, left, right,
    width of the SVG), each label TICK_CHAR a character wide in the middle of its tick. A time
    axis is left out: d3 labels its ticks with dates ("2026", "April"), the stand-in only with
    numbers of milliseconds, so these tests do not check its labels; they need a check in a real
    browser."""
    axes = []
    for svg in (n for n in walk(tree) if n["tag"] == "svg"):
        w = float(svg["attrs"]["viewBox"].split()[2])
        for n, dx, _dy in placed(svg):
            ax = n["axis"]
            if not ax or ax["orient"] not in ("bottom", "top") or ax["time"]:
                continue
            labels = [(str(label), dx + at - TICK_CHAR * len(str(label)) / 2,
                       dx + at + TICK_CHAR * len(str(label)) / 2, w)
                      for label, at in zip(ax["labels"], ax["positions"]) if label and at is not None]
            axes.append(sorted(labels, key=lambda t: t[1]))
    return axes


def labels_past_the_edge(tree) -> list:
    return [f"{label!r}: x {left:.1f} to {right:.1f} of {w:g}"
            for axis in axis_labels(tree) for label, left, right, w in axis if left < -.5 or right > w + .5]


def labels_that_meet(tree) -> list:
    """Neighbouring tick labels of an axis less than 2 px apart."""
    return [f"{a!r} and {b!r}: {b_left - a_right:.1f} px apart" for axis in axis_labels(tree)
            for (a, _, a_right, _), (b, b_left, _, _) in zip(axis, axis[1:]) if b_left - a_right < 2]


@pytest.mark.parametrize("width", PHONES + (800, WIDE))
@pytest.mark.parametrize("chart", DRAWN)
def test_no_axis_label_runs_past_the_edge_of_its_chart(chart, width):
    past = labels_past_the_edge(in_padded_box(width)[chart])
    assert not past, "\n".join(past)


# The version names under the additions chart ('v1.0.0') hold dots, which TICK_CHAR counts as
# digits: in Chrome they keep 1.7 px apart on a 320 px phone, 11.8 px at 390. They wait with that
# chart's other labels on phones, which the owner deferred; strict, so that a fix shows here.
ADDITIONS_ON_A_PHONE = pytest.mark.xfail(strict=True, reason="additions chart: its labels on phones are deferred")


@pytest.mark.parametrize("chart, width", [
    pytest.param(c, w, marks=ADDITIONS_ON_A_PHONE) if c == "odp-additions" and w in PHONES else (c, w)
    for c in DRAWN for w in PHONES + (800, WIDE)])
def test_neighbouring_axis_labels_do_not_meet(chart, width):
    # on a phone UC2 keeps a plot of 200 px: the six ticks it asked for gave nine labels 25 px
    # apart, which ran together ('-0.10+0.00+0.10...'); RQ2's axis, 60-130 px long, put six
    # labels into it
    meet = labels_that_meet(in_padded_box(width)[chart])
    assert not meet, "\n".join(meet)


def test_only_the_changelog_chart_has_a_time_axis():
    # the axis checks leave time axes out; no other chart's axis may go with them
    timed = {chart for chart, tree in in_padded_box(800).items() for n in walk(tree) if (n["axis"] or {}).get("time")}
    assert timed == {"odp-history"}, timed


HISTORY = json.loads((REPO / "docs" / "data" / "history.json").read_text(encoding="utf-8"))


def next_harvest(date: str) -> str:
    """The first harvest after date: the harvest runs on the first of January, April, July and October."""
    year, month = map(int, date.split("-")[:2])
    month = (month - 1) // 3 * 3 + 4                       # the first month of the next quarter
    return f"{year + month // 13}-{(month - 1) % 12 + 1:02d}-01"


def with_next_version(date: str | None = None, history: list | None = None) -> list:
    """A history.json (the release's unless given) and the version after its last one, dated date
    (by default the next harvest)."""
    history = HISTORY if history is None else history
    last = history[-1]
    major, minor, _ = map(int, last["version"].split("."))
    nxt = {**last, "version": f"{major}.{minor + 1}.0", "tag": f"v{major}.{minor + 1}.0",
           "date": date or next_harvest(last["date"]),
           "discovered": last["discovered"] + 40, "kept": last["kept"] + 5, "pairs": last["pairs"] + 9,
           "added": {"ontologies": 40, "kept": 5, "excluded": 35, "pairs": 9}}
    return history + [nxt]


def a_year_on() -> list:
    """The release's history.json and a version at each of the next four harvests."""
    return functools.reduce(lambda history, _: with_next_version(history=history), range(4), HISTORY)


# the next version at the next harvest, and one out of turn, on the 18th of the month of the harvest
# after (2027-01-01 and 2027-04-18 after v2.1.0, of 2026-12-18)
NEXT_DATES = (next_harvest(HISTORY[-1]["date"]), next_harvest(next_harvest(HISTORY[-1]["date"]))[:-2] + "18")


@pytest.mark.parametrize("width", PHONES + (800, WIDE))
@pytest.mark.parametrize("date", NEXT_DATES, ids=("at the next harvest", "out of turn"))
def test_the_next_version_keeps_one_time_axis(date, width):
    # the harvest runs on the first of January, April, July and October. With one more version the
    # checks above failed for the Changelog's time axis: the stand-in labelled its ticks with
    # milliseconds ('1800000000000', about 100 px), not as d3 does ('2027', 'April'), while Chrome
    # cut no label. The chart's one horizontal axis is that time axis, which the checks leave out
    tree = draw({"odp-history": width}, payloads={"data/history.json": with_next_version(date)},
                pad=20)["odp-history"]
    assert [n["axis"]["time"] for n in walk(tree) if n["axis"] and n["axis"]["orient"] == "bottom"] == [True]


def version_names(width: int, payload=None) -> tuple:
    """The Changelog chart in a box with 20 px of padding: the box (left, right, top, bottom) of each
    version's name under its axis, by name; the width and height of the SVG; the y of the axis."""
    tree = draw({"odp-history": width}, pad=20,
                payloads=None if payload is None else {"data/history.json": payload})["odp-history"]
    (svg,) = [n for n in walk(tree) if n["tag"] == "svg"]
    _, _, w, h = map(float, svg["attrs"]["viewBox"].split())
    names = {n["text"]: text_box(n, dx, dy) for n, dx, dy in placed(svg)
             if n["tag"] == "text" and re.match(r"v\d+\.\d+\.\d+", n["text"] or "")}
    (axis,) = [n for n in walk(svg) if n["axis"] and n["axis"]["orient"] == "bottom"]
    return names, w, h, float(re.fullmatch(r"translate\(0,([\d.]+)\)", axis["attrs"]["transform"]).group(1))


@pytest.mark.parametrize("width", PHONES + (800, WIDE))
@pytest.mark.parametrize("payload", ["release", "next version", "a year on"])
def test_version_names_neither_overlap_nor_leave_the_chart(payload, width):
    # v2.0.0 and v2.1.0, two days apart, were written over each other at every width, and v1.4.0
    # over both. A name moves to a row below; one that fits no row is left out (its point's tooltip
    # and the list under the chart name it), the newest never. The checks must hold for the
    # releases to come too, whose names crowd the right end more
    data = {"release": HISTORY, "next version": with_next_version(), "a year on": a_year_on()}[payload]
    names, w, h, base = version_names(width, data)
    meet = [(a, b) for a, b in itertools.combinations(names, 2)
            if min(names[a][1], names[b][1]) > max(names[a][0], names[b][0])
            and min(names[a][3], names[b][3]) > max(names[a][2], names[b][2])]
    assert not meet, (meet, names)
    assert all(0 <= left and right <= w and 0 <= top and bottom <= h
               for left, right, top, bottom in names.values()), (w, h, names)
    newest = max(data, key=lambda d: d["date"])
    assert any(name.split()[0] == "v" + newest["version"] for name in names), names
    # a name is left out only when all three rows are taken. The plot keeps its height (its axis
    # stays at 300 - 52 px), and each row of names below the first makes the chart 14 px taller
    rows = {round(top, 6) for _, _, top, _ in names.values()}
    assert len(names) == len(data) or len(rows) == 3, (sorted(names), sorted(rows))
    assert base == 248 and h == 300 + 14 * (len(rows) - 1), (base, h, sorted(rows))


# v2.1.0's history.json, as far as the chart reads it
V2_1_0 = [dict(zip(("version", "date", "comparable", "discovered", "kept", "pairs"), v)) for v in [
    ("1.0.0", "2025-11-28", False, None, None, None), ("1.2.0", "2026-08-05", True, 1973, 501, 1517),
    ("1.3.0", "2026-11-08", True, 3705, 679, 1719), ("1.4.0", "2026-12-02", True, 3779, 693, 1741),
    ("2.0.0", "2026-12-16", True, 3764, 683, 1761), ("2.1.0", "2026-12-18", True, 3776, 684, 1762)]]


@pytest.mark.parametrize("width", (800, WIDE))
def test_a_desktop_names_every_version_of_v2_1_0(width):
    # with v2.1.0's six versions a desktop has room for every name. Later releases crowd the
    # right end and may leave out an older name, so this check keeps to v2.1.0's history
    names = version_names(width, V2_1_0)[0]
    assert sorted(name.split()[0] for name in names) == sorted("v" + d["version"] for d in V2_1_0), names


@pytest.mark.parametrize("width", PHONES + (506, 566, 666, 800, WIDE))
def test_funnel_names_do_not_overlap(width):
    # a band's name stands under its middle. With the v2.1.0 figures 'No pattern overlap' and
    # 'Unparseable' ran together in a 540 px window (a box of 506 px), 'Unparseable' and 'Duplicate
    # of another' from 600 to 768 px. A name that would meet the one before it is left out, as one
    # without room in its band is: the band's tooltip names it
    (svg,) = [n for n in walk(draw({"odp-funnel": width}, pad=20)["odp-funnel"]) if n["tag"] == "svg"]
    names = sorted((text_box(n, dx, dy), n["text"]) for n, dx, dy in placed(svg) if n["attrs"].get("class") == "lab")
    assert names, width
    meet = [(a, b) for (box_a, a), (box_b, b) in zip(names, names[1:]) if box_b[0] - box_a[1] < 2]
    assert not meet, (meet, names)


@pytest.mark.parametrize("width", PHONES + (800,))
def test_top_pattern_bars_stay_readable(width):
    # three columns side by side left a phone no room for bars (they shrank to 1 px); too narrow
    # for that, the columns stack. Each bar is its count on its column's scale, the longest at least 60 px
    cols = {}
    for n in walk(in_padded_box(width)["odp-toppat"]):
        if n["tag"] == "rect" and n["tip"]:
            count = int(re.search(r"reused by ([\d,]+)", n["tip"]).group(1).replace(",", ""))
            cols.setdefault(source_of(n["tip"]), []).append((count, float(n["attrs"]["width"])))
    assert set(cols) == {"github", "noOBO", "OBO"}, cols
    for src, bars in cols.items():
        most, longest = max(bars)
        assert longest >= 60 and all(w == pytest.approx(longest * k / most) for k, w in bars), (src, bars)


METRICS = ("Ontologies", "Pairs", "Patterns", "Complete pairs")


def datasets_chart(width: int) -> dict:
    """The Datasets chart in a padded box: its column headers [(top, left, right, text)], the
    lines of its note and the top of the first, the longest bar of each column and the bottom
    of the lowest bar."""
    (svg,) = [n for n in walk(in_padded_box(width)["odp-views"]) if n["tag"] == "svg"]
    texts = [(n, text_box(n, dx, dy)) for n, dx, dy in placed(svg) if n["tag"] == "text" and n["text"]]
    longest, bottom = {}, 0
    for n in walk(svg):
        if n["attrs"].get("class") == "odp-band":
            metric = re.search(r"<br>(.*?): ", n["tip"]).group(1)
            longest[metric] = max(longest.get(metric, 0), float(n["attrs"]["width"]))
            bottom = max(bottom, float(n["attrs"]["y"]) + float(n["attrs"]["height"]))
    note = [(n["text"], top) for n, (_, _, top, _) in texts if n["attrs"].get("opacity") == .55]
    return {"heads": sorted((top, left, right, n["text"]) for n, (left, right, top, _) in texts if n["text"] in METRICS),
            "note": [t for t, _ in note], "note_top": min(top for _, top in note), "longest": longest,
            "bars_bottom": bottom}


@pytest.mark.parametrize("width", PHONES + (800,))
def test_the_datasets_chart_keeps_its_headers_apart_and_its_note_whole(width):
    # four columns 26-46 px wide put a phone's headers over each other: a column without room for
    # its header (about 5.8 px a character) moves to a band of rows below. A note too long for one
    # line wraps, word for word
    chart, desktop = datasets_chart(width), datasets_chart(800)
    heads = chart["heads"]
    assert sorted(t for *_, t in heads) == sorted(METRICS)
    assert all(b[1] - a[2] >= 4 for a, b in zip(heads, heads[1:]) if a[0] == b[0]), heads
    assert sorted(chart["longest"]) == sorted(METRICS) and min(chart["longest"].values()) >= 60, chart["longest"]
    assert len(desktop["note"]) == 1 and " ".join(chart["note"]) == desktop["note"][0], chart["note"]
    assert chart["note_top"] >= chart["bars_bottom"] + 2, (chart["note_top"], chart["bars_bottom"])


# the charts whose legend is a row of entries above the plot
LEGEND_CHARTS = ("odp-additions", "odp-forms", "odp-rq3", "odp-uc1")


def swatch(n) -> bool:
    """A legend entry's colour key: a 10 px square, or a dot of radius 5."""
    a = n["attrs"]
    return (n["tag"] == "rect" and a.get("width") == 10 and a.get("height") == 10) or \
        (n["tag"] == "circle" and a.get("r") == 5)


def legend_and_plot(svg) -> tuple:
    """The legend rows of an SVG {baseline: [(left, right)]}, an entry being a text drawn just after
    its swatch, and the top of the plot: the highest edge of any other rect, dot or line."""
    rows, tops = {}, []
    for n, dx, dy in placed(svg):
        for a, b in zip(n["children"], n["children"][1:]):
            if swatch(a) and b["tag"] == "text":
                left, right, _, _ = text_box(b, dx, dy)
                rows.setdefault(dy + float(b["attrs"].get("y", 0)), []).append((left, right))
        a = n["attrs"]
        if n["tag"] == "rect" and not swatch(n):
            tops.append(dy + float(a["y"]))
        elif n["tag"] == "circle" and not swatch(n):
            tops.append(dy + float(a["cy"]) - float(a["r"]))
        elif n["tag"] == "line":
            tops.append(dy + min(float(a["y1"]), float(a["y2"])))
    return rows, min(tops)


@pytest.mark.parametrize("width", PHONES + (800,))
@pytest.mark.parametrize("chart", LEGEND_CHARTS)
def test_a_legend_too_wide_for_its_chart_wraps_above_the_plot(chart, width):
    def look(w):
        (svg,) = [n for n in walk(in_padded_box(w)[chart]) if n["tag"] == "svg"]
        _, _, vw, vh = map(float, svg["attrs"]["viewBox"].split())
        return (vw, vh, *legend_and_plot(svg))
    w, h, rows, plot = look(width)
    _, h800, rows800, _ = look(800)
    assert sum(map(len, rows.values())) == sum(map(len, rows800.values())) >= 2, rows
    # every entry inside the chart, each label ending before the next entry's swatch
    assert all(0 <= left and right <= w for row in rows.values() for left, right in row), (w, rows)
    assert all(a[1] <= b[0] - 15 for row in rows.values() for a, b in zip(sorted(row), sorted(row)[1:])), rows
    # the lowest row stands above the plot, and each extra row makes the chart 14 px taller
    assert max(rows) + 4 <= plot, (sorted(rows), plot)
    assert h - 14 * len(rows) == h800 - 14 * len(rows800), (h, sorted(rows), h800, sorted(rows800))
