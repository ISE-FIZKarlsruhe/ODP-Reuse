/* The graph viewer of the patterns page.

   Its index is data/viewer.json, built by pipeline/site_graphs.py from the
   release's corpus.zip. A pattern disc, a chip or an ontology dot of the
   constellation (viz.js sends an "odp:select" event), a search hit or a deep
   link (#pattern=<stem>, #ontology=<dataset>/<id>) draws that graph in the
   page's ontoink panel, the one that opens with DUL. An ontology opens with the
   entities of the patterns it reuses highlighted. */
(function () {
  'use strict';

  /* ---- pure helpers (pipeline/tests/test_viewer_js.py runs them in Node) ---- */

  const SOURCE_LABEL = { github: 'GitHub', noOBO: 'Paper & Repository', OBO: 'DOS-DP' };
  const DRAWN_SOURCES = ['github', 'noOBO'];   // DOS-DP ontologies are not drawn here

  // obj[key] if key is obj's own property, else undefined. Keys come from links,
  // the search box and the index; "constructor" or "__proto__" name nothing there.
  function own(obj, key) {
    return obj != null && Object.prototype.hasOwnProperty.call(obj, key) ? obj[key] : undefined;
  }

  // "#pattern=agentrole" -> {kind: "pattern", key: "agentrole"}. No hash, or a
  // heading's anchor (no "="), is not for the viewer: null. Any other "#name=..."
  // gives {bad: true}: an unknown name, no key, a broken %-escape, or an
  // ontology key that is not "<dataset>/<id>".
  // Each "/"-separated part is URI-encoded, so dotted stems and odd ids survive.
  function parseHash(hash) {
    const m = /^#?([A-Za-z][\w-]*)=(.*)$/.exec(String(hash || ''));
    if (!m) return null;
    let key = '';
    try {
      key = m[2].split('/').map(decodeURIComponent).join('/');
    } catch (e) { /* a broken %-escape */ }
    const slash = key.indexOf('/');
    const known = m[1] === 'pattern' || (m[1] === 'ontology' && slash > 0 && slash < key.length - 1);
    return known && key.trim() ? { kind: m[1], key } : { bad: true };
  }

  function hashFor(kind, key) {
    return '#' + kind + '=' + String(key).split('/').map(encodeURIComponent).join('/');
  }

  // The status line: write(text, isError) shows a message there. A message that a
  // link caused (a link the viewer cannot read, or a graph a link asks for that is
  // refused or missing) goes when the address bar moves on to a hash the viewer
  // ignores: followHash calls leaveLink() then. Any other message stays.
  function createStatus(write) {
    let aboutLink = false;
    const status = (text, isError, fromLink) => {
      aboutLink = Boolean(text && isError && fromLink);
      write(text, isError);
    };
    status.leaveLink = () => { if (aboutLink) status(''); };
    return status;
  }

  // A hash that names a graph draws it. One the viewer cannot read gets a short
  // message, and the graph drawn stays; no hash, or a heading's anchor, draws nothing
  // and clears a message that a link caused.
  // deps: status (from createStatus), scroll(), as for createShow.
  function followHash(hash, show, deps) {
    const h = parseHash(hash);
    if (!h) {
      deps.status.leaveLink();
      return 'ignored';
    }
    if (!h.bad) return show(h.kind, h.key, { fromHash: true, scroll: true });
    const text = String(hash);
    const link = text.length > 80 ? text.slice(0, 79) + '…' : text;
    const forms = DRAWN_SOURCES.map(ds => '#ontology=' + ds + '/<identifier>');
    deps.scroll();
    deps.status('The link ' + link + ' is not understood. Links look like #pattern=<name>, ' +
      forms.join(' or ') + '.', true, true);
    return 'not understood';
  }

  function nameOf(kind, key) {
    if (kind === 'pattern') return 'pattern ' + key;
    const [ds, ...rest] = String(key).split('/');
    return (own(SOURCE_LABEL, ds) || ds) + ' ontology ' + rest.join('/');
  }

  // The ontology a search names: its key, or its identifier without the
  // "<dataset>/" (within the chosen source, if any); undefined if none.
  function searchKey(index, q, source) {
    if (own(index.ontologies, q)) return q;
    return Object.keys(index.ontologies || {}).sort()
      .find(k => k.split('/').slice(1).join('/') === q && (!source || k.startsWith(source + '/')));
  }

  // The graph elements a highlight of `iris` reaches: nodes by id or IRI,
  // expression nodes that list one of them, and edges whose predicate is one.
  function highlightTargets(graph, iris) {
    const want = new Set(iris || []);
    const nodes = [];
    const edges = [];
    ((graph && graph.nodes) || []).forEach(n => {
      const d = n.data || {};
      if (want.has(d.id) || (d.iri && want.has(d.iri)) || (d.members || []).some(m => want.has(m))) {
        nodes.push(d.id);
      }
    });
    ((graph && graph.edges) || []).forEach(e => {
      const d = e.data || {};
      if (d.iri && want.has(d.iri)) edges.push(d.id);
    });
    return { nodes, edges };
  }

  // Highlights are classes on the Cytoscape elements, so narrowing to one
  // pattern and back ("all") changes nothing else in the graph. Their rules sit
  // in the graph's stylesheet. ontoink's Style select replaces the whole sheet
  // (cy.style(sheet)), which drops the rules and keeps the classes; the 'style'
  // events of that change put the rules into the new sheet, once per sheet.
  // color() gives the highlight colour.
  function ensureHighlightStyle(cy, color) {
    const sheet = cy.style();
    const styled = cy.scratch('_odpHighlight');
    if (!sheet || styled === sheet) return;
    if (!styled) cy.on('style', () => ensureHighlightStyle(cy, color));
    cy.scratch('_odpHighlight', sheet);   // before update(): its 'style' events come back here
    const hl = color();
    sheet
      .selector('node.odp-hl').style({ 'border-width': 5, 'border-color': hl, 'z-index': 99 })
      .selector('edge.odp-hl').style({ 'line-color': hl, 'target-arrow-color': hl, width: 3, 'z-index': 99 })
      .selector('.odp-dim').style({ opacity: 0.25 })
      .update();
  }

  const REASON = {
    in_class_expression: 'only inside a class expression',
    declared_only: 'only declared or annotated',
    property_axioms_only: 'only in statements about properties (sub-, equivalent or inverse properties, domain, range)',
  };
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const fmt = n => Number(n || 0).toLocaleString('en');

  function allIris(entry) {
    return [...new Set((entry.patterns || []).flatMap(p => p.iris || []))];
  }

  // The reused entities the drawing shows, of one pattern or of all: all but those
  // listed as not drawn.
  function drawnIris(entry, pattern) {
    const hidden = new Set((entry.patterns || []).flatMap(p => (p.not_drawn || []).map(n => n.iri)));
    return (pattern ? pattern.iris || [] : allIris(entry)).filter(iri => !hidden.has(iri));
  }

  // The panel above the graph: what is drawn and, for an ontology, a table of the
  // patterns it reuses (each button narrows the highlight to one) and the reused
  // entities the drawing does not show, with the reason. When it shows none of
  // them, nothing is highlighted: the panel says so and opens that list. A pattern
  // none of whose reused entities is drawn says so in its row, and its button is off.
  function infoHtml(kind, key, e) {
    if (kind === 'pattern') {
      return `<p><b>Pattern ${esc(key)}</b> · ${esc(e.library)} · ${fmt(e.entities)} entities ·
        reused by ${fmt(e.github)} GitHub and ${fmt(e.noOBO)} Paper &amp; Repository ontologies.</p>`;
    }
    const repo = e.repository && e.dataset === 'github'
      ? ` · repository <a href="https://github.com/${esc(e.repository)}">${esc(e.repository)}</a>` : '';
    const undrawn = p => (p.iris || []).length > 0 && !drawnIris(e, p).length;
    const button = p => `<button type="button" class="odp-viewer-pat" data-pattern="${esc(p.pattern)}"` +
      `${undrawn(p) ? ' disabled' : ''}>${esc(p.pattern)}</button>`;
    const rows = (e.patterns || []).map(p => `<tr>
        <td>${button(p)}</td>
        <td>${p.coverage_pct}%${p.complete ? ' (complete)' : ''}</td><td>${p.imports ? 'yes' : 'no'}</td>
        <td>${fmt((p.iris || []).length)}${undrawn(p) ? ' (the drawing shows none of them)' : ''}</td></tr>`).join('');
    const notDrawn = (e.patterns || []).flatMap(p => (p.not_drawn || []).map(n =>
      `<li><code>${esc(n.iri)}</code> (${esc(p.pattern)}): ${esc(own(REASON, n.reason) || n.reason)}</li>`)).join('');
    const noneDrawn = Boolean(notDrawn) && !drawnIris(e).length;
    const open = noneDrawn || (e.patterns || []).some(undrawn);
    const none = noneDrawn ? `<p>The drawing shows none of the reused entities, so nothing is highlighted;
        the list below gives the reasons.</p>` : '';
    return `<p><b>${esc(nameOf('ontology', key))}</b> ·
        <a href="${esc(e.source_url)}">source file</a>${repo} · ${esc(e.licence)} · ${esc(e.format || '')} ·
        ${fmt(e.entities)} entities · ${fmt(e.triples)} triples</p>
      <table class="odp-viewer-table"><thead><tr><th>Pattern (highlight)</th><th>Coverage</th>
        <th>Imports it</th><th>Reused entities</th></tr></thead><tbody>${rows}</tbody></table>
      <p><button type="button" class="odp-viewer-pat" data-pattern="">all patterns</button></p>
      ${none}${notDrawn ? `<details${open ? ' open' : ''}><summary>Reused entities the drawing does not show</summary>
        <ul>${notDrawn}</ul></details>` : ''}`;
  }

  // The index entry for a selection, or why there is none.
  function entryFor(index, kind, key) {
    const none = reason => ({ entry: null, reason });
    if (kind === 'ontology' && /^OBO\//.test(String(key))) return none('DOS-DP ontologies are not drawn here');
    const entry = own(kind === 'pattern' ? index.patterns : index.ontologies, key);
    if (!entry) return none('not in this release');
    if (!entry.graph) return none(entry.left_out || 'its graph is not part of this site');
    return { entry, reason: '' };
  }

  // The steps of one selection, apart from the page (tests drive them with stubs):
  // only the latest request draws. Asking again for what is drawn draws nothing, but
  // it counts as the latest request: one still loading is dropped, the status line
  // is cleared and the address bar gets the graph's link (unless the request came
  // from there), as after the draw. The draw's isCurrent() is true again. A request
  // that scrolls does so first, so its loading or error message is in view.
  // deps: index(), name(kind, key), status (from createStatus: a link's message is
  // cleared when the address bar leaves the link), scroll(), load(rel) -> Promise<graph>,
  // mount(kind, key, entry, graph, isCurrent) -> false if it cannot draw (it says why),
  // setHash(hash).
  function createShow(deps) {
    let seq = 0;
    let latest = 0;   // the request that counts: the newest, or the draw of what was asked for again
    let shown = null;
    return async function show(kind, key, opts = {}) {
      if (shown && shown.kind === kind && shown.key === key) {
        latest = shown.mine;
        if (opts.scroll) deps.scroll();
        if (!opts.fromHash) deps.setHash(hashFor(kind, key));
        deps.status('');
        return 'same';
      }
      const mine = ++seq;
      latest = mine;
      const isCurrent = () => mine === latest;
      if (opts.scroll) deps.scroll();
      const { entry, reason } = entryFor(deps.index(), kind, key);
      if (!entry) {
        deps.status(deps.name(kind, key) + ': ' + reason + '.', true, opts.fromHash);
        return 'refused';
      }
      deps.status('Loading ' + deps.name(kind, key) + '…');
      let graph;
      try {
        graph = await deps.load(entry.graph);
      } catch (err) {
        if (isCurrent()) {
          deps.status('The graph file of ' + deps.name(kind, key) + ' is missing (' + entry.graph + ').', true, opts.fromHash);
        }
        return 'missing';
      }
      if (!isCurrent()) return 'superseded';
      if (deps.mount(kind, key, entry, graph, isCurrent) === false) return 'not mounted';
      shown = { kind, key, mine };
      if (!opts.fromHash) deps.setHash(hashFor(kind, key));
      deps.status('');
      return 'drawn';
    };
  }

  // A cache of the last `limit` files: a visitor switching through many graphs
  // does not keep every one of them in memory (the browser's HTTP cache has them).
  function createCache(limit, fetcher) {
    const map = new Map();
    return function get(url) {
      if (map.has(url)) {
        const hit = map.get(url);
        map.delete(url);
        map.set(url, hit);
        return hit;
      }
      const value = fetcher(url);
      map.set(url, value);
      Promise.resolve(value).catch(() => map.delete(url));
      while (map.size > limit) map.delete(map.keys().next().value);
      return value;
    };
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { parseHash, hashFor, createStatus, followHash, nameOf, searchKey, highlightTargets,
                       ensureHighlightStyle, infoHtml, entryFor, createShow, createCache };
    return;
  }

  /* ---- the page ------------------------------------------------------------- */

  const SCRIPT = document.currentScript;
  // this file is <site>/javascripts/viewer.js
  const ROOT = SCRIPT && SCRIPT.src ? new URL('../', SCRIPT.src).href : new URL('./', location.href).href;
  let index = null;
  let current = null;
  let box = null;

  const tokenColor = (name, fallback) =>
    (getComputedStyle(document.body).getPropertyValue(name) || '').trim() || fallback;

  function panel() {
    // the graph panel: the first ontoink container after the viewer, else the first on the page
    const all = [...document.querySelectorAll('.ontoink-container')];
    return all.find(el => box.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING) || all[0] || null;
  }

  const status = createStatus((text, isError) => {
    const s = box.querySelector('.odp-viewer-status');
    s.textContent = text || '';
    s.classList.toggle('odp-viewer-error', Boolean(isError));
  });

  function applyHighlight(iris) {
    const api = window.ontoink;
    const inst = api && current && api.getInstance(current.id);
    if (!inst || !inst.cy) return false;
    const cy = inst.cy;
    ensureHighlightStyle(cy, () => tokenColor('--odp-coral', '#ff2e63'));
    const t = highlightTargets(current.graph, iris);
    let hit = cy.collection();
    t.nodes.concat(t.edges).forEach(id => { hit = hit.union(cy.getElementById(id)); });
    cy.batch(() => {
      cy.elements().removeClass('odp-hl odp-dim');
      if (hit.length) {
        cy.elements().difference(hit).addClass('odp-dim');
        hit.addClass('odp-hl');
      }
    });
    if (hit.length) cy.animate({ fit: { eles: hit, padding: 70 } }, { duration: 300 });
    else cy.fit(undefined, 30);
    return true;
  }

  function whenReady(run, tries = 120) {
    if (run() || tries <= 0) return;
    requestAnimationFrame(() => whenReady(run, tries - 1));
  }

  function renderInfo() {
    const info = box.querySelector('.odp-viewer-info');
    info.innerHTML = current ? infoHtml(current.kind, current.key, current.entry) : '';
    if (!current || current.kind === 'pattern') return;
    const e = current.entry;
    info.querySelectorAll('.odp-viewer-pat').forEach(b => b.addEventListener('click', () => {
      const p = b.dataset.pattern;
      const iris = p ? ((e.patterns || []).find(x => x.pattern === p) || {}).iris || [] : allIris(e);
      info.querySelectorAll('.odp-viewer-pat').forEach(o => o.setAttribute('aria-pressed', String(o === b)));
      applyHighlight(iris);
    }));
  }

  const loadGraph = createCache(3, url => fetch(url).then(r => {
    if (!r.ok) throw new Error(url + ': ' + r.status);
    return r.json();
  }));

  const deps = {
    index: () => index,
    name: nameOf,
    status,
    scroll: () => box.scrollIntoView({ behavior: 'smooth', block: 'start' }),
    load: rel => loadGraph(new URL(rel, ROOT).href),
    setHash: hash => history.replaceState(null, '', hash),
    mount(kind, key, entry, graph) {
      const el = panel();
      const api = window.ontoink;
      if (!el || !api || !api.embed) { status('The graph panel is not available on this page.', true); return false; }
      try { if (el.id && api.destroy) api.destroy(el.id); } catch (err) { /* nothing mounted yet */ }
      const id = api.embed(el, { graph, editor: false, reasoning: false, legend: true, deref: false, height: '560px' });
      current = { kind, key, entry, graph, id };
      const drawn = current;
      renderInfo();
      const iris = kind === 'ontology' ? allIris(entry) : [];
      // only the draw of another graph stops the wait for this graph's highlight;
      // a selection that draws nothing (refused, missing, still loading) does not
      whenReady(() => current !== drawn || applyHighlight(iris));
    },
  };
  const show = createShow(deps);

  function buildSearch() {
    const form = box.querySelector('.odp-viewer-search');
    const input = form.querySelector('input');
    const source = form.querySelector('select');
    const list = form.querySelector('datalist');
    const keys = Object.keys(index.ontologies || {}).sort();
    const fill = () => {
      const ds = source.value;
      list.innerHTML = keys.filter(k => !ds || k.startsWith(ds + '/'))
        .map(k => `<option value="${esc(k)}"></option>`).join('');
    };
    source.addEventListener('change', fill);
    fill();
    form.addEventListener('submit', ev => {
      ev.preventDefault();
      const q = input.value.trim();
      if (!q) return;
      const hit = searchKey(index, q, source.value);
      if (hit) show('ontology', hit, { scroll: true });
      else status('No ontology with the identifier ' + q + (source.value ? ' in ' + SOURCE_LABEL[source.value] : '') + '.', true);
    });
    // a committed value (a picked suggestion, leaving the box) draws; Enter also submits,
    // and the second request for what is already drawn does nothing
    input.addEventListener('change', () => {
      if (own(index.ontologies, input.value.trim())) show('ontology', input.value.trim(), { scroll: true });
    });
  }

  function init() {
    box = document.getElementById('odp-viewer');
    if (!box || box.dataset.ready) return;
    box.dataset.ready = '1';
    box.innerHTML = `
      <form class="odp-viewer-search" role="search">
        <label>Ontology <input type="search" list="odp-viewer-keys" placeholder="identifier, e.g. github/…"
          autocomplete="off" spellcheck="false"></label>
        <datalist id="odp-viewer-keys"></datalist>
        <label>Source <select><option value="">all</option><option value="github">GitHub</option>
          <option value="noOBO">Paper &amp; Repository</option></select></label>
        <button type="submit">Draw</button>
      </form>
      <p class="odp-viewer-status" aria-live="polite"></p>
      <div class="odp-viewer-info"></div>`;
    fetch(new URL(box.dataset.src, ROOT).href)
      .then(r => { if (!r.ok) throw new Error(r.status); return r.json(); })
      .then(data => {
        index = data;
        buildSearch();
        document.addEventListener('odp:select', ev => {
          const d = ev.detail || {};
          if (d.kind && d.key) show(d.kind, d.key, { scroll: d.scroll !== false });
        });
        window.addEventListener('hashchange', () => followHash(location.hash, show, deps));
        // a graph waits for the panel; a link the viewer cannot read is told at once
        const first = location.hash;
        const h = parseHash(first);
        if (h) whenReady(() => {
          if (!h.bad && (!panel() || !window.ontoink)) return false;
          followHash(first, show, deps);
          return true;
        });
      })
      .catch(() => status('The viewer index (data/viewer.json) is not available on this build of the site.', true));
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
