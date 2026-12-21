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

  // "#pattern=agentrole" -> {kind: "pattern", key: "agentrole"}; null otherwise.
  // Each "/"-separated part is URI-encoded, so dotted stems and odd ids survive.
  function parseHash(hash) {
    const m = /^#?(pattern|ontology)=(.+)$/.exec(String(hash || ''));
    if (!m) return null;
    try {
      return { kind: m[1], key: m[2].split('/').map(decodeURIComponent).join('/') };
    } catch (e) {
      return null;
    }
  }

  function hashFor(kind, key) {
    return '#' + kind + '=' + String(key).split('/').map(encodeURIComponent).join('/');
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

  // The index entry for a selection, or why there is none.
  function entryFor(index, kind, key) {
    const none = reason => ({ entry: null, reason });
    if (kind === 'ontology' && /^OBO\//.test(String(key))) return none('DOS-DP ontologies are not drawn here');
    const entry = (((kind === 'pattern' ? index.patterns : index.ontologies)) || {})[key];
    if (!entry) return none('not in this release');
    if (!entry.graph) return none(entry.left_out || 'its graph is not part of this site');
    return { entry, reason: '' };
  }

  // The steps of one selection, apart from the page (tests drive them with stubs):
  // only the latest request draws; asking again for what is drawn does nothing; a
  // request that scrolls does so first, so its loading or error message is in view.
  // deps: index(), name(kind, key), status(text, isError), scroll(), load(rel) ->
  // Promise<graph>, mount(kind, key, entry, graph, isCurrent), setHash(hash).
  function createShow(deps) {
    let seq = 0;
    let shown = null;
    return async function show(kind, key, opts = {}) {
      if (shown && shown.kind === kind && shown.key === key) {
        if (opts.scroll) deps.scroll();
        return 'same';
      }
      const mine = ++seq;
      const isCurrent = () => mine === seq;
      if (opts.scroll) deps.scroll();
      const { entry, reason } = entryFor(deps.index(), kind, key);
      if (!entry) {
        deps.status(deps.name(kind, key) + ': ' + reason + '.', true);
        return 'refused';
      }
      deps.status('Loading ' + deps.name(kind, key) + '…');
      let graph;
      try {
        graph = await deps.load(entry.graph);
      } catch (err) {
        if (isCurrent()) deps.status('The graph file of ' + deps.name(kind, key) + ' is missing (' + entry.graph + ').', true);
        return 'missing';
      }
      if (!isCurrent()) return 'superseded';
      deps.mount(kind, key, entry, graph, isCurrent);
      shown = { kind, key };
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
    module.exports = { parseHash, hashFor, highlightTargets, entryFor, createShow, createCache };
    return;
  }

  /* ---- the page ------------------------------------------------------------- */

  const SCRIPT = document.currentScript;
  // this file is <site>/javascripts/viewer.js
  const ROOT = SCRIPT && SCRIPT.src ? new URL('../', SCRIPT.src).href : new URL('./', location.href).href;
  const SOURCE_LABEL = { github: 'GitHub', noOBO: 'Paper & Repository' };
  const REASON = {
    in_class_expression: 'only inside a class expression',
    declared_only: 'only declared or annotated',
    property_axioms_only: 'only in statements about properties (sub-, equivalent or inverse properties, domain, range)',
  };
  let index = null;
  let current = null;
  let box = null;

  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const fmt = n => Number(n || 0).toLocaleString('en');
  const tokenColor = (name, fallback) =>
    (getComputedStyle(document.body).getPropertyValue(name) || '').trim() || fallback;

  function panel() {
    // the graph panel: the first ontoink container after the viewer, else the first on the page
    const all = [...document.querySelectorAll('.ontoink-container')];
    return all.find(el => box.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING) || all[0] || null;
  }

  function status(text, isError) {
    const s = box.querySelector('.odp-viewer-status');
    s.textContent = text || '';
    s.classList.toggle('odp-viewer-error', Boolean(isError));
  }

  function nameOf(kind, key) {
    if (kind === 'pattern') return 'pattern ' + key;
    const [ds, ...rest] = String(key).split('/');
    return (SOURCE_LABEL[ds] || ds) + ' ontology ' + rest.join('/');
  }

  function allIris(entry) {
    return [...new Set((entry.patterns || []).flatMap(p => p.iris || []))];
  }

  // Highlights are classes on the Cytoscape elements, so narrowing to one
  // pattern and back ("all") changes nothing else in the graph.
  function ensureStyle(cy) {
    if (cy.scratch('_odpHighlight')) return;
    const hl = tokenColor('--odp-coral', '#ff2e63');
    cy.style()
      .selector('node.odp-hl').style({ 'border-width': 5, 'border-color': hl, 'z-index': 99 })
      .selector('edge.odp-hl').style({ 'line-color': hl, 'target-arrow-color': hl, width: 3, 'z-index': 99 })
      .selector('.odp-dim').style({ opacity: 0.25 })
      .update();
    cy.scratch('_odpHighlight', true);
  }

  function applyHighlight(iris) {
    const api = window.ontoink;
    const inst = api && current && api.getInstance(current.id);
    if (!inst || !inst.cy) return false;
    const cy = inst.cy;
    ensureStyle(cy);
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
    if (!current) { info.innerHTML = ''; return; }
    const e = current.entry;
    if (current.kind === 'pattern') {
      info.innerHTML = `<p><b>Pattern ${esc(current.key)}</b> · ${esc(e.library)} · ${fmt(e.entities)} entities ·
        reused by ${fmt(e.github)} GitHub and ${fmt(e.noOBO)} Paper &amp; Repository ontologies.</p>`;
      return;
    }
    const repo = e.repository && e.dataset === 'github'
      ? ` · repository <a href="https://github.com/${esc(e.repository)}">${esc(e.repository)}</a>` : '';
    const rows = (e.patterns || []).map(p => `<tr>
        <td><button type="button" class="odp-viewer-pat" data-pattern="${esc(p.pattern)}">${esc(p.pattern)}</button></td>
        <td>${p.coverage_pct}%${p.complete ? ' (complete)' : ''}</td><td>${p.imports ? 'yes' : 'no'}</td>
        <td>${fmt((p.iris || []).length)}</td></tr>`).join('');
    const notDrawn = (e.patterns || []).flatMap(p => (p.not_drawn || []).map(n =>
      `<li><code>${esc(n.iri)}</code> (${esc(p.pattern)}): ${esc(REASON[n.reason] || n.reason)}</li>`)).join('');
    info.innerHTML = `<p><b>${esc(nameOf('ontology', current.key))}</b> ·
        <a href="${esc(e.source_url)}">source file</a>${repo} · ${esc(e.licence)} · ${esc(e.format || '')} ·
        ${fmt(e.entities)} entities · ${fmt(e.triples)} triples</p>
      <table class="odp-viewer-table"><thead><tr><th>Pattern (highlight)</th><th>Coverage</th>
        <th>Imports it</th><th>Reused entities</th></tr></thead><tbody>${rows}</tbody></table>
      <p><button type="button" class="odp-viewer-pat" data-pattern="">all patterns</button></p>
      ${notDrawn ? `<details><summary>Reused entities the drawing does not show</summary><ul>${notDrawn}</ul></details>` : ''}`;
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

  const show = createShow({
    index: () => index,
    name: nameOf,
    status,
    scroll: () => box.scrollIntoView({ behavior: 'smooth', block: 'start' }),
    load: rel => loadGraph(new URL(rel, ROOT).href),
    setHash: hash => history.replaceState(null, '', hash),
    mount(kind, key, entry, graph, isCurrent) {
      const el = panel();
      const api = window.ontoink;
      if (!el || !api || !api.embed) { status('The graph panel is not available on this page.', true); return; }
      try { if (el.id && api.destroy) api.destroy(el.id); } catch (err) { /* nothing mounted yet */ }
      const id = api.embed(el, { graph, editor: false, reasoning: false, legend: true, deref: false, height: '560px' });
      current = { kind, key, entry, graph, id };
      renderInfo();
      const iris = kind === 'ontology' ? allIris(entry) : [];
      // a later selection stops the wait for this graph's highlight
      whenReady(() => !isCurrent() || applyHighlight(iris));
    },
  });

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
      const hit = index.ontologies[q] ? q
        : keys.find(k => k.split('/').slice(1).join('/') === q && (!source.value || k.startsWith(source.value + '/')));
      if (hit) show('ontology', hit, { scroll: true });
      else status('No ontology with the identifier ' + q + (source.value ? ' in ' + SOURCE_LABEL[source.value] : '') + '.', true);
    });
    // a committed value (a picked suggestion, leaving the box) draws; Enter also submits,
    // and the second request for what is already drawn does nothing
    input.addEventListener('change', () => {
      if (index.ontologies[input.value.trim()]) show('ontology', input.value.trim(), { scroll: true });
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
        window.addEventListener('hashchange', () => {
          const h = parseHash(location.hash);
          if (h) show(h.kind, h.key, { fromHash: true, scroll: true });
        });
        const h = parseHash(location.hash);
        if (h) whenReady(() => {
          if (!panel() || !window.ontoink) return false;
          show(h.kind, h.key, { fromHash: true, scroll: true });
          return true;
        });
      })
      .catch(() => status('The viewer index (data/viewer.json) is not available on this build of the site.', true));
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
