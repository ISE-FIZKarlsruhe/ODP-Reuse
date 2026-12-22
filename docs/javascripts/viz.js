/* ==========================================================================
   ODP-Reuse — interactive figures.
   Every chart reads a JSON payload emitted by pipeline/gen_site.py, so the
   figures cannot drift from the data. D3 only; no chart library.
   ========================================================================== */
(function () {
  'use strict';

  // viz.js is always served from <site-root>/javascripts/viz.js, so its own URL
  // yields the site root whatever page is being viewed.
  //
  // This matters because every data-src is site-root-relative ("data/foo.json").
  // fetch() resolves a relative URL against the PAGE, and mkdocs-material uses
  // directory URLs, so on /ODP-Reuse/filters/ the browser asked for
  // /ODP-Reuse/filters/data/rules.json and got a 404 -- every figure below the
  // site root failed, and navigation.instant made the root page fail too once it
  // had been navigated away from and back.
  const SITE_ROOT = (function () {
    const s = document.currentScript
      || document.querySelector('script[src*="javascripts/viz.js"]');
    try {
      return s ? new URL('../', s.src).href : new URL('./', location.href).href;
    } catch (e) {
      return new URL('./', location.href).href;
    }
  })();

  const tip = (() => {
    let el = null;
    return {
      show(html, ev) {
        if (!el) { el = document.createElement('div'); el.className = 'odp-tip';
                   document.body.appendChild(el); }
        el.innerHTML = html; el.style.opacity = '1';
        const pad = 14;
        let x = ev.clientX + pad, y = ev.clientY + pad;
        const r = el.getBoundingClientRect();
        if (x + r.width > innerWidth) x = ev.clientX - r.width - pad;
        if (y + r.height > innerHeight) y = ev.clientY - r.height - pad;
        el.style.left = x + 'px'; el.style.top = y + 'px';
      },
      hide() { if (el) el.style.opacity = '0'; }
    };
  })();

  const fmt = n => n.toLocaleString('en-US');
  // the width of a line of chart text, estimated: about 0.552 x the font size a character
  // (legend() reckons 5.8 px at 10.5 px)
  const textW = (s, size) => 0.552 * size * String(s).length;
  // a count as the page prose writes it (pipeline/site_stats.py count_word, count_words): in
  // words below ten, in digits from ten up. Counts of one kind in one note are written alike, in
  // words when every one is below ten, else in digits; with start the first begins the note,
  // where a count below ten is still a word ("three of 36"). A note begins in lower case.
  const NUMBER_WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'];
  const small = n => Number.isInteger(n) && n >= 0 && n < 10;
  const countWord = n => (small(n) ? NUMBER_WORDS[n] : fmt(n));
  const countWords = (ns, start = false) => ns.map((n, i) =>
    (ns.every(small) || (start && i === 0) ? countWord(n) : fmt(n)));
  // an axis's tick label: odp.css sets it in 11 px Outfit, whose digits are about 7.7 px
  // wide in Chrome ("100k" is 31 px), wider than textW reckons for words
  const tickW = s => 7.7 * String(s).length;
  // the number of ticks to ask d3 for on an axis this many px long: one per 50 px, from one to
  // most (d3 may draw half as many again: six asked over -0.1 to 0.7 gave nine)
  const ticksFor = (length, most) => Math.min(most, Math.max(1, Math.floor(length / 50)));
  // a chart with a 300 px column of row labels keeps 200 px for its plot and 30 px beside
  // it: narrower, it scrolls in its box (scrollSvg)
  const LABELLED_MIN = 530;
  // a text in lines no wider than width (by textW), broken between words
  const wrapWords = (s, width, size) => s.split(' ').reduce((lines, w) => {
    const longer = lines.length ? `${lines[lines.length - 1]} ${w}` : null;
    if (longer != null && textW(longer, size) <= width) lines[lines.length - 1] = longer;
    else lines.push(w);
    return lines;
  }, []);
  // The colour tokens are declared on [data-md-color-scheme], which
  // mkdocs-material sets on <body>, not <html>. Reading them from <html>
  // returned "" for every token, so every token-coloured chart drew in black.
  const css = v => getComputedStyle(document.body || document.documentElement)
    .getPropertyValue(v).trim();

  // One colour per source on every chart but the Patterns-page constellation (reuseGraph), in
  // both colour schemes: the validated chart tokens in odp.css. A payload names a source by its
  // key ("noOBO"), by a view of it ("noOBO-reuse") or by its label ("Paper & Repository"); all
  // three get the same colour.
  const SOURCES = [['github', 'GitHub'], ['noOBO', 'Paper & Repository'], ['OBO', 'DOS-DP']];
  const SOURCE_TOKEN = { github: '--odp-src-github', noOBO: '--odp-src-noobo', OBO: '--odp-src-obo' };
  const sourceKey = name => (SOURCES.find(([ds, label]) =>
    name === ds || name === label || String(name).startsWith(ds + '-')) || [null])[0];
  const sourceColor = name => css(SOURCE_TOKEN[sourceKey(name)] || '--odp-line');

  async function load(el) {
    // Resolved against SITE_ROOT, not the page: see the note at the top.
    const url = new URL(el.dataset.src, SITE_ROOT).href;
    const r = await fetch(url);
    if (!r.ok) throw new Error(url + ': ' + r.status);
    return r.json();
  }

  /* ---- funnel: horizontal stacked band, the corpus at a glance ---------- */
  async function funnel(el) {
    const data = await load(el);
    const total = d3.sum(data, d => d.n);
    const W = el.clientWidth || 800, H = 132, top = 34;
    const svg = d3.select(el).append('svg')
      .attr('viewBox', `0 0 ${W} ${H}`).attr('role', 'img')
      .attr('aria-label', 'Corpus composition by quality-gate verdict');
    const x = d3.scaleLinear().domain([0, total]).range([0, W]);

    let acc = 0;
    svg.selectAll('rect').data(data).join('rect')
      .attr('class', 'odp-band')
      .attr('x', d => { const v = x(acc); acc += d.n; return v; })
      .attr('y', top).attr('height', 54).attr('rx', 3)
      .attr('width', d => Math.max(1, x(d.n) - 1.5))
      .attr('fill', d => d.color)
      .on('mousemove', (ev, d) => tip.show(
        `<b>${d.label}</b><br>${fmt(d.n)} ontologies · ` +
        `${(100 * d.n / total).toFixed(1)}%`, ev))
      .on('mouseleave', tip.hide);

    const kept = data.find(d => d.rule === 'KEPT');
    svg.append('text').attr('x', 0).attr('y', 20)
      .attr('class', 'odp-value').attr('font-size', 15)
      .text(`${fmt(total)} harvested`);
    if (kept) {
      svg.append('text').attr('x', W).attr('y', 20).attr('text-anchor', 'end')
        .attr('class', 'odp-value').attr('font-size', 15)
        .attr('fill', kept.color)
        .text(`${fmt(kept.n)} usable (${(100 * kept.n / total).toFixed(0)}%)`);
    }
    // a band's name under its middle, where the band is over 54 px wide, the name stays inside
    // the chart (the last band's can pass its edge) and keeps 4 px from the name before it (by
    // textW). Other names are not drawn at all (hidden, they still ran past the edge); the
    // band's tooltip names it
    acc = 0;
    let end = -Infinity;                       // where the last name drawn ends
    const named = data.map(d => { const v = x(acc) + (x(d.n) / 2); acc += d.n; return { d, cx: v }; })
      .filter(b => {
        const half = textW(b.d.label, 10) / 2;
        if (x(b.d.n) <= 54 || b.cx - half < Math.max(0, end + 4) || b.cx + half > W) return false;
        end = b.cx + half;
        return true;
      });
    svg.selectAll('.lab').data(named).join('text')
      .attr('class', 'lab').attr('x', b => b.cx)
      .attr('y', top + 76).attr('text-anchor', 'middle').attr('font-size', 10)
      .attr('fill', 'currentColor').attr('opacity', .75)
      .text(b => b.d.label);
  }

  /* ---- per-portion rule breakdown -------------------------------------- */
  async function rules(el) {
    const data = await load(el);
    const W = el.clientWidth || 800, rowH = 56, H = data.length * rowH + 24;
    const svg = d3.select(el).append('svg').attr('viewBox', `0 0 ${W} ${H}`);
    const max = d3.max(data, d => d.discovered);
    const x = d3.scaleLinear().domain([0, max]).range([0, W - 150]);

    data.forEach((row, i) => {
      const g = svg.append('g').attr('transform', `translate(0,${i * rowH + 16})`);
      g.append('text').attr('x', 0).attr('y', 20).attr('font-size', 12)
        .attr('font-weight', 600).text(row.portion);
      let acc = 0;
      g.selectAll('rect').data(row.bands.filter(b => b.n > 0)).join('rect')
        .attr('class', 'odp-band')
        .attr('x', d => { const v = 150 + x(acc); acc += d.n; return v; })
        .attr('y', 4).attr('height', 26).attr('rx', 3)
        .attr('width', d => Math.max(1, x(d.n) - 1))
        .attr('fill', d => d.color)
        .on('mousemove', (ev, d) => tip.show(
          `<b>${d.rule}</b><br>${fmt(d.n)} of ${fmt(row.discovered)}`, ev))
        .on('mouseleave', tip.hide);
    });
  }

  /* ---- reuse-threshold decay ------------------------------------------- */
  // Centres for labels in one column, so that none overlaps another: each as near its wish as
  // it can be, in the order of the wishes (a tie keeps the given order), at least h apart and
  // inside lo..hi. Labels that would overlap form a block, which sits where its labels are
  // nearest their wishes.
  function spread(wish, h, lo, hi) {
    const order = wish.map((_, i) => i).sort((a, b) => wish[a] - wish[b] || a - b);
    const blocks = [];
    order.forEach(i => {
      blocks.push({ ids: [i] });
      for (;;) {
        const b = blocks[blocks.length - 1], a = blocks[blocks.length - 2], n = b.ids.length;
        const mean = b.ids.reduce((s, k, j) => s + wish[k] - j * h, 0) / n;
        b.y = Math.max(lo, Math.min(hi - (n - 1) * h, mean));
        if (!a || a.y + a.ids.length * h <= b.y) break;
        blocks.pop(); a.ids.push(...b.ids);
      }
    });
    const y = [];
    blocks.forEach(b => b.ids.forEach((k, j) => { y[k] = b.y + j * h; }));
    return y;
  }

  async function thresholds(el) {
    const data = await load(el);
    if (!data.length) return;
    const W = el.clientWidth || 800, H = 260, m = { t: 18, r: 18, b: 34, l: 46 };
    const svg = d3.select(el).append('svg').attr('viewBox', `0 0 ${W} ${H}`);
    // the thresholds the payload measures, on a linear axis: the step from 90 to 100 % is half
    // as wide as the one from 10 to 30 %
    const ts = [...new Set(data.flatMap(s => s.points.map(p => p.t)))].sort((a, b) => a - b);
    const x = d3.scaleLinear().domain(d3.extent(ts)).range([m.l, W - m.r]);
    const max = d3.max(data, s => d3.max(s.points, p => p.n)) || 1;
    const y = d3.scaleLinear().domain([0, max]).nice().range([H - m.b, m.t]);

    // a tick at each threshold; its label only where it has room (30 px to the next label: on a
    // phone, 90 and 100 % sit about 25 px apart), and the last label always
    const labelled = new Set();
    for (let i = ts.length - 1, next = Infinity; i >= 0; i--) {
      if (next - x(ts[i]) >= 30) { labelled.add(ts[i]); next = x(ts[i]); }
    }
    svg.append('g').attr('class', 'odp-axis')
      .attr('transform', `translate(0,${H - m.b})`)
      .call(d3.axisBottom(x).tickValues(ts).tickFormat(d => (labelled.has(d) ? d + '%' : '')));
    svg.append('g').attr('class', 'odp-axis')
      .attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5));

    // Each line is named at its end: just left of the end dot, a label's height above it. Where
    // lines end close together, their names move apart (spread), in the order of the end values
    // and inside the plot. A name moved down can cover part of another line's dot, so the names
    // let the pointer through to the dots' tooltips.
    const lh = 14, ends = data.map(s => s.points[s.points.length - 1]);
    const ly = spread(ends.map(p => y(p.n) - lh), lh, m.t + lh / 2, H - m.b - lh / 2);
    const line = d3.line().x(d => x(d.t)).y(d => y(d.n)).curve(d3.curveMonotoneX);
    data.forEach((s, i) => {
      const c = sourceColor(s.portion);
      svg.append('path').datum(s.points).attr('fill', 'none')
        .attr('stroke', c).attr('stroke-width', 2.5)
        .attr('stroke-linecap', 'round').attr('d', line);
      svg.selectAll(null).data(s.points).join('circle')
        .attr('cx', d => x(d.t)).attr('cy', d => y(d.n)).attr('r', 4)
        .attr('fill', c)
        .on('mousemove', (ev, d) => tip.show(
          `<b>${s.portion}</b><br>${fmt(d.n)} ontologies reuse ≥${d.t}% of a pattern`, ev))
        .on('mouseleave', tip.hide);
      svg.append('text').attr('x', x(ends[i].t) - 6).attr('y', ly[i]).attr('dy', '.32em')
        .attr('text-anchor', 'end').attr('font-size', 11).attr('pointer-events', 'none')
        .attr('font-weight', 600).attr('fill', c).text(s.portion);
    });
  }

  /* ---- RQ2: structural roles, one group of bars per role ----------------- */
  /* The roles overlap (one reused entity can take several), so they are not
     parts of a whole and are drawn side by side: one bar per dataset, its
     length the micro share (the share of all the dataset's units). */
  async function forms(el) {
    const data = await load(el);
    if (!data.length) return;
    const portions = [...new Set(data.flatMap(r => r.bars.map(b => b.portion)))];
    const W = el.clientWidth || 800, barH = 11, gap = 10, left = 170;
    const groupH = portions.length * barH + gap;
    const svg = d3.select(el).append('svg');
    // the legend over the bars; on a narrow screen from the left edge, in rows: each extra row
    // moves the bars down and makes the chart as much taller
    const top = 24 + 14 * (legend(svg, portions.map(p => [p, sourceColor(p)]), left, 10, W - 6,
      { step: 170, home: 0 }) - 1);
    const H = top + data.length * groupH + 26;
    svg.attr('viewBox', `0 0 ${W} ${H}`);
    const x = d3.scaleLinear().domain([0, 100]).range([left, W - 56]);

    // on a phone the axis is 60-130 px long: two or three ticks
    svg.append('g').attr('class', 'odp-axis')
      .attr('transform', `translate(0,${H - 22})`)
      .call(d3.axisBottom(x).ticks(ticksFor(W - 56 - left, 5)).tickFormat(d => d + '%'));

    data.forEach((row, i) => {
      const y0 = top + i * groupH;
      svg.append('text').attr('x', 0).attr('y', y0 + portions.length * barH / 2 + 4)
        .attr('font-size', 11).attr('font-weight', /any|name/.test(row.role) ? 700 : 400)
        .text(row.role);
      row.bars.forEach(b => {
        const y = y0 + portions.indexOf(b.portion) * barH;
        svg.append('rect').attr('x', x(0)).attr('y', y).attr('height', barH - 2)
          .attr('rx', 2).attr('width', Math.max(1, x(b.micro) - x(0)))
          .attr('fill', sourceColor(b.portion))
          .on('mousemove', ev => tip.show(
            `<b>${row.role}</b> · ${b.portion}<br>` +
            `micro ${b.micro.toFixed(2)}% · macro ${b.macro.toFixed(2)}%<br>` +
            `in ${fmt(b.n_with)} of ${fmt(b.n)} ontologies`, ev))
          .on('mouseleave', tip.hide);
        svg.append('text').attr('x', x(b.micro) + 4).attr('y', y + barH - 3)
          .attr('font-size', 9).attr('opacity', .75).text(b.micro.toFixed(1) + '%');
      });
    });
  }

  /* ---- RQ3: adds / same / fewer / incomparable, per ontology and per pair -- */
  async function rq3Stack(el) {
    const data = await load(el);
    if (!data.length) return;
    const keys = ['adds', 'same', 'fewer', 'incomparable'];
    const label = { adds: 'adds constructs', same: 'same', fewer: 'fewer',
                    incomparable: 'incomparable' };
    const color = { adds: css('--odp-coral'), same: css('--odp-amber'),
                    fewer: css('--odp-mint'), incomparable: css('--odp-violet') };
    const W = el.clientWidth || 800, rowH = 30, left = 230;
    const svg = d3.select(el).append('svg');
    // the legend over the bars; on a narrow screen from the left edge, in rows (as in forms)
    const top = 26 + 14 * (legend(svg, keys.map(k => [label[k], color[k]]), left, 10, W - 10,
      { step: 140, home: 0 }) - 1);
    const H = top + data.length * rowH + 10;
    svg.attr('viewBox', `0 0 ${W} ${H}`);
    const x = d3.scaleLinear().domain([0, 100]).range([left, W - 10]);
    data.forEach((row, i) => {
      const y = top + i * rowH;
      svg.append('text').attr('x', 0).attr('y', y + 14).attr('font-size', 11)
        .text(`${row.portion} · ${row.block} (n = ${fmt(row.n)})`);
      let acc = 0;
      row.parts.forEach(p => {
        const x0 = x(acc); acc += p.pct;
        svg.append('rect').attr('class', 'odp-band').attr('x', x0).attr('y', y)
          .attr('height', 20).attr('width', Math.max(0, x(acc) - x0 - 1))
          .attr('fill', color[p.k])
          .on('mousemove', ev => tip.show(
            `<b>${row.portion}</b> · ${row.block}<br>${label[p.k]}: ` +
            `${p.pct.toFixed(2)}%`, ev))
          .on('mouseleave', tip.hide);
      });
    });
  }

  /* ---- most-reused patterns, top 10 per portion -------------------------- */
  async function topPatterns(el) {
    const data = await load(el);
    if (!data.length) return;
    const portions = [...new Set(data.map(d => d.portion))];
    const byPortion = new Map(portions.map(p =>
      [p, data.filter(d => d.portion === p).sort((a, b) => a.rank - b.rank)]));
    const rowH = 20, top = 34, labelW = 118;
    const maxRows = d3.max(portions, p => byPortion.get(p).length);
    const W = el.clientWidth || 900;
    // the columns side by side while each has 60 px for its longest bar; else fewer across and
    // the rest below them (on a phone, one column above the next)
    let across = portions.length;
    while (across > 1 && W / across - labelW - 50 < 60) across -= 1;
    const colW = W / across, blockH = top + maxRows * rowH + 10;
    const H = Math.ceil(portions.length / across) * blockH;
    const svg = d3.select(el).append('svg').attr('viewBox', `0 0 ${W} ${H}`);

    portions.forEach((p, pi) => {
      const rows = byPortion.get(p);
      const x0 = (pi % across) * colW + 6, y0 = Math.floor(pi / across) * blockH;
      const max = d3.max(rows, d => d.n) || 1;
      const x = d3.scaleLinear().domain([0, max]).range([0, colW - labelW - 50]);
      svg.append('text').attr('x', x0).attr('y', y0 + 16).attr('font-size', 12)
        .attr('font-weight', 700).attr('fill', sourceColor(p)).text(p);
      rows.forEach((d, i) => {
        const y = y0 + top + i * rowH;
        svg.append('text').attr('x', x0).attr('y', y + rowH - 7).attr('font-size', 10.5)
          .attr('fill', 'currentColor')
          .text(d.pattern.length > 15 ? d.pattern.slice(0, 14) + '…' : d.pattern);
        svg.append('rect').attr('class', 'odp-band')
          .attr('x', x0 + labelW).attr('y', y + 2).attr('height', rowH - 7).attr('rx', 2)
          .attr('width', Math.max(1, x(d.n)))
          .attr('fill', sourceColor(p))
          .on('mousemove', ev => tip.show(
            `<b>${d.pattern}</b><br>reused by ${fmt(d.n)} ${p} ontolog${d.n === 1 ? 'y' : 'ies'}`,
            ev))
          .on('mouseleave', tip.hide);
        svg.append('text').attr('x', x0 + labelW + x(d.n) + 5).attr('y', y + rowH - 7)
          .attr('font-size', 9.5).attr('opacity', .65).text(fmt(d.n));
      });
    });
  }

  /* ---- view sizes at a glance -------------------------------------------- */
  async function views(el) {
    const data = await load(el);
    if (!data.length) return;
    const metrics = [
      { key: 'ontologies', label: 'Ontologies' },
      { key: 'pairs', label: 'Pairs' },
      { key: 'patterns', label: 'Patterns' },
      { key: 'complete', label: 'Complete pairs' },
    ];
    const left = 132, colGap = 16, rowH = 24, top = 24;
    const W = el.clientWidth || 800;
    // as many columns side by side as leave each room for its header; the rest in bands of
    // rows below (on a phone, two columns or one)
    const room = d3.max(metrics, m => textW(m.label, 10.5)) + 4;
    let across = metrics.length;
    while (across > 1 && (W - left - colGap * (across - 1)) / across < room) across -= 1;
    const colW = (W - left - colGap * (across - 1)) / across, bandH = top + data.length * rowH;
    const bands = Math.ceil(metrics.length / across);
    // the OBO views' median entities, from the payload (both, if the two views differ)
    const obo = [...new Set(data.filter(d => sourceKey(d.view) === 'OBO').map(d => d.median_entities)
      .filter(v => v != null))].sort((a, b) => a - b);
    const note = obo.length
      ? `Median entities/ontology omitted here — the OBO views’ ${obo.map(fmt).join('–')} ` +
        'would flatten every other bar; see the table above.'
      : 'Median entities/ontology omitted here; see the table above.';
    // the note under the bars in one line; too long for that, in lines across the chart
    const nx = textW(note, 9.5) <= W - left ? left : 0, lines = wrapWords(note, W - nx, 9.5);
    const H = bands * bandH + 24 + 12 * (lines.length - 1);
    const svg = d3.select(el).append('svg').attr('viewBox', `0 0 ${W} ${H}`);

    d3.range(bands).forEach(b => data.forEach((d, i) => {
      svg.append('text').attr('x', 0).attr('y', b * bandH + top + i * rowH + rowH / 2)
        .attr('dy', '.32em').attr('font-size', 11).text(d.view);
    }));
    metrics.forEach((m, mi) => {
      const x0 = left + (mi % across) * (colW + colGap), y0 = Math.floor(mi / across) * bandH;
      const max = d3.max(data, d => d[m.key]) || 1;
      const x = d3.scaleLinear().domain([0, max]).range([2, Math.max(2, colW - 4)]);
      svg.append('text').attr('x', x0).attr('y', y0 + 14).attr('font-size', 10.5)
        .attr('font-weight', 600).attr('opacity', .7).text(m.label);
      data.forEach((d, i) => {
        const y = y0 + top + i * rowH + 4;
        svg.append('rect').attr('class', 'odp-band')
          .attr('x', x0).attr('y', y).attr('height', rowH - 10).attr('rx', 2)
          .attr('width', Math.max(1, x(d[m.key])))
          .attr('fill', sourceColor(d.view))
          .on('mousemove', ev => tip.show(
            `<b>${d.view}</b><br>${m.label}: ${fmt(d[m.key])}`, ev))
          .on('mouseleave', tip.hide);
      });
    });
    lines.forEach((t, i) => {
      svg.append('text').attr('x', nx).attr('y', H - 6 - 12 * (lines.length - 1 - i))
        .attr('font-size', 9.5).attr('opacity', .55).text(t);
    });
  }

  /* ---- ontology <-> pattern reuse graph -------------------------------- */
  /* Bipartite: 58 pattern discs, ~676 ontology dots, ~1,000 reuse edges (v2.1.0).
     Three things make it readable at that size:
       - edges coloured by coverage band, so "how much of the pattern is
         present" is the figure's primary signal rather than a tooltip detail;
       - a bounded-repulsion force layout (see FORCES below) instead of a
         global one, which is what stops the hairball collapsing onto the frame;
       - click-to-focus with a stats panel, so the dense view is an overview and
         the detail is one click away.                                        */
  async function reuseGraph(el) {
    const g = await load(el);
    if (!g.nodes || !g.nodes.length) return;

    const BANDS = g.bands || [];
    const bandColor = b => (BANDS[b] && BANDS[b].color) || css('--odp-line');
    const bandLabel = b => (BANDS[b] && BANDS[b].label) || '';

    const patterns = g.nodes.filter(d => d.kind === 'pattern');
    const box = el.clientWidth || 900;
    // The detail panel sits beside the graph, so the drawing width is what is
    // left after it. Measuring the whole container instead would set a viewBox
    // wider than the box the SVG actually gets, and the layout radii would be
    // computed for a canvas that never exists. Below ~640px the flex wrapper
    // stacks the panel underneath and the graph gets the full width back.
    const stacked = box < 640;
    const panelW = stacked ? box : Math.min(250, Math.max(190, box * 0.26));
    const W = Math.max(340, stacked ? box : box - panelW - 12);

    // Lay the coverage legend out before sizing the SVG, wrapping it to as many
    // lines as W needs, so it can never run past the frame's right edge.
    const lineH = 15;
    let lx = 0, ly = 0;
    const legendItems = BANDS.map(b => {
      const w = 21 + b.label.length * 5.3;
      if (lx > 0 && lx + w > W) { lx = 0; ly += lineH; }
      const it = { b, x: lx, y: ly };
      lx += w + 20;
      return it;
    });
    const legendH = ly + lineH + 12;
    const plotH = 520, H = plotH + legendH;

    const wrap = d3.select(el).append('div')
      .style('position', 'relative').style('display', 'flex')
      .style('gap', '.6rem').style('align-items', 'flex-start')
      .style('flex-wrap', 'wrap');
    const svgBox = wrap.append('div').style('flex', '1 1 340px')
      .style('min-width', '0');
    const svg = svgBox.append('svg').attr('viewBox', `0 0 ${W} ${H}`)
      .attr('role', 'img')
      .attr('aria-label', 'Ontology-to-pattern reuse graph, edges coloured by '
        + 'how much of each pattern is reused');

    const lg = svg.append('g').attr('transform', 'translate(0,11)');
    legendItems.forEach(it => {
      const gg = lg.append('g').attr('transform', `translate(${it.x},${it.y})`);
      gg.append('line').attr('x1', 0).attr('x2', 16).attr('y1', 0).attr('y2', 0)
        .attr('stroke', it.b.color)
        .attr('stroke-width', it.b.band === 4 ? 2.4 : 1.6);
      gg.append('text').attr('x', 21).attr('dy', '.32em').attr('font-size', 9.5)
        .attr('opacity', .8).text(it.b.label);
    });

    const frame = svg.append('g').attr('transform', `translate(0,${legendH})`);
    frame.append('rect').attr('x', .5).attr('y', .5)
      .attr('width', W - 1).attr('height', plotH - 1).attr('rx', 10)
      .attr('fill', 'none').attr('stroke', css('--odp-line'));
    // Clip so a dragged node cannot be painted outside the frame. The layout
    // keeps nodes inside on its own; this only bounds the drag interaction,
    // which is user-driven and has no force acting against it.
    const clipId = 'odp-rg-clip-' + Math.abs(W | 0) + '-' + patterns.length;
    frame.append('clipPath').attr('id', clipId).append('rect')
      .attr('x', 0).attr('y', 0).attr('width', W).attr('height', plotH).attr('rx', 10);
    const root = frame.append('g').attr('clip-path', `url(#${clipId})`)
      .append('g');
    frame.append('rect').attr('width', W).attr('height', plotH)
      .attr('fill', 'transparent').style('cursor', 'default')
      .on('click', () => focus(null))
      .lower();

    svg.call(d3.zoom().scaleExtent([.5, 8])
      .filter(ev => !ev.target.closest('.odp-node'))
      .on('zoom', ev => root.attr('transform', ev.transform)));

    const rr = d3.scaleSqrt()
      .domain([1, d3.max(patterns, d => d.v) || 1]).range([4, 26]);
    const radiusOf = d => d.kind === 'pattern' ? rr(d.v) : 3.2;

    /* ---- adjacency, on the raw ids -------------------------------------
       Built before d3.forceLink rewrites link.source/target into node object
       references, so these stay plain strings.                            */
    const neighbors = new Map();
    const covByPattern = new Map();
    g.links.forEach(l => {
      const s = typeof l.source === 'object' ? l.source.id : l.source;
      const t = typeof l.target === 'object' ? l.target.id : l.target;
      if (!neighbors.has(s)) neighbors.set(s, new Set());
      if (!neighbors.has(t)) neighbors.set(t, new Set());
      neighbors.get(s).add(t); neighbors.get(t).add(s);
      if (!covByPattern.has(t)) covByPattern.set(t, []);
      covByPattern.get(t).push(l);
    });

    /* ---- FORCES ---------------------------------------------------------
       The previous version used a global forceManyBody at strength -52 with
       no distanceMax. On 561 nodes that is ~157k repelling pairs, all acting
       at unbounded range, so the graph inflated until every node sat against
       the frame and the clamp pinned it there -- the "everything gathered on
       the boundary" symptom. Bounding repulsion with distanceMax makes it a
       local force: nodes push their neighbours apart without the whole graph
       expanding. The radial force then does the global arranging, which is
       what a bipartite graph wants: patterns pulled toward the centre by
       their degree, ontologies pushed to a ring outside them.             */
    const cx = W / 2, cy = plotH / 2;
    const maxV = d3.max(patterns, d => d.v) || 1;
    const ringR = Math.min(W, plotH) * 0.46;
    const targetR = d => d.kind === 'ontology'
      ? ringR
      // A pattern's radius falls with how many ontologies reuse it, so DUL and
      // situation land near the middle and singletons sit out by the ring.
      : ringR * (0.62 - 0.52 * Math.sqrt(d.v / maxV));

    const sim = d3.forceSimulation(g.nodes)
      .force('link', d3.forceLink(g.links).id(d => d.id)
        .distance(d => d.target.kind === 'pattern' ? 26 + rr(d.target.v) : 30)
        .strength(0.22))
      .force('charge', d3.forceManyBody().strength(-26).distanceMax(110))
      .force('r', d3.forceRadial(targetR, cx, cy)
        .strength(d => d.kind === 'pattern' ? 0.34 : 0.12))
      .force('collide', d3.forceCollide(d => radiusOf(d) + 2.2).iterations(2))
      .velocityDecay(0.36)
      .alpha(1).alphaDecay(0.0135);

    const link = root.append('g').attr('fill', 'none')
      .selectAll('line').data(g.links).join('line')
      .attr('stroke', d => bandColor(d.band))
      .attr('stroke-width', d => d.band === 4 ? 1.9 : 1.1)
      .attr('stroke-opacity', d => d.band === 4 ? .85 : .5);

    const node = root.append('g').selectAll('circle').data(g.nodes).join('circle')
      .attr('class', 'odp-node')
      .attr('r', radiusOf)
      .attr('fill', d => d.kind === 'pattern' ? css('--odp-violet')
        : d.portion === 'GitHub' ? css('--odp-coral') : css('--odp-amber'))
      .attr('fill-opacity', d => d.kind === 'pattern' ? .95 : .62)
      .attr('stroke', d => d.kind === 'pattern' ? css('--odp-panel') : 'none')
      .attr('stroke-width', 1.3)
      .style('cursor', d => d.kind === 'pattern' ? 'pointer' : 'grab')
      .on('mousemove', (ev, d) => tip.show(hover(d), ev))
      .on('mouseleave', tip.hide)
      .on('click', (ev, d) => {
        ev.stopPropagation();
        focus(d.kind === 'pattern' ? d.label : null);
        // the viewer below draws what was clicked (viewer.js); an ontology dot
        // scrolls down to it, a pattern disc leaves the page where it is
        document.dispatchEvent(new CustomEvent('odp:select', { detail: d.kind === 'pattern'
          ? { kind: 'pattern', key: d.label, scroll: false }
          : { kind: 'ontology', key: `${d.dataset}/${d.id.slice(2)}`, scroll: true } }));
      })
      .call(d3.drag()
        .on('start', (ev, d) => {
          if (!ev.active) sim.alphaTarget(.12).restart();
          d.fx = d.x; d.fy = d.y;
        })
        .on('drag', (ev, d) => { d.fx = ev.x; d.fy = ev.y; })
        .on('end', (ev, d) => {
          if (!ev.active) sim.alphaTarget(0);
          d.fx = null; d.fy = null;
        }));

    function hover(d) {
      if (d.kind !== 'pattern') {
        return `<b>${d.label}</b><br>${d.portion} ontology`;
      }
      const parts = [];
      if (d.n_classes != null) parts.push(`${d.n_classes} C`);
      if (d.n_object_properties != null) parts.push(`${d.n_object_properties} OP`);
      if (d.n_datatype_properties != null) parts.push(`${d.n_datatype_properties} DP`);
      return `<b>${d.label}</b><br>reused by ${fmt(d.v)} ontolog`
        + (d.v === 1 ? 'y' : 'ies')
        + (parts.length ? `<br>${parts.join(' · ')}` : '')
        + '<br><i>click for detail</i>';
    }

    /* ---- labels: only the patterns big enough to name ------------------- */
    const named = patterns.filter(d => d.v >= 8);
    const label = root.append('g').selectAll('g').data(named)
      .join('g').attr('pointer-events', 'none');
    label.append('rect').attr('fill', css('--odp-panel')).attr('opacity', .82)
      .attr('rx', 3);
    label.append('text').attr('font-size', 10).attr('font-weight', 600)
      .attr('text-anchor', 'middle').attr('fill', 'currentColor')
      .text(d => d.label)
      .each(function (d) {
        const b = this.getBBox();
        d.half = b.width / 2 + 3; d.up = 1 - b.y;     // the plate's half width, its height above the baseline
        d3.select(this.previousSibling)
          .attr('x', b.x - 3).attr('y', b.y - 1)
          .attr('width', b.width + 6).attr('height', b.height + 2);
      });

    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    sim.on('tick', () => {
      g.nodes.forEach(d => {
        const r = radiusOf(d) + 3;
        d.x = clamp(d.x, r, W - r);
        d.y = clamp(d.y, r, plotH - r);
      });
      link.attr('x1', d => d.source.x).attr('y1', d => d.source.y)
        .attr('x2', d => d.target.x).attr('y2', d => d.target.y);
      node.attr('cx', d => d.x).attr('cy', d => d.y);
      // over its disc, but inside the frame: a name near an edge moves in
      label.attr('transform', d => `translate(${clamp(d.x, d.half || 0, W - (d.half || 0))},`
        + `${Math.max(d.up || 0, d.y - rr(d.v) - 9)})`);
    });
    setTimeout(() => sim.stop(), 12000);   // settle, then stop burning CPU

    /* ---- detail panel --------------------------------------------------- */
    const panel = wrap.append('div')
      .style('flex', `0 1 ${panelW}px`).style('min-width', '180px')
      .style('font-size', '.8rem').style('line-height', '1.45');

    function bar(rows, total) {
      // Coverage mix for one pattern, as a single stacked rule.
      const segs = rows.map(r =>
        `<span style="display:inline-block;width:${(100 * r.n / total).toFixed(2)}%;`
        + `height:8px;background:${bandColor(r.band)}" title="${bandLabel(r.band)}: `
        + `${r.n}"></span>`).join('');
      return `<div style="display:flex;border-radius:4px;overflow:hidden;`
        + `margin:.3rem 0 .45rem">${segs}</div>`;
    }

    function idle() {
      const complete = g.links.filter(l => l.band === 4).length;
      panel.html(
        `<div style="opacity:.75"><b>${fmt(patterns.length)} patterns</b> · `
        + `<b>${fmt(g.nodes.length - patterns.length)} ontologies</b> · `
        + `<b>${fmt(g.links.length)} reuse pairs</b>, of which `
        + `<b>${fmt(complete)}</b> are complete.<br><br>`
        + `Dots are ontologies: <span style="color:${css('--odp-coral')}">●</span> `
        + `GitHub, <span style="color:${css('--odp-amber')}">●</span> Paper &amp; `
        + `Repository. Discs are patterns, sized by how many ontologies reuse `
        + `them and pulled toward the centre as that count rises.<br><br>`
        + `<i>Click a pattern disc, or a chip below, for its detail.</i></div>`);
    }

    function detail(d) {
      const links = covByPattern.get(d.id) || [];
      const byBand = d3.rollups(links, v => v.length, l => l.band)
        .map(([band, n]) => ({ band, n })).sort((a, b) => a.band - b.band);
      const covs = links.map(l => l.coverage);
      const med = covs.length ? d3.median(covs) : null;
      const decl = [];
      if (d.n_classes != null) decl.push(['classes', d.n_classes]);
      if (d.n_object_properties != null) decl.push(['object properties', d.n_object_properties]);
      if (d.n_datatype_properties != null) decl.push(['data properties', d.n_datatype_properties]);
      if (d.n_individuals) decl.push(['named individuals', d.n_individuals]);

      // n_entities is the release's WIDE entity set and is what coverage is
      // measured against; C+OP+DP is the declared subset. Showing both, and
      // the gap between them, is more honest than showing one and implying it
      // is the whole story.
      const wide = d.n_entities != null ? d.n_entities : null;
      const declSum = decl.reduce((a, r) => a + r[1], 0);
      const rangeNote = (d.gt_min != null && d.gt_max != null && d.gt_min !== d.gt_max)
        ? `<div style="opacity:.6;font-size:.72rem;margin-top:.2rem">`
        + `Local copies disagree: ${d.gt_min}&ndash;${d.gt_max} entities across `
        + `the ${fmt(links.length)} pairs. Coverage uses each ontology's own copy.</div>`
        : '';

      panel.html(
        `<div style="font-weight:700;font-size:.92rem;word-break:break-word">`
        + `${d.label}</div>`
        + `<div style="opacity:.7;margin:.15rem 0 .5rem">reused by `
        + `<b>${fmt(d.v)}</b> ontolog${d.v === 1 ? 'y' : 'ies'}`
        + (d.github != null && d.noOBO != null
          ? ` — ${fmt(d.github)} GitHub, ${fmt(d.noOBO)} Paper &amp; Repository` : '')
        + `</div>`
        + (byBand.length
          ? `<div style="font-size:.72rem;opacity:.7">coverage mix</div>`
          + bar(byBand, links.length)
          + byBand.map(r => `<div style="display:flex;gap:.4rem;align-items:center">`
            + `<span style="width:9px;height:9px;border-radius:2px;background:`
            + `${bandColor(r.band)};display:inline-block"></span>`
            + `<span style="opacity:.8">${bandLabel(r.band)}</span>`
            + `<b style="margin-left:auto">${r.n}</b></div>`).join('')
          : '')
        + (med != null
          ? `<div style="margin-top:.45rem;opacity:.8">median coverage `
          + `<b>${med.toFixed(1)}%</b></div>` : '')
        + (decl.length
          ? `<div style="margin-top:.6rem;font-size:.72rem;opacity:.7">declares</div>`
          + decl.map(([k, v]) => `<div style="display:flex"><span style="opacity:.8">`
            + `${k}</span><b style="margin-left:auto">${fmt(v)}</b></div>`).join('')
          : '')
        + (wide != null
          ? `<div style="display:flex;margin-top:.3rem"><span style="opacity:.8">`
          + `entities (coverage denominator)</span>`
          + `<b style="margin-left:auto">${fmt(wide)}</b></div>`
          + (wide > declSum
            ? `<div style="opacity:.6;font-size:.72rem;margin-top:.2rem">`
            + `${fmt(wide - declSum)} of those are referenced but never declared `
            + `— restriction fillers, domains and ranges.</div>`
            : '')
          : '')
        + (d.n_triples != null
          ? `<div style="display:flex;margin-top:.3rem"><span style="opacity:.8">`
          + `triples (annotations stripped)</span>`
          + `<b style="margin-left:auto">${fmt(d.n_triples)}</b></div>` : '')
        + rangeNote);
    }

    let current = null;
    function focus(patternName) {
      current = patternName || null;
      const target = current ? `p:${current}` : null;
      const active = target ? (neighbors.get(target) || new Set()) : null;
      node.attr('opacity', d => !target || d.id === target || active.has(d.id) ? 1 : .08);
      link.attr('stroke-opacity', d => {
        if (!target) return d.band === 4 ? .85 : .5;
        return (d.source.id === target || d.target.id === target)
          ? .95 : .03;
      });
      label.attr('opacity', d => !target ? 1 : (d.id === target ? 1 : .08));
      d3.selectAll('.odp-chip').each(function () {
        this.setAttribute('aria-pressed',
          this.dataset.pattern === current ? 'true' : 'false');
      });
      const n = target && g.nodes.find(x => x.id === target);
      if (n) detail(n); else idle();
    }

    idle();
    el.__focus = focus;
  }

  /* ---- forest plot: paired improvements with CIs ------------------------ */
  async function forest(el) {
    const data = await load(el);
    if (!data.length) return;
    const W = el.clientWidth || 800, rowH = 52, H = data.length * rowH + 46;
    const width = Math.max(W, LABELLED_MIN);
    const svg = scrollSvg(d3.select(el).append('div'), W, width, H);
    const lo = Math.min(0, d3.min(data, d => d.lo)), hi = d3.max(data, d => d.hi);
    const x = d3.scaleLinear().domain([lo, hi]).nice().range([300, width - 30]);

    svg.append('line').attr('x1', x(0)).attr('x2', x(0)).attr('y1', 12)
      .attr('y2', H - 34).attr('stroke', css('--odp-line')).attr('stroke-dasharray', '3 3');
    // the plot runs from 300 to width - 30: on a phone, 200 px and four ticks
    svg.append('g').attr('class', 'odp-axis')
      .attr('transform', `translate(0,${H - 30})`)
      .call(d3.axisBottom(x).ticks(ticksFor(width - 330, 6)).tickFormat(d3.format('+.2f')));

    // A comparison is a finding only when the interval over groups and the
    // Holm-adjusted sign test agree; colour by that verdict, not by the
    // interval alone.
    const word = { 'a>b': 'A beats B', 'a<b': 'A loses to B' };
    data.forEach((d, i) => {
      const y = i * rowH + 30;
      const shown = d.verdict === 'a>b' || d.verdict === 'a<b';
      const c = d.verdict === 'a>b' ? css('--odp-mint')
        : d.verdict === 'a<b' ? css('--odp-coral') : css('--odp-line');
      svg.append('text').attr('x', 0).attr('y', y + 4).attr('font-size', 11)
        .text(d.label.length > 46 ? d.label.slice(0, 44) + '…' : d.label);
      svg.append('line').attr('x1', x(d.lo)).attr('x2', x(d.hi))
        .attr('y1', y).attr('y2', y).attr('stroke', c).attr('stroke-width', 5)
        .attr('stroke-linecap', 'round').attr('opacity', .55);
      svg.append('circle').attr('cx', x(d.delta)).attr('cy', y).attr('r', 6)
        .attr('fill', shown ? c : css('--odp-violet')).attr('fill-opacity', shown ? 1 : .55)
        .on('mousemove', ev => tip.show(
          `<b>Δ MAP ${d.delta >= 0 ? '+' : ''}${d.delta.toFixed(3)}</b><br>` +
          `95% CI over groups [${d.lo.toFixed(3)}, ${d.hi.toFixed(3)}]<br>` +
          `groups won/lost/tied ${d.wlt} · Holm p ${d.p.toPrecision(3)}<br>` +
          (shown ? word[d.verdict] : 'not shown to differ'), ev))
        .on('mouseleave', tip.hide);
    });
  }

  /* ---- UC1: silhouette vs oracle vs best random partition (ARI) --------- */
  async function oracleGap(el) {
    const data = await load(el);
    if (!data.length) return;
    const W = el.clientWidth || 800, rowH = 34, width = Math.max(W, LABELLED_MIN);
    const svg = scrollSvg(d3.select(el).append('div'), W, width, 0);     // its height follows the legend
    const pts = [['unsup', 'silhouette (no ground truth)', css('--odp-mint')],
                 ['null', 'best of as many random partitions', css('--odp-violet')],
                 ['oracle', 'oracle (ground truth)', css('--odp-coral')]];
    // the legend over the plot if it fits there in one row, else from the left edge, in rows
    // (as in forms)
    const top = 28 + 14 * (legend(svg, pts.map(([, t, c]) => [t, c]), 300, 10, width - 6,
      { step: 190, home: 0, dot: true }) - 1);
    const H = data.length * rowH + top + 34;
    svg.attr('viewBox', `0 0 ${width} ${H}`);
    const vals = data.flatMap(d => [d.unsup, d.oracle, d.null]);
    const x = d3.scaleLinear().domain([Math.min(0, d3.min(vals)), d3.max(vals) * 1.1])
      .nice().range([300, width - 30]);
    // the plot runs from 300 to width - 30, as in forest
    svg.append('g').attr('class', 'odp-axis')
      .attr('transform', `translate(0,${H - 28})`).call(d3.axisBottom(x).ticks(ticksFor(width - 330, 6)));
    svg.append('line').attr('x1', x(0)).attr('x2', x(0)).attr('y1', top - 8)
      .attr('y2', H - 28).attr('stroke', css('--odp-line')).attr('stroke-dasharray', '3 3');
    data.forEach((d, i) => {
      const y = top + i * rowH + 10;
      svg.append('text').attr('y', y + 4).attr('font-size', 11)
        .text(`${d.portion} · ${d.label}`);
      const lo = d3.min([d.unsup, d.oracle, d.null]), hi = d3.max([d.unsup, d.oracle, d.null]);
      svg.append('line').attr('x1', x(lo)).attr('x2', x(hi)).attr('y1', y).attr('y2', y)
        .attr('stroke', css('--odp-amber')).attr('stroke-width', 3).attr('opacity', .45);
      pts.forEach(([k, t, c]) => {
        svg.append('circle').attr('cx', x(d[k])).attr('cy', y).attr('r', 5.5)
          .attr('fill', c)
          .on('mousemove', ev => tip.show(
            `<b>${t}</b><br>ARI ${d[k].toFixed(3)}` +
            (k === 'oracle' ? `<br>oracle − best random: 95% CI ` +
              `[${d.omn_lo.toFixed(3)}, ${d.omn_hi.toFixed(3)}]` : ''), ev))
          .on('mouseleave', tip.hide);
      });
    });
  }

  /* ---- version history: the dataset over time -------------------------- */
  /* One point per version on a time axis. A version before the quality gate
     has no comparable counts, so it is a marker on the axis, not a point. */
  async function history(el) {
    const data = await load(el);
    if (!data.length) return;
    const W = el.clientWidth || 800, m = { t: 26, r: 24, b: 52, l: 54 };
    const dates = data.map(d => new Date(d.date));
    const [lo, hi] = d3.extent(dates);
    const pad = Math.max(20 * 864e5, (hi - lo) * 0.06);
    const x = d3.scaleTime().domain([new Date(+lo - pad), new Date(+hi + pad)])
      .range([m.l, W - m.r]);
    // Each version's name under the axis, in the first of three rows where it meets no name
    // placed before it (textW, and 6 px between two names). The newest is placed first, so it is
    // always named. A name that fits no row is left out: its point's tooltip and the list under
    // the chart name it. Each extra row makes the chart 14 px taller; the plot keeps its height.
    const rows = [];
    const names = data.slice().sort((a, b) => new Date(b.date) - new Date(a.date)).flatMap(d => {
      const text = 'v' + d.version + (d.comparable ? '' : ' · pre-gate');
      const half = textW(text, 11) / 2 + 3;
      const cx = Math.max(half, Math.min(W - half, x(new Date(d.date))));
      const row = [0, 1, 2].find(r => (rows[r] || []).every(([a, b]) => cx + half <= a || cx - half >= b));
      if (row === undefined) return [];
      (rows[row] = rows[row] || []).push([cx - half, cx + half]);
      return [{ text, cx, row }];
    });
    const extra = 14 * (rows.length - 1), H = 300 + extra;
    m.b += extra;
    const svg = d3.select(el).append('svg').attr('viewBox', `0 0 ${W} ${H}`)
      .attr('role', 'img').attr('aria-label', 'Corpus size by version');
    const counted = data.filter(d => d.comparable);
    const max = d3.max(counted, d => Math.max(d.discovered, d.kept, d.pairs)) || 1;
    const y = d3.scaleLinear().domain([0, max * 1.12]).nice().range([H - m.b, m.t]);
    const series = [
      { key: 'discovered', label: 'Corpus', color: css('--odp-violet') },
      { key: 'pairs', label: 'Pairs', color: css('--odp-mint') },
      { key: 'kept', label: 'Pass the gate', color: css('--odp-coral') },
    ];

    svg.append('g').attr('class', 'odp-axis')
      .attr('transform', `translate(0,${H - m.b})`)
      .call(d3.axisBottom(x).ticks(Math.min(8, Math.max(2, W / 120))));
    svg.append('g').attr('class', 'odp-axis')
      .attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5));

    data.forEach(d => {
      const cx = x(new Date(d.date));
      svg.append('line').attr('x1', cx).attr('x2', cx).attr('y1', m.t)
        .attr('y2', H - m.b).attr('stroke', css('--odp-line'))
        .attr('stroke-dasharray', d.comparable ? null : '3 4');
    });
    names.forEach(n => {
      svg.append('text').attr('x', n.cx).attr('y', H - m.b + 32 + 14 * n.row)
        .attr('text-anchor', 'middle').attr('font-size', 11).attr('font-weight', 600).text(n.text);
    });

    const line = k => d3.line().x(d => x(new Date(d.date))).y(d => y(d[k]));
    series.forEach(s => {
      if (counted.length > 1) {
        svg.append('path').datum(counted).attr('fill', 'none').attr('stroke', s.color)
          .attr('stroke-width', 2.5).attr('stroke-linecap', 'round').attr('d', line(s.key));
      }
      svg.selectAll(null).data(counted).join('circle')
        .attr('cx', d => x(new Date(d.date))).attr('cy', d => y(d[s.key])).attr('r', 5)
        .attr('fill', s.color)
        .on('mousemove', (ev, d) => tip.show(
          `<b>v${d.version}</b> · ${d.date}<br>${s.label}: ${fmt(d[s.key])}` +
          (d.added ? `<br>this version added ${fmt(d.added.kept)} gate-passing ` +
                     `ontologies, ${fmt(d.added.pairs)} pairs` : ''), ev))
        .on('mouseleave', tip.hide);
      const last = counted[counted.length - 1];
      if (last) {
        svg.append('text').attr('x', x(new Date(last.date)) - 9).attr('y', y(last[s.key]) - 9)
          .attr('text-anchor', 'end').attr('font-size', 11).attr('font-weight', 600)
          .attr('fill', s.color).text(`${s.label} ${fmt(last[s.key])}`);
      }
    });
  }

  /* ---- what each version added ----------------------------------------- */
  async function additions(el) {
    const data = await load(el);
    if (!data.length) return;
    const W = el.clientWidth || 800, m = { t: 30, r: 16, b: 40, l: 54 };
    const svg = d3.select(el).append('svg')
      .attr('role', 'img').attr('aria-label', 'Ontologies added by each version');
    // the legend over the plot; on a narrow screen from the left edge, in rows: each extra row
    // moves the plot down and makes the chart as much taller
    const keys = [['Pass the gate', css('--odp-coral'), .9],
                  ['Excluded, kept with its reason', css('--odp-violet'), .45]];
    const extra = 14 * (legend(svg, keys, m.l, 12, W - m.r, { step: 150, home: 0 }) - 1);
    const H = 250 + extra;
    m.t += extra;
    svg.attr('viewBox', `0 0 ${W} ${H}`);
    const x = d3.scaleBand().domain(data.map(d => 'v' + d.version))
      .range([m.l, W - m.r]).padding(0.35);
    const max = d3.max(data, d => d.added ? d.added.ontologies : 0) || 1;
    const y = d3.scaleLinear().domain([0, max * 1.15]).nice().range([H - m.b, m.t]);
    svg.append('g').attr('class', 'odp-axis')
      .attr('transform', `translate(0,${H - m.b})`).call(d3.axisBottom(x));
    svg.append('g').attr('class', 'odp-axis')
      .attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5));

    data.forEach(d => {
      const bx = x('v' + d.version), bw = x.bandwidth();
      if (!d.added) {
        svg.append('text').attr('x', bx + bw / 2).attr('y', H - m.b - 10)
          .attr('text-anchor', 'middle').attr('font-size', 10.5).attr('opacity', .6)
          .text(d.comparable ? 'baseline' : 'first deposit');
        return;
      }
      const parts = [
        { n: d.added.kept, label: 'pass the gate', color: css('--odp-coral'), op: .9 },
        { n: d.added.excluded, label: 'excluded by the gate', color: css('--odp-violet'), op: .45 },
      ];
      let acc = 0;
      parts.forEach(p => {
        svg.append('rect').attr('class', 'odp-band')
          .attr('x', bx).attr('width', bw).attr('rx', 2)
          .attr('y', y(acc + p.n)).attr('height', Math.max(0, y(acc) - y(acc + p.n)))
          .attr('fill', p.color).attr('fill-opacity', p.op)
          .on('mousemove', ev => tip.show(
            `<b>v${d.version}</b><br>${fmt(p.n)} added ontologies ${p.label}`, ev))
          .on('mouseleave', tip.hide);
        acc += p.n;
      });
      // over its bar, but inside the chart: a label wider than the bar can pass the last one's edge
      const t = `+${fmt(d.added.kept)} · +${fmt(d.added.pairs)} pairs`, half = textW(t, 11) / 2;
      svg.append('text').attr('class', 'odp-value')
        .attr('x', Math.max(half, Math.min(W - half, bx + bw / 2)))
        .attr('y', y(acc) - 8).attr('text-anchor', 'middle').attr('font-size', 11).text(t);
    });
  }

  /* ==========================================================================
     Statistics and Timeline pages. Payloads: data/stats.json and
     data/timeline.json (pipeline/site_stats.py, pipeline/site_timeline.py).
     Every chart keeps the three sources apart, one panel per source, and the
     figures it draws are also in the page's "Numbers" table under it.
     ========================================================================== */
  const JSON_CACHE = new Map();
  async function loadKey(el) {
    const url = new URL(el.dataset.src, SITE_ROOT).href;
    if (!JSON_CACHE.has(url)) {
      JSON_CACHE.set(url, fetch(url).then(r => {
        if (!r.ok) throw new Error(url + ': ' + r.status);
        return r.json();
      }));
    }
    const data = await JSON_CACHE.get(url);
    return (el.dataset.key || '').split('.').filter(Boolean)
      .reduce((o, k) => (o == null ? o : o[k]), data);
  }

  const esc = s => String(s).replace(/[&<>"]/g,
    c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const clip = (s, n) => (s.length > n ? s.slice(0, n - 1) + '…' : s);

  // bars with a rounded data end and a square baseline end
  function hbarPath(x, y, w, h, r) {
    w = Math.max(w, 1); r = Math.min(r, h / 2, w);
    return `M${x},${y}h${w - r}a${r},${r} 0 0 1 ${r},${r}v${h - 2 * r}` +
      `a${r},${r} 0 0 1 ${-r},${r}h${-(w - r)}z`;
  }
  function vbarPath(x, yBase, w, h, r) {
    h = Math.max(h, 0); r = Math.min(r, w / 2, h);
    return `M${x},${yBase}v${-(h - r)}a${r},${r} 0 0 1 ${r},${-r}h${w - 2 * r}` +
      `a${r},${r} 0 0 1 ${r},${r}v${h - r}z`;
  }

  // One panel per source, side by side; they wrap below about 700px. Every panel
  // exists before the first is drawn, so each measures its final width.
  function sourcePanels(el, sources, draw) {
    const wrap = d3.select(el).append('div').attr('class', 'odp-panels');
    const panels = sources.map(([ds, label]) => {
      const p = wrap.append('div').attr('class', 'odp-panel-src');
      p.append('div').attr('class', 'odp-panel-title')
        .html(`<span class="odp-swatch" style="background:${sourceColor(ds)}"></span>${esc(label)}`);
      return p;
    });
    panels.forEach((p, i) => draw(p, sources[i][0], sources[i][1]));
  }

  function note(p, text) { p.append('div').attr('class', 'odp-panel-note').text(text); }

  // Ranked horizontal bars: the label left, the value at the bar's end.
  function hbars(p, rows, o) {
    const label = o.label || (r => r.label), value = o.value || (r => r.n);
    const vfmt = o.valueFmt || fmt;
    const W = p.node().clientWidth || 300, rowH = 20, top = 2;
    const H = top + Math.max(1, rows.length) * rowH + 2;
    const svg = p.append('svg').attr('viewBox', `0 0 ${W} ${H}`);
    if (!rows.length) {
      svg.append('text').attr('x', 0).attr('y', 14).attr('font-size', 10.5).attr('opacity', .6)
        .text('none');
      return;
    }
    const lw = Math.round(W * (o.labelW || 0.42));
    const x = d3.scaleLinear().domain([0, d3.max(rows, value) || 1])
      .range([0, Math.max(10, W - lw - 52)]);
    rows.forEach((r, i) => {
      const y = top + i * rowH;
      // cut short to fit left of x = lw - 6, about 5.8 px a character; the tooltip has it whole
      svg.append('text').attr('x', lw - 6).attr('y', y + rowH / 2).attr('dy', '.32em')
        .attr('text-anchor', 'end').attr('font-size', 10.5)
        .text(clip(String(label(r)), Math.max(8, Math.floor((lw - 6) / 5.8))));
      svg.append('path').attr('class', 'odp-band')
        .attr('d', hbarPath(lw, y + 3, x(value(r)), rowH - 6, 3)).attr('fill', o.color)
        .on('mousemove', ev => tip.show(o.tipHtml(r), ev)).on('mouseleave', tip.hide);
      svg.append('text').attr('class', 'odp-value').attr('x', lw + Math.max(x(value(r)), 1) + 5)
        .attr('y', y + rowH / 2).attr('dy', '.32em').attr('font-size', 10.5).text(vfmt(value(r)));
    });
  }

  // Vertical bars over ordered categories, with a hairline value axis.
  function vbars(p, rows, o) {
    const key = o.key || (r => r.k), value = o.value || (r => r.n);
    const W = p.node().clientWidth || 300, H = o.height || 150;
    const m = { l: 34, r: 4, t: 8, b: o.xTitle ? 34 : 22 };
    const svg = p.append('svg').attr('viewBox', `0 0 ${W} ${H}`);
    if (!rows.length) return;
    const y = d3.scaleLinear().domain([0, d3.max(rows, value) || 1]).nice().range([H - m.b, m.t]);
    svg.append('g').attr('class', 'odp-axis').attr('transform', `translate(${m.l},0)`)
      .call(d3.axisLeft(y).ticks(3).tickSize(-(W - m.l - m.r)).tickFormat(d3.format('~s')))
      .call(g => g.select('.domain').remove());
    const step = (W - m.l - m.r) / rows.length, bw = Math.max(1, step - 2);
    const every = Math.max(1, Math.ceil(26 / step));
    rows.forEach((r, i) => {
      const x0 = m.l + i * step + 1, v = value(r);
      svg.append('path').attr('class', 'odp-band')
        .attr('d', vbarPath(x0, H - m.b, bw, (H - m.b) - y(v), 3)).attr('fill', o.color)
        .on('mousemove', ev => tip.show(o.tipHtml(r), ev)).on('mouseleave', tip.hide);
      // a hit area as tall as the plot, so a bar of 1 is as easy to hover as one of 300
      svg.append('rect').attr('x', x0).attr('y', m.t).attr('width', bw)
        .attr('height', H - m.b - m.t).attr('fill', 'transparent')
        .on('mousemove', ev => tip.show(o.tipHtml(r), ev)).on('mouseleave', tip.hide);
      if (i % every === 0) {
        svg.append('text').attr('x', x0 + bw / 2).attr('y', H - m.b + 13)
          .attr('text-anchor', 'middle').attr('font-size', 10)
          .text(o.tickLabel ? o.tickLabel(r) : key(r));
      }
    });
    if (o.xTitle) {
      svg.append('text').attr('x', m.l + (W - m.l - m.r) / 2).attr('y', H - 4)
        .attr('text-anchor', 'middle').attr('font-size', 10).attr('opacity', .7).text(o.xTitle);
    }
  }

  async function licenceBars(el) {
    const d = await loadKey(el);
    sourcePanels(el, SOURCES, (p, ds, label) => hbars(p, d[ds] || [], {
      color: sourceColor(ds),
      tipHtml: r => `<b>${esc(r.label)}</b><br>${fmt(r.n)} kept ${esc(label)} files`,
    }));
  }

  // GitHub and Paper & Repository share a scale; DOS-DP has its own (the page says so).
  function sizeDomain(d, k, ds) {
    const group = ds === 'OBO' ? ['OBO'] : ['github', 'noOBO'];
    const vals = group.flatMap(s => ((d[s] || {}).files || []).map(r => Math.max(1, r[k])));
    return vals.length ? [Math.min(...vals), Math.max(...vals)] : [1, 10];
  }

  // median: the payload's (site_stats.upper_median), so chart and table agree
  function strip(p, rows, k, name, ds, domain, median) {
    const W = p.node().clientWidth || 300, H = 70;
    const svg = p.append('svg').attr('viewBox', `0 0 ${W} ${H}`);
    if (!rows.length) return;
    const v = r => Math.max(1, r[k]);
    let [lo, hi] = domain;
    if (lo === hi) { lo = lo / 2; hi = hi * 2; }
    // the axis ends on labelled powers of ten: room for half of each end's label
    const ends = d3.scaleLog().domain([lo, hi]).nice().domain().map(d3.format('~s'));
    const m = { l: Math.max(8, tickW(ends[0]) / 2 + 1), r: Math.max(12, tickW(ends[1]) / 2 + 1), t: 16, b: 20 };
    const x = d3.scaleLog().domain([lo, hi]).nice().range([m.l, W - m.r]);
    svg.append('text').attr('x', m.l).attr('y', 10).attr('font-size', 10).attr('opacity', .7)
      .text(`${name}, log scale`);
    svg.append('g').attr('class', 'odp-axis').attr('transform', `translate(0,${H - m.b})`)
      .call(d3.axisBottom(x).ticks(4, '~s'));
    const band = H - m.b - m.t - 6;
    rows.forEach((r, i) => {
      const jitter = ((i * 2654435761) % 997) / 997;      // a fixed scatter, not a random one
      svg.append('circle').attr('cx', x(v(r))).attr('cy', m.t + 3 + jitter * band).attr('r', 2.4)
        .attr('fill', sourceColor(ds)).attr('fill-opacity', .6);
    });
    const med = Math.max(1, median);
    svg.append('line').attr('x1', x(med)).attr('x2', x(med)).attr('y1', m.t)
      .attr('y2', H - m.b).attr('stroke', css('--odp-ink')).attr('stroke-width', 2);
    svg.append('text').attr('x', Math.min(x(med) + 4, W - 60)).attr('y', m.t + 2)
      .attr('font-size', 9.5).text(`median ${fmt(median)}`);
    const sorted = rows.slice().sort((a, b) => v(a) - v(b));
    const near = d3.bisector(v).center;
    svg.append('rect').attr('x', m.l).attr('y', m.t).attr('width', W - m.l - m.r)
      .attr('height', H - m.t - m.b).attr('fill', 'transparent')
      .on('mousemove', ev => {
        const r = sorted[near(sorted, x.invert(d3.pointer(ev)[0]))];
        tip.show(`<b>${esc(r.id)}</b><br>${fmt(r.entities)} entities · ${fmt(r.triples)} triples`, ev);
      })
      .on('mouseleave', tip.hide);
  }

  async function sizeStrip(el) {
    const d = await loadKey(el);
    sourcePanels(el, SOURCES, (p, ds) => {
      const s = d[ds] || { files: [], median: { entities: 0, triples: 0 } };
      strip(p, s.files, 'entities', 'entities', ds, sizeDomain(d, 'entities', ds), s.median.entities);
      strip(p, s.files, 'triples', 'triples', ds, sizeDomain(d, 'triples', ds), s.median.triples);
    });
  }

  // The x axis of a patterns-per-ontology panel, from 1 to hi patterns. Up to 48, one slot
  // per number on a linear axis: about 4 px a slot in the narrowest panel, room for a thin
  // bar and its gap. Beyond that, a log axis. Either way the gap between two bars is the
  // gap between their numbers of patterns, not their rank.
  function kScale(hi, x0, x1) {
    const ticks = [];
    if (hi <= 48) {
      const slot = (x1 - x0) / hi, every = Math.max(1, Math.ceil(26 / slot));
      for (let k = 1; k <= hi; k += every) ticks.push(k);
      return { log: false, ticks, barW: Math.max(1, Math.min(24, slot - 2)), x: k => x0 + (k - 0.5) * slot };
    }
    const top = Math.pow(10, Math.ceil(Math.log10(hi))), a = x0 + 3, b = x1 - 3;
    for (let t = 1; t <= top; t *= 10) ticks.push(t);
    return { log: true, ticks, barW: 3, x: k => a + (b - a) * Math.log10(k) / Math.log10(top) };
  }

  // Columns at their number of patterns (kScale), with a hairline count axis.
  function kBars(p, rows, o) {
    const W = p.node().clientWidth || 300, H = 150, m = { l: 34, r: 16, t: 8, b: 36 };
    const svg = p.append('svg').attr('viewBox', `0 0 ${W} ${H}`);
    if (!rows.length) return;
    const base = H - m.b;
    const y = d3.scaleLinear().domain([0, d3.max(rows, r => r.n) || 1]).nice().range([base, m.t]);
    svg.append('g').attr('class', 'odp-axis').attr('transform', `translate(${m.l},0)`)
      // whole ontologies: where every bar is 1, the ticks would include 0.5 ("500m")
      .call(d3.axisLeft(y).tickValues(y.ticks(3).filter(Number.isInteger))
        .tickSize(-(W - m.l - m.r)).tickFormat(d3.format('~s')))
      .call(g => g.select('.domain').remove());
    const s = kScale(o.hi, m.l, W - m.r);
    s.ticks.forEach(t => {
      svg.append('line').attr('x1', s.x(t)).attr('x2', s.x(t)).attr('y1', base).attr('y2', base + 4)
        .attr('stroke', css('--odp-line'));
      svg.append('text').attr('x', s.x(t)).attr('y', base + 15).attr('text-anchor', 'middle')
        .attr('font-size', 10).text(fmt(t));
    });
    const xs = rows.map(r => s.x(r.k));
    rows.forEach((r, i) => {
      const cx = xs[i], near = Math.min(...xs.filter((_, j) => j !== i).map(x => Math.abs(x - cx)));
      // On a log axis two numbers can sit closer than a bar is wide (167 and 184 patterns, 2 px
      // apart in a narrow panel): the bar then narrows to keep a gap of 1 px, down to 1 px wide.
      // (On a linear axis the slots are always wider than the bars.) The hit area is as tall as
      // the plot and up to 24 px wide, but ends halfway to the nearest bar, so hit areas never overlap.
      const w = Math.max(1, Math.min(s.barW, near - 1)), hit = Math.min(24, near);
      svg.append('path').attr('class', 'odp-band')
        .attr('d', vbarPath(cx - w / 2, base, w, base - y(r.n), 3)).attr('fill', o.color)
        .on('mousemove', ev => tip.show(o.tipHtml(r), ev)).on('mouseleave', tip.hide);
      svg.append('rect').attr('x', cx - hit / 2).attr('y', m.t).attr('width', hit)
        .attr('height', base - m.t).attr('fill', 'transparent')
        .on('mousemove', ev => tip.show(o.tipHtml(r), ev)).on('mouseleave', tip.hide);
    });
    svg.append('text').attr('x', m.l + (W - m.l - m.r) / 2).attr('y', H - 4)
      .attr('text-anchor', 'middle').attr('font-size', 10).attr('opacity', .7)
      .text(s.log ? `${o.xTitle}, log scale` : o.xTitle);
  }

  async function kHist(el) {
    const d = await loadKey(el);
    // GitHub and Paper & Repository share an axis; DOS-DP, up to hundreds of patterns, has its own
    const hi = ds => d3.max((ds === 'OBO' ? ['OBO'] : ['github', 'noOBO']).flatMap(s => d[s] || []),
      r => r.k) || 1;
    sourcePanels(el, SOURCES, (p, ds, label) => kBars(p, d[ds] || [], {
      color: sourceColor(ds), hi: hi(ds), xTitle: 'patterns per ontology',
      tipHtml: r => `<b>${fmt(r.n)}</b> ${esc(label)} ontolog${r.n === 1 ? 'y reuses' : 'ies reuse'} ` +
        `${r.k} pattern${r.k === 1 ? '' : 's'}`,
    }));
  }

  async function coverageHist(el) {
    const d = await loadKey(el);
    sourcePanels(el, SOURCES, (p, ds, label) => vbars(p, d[ds] || [], {
      color: sourceColor(ds), key: r => r.lo, xTitle: 'coverage of the pattern (%)',
      tickLabel: r => r.lo,
      tipHtml: r => `<b>${fmt(r.n)}</b> ${esc(label)} pairs reuse ${r.lo}–${r.hi} % of their pattern`,
    }));
  }

  async function coReuse(el) {
    const d = await loadKey(el);
    // the notes give their numbers as the paragraph above the chart does (countWord, countWords)
    const ontologies = n => `${countWord(n)} ontolog${n === 1 ? 'y' : 'ies'}`;
    sourcePanels(el, SOURCES, (p, ds, label) => {
      const c = d[ds] || { top_pairs: [], n_multi: 0, n_ontologies: 0, cut: null };
      const [multi, all] = countWords([c.n_multi, c.n_ontologies], true);
      note(p, `${multi} of ${all} ontolog${c.n_ontologies === 1 ? 'y' : 'ies'} ` +
        `reuse${c.n_multi === 1 ? 's' : ''} two or more patterns`);
      // the payload never cuts inside a group of ties, so all its pairs are drawn
      if (c.top_pairs.length) {
        hbars(p, c.top_pairs, {
          color: sourceColor(ds), label: r => `${r.a} + ${r.b}`, labelW: 0.56,
          tipHtml: r => `<b>${esc(r.a)} + ${esc(r.b)}</b><br>together in ${fmt(r.n)} ${esc(label)} ontologies`,
        });
      }
      if (c.cut) {
        const { n, pairs } = c.cut;
        if (c.top_pairs.length) {
          note(p, pairs === 1 ? `the next pair, found together in ${ontologies(n)}, is not shown`
            : `the next ${countWord(pairs)} pairs, found together in ${ontologies(n)} each, are not shown`);
        } else {
          note(p, pairs === 1 ? `one pair occurs together in ${ontologies(n)}, none more often`
            : `${countWord(pairs)} pairs occur together in ${ontologies(n)} each, none more often`);
        }
      }
    });
  }

  // the syntax of each kept file as the site build read it (docs/data/viewer.json)
  async function formatBars(el) {
    const d = (await loadKey(el)) || {};
    sourcePanels(el, SOURCES.filter(([ds]) => d[ds]), (p, ds, label) => hbars(p, d[ds], {
      color: sourceColor(ds),
      tipHtml: r => `<b>${esc(r.label)}</b><br>${fmt(r.n)} kept ${esc(label)} files`,
    }));
  }

  async function libraryBars(el) {
    const d = await loadKey(el);
    sourcePanels(el, SOURCES, (p, ds, label) => hbars(p, d[ds] || [], {
      color: sourceColor(ds), label: r => r.library, labelW: 0.5,
      tipHtml: r => `<b>${esc(r.library)}</b><br>${fmt(r.n)} patterns reused in ${esc(label)}`,
    }));
  }

  async function repoShare(el) {
    const d = await loadKey(el);
    const bins = [[1, 1, '1'], [2, 2, '2'], [3, 3, '3'], [4, 5, '4–5'], [6, 10, '6–10'],
                  [11, 20, '11–20'], [21, Infinity, '21+']];
    sourcePanels(el, [['github', 'GitHub']], p => {
      note(p, 'repositories by the number of kept files they hold');
      vbars(p, bins.map(([lo, hi, k]) => ({
        k, n: d3.sum(d.files_per_repo.filter(r => r.k >= lo && r.k <= hi), r => r.n) })), {
        color: sourceColor('github'), xTitle: 'kept files in the repository',
        tipHtml: r => `<b>${fmt(r.n)}</b> repositories hold ${r.k} kept file${r.k === '1' ? '' : 's'}`,
      });
      note(p, `share of the ${fmt(d.n_files)} kept files held by the largest repositories and owners`);
      const rows = d.top_share.flatMap(s => [
        { label: s.top === 1 ? 'largest repository' : `${s.top} largest repositories`, n: s.repos_pct },
        { label: s.top === 1 ? 'largest owner' : `${s.top} largest owners`, n: s.owners_pct }]);
      hbars(p, rows, {
        color: sourceColor('github'), labelW: 0.5, valueFmt: v => `${v} %`,
        tipHtml: r => `<b>${r.n} %</b> of the kept GitHub files: the ${esc(r.label)}`,
      });
    });
  }

  async function discoveryBars(el) {
    const d = await loadKey(el);
    sourcePanels(el, SOURCES, (p, ds, label) => hbars(p, d[ds] || [], {
      color: sourceColor(ds), label: r => r.batch, labelW: 0.5,
      tipHtml: r => `<b>${esc(r.batch)}</b><br>${fmt(r.n)} kept ${esc(label)} files, collected ` +
        (r.first === r.last ? r.first : `${r.first} to ${r.last}`),
    }));
  }

  // legend entries: [label, colour, opacity], in rows from x0 to the right edge, each entry
  // at least o.step after the one before. An entry that would pass the edge starts a new row,
  // 14 px lower. With o.home, a legend too wide for one row from x0 starts at o.home instead
  // (the chart's left edge), its entries then packed. o.dot: round keys, for a chart of dots.
  // Returns the number of rows.
  function legend(svg, items, x0, y0, right, o = {}) {
    if (!items.length) return 1;
    const size = t => 15 + t.length * 5.8;           // swatch and label, about 5.8 px a character
    let step = o.step || 0;
    const end = x0 + d3.sum(items.slice(0, -1), ([t]) => Math.max(step, size(t) + 18))
      + size(items[items.length - 1][0]);             // where one row from x0 would end
    if (o.home != null && end > right) { x0 = o.home; step = 0; }
    let x = x0, y = y0, rows = 1;
    items.forEach(([t, c, op]) => {
      const w = size(t);
      if (x > x0 && x + w > right) { x = x0; y += 14; rows += 1; }
      if (o.dot) svg.append('circle').attr('cx', x + 5).attr('cy', y - 4).attr('r', 5).attr('fill', c);
      else {
        svg.append('rect').attr('x', x).attr('y', y - 9).attr('width', 10).attr('height', 10)
          .attr('rx', 2).attr('fill', c).attr('fill-opacity', op);
      }
      svg.append('text').attr('x', x + 15).attr('y', y).attr('font-size', 10.5).text(t);
      x += Math.max(step, w + 18);
    });
    return rows;
  }

  async function wopYears(el) {
    const years = await loadKey(el);
    if (!years || !years.length) return;
    // measured inside the chart's padding (el.clientWidth counts it), so the SVG draws at 1:1
    const box = d3.select(el).append('div');
    const W = box.node().clientWidth || el.clientWidth || 800, m = { l: 34, r: 6, t: 30, b: 24 };
    const svg = box.append('svg').attr('role', 'img').attr('aria-label', 'WOP papers per year, by type');
    const segs = [
      ['ODP papers', css('--odp-wop-odp'), d => d.types.ODP],
      ['Ontology papers', css('--odp-wop-ontology'), d => d.types.Ontology],
      ['other types', css('--odp-wop-rest'), d => d.types.Other + d.types['other types']]];
    // On a narrow screen the legend wraps. Each extra row moves the plot down and makes the
    // chart as much taller, so the plot keeps its height.
    const extra = 14 * (legend(svg, segs.map(s => [s[0], s[1]]), m.l, 12, W - m.r) - 1);
    const H = 240 + extra;
    m.t += extra;
    svg.attr('viewBox', `0 0 ${W} ${H}`);
    const y = d3.scaleLinear().domain([0, d3.max(years, d => d.n) || 1]).nice()
      .range([H - m.b, m.t]);
    svg.append('g').attr('class', 'odp-axis').attr('transform', `translate(${m.l},0)`)
      .call(d3.axisLeft(y).ticks(4).tickSize(-(W - m.l - m.r)))
      .call(g => g.select('.domain').remove());
    const step = (W - m.l - m.r) / years.length, bw = Math.max(2, step - 2);
    const every = Math.max(1, Math.ceil(34 / step));
    years.forEach((d, i) => {
      const x0 = m.l + i * step + 1;
      if (i % every === 0) {
        svg.append('text').attr('x', x0 + bw / 2).attr('y', H - m.b + 14)
          .attr('text-anchor', 'middle').attr('font-size', 10).text(d.year);
      }
      const html = d.gap ? `<b>${d.year}</b><br>no papers in the record`
        : `<b>${d.year}: ${fmt(d.n)} papers</b><br>ODP ${d.types.ODP} · Ontology ${d.types.Ontology}` +
          ` · Other ${d.types.Other} · other types ${d.types['other types']}<br>` +
          `${d.reuse} report reusing a pattern`;
      if (d.gap) {
        svg.append('rect').attr('x', x0 + 1).attr('y', H - m.b - 14).attr('width', Math.max(1, bw - 2))
          .attr('height', 13).attr('fill', 'none').attr('stroke', css('--odp-line'));
      } else {
        const vis = segs.filter(s => s[2](d) > 0);
        let acc = 0;
        vis.forEach((s, j) => {
          const v = s[2](d), yb = y(acc) - (j ? 1 : 0), yt = y(acc + v) + (j < vis.length - 1 ? 1 : 0);
          const h = Math.max(0, yb - yt);
          svg.append('path').attr('fill', s[1]).attr('d', j === vis.length - 1
            ? vbarPath(x0, yb, bw, h, 3) : `M${x0},${yb}v${-h}h${bw}v${h}z`);
          acc += v;
        });
      }
      svg.append('rect').attr('x', x0).attr('y', m.t).attr('width', bw)
        .attr('height', H - m.b - m.t).attr('fill', 'transparent')
        .on('mousemove', ev => tip.show(html, ev)).on('mouseleave', tip.hide);
    });
  }

  // Count and share in two panels over one year axis: two measures, never two y-axes.
  async function wopReuse(el) {
    const years = await loadKey(el);
    if (!years || !years.length) return;
    // measured inside the chart's padding (el.clientWidth counts it), so the SVGs draw at 1:1
    const box = d3.select(el).append('div');
    const W = box.node().clientWidth || el.clientWidth || 800, m = { l: 40, r: 6 }, ink = css('--odp-ink');
    const step = (W - m.l - m.r) / years.length, bw = Math.max(2, step - 2);
    const every = Math.max(1, Math.ceil(34 / step));
    const cx = i => m.l + i * step + 1 + bw / 2;
    const panel = (title, H, draw) => {
      const svg = box.append('svg').attr('viewBox', `0 0 ${W} ${H}`);
      svg.append('text').attr('x', m.l).attr('y', 11).attr('font-size', 10.5).attr('font-weight', 600)
        .text(title);
      draw(svg, H);
    };
    panel('papers reporting reuse', 150, (svg, H) => {
      const t = 20, b = 20;
      const y = d3.scaleLinear().domain([0, d3.max(years, d => d.reuse) || 1]).nice().range([H - b, t]);
      svg.append('g').attr('class', 'odp-axis').attr('transform', `translate(${m.l},0)`)
        .call(d3.axisLeft(y).ticks(3).tickSize(-(W - m.l - m.r))).call(g => g.select('.domain').remove());
      years.forEach((d, i) => {
        const x0 = m.l + i * step + 1;
        if (!d.gap) {
          svg.append('path').attr('d', vbarPath(x0, H - b, bw, (H - b) - y(d.reuse), 3))
            .attr('fill', ink).attr('fill-opacity', .72);
        }
        if (i % every === 0) {
          svg.append('text').attr('x', cx(i)).attr('y', H - b + 14).attr('text-anchor', 'middle')
            .attr('font-size', 10).text(d.year);
        }
        svg.append('rect').attr('x', x0).attr('y', t).attr('width', bw).attr('height', H - b - t)
          .attr('fill', 'transparent')
          .on('mousemove', ev => tip.show(d.gap ? `<b>${d.year}</b><br>no papers in the record`
            : `<b>${d.year}</b><br>${d.reuse} of ${d.n} papers report reusing a pattern`, ev))
          .on('mouseleave', tip.hide);
      });
    });
    panel('their share of the year’s papers', 150, (svg, H) => {
      const t = 20, b = 20;
      const y = d3.scaleLinear().domain([0, 100]).range([H - b, t]);
      svg.append('g').attr('class', 'odp-axis').attr('transform', `translate(${m.l},0)`)
        .call(d3.axisLeft(y).ticks(3).tickSize(-(W - m.l - m.r)).tickFormat(v => v + ' %'))
        .call(g => g.select('.domain').remove());
      const pts = years.map((d, i) => ({ d, i, v: d.gap ? null : 100 * d.reuse / d.n }));
      svg.append('path').attr('fill', 'none').attr('stroke', ink).attr('stroke-width', 2)
        .attr('d', d3.line().defined(p => p.v != null).x(p => cx(p.i)).y(p => y(p.v))(pts));
      pts.filter(p => p.v != null).forEach(p => {
        svg.append('circle').attr('cx', cx(p.i)).attr('cy', y(p.v)).attr('r', 4).attr('fill', ink)
          .attr('stroke', css('--odp-paper')).attr('stroke-width', 2);
        svg.append('rect').attr('x', cx(p.i) - step / 2).attr('y', t).attr('width', step)
          .attr('height', H - b - t).attr('fill', 'transparent')
          .on('mousemove', ev => tip.show(`<b>${p.d.year}</b><br>${Math.round(p.v)} % of ` +
            `${p.d.n} papers report reusing a pattern`, ev))
          .on('mouseleave', tip.hide);
      });
      years.forEach((d, i) => {
        if (i % every === 0) {
          svg.append('text').attr('x', cx(i)).attr('y', H - b + 14).attr('text-anchor', 'middle')
            .attr('font-size', 10).text(d.year);
        }
      });
    });
  }

  /* ---- year x pattern dot matrices (wopNames, reuseByYear) ------------------ */
  // The label column takes 168 px, or 30 % of a narrower box. A year column holds its
  // largest dot and the dot's 2 px ring. The smallest dot is 8 px across; on a narrow
  // screen it may shrink to 6 px, so that the largest stays at least 6 px wider and a
  // count still reads from the dot's size. A column is never narrower than 14 px: where
  // the box is too small for that, the chart keeps its width and scrolls sideways.
  function dotLayout(W, nCols, rCap, right) {
    const left = Math.min(168, Math.round(W * 0.3));
    const fit = (W - left - right) / nCols, col = Math.max(14, fit);
    const rMax = Math.min(rCap, col / 2 - 1);
    const wide = fit < col;
    return {
      left, col, rMax, rMin: Math.max(3, Math.min(4, rMax - 3)),
      end: wide ? left + nCols * col : W - right,       // where the rows end
      width: wide ? Math.ceil(left + nCols * col + right) : W,
      chars: Math.max(10, Math.floor(left / 6.4)),      // label length, about 6.4 px a character
    };
  }

  // An SVG wider than its box keeps its width; the box (.odp-scroll) then scrolls, also
  // from the keyboard. The SVG goes into the box, or into a panel inside it (into).
  function scrollSvg(box, W, width, H, into = box) {
    const svg = into.append('svg').attr('viewBox', `0 0 ${width} ${H}`);
    if (width > W) {
      svg.style('width', `${width}px`).style('max-width', 'none');
      box.attr('class', 'odp-scroll').attr('tabindex', 0);
    }
    return svg;
  }

  // A pattern's name, linked to its entry on the Patterns page. A name cut short to fit
  // the label column keeps its full text in a title, which shows on hover.
  function patternLabel(svg, name, x, y, chars) {
    const a = svg.append('a')
      .attr('href', new URL('patterns/#pattern=' + encodeURIComponent(name), SITE_ROOT).href);
    const shown = clip(name, chars);
    if (shown !== name) a.append('title').text(name);
    a.append('text').attr('x', x).attr('y', y).attr('dy', '.32em').attr('text-anchor', 'end')
      .attr('font-size', 10.5).style('text-decoration', 'underline').text(shown);
  }

  // Year x pattern: which reused patterns the papers name, and when.
  async function wopNames(el) {
    const named = await loadKey(el);
    const cells = (named && named.cells) || [];
    if (!cells.length) return;
    const total = d3.rollup(cells, v => d3.sum(v, c => c.n), c => c.pattern);
    const pats = [...total.keys()].sort((a, b) => total.get(b) - total.get(a) || a.localeCompare(b));
    const yrs = d3.range(d3.min(cells, c => c.year), d3.max(cells, c => c.year) + 1);
    const box = d3.select(el).append('div').attr('class', 'odp-scroll');
    const W = box.node().clientWidth || el.clientWidth || 800, rowH = 19, top = 24;
    const L = dotLayout(W, yrs.length, 7.5, 6);
    const H = top + pats.length * rowH + 6;
    const svg = scrollSvg(box, W, L.width, H)
      .attr('role', 'img').attr('aria-label', 'Patterns named as reused in WOP papers, by year');
    const x = d3.scaleBand().domain(yrs).range([L.left, L.end]);
    const every = Math.max(1, Math.ceil(34 / x.bandwidth()));
    yrs.forEach((yr, i) => {
      if (i % every === 0) {
        svg.append('text').attr('x', x(yr) + x.bandwidth() / 2).attr('y', 12)
          .attr('text-anchor', 'middle').attr('font-size', 10).text(yr);
      }
    });
    const r = d3.scaleSqrt().domain([1, d3.max(cells, c => c.n) || 1]).range([L.rMin, L.rMax]);
    pats.forEach((p, i) => {
      const y = top + i * rowH + rowH / 2;
      svg.append('line').attr('x1', L.left).attr('x2', L.end).attr('y1', y).attr('y2', y)
        .attr('stroke', css('--odp-line'));
      patternLabel(svg, p, L.left - 8, y, L.chars);
    });
    cells.forEach(c => {
      const y = top + pats.indexOf(c.pattern) * rowH + rowH / 2;
      svg.append('circle').attr('cx', x(c.year) + x.bandwidth() / 2).attr('cy', y).attr('r', r(c.n))
        .attr('fill', css('--odp-wop-odp')).attr('stroke', css('--odp-paper')).attr('stroke-width', 2)
        .on('mousemove', ev => tip.show(`<b>${esc(c.pattern)}</b><br>named by ${c.n} paper` +
          `${c.n === 1 ? '' : 's'} of ${c.year}`, ev))
        .on('mouseleave', tip.hide);
    });
  }

  /* ---- Timeline: the dataset's ontologies over time (data/timeline.json "dates") ---- */
  // One continuous year axis for all panels of a chart; a year without files is an empty slot.
  function yearRows(tally, sources) {
    const all = sources.flatMap(([ds]) => ((tally[ds] || {}).years || []).map(y => y.year));
    if (!all.length) return () => [];
    const yrs = d3.range(d3.min(all), d3.max(all) + 1);
    return ds => {
      const n = new Map(((tally[ds] || {}).years || []).map(y => [y.year, y.n]));
      return yrs.map(year => ({ k: year, n: n.get(year) || 0 }));
    };
  }

  function datedPanels(el, tally, verb) {
    const present = SOURCES.filter(([ds]) => tally[ds]);
    const rowsOf = yearRows(tally, present);
    sourcePanels(el, present, (p, ds, label) => {
      vbars(p, rowsOf(ds), {
        color: sourceColor(ds),
        tipHtml: r => `<b>${fmt(r.n)}</b> ${esc(label)} ontolog${r.n === 1 ? 'y' : 'ies'} ${verb(r.n)} ${r.k}`,
      });
      const v = tally[ds];
      note(p, `${fmt(v.unknown)} without a date` +
        (v.not_yet_dated ? ` · ${fmt(v.not_yet_dated)} not yet dated` : ''));
    });
  }

  async function firstYear(el) {
    datedPanels(el, (await loadKey(el)) || {}, () => 'first appeared in');
  }

  async function versionDates(el) {
    datedPanels(el, (await loadKey(el)) || {}, n => (n === 1 ? 'is' : 'are') + ' held in a version of');
  }

  // The most reused patterns × the year the reusing ontology first appeared; one panel
  // per source, stacked, with the same rows, columns and dot scale. Too wide for its box
  // (on a phone), the stack scrolls in one box, so a year keeps one column in both panels.
  async function reuseByYear(el) {
    const d = await loadKey(el);
    const cells = (d && d.cells) || [];
    if (!cells.length) return;
    const pats = d.patterns.filter(p => cells.some(c => c.pattern === p));
    const yrs = d3.range(d3.min(cells, c => c.year), d3.max(cells, c => c.year) + 1);
    const max = d3.max(cells, c => Math.max(c.github, c.noOBO)) || 1;
    const box = d3.select(el).append('div');
    const W = box.node().clientWidth || el.clientWidth || 800, rowH = 21, top = 22;
    const L = dotLayout(W, yrs.length, 9, 8);
    const H = top + pats.length * rowH + 4;
    const wrap = box.append('div').attr('class', 'odp-panels odp-panels-stack');
    SOURCES.filter(([ds]) => ds !== 'OBO').forEach(([ds, label]) => {
      const p = wrap.append('div').attr('class', 'odp-panel-src');
      p.append('div').attr('class', 'odp-panel-title')
        .html(`<span class="odp-swatch" style="background:${sourceColor(ds)}"></span>${esc(label)}`);
      const svg = scrollSvg(box, W, L.width, H, p).attr('role', 'img')
        .attr('aria-label', `${label} ontologies reusing each pattern, by the year they first appeared`);
      const x = d3.scaleBand().domain(yrs).range([L.left, L.end]);
      const r = d3.scaleSqrt().domain([1, max]).range([L.rMin, L.rMax]);
      const every = Math.max(1, Math.ceil(30 / x.bandwidth()));
      yrs.forEach((yr, i) => {
        if (i % every === 0) {
          svg.append('text').attr('x', x(yr) + x.bandwidth() / 2).attr('y', 12)
            .attr('text-anchor', 'middle').attr('font-size', 10).text(yr);
        }
      });
      pats.forEach((pt, i) => {
        const y = top + i * rowH + rowH / 2;
        svg.append('line').attr('x1', L.left).attr('x2', L.end).attr('y1', y).attr('y2', y)
          .attr('stroke', css('--odp-line'));
        patternLabel(svg, pt, L.left - 8, y, L.chars);
      });
      cells.filter(c => c[ds] > 0).forEach(c => {
        const y = top + pats.indexOf(c.pattern) * rowH + rowH / 2;
        svg.append('circle').attr('cx', x(c.year) + x.bandwidth() / 2).attr('cy', y).attr('r', r(c[ds]))
          .attr('fill', sourceColor(ds)).attr('stroke', css('--odp-paper')).attr('stroke-width', 2)
          .on('mousemove', ev => tip.show(`<b>${esc(c.pattern)}</b><br>reused by ${fmt(c[ds])} ` +
            `${esc(label)} ontolog${c[ds] === 1 ? 'y' : 'ies'} that first appeared in ${c.year}`, ev))
          .on('mouseleave', tip.hide);
      });
    });
  }

  /* ---- boot ------------------------------------------------------------- */
  const CHARTS = {
    'odp-funnel': funnel, 'odp-rules': rules, 'odp-thresholds': thresholds,
    'odp-forms': forms, 'odp-rq3': rq3Stack, 'odp-toppat': topPatterns, 'odp-views': views,
    'odp-constellation': reuseGraph,
    'odp-uc1': oracleGap, 'odp-uc2': forest,
    'odp-history': history, 'odp-additions': additions,
    // Statistics page (data/stats.json)
    'odp-licences': licenceBars, 'odp-sizes': sizeStrip, 'odp-kdist': kHist,
    'odp-coverage': coverageHist, 'odp-coreuse': coReuse, 'odp-libraries': libraryBars,
    'odp-repos': repoShare, 'odp-discovery': discoveryBars, 'odp-formats': formatBars,
    // Timeline page (data/timeline.json)
    'odp-wop-years': wopYears, 'odp-wop-reuse': wopReuse, 'odp-wop-names': wopNames,
    'odp-first-year': firstYear, 'odp-version-date': versionDates, 'odp-reuse-year': reuseByYear,
  };

  function render() {
    Object.entries(CHARTS).forEach(([id, fn]) => {
      const el = document.getElementById(id);
      if (!el || el.dataset.rendered) return;
      el.dataset.rendered = '1';
      fn(el).catch(e => {
        el.dataset.rendered = '';
        el.innerHTML = '<p style="opacity:.6;font-size:.85rem">' +
          'Figure unavailable — the payload has not been generated for this ' +
          'release yet.</p>';
        console.warn('[odp]', id, e);
      });
    });
    // pattern chips filter the constellation
    document.querySelectorAll('.odp-chip').forEach(c => {
      c.addEventListener('click', () => {
        const on = c.getAttribute('aria-pressed') === 'true';
        document.querySelectorAll('.odp-chip')
          .forEach(o => o.setAttribute('aria-pressed', 'false'));
        const next = on ? null : c.dataset.pattern;
        c.setAttribute('aria-pressed', next ? 'true' : 'false');
        const viz = document.getElementById('odp-constellation');
        if (viz && viz.__focus) viz.__focus(next);
        if (next) {
          document.dispatchEvent(new CustomEvent('odp:select',
            { detail: { kind: 'pattern', key: next, scroll: true } }));
        }
      });
    });
  }

  if (typeof document$ !== 'undefined') { document$.subscribe(render); }
  else { document.addEventListener('DOMContentLoaded', render); }
})();
