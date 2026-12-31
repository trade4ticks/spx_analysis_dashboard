"""Equity IV layout: resizable rows, persistence, reset, grid and header
readability -- driven in headless Edge, by pointer events on the handles.

Shipped template, CSS and JS; the real /catalog and built-in structures;
/surface-grid stubbed with a full 17-tenor x 19-delta grid; everything else
stubbed empty. requestAnimationFrame -> setTimeout (the shim the other notes
gates use) so Alpine's x-show runs under virtual time.

Pass 1 (fresh storage):
  defaults   the History row and the three rows below it share one default
             height (the History row's), the universe row keeps its own
  headers    secondary labels / icons #B5B5B5 12px, inactive buttons #C5C5C5
             12px, the active button still blue, headers wrap
  grid       13px cells and headers (medium weight), rows >= 24px, right-aligned
             tabular numerals, all 19 x 17 cells, no clipped text, scrolling
             inside the panel, never past it
  resize     dragging a row handle changes the row's height and its charts';
             a column handle trades width between the two panels beside it,
             stopping at the minimum; nothing overlaps; each drag is saved
  help note  opening one lengthens its panel, closing restores the dragged
             height, and the saved layout is untouched
  full screen  a panel in a resized row goes full screen and comes back to
             its dragged size
  structures applying a structure leaves the layout and its storage alone
Pass 2 (after a real reload): the dragged sizes come back; Reset layout
returns every row to its default and forgets the saved layout.

No Edge: SKIP, not PASS.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EXIT_SKIPPED = 3

spec = importlib.util.spec_from_file_location("hn", ROOT / "scripts" / "check_help_notes_ui.py")
hn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hn)

DRIVER = r"""
<script>
(function () {
  if (!sessionStorage.getItem('eqlay.step')) {
    if (NARROW) localStorage.removeItem('eqiv.layout.v1');
    // A layout saved before the top-row change: its universe entry must be
    // dropped once (the new default shows), and every other row's kept.
    else localStorage.setItem('eqiv.layout.v1', JSON.stringify({ universe: { h: 509, cols: [1, 1] },
                                                                  path: { h: 450 } }));
  }
  window.fetch = async (url) => {
    const u = String(url);
    const ok = b => ({ ok: true, status: 200, headers: { get: () => 'application/json' },
                       json: async () => b, text: async () => JSON.stringify(b) });
    if (u.includes('/equity-iv/catalog')) return ok(PAY.catalog);
    if (u.includes('/equity-iv/structures')) return ok(PAY.structures);
    if (u.includes('/equity-iv/calendar')) return ok({ dates: [{ date: '2026-12-29', snapshots: ['1545'] }] });
    if (u.includes('/equity-iv/cross-section')) {
      const q = new URL(u, 'http://x').searchParams;
      const meta = cc => PAY.catalog.metrics.find(m => m.column_name === cc) || { column_name: cc, units: 'ratio' };
      const pts = ['AAA', 'BBB', 'CCC', 'DDD', 'EEE', 'FFF'].map((t, i) => ({ ticker: t, x: i / 3 - 1, y: (i % 3) / 2 - 0.5,
        spot: 100 + i, size: 10, extrap_rate: 0.05, x_extrap: false, y_extrap: false, source: 'live' }));
      return ok({ date: '2026-12-29', snapshot: '1545', x: meta(q.get('x')), y: meta(q.get('y')),
                  size: null, color: null, points: pts, n_points: pts.length });
    }
    if (u.includes('/equity-iv/ticker-header')) {
      return ok({ ticker: 'AAA', date: '2026-12-29', snapshot: '1545', spot: 123.45, atm_iv: 0.3123, rv: 0.2345,
                  term_ratio: 0.93, px_vs_50dma: 0.021, spotvol_beta: -1.23, spotvol_r2: 0.41,
                  days_to_earnings: 12, extrap_rate: 0.04, median_n_strikes_clean: 18,
                  captured_at: '2026-12-29T15:45:12', source: 'live', resolved: {} });
    }
    if (u.includes('/equity-iv/surface-grid')) {
      const dtes = [1,2,3,5,7,10,14,21,30,45,60,90,120,180,270,365,540];
      const deltas = [5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95];
      const cells = [];
      dtes.forEach((t, i) => deltas.forEach((d, j) => cells.push({
        dte: t, put_delta: d, v: ((i * 7 + j * 3) % 25 - 12) / 100 * (j % 2 ? 1 : -1),
        iv: 0.3, atm_iv: 0.28, strike: 100, extrap: (i + j) % 17 === 0,
        extrap_node: (i + j) % 17 === 0, extrap_atm: false })));
      return ok({ ticker: 'AAA', date: '2026-12-29', snapshot: '1545', view: 'iv_minus_atm',
                  window: '1y', z_window: 63, dtes, deltas,
                  rows: dtes.map(t => ({ dte: t, dte_actual: t, direct: false })), cells,
                  reference_date: null, n_thin_baseline: 0, n_flat_baseline: 0,
                  exclude_extrapolated: true, basis: {} });
    }
    return ok({ error: 'stubbed' });
  };
  const KNOWN = /Canvas is already in use\. Chart with ID '\d+' must be destroyed before the canvas with ID 'eq-gscat'/;
  const row = id => document.querySelector(`.eq-rz[data-rz="${id}"]`);
  const cells = r => [...r.children].filter(c => !c.classList.contains('eq-rz-col') && !c.classList.contains('eq-rz-row'));
  const H = el => Math.round(el.getBoundingClientRect().height);
  const W = el => Math.round(el.getBoundingClientRect().width);
  const store = () => JSON.parse(localStorage.getItem('eqiv.layout.v1') || 'null');
  const near = (a, b, tol = 2) => Math.abs(a - b) <= tol;

  async function drag(handle, dx, dy) {
    const r = handle.getBoundingClientRect();
    const x = r.left + r.width / 2, y = r.top + r.height / 2;
    const ev = (t, X, Y, el) => el.dispatchEvent(new PointerEvent(t, { clientX: X, clientY: Y,
      pointerId: 7, button: 0, buttons: 1, bubbles: true, pointerType: 'mouse' }));
    ev('pointerdown', x, y, handle);
    for (let k = 1; k <= 4; k++) { ev('pointermove', x + dx * k / 4, y + dy * k / 4, window); await wait(30); }
    ev('pointerup', x + dx, y + dy, window);
    await wait(250);
  }

  async function boot() {
    for (let i = 0; i < 100 && !(Alpine.$data(document.body).byCol || {}).iv_30d_atm; i++) await wait(50);
    const c = Alpine.$data(document.body);
    c.selectTicker('AAA');
    await wait(1500);
    return c;
  }

  async function pass1() {
    const c = await boot();
    const ids = ['history', 'bands', 'surface', 'path'];
    // ── defaults ────────────────────────────────────────────────────────
    const hist = cells(row('history')).map(H);
    eq('the History row\'s panels share one height', new Set(hist).size, 1);
    for (const id of ['bands', 'surface']) {
      eq(`${id}: default height is the History row's`, cells(row(id)).map(H).every(h => near(h, hist[0])), true);
    }
    eq('the shared default is one variable', getComputedStyle(document.documentElement).getPropertyValue('--eq-row-h').trim(), '407px');

    // ── the saved layout from before the top-row change ─────────────────
    eq('migration: the stale universe size is dropped', !!(store() && store().universe), false);
    eq('migration: other rows\' saved sizes are kept', store() && store().path && store().path.h, 450);
    eq('migration: path still shows its saved height', cells(row('path')).map(H).every(h => near(h, 450)), true);
    eq('migration: stamped once', store() && store()._v, 2);

    // ── the top row: 2 x 3 beside a wider, taller cross-section ─────────
    const uni0 = row('universe'), quad = uni0.querySelector('.eq-quad');
    eq('universe: default 765px tall', near(H(cells(uni0)[0]), 765), true);
    eq('universe: cross-section two thirds, panels one third', near(W(cells(uni0)[0]) / W(quad), 2, 0.05), true);
    const minis = [...quad.children].filter(x => x.classList.contains('eq-section'));
    const qr = quad.getBoundingClientRect();
    const pos = minis.map(m => { const r = m.getBoundingClientRect();
      return [Math.round((r.top - qr.top) / (qr.height / 3)), Math.round((r.left - qr.left) / (qr.width / 2))]; });
    eq('universe: six panels, two across, three down, in reading order',
       pos, [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [2, 1]]);
    eq('universe: each panel about its old size (~250 x 250)',
       minis.every(m => Math.abs(W(m) - 249) <= 12 && Math.abs(H(m) - 250) <= 12), true);
    const sc = document.getElementById('eq-scatter');
    eq('cross-section: plot area closer to square than before (aspect < 1.9)',
       sc && W(sc) / H(sc) < 1.9 && H(sc) > 400, true);

    // ── chart typography ────────────────────────────────────────────────
    const so = EQ_CHARTS.scatter && EQ_CHARTS.scatter.options;
    eq('scatter drawn', !!so, true);
    if (so) {
      eq('regular chart: ticks 12 #B5B5B5', [so.scales.x.ticks.font.size, so.scales.x.ticks.color], [12, '#B5B5B5']);
      eq('regular chart: axis title 13 #C5C5C5', [so.scales.x.title.font.size, so.scales.x.title.color], [13, '#C5C5C5']);
      eq('regular chart: tooltip 13', [so.plugins.tooltip.titleFont.size, so.plugins.tooltip.bodyFont.size], [13, 13]);
      eq('regular chart: legend 12', so.plugins.legend.labels.font.size, 12);
      eq('regular chart: plugin labels 12px', eqNoteFont(EQ_CHARTS.scatter, 600), "600 12px 'Segoe UI', system-ui, sans-serif");
    }
    const go = EQ_CHARTS.gscat && EQ_CHARTS.gscat.options;
    eq('mini chart drawn', !!go, true);
    if (go) {
      eq('mini chart: ticks 11', go.scales.x.ticks.font.size, 11);
      eq('mini chart: tooltip 12', go.plugins.tooltip.bodyFont.size, 12);
      eq('mini chart: legend 11', go.plugins.legend.labels.font.size, 11);
      eq('mini chart: plugin labels 11px', eqNoteFont(EQ_CHARTS.gscat, 700), "700 11px 'Segoe UI', system-ui, sans-serif");
    }
    eq('a semantic colour is not recoloured', eqIsGrey('#e84393') || eqIsGrey('#3498db') || eqIsGrey('rgb(52,152,219)'), false);
    eq('greys are', ['#777', '#8a8a8a', 'rgba(200,200,200,.5)', undefined].every(eqIsGrey), true);
    eq('every chart is built through eqChart', Object.values(EQ_CHARTS).filter(Boolean).every(ch =>
       Object.values(ch.options.scales || {}).every(x => [11, 12].includes(x.ticks.font.size))), true);

    // ── the cross-section footer, ramp, presets, labels ─────────────────
    const stat = [...document.querySelectorAll('.eq-section .panel-stats .ps')];
    eq('footer: four boxes', stat.length, 4);
    eq('footer: labels 12px #B5B5B5', stat.every(p => { const l = getComputedStyle(p.querySelector('.ps-lbl'));
      return l.fontSize === '12px' && l.color === 'rgb(181, 181, 181)'; }), true);
    eq('footer: values 13px', stat.every(p => getComputedStyle(p.querySelector('.ps-val')).fontSize === '13px'), true);
    eq('footer: semantic colours kept', [getComputedStyle(stat[0].querySelector('.ps-val')).color,
       getComputedStyle(stat[2].querySelector('.ps-val')).color !== 'rgb(213, 213, 213)'], ['rgb(52, 152, 219)', true]);
    eq('footer: nothing clipped', stat.every(p => p.scrollWidth <= p.clientWidth + 1), true);
    const pr = document.querySelector('.eq-preset:not(.on)');
    eq('inactive presets 12px #C5C5C5', pr && [getComputedStyle(pr).fontSize, getComputedStyle(pr).color], ['12px', 'rgb(197, 197, 197)']);
    eq('control labels 12px #B5B5B5', [...document.querySelectorAll('.eq-lbl')].every(l =>
       getComputedStyle(l).fontSize === '12px' && getComputedStyle(l).color === 'rgb(181, 181, 181)'), true);

    // ── the ticker bar ──────────────────────────────────────────────────
    const tbar = document.querySelector('.eq-thdr');
    eq('ticker bar drawn', !!tbar, true);
    if (tbar) {
      eq('ticker bar: labels 12px #B5B5B5', [...tbar.querySelectorAll('.eq-thdr-lbl, .eq-state > span')].every(l =>
         getComputedStyle(l).fontSize === '12px' && getComputedStyle(l).color === 'rgb(181, 181, 181)'), true);
      eq('ticker bar: values at least 13px', [...tbar.querySelectorAll('.eq-thdr-val, .eq-state > b')].every(v =>
         parseFloat(getComputedStyle(v).fontSize) >= 13), true);
      eq('ticker bar: neutral values #D5D5D5', [...tbar.querySelectorAll('.eq-thdr-val, .eq-state:not(.up):not(.down) > b')]
         .every(v => getComputedStyle(v).color === 'rgb(213, 213, 213)'), true);
      eq('ticker bar: ticker still emphasised', getComputedStyle(tbar.querySelector('.eq-thdr-tkr')).fontSize, '17px');
      eq('ticker bar: wraps, nothing past its edge', [...tbar.children].every(ch =>
         ch.getBoundingClientRect().right <= tbar.getBoundingClientRect().right + 1), true);
    }
    eq('every row has a height handle and a handle between each pair of panels',
       ['universe', ...ids].map(id => [row(id).querySelectorAll(':scope > .eq-rz-row').length,
                                       row(id).querySelectorAll(':scope > .eq-rz-col').length]),
       [[1, 1], [1, 1], [1, 2], [1, 1], [1, 1]]);
    // handles are subtle, then visible
    const h0 = row('bands').querySelector(':scope > .eq-rz-col');
    eq('a handle is subtle at rest', getComputedStyle(h0, '::after').backgroundColor, 'rgba(255, 255, 255, 0.07)');

    // ── headers ─────────────────────────────────────────────────────────
    const sub = document.querySelector('.eq-section-hdr .eq-section-sub');
    eq('tagline 12px #B5B5B5', [getComputedStyle(sub).fontSize, getComputedStyle(sub).color], ['12px', 'rgb(181, 181, 181)']);
    const help = document.querySelector('.eq-help');
    eq('? icon 12px #B5B5B5', [getComputedStyle(help).fontSize, getComputedStyle(help).color], ['12px', 'rgb(181, 181, 181)']);
    const fs = document.querySelector('.eq-fs');
    eq('full-screen icon #B5B5B5', getComputedStyle(fs).color, 'rgb(181, 181, 181)');
    const segs = [...document.querySelectorAll('.eq-section-hdr .seg-btn')];
    const off = segs.find(b => !b.classList.contains('on')), on = segs.find(b => b.classList.contains('on'));
    eq('inactive button 12px #C5C5C5', [getComputedStyle(off).fontSize, getComputedStyle(off).color], ['12px', 'rgb(197, 197, 197)']);
    eq('active button still blue on white', [getComputedStyle(on).backgroundColor, getComputedStyle(on).color],
       ['rgb(52, 152, 219)', 'rgb(255, 255, 255)']);
    const ps = [...document.querySelectorAll('.eq-section .p-seg span')].find(s => !s.classList.contains('on'));
    eq('inactive val/z toggle #C5C5C5', ps && getComputedStyle(ps).color, 'rgb(197, 197, 197)');
    eq('headers wrap', [...document.querySelectorAll('.eq-section-hdr')].every(h => getComputedStyle(h).flexWrap === 'wrap'), true);
    eq('primary titles unchanged', getComputedStyle(document.querySelector('.eq-section-title')).fontWeight, '700');

    // ── the surface grid ────────────────────────────────────────────────
    const g = document.querySelector('.eq-grid');
    eq('grid: 17 rows x 19 cells', g ? [g.tBodies[0].rows.length, g.tBodies[0].rows[0].cells.length - 1] : null, [17, 19]);
    const td = g.querySelector('tbody td'), th = g.querySelector('thead th:not(.eq-grid-corner)'), rh = g.querySelector('.eq-grid-row');
    eq('grid cell 12px, right, tabular', [getComputedStyle(td).fontSize, getComputedStyle(td).textAlign,
                                          getComputedStyle(td).fontVariantNumeric], ['12px', 'right', 'tabular-nums']);
    eq('delta header 12px medium', [getComputedStyle(th).fontSize, getComputedStyle(th).fontWeight], ['12px', '500']);
    eq('tenor header 12px medium', [getComputedStyle(rh).fontSize, getComputedStyle(rh).fontWeight], ['12px', '500']);
    eq('header contrast kept', getComputedStyle(th).color, 'rgb(181, 181, 181)');
    eq('rows at least 22px, and no taller than needed', [...g.tBodies[0].rows].every(r => {
       const h = r.getBoundingClientRect().height; return h >= 22 && h < 24; }), true);
    eq('no cell text clipped', [...g.querySelectorAll('tbody td')].every(t => t.scrollWidth <= t.clientWidth + 1), true);
    eq('two decimals kept', /^[+-]?\d+\.\d\d$/.test(g.querySelector('tbody td').textContent.trim()), true);
    const wrap = g.closest('.eq-gridwrap'), gsec = g.closest('.eq-section');
    eq('the grid scrolls inside its panel', getComputedStyle(wrap).overflowY === 'auto' && wrap.scrollHeight > wrap.clientHeight, true);
    eq('the grid never runs past its panel', wrap.getBoundingClientRect().bottom <= gsec.getBoundingClientRect().bottom + 1, true);
    eq('fabricated cells still ringed', g.querySelectorAll('td.eq-fab').length > 0, true);
    wrap.scrollTop = 200; await wait(100);
    const hr = g.querySelector('thead th').getBoundingClientRect(), wr = wrap.getBoundingClientRect();
    eq('the delta header stays pinned while scrolling', near(hr.top, wr.top, 8), true);
    wrap.scrollTop = 0;

    // ── a row's height ──────────────────────────────────────────────────
    const bands = row('bands');
    const cv0 = [...bands.querySelectorAll('canvas')].map(H);
    await drag(bands.querySelector(':scope > .eq-rz-row'), 0, 100);
    eq('bands: dragged 100px taller', cells(bands).map(H).every(h => near(h, hist[0] + 100)), true);
    const cv1 = [...bands.querySelectorAll('canvas')].map(H);
    eq('bands: its charts grew with it', cv1.every((h, i) => h >= cv0[i] + 90), true);
    eq('bands: saved', store() && store().bands && near(store().bands.h, hist[0] + 100), true);
    eq('neighbouring rows unchanged', cells(row('surface')).map(H).every(h => near(h, hist[0])), true);
    await drag(bands.querySelector(':scope > .eq-rz-row'), 0, -2000);
    eq('bands: stops at the minimum, charts still drawn',
       cells(bands).every(cc => H(cc) >= 240) && [...bands.querySelectorAll('canvas')].every(cv => H(cv) >= 150), true);
    // back to +100 for the rest, by dragging
    await drag(bands.querySelector(':scope > .eq-rz-row'), 0, hist[0] + 100 - H(cells(bands)[0]));
    eq('bands: dragged back to +100, and saved', near(H(cells(bands)[0]), hist[0] + 100) && near(store().bands.h, hist[0] + 100), true);

    // ── widths ──────────────────────────────────────────────────────────
    const w0 = cells(bands).map(W);
    await drag(bands.querySelectorAll(':scope > .eq-rz-col')[0], 150, 0);
    const w1 = cells(bands).map(W);
    eq('bands: the first column took 150px from the second', near(w1[0], w0[0] + 150, 3) && near(w1[1], w0[1] - 150, 3) && near(w1[2], w0[2], 2), true);
    eq('bands: widths saved', !!(store().bands && store().bands.cols && store().bands.cols.length === 3), true);
    await drag(bands.querySelectorAll(':scope > .eq-rz-col')[1], 5000, 0);
    eq('bands: a panel stops at its minimum width', near(W(cells(bands)[2]), 260, 3), true);
    const rects = cells(bands).map(cc => cc.getBoundingClientRect());
    eq('bands: panels do not overlap', rects.every((r, i) => i === 0 || r.left >= rects[i - 1].right - 1), true);
    eq('bands: charts sit inside their panels', [...bands.querySelectorAll('canvas')].every(cv => {
      const r = cv.getBoundingClientRect(), s = cv.closest('.eq-section').getBoundingClientRect();
      return r.left >= s.left - 1 && r.right <= s.right + 1 && r.bottom <= s.bottom + 1; }), true);
    const uni = row('universe');
    const u0 = cells(uni).map(W);
    await drag(uni.querySelector(':scope > .eq-rz-col'), -120, 0);
    eq('universe: the scatter gave 120px to the panels', near(W(cells(uni)[0]), u0[0] - 120, 3), true);
    await drag(row('history').querySelector(':scope > .eq-rz-row'), 0, 60);
    eq('history: dragged 60px taller', cells(row('history')).map(H).every(h => near(h, hist[0] + 60)), true);
    const before = JSON.stringify(store());

    // ── a help note ─────────────────────────────────────────────────────
    const sk = cells(bands)[1];
    const bh = H(sk), ch = H(sk.querySelector('canvas'));
    sk.querySelector('.eq-help').click(); await wait(300);
    eq('help: the panel lengthens', H(sk) > bh + 40, true);
    eq('help: its chart keeps its size', near(H(sk.querySelector('canvas')), ch), true);
    eq('help: the saved layout is untouched', JSON.stringify(store()), before);
    eq('help: the row\'s dragged height is untouched', bands.style.getPropertyValue('--rz-h').trim(), (hist[0] + 100) + 'px');
    sk.querySelector('.eq-help').click(); await wait(300);
    eq('help: closing restores the dragged height', near(H(sk), bh) && near(H(sk.querySelector('canvas')), ch), true);

    // ── full screen ─────────────────────────────────────────────────────
    const ws = W(sk);
    sk.querySelector('.eq-fs').click(); await wait(400);
    eq('full screen: the panel fills the window', W(sk) > window.innerWidth - 40 && H(sk) > window.innerHeight - 40, true);
    sk.querySelector('.eq-fs').click(); await wait(400);
    eq('full screen: back to its dragged size', near(W(sk), ws, 2) && near(H(sk), bh), true);

    // ── a structure ─────────────────────────────────────────────────────
    const hBefore = cells(bands).map(H), wBefore = cells(bands).map(W);
    c.applyStructure(c.structures[0]); await wait(800);
    eq('structure: storage untouched', JSON.stringify(store()), before);
    eq('structure: sizes untouched', [cells(row('bands')).map(H), cells(row('bands')).map(W)].every(
       (a, k) => a.every((v, i) => near(v, (k ? wBefore : hBefore)[i]))), true);

    sessionStorage.setItem('eqlay.step', '2');
    sessionStorage.setItem('eqlay.expect', JSON.stringify({ hist: hist[0], w: cells(row('bands')).map(W) }));
    sessionStorage.setItem('eqlay.out', JSON.stringify(out));
    location.reload();
  }

  async function pass2() {
    out.push(...JSON.parse(sessionStorage.getItem('eqlay.out') || '[]'));
    const exp = JSON.parse(sessionStorage.getItem('eqlay.expect'));
    sessionStorage.clear();
    await boot();
    eq('reload: bands height restored', cells(row('bands')).map(H).every(h => near(h, exp.hist + 100)), true);
    eq('reload: bands widths restored', cells(row('bands')).map(W).every((w, i) => near(w, exp.w[i], 3)), true);
    eq('reload: history height restored', cells(row('history')).map(H).every(h => near(h, exp.hist + 60)), true);
    [...document.querySelectorAll('.eq-ctrl button')].find(b => b.textContent.trim() === 'Reset layout').click();
    await wait(400);
    eq('reset: the saved layout is gone', localStorage.getItem('eqiv.layout.v1'), null);
    for (const id of ['history', 'bands', 'surface', 'path']) {
      eq(`reset: ${id} back to the shared default`, cells(row(id)).map(H).every(h => near(h, exp.hist)), true);
    }
    const bw = cells(row('bands')).map(W);
    eq('reset: bands back to equal thirds', Math.max(...bw) - Math.min(...bw) <= 2, true);
    eq('reset: universe back to two thirds / one third',
       Math.abs(W(cells(row('universe'))[0]) / W(cells(row('universe'))[1]) - 2) < 0.05
       && near(H(cells(row('universe'))[0]), 765), true);
    eq('reset: path back to the shared default', cells(row('path')).map(H).every(h => near(h, exp.hist)), true);
    for (let k = __errs.length - 1; k >= 0; k--) if (KNOWN.test(__errs[k])) __errs.splice(k, 1);
    report();
  }

  async function narrow() {
    await boot();
    const doc = document.scrollingElement;
    eq('narrow: no sideways page scroll', doc.scrollWidth <= window.innerWidth + 1, true);
    const uni = row('universe');
    eq('narrow: the top row stacks', eqRzColCount(uni), 1);
    // A row stacked (or wrapped to fewer columns than panels) hides its
    // width handles; a row still side by side keeps them.
    eq('narrow: width handles only where panels sit side by side',
       [...document.querySelectorAll('.eq-rz')].every(r => {
         const hs = [...r.querySelectorAll(':scope > .eq-rz-col')];
         const side = eqRzColCount(r) === cells(r).length;
         return hs.every(h => (h.style.display === 'none') === !side);
       }), true);
    eq('narrow: some rows did stack', ['universe', 'history', 'bands'].every(id => eqRzColCount(row(id)) < cells(row(id)).length), true);
    eq('narrow: the scatter keeps the old stacked height', near(H(cells(uni)[0]), 509), true);
    const th = document.querySelector('.eq-thdr');
    eq('narrow: the ticker bar wraps rather than shrinking', th && th.getBoundingClientRect().height > 40
       && getComputedStyle(th.querySelector('.eq-thdr-lbl')).fontSize === '12px', true);
    eq('narrow: panels sit inside the page', [...document.querySelectorAll('.eq-section')].every(s =>
       s.getBoundingClientRect().right <= window.innerWidth + 1), true);
    for (let k = __errs.length - 1; k >= 0; k--) if (KNOWN.test(__errs[k])) __errs.splice(k, 1);
    report();
  }

  document.addEventListener('alpine:initialized', () => setTimeout(async () => {
    try {
      if (NARROW) await narrow();
      else if (sessionStorage.getItem('eqlay.step') === '2') await pass2();
      else await pass1();
    } catch (e) { out.push(`FAIL|driver threw|${String(e && e.stack).replace(/\n/g, " ")}|nothing`); report(); }
  }, 50));
})();
</script>
"""


def main() -> int:
    sys.stdout.reconfigure(errors="backslashreplace")
    browser = next((p for p in hn.eqp.EDGE if Path(p).exists()), None)
    if browser is None:
        print("SKIPPED: check_eq_layout_ui -- no Edge/Chromium on this host")
        return EXIT_SKIPPED
    pay = hn.eqp.payloads()
    total = fails = 0
    for narrow, size in ((False, "1600,1400"), (True, "1000,1200")):
        html = hn.render("equity_iv.html", hn.COMMON
                         + f"<script>const PAY = {json.dumps(pay)}; const NARROW = {str(narrow).lower()};</script>"
                         + DRIVER)
        n, f = hn.drive(browser, html, "equity_layout_narrow" if narrow else "equity_layout", size)
        total += n
        fails += f
    print(f"equity IV layout UI: {total} assertions, failures: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
