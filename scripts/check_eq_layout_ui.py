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
  if (!sessionStorage.getItem('eqlay.step')) localStorage.removeItem('eqiv.layout.v1');
  window.fetch = async (url) => {
    const u = String(url);
    const ok = b => ({ ok: true, status: 200, headers: { get: () => 'application/json' },
                       json: async () => b, text: async () => JSON.stringify(b) });
    if (u.includes('/equity-iv/catalog')) return ok(PAY.catalog);
    if (u.includes('/equity-iv/structures')) return ok(PAY.structures);
    if (u.includes('/equity-iv/calendar')) return ok({ dates: [{ date: '2026-12-29', snapshots: ['1545'] }] });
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
    for (const id of ['bands', 'surface', 'path']) {
      eq(`${id}: default height is the History row's`, cells(row(id)).map(H).every(h => near(h, hist[0])), true);
    }
    eq('the shared default is one variable', getComputedStyle(document.documentElement).getPropertyValue('--eq-row-h').trim(), '407px');
    eq('universe row keeps its own default', near(H(cells(row('universe'))[0]), 509), true);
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
    eq('grid cell 13px, right, tabular', [getComputedStyle(td).fontSize, getComputedStyle(td).textAlign,
                                          getComputedStyle(td).fontVariantNumeric], ['13px', 'right', 'tabular-nums']);
    eq('delta header 13px medium', [getComputedStyle(th).fontSize, getComputedStyle(th).fontWeight], ['13px', '500']);
    eq('tenor header 13px medium', [getComputedStyle(rh).fontSize, getComputedStyle(rh).fontWeight], ['13px', '500']);
    eq('rows at least 24px', [...g.tBodies[0].rows].every(r => r.getBoundingClientRect().height >= 24), true);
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
    eq('reset: universe back to halves', Math.abs(W(cells(row('universe'))[0]) - W(cells(row('universe'))[1])) <= 2, true);
    for (let k = __errs.length - 1; k >= 0; k--) if (KNOWN.test(__errs[k])) __errs.splice(k, 1);
    report();
  }

  document.addEventListener('alpine:initialized', () => setTimeout(async () => {
    try {
      if (sessionStorage.getItem('eqlay.step') === '2') await pass2();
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
    html = hn.render("equity_iv.html", hn.COMMON + f"<script>const PAY = {json.dumps(pay)};</script>" + DRIVER)
    n, f = hn.drive(browser, html, "equity_layout")
    print(f"equity IV layout UI: {n} assertions, failures: {f}")
    return 1 if f else 0


if __name__ == "__main__":
    sys.exit(main())
