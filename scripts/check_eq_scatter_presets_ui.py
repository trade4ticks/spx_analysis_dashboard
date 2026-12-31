"""Cross-section presets on the Equity IV page, driven by clicking in Edge.

The shipped template and JS; the real /catalog; /structures served by a small
in-browser store that keeps what the page POSTs (in sessionStorage, so it
survives a real reload) and lists it the way the server does -- a structure
with no collection reads the defaults, an empty one stays empty. (The server
half of that rule is check_scatter_presets.)

  load       the neutral page shows the seven defaults, in order, the first lit
  add        "+ Add preset" -> a name box; blank and duplicate names refused;
             a new preset is appended LAST and captures X, Y, their val / z
             and the colour
  apply      clicking one restores both axes, their forms, the families
             (dropdowns showing them) and the colour, and redraws the
             scatter -- and NOTHING else: date, snapshot, tenor, Z window,
             History window, extrapolation, ticker, scanner, series, rails
  delete     the × removes it without applying it (no new request, axes kept)
  structures Save sends the collection; switching restores each one's own;
             copying a structure copies its collection independently; an
             empty collection stays empty; a structure saved before
             collections reads the defaults; a real reload keeps all of it
  layout     the row's resize handles are still there, and a long collection
             wraps inside the panel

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
  const KEY = 'eqsp.store';
  const step = sessionStorage.getItem('eqsp.step');
  if (!step) {
    localStorage.removeItem('eqiv.layout.v1');
    // One structure saved before collections existed: no scatter_presets key.
    sessionStorage.setItem(KEY, JSON.stringify({ Old: { tenor: 30, rails: [], scanner_columns: [],
      scanner_filters: [], scanner_sort: null, scatter_x: null, scatter_y: null } }));
  }
  const store = () => JSON.parse(sessionStorage.getItem(KEY) || '{}');
  const posts = [], csUrls = [];
  const clone = v => JSON.parse(JSON.stringify(v));
  window.fetch = async (url, opts) => {
    const u = String(url);
    const ok = b => ({ ok: true, status: 200, headers: { get: () => 'application/json' },
                       json: async () => b, text: async () => JSON.stringify(b) });
    if (u.includes('/equity-iv/catalog')) return ok(PAY.catalog);
    if (u.endsWith('/equity-iv/structures') && opts && opts.method === 'POST') {
      const body = JSON.parse(opts.body);
      posts.push(clone(body));
      const all = store(); const name = body.name; delete body.name;
      all[name] = body; sessionStorage.setItem(KEY, JSON.stringify(all));
      return ok({ saved: Object.assign({ name }, body) });
    }
    if (u.includes('/equity-iv/structures')) {
      const all = store();
      let id = 100;
      const users = Object.keys(all).sort((a, b) => a.toLowerCase().localeCompare(b.toLowerCase())).map(name => {
        const b = clone(all[name]);
        const s = Object.assign({ key: 'user:' + (++id), id, name, builtin: false, unresolved: [] }, b);
        if (s.scatter_presets == null) { s.scatter_presets = clone(PAY.structures.default_scatter_presets); s.scatter_presets_default = true; }
        return s;
      });
      return ok(Object.assign({}, PAY.structures, { structures: PAY.structures.structures.concat(users) }));
    }
    if (u.includes('/equity-iv/calendar')) return ok({ dates: [{ date: '2026-12-29', snapshots: ['1200', '1545'] }] });
    if (u.includes('/equity-iv/cross-section')) {
      csUrls.push(u);
      const q = new URL(u, 'http://x').searchParams;
      const meta = cc => PAY.catalog.metrics.find(m => m.column_name === cc) || { column_name: cc, units: 'ratio' };
      const pts = ['AAA', 'BBB', 'CCC'].map((t, i) => ({ ticker: t, x: i - 1, y: i / 2, color: i,
        spot: 100 + i, size: 10, extrap_rate: 0.05, x_extrap: false, y_extrap: false, source: 'live' }));
      return ok({ date: '2026-12-29', snapshot: '1545', x: meta(q.get('x')), y: meta(q.get('y')),
                  size: null, color: q.get('color') ? meta(q.get('color')) : null, points: pts, n_points: 3 });
    }
    return ok({ error: 'stubbed' });
  };
  const KNOWN = /Canvas is already in use\. Chart with ID '\d+' must be destroyed before the canvas with ID 'eq-gscat'/;
  const C = () => Alpine.$data(document.body);
  const labels = () => [...document.querySelectorAll('.eq-presets .eq-preset:not(.eq-preset-add) > span:first-child')].map(e => e.textContent.trim());
  const btn = label => [...document.querySelectorAll('.eq-presets .eq-preset')].find(b => b.firstElementChild && b.firstElementChild.textContent.trim() === label);
  const sel = v => [...document.querySelectorAll('select')].find(s => s.getAttribute('x-model') === v);
  const globals = () => { const c = C(); return JSON.stringify([c.date, c.snapshot, c.pageTenor, c.zWindow, c.histWindow,
    c.excludeExtrap, c.selectedTicker, c.scanCols, c.scanFilters, c.seriesSpecs.map(s => s.b), c.railMetrics]); };
  const DEF = PAY.structures.default_scatter_presets.map(p => p.label);

  async function boot() {
    for (let i = 0; i < 100 && !(C().byCol || {}).iv_30d_atm; i++) await wait(50);
    await wait(300);
    C().selectTicker('AAA');
    await wait(1200);
  }

  async function addPreset(name) {
    if (C().presetDraft === null) { document.querySelector('.eq-preset-add').click(); await wait(150); }
    const box = document.getElementById('eq-preset-name');
    box.value = name; box.dispatchEvent(new Event('input', { bubbles: true }));
    box.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    await wait(200);
  }

  async function pass1() {
    await boot();
    const c = C();
    eq('load: the seven defaults, in order', labels(), DEF);
    eq('load: the default pair is lit', c.activePreset, DEF[0]);

    // ── add ─────────────────────────────────────────────────────────────
    c.xBase = 'skew_raw_30d_25p_atm'; c.xZ = true; c.yBase = 'iv_30d_atm'; c.yZ = false;
    c.colorBase = 'rv_30d'; c.loadCrossSection(); await wait(300);
    await addPreset('   ');
    eq('add: a blank name is refused', [labels().length, !!c.presetError], [7, true]);
    await addPreset('iv z × rv z');
    eq('add: a duplicate name (any case) is refused', [labels().length, /already/.test(c.presetError)], [7, true]);
    c.cancelAddPreset(); await wait(100);
    await addPreset('my raw');
    eq('add: appended last', labels(), DEF.concat(['my raw']));
    eq('add: captures axes, forms and colour', c.presets[7],
       { label: 'my raw', x: { b: 'skew_raw_30d_25p_atm', z: true }, y: { b: 'iv_30d_atm', z: false }, color: 'rv_30d' });
    eq('add: the new preset is lit, the collection unsaved', [c.activePreset, c.presetsDirty], ['my raw', true]);

    // ── apply ───────────────────────────────────────────────────────────
    const g0 = globals();
    btn(DEF[3]).click(); await wait(400);
    eq('apply default: axes', [c.xBase, c.xZ, c.yBase, c.yZ], ['iv_30d_atm', true, 'rv_30d', true]);
    eq('apply default: a default without a colour leaves the colour', c.colorBase, 'rv_30d');
    btn('my raw').click(); await wait(400);
    eq('apply mine: axes and forms', [c.xBase, c.xZ, c.yBase, c.yZ], ['skew_raw_30d_25p_atm', true, 'iv_30d_atm', false]);
    eq('apply mine: families follow', [c.xFam, c.yFam], ['skew_raw', 'level_iv']);
    eq('apply mine: dropdowns show them', [sel('xFam').value, sel('xBase').value, sel('yFam').value, sel('yBase').value],
       ['skew_raw', 'skew_raw_30d_25p_atm', 'level_iv', 'iv_30d_atm']);
    eq('apply mine: colour restored', c.colorBase, 'rv_30d');
    const last = new URL(csUrls[csUrls.length - 1], 'http://x').searchParams;
    eq('apply mine: the scatter is refetched with it', [last.get('x'), last.get('y'), last.get('color') !== null],
       ['skew_raw_30d_25p_atm_z_63', 'iv_30d_atm', true]);
    eq('apply: no global control or other pane moved', globals(), g0);
    // a preset that recorded NO colour clears it
    c.colorBase = ''; c.xBase = 'iv_30d_atm'; c.xZ = false; await wait(100);
    await addPreset('plain'); c.colorBase = 'rv_30d'; await wait(100);
    btn('plain').click(); await wait(300);
    eq('apply: a preset recorded with no colour clears it', c.colorBase, '');

    // ── delete ──────────────────────────────────────────────────────────
    const n0 = csUrls.length, ax = [c.xBase, c.yBase, c.colorBase];
    btn(DEF[2]).querySelector('.eq-preset-x').click(); await wait(300);
    eq('delete: removed, the rest in order', labels(), DEF.filter((_, i) => i !== 2).concat(['my raw', 'plain']));
    eq('delete: not applied, scatter untouched', [csUrls.length - n0, c.xBase, c.yBase, c.colorBase], [0].concat(ax));
    btn('plain').querySelector('.eq-preset-x').click(); await wait(200);
    eq('delete: deleting the lit preset unlights it', c.activePreset, '');

    // ── save S1, then an empty S2 ───────────────────────────────────────
    c.structureName = 'S1'; await c.saveStructure(); await wait(300);
    const s1 = posts[posts.length - 1].scatter_presets.map(p => p.label);
    eq('save: the collection is sent, in order', s1, DEF.filter((_, i) => i !== 2).concat(['my raw']));
    eq('save: no longer unsaved', c.presetsDirty, false);
    c.clearStructure(); await wait(400);
    eq('neutral page: the defaults again', labels(), DEF);
    while (c.presets.length) document.querySelector('.eq-presets .eq-preset-x').click(), await wait(60);
    c.structureName = 'S2'; await c.saveStructure(); await wait(300);
    eq('save: an empty collection is sent as []', posts[posts.length - 1].scatter_presets, []);

    // ── switching ───────────────────────────────────────────────────────
    const S = name => c.structures.find(s => s.name === name);
    const g1 = JSON.stringify([c.date, c.snapshot, c.zWindow, c.histWindow, c.excludeExtrap, c.selectedTicker]);
    c.applyStructure(S('S1')); await wait(500);
    eq('switch: S1 restores its own collection', labels(), s1);
    c.applyStructure(S('S2')); await wait(500);
    eq('switch: S2 is empty', labels(), []);
    c.applyStructure(S('Old')); await wait(500);
    eq('switch: a structure saved before collections reads the defaults', labels(), DEF);
    c.applyStructure(S('Put Ratio')); await wait(500);
    eq('switch: a built-in reads the defaults', labels(), DEF);
    eq('switch: structures leave date / snapshot / Z / History / extrapolation / ticker',
       JSON.stringify([c.date, c.snapshot, c.zWindow, c.histWindow, c.excludeExtrap, c.selectedTicker]), g1);

    // ── copying ─────────────────────────────────────────────────────────
    c.duplicateStructure(S('S1')); await wait(500);
    eq('copy: the copy starts with S1\'s collection', labels(), s1);
    btn('my raw').querySelector('.eq-preset-x').click(); await wait(200);
    eq('copy: editing the copy leaves S1 alone', S('S1').scatter_presets.map(p => p.label), s1);
    c.structureName = 'S1 copy'; await c.saveStructure(); await wait(300);
    eq('copy: saved independently', [S('S1 copy').scatter_presets.length, S('S1').scatter_presets.length],
       [s1.length - 1, s1.length]);

    // ── layout ──────────────────────────────────────────────────────────
    eq('layout: the top row still has its resize handles',
       document.querySelector('.eq-rz[data-rz="universe"] > .eq-rz-row') !== null
       && document.querySelectorAll('.eq-rz[data-rz="universe"] > .eq-rz-col').length === 1, true);
    for (let i = 0; i < 14; i++) await addPreset('a longer preset name ' + i);
    const box = document.querySelector('.eq-presets'), sec = box.closest('.eq-section');
    eq('layout: a long collection wraps inside the panel',
       box.getBoundingClientRect().height > 60 && box.scrollWidth <= box.clientWidth + 1
       && [...box.children].every(ch => ch.getBoundingClientRect().right <= sec.getBoundingClientRect().right + 1), true);

    sessionStorage.setItem('eqsp.step', '2');
    sessionStorage.setItem('eqsp.out', JSON.stringify(out));
    sessionStorage.setItem('eqsp.s1', JSON.stringify(s1));
    location.reload();
  }

  async function pass2() {
    out.push(...JSON.parse(sessionStorage.getItem('eqsp.out') || '[]'));
    const s1 = JSON.parse(sessionStorage.getItem('eqsp.s1'));
    await boot();
    const c = C();
    eq('reload: the neutral page shows the defaults', labels(), DEF);
    const S = name => c.structures.find(s => s.name === name);
    c.applyStructure(S('S2')); await wait(500);
    eq('reload: S2 still empty', labels(), []);
    c.applyStructure(S('S1')); await wait(500);
    eq('reload: S1 still its own', labels(), s1);
    btn('my raw').click(); await wait(400);
    eq('reload: S1\'s preset still applies', [c.xBase, c.xZ, c.yBase, c.colorBase],
       ['skew_raw_30d_25p_atm', true, 'iv_30d_atm', 'rv_30d']);
    sessionStorage.clear();
    for (let k = __errs.length - 1; k >= 0; k--) if (KNOWN.test(__errs[k])) __errs.splice(k, 1);
    report();
  }

  document.addEventListener('alpine:initialized', () => setTimeout(async () => {
    try {
      if (sessionStorage.getItem('eqsp.step') === '2') await pass2();
      else await pass1();
    } catch (e) {
      out.push(`FAIL|driver threw|${String(e && e.stack).replace(/\n/g, ' ')}|nothing`);
      for (let k = __errs.length - 1; k >= 0; k--) if (KNOWN.test(__errs[k])) __errs.splice(k, 1);
      report();
    }
  }, 50));
})();
</script>
"""


def main() -> int:
    sys.stdout.reconfigure(errors="backslashreplace")
    browser = next((p for p in hn.eqp.EDGE if Path(p).exists()), None)
    if browser is None:
        print("SKIPPED: check_eq_scatter_presets_ui -- no Edge/Chromium on this host")
        return EXIT_SKIPPED
    pay = hn.eqp.payloads()
    html = hn.render("equity_iv.html", hn.COMMON + f"<script>const PAY = {json.dumps(pay)};</script>" + DRIVER)
    n, f = hn.drive(browser, html, "equity_scatter_presets")
    print(f"cross-section presets UI: {n} assertions, failures: {f}")
    return 1 if f else 0


if __name__ == "__main__":
    sys.exit(main())
