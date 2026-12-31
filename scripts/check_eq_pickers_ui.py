"""Equity IV page: family/metric pickers and the scatter tooltip, in headless Edge.

The shipped template and page JS, served a REAL /catalog (the router's own
handler over the catalog built from app/metrics_config.py plus the virtual
raw put/call entries) and the real built-in structures; every other request
is stubbed in the browser.

What it asks, as a person would:

  pickers   For EVERY family/metric pair on the page (scatter x/y, scanner
            add-column and filter, rails, history, path x/y): the family the
            select SHOWS is the family of the metric the metric select SHOWS,
            which is the metric the page queries, and the metric list is that
            family's. Checked on load (including the shipped default that
            paired family `skew` with iv_30d_atm), on pickers that only render
            later (scanner open, filter draft, a ticker selected), after a
            built-in preset, after a tenor change, after a metric set in code,
            and after a family picked by hand.
  order     Family options alphabetical by what they show, all lower case.
  tooltip   Hovering a cluster of three dots titles it "3 tickers" and gives
            EACH section its own ticker heading, matched to that ticker's own
            rows (its spot); a single dot keeps its ticker as the title and
            no heading.

No Edge: SKIP, not PASS.
"""
from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXIT_SKIPPED = 3
EDGE = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "/usr/bin/microsoft-edge", "/usr/bin/chromium", "/usr/bin/google-chrome"]


def payloads() -> dict:
    import app.routers.equity_iv as eiv
    from app.metrics_config import BASE_COLUMNS, Z_COLUMNS
    from app.equity_presets import (BUILTIN_STRUCTURES, COLUMN_ALIASES,
                                    PAIR_FAMILIES, PAIR_FOR_TENOR, resolve_preset,
                                    default_scatter_presets)
    by = {}
    for c in list(BASE_COLUMNS) + list(Z_COLUMNS):
        by[c.name] = {"column_name": c.name, "family": c.family, "tenor": c.tenor,
                      "wing": c.wing, "form": c.form, "base_column": c.base,
                      "units": c.units, "description": c.description,
                      "formula": c.formula, "extrap_flags": []}
    eiv._add_virtual(by, set())
    eiv._catalog_cache = {"by_col": by, "extrap_cols": set(),
                          "live_metric_cols": set(by)}
    catalog = asyncio.run(eiv.catalog(pool=object()))
    structures = {"structures": [resolve_preset(by, dict(p, builtin=True))
                                 for p in BUILTIN_STRUCTURES],
                  "aliases": COLUMN_ALIASES, "pair_families": sorted(PAIR_FAMILIES),
                  "pair_for_tenor": {str(k): list(v) for k, v in PAIR_FOR_TENOR.items()},
                  "default_scatter_presets": default_scatter_presets()}
    return {"catalog": json.loads(json.dumps(catalog, default=str)),
            "structures": json.loads(json.dumps(structures, default=str))}


DRIVER = r"""
<script>
(function () {
  const errs = [];
  window.addEventListener('error', e => errs.push('onerror: ' + e.message));
  const ce = console.error.bind(console);
  console.error = (...a) => { errs.push('console.error: ' + a.map(String).join(' ')); ce(...a); };
  const byCol = {};
  for (const m of PAY.catalog.metrics) byCol[m.column_name] = m;
  // Three tickers on ONE spot (the cluster), three apart. Spot is unique per
  // ticker so a heading can be matched to its own section's rows.
  const PTS = [
    { ticker: 'AAA', x: 0.5, y: 0.5, spot: 101.11 }, { ticker: 'BBB', x: 0.5, y: 0.5, spot: 202.22 },
    { ticker: 'CCC', x: 0.5, y: 0.5, spot: 303.33 }, { ticker: 'DDD', x: -1.5, y: 1.5, spot: 404.44 },
    { ticker: 'EEE', x: 1.8, y: -1.2, spot: 505.55 }, { ticker: 'FFF', x: -0.4, y: -0.9, spot: 606.66 },
  ].map(p => ({ ...p, size: 10, extrap_rate: 0.05, x_extrap: false, y_extrap: false, source: 'live' }));
  window.fetch = async (url) => {
    const u = String(url);
    const ok = b => ({ ok: true, status: 200, headers: { get: () => 'application/json' },
                       json: async () => b, text: async () => JSON.stringify(b) });
    if (u.includes('/equity-iv/catalog')) return ok(PAY.catalog);
    if (u.includes('/equity-iv/structures')) return ok(PAY.structures);
    if (u.includes('/equity-iv/calendar')) return ok({ dates: [{ date: '2026-12-29', snapshots: ['1545', '1555'] }] });
    if (u.includes('/equity-iv/cross-section')) {
      const q = new URL(u, 'http://x').searchParams;
      const meta = c => byCol[c] || { column_name: c, units: 'ratio' };
      return ok({ date: '2026-12-29', snapshot: '1555', x: meta(q.get('x')), y: meta(q.get('y')),
                  size: null, color: null, points: PTS, n_points: PTS.length });
    }
    if (u.includes('/equity-iv/sticky-strike')) {
      const ks = [80, 85, 90, 95, 100, 105, 110, 115, 120];
      const smile = (k, s) => ({ strike: k, iv: 0.3 + Math.abs(k - 100) * 0.002 + s });
      return ok({ ticker: 'AAA', date: '2026-12-29', prev_date: '2026-12-26', dte: 30, spot_return: 0.012,
                  today: ks.map(k => smile(k, 0)), prev: ks.map(k => smile(k, 0.01)),
                  shifted: ks.map(k => smile(k + 1, 0.01)),
                  residual: ks.map(k => ({ strike: k, v: (k - 100) * 0.0004 })), n_out_of_domain: 0 });
    }
    if (u.includes('/equity-iv/curve-band')) {
      const q = new URL(u, 'http://x').searchParams;
      const kind = q.get('kind'), meas = q.get('measure') || (kind === 'skew_term' ? 'raw' : 'iv');
      const xs = kind === 'skew' ? [10, 25, 50, 75, 90] : [7, 14, 30, 60];
      const base = meas === 'iv' ? 0.3 : meas === 'raw' ? 0.02 : 0.08;
      const band = xs.map(x => ({ x, p5: base - 0.03, p25: base - 0.01, p50: base, p75: base + 0.01,
                                  p95: base + 0.03, n: 250, ...(kind === 'term' ? { series: 25 } : {}) }));
      const today = xs.map((x, i) => ({ x, v: base + (i - 2) * 0.01, extrap: i === 1,
                                        extrap_node: false, extrap_atm: i === 1,
                                        ...(kind === 'term' ? { series: 25 } : {}) }));
      return ok({ kind, measure: meas, window: '1y',
                  axis: kind === 'skew' ? { label: 'put_delta', dte: 30 }
                      : kind === 'term' ? { label: 'dte', deltas: [25] } : { label: 'dte', wing: 25 },
                  today, band, atm_today: [], atm_band: [],
                  available: { dtes: [7, 14, 30, 60], deltas: [10, 25, 50, 75, 90] } });
    }
    return ok({ error: 'stubbed' });
  };
  const out = [];
  const eq = (name, got, want) => out.push(`${JSON.stringify(got) === JSON.stringify(want) ? 'ok' : 'FAIL'}|${name}|${JSON.stringify(got)}|${JSON.stringify(want)}`);
  const wait = ms => new Promise(r => setTimeout(r, ms));
  const $$ = s => [...document.querySelectorAll(s)];
  const PAIRS = [['xFam', 'xBase'], ['yFam', 'yBase'], ['pickFam', 'pickBase'], ['filtFam', 'filtBase'],
                 ['railFam', 'railBase'], ['serFam', 'serBase'], ['tsFamX', 'tsBaseX'], ['tsFamY', 'tsBaseY']];
  const sel = v => $$('select').find(s => s.getAttribute('x-model') === v);

  function checkPairs(when, need) {
    const c = Alpine.$data(document.body);
    for (const [f, b] of PAIRS) {
      const fs = sel(f), bs = sel(b);
      if (!fs || !bs) { if (need.includes(f)) eq(`${when}: ${f} picker rendered`, false, true); continue; }
      const m = c.byCol[c[b]];
      eq(`${when}: ${f} shows the family of ${b}`, [fs.value, bs.value],
         [m ? m.family : '(unknown metric)', c[b]]);
      eq(`${when}: ${f} state agrees`, c[f], m ? m.family : c[f]);
      const listed = [...bs.options].map(o => o.value);
      const want = c.metricsFor(c[f]).map(x => x.column_name);
      eq(`${when}: ${b} lists ${f}'s metrics`, listed.join(',') === want.join(',') && want.length > 0, true);
    }
  }

  async function run() {
    for (let i = 0; i < 100 && !(Alpine.$data(document.body).byCol || {}).iv_30d_atm; i++) await wait(50);
    await wait(400);
    const c = Alpine.$data(document.body);

    // ── order and case ──────────────────────────────────────────────────
    const shown = [...sel('xFam').options].map(o => o.textContent.trim());
    eq('family options alphabetical', shown.join('|'), shown.slice().sort((a, b) => a.localeCompare(b)).join('|'));
    eq('family options lower case', shown.every(t => t === t.toLowerCase()), true);
    eq('skew families named in words', ['raw skew', 'relative skew', 'skew slope'].every(t => shown.includes(t)), true);
    eq('metric labels carry the family',
       [...sel('xBase').options].find(o => o.value === c.xBase).textContent.trim(), 'skew slope · 30d · 25P→ATM');

    // ── on load ─────────────────────────────────────────────────────────
    checkPairs('load', ['xFam', 'yFam']);
    // ── pickers that render later ──────────────────────────────────────
    c.scanOpen = true; await wait(200);
    c.addScanFilter(); await wait(200);
    c.selectTicker('AAA'); await wait(1200);
    checkPairs('late render', PAIRS.map(p => p[0]));
    eq('history picker no longer opens on skew/iv_30d_atm', [c.serFam, c.serBase], ['level_iv', 'iv_30d_atm']);

    // ── a built-in preset ───────────────────────────────────────────────
    const s = c.structures[0];
    c.applyStructure(s); await wait(600);
    checkPairs('preset', ['xFam']);
    eq('preset scatter x kept', c.xBase, s.scatter_x.b);

    // ── a tenor change ─────────────────────────────────────────────────
    c.setPageTenor(60); await wait(600);
    checkPairs('tenor 60', ['xFam']);

    // ── metrics set in code, across families ───────────────────────────
    c.serBase = 'skew_raw_30d_25p_25c'; c.railBase = 'rr_30d_25';
    c.xBase = 'skew_rel_30d_10p_10c'; c.tsBaseY = 'iv_7d_atm';
    await wait(400);
    checkPairs('set in code', ['serFam', 'railFam', 'xFam', 'tsFamY']);

    // ── a family picked by hand ─────────────────────────────────────────
    const fx = sel('xFam');
    fx.value = 'skew_raw'; fx.dispatchEvent(new Event('change', { bubbles: true }));
    await wait(600);
    checkPairs('picked by hand', ['xFam']);
    eq('picking a family selects its first metric', c.xBase, c.firstMetric('skew_raw'));

    // ── the skew curve / term panels, drawn ─────────────────────────────
    const curve = async (setter, arg, key, measure, ytitle, zero) => {
      c[setter](arg); await wait(700);
      const ch = EQ_CHARTS[key];
      eq(`${key} ${measure}: drawn`, !!ch, true);
      if (!ch) return;
      // The skew curve names its axes; the Term panel does not (its
      // buttons and tick units say it), so its plot gets the room.
      const titled = key === 'cb-skew';
      eq(`${key} ${measure}: y axis title ${titled ? 'names the measure' : 'removed'}`,
         [ch.options.scales.y.title.display, titled ? ch.options.scales.y.title.text : null],
         [titled, titled ? ytitle : null]);
      eq(`${key} ${measure}: x axis title ${titled ? 'kept' : 'removed'}`, ch.options.scales.x.title.display, titled);
      eq(`${key} ${measure}: ticks and units still drawn`, ch.options.scales.y.ticks.display !== false
         && ch.scales.y.ticks.length > 0 && ch.options.scales.x.ticks.display !== false, true);
      eq(`${key} ${measure}: zero reference line`, (ch.config.plugins || []).some(p => p.id === 'eqCurveZero'), zero);
      eq(`${key} ${measure}: zero on the axis`, !zero || (ch.scales.y.min <= 0 && ch.scales.y.max >= 0), true);
      eq(`${key} ${measure}: chart text 12 / 13 / 13`, [ch.options.scales.y.ticks.font.size,
         ch.options.scales.y.title.font.size, ch.options.plugins.tooltip.bodyFont.size,
         ch.options.plugins.legend.labels.font.size], [12, 13, 13, 12]);
      if (!titled) {
        // The freed room is the plot's: put the titles back for a moment and
        // the plot must get smaller in both directions.
        const pw = ch.chartArea.right - ch.chartArea.left, ph = ch.chartArea.bottom - ch.chartArea.top;
        ch.options.scales.x.title.display = true; ch.options.scales.y.title.display = true;
        ch.update('none');
        const tw = ch.chartArea.right - ch.chartArea.left, tH = ch.chartArea.bottom - ch.chartArea.top;
        ch.options.scales.x.title.display = false; ch.options.scales.y.title.display = false;
        ch.update('none');
        eq(`${key} ${measure}: plot reclaims the title space`, pw > tw + 8 && ph > tH + 8, true);
      }
    };
    await curve('setCbMeasure', 'raw', 'cb-skew', 'raw', 'raw skew · node iv − forward atm iv, vol pts', true);
    await curve('setCbMeasure', 'rel', 'cb-skew', 'rel', 'relative skew · node iv / forward atm iv − 1, %', true);
    await curve('setCbMeasure', 'iv', 'cb-skew', 'iv', 'iv, %', false);
    await curve('setTermView', 'rel', 'cb-skew_term', 'rel', 'relative skew · node iv / forward atm iv − 1, %', true);
    await curve('setTermView', 'raw', 'cb-skew_term', 'raw', 'raw skew · node iv − forward atm iv, vol pts', true);
    await curve('setTermView', 'term', 'cb-term', 'iv', 'iv, %', false);
    const st = EQ_CHARTS.sticky;
    if (st) {
      eq('sticky: x axis title removed', st.options.scales.x.title.display, false);
      const ph = st.chartArea.bottom - st.chartArea.top;
      st.options.scales.x.title.display = true; st.update('none');
      const tH = st.chartArea.bottom - st.chartArea.top;
      st.options.scales.x.title.display = false; st.update('none');
      eq('sticky: the plot reclaims the title height', ph > tH + 8, true);
      eq('sticky: strike ticks still drawn', st.scales.x.ticks.length > 0, true);
    } else {
      eq('sticky chart drawn', false, true);
    }
    const btns = [...document.querySelectorAll('.seg-btn')].map(b => b.textContent.trim());
    eq('curve selector buttons present, lower case',
       ['iv', 'raw skew', 'relative skew'].every(t => btns.includes(t)), true);

    // ── the scatter tooltip ─────────────────────────────────────────────
    await wait(400);
    const ch = EQ_CHARTS.scatter;
    eq('scatter drawn', !!ch, true);
    if (ch) {
      // Chart.js throttles pointer events through requestAnimationFrame,
      // which headless virtual time does not run. So the hover goes through
      // the chart's OWN hit test at the dot's pixel (the 'point' mode a
      // real hover uses), and the elements it finds are made active.
      const hover = i => {
        const el = ch.getDatasetMeta(0).data[i];
        const evt = { type: 'mousemove', x: el.x, y: el.y, native: null, chart: ch };
        const hits = ch.getElementsAtEventForMode(evt, ch.options.interaction.mode || 'point',
                                                   { intersect: true }, false);
        ch.tooltip.setActiveElements(hits.map(h => ({ datasetIndex: h.datasetIndex, index: h.index })),
                                     { x: el.x, y: el.y });
      };
      hover(0); await wait(300);
      const t = ch.tooltip;
      eq('cluster title counts the tickers', t.title, ['3 tickers']);
      const secs = (t.body || []).map(b => ({ head: b.before.join(''), rows: b.lines.join('\n') }));
      eq('a section per ticker', secs.length, 3);
      const heads = secs.map(s => (s.head.match(/── (\w+) ──/) || [])[1]);
      eq('each section has its own ticker heading', heads.slice().sort(), ['AAA', 'BBB', 'CCC']);
      const spot = { AAA: '101.11', BBB: '202.22', CCC: '303.33' };
      eq('each heading sits over its own ticker\'s rows',
         secs.every((s, i) => s.rows.includes('spot: ' + spot[heads[i]])), true);
      eq('the existing rows are all still there',
         secs.every(s => /spot: /.test(s.rows) && /chain extrap ≤30d: /.test(s.rows)
                         && s.rows.includes(c.metricLabel(c.xCol()) + ': ')), true);
      hover(3); await wait(300);
      eq('a single dot keeps its ticker as the title', ch.tooltip.title, ['DDD']);
      eq('a single dot has no extra heading', (ch.tooltip.body || []).map(b => b.before.join('')), ['']);
    }
    // KNOWN, and older than this gate: the universe scatter can be rendered
    // twice in one tick (destroy, then create inside $nextTick), and the
    // second create finds the canvas taken. Reported, not hidden -- any other
    // console error fails the gate.
    const KNOWN = /Canvas is already in use\. Chart with ID '\d+' must be destroyed before the canvas with ID 'eq-gscat'/;
    const known = errs.filter(e => KNOWN.test(e));
    if (known.length) out.push(`note|KNOWN pre-existing: eq-gscat double render x${known.length}|x|x`);
    const rest = errs.filter(e => !KNOWN.test(e));
    out.push('errs|' + (rest.length ? rest.join(' ;; ') : 'clean'));
  }
  async function guarded() {
    try { await run(); } catch (e) { out.push(`FAIL|driver threw|${e && e.stack}|nothing`); }
    const pre = document.createElement('pre');
    pre.id = 'report';
    pre.textContent = out.join('\n');
    document.body.appendChild(pre);
  }
  document.addEventListener('alpine:initialized', () => setTimeout(guarded, 50));
})();
</script>
"""


def build_page(pay: dict) -> str:
    import jinja2
    from app.assets import asset

    class _URL:
        hostname = "localhost"; scheme = "http"; path = "/"
        def __str__(self): return "http://localhost/"

    class _Req:
        url = _URL(); headers = {}; query_params = {}; scope = {"type": "http"}

    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(ROOT / "templates")),
                             autoescape=True, keep_trailing_newline=True)
    env.globals["asset"] = asset
    env.globals["live_port"] = 8001
    html = env.get_template("equity_iv.html").render(request=_Req())
    html = html.replace('<script defer src="https://', '<script defer crossorigin="anonymous" src="https://')
    html = html.replace('<script src="https://', '<script crossorigin="anonymous" src="https://')
    html = re.sub(r'<link rel="stylesheet" href=[^>]*css/([a-z_]+\.css)[^>]*>',
                  lambda m: "<style>\n" + (ROOT / "static/css" / m.group(1)).read_text(encoding="utf-8") + "\n</style>",
                  html)
    stub = f"<script>const PAY = {json.dumps(pay)};</script>" + DRIVER
    first = [True]

    def inline(m):
        pre = stub if first[0] else ""
        first[0] = False
        return pre + "<script>\n" + (ROOT / "static/js" / m.group(1)).read_text(encoding="utf-8") + "\n</script>"
    return re.sub(r"<script src=[^>]*?/static/js/([a-z_]+\.js)[^>]*></script>", inline, html)


def main() -> int:
    sys.stdout.reconfigure(errors="backslashreplace")
    browser = next((p for p in EDGE if Path(p).exists()), None)
    if browser is None:
        print("SKIPPED: check_eq_pickers_ui -- no Edge/Chromium on this host")
        return EXIT_SKIPPED
    tmp = ROOT / "scripts" / "_eq_pickers_ui.html"
    tmp.write_text(build_page(payloads()), encoding="utf-8")
    try:
        p = subprocess.run([browser, "--headless=new", "--disable-gpu", "--window-size=1600,1400",
                            "--dump-dom", "--virtual-time-budget=60000", tmp.as_uri()],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240)
    finally:
        tmp.unlink(missing_ok=True)
    m = re.search(r'<pre id="report">(.*?)</pre>', p.stdout, re.S)
    if not m:
        print("  the page never reported —", (p.stdout or "")[-400:].replace("\n", " "))
        return 1
    import html as _html
    fails = n = 0
    for line in _html.unescape(m.group(1)).strip().splitlines():
        parts = line.split("|", 3)
        if parts[0] == "errs":
            if parts[1] != "clean":
                print(f"  FAIL  the console is not clean: {parts[1][:1500]}")
                fails += 1
            continue
        if parts[0] == "note":
            print("  note ", parts[1]); continue
        n += 1
        ok = parts[0] == "ok"
        if not ok:
            print("  FAIL  " + parts[1] + f": {parts[2][:300]} (want {parts[3][:200] if len(parts) > 3 else ''})")
        fails += not ok
    print(f"equity IV pickers UI: {n} assertions, failures: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
