"""Gate: raw / relative skew as the Equity IV page SHOWS them.

The pipeline stores raw skew as a vol_decimal (0.0378) and relative skew as a
decimal ratio (0.0543). The page shows them as vol points and as a percentage,
labels them for people ("30d · 25P − ATM"), centres relative skew on ZERO (a
ratio otherwise pivots at 1), and takes a scanner threshold in the units it
shows -- while the wire, presets and saved structures keep the STORED value,
so nothing saved before this changed meaning.

Every one of those is a client-side rule a server test cannot see, so this
drives the SHIPPED static/js/equity_iv.js in node against the real catalog
(app/metrics_config.py plus the router's own virtual entries) and asserts:

  labels     every skew_raw / skew_rel / skew entry, base and z, is labelled
             and none shows its column name; other families are untouched
  units      display units per family; z forms stay z; formatted values
             match the user's worked example (73.40 / 69.62)
  pivot      relative and raw skew pivot at 0, term ratios still at 1
  filters    typed in display units, SENT in stored units, chip shows what was
             typed; z thresholds and every other family pass through as typed;
             a preset's stored value comes back as its display value and is
             saved back unchanged
  pickers    family order puts Raw, Relative, Slope first without reordering
             `families` itself (fallbacks read families[0])
  unusual    the family filter's request parameter

Exit 0 = every assertion held. Needs node; without it the gate SKIPS.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.metrics_config import BASE_COLUMNS, Z_COLUMNS  # noqa: E402
from app.routers.equity_iv import _add_virtual  # noqa: E402

JS = ROOT / "static" / "js" / "equity_iv.js"
EXIT_SKIPPED = 3

HARNESS = r"""
const fs = require('fs'), vm = require('vm');
let comp = null;
const sb = {
  console: {log(){},warn(){},error(){}},
  document: { addEventListener: (e,f) => { if (e === 'alpine:init') f(); },
              getElementById: () => null, querySelector: () => null,
              querySelectorAll: () => [], createElement: () => ({style:{}}),
              documentElement: { style: { setProperty(){} } } },
  Alpine: { data: (n,f) => { if (!comp) { try { comp = f(); } catch(e){} } },
            store: () => ({}), magic: () => {}, directive: () => {} },
  fetch: (u) => { sb.__urls.push(String(u));
    return Promise.resolve({ ok:true, headers: { get: () => 'application/json' },
      json: async () => ({ rows: [], n_rows: 0, cards: [] }),
      text: async () => '{}' }); },
  localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
  Chart: function(){ return {destroy(){}, update(){}}; },
  URLSearchParams, setTimeout, clearTimeout, setInterval, clearInterval,
  requestAnimationFrame: () => 0,
};
sb.__urls = [];
sb.window = sb; sb.globalThis = sb; sb.self = sb;
vm.createContext(sb);
try { vm.runInContext(fs.readFileSync(process.argv[2],'utf8'), sb, {filename:'eq'}); }
catch (e) { console.log(JSON.stringify({fatal: String(e)})); process.exit(0); }
if (!comp) { console.log(JSON.stringify({fatal: 'no component'})); process.exit(0); }

const P = JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
comp.byCol = P.byCol;
comp.families = P.families.slice();
const byFam = {};
for (const m of Object.values(P.byCol)) if (m.form === 'base') (byFam[m.family] = byFam[m.family] || []).push(m);
comp.baseByFamily = byFam;
const zb = {};
for (const m of Object.values(P.byCol)) if (m.form === 'z_63' && m.base_column) zb[m.base_column] = true;
comp.zBases = zb;
comp.zWindow = 63;
comp.pageTenor = 30;
comp.aliases = {}; comp.pairFamilies = []; comp.pairForTenor = {};

const fails = [];
let n = 0;
const eq = (what, got, want) => { n++; if (got !== want) fails.push(`${what}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`); };

// labels: every skew-family entry, no column name shown
const SK = ['skew_raw', 'skew_rel', 'skew'];
let labelled = 0;
for (const m of Object.values(P.byCol)) {
  const lab = comp.metricLabel(m.column_name);
  if (SK.includes(m.family)) {
    labelled++;
    n++;
    if (lab === m.column_name || lab.includes('_')) fails.push(`unlabelled ${m.column_name}: ${lab}`);
  } else {
    eq(`other family keeps its name ${m.column_name}`, lab, m.column_name);
  }
}
eq('labelled count', labelled, P.nSkew);
for (const [col, want] of P.labels) eq(`label ${col}`, comp.metricLabel(col), want);

// units
for (const [col, want] of P.units) eq(`units ${col}`, comp.unitsOf(col), want);
eq('fmt raw', comp.fmt(0.7340 - 0.6962, comp.unitsOf('skew_raw_30d_25p_atm')), '+3.78 vol pts');
eq('fmt rel', comp.fmt(0.7340 / 0.6962 - 1, comp.unitsOf('skew_rel_30d_25p_atm')), '+5.43%');
eq('fmt raw negative', comp.fmt(-0.0121, 'vol_pts'), '-1.21 vol pts');
eq('fmtShort raw', comp.fmtShort(0.0378, 'vol_pts'), '3.8pt');
eq('fmtShort rel', comp.fmtShort(0.0543, 'ratio_pct'), '5.4%');
eq('fmt iv unchanged', comp.fmt(0.6962, comp.unitsOf('iv_30d_atm')), '69.62%');
eq('dispUnits of a card (no form)', comp.dispUnits({family: 'skew_rel', units: 'ratio'}), 'ratio_pct');

// pivot
eq('pivot rel', comp.pivotFor('skew_rel_30d_25p_atm'), 0);
eq('pivot raw', comp.pivotFor('skew_raw_30d_10p_10c'), 0);
eq('pivot term ratio still 1', comp.pivotFor('term_ratio_30d_90d'), 1);

// filters: typed in display units, sent stored
const commit = (base, val, z, op) => {
  comp.filtBase = base; comp.filtVal = val; comp.filtZ = !!z; comp.filtOp = op || 'gt';
  comp.scanFilters = [];
  comp.date = null;                 // loadScanner returns early
  comp.commitFilter();
  return comp.scanFilters[0];
};
let f = commit('skew_raw_30d_25p_atm', '3.5');
eq('raw stored', f.v, '0.035');
eq('raw chip', comp.filterText(f), 'raw skew · 30d · 25P − ATM gt 3.5 vol pts');
f = commit('skew_rel_30d_25p_25c', '5.43');
eq('rel stored', f.v, '0.0543');
eq('rel chip', comp.filterText(f), 'relative skew · 30d · 25P / 25C − 1 gt 5.43%');
f = commit('skew_raw_30d_25p_25c', '-2');
eq('virtual raw stored', f.v, '-0.02');
f = commit('skew_raw_30d_25p_atm', '1.5', true);
eq('z threshold unconverted', f.v, '1.5');
eq('z filter column', comp.resolveCol(f), 'skew_raw_30d_25p_atm_z_63');
f = commit('iv_30d_atm', '0.3');
eq('other family unconverted', f.v, '0.3');
eq('other family chip', comp.filterText(f), 'iv_30d_atm gt 0.3');
f = commit('skew_30d_25p_atm', '0.2');
eq('slope unconverted', f.v, '0.2');
f = commit('skew_raw_30d_25p_atm', '', false, 'notnull');
eq('notnull empty', f.v, '');
comp.filtBase = 'skew_raw_30d_25p_atm'; comp.filtZ = false;
eq('hint raw', comp.filterUnitHint(), 'vol pts (3.5 = 3.5 vol pts)');
comp.filtBase = 'skew_rel_30d_25p_atm';
eq('hint rel', comp.filterUnitHint(), '% (5 = 5%)');
comp.filtBase = 'iv_30d_atm';
eq('hint other', comp.filterUnitHint(), '');
comp.filtBase = 'skew_rel_30d_25p_atm'; comp.filtZ = true;
eq('hint z', comp.filterUnitHint(), '');

// the wire carries the stored value
comp.scanFilters = [{ b: 'skew_raw_30d_25p_atm', w: 'val', op: 'gt', v: '0.035' }];
comp.scanCols = [{ b: 'skew_raw_30d_25p_atm', w: 'val', lock: false }];
comp.date = '2026-12-29'; comp.snapshot = '1545'; comp.catError = '';
sb.__urls = [];
comp.loadScanner();
const u = decodeURIComponent(sb.__urls[0] || '');
eq('wire stored', u.includes('filter=skew_raw_30d_25p_atm:gt:0.035'), true);

// a saved preset: stored value in, display on the chip, stored value back out
comp.applyStructure = comp.applyStructure.bind(comp);
comp.reloadAll = () => {};
comp.applyStructure({ tenor: 30, key: 'k', name: 'n',
  scanner_filters: [{ b: 'skew_rel_30d_10p_10c', op: 'lt', v: '0.25' },
                    { b: 'iv_30d_atm', op: 'gt', v: '0.4' }] });
eq('preset chip rel', comp.filterText(comp.scanFilters[0]), 'relative skew · 30d · 10P / 10C − 1 lt 25%');
eq('preset chip other', comp.filterText(comp.scanFilters[1]), 'iv_30d_atm gt 0.4');
const body = comp.currentStructureBody();
eq('saved back stored rel', body.scanner_filters[0].v, '0.25');
eq('saved back stored other', body.scanner_filters[1].v, '0.4');

// pickers
const opts = comp.familyOptions();
const shown = opts.map(f => comp.famLabel(f));
eq('family order is alphabetical by label', shown.join('|'), shown.slice().sort((a, b) => a.localeCompare(b)).join('|'));
eq('family labels are lower case', shown.every(l => l === l.toLowerCase()), true);
eq('family options complete', opts.length, P.families.length);
eq('families untouched', comp.families.join(','), P.families.join(','));
eq('famLabel raw', comp.famLabel('skew_raw'), 'raw skew');
eq('famLabel rel', comp.famLabel('skew_rel'), 'relative skew');
eq('famLabel slope', comp.famLabel('skew'), 'skew slope');
eq('famLabel other', comp.famLabel('risk_reversal'), 'risk_reversal');

// family follows metric: the shipped defaults, then programmatic changes
comp.serFam = 'skew'; comp.serBase = 'iv_30d_atm';            // the shipped drift
comp.xFam = 'realized_vol'; comp.xBase = 'skew_raw_30d_25p_atm';
comp.railFam = 'skew'; comp.railBase = 'skew_rel_30d_10p_10c';
comp.syncFamilies();
eq('sync ser', comp.serFam, 'level_iv');
eq('sync ser keeps the metric', comp.serBase, 'iv_30d_atm');
eq('sync x', comp.xFam, 'skew_raw');
eq('sync rail', comp.railFam, 'skew_rel');
const pairsOk = P.pairs.every(([f, b]) => !comp.byCol[comp[b]] || comp[f] === comp.byCol[comp[b]].family);
eq('every picker pair agrees after sync', pairsOk, true);

// the surface grid: views, precision, units, centring, the z window
const GV = comp.gridViews.map(v => v.k).join(',');
eq('grid views', GV, 'iv,iv_minus_atm,iv_rel_atm,z_iv,z_iv_minus_atm,z_iv_rel_atm,chg_1d,chg_5d');
eq('grid view labels lower case', comp.gridViews.every(v => v.label === v.label.toLowerCase()), true);
eq('grid default view kept', comp.gridView, 'iv_minus_atm');
const G = (view, v) => { comp.gridView = view; return comp.gridText({ v }); };
eq('grid iv 2dp', G('iv', 0.7340), '73.40');
eq('grid raw 2dp signed', G('iv_minus_atm', 0.0378), '+3.78');
eq('grid raw negative', G('iv_minus_atm', -0.0121), '-1.21');
eq('grid raw rounded zero', G('iv_minus_atm', -0.00001), '0.00');
eq('grid rel 2dp signed', G('iv_rel_atm', 0.7340 / 0.6962 - 1), '+5.43');
eq('grid z 2dp signed', G('z_iv_minus_atm', 2.1349), '+2.13');
eq('grid z negative', G('z_iv', -1.236), '-1.24');
eq('grid z rel', G('z_iv_rel_atm', 0.5), '+0.50');
eq('grid 1d change unchanged (1dp vol pts)', G('chg_1d', 0.0123), '1.2');
eq('grid 5d change unchanged', G('chg_5d', -0.0456), '-4.6');
eq('grid null blank', G('iv', null), '');
const U = view => { comp.gridView = view; return comp.gridUnits(); };
eq('grid units', ['iv', 'iv_minus_atm', 'iv_rel_atm', 'z_iv', 'chg_1d'].map(U).join('|'), '%|vol pts|%|σ|vol pts');
comp.zWindow = 252;
comp.grid = { basis: { spine_from: '2025-12-01', spine_to: '2026-12-28', min_obs: 63 }, cells: [] };
comp.gridView = 'z_iv_rel_atm';
eq('grid heading z', comp.gridHeading(), 'z relative skew · z-score · last 252 daily (15:45) rows 2025-12-01 → 2026-12-28, ≥ 63 valid');
comp.gridView = 'iv_minus_atm';
eq('grid heading raw', comp.gridHeading(), 'raw skew · node iv − forward atm iv, vol pts');
comp.gridView = 'iv';
eq('grid heading iv', comp.gridHeading(), 'iv · implied vol, %');
// colour: every signed view is centred on zero (symmetric range); iv is a level
comp.grid = { cells: [{ v: 0.05 }, { v: -0.01 }, { v: 0.02 }] };
for (const view of ['iv_minus_atm', 'iv_rel_atm', 'z_iv', 'z_iv_minus_atm', 'z_iv_rel_atm']) {
  comp.gridView = view;
  const [lo, hi] = comp.gridRange();
  eq(`grid ${view} range centred on zero`, lo === -hi && hi === 0.05, true);
}
comp.gridView = 'iv_minus_atm';
eq('grid positive is blue', comp.gridStyle({ v: 0.02 }).includes('52, 152, 219') || comp.gridStyle({ v: 0.02 }).includes('52,152,219'), true);
eq('grid negative is pink', comp.gridStyle({ v: -0.01 }).includes('232, 67, 147') || comp.gridStyle({ v: -0.01 }).includes('232,67,147'), true);
comp.gridView = 'iv';
const [ilo, ihi] = comp.gridRange();
eq('grid iv range is its own low..high', [ilo, ihi].join(','), '-0.01,0.05');
// the request carries the Z window, and the History window separately
comp.selectedTicker = 'ADBE'; comp.histWindow = '3m'; comp.zWindow = 252; comp.gridView = 'z_iv';
sb.__urls = [];
comp.loadGrid();
const gu = sb.__urls[0] || '';
eq('grid request carries z_window', gu.includes('z_window=252'), true);
eq('grid request carries the history window apart', gu.includes('window=3m'), true);
// the tooltip names a skew cell's ATM-proxy flag
comp.gridView = 'iv_rel_atm';
const tt = comp.gridTitle({ dte: 30, put_delta: 25, v: 0.05, iv: 0.3, atm_iv: 0.28, strike: 100,
                            extrap: true, extrap_node: false, extrap_atm: true });
eq('grid tooltip names the ATM proxy', tt.includes('the ATM anchor (its 50-delta proxy)'), true);
comp.gridView = 'z_iv';
const tz = comp.gridTitle({ dte: 30, put_delta: 25, v: 1.2, iv: 0.3, atm_iv: 0.28, n: 240,
                            extrap: false, extrap_node: false, extrap_atm: true });
eq('grid z tooltip gives n valid', tz.includes('240 valid of the last 252 daily rows'), true);
eq('grid iv cell does not cite the ATM proxy', tz.includes('ATM anchor'), false);
comp.zWindow = 63;

// the skew curve and term panels: measure, units, labels, requests
eq('curve default measure iv', comp.cbMeasure, 'iv');
eq('term default view iv', comp.termView(), 'term');
comp.cb = {};
const CU = [];
for (const m of ['iv', 'raw', 'rel']) { comp.cbMeasure = m; CU.push(comp.cbUnits('skew') + '|' + comp.cbYLabel('skew')); }
eq('curve units + y labels', CU.join(' / '),
   'vol_decimal|iv, % / vol_pts|raw skew · node iv − forward atm iv, vol pts / ratio_pct|relative skew · node iv / forward atm iv − 1, %');
eq('curve x label no longer calls it a slope', comp.cbXLabel('skew_term'), 'tenor (days)');
eq('curve tooltip iv 2dp', comp.fmt(0.7340, 'vol_decimal'), '73.40%');
eq('curve tooltip raw 2dp', comp.fmt(0.0378, 'vol_pts'), '+3.78 vol pts');
eq('curve tooltip rel 2dp', comp.fmt(0.0543, 'ratio_pct'), '+5.43%');
comp.cb = { skew: { measure: 'rel', band: [{ n: 250 }], axis: { dte: 30 } },
            skew_term: { measure: 'rel', band: [{ n: 250 }], axis: { wing: 25 } } };
eq('curve subtitle rel', comp.cbSubtitle('skew'), '30d · relative skew · band from 250 prior sessions');
eq('term subtitle rel', comp.cbSubtitle('skew_term'), '25Δ put / ATM − 1 · band from 250 prior sessions');
comp.cb.skew_term.measure = 'raw';
eq('term subtitle raw', comp.cbSubtitle('skew_term'), '25Δ put − ATM · band from 250 prior sessions');
eq('the server echo decides the units', comp.cbUnits('skew'), 'ratio_pct');
comp.cb = {};
comp.selectedTicker = 'ADBE'; comp.cbMeasure = 'iv';
sb.__urls = [];
comp.setCbMeasure('raw');
eq('curve request carries measure', decodeURIComponent(sb.__urls[0] || '').includes('kind=skew') && (sb.__urls[0] || '').includes('measure=raw'), true);
comp.termKind = 'term'; comp.termMeasure = 'raw';
sb.__urls = [];
comp.setTermView('rel');
eq('term view rel', [comp.termKind, comp.termMeasure, comp.termView()].join(','), 'skew_term,rel,rel');
eq('term request carries measure=rel', (sb.__urls[0] || '').includes('kind=skew_term') && (sb.__urls[0] || '').includes('measure=rel'), true);
sb.__urls = [];
comp.setTermView('raw');
eq('term raw <-> rel reloads', (sb.__urls[0] || '').includes('measure=raw') && comp.termView() === 'raw', true);
sb.__urls = [];
comp.setTermView('term');
eq('term iv request has no measure', (sb.__urls[0] || '').includes('kind=term') && !(sb.__urls[0] || '').includes('measure='), true);
eq('fab text names the ATM proxy', comp.cbFabText({ extrap: true, extrap_node: false, extrap_atm: true }, true),
   'fabricated by the smile fit (the ATM anchor (its 50-delta proxy))');
eq('fab text on iv is the node', comp.cbFabText({ extrap: true, extrap_node: true, extrap_atm: true }, false),
   'fabricated by the smile fit (this node)');
comp.cbMeasure = 'iv'; comp.termKind = 'term'; comp.termMeasure = 'raw';

// unusual family filter
comp.unusualFam = '';
eq('unusual all', comp.unusualFamilies(), '');
comp.unusualFam = '__skew';
eq('unusual skew', comp.unusualFamilies(), 'skew_raw,skew_rel,skew');
comp.unusualFam = 'skew_rel';
eq('unusual one', comp.unusualFamilies(), 'skew_rel');
comp.selectedTicker = 'ADBE'; comp.histWindow = '1y'; comp.unusualLimit = 40;
sb.__urls = [];
comp.loadUnusual();
eq('unusual wire', decodeURIComponent(sb.__urls[0] || '').includes('families=skew_rel'), true);
comp.unusualFam = '';
sb.__urls = [];
comp.loadUnusual();
eq('unusual wire all has no families', (sb.__urls[0] || '').includes('families='), false);

console.log(JSON.stringify({n, fails}));
"""

# (column, label) -- the approved formats, one per shape
LABELS = [
    ("skew_raw_30d_25p_atm", "raw skew · 30d · 25P − ATM"),
    ("skew_raw_7d_10p_25p", "raw skew · 7d · 10P − 25P"),
    ("skew_raw_90d_25c_atm", "raw skew · 90d · 25C − ATM"),
    ("skew_raw_14d_10c_atm_z_252", "raw skew · 14d · 10C − ATM ·z252"),
    ("skew_raw_30d_25p_25c", "raw skew · 30d · 25P − 25C"),
    ("skew_raw_60d_10p_10c_z_63", "raw skew · 60d · 10P − 10C ·z63"),
    ("skew_rel_30d_25p_atm", "relative skew · 30d · 25P / ATM − 1"),
    ("skew_rel_21d_10p_10c", "relative skew · 21d · 10P / 10C − 1"),
    ("skew_rel_30d_25p_25c_z_63", "relative skew · 30d · 25P / 25C − 1 ·z63"),
    ("skew_30d_25p_atm", "skew slope · 30d · 25P→ATM"),
    ("skew_30d_atm_25c_z_63", "skew slope · 30d · ATM→25C ·z63"),
    ("rr_30d_25", "rr_30d_25"),
    ("iv_30d_atm", "iv_30d_atm"),
]

PAIRS = [["xFam", "xBase"], ["yFam", "yBase"], ["pickFam", "pickBase"],
         ["filtFam", "filtBase"], ["railFam", "railBase"], ["serFam", "serBase"],
         ["tsFamX", "tsBaseX"], ["tsFamY", "tsBaseY"]]

UNITS = [
    ("skew_raw_30d_25p_atm", "vol_pts"),
    ("skew_raw_30d_25p_25c", "vol_pts"),
    ("skew_rel_30d_25p_atm", "ratio_pct"),
    ("skew_raw_30d_25p_atm_z_63", "z_score"),
    ("skew_rel_30d_10p_10c_z_252", "z_score"),
    ("skew_raw_30d_25p_25c_z_63", "z_score"),
    ("skew_30d_25p_atm", "vol_per_log_strike"),
    ("iv_30d_atm", "vol_decimal"),
    ("rr_30d_25", "vol_decimal"),
    ("term_ratio_30d_90d", "ratio"),
]


def build_by_col():
    by = {}
    for c in list(BASE_COLUMNS) + list(Z_COLUMNS):
        by[c.name] = {"column_name": c.name, "family": c.family, "tenor": c.tenor,
                      "wing": c.wing, "form": c.form, "base_column": c.base,
                      "units": c.units, "description": c.description}
    _add_virtual(by, set())
    return {k: {f: v[f] for f in ("column_name", "family", "tenor", "wing", "form",
                                  "base_column", "units", "description")}
            for k, v in by.items()}


def main() -> int:
    # Labels carry − and ·, which a cp1252 console cannot print; a failure
    # report must never be the thing that crashes.
    sys.stdout.reconfigure(errors="backslashreplace")
    if not shutil.which("node"):
        print("SKIPPED: check_eq_skew_display -- node is not installed")
        return EXIT_SKIPPED
    by = build_by_col()
    for col, _ in LABELS + UNITS:
        if col not in by:
            print(f"  case names {col!r}, absent from the catalog")
            return 1
    families = sorted({m["family"] for m in by.values()})
    with tempfile.TemporaryDirectory() as d:
        hp, pp = os.path.join(d, "h.js"), os.path.join(d, "p.json")
        Path(hp).write_text(HARNESS, encoding="utf-8")
        Path(pp).write_text(json.dumps({"byCol": by, "families": families,
                                        "labels": LABELS, "units": UNITS, "pairs": PAIRS,
                                        "nSkew": sum(1 for m in by.values() if m["family"]
                                                     in ("skew_raw", "skew_rel", "skew"))}),
                            encoding="utf-8")
        r = subprocess.run(["node", hp, str(JS), pp], capture_output=True,
                           text=True, encoding="utf-8", timeout=120)
    lines = (r.stdout or "").strip().splitlines()
    if not lines:
        print("no output from node:", r.stderr[:500])
        return 1
    out = json.loads(lines[-1])
    if "fatal" in out:
        print("FATAL:", out["fatal"])
        return 1
    for f in out["fails"]:
        print("  FAIL", f)
    print(f"skew display assertions: {out['n']}, failed: {len(out['fails'])}")
    return 1 if out["fails"] else 0


if __name__ == "__main__":
    sys.exit(main())
