/* ============================================================================
 * Equity IV Analysis — global (cross-sectional) half.
 *
 * Phase 1, item 1: the cross-sectional scatter, the universe distribution
 * histogram, and the scanner table. The ticker half (rows 3-9) loads from a
 * selection made here — clicking a dot or a scanner row already sets
 * selectedTicker, so wiring the lower half is additive.
 *
 * Everything metric-shaped is CATALOG-DRIVEN. equity_metrics_catalog has one
 * row per column (602 of them, 234 base + 368 z), carrying family / tenor /
 * wing / form / units / description. A hardcoded dropdown over that many
 * columns is not maintainable, so the pickers are built from the catalog at
 * load and the server validates every name it is handed against the same
 * table.
 *
 * The metric dropdowns list only BASE columns. A per-axis val/z toggle
 * resolves to `<base>_z_<window>` using the page's z-window control, so
 * flipping 63 <-> 252 re-resolves every axis, scanner column and filter at
 * once instead of leaving a stale mix of windows on screen.
 * ==========================================================================*/

'use strict';

const EQ_BLUE = '#3498db';   // theme --accent: positive / above / rich
const EQ_PINK = '#e84393';   // canonical theme pink: negative / below / fabricated
const EQ_GREY = '#8a8a8a';   // neutral midpoint of the diverging ramp
const EQ_SURF = '#2d2d2d';   // theme --surface, used as the ring between overlapping dots

/* Chart.js instances live OUTSIDE Alpine's reactive proxy. Wrapping Chart
 * internals in a Proxy breaks rendering — the same lesson the other pages on
 * this site already learned. */
const EQ_CHARTS = {
  scatter: null, hist: null, ts0: null, ts1: null, ts2: null,
  // Rows 6-9. The two curve-band kinds share one canvas but are keyed
  // separately so switching the toggle destroys the outgoing chart
  // rather than orphaning it on an element the new one is about to take.
  'cb-skew': null, 'cb-term': null, 'cb-skew_term': null,
  tent: null, sticky: null, tscat: null, svol: null, oi: null,
  // The six universe panels.
  breadth: null, gscat: null, termstate: null, spotb: null, vrpb: null,
};
/* Per-render point metadata the tooltip and the label plugin need, kept off
 * the reactive object for the same reason. */
const EQ_PTS = { scatter: [], hist: [] };

/* Time-series pane count. The spec caps extra panes at 3–4; three is the
 * point past which each pane is too short to read a level off, given the
 * rails sit beside them and the whole row has to fit one screen. */
const EQ_TS_PANES = 3;

/* Series colours. Blue and pink first because they carry the page's meaning;
 * the next two are neutral so they never read as "positive"/"negative" for a
 * metric that has no such direction. */
const EQ_SERIES_COLORS = ['#3498db', '#e84393', '#f0a30a', '#9b8ec4'];

/* The tenors the METRIC layer is built at. Not the same list as the surface's
 * — equity_surface is fitted at 17 tenors — so the surface panels snap a page
 * tenor to their nearest fitted one, while the metric columns must land on one
 * of these exactly or not at all. */
const EQ_TENORS = [7, 14, 21, 30, 60, 90];

/* The spot-vol panel's fixed tenor. It is tenor-agnostic as a PANEL -- it asks
 * "how hard does a down move hit vol in this name", not "at 21 days" -- and
 * 30d is both the conventional reading and the tenor the stored
 * spotvol_beta_1m behind the header chip is built at. Pinning it keeps the two
 * agreeing; following the page tenor would put a 7d beta on the chart beside a
 * 30d one in the header and call both "spot-vol beta". */
const EQ_SPOTVOL_TENOR = 30;

/* The tenor-pair map and the rename alias map are DEFINED in
 * app/equity_presets.py and arrive from /catalog. The retarget ALGORITHM is
 * written once per runtime -- the page cannot round-trip on every tenor click
 * -- but the data it reads is single-sourced, which is the half that actually
 * drifts. scripts/check_tenor_retarget.py asserts the two implementations
 * return the same answer for every case. */
const EQ_PAIR_RE = /_(\d+)d_(\d+)d/;

/* Per-column z window. 'val' is the raw column; 63 and 252 are the stored z
 * windows. Held per column rather than page-wide because the DISAGREEMENT
 * between the two windows is the reading: a name stretched on both is at an
 * extreme, a name stretched on one and flat on the other is in a regime
 * shift, and a page-level toggle can only show one of those at a time. */
const EQ_WINDOWS = ['val', 63, 252];

/* The NEUTRAL default scanner set, and the set a structure is cleared back to.
 *
 * It answers "what is this name's vol doing" without assuming a trade: level,
 * shape on BOTH sides, term regime, premium, and the one confounder that
 * invalidates all of them. It used to open on zc_width_sigma and the put-side
 * skew, which is a put ratio's set — so selecting the Put Ratio preset swapped
 * one arbitrary set for another instead of adding anything.
 *
 * Deliberately absent, because they belong to presets rather than to a page
 * with nothing selected: zc_width_sigma and spotvol_beta (put ratio), convex
 * (broken-wing butterfly).
 *
 * Two pairings earn their double entry:
 *   iv val AND z    a z alone cannot tell a 12-vol name from an 80-vol one
 *   vrp AND rv      arithmetically rv = iv - vrp, so this third column is
 *                   readability rather than information. vrp_ratio_30d
 *                   (iv/rv) would carry the same convenience AND be
 *                   scale-free, which a vol-point difference is not: iv 60 /
 *                   rv 57 and iv 12 / rv 9 both read vrp 3.
 */
const EQ_DEFAULT_SCAN_COLS = [
  { b: 'spot',               w: 'val', lock: false },
  { b: 'iv_30d_atm',         w: 'val', lock: false },
  { b: 'iv_30d_atm',         w: 63,    lock: false },
  { b: 'skew_30d_25p_atm',   w: 63,    lock: false },
  { b: 'skew_30d_atm_25c',   w: 63,    lock: false },
  { b: 'rr_30d_25',          w: 63,    lock: false },
  { b: 'term_ratio_30d_90d', w: 'val', lock: false },
  { b: 'vrp_30d',            w: 'val', lock: false },
  { b: 'rv_30d',             w: 'val', lock: false },
  { b: 'days_to_earnings',   w: 'val', lock: false },
];
const EQ_DEFAULT_TENOR = 30;

/* The metrics the six universe panels read.
 *
 * Named here, and deliberately NOT the scatter's x axis, which is what the
 * histogram used to follow: a structure preset sets the scatter axes, and
 * these are meant to describe the universe rather than the trade. Tying them
 * to a control a preset moves would have made "is everything unusual" change
 * its subject when a structure was selected.
 *
 * THREE stems rather than one, because one metric read three ways is one
 * fact drawn three times. Put skew alone made the row a skew dashboard:
 * the histogram, the breadth line and the scatter's x axis all moved
 * together, so a day when skew was quiet left the whole row saying nothing.
 * Split across the level, the smile's asymmetry, and the level-vs-price
 * relationship, the three answer different questions and can disagree —
 * which is when the row is worth reading.
 *
 *   histogram  ATM IV. The level. Where the universe's vol actually sits.
 *   breadth    the 25-delta risk reversal. Wing asymmetry as a RAW vol
 *              difference, not a slope, so it is not the scatter's skew
 *              measured again in different units.
 *   scatter    put skew, against the return. The adverse-selection check,
 *              which is the one place the put wing is the right subject.
 *
 * All three retarget with the page tenor like anything else. */
const EQ_HIST_STEM    = 'iv_30d_atm';
const EQ_BREADTH_STEM = 'rr_30d_25';
const EQ_SCATTER_STEM = 'skew_30d_25p_atm';

/* The return the universe scatter plots against. It retargets too -- the two
 * scatters on this page were reading different horizons while one of them
 * carried a hand-written "5d return" label, which went stale the moment the
 * page tenor moved off 7d. Nothing here names a horizon in prose again; the
 * subtitle shows the resolved column and the note quotes the catalog. */
const EQ_SCATTER_RET  = 'log_ret_7d';

/* The two term pairs the contango panel draws. FIXED, not tenor-following:
 * the panel's subject is the SHAPE of the curve, and a shape needs at least
 * two points on it. 7/30 is the front end, where earnings and event risk
 * live and where backwardation shows up first; 30/90 is the body, which
 * moves later and less. Watching them diverge is the reading -- one line
 * retargeting under the page tenor would have shown a different pair each
 * time the tenor changed and never a divergence. */
const EQ_TERM_PAIRS = [
  { col: 'term_ratio_7d_30d',  label: '7/30',  color: 'pink' },
  { col: 'term_ratio_30d_90d', label: '30/90', color: 'blue' },
];

const EQ_SPOT_LABEL = '__eq_spot_reference__';

/* Cross-section presets: named X / Y axis pairs (and optionally a colour)
 * above the manual pickers. They are no longer literals here: each STRUCTURE
 * carries its own collection (`scatter_presets`, saved with the structure),
 * and the neutral page and any structure saved without one get the server's
 * defaults (app/equity_presets.py DEFAULT_SCATTER_PRESETS, sent with
 * /structures). Column names are still literals inside a preset, which is why
 * applyPreset resolves through the alias map, says so when a column is gone,
 * and checkPresets reports every unresolvable one at load. */
const EQ_PRESET_LABEL_MAX = 40;

const EQ_FILTER_OPS = [
  { op: 'gt',       label: '>',            hint: 'greater than' },
  { op: 'gte',      label: '≥',            hint: 'greater than or equal' },
  { op: 'lt',       label: '<',            hint: 'less than' },
  { op: 'lte',      label: '≤',            hint: 'less than or equal' },
  { op: 'eq',       label: '=',            hint: 'equals' },
  { op: 'ne',       label: '≠',            hint: 'not equal' },
  { op: 'absgt',    label: '|x| >',        hint: 'magnitude greater than — either tail' },
  { op: 'abslt',    label: '|x| <',        hint: 'magnitude less than — near the middle' },
  { op: 'nullorgt', label: 'null or >',    hint: 'unknown counts as passing' },
  { op: 'nullorlt', label: 'null or <',    hint: 'unknown counts as passing' },
  { op: 'notnull',  label: 'is present',   hint: 'metric is not null' },
  { op: 'isnull',   label: 'is absent',    hint: 'metric is null' },
];

/* Value formatting is driven by the catalog's `units`, not by guessing from
 * the column name. vol_decimal is a decimal (0.25 = 25%); ratio is a plain
 * number; z_score gets two decimals so +1.8 and +1.9 are distinguishable. */
const EQ_FMT = {
  vol_decimal:        v => (v * 100).toFixed(2) + '%',
  fraction:           v => (v * 100).toFixed(1) + '%',
  log_return:         v => (v * 100).toFixed(2) + '%',
  z_score:            v => v.toFixed(2),
  ratio:              v => v.toFixed(3),
  price:              v => v.toFixed(2),
  sigma:              v => v.toFixed(2) + 'σ',
  put_delta:          v => v.toFixed(1) + 'Δ',
  vol_per_log_strike: v => v.toFixed(3),
  vol_per_log_return: v => v.toFixed(2),
  // DISPLAY units, never stored ones -- see EQ_DISPLAY_UNITS. Signed, because
  // a skew is directional: +3.78 vol pts says the first node is the richer.
  vol_pts:            v => (v > 0 ? '+' : '') + (v * 100).toFixed(2) + ' vol pts',
  ratio_pct:          v => (v > 0 ? '+' : '') + (v * 100).toFixed(2) + '%',
  count:              v => v.toFixed(0),
  days:               v => v.toFixed(0),
  dow:                v => v.toFixed(0),
};

/* Raw and relative skew sit beside the strike-normalised slope as three
 * families of one idea. Their pickers name them in words, lower case like
 * every other family's name; the identifiers are untouched. */
const EQ_FAMILY_LABELS = { skew_raw: 'raw skew', skew_rel: 'relative skew', skew: 'skew slope' };
const EQ_SKEW_FAMILIES = ['skew_raw', 'skew_rel', 'skew'];

/* Every family / metric picker pair on the page: [family var, metric var].
 * The METRIC is the selection; the family is derived from it (syncFamilies),
 * so a default, a preset or a retarget can never leave the two disagreeing. */
const EQ_PICKER_PAIRS = [
  ['xFam', 'xBase'], ['yFam', 'yBase'], ['pickFam', 'pickBase'],
  ['filtFam', 'filtBase'], ['railFam', 'railBase'], ['serFam', 'serBase'],
  ['tsFamX', 'tsBaseX'], ['tsFamY', 'tsBaseY'],
];

/* How a family is SHOWN, where that differs from how it is STORED. The catalog
 * says what the pipeline wrote -- raw skew is a vol_decimal (0.0378), relative
 * skew a decimal ratio (0.0543) -- and that stays the unit of every wire value,
 * filter and saved preset. These two families are read as vol points and as a
 * percentage, so formatting (and typing a filter threshold) goes through this.
 * Base forms only: a z is a z whatever it scores. */
const EQ_DISPLAY_UNITS = { skew_raw: 'vol_pts', skew_rel: 'ratio_pct' };

function eqDispUnits(m) {
  if (!m) return '';
  const base = !m.form || m.form === 'base';
  return (base && EQ_DISPLAY_UNITS[m.family]) || m.units || '';
}

const EQ_NODE_LABELS = { '10p': '10P', '25p': '25P', atm: 'ATM', '25c': '25C', '10c': '10C' };

/* "raw skew · 30d · 25P − ATM", "relative skew · 30d · 25P / ATM − 1",
 * "skew slope · 30d · 25P→ATM", with " ·z63" on a z form. The family leads so
 * an axis, legend or card says which of the three methodologies it is. Built
 * from the catalog's family / tenor / wing, never by parsing the column name.
 * Anything else is its column name, as before. */
function eqMetricLabel(m) {
  if (!m) return '';
  const parts = (m.wing || '').split('_');
  const a = EQ_NODE_LABELS[parts[0]], b = EQ_NODE_LABELS[parts[1]];
  if (!(m.family in EQ_FAMILY_LABELS) || m.tenor == null || parts.length !== 2 || !a || !b) {
    return m.column_name;
  }
  const body = m.family === 'skew_raw' ? `${a} − ${b}`
             : m.family === 'skew_rel' ? `${a} / ${b} − 1`
             : `${a}→${b}`;
  const z = (m.form && m.form !== 'base') ? ' ·' + m.form.replace('_', '') : '';
  return `${EQ_FAMILY_LABELS[m.family]} · ${m.tenor}d · ${body}${z}`;
}

/* A threshold typed in display units, to the stored unit the server compares
 * in (and back, for the chip). Only the families in EQ_DISPLAY_UNITS convert;
 * every other filter keeps its value exactly as typed, as it always has.
 * toPrecision(12) so 3.78 / 100 is sent as 0.0378, not 0.037799999999999994. */
function eqToStored(m, text) {
  const u = eqDispUnits(m);
  if (u !== 'vol_pts' && u !== 'ratio_pct') return text;
  const n = parseFloat(text);
  if (!isFinite(n)) return text;
  return String(+(n / 100).toPrecision(12));
}

function eqFromStored(m, text) {
  const u = eqDispUnits(m);
  if (u !== 'vol_pts' && u !== 'ratio_pct') return text;
  const n = parseFloat(text);
  if (!isFinite(n)) return text;
  return String(+(n * 100).toPrecision(12)) + (u === 'vol_pts' ? ' vol pts' : '%');
}

/* Fetch that inspects STATUS, then CONTENT-TYPE, then parses — deliberately
 * in that order. Calling r.json() first reports every failure as a parse
 * error, which is how a proxy's HTML error page once spent an investigation
 * being treated as a data problem. See DEPLOYMENT_NOTES.md. */
async function eqGetJson(url) {
  const r = await fetch(url);
  const ct = r.headers.get('content-type') || '';
  if (!r.ok) {
    const body = (await r.text()).slice(0, 200);
    let detail = body;
    try { detail = JSON.parse(body).detail || body; } catch (e) { /* not JSON */ }
    throw new Error(`HTTP ${r.status} — ${detail}`);
  }
  if (!ct.includes('application/json')) {
    const body = (await r.text()).slice(0, 200);
    throw new Error(
      `Expected JSON, got ${ct || 'no content-type'}. An HTML body means ` +
      `something in front of the app produced it. First bytes: ${body}`);
  }
  return r.json();
}

/* Linear interpolation between two hex colours. */
function eqMix(a, b, t) {
  const p = h => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
  const [r1, g1, b1] = p(a), [r2, g2, b2] = p(b);
  const m = (x, y) => Math.round(x + (y - x) * t);
  return `rgb(${m(r1, r2)},${m(g1, g2)},${m(b1, b2)})`;
}

/* Diverging ramp: pink -> neutral grey -> blue, with a NEUTRAL midpoint.
 * Never a hue at the middle — that reads as a third category.
 * `sym` scales both sides by the larger half-width, so equal distances from
 * mid get equal colour (a z-score: -1.2 must not look as strong as +3).
 * Otherwise each side runs to its own extreme — lo is full pink, hi full
 * blue — which is what the legend strip says. A shared half-width centred
 * on a skewed median left the short side faint: days to earnings drew a
 * 1-day name at ~40% pink beside full-blue 99-day names (2026-10-21). */
function eqDiverge(v, lo, hi, mid, sym) {
  if (v == null || !isFinite(v)) return EQ_GREY;
  let t;
  if (sym) {
    const half = Math.max(Math.abs(hi - mid), Math.abs(mid - lo)) || 1;
    t = (v - mid) / half;
  } else {
    t = v >= mid ? (hi > mid ? (v - mid) / (hi - mid) : 0)
                 : (mid > lo ? (v - mid) / (mid - lo) : 0);
  }
  t = Math.max(-1, Math.min(1, t));
  return t >= 0 ? eqMix(EQ_GREY, EQ_BLUE, t) : eqMix(EQ_GREY, EQ_PINK, -t);
}

/* Draws a reference line at zero on a z-scored axis. A z axis without a
 * visible origin makes "+1.8" a number rather than a position. */
const eqZeroLines = {
  id: 'eqZeroLines',
  beforeDatasetsDraw(chart, args, opts) {
    const { ctx, scales } = chart;
    ctx.save();
    ctx.strokeStyle = 'rgba(255,255,255,0.18)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    if (opts.x && scales.x.min < 0 && scales.x.max > 0) {
      const px = scales.x.getPixelForValue(0);
      ctx.beginPath(); ctx.moveTo(px, scales.y.top); ctx.lineTo(px, scales.y.bottom); ctx.stroke();
    }
    if (opts.y && scales.y.min < 0 && scales.y.max > 0) {
      const py = scales.y.getPixelForValue(0);
      ctx.beginPath(); ctx.moveTo(scales.x.left, py); ctx.lineTo(scales.x.right, py); ctx.stroke();
    }
    ctx.restore();
  },
};

/** A deep copy of plain JSON data (presets are edited in place). */
function eqClone(v) { return v == null ? v : JSON.parse(JSON.stringify(v)); }

/* ── Resizable rows ────────────────────────────────────────────────────────
 *
 * Five panel rows (data-rz on the row: universe, history, bands, surface,
 * path) get a handle under the row (height) and one between each pair of
 * panels (widths). A drag sets CSS variables ON THE ROW -- --rz-h, which the
 * panels read as their MINIMUM height, and --rz-cols, the grid columns -- so
 * the existing grid and flex layout does the rest and Chart.js's own resize
 * observer redraws the charts. Nothing is rearranged.
 *
 * Saved per row in localStorage under EQ_RZ_KEY, apart from structures (a
 * structure is about a trade; this is about a screen). Only a drag writes it:
 * an opened "?" note lengthens its panel through the minimum and never
 * touches the stored height. */
const EQ_RZ_KEY = 'eqiv.layout.v1';
const EQ_RZ_MIN_H = 240;             // px, a row's panels
/* Bumped when a row's DEFAULT layout changes in a way a saved size would
 * hide. v2 (2026-12-30): the universe row went from a half / half 509px row to
 * two thirds / one third at 765px, so a universe size saved before it is
 * dropped once -- that row only; every other row's saved size is kept. */
const EQ_RZ_VERSION = 2;
const EQ_RZ_MIN_W = { universe: [420, 420], history: [280, 420] };   // px per column
const EQ_RZ_MIN_W_DEFAULT = 260;

function eqRzLoad() {
  let all;
  try { all = JSON.parse(localStorage.getItem(EQ_RZ_KEY) || '{}') || {}; }
  catch (e) { return {}; }
  if ((all._v || 1) < EQ_RZ_VERSION) {
    const stale = !!all.universe;
    delete all.universe;
    all._v = EQ_RZ_VERSION;
    if (stale) {
      try { localStorage.setItem(EQ_RZ_KEY, JSON.stringify(all)); } catch (e) { /* private mode */ }
    }
  }
  return all;
}

function eqRzSave(id, patch) {
  const all = eqRzLoad();
  all[id] = Object.assign({}, all[id] || {}, patch);
  try { localStorage.setItem(EQ_RZ_KEY, JSON.stringify(all)); } catch (e) { /* private mode */ }
}

/* The panels a row lays out: its direct children that are grid items. */
function eqRzCells(row) {
  return [...row.children].filter(el =>
    !el.classList.contains('eq-rz-col') && !el.classList.contains('eq-rz-row'));
}

/* Columns the grid is actually drawing (a media query may have stacked it). */
function eqRzColCount(row) {
  const t = getComputedStyle(row).gridTemplateColumns;
  return t && t !== 'none' ? t.trim().split(/\s+/).length : 1;
}

function eqRzApply(row, saved) {
  if (saved && saved.h) row.style.setProperty('--rz-h', saved.h + 'px');
  else row.style.removeProperty('--rz-h');
  if (saved && saved.cols && saved.cols.length) {
    row.style.setProperty('--rz-cols',
      saved.cols.map(w => `minmax(0,${(+w).toFixed(4)}fr)`).join(' '));
  } else {
    row.style.removeProperty('--rz-cols');
  }
}

/* Put the handles where the row's edges are now. Called on every resize of
 * the row (an opened note, a window resize, a drag). */
function eqRzPlace(row) {
  const cells = eqRzCells(row).filter(c => c.getBoundingClientRect().height > 0);
  const r = row.getBoundingClientRect();
  const cols = row.__rzCols || [];
  const stacked = eqRzColCount(row) !== cells.length;
  cols.forEach((h, i) => {
    const a = cells[i], b = cells[i + 1];
    if (stacked || !a || !b) { h.style.display = 'none'; return; }
    const ra = a.getBoundingClientRect(), rb = b.getBoundingClientRect();
    h.style.display = '';
    h.style.left = ((ra.right + rb.left) / 2 - r.left - 6) + 'px';
    h.style.top = (Math.min(ra.top, rb.top) - r.top) + 'px';
    h.style.height = Math.max(ra.height, rb.height) + 'px';
  });
  if (row.__rzRow) {
    const bottom = Math.max(0, ...cells.map(c => c.getBoundingClientRect().bottom));
    row.__rzRow.style.top = (bottom - r.top) + 'px';
  }
}

function eqRzDrag(handle, row, onMove, onDone) {
  handle.addEventListener('pointerdown', ev => {
    if (ev.button !== 0) return;
    ev.preventDefault();
    try { handle.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic */ }
    handle.classList.add('drag');
    document.body.classList.add('eq-rz-dragging');
    const x0 = ev.clientX, y0 = ev.clientY;
    const start = onMove(null);
    const move = e => { onMove({ dx: e.clientX - x0, dy: e.clientY - y0, start }); eqRzPlace(row); };
    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      window.removeEventListener('pointercancel', up);
      handle.classList.remove('drag');
      document.body.classList.remove('eq-rz-dragging');
      onDone();
      eqRzPlace(row);
      window.dispatchEvent(new Event('resize'));
    };
    // On the window: the pointer leaves a 12px handle at once, and a drag
    // must not depend on pointer capture having been granted.
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
    window.addEventListener('pointercancel', up);
  });
}

/* The handle between panel i and panel i + 1 of a row: dragging it trades
 * width between those two, each stopping at its minimum, the others still. */
function eqRzColHandle(row, i) {
  const id = row.dataset.rz;
  const mins = EQ_RZ_MIN_W[id] || [];
  const ch = document.createElement('div');
  ch.className = 'eq-rz-col';
  ch.title = 'Drag to change these panels\' widths';
  row.appendChild(ch);
  eqRzDrag(ch, row, m => {
    const cells = eqRzCells(row);
    if (!m) return cells.map(c => c.getBoundingClientRect().width);
    const w = m.start.slice();
    const lo = mins[i] || EQ_RZ_MIN_W_DEFAULT, hi = mins[i + 1] || EQ_RZ_MIN_W_DEFAULT;
    const pair = w[i] + w[i + 1];
    const a = Math.min(Math.max(w[i] + m.dx, lo), pair - hi);
    w[i] = a; w[i + 1] = pair - a;
    // Weights, normalised to the column count, so they survive any width.
    const tot = w.reduce((x, y) => x + y, 0);
    row.__rzWeights = w.map(x => x * w.length / tot);
    const h = parseFloat(row.style.getPropertyValue('--rz-h')) || null;
    return eqRzApply(row, { h, cols: row.__rzWeights });
  }, () => row.__rzWeights && eqRzSave(id, { cols: row.__rzWeights }));
  return ch;
}

function eqRzInit(row) {
  if (!row || row.__rzInit) return;
  row.__rzInit = true;
  const id = row.dataset.rz;
  eqRzApply(row, eqRzLoad()[id]);

  // Height: one handle in the gap under the row's panels.
  const rh = document.createElement('div');
  rh.className = 'eq-rz-row';
  rh.title = 'Drag to change this row\'s height';
  row.appendChild(rh);
  row.__rzRow = rh;
  eqRzDrag(rh, row, m => {
    if (!m) {
      const cells = eqRzCells(row);
      return Math.max(...cells.map(c => c.getBoundingClientRect().height));
    }
    row.style.setProperty('--rz-h', Math.max(EQ_RZ_MIN_H, Math.round(m.start + m.dy)) + 'px');
  }, () => eqRzSave(id, { h: parseFloat(row.style.getPropertyValue('--rz-h')) || null }));

  // Widths: one handle between each pair of adjacent panels.
  const n = eqRzCells(row).length;
  row.__rzCols = [];
  for (let i = 0; i < n - 1; i++) row.__rzCols.push(eqRzColHandle(row, i));

  if (typeof ResizeObserver !== 'undefined') {
    const ro = new ResizeObserver(() => eqRzPlace(row));
    const watched = [row, ...eqRzCells(row)];
    watched.forEach(el => ro.observe(el));
  }
  requestAnimationFrame(() => eqRzPlace(row));
}

/* The zero line for a skew curve. eqZeroLines draws only when zero is strictly
 * inside the range; a skew axis starts at zero when every value is one sign,
 * and the reference must still be there, so this draws at zero inclusive. */
const eqCurveZero = {
  id: 'eqCurveZero',
  beforeDatasetsDraw(chart) {
    const { ctx, scales } = chart;
    if (!scales.y || scales.y.min > 0 || scales.y.max < 0) return;
    const py = scales.y.getPixelForValue(0);
    ctx.save();
    ctx.strokeStyle = 'rgba(255,255,255,0.35)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(scales.x.left, py); ctx.lineTo(scales.x.right, py); ctx.stroke();
    ctx.restore();
  },
};

/* Selective direct labels: the handful of dots furthest from the centre,
 * plus whatever is selected. Never a label on every point — at 121 tickers
 * that is a wall of text, not a chart. */
const eqDotLabels = {
  id: 'eqDotLabels',
  afterDatasetsDraw(chart, args, opts) {
    const meta = chart.getDatasetMeta(0);
    if (!meta || !meta.data || !meta.data.length) return;
    const pts = EQ_PTS.scatter;
    const { ctx } = chart;
    ctx.save();
    ctx.font = eqNoteFont(chart, 600);
    ctx.textAlign = 'center';
    for (const i of opts.indices || []) {
      const el = meta.data[i];
      if (!el || !pts[i]) continue;
      const sel = pts[i].ticker === opts.selected;
      ctx.fillStyle = sel ? '#ecf0f1' : EQ_TXT_PRIMARY;
      ctx.fillText(pts[i].ticker, el.x, el.y - (el.options.radius || 5) - 4);
    }
    ctx.restore();
  },
};

/* Median marker for the distribution histogram. The median is the whole
 * point of the panel — if the median ticker sits at +0.4 sigma, a ticker at
 * +2.0 is riding a market-wide move rather than standing out on its own. */
const eqMedianLine = {
  id: 'eqMedianLine',
  afterDatasetsDraw(chart, args, opts) {
    if (opts.index == null) return;
    const { ctx, scales } = chart;
    const px = scales.x.getPixelForValue(opts.index);
    ctx.save();
    ctx.strokeStyle = EQ_PINK;
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(px, scales.y.top); ctx.lineTo(px, scales.y.bottom); ctx.stroke();
    ctx.fillStyle = EQ_PINK;
    ctx.font = eqNoteFont(chart, 700);
    ctx.textAlign = 'center';
    ctx.fillText('median ' + (opts.label || ''), px, scales.y.top - 3);
    ctx.restore();
  },
};

/* Candlesticks for a METRIC, not a price.
 *
 * Chart.js has no candle type and the financial plugin is another CDN
 * dependency on a page that already has two, so this draws them: the owning
 * dataset carries invisible points at each bar's high and low, which is what
 * makes the y-scale fit the wicks, and this plugin paints the body and wick
 * over them from chart.$candles.
 *
 * Colour is close-vs-open, in the page's own vocabulary — blue for a metric
 * that rose through the day, pink for one that fell. It is NOT the
 * up/down-green/red of a price chart, because a rising skew is not "good".
 *
 * A bar built from a single intraday bucket has o == h == l == c and would
 * paint as a one-pixel smear that reads as a rendering fault. Those are drawn
 * as a plain dash instead, and `n` in the tooltip says how many buckets the
 * bar was built from. */
const eqCandles = {
  id: 'eqCandles',
  afterDatasetsDraw(chart) {
    const bars = chart.$candles;
    if (!bars || !bars.length) return;
    const { ctx, scales } = chart;
    const xs = scales.x, ys = scales.y;
    if (!xs || !ys) return;
    // Body width from the actual spacing between the first two bars, so it
    // stays right when the window changes the point count.
    let w = 6;
    if (bars.length > 1) {
      w = Math.abs(xs.getPixelForValue(1) - xs.getPixelForValue(0)) * 0.6;
    }
    w = Math.max(1.5, Math.min(14, w));
    ctx.save();
    bars.forEach((b, i) => {
      if (!b) return;                 // an empty slot on the shared x axis
      const px = xs.getPixelForValue(i);
      const up = b.c >= b.o;
      const col = up ? EQ_BLUE : EQ_PINK;
      ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 1;
      // A partial bar is a session still being written — its "close" is
      // whatever the latest bucket happens to be. Drawn hollow with a dashed
      // wick so it cannot be read as a finished day.
      ctx.setLineDash(b.partial ? [3, 2] : []);
      ctx.beginPath();
      ctx.moveTo(px, ys.getPixelForValue(b.h));
      ctx.lineTo(px, ys.getPixelForValue(b.l));
      ctx.stroke();
      ctx.setLineDash([]);
      const yo = ys.getPixelForValue(b.o), yc = ys.getPixelForValue(b.c);
      const top = Math.min(yo, yc), h = Math.abs(yc - yo);
      if (h < 1) {
        ctx.beginPath();
        ctx.moveTo(px - w / 2, top); ctx.lineTo(px + w / 2, top); ctx.stroke();
      } else if (b.partial) {
        ctx.strokeRect(px - w / 2 + 0.5, top + 0.5, w - 1, h - 1);
      } else {
        ctx.fillRect(px - w / 2, top, w, h);
      }
    });
    ctx.restore();
  },
};

/* House Chart.js defaults, matching charts.js so this page reads as the same
 * system as the Dashboard. Guarded because Chart.js comes from a CDN: if it
 * fails to load, the page should degrade to "charts missing" rather than
 * throwing here and taking the whole Alpine component down with it. That
 * guard is also what lets scripts/check_alpine_refs.py construct this
 * component under its stub Chart, instead of skipping the page. */
if (typeof Chart !== 'undefined' && Chart.defaults) {
  Chart.defaults.color       = '#C5C5C5';
  Chart.defaults.borderColor = 'rgba(255,255,255,0.07)';
  Chart.defaults.font.family = "'Segoe UI', system-ui, sans-serif";
  Chart.defaults.font.size   = 12;
}

/* ── Chart typography: one scale for every chart on the page ──────────────
 *
 * Every chart is built through eqChart(), which sets these sizes on the
 * config before Chart.js sees it -- ticks, axis titles, legends, tooltips --
 * and recolours only GREY text (primary labels #C5C5C5, secondary #B5B5B5),
 * so a semantic pink or blue is never touched. The six universe panels beside
 * the cross-section (anything inside .eq-quad) use the MINI scale. Text a
 * plugin draws itself (labels on dots, the median, reference lines) takes its
 * size from eqNoteFont(), so canvas annotations follow the same scale.
 * Charts make room for larger text with spacing (Chart.js lays the axes out
 * around it); nothing here shrinks text to fit. */
const EQ_TYPE      = { tick: 12, title: 13, legend: 12, tooltip: 13, note: 12 };
const EQ_TYPE_MINI = { tick: 11, title: 11, legend: 11, tooltip: 12, note: 11 };
const EQ_TXT_PRIMARY   = '#C5C5C5';
const EQ_TXT_SECONDARY = '#B5B5B5';

function eqTypeFor(chartOrCanvas) {
  const cv = chartOrCanvas && (chartOrCanvas.canvas || chartOrCanvas);
  return (cv && cv.closest && cv.closest('.eq-quad')) ? EQ_TYPE_MINI : EQ_TYPE;
}

/** The canvas font for text a plugin draws itself, at the chart's scale. */
function eqNoteFont(chart, weight) {
  return `${weight || 600} ${eqTypeFor(chart).note}px 'Segoe UI', system-ui, sans-serif`;
}

/* Grey (or unset) -> ours; any colour with a hue -> left alone. A function
 * (scriptable option) is left alone too: it decides per item. */
function eqIsGrey(c) {
  if (c == null || c === '') return true;
  if (typeof c !== 'string') return false;
  let r, g, b;
  const hex = c.match(/^#([0-9a-f]{3}|[0-9a-f]{6})$/i);
  if (hex) {
    const h = hex[1].length === 3 ? hex[1].replace(/./g, x => x + x) : hex[1];
    [r, g, b] = [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16));
  } else {
    const m = c.match(/rgba?\(([^)]+)\)/i);
    if (!m) return false;
    [r, g, b] = m[1].split(',').map(x => parseFloat(x));
  }
  return Math.max(r, g, b) - Math.min(r, g, b) <= 24;
}

function eqSize(font, size) { return Object.assign({}, font || {}, { size }); }

function eqTypeset(cfg, canvas) {
  const T = eqTypeFor(canvas);
  const o = cfg.options = cfg.options || {};
  for (const sc of Object.values(o.scales || {})) {
    if (!sc) continue;
    sc.ticks = sc.ticks || {};
    sc.ticks.font = eqSize(sc.ticks.font, T.tick);
    if (eqIsGrey(sc.ticks.color)) sc.ticks.color = EQ_TXT_SECONDARY;
    if (sc.title) {
      sc.title.font = eqSize(sc.title.font, T.title);
      if (eqIsGrey(sc.title.color)) sc.title.color = EQ_TXT_PRIMARY;
    }
  }
  const pl = o.plugins = o.plugins || {};
  pl.legend = pl.legend || {};
  pl.legend.labels = pl.legend.labels || {};
  pl.legend.labels.font = eqSize(pl.legend.labels.font, T.legend);
  if (eqIsGrey(pl.legend.labels.color)) pl.legend.labels.color = EQ_TXT_PRIMARY;
  pl.tooltip = pl.tooltip || {};
  for (const k of ['titleFont', 'bodyFont', 'footerFont']) {
    pl.tooltip[k] = eqSize(pl.tooltip[k], T.tooltip);
  }
  if (pl.title) {
    pl.title.font = eqSize(pl.title.font, T.title);
    if (eqIsGrey(pl.title.color)) pl.title.color = EQ_TXT_PRIMARY;
  }
  return cfg;
}

/** new Chart(), with the page's typography applied. */
function eqChart(target, cfg) {
  const canvas = target && (target.canvas || target);
  return new Chart(target, eqTypeset(cfg, canvas));
}

/* Recency ramp for the two scatters.
 *
 * A 141-to-159-dot cloud on a dark-to-blue age gradient makes the recent
 * sessions -- the only ones anybody is reading a trajectory from -- the
 * dimmest thing on the panel, because "recent" and "bright" were fighting a
 * background that is already dark. So the ramp is not a gradient over the
 * whole cloud at all:
 *
 *   older than the last N   uniform dim blue. They are context, and context
 *                           does not need to be individually distinguishable.
 *   the last N              faint-to-bright PINK, so the recent path reads as
 *                           a run rather than as more cloud.
 *   today                   drawn separately, brightest, by the caller.
 *
 * Pink for the recent run because blue is already the cloud; a second blue
 * ramp on top of a blue cloud is the problem this replaces.
 */
const EQ_RECENT_N = 10;

/* The older cloud keeps an age gradient — flattening it to one dim blue threw
 * away the ordering that makes a path readable at all. It runs dark-slate to
 * blue, staying well under the pink so the recent run is still where the eye
 * lands.
 *
 * The recent run is PINK and starts at 0.45 alpha, not 0.30: at 0.30 the
 * oldest few of the ten were indistinguishable from the blue behind them, so
 * ten dots read as about five. */
function eqRecentColor(i, total) {
  const back = total - 1 - i;                       // 0 = most recent
  if (back >= EQ_RECENT_N) {
    const older = Math.max(1, total - EQ_RECENT_N - 1);
    const t = Math.min(1, i / older);               // 0 oldest .. 1 newest
    const rgb = eqMix('#24405a', EQ_BLUE, t);       // "rgb(r,g,b)"
    return rgb.replace('rgb(', 'rgba(')
              .replace(')', `,${(0.35 + t * 0.3).toFixed(2)})`);
  }
  const t = 1 - (back / EQ_RECENT_N);               // 0 faintest .. 1 brightest
  return `rgba(232,67,147,${(0.45 + t * 0.5).toFixed(3)})`;
}

function eqRecentRadius(i, total) {
  const back = total - 1 - i;
  if (back >= EQ_RECENT_N) return 2;
  return 2.5 + 1.5 * (1 - back / EQ_RECENT_N);
}

/* The surface grid's view list, shared by the picker and the label lookup so
 * a new view cannot appear in one and not the other. */
const EQ_GRID_VIEWS = [
  // `fmt` is carried per view, not decided by a chain of comparisons with a
  // fallback. z_iv was added to this list without a matching case in the
  // formatter and fell through to the vol-points default, so every z came
  // out multiplied by 100 — a z of -1.24 rendered as -124. A view that
  // cannot be added without also declaring its units cannot repeat that.
  //
  //   'iv'   an IV level in decimal form, shown in % to two decimals
  //   'pts'  a signed vol spread, vol points to two decimals
  //   'pct'  a signed ratio − 1, % to two decimals
  //   'z'    a z-score, signed, two decimals
  //   'pt'   a vol change, vol points to one decimal (the 1d / 5d views,
  //          unchanged)
  // `unit` is the grid heading's; cells carry numbers only.
  { k: 'iv',             label: 'iv', fmt: 'iv', unit: 'implied vol, %',
    hint: 'The surface as fitted.' },
  { k: 'iv_minus_atm',   label: 'raw skew', fmt: 'pts', unit: 'node iv − forward atm iv, vol pts',
    hint: 'Node IV minus forward ATM IV, per node. The shape view. Anchored on ' +
          'equity_atm at k=0, not put_delta 50.' },
  { k: 'iv_rel_atm',     label: 'relative skew', fmt: 'pct', unit: 'node iv / forward atm iv − 1, %',
    hint: 'Node IV over forward ATM IV, minus one: the spread as a share of ' +
          'the vol level, so it compares across vol regimes.' },
  { k: 'z_iv',           label: 'z iv', fmt: 'z', unit: 'z-score',
    hint: 'Every cell moves with the vol level, so this view tends to light ' +
          'up or go dark all at once — which answers "is the whole surface ' +
          'rich" rather than "what shape is it". It is NOT a restatement of ' +
          'IV: a node can carry high IV and a low z, because it is ' +
          'usually even higher.' },
  { k: 'z_iv_minus_atm', label: 'z raw skew', fmt: 'z', unit: 'z-score',
    hint: 'Raw skew scored against the node\'s own history at the daily close.' },
  { k: 'z_iv_rel_atm',   label: 'z relative skew', fmt: 'z', unit: 'z-score',
    hint: 'Relative skew scored against the node\'s own history, each past ' +
          'day normalised by that day\'s own ATM.' },
  { k: 'chg_1d',         label: '1d change', fmt: 'pt', unit: 'iv change, vol pts',
    hint: 'Against the prior close, per node.' },
  { k: 'chg_5d',         label: '5d change', fmt: 'pt', unit: 'iv change, vol pts',
    hint: 'Against five closes back, per node.' },
];

/* Markers for the tent: the historical band of the zero-cost width, plus
 * today's short and long strikes and the delta-neutral point.
 *
 * Drawn as a plugin rather than as datasets because they are vertical
 * annotations on a σ axis, not series — a dataset would put them in the
 * legend, the tooltip and the y-scale calculation, none of which is wanted. */
const eqTentMarks = {
  id: 'eqTentMarks',
  beforeDatasetsDraw(chart, args, opts) {
    if (!opts) return;
    const { ctx, scales } = chart;
    const xs = scales.x, ys = scales.y;
    if (!xs || !ys) return;
    // The x scale is LINEAR in sigma, so a value maps straight to a pixel.
    // This used to interpolate a position in a category array, which put every
    // marker up to half a sample off its own kink.
    const px = sig => (sig == null ? null : xs.getPixelForValue(sig));
    ctx.save();

    // Each leg's band, as a shaded region on the σ axis: where that leg
    // USUALLY sits, so today's marker inside or outside it is the read. Both
    // legs get identical treatment — the long moves for the same reason the
    // short does, off a different segment of the smile, so showing dispersion
    // on only one of them silently attributes all the movement to that one.
    const drawBand = b => {
      if (!b) return;
      if (b.p25 != null && b.p75 != null) {
        const a = px(-Math.abs(b.p75)), c = px(-Math.abs(b.p25));
        if (a != null && c != null) {
          ctx.fillStyle = 'rgba(255,255,255,0.07)';
          ctx.fillRect(Math.min(a, c), ys.top, Math.abs(c - a), ys.bottom - ys.top);
        }
      }
      if (b.p5 != null && b.p95 != null) {
        const a = px(-Math.abs(b.p95)), c = px(-Math.abs(b.p5));
        if (a != null && c != null) {
          ctx.strokeStyle = 'rgba(255,255,255,0.16)';
          ctx.setLineDash([2, 3]); ctx.lineWidth = 1;
          [a, c].forEach(x => {
            ctx.beginPath(); ctx.moveTo(x, ys.top); ctx.lineTo(x, ys.bottom); ctx.stroke();
          });
          ctx.setLineDash([]);
        }
      }
    };
    drawBand(opts.band);
    drawBand(opts.longBand);

    const mark = (sig, col, label) => {
      if (sig == null) return;
      const x = px(sig);
      if (x == null) return;
      ctx.strokeStyle = col; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(x, ys.top); ctx.lineTo(x, ys.bottom); ctx.stroke();
      ctx.fillStyle = col;
      ctx.font = eqNoteFont(chart, 700);
      ctx.textAlign = 'center';
      ctx.fillText(label, x, ys.top - 2);
    };
    mark(opts.shortSigma, EQ_PINK, 'short ×2');
    mark(opts.longSigma, EQ_BLUE, 'long');
    mark(opts.dnSigma, '#f0a30a', 'Δ-neutral');

    // Direct label on the ghost's peak rather than a legend box: two series
    // in a panel this tight, and identity should not rest on a grey line
    // being recognised as "the other one".
    if (opts.ghost && opts.ghost.short_sigma != null) {
      const x = px(opts.ghost.short_sigma);
      if (x != null) {
        ctx.fillStyle = 'rgba(255,255,255,0.45)';
        ctx.font = eqNoteFont(chart, 700);
        ctx.textAlign = 'center';
        ctx.fillText('usual', x, ys.bottom + 11);
      }
    }
    ctx.restore();
  },
};

/* Spot markers for the sticky-strike panel. Today's spot and the prior
 * session's, on a strike axis — the distance between them IS the migration
 * the panel is decomposing, so it has to be visible. */
const eqSpotMarks = {
  id: 'eqSpotMarks',
  beforeDatasetsDraw(chart, args, opts) {
    if (!opts) return;
    const { ctx, scales } = chart;
    const xs = scales.x, ys = scales.y;
    if (!xs || !ys) return;
    ctx.save();
    const mark = (k, col, dash, label) => {
      if (k == null) return;
      // A linear scale locates a strike directly. The category version this
      // replaced had to interpolate a position out of the label array, which
      // was both fiddly and wrong whenever the two sessions' strikes differed.
      const x = xs.getPixelForValue(k);
      if (!isFinite(x)) return;
      ctx.strokeStyle = col; ctx.lineWidth = 1; ctx.setLineDash(dash);
      ctx.beginPath(); ctx.moveTo(x, ys.top); ctx.lineTo(x, ys.bottom); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = col;
      ctx.font = eqNoteFont(chart, 600);
      ctx.textAlign = 'center';
      ctx.fillText(label, x, ys.top - 2);
    };
    mark(opts.prevSpot, 'rgba(138,138,138,0.9)', [4, 3], 'prev spot');
    mark(opts.spot, '#e8e8e8', [], 'spot');
    ctx.restore();
  },
};

/* Reference levels on the OI panels: spot, and the OI-weighted average call
 * and put strike.
 *
 * This replaced an overlay of the TRADE's strikes, which drew across two
 * datasets that do not agree on a basis — equity_surface's strikes against a
 * split-adjusted chain ladder — and so could put a mark on a real-looking
 * rung that was not the right one. These three come out of the chain payload
 * itself, so there is nothing to reconcile.
 *
 * Thin, and labelled with their value: the number is what is being compared
 * against the ladder, and making the reader find it in a footer defeats the
 * point of drawing it.
 *
 * Two orientations: the profile and ΔOI charts put strike on a CATEGORY x
 * axis, the flow map on a LINEAR y axis. The caller says which. */
const eqRefLines = {
  id: 'eqRefLines',
  afterDatasetsDraw(chart, args, opts) {
    if (!opts || !opts.marks || !opts.marks.length) return;
    const { ctx, scales } = chart;
    const xs = scales.x, ys = scales.y;
    if (!xs || !ys) return;
    ctx.save();
    ctx.font = eqNoteFont(chart, 600);
    ctx.lineWidth = 1;
    opts.marks.forEach((m, i) => {
      const text = `${m.label} ${m.v.toFixed(2)}`;
      ctx.strokeStyle = m.color; ctx.fillStyle = m.color;
      ctx.setLineDash([4, 3]);
      if (opts.horizontal) {
        /* A SHORT segment at the right edge, not a full-width rule.
         *
         * On the flow map the x axis is time, and these three are today's
         * values. Drawn across the whole width they assert a level that held
         * all year, which is a claim about history that was never made and
         * is usually false — the weighted-average strike migrates as the book
         * rolls. At the right edge they read as what they are: where things
         * stand now, against a chart of how they got there.
         *
         * The per-session paths drawn as datasets are the historical version
         * of the same quantity, and they can be compared against these
         * end-markers directly. */
        const y = ys.getPixelForValue(m.v);
        if (!isFinite(y) || y < ys.top || y > ys.bottom) return;
        const seg = Math.min(46, (xs.right - xs.left) * 0.12);
        ctx.beginPath();
        ctx.moveTo(xs.right - seg, y); ctx.lineTo(xs.right, y); ctx.stroke();
        ctx.setLineDash([]);
        ctx.textAlign = 'right';
        ctx.fillText(text, xs.right - 2, y - 4);
      } else {
        // A category axis over the listed ladder: a reference level almost
        // never lands on a rung, so its pixel is interpolated between the two
        // it falls between rather than snapped to the nearer one.
        const arr = (opts.strikes || []).map(Number);
        if (arr.length < 2) return;
        let hi = arr.findIndex(k => k >= m.v);
        if (hi < 0) hi = arr.length - 1;
        const lo = Math.max(0, hi - 1);
        const span = arr[hi] - arr[lo];
        const t = span === 0 ? 0 : (m.v - arr[lo]) / span;
        const x = xs.getPixelForValue(lo)
                + (xs.getPixelForValue(hi) - xs.getPixelForValue(lo)) * t;
        if (!isFinite(x)) return;
        ctx.beginPath(); ctx.moveTo(x, ys.top); ctx.lineTo(x, ys.bottom); ctx.stroke();
        ctx.setLineDash([]);
        // Staggered, so three levels close together do not overprint.
        ctx.textAlign = 'center';
        ctx.fillText(text, x, ys.top - 3 - (i % 2) * 10);
      }
    });
    ctx.restore();
  },
};

document.addEventListener('alpine:init', () => {
  Alpine.data('equityIv', () => ({

    // ── catalog ──────────────────────────────────────────────────────────
    metrics: [],          // every catalog row
    byCol: {},            // column_name -> row
    baseByFamily: {},     // family -> base-form rows
    zBases: {},           // base column -> true when a z variant exists
    families: [],
    catError: '',

    // ── page controls ────────────────────────────────────────────────────
    dates: [], snapshots: [],
    date: '', snapshot: '',
    zWindow: 63,
    histWindow: '1y',
    // Off by default: extrapolated values show, with their markers. The chip
    // turns on the strict view.
    excludeExtrap: false,
    selectedTicker: null,
    slice: { date: '', snapshot: '', source: '' },

    // ── ticker half (rows 3–5) ───────────────────────────────────────────
    // Everything below is keyed off selectedTicker and stays empty until a
    // ticker is picked, so the universe half of the page works on its own.
    hdr: null, hdrLoading: false, hdrError: '',

    unusual: null, unusualLoading: false, unusualError: '',
    /* '' = every family (the strip as it always was); '__skew' = the three
     * skew methodologies together, so their z-scores can be read side by
     * side; otherwise one family. Display state, not saved. */
    unusualFam: '',
    unusualLimit: 40,

    /* Empty until the server answers, which is deliberate: the default set
     * used to be written out here AND in the router, and the two drifted —
     * names that the catalog did not have were dropped silently on the way
     * through, so the panel quietly rendered a shorter set than either list
     * described. The first /rails call now omits `metrics` entirely and
     * adopts whatever came back, with the slots that resolved to nothing
     * named on screen. */
    /* Each rail is {b, w}: the base column and its own z window. Same
     * argument as the scanner's — the 63/252 disagreement is the reading, so
     * a few of each in one panel says more than either alone. */
    railMetrics: [],
    railDefaults: null,
    rails: null, railsLoading: false, railsError: '',
    railFam: 'skew', railBase: 'skew_30d_25p_atm',

    /* Up to four series. `axis` puts one on the right-hand scale so two
     * metrics in different units can share a pane; `pane` splits them out
     * entirely when the units are too far apart for even a twin axis. */
    seriesSpecs: [{ b: 'skew_30d_25p_atm', axis: 'left', pane: 0 }],
    seriesMode: 'daily',       // daily | intraday
    seriesChart: 'line',       // line | candle
    seriesEnvelope: true,
    seriesSpot: true,          // the faint underlying reference behind it all
    envLo: 0.10, envHi: 0.90, envWindow: 63,

    // ── rows 6–9 state ──────────────────────────────────────────────────
    // Keyed off selectedTicker like the rest of the ticker half, so the
    // universe half still works with nothing selected.

    // Row 6. `cb` holds one payload per curve kind; the skew panel and the
    // term panel render into separate canvases, and the term panel's kind is
    // a toggle between two questions rather than two series.
    cb: {}, cbLoading: {}, cbError: {},
    // From /catalog, which loads before any control that can retarget.
    aliases: {},
    pairFamilies: [],
    pairForTenor: {},

    /* ONE tenor for the page. Every panel that has a tenor follows it.
     *
     * It used to be per-panel — the tent had a picker, the skew curve had its
     * own, the rails carried tenors baked into their column names — so the
     * page could show a 30d tent above 21d rails above a 14d skew reading with
     * nothing saying so. Comparing a structure's cost at one tenor against a
     * distribution built at another is not a subtle error, and the page was
     * inviting it. */
    pageTenor: EQ_DEFAULT_TENOR,
    tenors: EQ_TENORS,
    /* The tenor list as STATE, not derived from whichever payload happens to
     * have arrived. The select's options are rendered from this by x-for, and
     * a <select> whose value is bound before its options exist falls back to
     * its first option — which is how the control read 0d while every panel
     * drew 30d. Holding the list in state means the options and the value are
     * set from the same place, and the template re-asserts the DOM value once
     * the options have rendered. */
    dteOptions: [],
    cbWing: 25,
    termKind: 'term',          // term | skew_term
    // The skew curve's measure (iv is the smile, the default) and the term
    // panel's skew measure. Raw skew is node IV − forward ATM IV; relative is
    // node IV / forward ATM IV − 1 -- the grid's definitions.
    cbMeasure: 'iv',           // iv | raw | rel
    termMeasure: 'raw',        // raw | rel (the skew_term view)
    termDeltas: [25, 75],

    tent: null, tentLoading: false, tentError: '',
    tentLongDelta: 25,

    // Row 7
    sticky: null, stickyLoading: false, stickyError: '',
    grid: null, gridLoading: false, gridError: '',
    gridView: 'iv_minus_atm',

    /* The six universe panels. All follow the page tenor and NONE follow the
     * structure preset: they are universe state at the selected horizon, not
     * anything about a trade. */
    bs: null, breadthLoading: false,
    spotB: null, spotBLoading: false,
    vrpB: null, vrpLoading: false,
    gscat: null, gscatLoading: false, gscatError: '', histLoading: false,
    termState: [], termLoading: false,

    // Row 8. The Path panel has its OWN axis pickers rather than following
    // the Cross-section ones. Sharing them meant scrolling up to change this
    // panel, and left the global scatter showing whatever the ticker panel
    // wanted rather than what was set for cross-sectional work — two panels
    // fighting over one pair of controls.
    tscat: null, tscatLoading: false, tscatError: '',
    tsFamX: 'skew', tsBaseX: 'skew_30d_25p_atm', tsZX: true,
    tsFamY: 'realized_vol', tsBaseY: 'log_ret_7d', tsZY: false,
    svol: null, svolLoading: false, svolError: '',

    // Row 9 — collapsed by default. This is a periodic-curiosity section,
    // not a check-every-time one, and it hits a different (slower, parquet)
    // data path, so it does not load until it is opened.
    oiOpen: false, oi: null, oiLoading: false, oiError: '', oiNote: '',
    oiTab: 'profile',          // profile | doi | flow
    oiDate: '', oiDates: [], oiDoiN: 5, oiLookback: 252,
    oiSide: 'all',             // all | call | put
    oiRef: null,               // {spot, call, put} reference levels
    oiFlowCall: null, oiFlowPut: null,   // per-session weighted strike paths
    oiFlowZoom: 1,             // multiplier on the measured strike half-range
    /* DTE bands in the chain endpoints' "lo-hi" form, MULTI-select: the
     * endpoints take a CSV of bands, so 0-7 + 8-14 + 15-30 composes into
     * 0-30 without needing a band for every span anyone might want.
     * Empty = every expiry.
     *
     * Deliberately NOT the 1m/3m/6m span buttons: those move the lookback,
     * which is a different axis from which expiries are counted. */
    oiDteSel: [],
    // Finer than the first cut. 0–30 lumped the weekly, the monthly and the
    // next-month expiry into one bucket, which is most of what anyone trading
    // this style is trying to separate.
    oiDteBands: [
      { v: '',         label: 'all' },
      { v: '0-7',      label: '0–7' },
      { v: '8-14',     label: '8–14' },
      { v: '15-30',    label: '15–30' },
      { v: '31-60',    label: '31–60' },
      { v: '61-180',   label: '61–180' },
      { v: '181-3650', label: '180+' },
    ],

    ser: null, serLoading: false, serError: '',
    serFam: 'skew', serBase: 'iv_30d_atm',
    // pane index -> series names candle mode could not draw there
    candleDropped: {},

    // ── scatter ──────────────────────────────────────────────────────────
    // The working structure's cross-section presets (see EQ_PRESET_LABEL_MAX).
    presets: [],
    defaultPresets: [],
    presetNote: '',
    presetDraft: null,         // the name being typed while adding one, else null
    presetError: '',
    presetsDirty: false,       // changed since the structure was applied / saved
    presetsSeeded: false,      // the neutral page's defaults placed once
    presetLabelMax: EQ_PRESET_LABEL_MAX,

    /* Structure presets: a named bundle that reconfigures the page for one
     * trade — tenor, rails, scanner columns and filters, scatter axes.
     *
     * Not a panel. A per-structure panel would duplicate the tent,
     * sticky-strike and rails into a second place and need rebuilding for
     * every new structure; this is a preset over controls that already exist.
     *
     * The definitions live server-side in app/equity_presets.py and arrive
     * already RESOLVED against the catalog, because column names in a preset
     * are literals and literals are the one thing on this page with no lookup
     * behind them. */
    structures: [],
    activeStructure: '',
    structureNote: '',
    structureName: '',
    structureSaving: false,
    activePreset: '',
    xFam: 'skew', xBase: 'skew_30d_25p_atm', xZ: true,
    yFam: 'realized_vol', yBase: 'log_ret_7d', yZ: false,
    colorBase: '',
    cs: null, us: null,
    csLoading: false, csError: '',

    // ── scanner ──────────────────────────────────────────────────────────
    scanOpen: true,
    // Each column is {b, w, lock}: base column, its OWN z window, and whether
    // a tenor change moves it. `w` is 'val' | 63 | 252.
    scanCols: EQ_DEFAULT_SCAN_COLS.map(c => ({ ...c })),
    scanFilters: [],
    scanSort: '', scanDir: 'desc',
    scan: null, scanLoading: false, scanError: '',
    pickFam: 'skew', pickBase: 'skew_30d_25p_atm', pickZ: true,
    windows: EQ_WINDOWS,
    filterDraft: false,
    filtFam: 'skew', filtBase: 'skew_30d_25p_atm', filtZ: true,
    filtOp: 'gt', filtVal: '1.5',
    filterOps: EQ_FILTER_OPS,

    // ── lifecycle ────────────────────────────────────────────────────────

    /* The ticker header sticks beneath the control bar, and the bar's height
     * depends on how it wraps — which depends on the viewport. Measured rather
     * than guessed, so the two never overlap at an awkward width. */
    /* Called after any change that resizes a panel — full-screen in or out,
     * a note popover opening over a chart. Chart.js instances are responsive
     * and listen for window resize, so one synthetic event re-measures every
     * chart on the page without this having to know which ones exist.
     *
     * nextTick lets Alpine apply the class, rAF lets the browser lay out
     * against it; firing before either leaves the chart sized to the old box.
     */
    relayout() {
      this.$nextTick(() => requestAnimationFrame(() => {
        window.dispatchEvent(new Event('resize'));
      }));
    },

    syncCtrlHeight() {
      const el = document.getElementById('eq-ctrl');
      if (!el) return;
      const h = Math.round(el.getBoundingClientRect().height);
      if (h > 0) document.documentElement.style.setProperty('--eq-ctrl-h', h + 'px');
    },

    async init() {
      this.syncCtrlHeight();
      window.addEventListener('resize', () => this.syncCtrlHeight());
      await this.loadCatalog();
      if (this.catError) return;
      this.pruneTickerDefaults();
      this.syncFamilies();
      // Any later change of a metric (preset, tenor retarget, a card click)
      // brings its family with it.
      if (this.$watch) {
        for (const [, base] of EQ_PICKER_PAIRS) this.$watch(base, () => this.syncFamilies());
      }
      await this.loadStructures();
      this.checkPresets();
      await this.loadCalendar();
      await this.reloadAll();
    },

    /* The rail and series defaults are written as column names, and the
     * catalog is the whitelist those names have to survive: /rails and
     * /series reject an unknown column with a 400 rather than skipping it,
     * so one retired metric in the default list would take the whole panel
     * down instead of costing it one row. Pruned once, here, against what
     * the catalog actually returned. */
    pruneTickerDefaults() {
      // railMetrics starts empty and is filled from the server's resolution,
      // so there is nothing to prune on the first pass.
      this.railMetrics = this.railMetrics.filter(r => this.byCol[r.b]);
      this.seriesSpecs = this.seriesSpecs.filter(s => this.byCol[s.b]);
      if (!this.seriesSpecs.length) {
        const first = this.firstMetric(this.families[0] || '');
        if (first) this.seriesSpecs.push({ b: first, axis: 'left', pane: 0 });
      }
      if (!this.byCol[this.railBase]) this.railBase = this.firstMetric(this.railFam);
      if (!this.byCol[this.serBase]) this.serBase = this.firstMetric(this.serFam);
      if (!this.byCol[this.tsBaseX]) this.tsBaseX = this.firstMetric(this.tsFamX);
      if (!this.byCol[this.tsBaseY]) this.tsBaseY = this.firstMetric(this.tsFamY);

      // Scanner columns and filters go through the alias first, then drop if
      // they still do not resolve -- a column the catalog has never heard of
      // would 400 the whole scan rather than cost it one column.
      this.scanCols = this.scanCols
        .map(c => ({ ...c, b: this.aliasIfMissing(c.b) }))
        .filter(c => this.byCol[c.b]);
      this.scanFilters = this.scanFilters
        .map(f => ({ ...f, b: this.aliasIfMissing(f.b) }))
        .filter(f => this.byCol[f.b]);
    },

    async loadCatalog() {
      try {
        const j = await eqGetJson('/api/equity-iv/catalog');
        if (j.error) { this.catError = j.error; this.csError = j.error; return; }
        this.metrics = j.metrics;
        this.families = j.families;
        const by = {}, byFam = {}, zb = {};
        for (const m of j.metrics) {
          by[m.column_name] = m;
          if (m.form === 'base') {
            (byFam[m.family] = byFam[m.family] || []).push(m);
          } else if (m.form === 'z_63' && m.base_column) {
            zb[m.base_column] = true;
          }
        }
        this.byCol = by;
        this.baseByFamily = byFam;
        this.zBases = zb;
        this.aliases = j.aliases || {};
        this.pairFamilies = j.pair_families || [];
        this.pairForTenor = j.pair_for_tenor || {};
        if (j.tenors_grid && j.tenors_grid.length) this.tenors = j.tenors_grid;
      } catch (e) {
        this.catError = String(e.message || e);
        this.csError = this.catError;
      }
    },

    async loadStructures() {
      try {
        // No `tenor` parameter. That is an OVERRIDE, and passing the page's
        // current tenor here re-stamps every preset with it — which silently
        // discarded the tenor a preset was saved at. Each comes back resolved
        // at its own.
        const j = await eqGetJson('/api/equity-iv/structures');
        if (j.error) { this.structureNote = j.error; return; }
        this.structures = j.structures || [];
        this.defaultPresets = j.default_scatter_presets || [];
        // The neutral page's collection, once: a later re-list (after a Save)
        // must not overwrite the working collection.
        if (!this.presetsSeeded && !this.activeStructure) {
          this.presets = eqClone(this.defaultPresets);
          this.markActivePreset();
        }
        this.presetsSeeded = true;
        // Anything a preset names that the catalog does not have is reported
        // rather than dropped: a structure quietly one rail short is a
        // structure that looks like it worked.
        const bad = this.structures.flatMap(s =>
          (s.unresolved || []).map(u => `${s.name}/${u.where}: ${u.column}`));
        this.structureNote = bad.length
          ? `Unresolved columns: ${bad.join('; ')}. Those controls will be short `
            + `an entry — the preset names a column the catalog does not have.`
          : '';
      } catch (e) {
        this.structureNote = String(e.message || e);
      }
    },

    /* Apply one. The preset's tenor becomes the PAGE tenor, and the server has
     * already retargeted every {t}d name in it to that tenor — so a preset is
     * a starting point rather than a fixed snapshot, and moving the tenor
     * afterwards moves the whole bundle with it. */
    /* Toggle. Clicking the active chip clears rather than re-applying it.
     *
     * Without this a structure was a one-way door: its FILTERS narrow the
     * scanner, and with no way off the preset the tickers it excluded could
     * only be got back by reloading the page. A control that can only be
     * turned on is not a control. */
    toggleStructure(s) {
      if (s && this.activeStructure === s.key) this.clearStructure();
      else this.applyStructure(s);
    },

    /* Back to the neutral page: the default columns, NO filters, the default
     * tenor, and the server's own rail set.
     *
     * Restoring the DEFAULTS rather than whatever was on screen before the
     * preset is the predictable choice — "clear" meaning "undo one step" would
     * depend on how you arrived, and after two presets in a row nobody knows
     * what it would restore. */
    clearStructure() {
      this.activeStructure = '';
      this.structureName = '';
      this.structureNote = '';
      this.pageTenor = EQ_DEFAULT_TENOR;
      this.scanCols = EQ_DEFAULT_SCAN_COLS.map(c => ({ ...c }));
      this.scanFilters = [];
      this.scanSort = '';
      this.scanDir = 'desc';
      // Emptied so /rails resolves its own default slots again, the same way
      // it does on a cold load.
      this.railMetrics = [];
      this.railDefaults = null;
      this.presets = eqClone(this.defaultPresets);
      this.presetsDirty = false;
      this.presetDraft = null;
      this.activePreset = '';
      this.reloadAll();
    },

    applyStructure(s) {
      if (!s) return;
      this.pageTenor = s.tenor;
      this.activeStructure = s.key;
      this.structureName = s.builtin ? `${s.name} copy` : s.name;

      if (s.rails && s.rails.length) {
        this.railMetrics = s.rails.map(r => ({ b: r.b, w: r.w || this.zWindow }));
      }
      if (s.scanner_columns && s.scanner_columns.length) {
        this.scanCols = s.scanner_columns.map(c => ({
          b: c.b, w: c.w == null ? 'val' : c.w, lock: !!c.lock,
        }));
      }
      this.scanFilters = (s.scanner_filters || []).map(f => ({
        b: f.b, w: f.w == null ? 'val' : f.w, op: f.op, v: f.v,
      }));
      if (s.scanner_sort) {
        this.scanSort = this.resolveCol(s.scanner_sort);
        this.scanDir = s.scanner_sort.dir || 'desc';
      }
      const ax = (spec, which) => {
        if (!spec) return;
        const m = this.byCol[spec.b];
        if (!m) return;
        if (which === 'x') { this.xFam = m.family; this.xBase = spec.b; this.xZ = !!spec.z && this.hasZ(spec.b); }
        else               { this.yFam = m.family; this.yBase = spec.b; this.yZ = !!spec.z && this.hasZ(spec.b); }
      };
      ax(s.scatter_x, 'x');
      ax(s.scatter_y, 'y');
      // The structure's OWN collection, copied: editing it on the page must
      // not reach back into the listed structure (or a copy made from it).
      this.presets = eqClone(s.scatter_presets == null ? this.defaultPresets : s.scatter_presets);
      this.presetsDirty = false;
      this.presetDraft = null;
      this.presetError = '';
      this.activePreset = '';
      this.presetNote = '';
      this.checkPresets();

      this.reloadAll();
    },

    /** The current configuration, in the shape the server stores. */
    currentStructureBody() {
      return {
        tenor: this.pageTenor,
        rails: this.railMetrics.map(r => ({ b: r.b, w: r.w })),
        scanner_columns: this.scanCols.map(c => ({ b: c.b, w: c.w, lock: !!c.lock })),
        scanner_filters: this.scanFilters.map(f => ({ b: f.b, w: f.w, op: f.op, v: f.v })),
        scanner_sort: this.scanSort
          ? { b: this.scanSort, w: 'val', dir: this.scanDir } : null,
        scatter_x: { b: this.xBase, z: this.xZ },
        scatter_y: { b: this.yBase, z: this.yZ },
        // Always sent, empty included: an empty collection is a choice.
        scatter_presets: eqClone(this.presets),
      };
    },

    async saveStructure() {
      const name = (this.structureName || '').trim();
      if (!name) { this.structureNote = 'Give the preset a name first.'; return; }
      this.structureSaving = true;
      try {
        const r = await fetch('/api/equity-iv/structures', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name, ...this.currentStructureBody() }),
        });
        if (!r.ok) {
          const t = await r.text();
          let detail = t;
          try { detail = JSON.parse(t).detail || t; } catch (e) { /* not JSON */ }
          this.structureNote = detail;
          return;
        }
        this.structureNote = '';
        this.presetsDirty = false;
        await this.loadStructures();
        const hit = this.structures.find(s => s.name === name);
        if (hit) this.activeStructure = hit.key;
      } catch (e) {
        this.structureNote = String(e.message || e);
      } finally {
        this.structureSaving = false;
      }
    },

    async deleteStructure(s) {
      // Built-ins are not rows, so there is nothing to delete -- and the
      // button is not offered for them.
      if (!s || s.builtin || s.id == null) return;
      try {
        const r = await fetch(`/api/equity-iv/structures/${s.id}`, { method: 'DELETE' });
        if (!r.ok) { this.structureNote = `Delete failed: ${r.status}`; return; }
        if (this.activeStructure === s.key) this.activeStructure = '';
        await this.loadStructures();
      } catch (e) {
        this.structureNote = String(e.message || e);
      }
    },

    /** Load a built-in, then save it under a new name. Built-ins stay fixed. */
    duplicateStructure(s) {
      this.applyStructure(s);
      this.structureName = `${s.name} copy`;
    },

    structureTitle(s) {
      const bits = [s.note || s.name, `tenor ${s.tenor}d`];
      if (s.rails) bits.push(`${s.rails.length} rails`);
      if (s.scanner_columns) bits.push(`${s.scanner_columns.length} scanner columns`);
      if (s.builtin) bits.push('built-in — duplicate it to edit');
      return bits.join('\n');
    },

    async loadCalendar() {
      try {
        const j = await eqGetJson('/api/equity-iv/calendar');
        this.dates = j.dates || [];
        if (this.dates.length) {
          this.date = this.dates[0].date;
          this.snapshots = this.dates[0].snapshots;
          // Latest available snapshot, not the first — opening the page at
          // 11am should show 10:55, not the morning bucket.
          this.snapshot = this.snapshots[this.snapshots.length - 1];
        }
      } catch (e) {
        this.csError = String(e.message || e);
      }
    },

    onDateChange() {
      const hit = this.dates.find(d => d.date === this.date);
      this.snapshots = hit ? hit.snapshots : [];
      if (this.snapshots.length && !this.snapshots.includes(this.snapshot)) {
        this.snapshot = this.snapshots[this.snapshots.length - 1];
      }
      this.reloadAll();
    },

    async reloadAll() {
      await Promise.all([
        this.loadCrossSection(), this.loadScanner(), this.loadTicker(),
        this.loadGlobalPanels(),
      ]);
    },

    // ── catalog helpers ──────────────────────────────────────────────────

    metricsFor(family) { return this.baseByFamily[family] || []; },

    firstMetric(family) {
      const list = this.metricsFor(family);
      return list.length ? list[0].column_name : '';
    },

    hasZ(base) { return !!this.zBases[base]; },

    /* Names that moved upstream, so a default written for one side of a
     * migration still resolves on the other. TRANSITIONAL: delete once the
     * RV-window rename has run everywhere. The catalog is the arbiter — an
     * alias is only used when the written name is absent and the alias is
     * present, so this can never override a live column. */
    aliasIfMissing(col) {
      if (this.byCol[col]) return col;
      const alias = this.aliases[col];
      return (alias && this.byCol[alias]) ? alias : col;
    },

    /** Base column + the val/z toggle -> the column actually queried. */
    resolve(base, useZ) {
      if (!base) return '';
      return (useZ && this.hasZ(base)) ? `${base}_z_${this.zWindow}` : base;
    },

    /* A "?" note opens IN the flow and lengthens its panel. The panels beside
     * it in the same grid row would stretch to match and resize their charts,
     * so each is held at the height it had, measured here -- on the click,
     * before the note is shown. `open` is the note's state BEFORE the click.
     * Released (releaseNeighbours, from each panel's x-effect) once no note in
     * that row is open, however it closed (the "?" or Esc). */
    holdNeighbours(btn, open) {
      if (open) return;
      const sec = btn.closest('.eq-section');
      const box = sec && sec.parentElement;
      if (!box) return;
      for (const el of box.children) {
        if (el === sec || el.dataset.noteHold || el.classList.contains('note-open')) continue;
        if (el.classList.contains('eq-rz-col') || el.classList.contains('eq-rz-row')) continue;
        const h = el.getBoundingClientRect().height;
        if (!h) continue;
        el.style.alignSelf = 'start';
        el.style.minHeight = h + 'px';
        el.dataset.noteHold = '1';
      }
      // ...and this panel's own visual keeps its size: in a row taller than
      // the panel's content (a dragged row), the note would otherwise take its
      // space out of the chart instead of lengthening the panel.
      for (const el of sec.children) {
        if (el.classList.contains('eq-note') || el.dataset.noteHold) continue;
        if (getComputedStyle(el).flexGrow === '0') continue;
        const h = el.getBoundingClientRect().height;
        if (!h) continue;
        el.style.flex = `0 0 ${h}px`;
        el.dataset.noteHold = '1';
      }
    },

    releaseNeighbours(sec) {
      if (!sec) return;
      if (!sec.classList.contains('note-open')) {
        for (const el of sec.children) {
          if (!el.dataset.noteHold) continue;
          el.style.flex = '';
          delete el.dataset.noteHold;
        }
      }
      const box = sec.parentElement;
      if (!box || [...box.children].some(el => el.classList.contains('note-open'))) return;
      for (const el of box.children) {
        if (!el.dataset.noteHold) continue;
        el.style.alignSelf = '';
        el.style.minHeight = '';
        delete el.dataset.noteHold;
      }
    },

    /** A panel row's resize handles and saved size (see eqRzInit). */
    rzInit(el) { eqRzInit(el); },

    /** Every row back to its default size, and the saved layout forgotten. */
    rzReset() {
      try { localStorage.removeItem(EQ_RZ_KEY); } catch (e) { /* private mode */ }
      document.querySelectorAll('.eq-rz').forEach(row => {
        row.__rzWeights = null;
        eqRzApply(row, null);
        eqRzPlace(row);
      });
      this.relayout();
    },

    unitsOf(col) { return eqDispUnits(this.byCol[col]); },
    dispUnits(m) { return eqDispUnits(m); },
    metricLabel(col) { const m = this.byCol[col]; return m ? eqMetricLabel(m) : col; },
    famLabel(f) { return EQ_FAMILY_LABELS[f] || f; },
    /* The family pickers, alphabetical by what they SHOW. `families` itself
     * stays as the server sorted it, so nothing that falls back to
     * families[0] moves. */
    familyOptions() {
      return this.families.slice().sort((a, b) =>
        this.famLabel(a).localeCompare(this.famLabel(b)));
    },

    /* Each picker's family follows its metric. The defaults were written as
     * two literals per pair and drifted (the history picker opened on family
     * `skew` with metric iv_30d_atm), and a preset or a retarget sets the
     * metric alone in places. The metric is what is queried, so it wins. */
    syncFamilies() {
      for (const [fam, base] of EQ_PICKER_PAIRS) {
        const m = this.byCol[this[base]];
        if (m && this[fam] !== m.family) this[fam] = m.family;
      }
    },
    describe(col) { const m = this.byCol[col]; return m ? m.description : col; },

    xCol() { return this.resolve(this.xBase, this.xZ); },
    yCol() { return this.resolve(this.yBase, this.yZ); },
    colorCol() {
      if (!this.colorBase) return '';
      // Colour answers "how unusual", so prefer the z form when one exists —
      // a diverging ramp needs a meaningful zero.
      return this.resolve(this.colorBase, this.hasZ(this.colorBase));
    },
    xUnits() { return this.unitsOf(this.xCol()); },
    colorUnits() { return this.unitsOf(this.colorCol()); },

    colorChoices() {
      const out = [];
      for (const f of this.families) {
        for (const m of this.metricsFor(f)) {
          if (m.units === 'text' || m.units === 'timestamp' || m.units === 'bool') continue;
          out.push(m);
        }
      }
      return out;
    },

    // ── control handlers ─────────────────────────────────────────────────

    setZWindow(w) {
      if (this.zWindow === w) return;
      this.zWindow = w;
      this.reloadAll();
    },

    /* The history window is the distribution every percentile on the page is
     * taken over, so it drives the rails, the cards' percentiles and the
     * series span as well as the universe stats. Leaving the ticker half on
     * the old window would put a 3M percentile beside a 2Y one with nothing
     * on screen saying they disagree. */
    setHistWindow(w) {
      if (this.histWindow === w) return;
      this.histWindow = w;
      this.loadUniverseStats();
      this.loadTicker();
    },

    toggleExtrap() {
      this.excludeExtrap = !this.excludeExtrap;
      this.reloadAll();
    },

    onFamilyChange(axis) {
      if (axis === 'x') {
        this.xBase = this.firstMetric(this.xFam);
        if (!this.hasZ(this.xBase)) this.xZ = false;
      } else {
        this.yBase = this.firstMetric(this.yFam);
        if (!this.hasZ(this.yBase)) this.yZ = false;
      }
      this.onAxisChange();
    },

    setAxisForm(axis, useZ) {
      const base = axis === 'x' ? this.xBase : this.yBase;
      if (useZ && !this.hasZ(base)) return;   // no z variant — the toggle is inert
      if (axis === 'x') this.xZ = useZ; else this.yZ = useZ;
      this.onAxisChange();
    },

    onAxisChange() {
      this.activePreset = '';
      this.presetNote = '';
      this.loadCrossSection();
    },

    applyPreset(p) {
      // The preset's columns are written at one tenor; the PAGE tenor wins.
      // Applying 30d columns while the control reads 7d would leave the page
      // saying one thing and showing another, which is the divergence the
      // single tenor control exists to prevent.
      //
      // The alias runs FIRST, because a name that no longer exists cannot be
      // retargeted — retarget() returns its input unchanged for anything it
      // cannot resolve, which is indistinguishable from "already correct".
      const missed = [];
      const setAxis = (which, spec) => {
        const col = this.retarget(this.aliasIfMissing(spec.b), this.pageTenor);
        const m = this.byCol[col];
        if (!m) {
          // Retaining the previous axis here is what made this take several
          // clicks to notice: the button appeared to do half its job. Say it.
          missed.push(`${which}: ${spec.b}`);
          return;
        }
        if (which === 'x') { this.xFam = m.family; this.xBase = col; this.xZ = spec.z && this.hasZ(col); }
        else               { this.yFam = m.family; this.yBase = col; this.yZ = spec.z && this.hasZ(col); }
      };
      setAxis('x', p.x);
      setAxis('y', p.y);
      // Colour only when the preset recorded one ('' = none). The defaults
      // record none, so applying one leaves the colour as it was -- as the
      // hardcoded buttons always did.
      if (p.color !== undefined) {
        if (!p.color) this.colorBase = '';
        else {
          const col = this.retarget(this.aliasIfMissing(p.color), this.pageTenor);
          if (this.byCol[col]) this.colorBase = col;
          else missed.push(`colour: ${p.color}`);
        }
      }
      if (missed.length) {
        this.presetNote = `"${p.label}" could not set ${missed.join(' and ')} — `
          + `no such column in the catalog, so that axis still shows what it did `
          + `before. The preset names a column that has been renamed or removed.`;
        this.activePreset = '';
      } else {
        this.presetNote = '';
        this.activePreset = p.label;
      }
      this.loadCrossSection();
    },

    /* Every preset checked once, at load, against the catalog that actually
     * came back. A literal column name is the one thing on this page with no
     * lookup behind it, so it is the one thing a rename can break silently —
     * and finding out on the third click of a button that half-works is a bad
     * way to find out. */
    checkPresets() {
      const bad = [];
      for (const p of this.presets) {
        const specs = [['x', p.x], ['y', p.y]];
        if (p.color) specs.push(['colour', { b: p.color }]);
        for (const [which, spec] of specs) {
          const col = this.aliasIfMissing(spec.b);
          if (!this.byCol[col]) bad.push(`${p.label} (${which}: ${spec.b})`);
        }
      }
      this.presetNote = bad.length
        ? `Presets naming columns the catalog does not have: ${bad.join('; ')}. `
          + `Those buttons will not set that axis.`
        : '';
    },

    /** Selecting re-renders the scatter to move the highlight ring. The
     *  re-render is deferred a tick because this is also called from the
     *  chart's own onClick, and destroying a Chart from inside its event
     *  dispatch is asking for trouble. */
    selectTicker(t) {
      this.selectedTicker = t;
      setTimeout(() => this.renderScatter(), 0);
      this.loadTicker();
    },

    // ── cross-section ────────────────────────────────────────────────────

    async loadCrossSection() {
      if (!this.date || !this.snapshot || this.catError) return;
      this.csLoading = true; this.csError = '';
      try {
        const q = new URLSearchParams({
          x: this.xCol(), y: this.yCol(),
          date: this.date, snapshot: this.snapshot,
          exclude_extrapolated: String(this.excludeExtrap),
        });
        const cc = this.colorCol();
        if (cc) q.set('color', cc);
        const j = await eqGetJson('/api/equity-iv/cross-section?' + q.toString());
        if (j.error) { this.csError = j.error; this.cs = null; }
        else {
          this.cs = j;
          this.slice = { date: j.date, snapshot: j.snapshot, source: this.dominantSource(j.points) };
          this.renderScatter();
          // NOT renderHistogram(). That panel reads its own metric from
          // /universe-stats now; re-rendering it on a cross-section load was
          // the tie that made it follow the scatter's x axis.
        }
      } catch (e) {
        this.csError = String(e.message || e);
        this.cs = null;
      } finally {
        this.csLoading = false;
      }
      // The histogram used to hang off this call, back when it followed the
      // scatter's x axis. It names its own metric now and loads with the
      // rest of the universe row, so pulling it from here is what stops the
      // page fetching /universe-stats twice on every reload.
    },

    /** `live` rows were captured at an arbitrary instant and rounded to the
     *  grid bucket; `exact` rows come from the anchored historical record.
     *  The header shows whichever describes the slice. */
    dominantSource(points) {
      if (!points || !points.length) return '';
      const live = points.filter(p => p.source === 'live').length;
      return live > points.length / 2 ? 'live' : 'exact';
    },

    /* (b) Breadth over time. A LINE, deliberately — the histogram beside it
     * is already a distribution, and a second one would add a shape rather
     * than a fact. This one answers whether today's distribution is itself
     * unusual, which a histogram cannot. */
    /* Shared shape for the four small percent-of-universe time series.
     * They differ only in their data and their labels, and four copies of a
     * Chart config diverge silently -- one of them keeps an axis the others
     * lost, and nobody notices until the panels stop being comparable. */
    pctLineChart(el, labels, sets, opts = {}) {
      const self = this;
      return eqChart(el.getContext('2d'), {
        type: 'line',
        data: { labels, datasets: sets.map(s => ({
          label: s.label, data: s.data,
          borderColor: s.color, borderWidth: 1.25, tension: 0,
          borderDash: s.dash || [],
          // Today marked and hollow, for the reason the History line marks
          // it: at an intraday bucket it is a partial session, and a solid
          // dot would claim a settled reading.
          pointRadius: s.data.map((_, i) =>
            (opts.markLast && i === s.data.length - 1) ? 3.5 : 0),
          pointBackgroundColor: EQ_SURF,
          pointBorderColor: s.color, pointBorderWidth: 1.5,
          fill: s.fill ? { target: 'origin', above: self.rgba(s.color, 0.10) } : false,
          spanGaps: !!s.spanGaps,
        })) },
        options: {
          responsive: true, maintainAspectRatio: false, animation: false,
          layout: { padding: { right: 8 } },
          interaction: { mode: 'index', intersect: false },
          scales: {
            x: { grid: { display: false },
                 ticks: { maxTicksLimit: 4, maxRotation: 0, font: { size: 8 } } },
            y: Object.assign({
                 grid: { color: 'rgba(255,255,255,0.05)' },
                 ticks: { callback: v => v.toFixed(0) + '%', font: { size: 8 },
                          maxTicksLimit: 4 },
               }, opts.y || {}),
          },
          plugins: {
            // A legend, because these panels now carry two lines each and an
            // unlabelled pair is a decoration.
            legend: { display: sets.length > 1, position: 'bottom',
                      labels: { boxWidth: 8, boxHeight: 8, font: { size: 8 },
                                padding: 4, usePointStyle: true,
                                pointStyle: 'line' } },
            tooltip: { callbacks: {
              label: it => it.parsed.y == null ? ''
                : `${it.dataset.label}: ${it.parsed.y.toFixed(1)}%`,
            } },
          },
        },
      });
    },

    /* (b) Breadth over time, BOTH TAILS. A line rather than a second
     * histogram: the panel beside it is already a distribution, and
     * repeating that form would add a shape rather than a fact. This one
     * says whether today's distribution is itself unusual, which a histogram
     * of today cannot.
     *
     * Two lines because breadth in one direction is not the complement of
     * the other. 8% rich with 6% cheap is a dispersed universe -- plenty to
     * pick from on both sides; 8% rich with 0% cheap is a directional one,
     * where the rich names are rich because everything is. Same top line,
     * opposite trade. */
    renderBreadth() {
      if (typeof Chart === 'undefined') return;
      if (EQ_CHARTS.breadth) { EQ_CHARTS.breadth.destroy(); EQ_CHARTS.breadth = null; }
      this.$nextTick(() => {
        const el = document.getElementById('eq-breadth');
        if (!el) return;
        const b = this.breadthSeries();
        if (!b.length) return;
        const t = this.breadthToday();
        const labels = b.map(r => r.date).concat(t ? ['today'] : []);
        EQ_CHARTS.breadth = this.pctLineChart(el, labels, [
          { label: 'rich  > +1.5σ', color: EQ_BLUE, fill: true,
            data: b.map(r => r.hot).concat(t ? [t.hot] : []) },
          { label: 'cheap < −1.5σ', color: EQ_PINK,
            data: b.map(r => r.cold).concat(t ? [t.cold] : []) },
        ], { markLast: !!t, y: { min: 0 } });
      });
    },

    /* (f) VRP breadth. /universe-stats with the threshold at zero, so
     * `n_hot` is the count of names with a POSITIVE premium -- no z, no
     * second endpoint, the raw column against zero.
     *
     * The level is the reading here, not the tail: this asks how broadly the
     * usual short-vol trade is being paid at the page tenor. 80% is a
     * universe where selling vol is the default and edge comes from picking;
     * 45% is one where it is a position. */
    renderVrpBreadth() {
      if (typeof Chart === 'undefined') return;
      if (EQ_CHARTS.vrpb) { EQ_CHARTS.vrpb.destroy(); EQ_CHARTS.vrpb = null; }
      this.$nextTick(() => {
        const el = document.getElementById('eq-vrpb');
        if (!el || !this.vrpB) return;
        const s = (this.vrpB.series || []).slice(-60).filter(r => r.n);
        if (!s.length) return;
        const pct = r => 100 * (r.n_hot || 0) / r.n;
        const t = this.vrpB.today && this.vrpB.today.n ? pct(this.vrpB.today) : null;
        EQ_CHARTS.vrpb = this.pctLineChart(el,
          s.map(r => r.date).concat(t == null ? [] : ['today']),
          [{ label: 'VRP > 0', color: EQ_BLUE, fill: true,
             data: s.map(pct).concat(t == null ? [] : [t]) }],
          { markLast: t != null, y: { min: 0, max: 100, ticks: {
              callback: v => v + '%', font: { size: 8 }, stepSize: 50 } } });
      });
    },

    /* (e) Spot breadth today, bucket by bucket.
     *
     * The only panel on this row that moves through the session. Two
     * anchors, drawn on the same axis so the gap between them IS the
     * reading: both at 60% is a universe that opened up and held, 60% and
     * 45% is one that gapped up and has been sold since.
     *
     * The open-anchored line is dashed and usually absent -- the daily bar
     * it comes from is not written until after the close. The panel says
     * pending rather than substituting the 0935 snapshot, which is a price
     * minutes into the session and not the auction print.
     *
     * NO INDEX REFERENCE. SPY/QQQ/IWM were here as benchmark lines, first on
     * a second y axis and then converted onto this one, and both cost the
     * plot width it needed more. The row is an IV view; what the indices did
     * is a question with better answers elsewhere, and borrowing one in was
     * solving a problem this panel does not have. Funds are still counted
     * OUT of the breadth denominator -- an index ETF is a weighted basket of
     * the names being counted -- they are just not drawn. */
    renderSpotBreadth() {
      if (typeof Chart === 'undefined') return;
      if (EQ_CHARTS.spotb) { EQ_CHARTS.spotb.destroy(); EQ_CHARTS.spotb = null; }
      this.$nextTick(() => {
        const el = document.getElementById('eq-spotb');
        if (!el || !this.spotB) return;
        const s = this.spotB.series || [];
        if (!s.length) return;
        const labels = s.map(r => r.snapshot);
        const sets = [
          { label: 'above prior close', color: EQ_BLUE, fill: true,
            data: s.map(r => r.pct_close), spanGaps: true },
        ];
        // Only drawn once the daily bar exists. An all-null dataset would
        // put a legend entry on the panel for a line that is not there.
        if (!this.spotB.open_pending) {
          sets.push({ label: 'above open', color: EQ_PINK, dash: [4, 3],
                      data: s.map(r => r.pct_open), spanGaps: true });
        }
        EQ_CHARTS.spotb = this.pctLineChart(el, labels, sets,
          { y: { min: 0, max: 100, ticks: { callback: v => v + '%',
                 font: { size: 8 }, stepSize: 50 } } });
      });
    },

    /* (c) The universe scatter. Small, unlabelled axes, no ticker labels —
     * at this size the SHAPE is the message: a flat cloud is a different
     * market from a downward slope, and neither needs a name attached. */
    renderGlobalScatter() {
      if (typeof Chart === 'undefined') return;
      if (EQ_CHARTS.gscat) { EQ_CHARTS.gscat.destroy(); EQ_CHARTS.gscat = null; }
      this.$nextTick(() => {
        const el = document.getElementById('eq-gscat');
        if (!el || !this.gscat) return;
        const pts = this.gscat.points.filter(p => p.x != null && p.y != null);
        if (!pts.length) return;
        const self = this;
        EQ_CHARTS.gscat = eqChart(el.getContext('2d'), {
          type: 'scatter',
          data: { datasets: [{
            data: pts.map(p => ({ x: p.x, y: p.y })), parsing: false,
            pointRadius: 2.5, pointHoverRadius: 5, pointBorderWidth: 0,
            // Contango blue, backwardation pink. Not sector: there is no
            // sector table in this database. Term state is the regime filter
            // and the third axis of the same question, so it adds a dimension
            // rather than decorating one.
            pointBackgroundColor: pts.map(p => p.color == null
              ? 'rgba(138,138,138,0.5)'
              : self.rgba(p.color < 1 ? EQ_BLUE : EQ_PINK, 0.6)),
          }] },
          options: {
            responsive: true, maintainAspectRatio: false, animation: false,
            layout: { padding: { right: 8 } },
            scales: {
              x: { grid: { color: 'rgba(255,255,255,0.05)' },
                   ticks: { font: { size: 8 }, maxTicksLimit: 4 } },
              y: { grid: { color: 'rgba(255,255,255,0.05)' },
                   ticks: { font: { size: 8 }, maxTicksLimit: 4,
                            callback: v => (v * 100).toFixed(0) + '%' } },
            },
            plugins: {
              legend: { display: false },
              tooltip: { callbacks: {
                label: it => {
                  const p = pts[it.dataIndex];
                  if (!p) return '';
                  // The y column by name, because the horizon follows the
                  // page tenor -- a bare "%" here was what let a stale "5d
                  // return" label sit under a 21-day number.
                  const yn = (self.gscat && self.gscat.y
                              && self.gscat.y.column_name) || 'return';
                  return `${p.ticker}  ${self.fmtShort(p.x, 'z_score')}σ / `
                       + `${(p.y * 100).toFixed(1)}% ${yn}`;
                },
              } },
              eqZeroLines: { x: true, y: true },
            },
          },
          plugins: [eqZeroLines],
        });
      });
    },

    /* (d) Contango share over 20 sessions, for both term pairs.
     *
     * Neither line is stacked against its complement: contango and
     * backwardation sum to the covered universe, so a stack would spend half
     * the panel drawing the other half's mirror. A term ratio is near/far,
     * so below 1 is contango.
     *
     * TWO pairs, and neither follows the page tenor. The subject is the
     * SHAPE of the curve, and a shape needs two points on it: 7/30 is the
     * front end, where earnings and event risk show up first, and 30/90 is
     * the body, which moves later and less. A single tenor-following line
     * would have drawn a different pair every time the tenor changed and
     * never a divergence between them. */
    renderTermState() {
      if (typeof Chart === 'undefined') return;
      if (EQ_CHARTS.termstate) { EQ_CHARTS.termstate.destroy(); EQ_CHARTS.termstate = null; }
      this.$nextTick(() => {
        const el = document.getElementById('eq-termstate');
        const got = (this.termState || []).filter(j => j && j.series.length);
        if (!el || !got.length) return;
        const pct = r => (r && r.n) ? 100 * r.n_contango / r.n : null;
        // The pairs are fetched independently, so their date arrays can
        // differ by a session if one metric is thin on a day. Keyed by date
        // rather than by index, which would slide one line against the other.
        const dates = Array.from(new Set(
          got.flatMap(j => j.series.map(r => r.date)))).sort();
        const anyToday = got.some(j => j.today);
        const labels = dates.concat(anyToday ? ['today'] : []);
        const sets = got.map(j => {
          const by = new Map(j.series.map(r => [r.date, pct(r)]));
          const data = dates.map(dt => (by.has(dt) ? by.get(dt) : null));
          if (anyToday) data.push(j.today ? pct(j.today) : null);
          return { label: j.pair.label,
                   color: j.pair.color === 'pink' ? EQ_PINK : EQ_BLUE,
                   fill: j.pair.color === 'blue', spanGaps: true, data };
        });
        EQ_CHARTS.termstate = this.pctLineChart(el, labels, sets, {
          markLast: anyToday,
          y: { min: 0, max: 100, ticks: { callback: v => v + '%',
               font: { size: 8 }, stepSize: 50 } },
        });
      });
    },

    /* The three universe stems, resolved at the page tenor. Each panel names
     * its own so no two panels can quietly become the same panel. */
    histCol()    { return this.retarget(EQ_HIST_STEM, this.pageTenor); },
    histZ()      { return this.resolve(this.histCol(), true); },
    breadthCol() { return this.retarget(EQ_BREADTH_STEM, this.pageTenor); },
    breadthZ()   { return this.resolve(this.breadthCol(), true); },
    skewCol()    { return this.retarget(EQ_SCATTER_STEM, this.pageTenor); },
    skewZ()      { return this.resolve(this.skewCol(), true); },
    retCol()     { return this.retarget(EQ_SCATTER_RET, this.pageTenor); },
    vrpCol()     { return this.retarget('vrp_30d', this.pageTenor); },

    /** The term-ratio pair that colours the scatter: the body of the curve. */
    termCol() { return 'term_ratio_30d_90d'; },

    async loadGlobalPanels() {
      await Promise.all([
        this.loadUniverseStats(), this.loadBreadth(), this.loadGlobalScatter(),
        this.loadTermState(), this.loadSpotBreadth(), this.loadVrpBreadth(),
      ]);
    },

    /* (c) Skew against the return, one dot per ticker. The adverse-selection
     * check at universe level: are the rich-skew names the ones that fell? A
     * tight cluster with a flat y is a different universe from a downward
     * slope.
     *
     * Coloured by TERM STATE, not sector. There is no sector table in this
     * database -- no volume, ADV or market-cap column either -- so the spec's
     * "colour by sector" has no source. Term state is the nearest thing that
     * adds a dimension rather than decoration: it is the regime filter, and
     * it is the third axis of the same question.
     *
     * The y axis retargets with the page tenor, so at 30d it plots the
     * 21-trading-day return and at 7d the 5-day one. Note what that return
     * IS, because it is easy to misread: log_ret_Nd runs through the PRIOR
     * session's close, so it does not contain today. Comparing it against a
     * live spot to back out a starting price gives the wrong answer -- the
     * return does not end where the spot is. Panel (e) is the one that moves
     * intraday; this one is settled. */
    async loadGlobalScatter() {
      if (!this.date || !this.snapshot || this.catError) return;
      this.gscatLoading = true; this.gscatError = '';
      try {
        const q = new URLSearchParams({
          x: this.skewZ(), y: this.retCol(),
          date: this.date, snapshot: this.snapshot,
          exclude_extrapolated: String(this.excludeExtrap),
        });
        const tc = this.termCol();
        if (this.byCol[tc]) q.set('color', tc);
        q.set('size', '');
        const j = await eqGetJson('/api/equity-iv/cross-section?' + q);
        if (j.error) { this.gscatError = j.error; this.gscat = null; }
        else { this.gscat = j; this.renderGlobalScatter(); }
      } catch (e) {
        this.gscatError = String(e.message || e); this.gscat = null;
      } finally {
        this.gscatLoading = false;
      }
    },

    /* (b) Breadth over 60 sessions, on the risk reversal.
     *
     * Its own fetch rather than a second read of the histogram's payload:
     * the two panels now name different metrics, and sharing one response
     * was what made them the same panel twice. It also frees the histogram's
     * window control, which had been pinned to 3M so this line would fit. */
    async loadBreadth() {
      if (!this.date || !this.snapshot || this.catError) return;
      const col = this.breadthZ();
      if (!this.byCol[col]) { this.bs = null; return; }
      this.breadthLoading = true;
      try {
        const j = await eqGetJson('/api/equity-iv/universe-stats?'
          + new URLSearchParams({
            metric: col, date: this.date, snapshot: this.snapshot,
            window: '3m',
            exclude_extrapolated: String(this.excludeExtrap),
          }));
        this.bs = j.error ? null : j;
        if (this.bs) this.renderBreadth();
      } catch (e) {
        this.bs = null;
      } finally {
        this.breadthLoading = false;
      }
    },

    /* (d) Contango share over 20 sessions, for BOTH term pairs. The regime
     * filter's CHANGE is the informative part -- 6% to 31% backwardated is a
     * universe repricing the front end, which a single day cannot say -- and
     * two pairs turn that into a shape: the front end going backwardated
     * while the body holds is an event calendar, both going together is a
     * vol shock. */
    async loadTermState() {
      if (!this.date || !this.snapshot || this.catError) return;
      this.termLoading = true;
      try {
        const got = await Promise.all(EQ_TERM_PAIRS.map(async p => {
          if (!this.byCol[p.col]) return null;
          try {
            const j = await eqGetJson('/api/equity-iv/universe-term-state?'
              + new URLSearchParams({
                metric: p.col, date: this.date, snapshot: this.snapshot,
                sessions: '20',
                exclude_extrapolated: String(this.excludeExtrap),
              }));
            return j.error ? null : Object.assign({ pair: p }, j);
          } catch (e) { return null; }
        }));
        this.termState = got.filter(Boolean);
        if (this.termState.length) this.renderTermState();
      } finally {
        this.termLoading = false;
      }
    },

    /* (e) Spot breadth, today only. The one panel on this row that moves
     * through the session: every metric beside it is either a vol reading at
     * the selected bucket or -- in the scatter's case -- a settled daily
     * close series that will not change until tonight.
     *
     * Two anchors. Against last night's close is the gap plus the day;
     * against today's open is the day alone. 60% above yesterday's close
     * with 45% above the open is a universe that gapped up and has been sold
     * since, and one line cannot say that.
     *
     * The open comes from the daily bar, which is not written until after
     * the close -- so for the whole live session the open-anchored line is
     * absent and says so. Drawing the 0935 snapshot in its place would have
     * filled the gap with a number that is not the open. */
    async loadSpotBreadth() {
      if (!this.date || !this.snapshot) return;
      this.spotBLoading = true;
      try {
        const j = await eqGetJson('/api/equity-iv/universe-spot-breadth?'
          + new URLSearchParams({ date: this.date, snapshot: this.snapshot }));
        this.spotB = j.error ? null : j;
        if (this.spotB) this.renderSpotBreadth();
      } catch (e) {
        this.spotB = null;
      } finally {
        this.spotBLoading = false;
      }
    },

    /* (f) VRP breadth: how much of the universe is paid to sell vol at the
     * page tenor, over 60 sessions.
     *
     * No new endpoint -- this is /universe-stats reading the RAW vrp column
     * with the threshold at zero, so `n_hot` is the count above zero by
     * construction. A dedicated endpoint would have been the same GROUP BY
     * with a different name on it. */
    async loadVrpBreadth() {
      if (!this.date || !this.snapshot || this.catError) return;
      const col = this.vrpCol();
      if (!this.byCol[col]) { this.vrpB = null; return; }
      this.vrpLoading = true;
      try {
        const j = await eqGetJson('/api/equity-iv/universe-stats?'
          + new URLSearchParams({
            metric: col, date: this.date, snapshot: this.snapshot,
            window: '3m', hot: '0',
            exclude_extrapolated: String(this.excludeExtrap),
          }));
        this.vrpB = j.error ? null : j;
        if (this.vrpB) this.renderVrpBreadth();
      } catch (e) {
        this.vrpB = null;
      } finally {
        this.vrpLoading = false;
      }
    },

    async loadUniverseStats() {
      if (!this.date || !this.snapshot || this.catError) return;
      const col = this.histZ();
      if (!this.byCol[col]) { this.us = null; return; }
      this.histLoading = true;
      try {
        const q = new URLSearchParams({
          metric: col, date: this.date, snapshot: this.snapshot,
          window: this.histWindow,
          exclude_extrapolated: String(this.excludeExtrap),
        });
        const j = await eqGetJson('/api/equity-iv/universe-stats?' + q.toString());
        this.us = j.error ? null : j;
        if (this.us) this.renderHistogram();
      } catch (e) {
        this.us = null;
      } finally {
        this.histLoading = false;
      }
    },

    /* The last N sessions of breadth, as {date, hot, cold}. Both tails: 8%
     * rich with 6% cheap is a dispersed universe and 8% rich with 0% cheap
     * is a directional one, and one line cannot tell those apart. */
    breadthSeries(n = 60) {
      const s = (this.bs && this.bs.series) || [];
      return s.slice(-n)
        .filter(r => r.n)
        .map(r => ({ date: r.date,
                     hot:  100 * (r.n_hot  || 0) / r.n,
                     cold: 100 * (r.n_cold || 0) / r.n }));
    },

    /* Today's point, taken at the SELECTED snapshot rather than from the
     * history array, which stops before today by construction. */
    breadthToday() {
      const t = this.bs && this.bs.today;
      if (!t || !t.n) return null;
      return { hot: 100 * (t.n_hot || 0) / t.n, cold: 100 * (t.n_cold || 0) / t.n };
    },

    breadthNote() {
      const b = this.breadthSeries();
      if (!b.length) return '';
      const t = this.breadthToday();
      const cur = t || b[b.length - 1];
      const avg = b.reduce((a, r) => a + r.hot, 0) / b.length;
      return `${cur.hot.toFixed(0)}% of the universe above +1.5σ on `
           + `${this.breadthCol()} and ${cur.cold.toFixed(0)}% below −1.5σ, `
           + `against ${avg.toFixed(0)}% rich averaged over ${b.length} `
           + `sessions. Both tails wide is dispersion; one tail wide is a `
           + `direction.`;
    },

    /* σ HERE IS NOT THE σ ON THE TENT PANEL. This one is a z-score: the
     * ticker's own reading against its trailing daily history of the same
     * metric, so "+1.5σ" means 1.5 standard deviations rich RELATIVE TO
     * ITSELF. The tent panel's "sigma" is a move size in price terms
     * (atm_iv × √(dte/365)) and shares nothing with it but the letter. */
    breadthSigmaNote() {
      return 'σ is the stored z-score — the ticker against its own trailing '
           + 'daily history of this metric, not the tent panel\'s move-size '
           + 'sigma (atm_iv × √(dte/365)). Same letter, unrelated quantity.';
    },

    /* Today's spot-breadth readings, for the header line. */
    spotBNote() {
      const j = this.spotB;
      if (!j || !j.series.length) return '';
      const last = j.series[j.series.length - 1];
      let s = `${(last.pct_close ?? 0).toFixed(0)}% of ${last.n} stocks above `
            + `last night's close at ${last.snapshot}`;
      s += j.open_pending
        ? `. The open-anchored line is pending: underlying_ohlc writes today's `
        + `daily bar after the close, so the open is not available yet.`
        : `, ${(last.pct_open ?? 0).toFixed(0)}% above today's open.`;
      if (j.n_fund) s += ` ${j.n_fund} funds excluded from the count.`;
      if (j.n_split) s += ` ${j.n_split} dropped for a split on either session.`;
      return s;
    },

    vrpNote() {
      const s = (this.vrpB && this.vrpB.series) || [];
      const rows = s.slice(-60).filter(r => r.n);
      if (!rows.length) return '';
      const pct = r => 100 * (r.n_hot || 0) / r.n;
      const t = this.vrpB.today && this.vrpB.today.n ? pct(this.vrpB.today) : null;
      const cur = t == null ? pct(rows[rows.length - 1]) : t;
      const avg = rows.reduce((a, r) => a + pct(r), 0) / rows.length;
      return `${cur.toFixed(0)}% of the universe carries a positive premium on `
           + `${this.vrpCol()}, against ${avg.toFixed(0)}% over ${rows.length} `
           + `sessions. Below the average, the usual short-vol trade is being `
           + `paid less than usual across the board — which is a fact about `
           + `the universe, not about any one name in it.`;
    },

    termNote() {
      const got = (this.termState || []).filter(j => j && j.series.length);
      if (!got.length) return '';
      const pct = r => (r && r.n) ? 100 * r.n_contango / r.n : null;
      const parts = got.map(j => {
        const now  = j.today ? pct(j.today) : pct(j.series[j.series.length - 1]);
        const then = pct(j.series[0]);
        if (now == null || then == null) return null;
        const dl = now - then;
        return `${j.pair.label} at ${now.toFixed(0)}% `
             + `(${dl >= 0 ? '+' : ''}${dl.toFixed(0)} pts)`;
      }).filter(Boolean);
      if (!parts.length) return '';
      return `In contango: ${parts.join(', ')} over ${got[0].series.length} `
           + `sessions. The front pair moving while the body holds is an event `
           + `calendar; both moving together is a vol shock. The change is the `
           + `reading, not either level.`;
    },

    csSubtitle() {
      const p = this.presets.find(p => p.label === this.activePreset);
      if (p && p.why) return p.why;
      return `${this.metricLabel(this.xCol())} × ${this.metricLabel(this.yCol())}`;
    },

    /** A preset's hover text: its question, or what it sets. */
    presetTitle(p) {
      const ax = a => `${this.metricLabel(this.aliasIfMissing(a.b))}${a.z ? ' (z)' : ''}`;
      const bits = [`x: ${ax(p.x)}`, `y: ${ax(p.y)}`];
      if (p.color !== undefined) bits.push(`colour: ${p.color ? this.metricLabel(p.color) : 'none'}`);
      return (p.why ? p.why + '\n' : '') + bits.join('\n');
    },

    /** Light the preset matching the axes on screen (the default pair, on load). */
    markActivePreset() {
      // A column matches as written or as retargeted to the page tenor: the
      // page's default axes are not retargeted on load.
      const same = (spec, base, z) => {
        const col = this.aliasIfMissing(spec.b);
        return (col === base || this.retarget(col, this.pageTenor) === base) && !!spec.z === !!z;
      };
      const hit = this.presets.find(p => same(p.x, this.xBase, this.xZ) && same(p.y, this.yBase, this.yZ));
      this.activePreset = hit ? hit.label : '';
    },

    startAddPreset() {
      this.presetDraft = '';
      this.presetError = '';
      this.$nextTick(() => {
        const el = document.getElementById('eq-preset-name');
        if (el) el.focus();
      });
    },

    cancelAddPreset() {
      this.presetDraft = null;
      this.presetError = '';
    },

    /* Add: the cross-section as it stands -- both axes with their value / z
     * form, and the colour (none included) -- under a new name, at the end.
     * It changes the WORKING structure; the structure's Save keeps it. */
    commitAddPreset() {
      const label = String(this.presetDraft || '').trim();
      if (!label) { this.presetError = 'Give the preset a name.'; return; }
      if (label.length > EQ_PRESET_LABEL_MAX) {
        this.presetError = `At most ${EQ_PRESET_LABEL_MAX} characters.`; return;
      }
      if (this.presets.some(p => p.label.toLowerCase() === label.toLowerCase())) {
        this.presetError = `There is already a preset called "${label}".`; return;
      }
      this.presets.push({
        label,
        x: { b: this.xBase, z: !!this.xZ },
        y: { b: this.yBase, z: !!this.yZ },
        color: this.colorBase || '',
      });
      this.activePreset = label;
      this.presetsDirty = true;
      this.presetDraft = null;
      this.presetError = '';
    },

    /* Delete. Never applies the preset and never touches the scatter. */
    deletePreset(i) {
      const p = this.presets[i];
      if (!p) return;
      this.presets.splice(i, 1);
      if (this.activePreset === p.label) this.activePreset = '';
      this.presetsDirty = true;
    },

    /* Why the scatter is empty, when it is. A pair plots only where BOTH
     * axes have a value, so one all-null axis empties the whole panel while
     * looking identical to a data outage. Naming the axis and its count turns
     * a blank chart into a fact about the data. */
    scatterEmptyNote() {
      if (!this.cs || this.csLoading || this.csError) return '';
      const all = this.cs.points || [];
      if (!all.length) return `No rows at ${this.date} ${this.snapshot}.`;
      const plotted = all.filter(p => p.x != null && p.y != null).length;
      if (plotted) return '';
      const nx = all.filter(p => p.x == null).length;
      const ny = all.filter(p => p.y == null).length;
      const ex = this.cs.excluded || {};
      const bits = [];
      if (nx === all.length) bits.push(`${this.xCol()} is null for all ${all.length}`);
      else if (nx) bits.push(`${this.xCol()} null for ${nx}`);
      if (ny === all.length) bits.push(`${this.yCol()} is null for all ${all.length}`);
      else if (ny) bits.push(`${this.yCol()} null for ${ny}`);
      let s = `Nothing to plot: ${bits.join('; ')}.`;
      if (ex.active && (ex.x || ex.y)) {
        s += `  ${(ex.x || 0) + (ex.y || 0)} value(s) were dropped by "exclude `
           + `extrapolated" — turning it off may restore the pair.`;
      }
      s += `  A pair plots only where both axes have a value, so one empty `
         + `axis empties the panel.`;
      return s;
    },

    scatterCounts() {
      if (!this.cs) return { plotted: '—', nulls: '—', fabricated: '—' };
      const pts = this.cs.points;
      const plotted = pts.filter(p => p.x != null && p.y != null).length;
      const fab = pts.filter(p => p.x_extrap || p.y_extrap).length;
      return { plotted, nulls: pts.length - plotted, fabricated: fab };
    },

    /* The colour scale, ONE definition for the dots and the legend strip, over
     * the PLOTTED points (a ticker missing x or y draws no dot, so it must not
     * stretch the scale). Grey sits at 0 for a z-score, else the median. */
    colorScale() {
      const sym = this.colorUnits() === 'z_score';
      const vals = (this.cs ? this.cs.points : [])
        .filter(p => p.x != null && p.y != null && p.color != null)
        .map(p => p.color).sort((a, b) => a - b);
      if (!vals.length) return { lo: 0, mid: 0, hi: 0, sym, n: 0 };
      return {
        lo: vals[0], hi: vals[vals.length - 1], sym, n: vals.length,
        mid: sym ? 0 : vals[Math.floor(vals.length / 2)],
      };
    },

    /* The strip drawn with the dots' own colours at its ends, so a z scale
     * whose short side never reaches full pink shows that too. */
    colorRampStyle() {
      const s = this.colorScale();
      return `background:linear-gradient(90deg,${eqDiverge(s.lo, s.lo, s.hi, s.mid, s.sym)} 0%,`
           + `${EQ_GREY} 50%,${eqDiverge(s.hi, s.lo, s.hi, s.mid, s.sym)} 100%)`;
    },

    // ── rendering ────────────────────────────────────────────────────────

    renderScatter() {
      const el = document.getElementById('eq-scatter');
      if (!el || !this.cs) return;
      if (EQ_CHARTS.scatter) { EQ_CHARTS.scatter.destroy(); EQ_CHARTS.scatter = null; }

      const pts = this.cs.points.filter(p => p.x != null && p.y != null);
      EQ_PTS.scatter = pts;
      // Returning here leaves an empty canvas: no points, no axes, no message
      // — which reads as a broken page rather than as an empty result, and
      // says nothing about WHICH axis emptied it. The panel now reports that
      // instead. skew z x spot-vol beta rendered exactly this way.
      if (!pts.length) return;

      const sizes = pts.map(p => p.size).filter(v => v != null);
      const sMin = sizes.length ? Math.min(...sizes) : 0;
      const sMax = sizes.length ? Math.max(...sizes) : 1;
      const radius = p => {
        if (p.size == null || sMax === sMin) return 6;
        return 4 + 10 * Math.sqrt((p.size - sMin) / (sMax - sMin));
      };

      const useColor = !!this.colorCol();
      const cs = this.colorScale();

      // Extremes get a direct label; everything else is identified on hover.
      const xs = pts.map(p => p.x), ys = pts.map(p => p.y);
      const norm = (v, arr) => {
        const lo = Math.min(...arr), hi = Math.max(...arr);
        return hi === lo ? 0 : (v - lo) / (hi - lo) - 0.5;
      };
      const ranked = pts
        .map((p, i) => ({ i, d: Math.hypot(norm(p.x, xs), norm(p.y, ys)) }))
        .sort((a, b) => b.d - a.d)
        .slice(0, 8)
        .map(r => r.i);
      const selIdx = pts.findIndex(p => p.ticker === this.selectedTicker);
      if (selIdx >= 0 && !ranked.includes(selIdx)) ranked.push(selIdx);

      const self = this;
      let tipN = 1;
      // The last section needs no spacer after it.
      const lastTip = item => {
        const dp = (item.chart.tooltip && item.chart.tooltip.getActiveElements()) || [];
        return dp.length ? dp[dp.length - 1].index : -1;
      };
      EQ_CHARTS.scatter = eqChart(el, {
        type: 'scatter',
        data: {
          datasets: [{
            data: pts.map(p => ({ x: p.x, y: p.y })),
            pointRadius: pts.map(radius),
            pointHoverRadius: pts.map(p => radius(p) + 3),
            backgroundColor: pts.map(p =>
              useColor ? eqDiverge(p.color, cs.lo, cs.hi, cs.mid, cs.sym) : EQ_BLUE),
            // A 2px ring in the surface colour separates overlapping dots.
            // Pink instead when the value rests on a fabricated node, and
            // white when it is the selected ticker — never colour alone.
            borderColor: pts.map(p =>
              p.ticker === self.selectedTicker ? '#ecf0f1'
                : (p.x_extrap || p.y_extrap) ? EQ_PINK : EQ_SURF),
            borderWidth: pts.map(p => (p.ticker === self.selectedTicker ? 3 : 2)),
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          onClick(evt, els) {
            if (!els.length) return;
            const p = EQ_PTS.scatter[els[0].index];
            if (p) self.selectTicker(p.ticker);
          },
          scales: {
            x: {
              grid: { color: 'rgba(255,255,255,0.06)' },
              ticks: { font: { size: 10 }, callback: v => self.fmtShort(v, self.xUnits()) },
              title: { display: true, text: self.metricLabel(self.xCol()), color: '#777', font: { size: 9 } },
            },
            y: {
              grid: { color: 'rgba(255,255,255,0.06)' },
              ticks: { font: { size: 10 }, callback: v => self.fmtShort(v, self.unitsOf(self.yCol())) },
              title: { display: true, text: self.metricLabel(self.yCol()), color: '#777', font: { size: 9 } },
            },
          },
          plugins: {
            legend: { display: false },
            tooltip: {
              backgroundColor: '#3a3a3a', borderColor: '#555', borderWidth: 1,
              titleFont: { size: 11 }, bodyFont: { size: 11 },
              callbacks: {
                // One dot: its ticker is the title, as it always was. A
                // cluster: the title counts them and EACH section gets its
                // own ticker heading, or every block below the first is
                // anonymous. Chart.js builds the title before the body on
                // every update, so the count is current when labels run.
                title: items => {
                  tipN = items.length;
                  if (tipN > 1) return `${tipN} tickers`;
                  const p = EQ_PTS.scatter[items[0].dataIndex];
                  return p ? p.ticker : '';
                },
                beforeLabel: item => {
                  if (tipN < 2) return '';
                  const p = EQ_PTS.scatter[item.dataIndex];
                  return p ? `── ${p.ticker} ──` : '';
                },
                afterLabel: item => (tipN > 1 && item.dataIndex !== lastTip(item)) ? ' ' : '',
                label: item => {
                  const p = EQ_PTS.scatter[item.dataIndex];
                  if (!p) return '';
                  const rows = [
                    `${self.metricLabel(self.xCol())}: ${self.fmt(p.x, self.xUnits())}`,
                    `${self.metricLabel(self.yCol())}: ${self.fmt(p.y, self.unitsOf(self.yCol()))}`,
                    `spot: ${p.spot != null ? p.spot.toFixed(2) : '—'}`,
                    // Labelled "chain" so it is not read as a verdict on the
                    // two axis metrics — those get their own line below.
                    `chain extrap ≤30d: ${p.extrap_rate != null ? (p.extrap_rate * 100).toFixed(1) + '%' : '—'}`,
                  ];
                  if (useColor) rows.push(`${self.metricLabel(self.colorCol())}: ${self.fmt(p.color, self.colorUnits())}`);
                  if (p.x_extrap) rows.push(`⚠ x rests on a fabricated node (${self.depends(self.xCol())})`);
                  if (p.y_extrap) rows.push(`⚠ y rests on a fabricated node (${self.depends(self.yCol())})`);
                  return rows;
                },
              },
            },
            eqZeroLines: {
              x: self.xUnits() === 'z_score',
              y: self.unitsOf(self.yCol()) === 'z_score',
            },
            eqDotLabels: { indices: ranked, selected: this.selectedTicker },
          },
        },
        plugins: [eqZeroLines, eqDotLabels],
      });
    },

    /* Today's distribution of the histogram's OWN metric.
     *
     * It used to bin `this.cs.points` -- the cross-section scatter's payload
     * -- so the panel plotted the scatter's x axis whatever the header said,
     * and a structure preset moved it. Repointing /universe-stats moved the
     * summary numbers and left the bars behind, which is why the axis label
     * and the header disagreed: the label was right. */
    renderHistogram() {
      const el = document.getElementById('eq-hist');
      if (!el || !this.us) return;
      if (EQ_CHARTS.hist) { EQ_CHARTS.hist.destroy(); EQ_CHARTS.hist = null; }

      const rows = (this.us.today_rows || [])
        .filter(r => r.v != null)
        .map(r => ({ ticker: r.ticker, x: r.v }));
      if (!rows.length) return;
      const vals = rows.map(p => p.x);
      const lo = Math.min(...vals), hi = Math.max(...vals);
      const nBins = 20;
      const width = (hi - lo) / nBins || 1;

      const bins = Array.from({ length: nBins }, (_, i) => ({
        lo: lo + i * width, hi: lo + (i + 1) * width, n: 0, tickers: [],
      }));
      for (const p of rows) {
        let i = Math.floor((p.x - lo) / width);
        if (i >= nBins) i = nBins - 1;
        if (i < 0) i = 0;
        bins[i].n += 1;
        bins[i].tickers.push(p.ticker);
      }
      EQ_PTS.hist = bins;

      const sorted = vals.slice().sort((a, b) => a - b);
      const median = sorted.length % 2
        ? sorted[(sorted.length - 1) / 2]
        : (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) / 2;
      let medIdx = Math.floor((median - lo) / width);
      if (medIdx >= nBins) medIdx = nBins - 1;

      const units = (this.us.metric && eqDispUnits(this.us.metric)) || this.xUnits();
      const self = this;
      EQ_CHARTS.hist = eqChart(el, {
        type: 'bar',
        data: {
          labels: bins.map(b => self.fmtShort((b.lo + b.hi) / 2, units)),
          datasets: [{
            data: bins.map(b => b.n),
            backgroundColor: EQ_BLUE,
            borderRadius: 3,
            // A 2px gap of surface between adjacent bars, so the bars read as
            // separate marks rather than one block.
            categoryPercentage: 0.96,
            barPercentage: 0.9,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            x: {
              grid: { display: false },
              ticks: { font: { size: 9 }, maxRotation: 0, autoSkip: true, maxTicksLimit: 8 },
              // No axis title: the panel header already names the column,
              // and a title row costs more height here than it carries.
              // Tick values stay -- they are the scale, not a restatement.
            },
            y: {
              grid: { color: 'rgba(255,255,255,0.06)' },
              ticks: { font: { size: 10 }, precision: 0 },
              title: { display: true, text: 'tickers', color: '#777', font: { size: 9 } },
            },
          },
          plugins: {
            legend: { display: false },
            tooltip: {
              backgroundColor: '#3a3a3a', borderColor: '#555', borderWidth: 1,
              titleFont: { size: 11 }, bodyFont: { size: 11 },
              callbacks: {
                title: items => {
                  const b = EQ_PTS.hist[items[0].dataIndex];
                  return b ? `${self.fmtShort(b.lo, units)} … ${self.fmtShort(b.hi, units)}` : '';
                },
                label: item => {
                  const b = EQ_PTS.hist[item.dataIndex];
                  if (!b) return '';
                  const shown = b.tickers.slice(0, 8).join(' ');
                  return [`${b.n} ticker${b.n === 1 ? '' : 's'}`,
                          shown + (b.tickers.length > 8 ? ` +${b.tickers.length - 8}` : '')];
                },
              },
            },
            eqMedianLine: { index: medIdx, label: self.fmtShort(median, units) },
          },
        },
        plugins: [eqMedianLine],
      });
    },

    // ── scanner ──────────────────────────────────────────────────────────

    colHeader(c) {
      const col = this.resolveCol(c);
      if (this.byCol[col] && this.byCol[col].family in EQ_FAMILY_LABELS) return this.metricLabel(col);
      return col.replace('_z_63', '·z63').replace('_z_252', '·z252');
    },

    /* A filter chip: label, op, and the threshold in the units it was typed in. */
    filterText(f) {
      const col = this.resolveCol(f);
      return `${this.metricLabel(col)} ${f.op} ${eqFromStored(this.byCol[col], f.v)}`;
    },

    /* The unit a threshold is typed in, for the families that differ from
     * storage. Empty for every other family: those are typed as stored. */
    filterUnitHint() {
      if (this.filtZ && this.hasZ(this.filtBase)) return '';
      const u = eqDispUnits(this.byCol[this.filtBase]);
      return u === 'vol_pts' ? 'vol pts (3.5 = 3.5 vol pts)'
           : u === 'ratio_pct' ? '% (5 = 5%)' : '';
    },

    addScanCol() {
      // The page z-window is the DEFAULT for a newly added column, not a
      // constraint on it: the column carries its own from here.
      const w = (this.pickZ && this.hasZ(this.pickBase)) ? this.zWindow : 'val';
      const col = { b: this.pickBase, w, lock: false };
      if (this.scanCols.some(c => c.b === col.b && c.w === col.w)) return;
      this.scanCols.push(col);
      this.loadScanner();
    },

    removeScanCol(i) {
      const gone = this.resolveCol(this.scanCols[i]);
      this.scanCols.splice(i, 1);
      if (this.scanSort === gone) this.scanSort = '';
      this.loadScanner();
    },

    addScanFilter() {
      this.filterDraft = true;
      this.filtFam = this.pickFam;
      this.filtBase = this.pickBase;
      this.filtZ = this.pickZ && this.hasZ(this.pickBase);
    },

    commitFilter() {
      const w = (this.filtZ && this.hasZ(this.filtBase)) ? this.zWindow : 'val';
      // Stored units from here on -- the wire, presets and saved structures all
      // hold the stored value, so nothing saved before this changes meaning.
      const v = (this.filtOp === 'isnull' || this.filtOp === 'notnull') ? ''
              : (w === 'val' ? eqToStored(this.byCol[this.filtBase], this.filtVal)
                             : this.filtVal);
      const f = { b: this.filtBase, w, op: this.filtOp, v };
      this.scanFilters.push(f);
      this.filterDraft = false;
      this.loadScanner();
    },

    removeScanFilter(i) {
      this.scanFilters.splice(i, 1);
      this.loadScanner();
    },

    sortBy(col) {
      if (col === '__ticker') { this.scanSort = ''; this.scanDir = 'asc'; }
      else if (this.scanSort === col) { this.scanDir = this.scanDir === 'desc' ? 'asc' : 'desc'; }
      else { this.scanSort = col; this.scanDir = 'desc'; }
      this.loadScanner();
    },

    async loadScanner() {
      if (!this.date || !this.snapshot || this.catError) return;
      if (!this.scanCols.length) { this.scan = { rows: [], n_rows: 0, truncated: false }; return; }
      this.scanLoading = true; this.scanError = '';
      try {
        const q = new URLSearchParams({
          columns: this.scanCols.map(c => this.resolveCol(c)).join(','),
          date: this.date, snapshot: this.snapshot,
          dir: this.scanDir,
          exclude_extrapolated: String(this.excludeExtrap),
        });
        if (this.scanSort) q.set('sort', this.scanSort);
        for (const f of this.scanFilters) {
          q.append('filter', `${this.resolveCol(f)}:${f.op}:${f.v}`);
        }
        const j = await eqGetJson('/api/equity-iv/scanner?' + q.toString());
        if (j.error) { this.scanError = j.error; this.scan = null; }
        else this.scan = j;
      } catch (e) {
        this.scanError = String(e.message || e);
        this.scan = null;
      } finally {
        this.scanLoading = false;
      }
    },

    /* ── Per-cell extrapolation marking ────────────────────────────────────
     * A cell is marked when the nodes THAT COLUMN depends on are
     * extrapolated — not when the ticker's chain-wide rate is high. The two
     * are routinely different: AAL can sit at 40% chain-wide because its
     * short-tenor 10-delta nodes do not reach, while skew_30d_25p_atm rests
     * only on 25p@30d and atm@30d, both of which are real. Scoring the cell
     * by the ticker rate makes a genuine signal look fabricated.
     *
     * Three distinct absences, deliberately distinguishable:
     *   dim  —    the metric is genuinely null (thin chain, tenor did not
     *             bracket). Absent, not zero.
     *   pink —*   present but excluded by the toggle, because it rests on a
     *             fabricated node.
     *   pink 1.23* shown and suspect: the toggle is off, so the value is
     *             visible but flagged.
     * Before this, the middle case rendered as a dim em dash identical to
     * the first, so "we threw this away" and "there was nothing here" were
     * the same pixel. */

    isFabricated(row, col) { return !!(row.extrap && row.extrap[col]); },

    cellClass(row, col) {
      if (this.isFabricated(row, col)) return 'eq-fab';
      return row.values[col] == null ? 'eq-null' : '';
    },

    cellText(row, col) {
      const v = row.values[col];
      if (v == null) return '—';
      return this.fmt(v, this.unitsOf(col));
    },

    cellTitle(row, col) {
      if (this.isFabricated(row, col)) {
        const dep = this.depends(col);
        return (row.values[col] == null
          ? 'Excluded: rests on a fabricated node'
          : 'Shown but suspect: rests on a fabricated node')
          + (dep ? ` (${dep})` : '')
          + '. The smile fit returned its boundary value there, so this is not an observation.';
      }
      if (row.values[col] == null) {
        return 'No value at this snapshot — the metric is null, not zero.';
      }
      return '';
    },

    /** The surface nodes a metric rests on, as "25p@30d, atm@30d".
     *  Answers "what would have to be fabricated for this to be wrong". */
    depends(col) {
      const m = this.byCol[col];
      if (!m || !m.extrap_flags || !m.extrap_flags.length) return '';
      return m.extrap_flags
        .map(f => { const p = f.replace('extrap_', '').split('_'); return `${p[0]}@${p[1]}`; })
        .join(', ');
    },

    /** Column-header tooltip: what the metric is, then what it rests on. */
    headerTitle(col) {
      const dep = this.depends(col);
      return this.describe(col) + (dep ? `\n\nDepends on: ${dep}` : '');
    },

    /* ── Chain-wide rate, demoted ──────────────────────────────────────────
     * extrap_rate_short is still worth having — a name at 40% is one whose
     * surface is thin in general — but it is context, not a verdict on any
     * row. It rides as a small dot beside the ticker with the number in the
     * tooltip, rather than as a column that competes with the values. */

    chainClass(row) {
      const r = row.extrap_rate;
      if (r == null || r <= 0) return '';
      if (r >= 0.25) return 'hi';
      return r >= 0.10 ? 'mid' : 'lo';
    },

    tickerTitle(row) {
      if (row.extrap_rate == null) return row.ticker;
      return `${row.ticker} — ${(row.extrap_rate * 100).toFixed(1)}% of nodes at `
           + `tenors ≤30d are extrapolated, chain-wide.\n\nThis says the chain is `
           + `thin, NOT that any metric in this row is affected. The per-cell `
           + `marks say that.`;
    },

    // ══ Ticker half (rows 3–5) ═══════════════════════════════════════════
    //
    // Loaded as one unit whenever the ticker, date, snapshot, z window,
    // history window or extrapolation toggle changes. Fired in parallel:
    // the four requests are independent and serialising them would put the
    // slowest one in front of the header, which is the part that tells you
    // the click registered.

    async loadTicker() {
      if (!this.selectedTicker) {
        this.hdr = null; this.unusual = null; this.rails = null; this.ser = null;
        return;
      }
      await Promise.all([
        this.loadHeader(), this.loadUnusual(), this.loadRails(), this.loadSeries(),
        this.loadSurface(), this.loadOi(),
      ]);
    },

    // ── Row 3: ticker header ─────────────────────────────────────────────

    async loadHeader() {
      if (!this.selectedTicker || !this.date || !this.snapshot) return;
      this.hdrLoading = true; this.hdrError = '';
      try {
        const j = await eqGetJson('/api/equity-iv/ticker-header?' + new URLSearchParams({
          ticker: this.selectedTicker, date: this.date, snapshot: this.snapshot,
        }));
        if (j.error) { this.hdrError = j.error; this.hdr = null; }
        else { this.hdr = j; }
      } catch (e) {
        this.hdrError = String(e.message || e); this.hdr = null;
      } finally {
        this.hdrLoading = false;
      }
    },

    /* Whether a "vs" metric is above or below its reference depends on
     * whether the loader stored a difference or a ratio, and the header
     * resolves its columns at runtime rather than hardcoding one. So the
     * pivot comes from the catalog's units, and when the catalog does not
     * describe the column, the chip shows the number with NO tone rather
     * than guessing a direction and colouring it confidently wrong. */
    pivotFor(col) {
      const m = this.byCol[col];
      if (!m || !m.units) return null;
      // Relative skew is stored as a ratio but is A/B − 1: centred on ZERO.
      const du = eqDispUnits(m);
      if (du === 'ratio_pct' || du === 'vol_pts') return 0;
      if (m.units === 'ratio') return 1;
      if (['fraction', 'log_return', 'vol_decimal', 'sigma', 'z_score'].includes(m.units)) return 0;
      return null;
    },

    toneVs(v, pivot) {
      if (v == null || pivot == null) return '';
      return v > pivot ? 'up' : (v < pivot ? 'down' : '');
    },

    /** State chips for row 3. Each is {k, v, tone, title}. A null value is
     *  rendered as an em dash with tone '' — absent, never zero. */
    hdrChips() {
      const h = this.hdr;
      if (!h) return [];
      const R = h.resolved || {};
      const out = [];

      out.push({
        k: 'Term', v: h.term_state || '—',
        tone: h.term_state === 'contango' ? 'up' : (h.term_state === 'backwardation' ? 'down' : ''),
        title: R.term_ratio
          ? `${R.term_ratio} = ${this.fmt(h.term_ratio, this.unitsOf(R.term_ratio))}. `
            + 'The ratio is near/far, so below 1 is contango — the far tenor is richer.'
          : 'No term-structure ratio column exists on equity_metrics.',
      });

      const pv = this.pivotFor(R.px_vs_50dma);
      out.push({
        k: '50dma', v: this.fmt(h.px_vs_50dma, this.unitsOf(R.px_vs_50dma)),
        tone: this.toneVs(h.px_vs_50dma, pv),
        title: R.px_vs_50dma
          ? `${R.px_vs_50dma}${pv == null ? ' — units unknown to the catalog, so no above/below colour is asserted.' : ''}`
          : 'No 50-day-average column exists on equity_metrics.',
      });

      out.push({
        k: 'Earnings', v: this.earningsText(), tone: this.earningsTone(),
        title: this.earningsTitle(),
      });

      out.push({
        k: 'Spot-vol β', v: this.fmt(h.spotvol_beta, this.unitsOf(R.spotvol_beta)),
        tone: this.toneVs(h.spotvol_beta, 0),
        title: (R.spotvol_beta || 'spot-vol beta')
          + (h.spotvol_r2 == null ? '' : ` — R² ${this.fmt(h.spotvol_r2, 'ratio')}`)
          + '. A low R² means the beta is fitted through noise; read it with that in mind.',
      });

      out.push({
        k: 'Extrapolated',
        v: h.extrap_rate == null ? '—' : (h.extrap_rate * 100).toFixed(0) + '%',
        tone: h.extrap_rate == null ? '' : (h.extrap_rate >= 0.25 ? 'down' : ''),
        title: 'Share of nodes at tenors ≤30d the smile fit fabricated, chain-wide. '
             + 'This describes the surface, NOT any single metric — the per-metric '
             + 'marks in the rails and cards do that.',
      });

      out.push({
        k: 'Strikes', v: this.fmt(h.liquidity, 'count'), tone: '',
        title: 'median_n_strikes_clean — surviving strikes per fitted expiry. '
             + 'A liquidity proxy; this database has no volume or ADV column.',
      });

      out.push({
        k: 'Captured', v: this.captureText(), tone: '',
        title: h.source === 'live'
          ? 'Captured at an arbitrary instant and rounded to the grid bucket. '
            + 'The bucket label is not the capture time.'
          : 'From the anchored historical record, taken at the bucket itself.',
      });

      return out;
    },

    /* "12d BMO" — the count, and which session of that day carries the move.
     *
     * A report before the open on day D moves D's session; after the close on
     * D it moves D+1's. At one or two days out that is the difference between
     * the event landing inside a structure's life or outside it, which is a
     * different trade rather than a detail.
     *
     * 'unknown' renders as the count alone. It is a real state the calendar
     * records — a scheduled report whose time Yahoo did not give — and
     * printing "UNKNOWN" beside the number would spend the reader's attention
     * on the absence of a fact rather than on the fact. A ticker with no
     * calendar row at all, which is every ETF, renders absent as before. */
    earningsText() {
      const h = this.hdr;
      if (!h || h.days_to_earnings == null) return '—';
      const days = `${this.fmt(h.days_to_earnings, 'days')}d`;
      const s = (h.earnings_session || '').toLowerCase();
      return (s === 'bmo' || s === 'amc') ? `${days} ${s.toUpperCase()}` : days;
    },

    /* Coloured only inside the window where the session actually decides
     * something. Past that it is a date, and a coloured date is noise. */
    earningsTone() {
      const h = this.hdr;
      if (!h || h.days_to_earnings == null) return '';
      return h.days_to_earnings <= 2 ? 'down' : '';
    },

    earningsTitle() {
      const h = this.hdr;
      if (!h || h.days_to_earnings == null) {
        // Two different facts that look identical on screen. Only one of them
        // is a reason to go and refresh the calendar.
        if (h && h.has_earnings === false) {
          return 'This ticker does not report earnings — a fund. Absent is '
               + 'the correct reading, and there is nothing to refresh.';
        }
        if (h && h.has_earnings === true) {
          return 'No date at or after today, but this ticker DOES report. '
               + 'Yahoo publishes only the next date, so the calendar has run '
               + 'out rather than ended — run fetch_earnings_calendar.py.';
        }
        return 'No scheduled earnings date for this ticker, and no coverage '
             + 'row to say whether that is because it does not report or '
             + 'because the calendar has not reached it.';
      }
      const s = (h.earnings_session || '').toLowerCase();
      const when = s === 'bmo'
        ? `Before the open on ${h.earnings_date} — that session's own move.`
        : s === 'amc'
          ? `After the close on ${h.earnings_date} — the move lands the `
            + `following session.`
          : `Session unknown: the calendar has ${h.earnings_date} but not the `
            + `time of day, so whether the move lands on that session or the `
            + `next is undetermined.`;
      // CALENDAR days, said explicitly: the obvious reading of a number
      // beside an options page is trading days, and it is not that.
      let t = `${h.days_to_earnings} calendar day(s) to ${h.earnings_date}. ${when}`;
      // The count comes from equity_metrics; the session comes from the
      // calendar row the count counts to. If those disagree the pill would be
      // pairing a number with a different date's session.
      if (h.earnings_days_calc != null
          && h.earnings_days_calc !== h.days_to_earnings) {
        t += `  MISMATCH: the stored count is ${h.days_to_earnings} but the `
           + `calendar row this session came from is ${h.earnings_days_calc} `
           + `days out. The session may belong to a different date than the `
           + `count — run backfill_days_to_earnings.py.`;
      }
      return t;
    },

    /* The bucket says 15:45; a live capture may have happened at 15:47:31.
     * Showing the bucket alone would be quietly wrong about what instant the
     * header describes, so the real time is what the chip shows. */
    captureText() {
      const h = this.hdr;
      if (!h || !h.captured_at) return h && h.snapshot ? h.snapshot : '—';
      const t = String(h.captured_at).replace('T', ' ');
      return t.slice(11, 19) || t;
    },

    // ── Row 4: today, what's unusual ─────────────────────────────────────

    async loadUnusual() {
      if (!this.selectedTicker || !this.date || !this.snapshot) return;
      this.unusualLoading = true; this.unusualError = '';
      try {
        const j = await eqGetJson('/api/equity-iv/unusual?' + new URLSearchParams({
          ticker: this.selectedTicker, date: this.date, snapshot: this.snapshot,
          z_window: String(this.zWindow), window: this.histWindow,
          limit: String(this.unusualLimit),
          exclude_extrapolated: String(this.excludeExtrap),
          ...(this.unusualFamilies() ? { families: this.unusualFamilies() } : {}),
        }));
        if (j.error) { this.unusualError = j.error; this.unusual = null; }
        else { this.unusual = j; }
      } catch (e) {
        this.unusualError = String(e.message || e); this.unusual = null;
      } finally {
        this.unusualLoading = false;
      }
    },

    unusualCards() { return this.unusual ? this.unusual.cards : []; },

    unusualFamilies() {
      if (this.unusualFam === '__skew') return EQ_SKEW_FAMILIES.join(',');
      return this.unusualFam || '';
    },

    setUnusualFam(f) {
      if (this.unusualFam === f) return;
      this.unusualFam = f;
      this.loadUnusual();
    },

    /* Cards are coloured by DIRECTION, never by rank — blue for rich/above,
     * pink for cheap/below — with the tint tracking |z| so the strongest
     * reading is the most saturated. Ranking is already expressed by
     * position in the strip; colouring by it too would say the same thing
     * twice and leave nothing to say which way the metric moved. */
    cardStyle(c) {
      const t = Math.min(1, Math.abs(c.z) / 3);
      const col = c.z >= 0 ? '52,152,219' : '232,67,147';
      return `background:rgba(${col},${(0.06 + t * 0.16).toFixed(3)});`
           + `border-color:rgba(${col},${(0.35 + t * 0.5).toFixed(3)});`;
    },

    cardZClass(c) { return c.z >= 0 ? 'up' : 'down'; },

    pctText(p) {
      if (p == null) return '—';
      return (p * 100).toFixed(0) + 'th';
    },

    cardTitle(c) {
      const dep = this.depends(c.column);
      return this.metricLabel(c.column) + '\n' + (c.description || c.column)
        + `\n\nz ${c.z.toFixed(2)} over ${this.zWindow}d`
        + `\npercentile ${this.pctText(c.percentile)} over ${this.histWindow.toUpperCase()}`
        + (dep ? `\ndepends on: ${dep}` : '')
        + '\n\nClick to chart it.';
    },

    // ── Row 5a: rails ────────────────────────────────────────────────────

    async loadRails() {
      if (!this.selectedTicker || !this.date || !this.snapshot) return;
      this.railsLoading = true; this.railsError = '';
      try {
        const q = new URLSearchParams({
          ticker: this.selectedTicker,
          date: this.date, snapshot: this.snapshot,
          window: this.histWindow, z_window: String(this.zWindow),
          exclude_extrapolated: String(this.excludeExtrap),
        });
        // Omitted on the first call so the server's slot resolution decides
        // the set; sent thereafter so an edited set survives a reload.
        if (this.railMetrics.length) {
          q.set('metrics', this.railMetrics.map(r => r.b).join(','));
          q.set('z_windows', this.railMetrics.map(r => r.w || this.zWindow).join(','));
        }
        const j = await eqGetJson('/api/equity-iv/rails?' + q);
        if (j.error) { this.railsError = j.error; this.rails = null; }
        else {
          this.rails = j;
          if (j.defaults) {
            this.railDefaults = j.defaults;
            this.railMetrics = j.rails.map(r => ({
              b: r.column_name, w: r.z_window || this.zWindow,
            }));
          }
        }
      } catch (e) {
        this.railsError = String(e.message || e); this.rails = null;
      } finally {
        this.railsLoading = false;
      }
    },

    railRows() { return this.rails ? this.rails.rails : []; },

    /* Rail geometry, as percentages of the track.
     *
     * The domain is p5..p95 EXPANDED to contain today's value when today is
     * outside it, rather than clamping the marker to the end of the track.
     * Clamping would draw a value at the 99th percentile and one at the
     * 300th in exactly the same place, which is the one thing this panel
     * exists to distinguish. A little padding keeps the marker off the edge.
     *
     * Returns null when the distribution is degenerate (no spread, or too
     * few observations), so the row can say so instead of dividing by zero.
     */
    railGeom(r) {
      if (r.p5 == null || r.p95 == null || !r.n) return null;
      let lo = r.p5, hi = r.p95;
      if (r.value != null) { lo = Math.min(lo, r.value); hi = Math.max(hi, r.value); }
      const span = hi - lo;
      if (!(span > 0)) return null;
      const pad = span * 0.06;
      lo -= pad; hi += pad;
      const pos = v => v == null ? null : ((v - lo) / (hi - lo)) * 100;
      const g = {
        outerL: pos(r.p5), outerR: pos(r.p95),
        innerL: pos(r.p25), innerR: pos(r.p75),
        median: pos(r.p50), value: pos(r.value),
        beyond: r.value != null && (r.value < r.p5 || r.value > r.p95),
      };
      g.outerW = g.outerR - g.outerL;
      g.innerW = (g.innerL == null || g.innerR == null) ? null : g.innerR - g.innerL;
      return g;
    },

    /* Style helpers so the template binds one expression per element rather
     * than recomputing the geometry inline four times. */
    railOuterStyle(r) {
      const g = this.railGeom(r);
      return g ? `left:${g.outerL}%;width:${g.outerW}%` : 'display:none';
    },
    railInnerStyle(r) {
      const g = this.railGeom(r);
      return (g && g.innerW != null) ? `left:${g.innerL}%;width:${g.innerW}%` : 'display:none';
    },
    railMedStyle(r) {
      const g = this.railGeom(r);
      return (g && g.median != null) ? `left:${g.median}%` : 'display:none';
    },
    railMarkStyle(r) {
      const g = this.railGeom(r);
      if (!g || g.value == null) return 'display:none';
      // Outside P5–P95 the marker keeps the page's directional colours;
      // inside, it is neutral so "normal" does not read as a signal.
      const col = g.beyond ? (r.value > r.p95 ? EQ_BLUE : EQ_PINK) : '#e8e8e8';
      return `left:${g.value}%;background:${col};box-shadow:0 0 0 1px rgba(0,0,0,.55)`;
    },

    railTitle(r) {
      const u = eqDispUnits(r), f = v => this.fmt(v, u);
      const dep = this.depends(r.column_name);
      return `${this.metricLabel(r.column_name)}\n${r.description || ''}`
        + `\n\nP5 ${f(r.p5)}  P25 ${f(r.p25)}  median ${f(r.p50)}  P75 ${f(r.p75)}  P95 ${f(r.p95)}`
        + `\ntoday ${r.value == null ? '—' : f(r.value)}`
        + `   percentile ${this.pctText(r.percentile)}`
        + (r.z == null ? '' : `   z ${r.z.toFixed(2)}`)
        + `\nn=${r.n} over ${this.histWindow.toUpperCase()}`
        + (dep ? `\ndepends on: ${dep}` : '')
        + '\n\nPercentiles, not standard deviations: these distributions are '
        + 'right-skewed and fat-tailed, so a symmetric band would be too wide '
        + 'on one side and too narrow on the other.';
    },

    /** Why a rail has no marker — excluded vs never there. Different facts. */
    railMissing(r) {
      if (r.value != null) return '';
      if (r.raw_value != null) return 'excluded';   // existed, fabricated node
      return 'absent';
    },

    addRail() {
      if (!this.railBase) return;
      if (this.railMetrics.some(r => r.b === this.railBase)) return;
      this.railMetrics.push({ b: this.railBase, w: this.zWindow });
      this.loadRails();
    },

    setRailWindow(i, w) {
      const r = this.railMetrics[i];
      if (!r || r.w === w) return;
      r.w = w;
      this.loadRails();
    },

    removeRail(i) {
      this.railMetrics.splice(i, 1);
      if (this.railMetrics.length) this.loadRails(); else this.rails = null;
    },

    /** Default slots the catalog had no column for. Named, not dropped. */
    railMissingNote() {
      if (!this.railDefaults) return '';
      const miss = this.railDefaults.filter(s => !s.column).map(s => s.slot);
      if (!miss.length) return '';
      return `No catalog column for: ${miss.join(', ')}. Those rails are absent `
           + `rather than substituted — add one from the picker if you know the `
           + `real column name.`;
    },

    // ── Row 5b: time series ──────────────────────────────────────────────

    async loadSeries() {
      if (!this.selectedTicker || !this.seriesSpecs.length) { this.ser = null; return; }
      this.serLoading = true; this.serError = '';
      try {
        const q = new URLSearchParams({
          ticker: this.selectedTicker,
          metrics: this.seriesSpecs.map(s => s.b).join(','),
          mode: this.effectiveSeriesMode(),
          window: this.histWindow,
          z_window: String(this.zWindow),
          envelope: String(this.seriesEnvelope),
          spot: String(this.seriesSpot),
          env_window: String(this.envWindow),
          env_lo: String(this.envLo), env_hi: String(this.envHi),
          exclude_extrapolated: String(this.excludeExtrap),
        });
        // The chart is anchored to the same (date, snapshot) as every other
        // panel. `snapshot` is NOT sent — that parameter picks which bucket's
        // closes the daily line plots, and it stays pinned to 1545.
        // `live_snapshot` is the page's selection, which is what puts today
        // on the line and what makes it advance as the session does.
        if (this.date) q.set('date', this.date);
        if (this.snapshot) q.set('live_snapshot', this.snapshot);
        const j = await eqGetJson('/api/equity-iv/series?' + q);
        if (j.error) { this.serError = j.error; this.ser = null; }
        else { this.ser = j; this.renderSeries(); }
      } catch (e) {
        this.serError = String(e.message || e); this.ser = null;
      } finally {
        this.serLoading = false;
      }
    },

    /* Candles need more than one bucket per day to have an open and a close,
     * so the chart toggle only means anything on the intraday grid. Asking
     * for candles on the daily view resolves to candles over intraday
     * buckets rather than silently drawing a line — the button said candle. */
    effectiveSeriesMode() {
      return this.seriesChart === 'candle' ? 'candle' : this.seriesMode;
    },

    setSeriesMode(m) {
      if (this.seriesMode === m) return;
      this.seriesMode = m;
      this.loadSeries();
    },

    setSeriesChart(c) {
      if (this.seriesChart === c) return;
      this.seriesChart = c;
      this.loadSeries();
    },

    toggleEnvelope() {
      this.seriesEnvelope = !this.seriesEnvelope;
      this.loadSeries();
    },

    toggleSeriesSpot() {
      this.seriesSpot = !this.seriesSpot;
      this.loadSeries();
    },

    /** Add a metric as a series. Called from the picker and from a card. */
    addSeries(base, opts) {
      if (!base || !this.byCol[base]) return;
      if (this.seriesSpecs.some(s => s.b === base)) return;
      if (this.seriesSpecs.length >= 4) return;
      const o = opts || {};
      this.seriesSpecs.push({
        b: base,
        axis: o.axis || (this.seriesSpecs.length ? 'right' : 'left'),
        pane: o.pane == null ? 0 : o.pane,
      });
      this.loadSeries();
    },

    removeSeries(i) {
      this.seriesSpecs.splice(i, 1);
      this.loadSeries();
    },

    cycleAxis(i) {
      const s = this.seriesSpecs[i];
      s.axis = s.axis === 'left' ? 'right' : 'left';
      this.renderSeries();
    },

    cyclePane(i) {
      const s = this.seriesSpecs[i];
      s.pane = (s.pane + 1) % EQ_TS_PANES;
      this.renderSeries();
    },

    seriesColor(i) { return EQ_SERIES_COLORS[i % EQ_SERIES_COLORS.length]; },

    /** Panes that actually hold a series, so empty canvases stay hidden. */
    activePanes() {
      const used = new Set(this.seriesSpecs.map(s => s.pane));
      return [...Array(EQ_TS_PANES).keys()].filter(p => used.has(p));
    },

    seriesFull() { return this.seriesSpecs.length >= 4; },

    /* Intraday coverage begins 2026-08-24 and is sparse before 11:25 that
     * day. A chart that suddenly shows six points is a real state, not a
     * failure, and saying so is cheaper than the user re-checking their
     * filters. */
    seriesCoverageNote() {
      if (!this.ser || this.ser.mode === 'daily') return '';
      const n = Math.min(...this.ser.series.map(s => s.n_points));
      if (!isFinite(n)) return '';
      const what = this.ser.mode === 'candle' ? 'bars' : 'points';
      return `${n} ${what} — intraday capture starts 2026-08-24 and is sparse `
           + `before 11:25 that day, so this view is short by construction.`;
    },

    /** The live point's provenance, when there is one on the chart. */
    livePointNote() {
      const lp = this.ser && this.ser.live_point;
      if (!lp) return '';
      const nPartial = (this.ser.series || [])
        .reduce((a, s) => Math.max(a, s.n_partial || 0), 0);
      if (!nPartial) return '';
      const what = lp.appended ? 'The final point is' : 'Points from';
      return `${what} today (${lp.date}) at ${lp.snapshot} — an unfinished `
           + `session sampled at the selected bucket, not a close. Drawn hollow `
           + `on a dashed segment, and kept out of both the envelope and the `
           + `baseline that scores it. It advances as you move the snapshot.`;
    },

    /** Where the z on screen came from. The whole point is that it does not
     *  change when the intraday toggle does. */
    baselineNote() {
      if (!this.ser || !this.ser.series.length) return '';
      const b = this.ser.series[0].baseline;
      if (!b) return '';
      const col = this.ser.series[0].z_column;
      return `z read from equity_metrics_z${col ? ` (${col})` : ''}, scored `
           + `against the ${b.snapshot} daily series over ${b.z_window} `
           + `sessions and excluding the scored date. Same yardstick on every `
           + `view — the point moves, the scale does not.`;
    },

    /* ── One scoring rule, said once ────────────────────────────────────────
     * Every z and percentile on this page — scatter, scanner, cards, rails,
     * charts — is measured against the daily close series ending at the
     * PRIOR session. The line below is what makes that checkable rather than
     * a claim in a docstring: if `last` is ever the date on screen, the
     * exclusion broke, and it is right there to see. */

    /** Where the z comes from, for the notes that mention it. */
    zBasisNote() {
      const b = (this.rails && this.rails.baseline)
             || (this.unusual && this.unusual.baseline);
      if (!b) return '';
      return `z is read from equity_metrics_z: scored against ${b.snapshot} `
           + `daily closes over ${b.z_window} sessions, with the scored date `
           + `excluded from its own window.`;
    },

    /** True when the selected snapshot is not the daily close. The stored z
     *  is scored against 1545 dailies whatever bucket it sits in, so this is
     *  no longer a warning — it flags the time-of-day drift that comes with
     *  measuring an intraday reading against closes. */
    get onIntradaySnapshot() {
      const b = (this.rails && this.rails.baseline)
             || (this.unusual && this.unusual.baseline);
      return !!(b && this.snapshot && this.snapshot !== b.snapshot);
    },

    /** Metrics that had a value today but no score, because the baseline was
     *  thinner than the floor. Reported rather than shown as z = 0. */
    thinBaselineNote() {
      const u = this.unusual;
      if (!u || !u.n_unscored_thin_baseline) return '';
      const min = u.baseline ? u.baseline.min_n : '';
      return `${u.n_unscored_thin_baseline} metric(s) had a value today but no `
           + `stored z — the window held fewer than ${min} observations — so `
           + `they carry no score and are not ranked.`;
    },

    renderSeries() {
      if (typeof Chart === 'undefined' || !this.ser) return;
      for (let p = 0; p < EQ_TS_PANES; p++) {
        const key = 'ts' + p;
        if (EQ_CHARTS[key]) { EQ_CHARTS[key].destroy(); EQ_CHARTS[key] = null; }
      }
      this.candleDropped = {};
      // Destroy first, then paint after Alpine has added or removed the
      // canvases that activePanes() changed — painting into an element the
      // x-for is about to replace leaves a chart bound to a detached node.
      this.$nextTick(() => this.paintSeries());
    },

    /** Series candle mode could not draw in a pane, for the note under it. */
    candleDroppedText() {
      const all = Object.values(this.candleDropped || {}).flat();
      if (!all.length) return '';
      return `Not drawn as candles: ${all.join(', ')} — one candle series per `
           + `pane. Move them to another pane, or switch back to line.`;
    },

    paintSeries() {
      if (typeof Chart === 'undefined' || !this.ser) return;
      const candle = this.ser.mode === 'candle';

      for (const pane of this.activePanes()) {
        const el = document.getElementById('eq-ts-' + pane);
        if (!el) continue;

        let mine = this.seriesSpecs
          .map((s, i) => ({ s, i, d: this.ser.series.find(x => x.column_name === s.b) }))
          .filter(o => o.d && o.s.pane === pane);
        if (!mine.length) continue;

        /* One candle series per pane. Two sets of bodies overlaid at the same
         * x positions is unreadable, and carrying the extra series as
         * invisible high/low points would stretch the y scale for something
         * that never gets drawn — a chart silently rescaled by data you
         * cannot see. The dropped ones are named under the chart; move them
         * to another pane to see them. */
        if (candle && mine.length > 1) {
          this.candleDropped[pane] = mine.slice(1).map(o => this.metricLabel(o.d.column_name));
          mine = mine.slice(0, 1);
        } else {
          this.candleDropped[pane] = [];
        }

        /* Every series in a pane shares one x axis, built as the union of
         * every series' labels rather than taken from the longest one.
         *
         * The old shape right-aligned each series against the longest, which
         * is only correct while they all end on the same observation. The
         * live point broke that: a metric with a value at 12:15 gains a final
         * point, one that is null there does not, and right-alignment would
         * then slide that series' last SETTLED close into the live slot —
         * drawing yesterday's close as though it were today's reading.
         *
         * Labels are "YYYY-MM-DD" or "YYYY-MM-DD HHMM", both of which sort
         * lexicographically into chronological order, so a plain sort is the
         * axis.
         *
         * One caveat, recorded because it is not obvious: a bare date sorts
         * BEFORE that same date's buckets, so "2026-08-24" (a 15:45 close)
         * would land left of "2026-08-24 0945". That never arises, and the
         * reason is worth knowing before anyone changes it — the server
         * appends a live point only when NO row exists for the anchor date at
         * the daily bucket, and row existence is a property of the row, not
         * of any metric's value in it. So every series in one request agrees
         * about whether today is settled, and a bare date and a bucket for
         * the same day cannot both be on the axis. */
        const labelSet = new Set();
        for (const o of mine) {
          for (const p of o.d.points) labelSet.add(this.pointLabel(p));
        }
        const labels = [...labelSet].sort();
        const slot = new Map(labels.map((l, i) => [l, i]));

        const datasets = [];
        const meta = [];
        let usesRight = false;

        for (const o of mine) {
          const colr = this.seriesColor(o.i);
          const yid = o.s.axis === 'right' ? 'yR' : 'y';
          if (yid === 'yR') usesRight = true;
          const pts = o.d.points;

          // Each point placed at its OWN label's slot; gaps stay null.
          const byIndex = new Array(labels.length).fill(null);
          for (const p of pts) {
            const i = slot.get(this.pointLabel(p));
            if (i != null) byIndex[i] = p;
          }
          const align = get => byIndex.map(p => p == null ? null : get(p));
          // Chart.js wants a number for every point-style entry, so absent
          // slots take the inert value rather than null.
          const alignNum = (get, absent) =>
            byIndex.map(p => p == null ? absent : get(p));

          if (candle) {
            // Invisible highs and lows so the scale fits the wicks; the
            // plugin paints the bodies.
            datasets.push({
              label: this.metricLabel(o.d.column_name), yAxisID: yid,
              data: align(p => p.h),
              borderColor: 'transparent', backgroundColor: 'transparent',
              pointRadius: 0, showLine: false,
            });
            datasets.push({
              label: this.metricLabel(o.d.column_name) + ' low', yAxisID: yid,
              data: align(p => p.l),
              borderColor: 'transparent', backgroundColor: 'transparent',
              pointRadius: 0, showLine: false,
            });
          } else {
            if (this.seriesEnvelope && pts.some(p => p.env_lo != null)) {
              // Band drawn first so the line sits on top of it. `fill:'-1'`
              // ties the upper edge down to the lower one.
              datasets.push({
                label: this.metricLabel(o.d.column_name) + ' P' + Math.round(this.envLo * 100),
                yAxisID: yid, data: align(p => p.env_lo),
                borderColor: 'transparent', pointRadius: 0, fill: false, order: 3,
              });
              datasets.push({
                label: this.metricLabel(o.d.column_name) + ' P' + Math.round(this.envHi * 100),
                yAxisID: yid, data: align(p => p.env_hi),
                borderColor: 'transparent', pointRadius: 0,
                backgroundColor: this.rgba(colr, 0.10), fill: '-1', order: 3,
              });
            }
            datasets.push({
              label: this.metricLabel(o.d.column_name), yAxisID: yid,
              data: align(p => p.v),
              borderColor: colr, backgroundColor: colr,
              borderWidth: 1.5, pointHoverRadius: 3,
              tension: 0, spanGaps: false, order: 1,
              // Two kinds of point are marked, and they mean different things:
              //   pink filled — rests on a node the spline fabricated
              //   hollow ring — a PARTIAL reading: an unfinished session
              //                 sampled at the selected bucket, not a close
              // Every other point has radius 0, so these are the dataset's
              // only pointRadius / pointBackgroundColor entries.
              pointBackgroundColor: alignNum(
                p => p.partial ? EQ_SURF : (p.extrap ? EQ_PINK : colr), colr),
              pointBorderColor: alignNum(p => p.extrap ? EQ_PINK : colr, colr),
              pointBorderWidth: alignNum(p => p.partial ? 1.5 : 0, 0),
              pointRadius: alignNum(
                p => p.partial ? 3.5 : (p.extrap ? 2.5 : 0), 0),
              // Dash any segment entering a partial point. A solid line from
              // a close to a 12:15 sample would draw the two as the same kind
              // of observation, which is exactly the claim being avoided.
              segment: {
                borderDash: ctx => {
                  const p = byIndex[ctx.p1DataIndex];
                  return (p && p.partial) ? [4, 3] : undefined;
                },
              },
            });
          }
          meta.push({ col: this.metricLabel(o.d.column_name), units: eqDispUnits(o.d), byIndex,
                      color: colr, axis: yid });
        }

        /* The spot reference. Its own scale, `ySpot`, with display:false —
         * spot runs in the hundreds while these metrics run 0.05 to 1.1, so a
         * shared axis would flatten every metric into a flat line at the
         * bottom. No labels on either side: it is chrome, and its absolute
         * level is readable in the tooltip instead.
         *
         * order 9 puts it behind the envelope (3) and the lines (1). Chart.js
         * draws higher `order` first. */
        const spotPts = (this.seriesSpot && this.ser.spot && this.ser.spot.on)
          ? (this.ser.spot.points || []) : [];
        let spotByIndex = null;
        if (spotPts.length) {
          spotByIndex = new Array(labels.length).fill(null);
          for (const p of spotPts) {
            const i = slot.get(this.pointLabel(p));
            if (i != null) spotByIndex[i] = p;
          }
          datasets.push({
            label: EQ_SPOT_LABEL, yAxisID: 'ySpot',
            data: spotByIndex.map(p => p == null ? null : p.v),
            borderColor: 'rgba(150,150,150,0.45)', borderWidth: 1,
            pointRadius: 0, pointHoverRadius: 0, tension: 0,
            spanGaps: true, fill: false, order: 9,
          });
        }

        // Each axis is labelled in the units of the first series on it. A
        // twin axis exists precisely because the two series are in different
        // units, so formatting both scales the same way defeats it.
        const leftUnits  = (meta.find(m => m.axis === 'y')  || meta[0]).units;
        const rightUnits = (meta.find(m => m.axis === 'yR') || {}).units;

        const self = this;
        const cfg = {
          type: 'line',
          data: { labels, datasets },
          options: {
            responsive: true, maintainAspectRatio: false,
            animation: false,
            // Dead space at the right edge so the line — and especially the
            // live point's marker, which is the rightmost thing on the chart
            // — is not clipped against the frame.
            layout: { padding: { right: 10 } },
            interaction: { mode: 'index', intersect: false },
            scales: {
              x: {
                ticks: { maxTicksLimit: 8, autoSkip: true, maxRotation: 0 },
                grid: { display: false },
              },
              y: {
                position: 'left',
                ticks: { callback: v => self.fmtShort(v, leftUnits) },
                grid: { color: 'rgba(255,255,255,0.05)' },
              },
              ...(usesRight ? {
                yR: {
                  position: 'right',
                  ticks: { callback: v => self.fmtShort(v, rightUnits) },
                  grid: { drawOnChartArea: false },
                },
              } : {}),
              // Hidden entirely: no ticks, no title, no gridlines, and it
              // takes no layout width on either side.
              ...(spotByIndex ? { ySpot: { display: false } } : {}),
            },
            plugins: {
              legend: { display: false },
              tooltip: {
                callbacks: {
                  title: items => items.length ? String(items[0].label) : '',
                  label: item => self.seriesTooltip(item, meta, candle),
                },
              },
            },
          },
          plugins: candle ? [eqCandles] : [],
        };

        const chart = eqChart(el.getContext('2d'), cfg);
        // Slot-aligned, so the plugin's index matches the x scale's. Empty
        // slots are null and simply not drawn.
        if (candle) chart.$candles = meta[0] ? meta[0].byIndex : [];
        EQ_CHARTS['ts' + pane] = chart;
      }
    },

    pointLabel(p) {
      return p.snapshot ? `${p.t} ${p.snapshot}` : p.t;
    },

    seriesTooltip(item, meta, candle) {
      // The reference's whole point is that its level is legible without an
      // axis, so it reads out here even though it is not a plottable series.
      if (item.dataset.label === EQ_SPOT_LABEL) {
        return item.parsed.y == null ? null
             : `spot  ${this.fmt(item.parsed.y, 'price')}`;
      }
      // Two hidden datasets per candle series; one line row is enough.
      const mi = candle ? Math.floor(item.datasetIndex / 2) : null;
      const m = candle ? meta[mi] : meta.find(x => x.col === item.dataset.label);
      if (candle) {
        if (item.datasetIndex % 2) return null;
        const p = m && m.byIndex[item.dataIndex];
        if (!p) return null;
        return `${m.col}  O ${this.fmt(p.o, m.units)}  H ${this.fmt(p.h, m.units)}  `
             + `L ${this.fmt(p.l, m.units)}  C ${this.fmt(p.c, m.units)}`
             + `  (${p.n} buckets)`
             + (p.z == null ? '' : `  z ${p.z.toFixed(2)}`)
             + this.partialSuffix(p);
      }
      if (!m) return null;                       // an envelope edge — not a row
      const p = m.byIndex[item.dataIndex];
      if (!p || p.v == null) return null;
      return `${m.col}  ${this.fmt(p.v, m.units)}`
           + (p.z == null ? '' : `  z ${p.z.toFixed(2)}`)
           + (p.extrap ? '  · rests on a fabricated node' : '')
           + this.partialSuffix(p);
    },

    /** Says so in words, not only in line style — the dash is easy to miss
     *  on a dense chart, and the difference between a close and a mid-session
     *  sample is the kind of thing that gets read wrong once and acted on. */
    partialSuffix(p) {
      if (!p || !p.partial) return '';
      const at = p.snapshot || p.last_bucket || '';
      return `  · LIVE ${at} — session in progress, not a close`;
    },

    rgba(hex, a) {
      const n = parseInt(hex.slice(1), 16);
      return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
    },

    // ══ Rows 6–8: the surface panels ═════════════════════════════════════
    //
    // These read equity_surface / equity_atm rather than the metric layer, so
    // they load from /api/equity-iv/{curve-band,tent,sticky-strike,
    // surface-grid,time-scatter,spot-vol}. All of them follow the page's
    // scoring rule: today at the selected snapshot, history at the daily
    // close ending at the prior session.

    async loadSurface() {
      if (!this.selectedTicker) {
        this.cb = {}; this.tent = null; this.sticky = null;
        this.grid = null; this.tscat = null; this.svol = null;
        return;
      }
      await Promise.all([
        this.loadCurveBand('skew'),
        this.loadCurveBand(this.termKind),
        this.loadTent(),
        this.loadSticky(),
        this.loadGrid(),
        this.loadTimeScatter(),
        this.loadSpotVol(),
      ]);
    },

    /** Shared query string for every surface panel. */
    _sq(extra) {
      const q = new URLSearchParams({
        ticker: this.selectedTicker,
        window: this.histWindow,
        exclude_extrapolated: String(this.excludeExtrap),
      });
      if (this.date) q.set('date', this.date);
      if (this.snapshot) q.set('snapshot', this.snapshot);
      for (const [k, v] of Object.entries(extra || {})) q.set(k, String(v));
      return q;
    },

    // ── Row 6a/6c: the curve band panels ────────────────────────────────

    async loadCurveBand(kind) {
      this.cbLoading[kind] = true; this.cbError[kind] = '';
      try {
        const extra = { kind, dte: this.pageTenor, wing: this.cbWing,
                        deltas: this.termDeltas.join(',') };
        if (kind === 'skew') extra.measure = this.cbMeasure;
        if (kind === 'skew_term') extra.measure = this.termMeasure;
        const j = await eqGetJson('/api/equity-iv/curve-band?' + this._sq(extra));
        if (j.error) { this.cbError[kind] = j.error; this.cb[kind] = null; }
        else {
          this.cb[kind] = j;
          if (j.available) this.adoptDtes(j.available.dtes);
          this.renderCurveBand(kind);
        }
      } catch (e) {
        this.cbError[kind] = String(e.message || e); this.cb[kind] = null;
      } finally {
        this.cbLoading[kind] = false;
      }
    },

    setCbMeasure(m) {
      if (this.cbMeasure === m) return;
      this.cbMeasure = m;
      this.loadCurveBand('skew');
    },

    /* The term panel's three views: iv by tenor, or one wing's raw or
     * relative skew by tenor. termKind stays term | skew_term. */
    termView() { return this.termKind === 'term' ? 'term' : this.termMeasure; },

    setTermView(v) {
      if (v === 'term') return this.setTermKind('term');
      if (this.termKind === 'skew_term' && this.termMeasure === v) return;
      this.termMeasure = v;
      if (this.termKind === 'skew_term') this.loadCurveBand('skew_term');
      else this.setTermKind('skew_term');
    },

    setTermKind(k) {
      if (this.termKind === k) return;
      // The old kind's chart is destroyed rather than left behind: both
      // render into the same canvas, and Chart.js will happily keep the
      // previous instance alive and attached to it.
      const old = EQ_CHARTS['cb-' + this.termKind];
      if (old) { old.destroy(); EQ_CHARTS['cb-' + this.termKind] = null; }
      this.termKind = k;
      this.loadCurveBand(k);
    },

    /* Retarget a metric column to another tenor.
     *
     * The rule, and why it is not simply "look up the same family and wing at
     * the new tenor": that key is AMBIGUOUS. zc_width_sigma_21d and
     * zc_short_delta_21d are both (structure, short, 21); vrp_1m and
     * vrp_ratio_1m are both (vrp, atm, 30). So the stem has to carry the
     * identity, and the tenor token inside the NAME is what gets swapped.
     *
     * The candidate is then VERIFIED against the catalog rather than trusted.
     * Every tenor-bearing family spans all six TODAY, so on real data this
     * check no longer fires — but it fired on vrp, realized_vol and spot_vol
     * until each gained the grid, and the columns carrying no tenor at all
     * (spot, log_ret_d, days_to_earnings, the quality summaries) still stop
     * here. scripts/check_tenor_retarget.py keeps a synthetic partial-span
     * family so that removing this check cannot pass unnoticed.
     *
     * A column that cannot retarget is KEPT, not blanked. vrp_1m at page tenor
     * 21 is still the right variance-premium reading — it is a
     * realized-versus-implied window, not a slice of the surface — and
     * dropping the rail would lose information to enforce a consistency that
     * does not apply to it. The panel names those so the mixture is visible
     * rather than assumed away.
     */
    retarget(col, tenor) {
      const m = this.byCol[col];
      if (!m) return col;

      // Pair families first: they carry tenor = null, so the token branch
      // below would return them unchanged and they would silently pin.
      if (this.pairFamilies.includes(m.family)) {
        const want = this.pairForTenor[String(tenor)];
        if (!want) return col;
        const cand = col.replace(EQ_PAIR_RE, `_${want[0]}d_${want[1]}d`);
        const hit = this.byCol[cand];
        if (!hit || hit.family !== m.family || hit.form !== m.form) return col;
        return cand;
      }

      if (m.tenor == null || m.tenor === tenor) return col;
      const token = `${m.tenor}d`;
      if (!col.includes(token)) return col;      // vrp_1m, spotvol_beta_1m
      const cand = col.replace(token, `${tenor}d`);
      const hit = this.byCol[cand];
      if (!hit || hit.family !== m.family || hit.form !== m.form) return col;
      return cand;
    },

    /* Can this column follow the tenor at all? Used to LOCK the ones that
     * cannot, visibly, rather than leaving them to sit still and look like
     * everything else. */
    canRetarget(col) {
      const m = this.byCol[col];
      if (!m) return false;
      if (this.pairFamilies.includes(m.family)) return true;
      if (m.tenor == null) return false;
      return this.tenors.some(t => t !== m.tenor && this.retarget(col, t) !== col);
    },

    /** The column a spec resolves to: base, or the stored z at its window. */
    resolveCol(spec) {
      if (!spec || !spec.b) return '';
      if (spec.w === 'val' || spec.w == null) return spec.b;
      const cand = `${spec.b}_z_${spec.w}`;
      return this.byCol[cand] ? cand : spec.b;
    },

    /** Short label for a window, for chips and headers. */
    windowLabel(w) { return w === 'val' || w == null ? 'val' : `z${w}`; },

    hasWindow(base, w) {
      return w === 'val' || !!this.byCol[`${base}_z_${w}`];
    },

    /* A spec is locked when the user pinned it, OR when it simply cannot
     * follow — vrp_1m, spotvol_beta_1m, anything whose family does not span
     * the grid. Both render as a lock, because from the reader's side they
     * are the same fact: this column is not moving with the tenor. */
    isLocked(spec) {
      return !!(spec && (spec.lock || !this.canRetarget(spec.b)));
    },

    lockReason(spec) {
      if (!spec) return '';
      if (!this.canRetarget(spec.b)) {
        return `${spec.b} cannot follow the tenor — its family is not built `
             + `across the grid — so it is locked and shown as such rather than `
             + `quietly sitting still.`;
      }
      return spec.lock
        ? `Locked: stays at ${spec.b} through tenor changes, as a fixed `
          + `reference the retargeting columns are read against.`
        : `Follows the page tenor. Click to lock it here.`;
    },

    toggleLock(i) {
      const c = this.scanCols[i];
      if (!this.canRetarget(c.b)) return;   // already locked by nature
      c.lock = !c.lock;
    },

    setColWindow(i, w) {
      const c = this.scanCols[i];
      if (c.w === w || !this.hasWindow(c.b, w)) return;
      c.w = w;
      this.loadScanner();
    },

    /** True when a column sits at a tenor other than the page's. */
    isPinnedTenor(col) {
      const m = this.byCol[col];
      return !!(m && m.tenor != null && m.tenor !== this.pageTenor);
    },

    setPageTenor(v) {
      const t = parseInt(v, 10);
      if (!isFinite(t) || t === this.pageTenor) return;
      this.pageTenor = t;

      // Every metric-name-bearing control moves with it, EXCEPT the ones a
      // lock holds in place — that is the point of the lock: a fixed
      // reference the retargeting columns are read against.
      this.railMetrics = this.railMetrics.map(r => ({ ...r, b: this.retarget(r.b, t) }));
      this.scanCols = this.scanCols.map(c =>
        this.isLocked(c) ? c : { ...c, b: this.retarget(c.b, t) });
      this.scanFilters = this.scanFilters.map(f =>
        f.lock ? f : { ...f, b: this.retarget(f.b, t) });
      if (this.scanSort) this.scanSort = this.retarget(this.scanSort, t);

      this.xBase = this.retarget(this.xBase, t);
      this.yBase = this.retarget(this.yBase, t);
      const xm = this.byCol[this.xBase]; if (xm) this.xFam = xm.family;
      const ym = this.byCol[this.yBase]; if (ym) this.yFam = ym.family;

      // The History pane and the Path panel were in neither list. Both plot
      // catalog columns, so both follow — leaving History on a 30d default
      // while everything above it moved is the mixture this control exists to
      // remove.
      this.seriesSpecs = this.seriesSpecs.map(s => ({ ...s, b: this.retarget(s.b, t) }));
      this.tsBaseX = this.retarget(this.tsBaseX, t);
      this.tsBaseY = this.retarget(this.tsBaseY, t);
      const tx = this.byCol[this.tsBaseX]; if (tx) this.tsFamX = tx.family;
      const ty = this.byCol[this.tsBaseY]; if (ty) this.tsFamY = ty.family;

      // activePreset is NOT cleared. A preset is a conceptual pair — "skew z
      // against last week's return" — and retargeting it to another tenor
      // leaves it the same pair. The buttons carry no tenor, so un-lighting
      // one on a tenor change would say the selection had been abandoned when
      // it had only moved.
      //
      // The structure list is NOT reloaded here. Each preset is resolved at
      // its own tenor, and the live controls have just been retargeted to the
      // new one — re-listing would only re-stamp the presets with the page
      // tenor, which is the bug that lost a saved preset's horizon.

      this.reloadAll();
    },

    /** Rails sitting at a tenor other than the page's, named for the note. */
    pinnedRailNote() {
      const off = (this.railMetrics || []).map(r => r.b)
                    .filter(c => this.isPinnedTenor(c));
      if (!off.length) return '';
      return `Not at the page tenor: ${off.join(', ')}. Either the family is `
           + `not built at ${this.pageTenor}d, or the rail is locked. Kept `
           + `rather than dropped — a metric that cannot follow is usually `
           + `still the right reading, and dropping it would lose information `
           + `to enforce a consistency that does not apply to it.`;
    },

    /* The surface's fitted tenor list. equity_surface carries 17 tenors and
     * the metric layer six, so a page tenor is snapped to the nearest fitted
     * one by the surface endpoints; this is kept so a panel can report which
     * tenor it actually drew when those differ. */
    adoptDtes(list) {
      if (!list || !list.length) return;
      if (this.dteOptions.length !== list.length
          || this.dteOptions.some((t, i) => t !== list[i])) {
        this.dteOptions = [...list];
      }
    },

    /* The wings the skew-term view can be drawn at, in put convention.
     * 10/25 are the put wings; 75/90 are the 25- and 10-delta CALLS. Whether
     * the call wing is rich by tenor is a different question from the put
     * wing, and the panel could previously only ask one of them. */
    cbWings: [10, 25, 75, 90],

    setCbWing(v) {
      const n = parseInt(v, 10);
      if (!isFinite(n) || n === this.cbWing) return;
      this.cbWing = n;
      this.loadCurveBand('skew_term');
    },

    /* Band + today's line, on one canvas.
     *
     * Four fill datasets stacked from P5 up, each filling to the one below,
     * so the shading reads as a nested envelope rather than four ribbons.
     * The median is a line because a median is a location, not an edge. */
    renderCurveBand(kind) {
      if (typeof Chart === 'undefined') return;
      const key = 'cb-' + kind;
      if (EQ_CHARTS[key]) { EQ_CHARTS[key].destroy(); EQ_CHARTS[key] = null; }
      const j = this.cb[kind];
      if (!j) return;
      this.$nextTick(() => this.paintCurveBand(kind));
    },

    paintCurveBand(kind) {
      const j = this.cb[kind];
      if (!j || typeof Chart === 'undefined') return;
      const el = document.getElementById('eq-cb-' + (kind === 'skew' ? 'skew' : 'term'));
      if (!el) return;
      const key = 'cb-' + kind;
      if (EQ_CHARTS[key]) { EQ_CHARTS[key].destroy(); EQ_CHARTS[key] = null; }

      // Multi-series panels (term by delta) key both band and line on the
      // series value; the others have a single implicit series.
      const keyed = kind === 'term';
      const xs = [...new Set([...j.band.map(b => b.x), ...j.today.map(t => t.x),
                              ...(j.atm_band || []).map(b => b.x)])].sort((a, b) => a - b);
      const at = (arr, x, s) => arr.find(r => r.x === x && (!keyed || r.series === s));

      const datasets = [];
      const bandFor = (rows, colr, label) => {
        const g = k => xs.map(x => { const r = at(rows, x); return r ? r[k] : null; });
        datasets.push({ label: label + ' P5', data: g('p5'), borderColor: 'transparent',
                        pointRadius: 0, fill: false, order: 5 });
        datasets.push({ label: label + ' P25', data: g('p25'), borderColor: 'transparent',
                        pointRadius: 0, backgroundColor: this.rgba(colr, 0.07),
                        fill: '-1', order: 5 });
        datasets.push({ label: label + ' P75', data: g('p75'), borderColor: 'transparent',
                        pointRadius: 0, backgroundColor: this.rgba(colr, 0.16),
                        fill: '-1', order: 5 });
        datasets.push({ label: label + ' P95', data: g('p95'), borderColor: 'transparent',
                        pointRadius: 0, backgroundColor: this.rgba(colr, 0.07),
                        fill: '-1', order: 5 });
        datasets.push({ label: label + ' median', data: g('p50'),
                        borderColor: this.rgba(colr, 0.5), borderWidth: 0.75,
                        borderDash: [3, 3], pointRadius: 0, fill: false, order: 4 });
      };

      const series = keyed
        ? [...new Set(j.today.map(t => t.series))].sort((a, b) => a - b)
        : [null];

      series.forEach((s, i) => {
        const colr = this.seriesColor(i);
        bandFor(j.band.filter(b => !keyed || b.series === s), colr,
                keyed ? this.deltaLabel(s) : '');
        const pts = xs.map(x => { const t = at(j.today, x, s); return t ? t.v : null; });
        datasets.push({
          label: keyed ? this.deltaLabel(s) : 'today',
          data: pts, borderColor: colr, backgroundColor: colr,
          borderWidth: 1.25, pointHoverRadius: 4, tension: 0, order: 1,
          // A fabricated node is marked on today's line, never dropped: the
          // band already excludes them from history, and a gap here would
          // read as missing data rather than as a value not to trust.
          pointRadius: xs.map(x => {
            const t = at(j.today, x, s); return (t && t.extrap) ? 2 : 0;
          }),
          pointBackgroundColor: xs.map(x => {
            const t = at(j.today, x, s); return (t && t.extrap) ? EQ_PINK : colr;
          }),
        });
      });

      if (j.atm_band && j.atm_band.length) bandFor(j.atm_band, EQ_GREY, 'ATM');
      if (j.atm_today && j.atm_today.length) {
        datasets.push({
          label: 'ATM',
          data: xs.map(x => { const t = j.atm_today.find(r => r.x === x); return t ? t.v : null; }),
          borderColor: '#e8e8e8', borderWidth: 1.25, borderDash: [6, 3],
          pointRadius: 0, tension: 0, order: 1,
        });
      }

      const self = this;
      const units = this.cbUnits(kind);
      const skewish = units !== 'vol_decimal';
      const todayAt = i => at(j.today, xs[i], null);
      EQ_CHARTS[key] = eqChart(el.getContext('2d'), {
        type: 'line',
        data: { labels: xs.map(x => String(x)), datasets },
        plugins: skewish ? [eqCurveZero] : [],
        options: {
          responsive: true, maintainAspectRatio: false, animation: false,
          layout: { padding: { right: 10 } },
          interaction: { mode: 'index', intersect: false },
          scales: {
            // The Term panel (kind term / skew_term) draws no axis titles:
            // its measure buttons and the tick units already say what the
            // axes are, and the room goes to the plot. The skew curve keeps
            // both.
            x: { title: { display: kind === 'skew', text: self.cbXLabel(kind),
                          color: '#8a8a8a', font: { size: 10 } },
                 ticks: { maxTicksLimit: 10, maxRotation: 0 },
                 grid: { display: false } },
            y: { ticks: { callback: v => self.fmtShort(v, units) },
                 // A skew is read against zero, so zero is always on the axis.
                 beginAtZero: skewish,
                 title: { display: kind === 'skew', text: self.cbYLabel(kind),
                          color: '#8a8a8a', font: { size: 10 } },
                 grid: { color: 'rgba(255,255,255,0.05)' } },
          },
          plugins: {
            // A legend, because the term panel draws a pink line, a blue line
            // and a white dashed one and nothing on screen said which delta
            // each was. Filtered to the real series: the band edges are four
            // shading datasets per series and would swamp it.
            //
            // Only where there is more than one line to name. The skew and
            // skew-term panels draw a single series, and a legend reading
            // "today" under them is a caption for something already obvious.
            legend: {
              display: keyed || !!(j.atm_today && j.atm_today.length),
              position: 'bottom',
              labels: {
                boxWidth: 10, boxHeight: 2, font: { size: 9 }, padding: 8,
                usePointStyle: false,
                filter: it => !/ (P\d+|median)$/.test(it.text),
              },
            },
            tooltip: {
              // Same reason: listing the four shading datasets turns a
              // five-line tooltip into a twenty-line one.
              filter: it => !/ P\d+$/.test(it.dataset.label),
              callbacks: {
                label: it => {
                  const s = `${it.dataset.label}  ${self.fmt(it.parsed.y, units)}`;
                  if (keyed || it.dataset.label !== 'today') return s;
                  const t = todayAt(it.dataIndex);
                  return s + (t && t.extrap ? '  · ' + self.cbFabText(t, skewish) : '');
                },
              },
            },
          },
        },
      });
    },

    cbXLabel(kind) {
      if (kind === 'skew') return 'put_delta  (25 = 25Δ put, 75 = 25Δ call)';
      return 'tenor (days)';
    },

    /** The measure a curve panel is showing: the server's echo once loaded. */
    cbMeasureOf(kind) {
      const j = this.cb[kind];
      if (j && j.measure) return j.measure;
      return kind === 'skew' ? this.cbMeasure : kind === 'skew_term' ? this.termMeasure : 'iv';
    },

    /** Display units, the Phase A/C ones: iv %, raw vol pts, relative %. */
    cbUnits(kind) {
      const m = this.cbMeasureOf(kind);
      return m === 'raw' ? 'vol_pts' : m === 'rel' ? 'ratio_pct' : 'vol_decimal';
    },

    cbYLabel(kind) {
      const m = this.cbMeasureOf(kind);
      if (m === 'raw') return 'raw skew · node iv − forward atm iv, vol pts';
      if (m === 'rel') return 'relative skew · node iv / forward atm iv − 1, %';
      return 'iv, %';
    },

    /** Why today's point is marked: a skew rests on the node AND the ATM. */
    cbFabText(t, skewish) {
      const why = [];
      if (skewish ? t.extrap_node : t.extrap) why.push('this node');
      if (skewish && t.extrap_atm) why.push('the ATM anchor (its 50-delta proxy)');
      return `fabricated by the smile fit (${why.join(' and ') || 'this node'})`;
    },

    /** put_delta in the language of the trade. 75 is a 25-delta CALL. */
    deltaLabel(dl) {
      if (dl == null) return '';
      if (dl === 50) return '50Δ put';
      return dl < 50 ? `${dl}Δ put` : `${100 - dl}Δ call`;
    },

    cbSubtitle(kind) {
      const j = this.cb[kind];
      if (!j) return '';
      const n = j.band.length ? Math.max(...j.band.map(b => b.n || 0)) : 0;
      const a = j.axis || {};
      const m = this.cbMeasureOf(kind);
      const what = kind === 'skew'
                   ? `${a.dte}d` + (m === 'raw' ? ' · raw skew' : m === 'rel' ? ' · relative skew' : '')
                 : kind === 'skew_term'
                   ? (m === 'rel' ? `${this.deltaLabel(a.wing)} / ATM − 1`
                                  : `${this.deltaLabel(a.wing)} − ATM`)
                 : (a.deltas || []).map(d => this.deltaLabel(d)).join(', ');
      return `${what} · band from ${n} prior sessions`;
    },

    // ── Row 6b: the tent ────────────────────────────────────────────────

    async loadTent() {
      this.tentLoading = true; this.tentError = '';
      try {
        const j = await eqGetJson('/api/equity-iv/tent?' + this._sq({
          dte: this.pageTenor, long_delta: this.tentLongDelta,
        }));
        if (j.error) { this.tentError = j.error; this.tent = null; }
        else {
          this.tent = j;
          if (j.available) this.adoptDtes(j.available.dtes);
          // The page control does NOT move to whatever the server snapped to.
          // The metric columns are pinned to the page tenor, so letting the
          // surface's nearest-fitted answer drag it would silently repoint
          // every rail. The panel reports the drawn tenor instead.
          this.renderTent();
        }
      } catch (e) {
        this.tentError = String(e.message || e); this.tent = null;
      } finally {
        this.tentLoading = false;
      }
    },

    renderTent() {
      if (typeof Chart === 'undefined') return;
      if (EQ_CHARTS.tent) { EQ_CHARTS.tent.destroy(); EQ_CHARTS.tent = null; }
      this.$nextTick(() => this.paintTent());
    },

    /* The 1×2 payoff at expiry, in ATM-implied-move units.
     *
     * Long one put at K_long, short two at K_short. Below K_short the position
     * loses one unit of notional per unit of further decline, which is the
     * whole risk of the structure and the reason the panel draws the payoff
     * rather than just the width. */
    paintTent() {
      const j = this.tent;
      if (!j || typeof Chart === 'undefined') return;
      const el = document.getElementById('eq-tent');
      if (!el) return;
      const L = j.long_leg, S = j.short_leg;
      if (!L || !S || L.sigma == null || S.sigma == null) return;

      /* Framed off the DATA: what has to be legible is the legs plus the
       * historical band, and that span gets ~80% of the width.
       *
       * Fixed windows do not work here. -4σ packed the structure into the
       * right quarter; -2.5σ was better and still left it small whenever the
       * short sits close in — and how far out the zero-cost strike lands is
       * exactly the thing that varies by name and by day. So the span of
       * interest is measured, then padded to 1/0.8 of itself. */
      const band = j.band || {};
      const lband = j.long_band || {};
      const G = j.ghost;
      const bandMarks = b => [b.p5, b.p25, b.p50, b.p75, b.p95]
        .filter(v => v != null).map(v => -Math.abs(v));
      const marks = [S.sigma, L.sigma, 0]
        .concat(bandMarks(band))
        .concat(bandMarks(lband))
        .concat(G ? [G.long_sigma, G.short_sigma].filter(v => v != null) : []);
      const iLo = Math.min(...marks), iHi = Math.max(...marks);
      const span = Math.max(0.4, iHi - iLo);
      const pad  = span * (1 / 0.8 - 1) / 2;
      const lo = iLo - pad, hi = iHi + pad;
      const net = (j.zc_cost != null) ? j.zc_cost : 0;

      /* A dense grid for hovering, PLUS the kinks themselves as exact
       * samples. On a uniform grid alone each vertex lands between two
       * samples and the peak is clipped by up to half a step — visible as a
       * marker line that misses the apex, and enough to stop the ghost's peak
       * matching today's even when the arithmetic behind it was right. The x
       * scale is linear (not categorical) precisely so these extra,
       * unevenly-spaced points do not distort the axis. */
      const xs = [];
      for (let i = 0; i <= 160; i++) xs.push(lo + (hi - lo) * i / 160);
      for (const v of [L.sigma, S.sigma].concat(G ? [G.long_sigma, G.short_sigma] : [])) {
        if (v != null && v > lo && v < hi) xs.push(v);
      }
      xs.sort((a, b) => a - b);

      // Payoff in the same sigma units as the x axis, so the vertical scale is
      // "implied moves of P&L" rather than dollars — comparable across dates
      // and names, which is the point of the whole panel.
      const payoff = (lng, shrt, k) => xs.map(x => ({
        x, y: k * (Math.max(0, lng - x) - 2 * Math.max(0, shrt - x)) - net,
      }));
      const ys = payoff(L.sigma, S.sigma, 1);

      /* The ghost: the same payoff shape at the MEDIAN long and short sigma.
       *
       * Scaled so its peak matches today's, deliberately. The two structures
       * generally cost different amounts, and an unnormalised ghost carries
       * that as a height difference — at which point "today is taller" reads
       * as "today is wider", which is a claim about a different leg entirely.
       * Matching heights strips the cost out and leaves only geometry: where
       * each kink sits. Narrower-than-usual and closer-to-spot-than-usual then
       * look different on the page instead of needing two numbers compared in
       * your head.
       *
       * Matched on WIDTH rather than on drawn peak height, and today's net is
       * applied to both. Peak height is width minus cost, so a debit bigger
       * than the width makes it negative — normalising on that would scale the
       * ghost by a negative number and draw it upside down. Width is always
       * positive, the shared net is a common vertical offset, and the peaks
       * still coincide exactly: k*gW - net == tW - net. */
      let gys = null;
      if (G && G.long_sigma != null && G.short_sigma != null) {
        const tW = L.sigma - S.sigma;              // today's width, > 0
        const gW = G.long_sigma - G.short_sigma;   // the usual width, > 0
        if (tW > 0 && gW > 0) {
          gys = payoff(G.long_sigma, G.short_sigma, tW / gW);
        }
      }

      const self = this;
      /* Ghost first so today's line paints over it. Neither dataset sets
       * `order`, so Chart.js keeps array order and index 0 draws behind. */
      const datasets = [];
      if (gys) {
        datasets.push({
          label: 'usual', data: gys,
          borderColor: 'rgba(255,255,255,0.24)', borderWidth: 1.25,
          pointRadius: 0, tension: 0, fill: false,
        });
      }
      datasets.push({
        label: 'today', data: ys,
        borderColor: EQ_BLUE, borderWidth: 1.25, pointRadius: 0,
        tension: 0, fill: false,
      });

      EQ_CHARTS.tent = eqChart(el.getContext('2d'), {
        type: 'line',
        data: { datasets },
        options: {
          responsive: true, maintainAspectRatio: false, animation: false,
          layout: { padding: { right: 10 } },
          interaction: { mode: 'index', intersect: false },
          scales: {
            x: { type: 'linear', min: lo, max: hi,
                 title: { display: true, text: 'σ from spot (ATM implied move)',
                          color: '#8a8a8a', font: { size: 10 } },
                 ticks: { maxTicksLimit: 9, maxRotation: 0,
                          callback: v => Number(v).toFixed(2) },
                 grid: { display: false } },
            y: { grid: { color: 'rgba(255,255,255,0.05)' },
                 ticks: { callback: v => v.toFixed(2) } },
          },
          plugins: {
            legend: { display: false },
            tooltip: { callbacks: {
              title: it => `${it[0].parsed.x.toFixed(2)}σ`,
              label: it => `${it.dataset.label} ${it.parsed.y.toFixed(3)}σ`,
            } },
            eqTentMarks: {
              band: j.band, longBand: j.long_band,
              longSigma: L.sigma, shortSigma: S.sigma,
              dnSigma: j.dn_width_sigma == null ? null : -Math.abs(j.dn_width_sigma),
              ghost: G,
            },
          },
        },
        plugins: [eqTentMarks],
      });
    },

    tentNote() {
      const j = this.tent;
      if (!j) return '';
      const bits = [];
      if (j.zc_width_sigma != null) {
        bits.push(`zero-cost short at ${Math.abs(j.zc_width_sigma).toFixed(2)}σ`);
      }
      if (j.dn_width_sigma != null) {
        bits.push(`delta-neutral at ${Math.abs(j.dn_width_sigma).toFixed(2)}σ`);
      }
      if (j.band && j.band.p50 != null) {
        bits.push(`usual ${Math.abs(j.band.p50).toFixed(2)}σ (P25–P75 ` +
                  `${Math.abs(j.band.p75).toFixed(2)}–${Math.abs(j.band.p25).toFixed(2)}, ` +
                  `P5–P95 ${Math.abs(j.band.p95).toFixed(2)}–${Math.abs(j.band.p5).toFixed(2)})`);
      }
      return bits.join('  ·  ');
    },

    /** The gap that is the actual skew reading, in the entry decision's units. */
    tentGapNote() {
      const j = this.tent;
      if (!j || j.zc_width_sigma == null || j.dn_width_sigma == null) return '';
      const gap = Math.abs(j.zc_width_sigma) - Math.abs(j.dn_width_sigma);
      const dir = gap > 0 ? 'further out than' : 'closer in than';
      return `Zero-cost sits ${Math.abs(gap).toFixed(2)}σ ${dir} delta-neutral — `
           + `${gap > 0 ? 'steep' : 'flat'} skew. That gap, not either number on `
           + `its own, is the skew reading in the units the entry uses.`;
    },

    /** What the grey tent is, or why there isn't one yet. */
    tentGhostNote() {
      const j = this.tent;
      if (!j) return '';
      if (j.ghost) {
        const g = j.ghost;
        return `Grey "usual" tent: the median structure over the window `
             + `(long ${Math.abs(g.long_sigma).toFixed(2)}σ, short `
             + `${Math.abs(g.short_sigma).toFixed(2)}σ, n=${g.n}), peak-matched `
             + `to today's so only the geometry differs — a tent that is `
             + `narrower than usual and one that sits closer to spot than usual `
             + `are different pictures, and the short's band alone cannot tell `
             + `them apart.`;
      }
      return j.ghost_unavailable_because
        ? `No "usual" tent: ${j.ghost_unavailable_because}.`
        : '';
    },

    /** Where the sigma axis comes from. One source, so there is no mismatch
     *  to warn about — this states the provenance instead. */
    tentSigmaNote() {
      const b = this.tent && this.tent.sigma_basis;
      if (!b || b.value == null) return '';
      const short = `short σ from ${b.source || 'the stored metric'} = `
                  + `${b.value.toFixed(2)}σ, plotted as stored`;
      if (b.long_source === 'stored') {
        return `${short}; long σ from ${b.long_column} = `
             + `${Math.abs(b.long_value).toFixed(2)}σ, likewise.`;
      }
      if (b.long_source === 'calibrated') {
        return `${short}; long σ placed on a scale calibrated from that same `
             + `stored pair, pending the long_sigma backfill.`;
      }
      return `${short}.`;
    },

    // ── Row 7a: sticky-strike decomposition ─────────────────────────────

    async loadSticky() {
      this.stickyLoading = true; this.stickyError = '';
      try {
        const j = await eqGetJson('/api/equity-iv/sticky-strike?'
          + this._sq({ dte: this.pageTenor }));
        if (j.error) { this.stickyError = j.error; this.sticky = null; }
        else { this.sticky = j; this.renderSticky(); }
      } catch (e) {
        this.stickyError = String(e.message || e); this.sticky = null;
      } finally {
        this.stickyLoading = false;
      }
    },

    renderSticky() {
      if (typeof Chart === 'undefined') return;
      if (EQ_CHARTS.sticky) { EQ_CHARTS.sticky.destroy(); EQ_CHARTS.sticky = null; }
      this.$nextTick(() => this.paintSticky());
    },

    /* Three smiles in strike space plus the residual on a twin axis.
     *
     * The residual is the panel's answer, so it gets its own scale rather
     * than being squeezed onto the IV axis where a 40bp repricing is a
     * hairline. Pink and filled, because "how much did the surface actually
     * reprice" is what the eye should land on. */
    /* Three smiles in strike space plus the residual on a twin axis.
     *
     * A LINEAR x axis carrying {x, y} points, not a category axis over shared
     * labels. The first version used categories over the union of both
     * sessions' strikes, which is wrong twice over: strikes are not evenly
     * spaced, and — the reason the panel rendered blank — spot moves, so the
     * delta-derived strikes differ between sessions. Every line then had a
     * value at its own ~19 strikes and null at the other session's, and with
     * pointRadius 0 and spanGaps false each segment was broken by a null.
     * Nothing drew, while the y-axis still scaled off the data and looked
     * entirely healthy.
     *
     * The residual gets its own scale rather than being squeezed onto the IV
     * axis, where a 40bp repricing is a hairline. It is the panel's answer,
     * so it is the filled pink one. */
    paintSticky() {
      const j = this.sticky;
      if (!j || typeof Chart === 'undefined') return;
      const el = document.getElementById('eq-sticky');
      if (!el) return;

      const xy = (rows, f) => rows
        .filter(p => p.strike != null && (f ? f(p) : p.iv) != null)
        .map(p => ({ x: p.strike, y: f ? f(p) : p.iv }))
        .sort((a, b) => a.x - b.x);

      const self = this;
      EQ_CHARTS.sticky = eqChart(el.getContext('2d'), {
        type: 'line',
        data: {
          datasets: [
            { label: 'residual (repricing)', yAxisID: 'yR',
              data: xy(j.residual, r => r.v), parsing: false,
              borderColor: EQ_PINK, backgroundColor: this.rgba(EQ_PINK, 0.14),
              borderWidth: 1, pointRadius: 0, fill: 'origin', tension: 0, order: 5 },
            { label: `${j.prev_date} smile`,
              data: xy(j.prev), parsing: false,
              borderColor: this.rgba('#8a8a8a', 0.85), borderWidth: 1,
              borderDash: [5, 3], pointRadius: 0, tension: 0, order: 2 },
            // Named for what it MEANS, not for how it was built. This is the
            // counterfactual and the most important line on the panel: the
            // prior smile with nothing changed except where spot sits.
            { label: `${j.prev_date} smile, if only spot moved`,
              data: xy(j.shifted), parsing: false,
              borderColor: this.rgba(EQ_BLUE, 0.55), borderWidth: 1,
              borderDash: [2, 2], pointRadius: 0, tension: 0, order: 2 },
            { label: `${j.date} smile`,
              data: xy(j.today), parsing: false,
              borderColor: EQ_BLUE, borderWidth: 1.5, pointRadius: 0,
              tension: 0, order: 1 },
          ],
        },
        options: {
          responsive: true, maintainAspectRatio: false, animation: false,
          layout: { padding: { right: 10 } },
          interaction: { mode: 'nearest', axis: 'x', intersect: false },
          scales: {
            x: { type: 'linear',
                 // No axis title: the tick values are strikes, and the
                 // height goes to the plot.
                 title: { display: false, text: 'strike', color: '#8a8a8a',
                          font: { size: 10 } },
                 ticks: { maxTicksLimit: 9, maxRotation: 0,
                          callback: v => Number(v).toFixed(0) },
                 grid: { display: false } },
            y: { position: 'left',
                 ticks: { callback: v => self.fmtShort(v, 'vol_decimal') },
                 grid: { color: 'rgba(255,255,255,0.05)' } },
            yR: { position: 'right',
                  ticks: { callback: v => (v * 100).toFixed(1) + 'pt' },
                  grid: { drawOnChartArea: false } },
          },
          plugins: {
            legend: { display: true, position: 'bottom',
                      labels: { boxWidth: 10, boxHeight: 2, font: { size: 9 },
                                padding: 8, usePointStyle: false } },
            tooltip: { callbacks: {
              title: it => 'strike ' + Number(it[0].parsed.x).toFixed(2),
              label: it => it.dataset.yAxisID === 'yR'
                ? `residual ${(it.parsed.y * 100).toFixed(2)} vol pts`
                : `${it.dataset.label}  ${self.fmt(it.parsed.y, 'vol_decimal')}`,
            } },
            eqSpotMarks: { spot: j.spot, prevSpot: j.prev_spot },
          },
        },
        plugins: [eqSpotMarks],
      });
    },

    stickyNote() {
      const j = this.sticky;
      if (!j) return '';
      const r = j.spot_return;
      const move = r == null ? '—' : (r * 100).toFixed(2) + '%';
      let s = `Spot ${move} since ${j.prev_date}. The dashed blue line is that `
            + `session's smile re-read at today's spot — the part of any skew `
            + `change that is strike migration, not repricing. Pink is the rest, `
            + `and the rest is the trade.`;
      if (j.n_out_of_domain) {
        s += `  ${j.n_out_of_domain} of today's strikes fall outside the prior `
           + `session's fitted range, so they have no sticky-delta reading and `
           + `no residual — the line stops rather than extrapolating one.`;
      }
      return s;
    },

    // ── Row 7b: the surface grid ────────────────────────────────────────

    async loadGrid() {
      this.gridLoading = true; this.gridError = '';
      try {
        const j = await eqGetJson('/api/equity-iv/surface-grid?'
          + this._sq({ view: this.gridView, z_window: this.zWindow }));
        if (j.error) { this.gridError = j.error; this.grid = null; }
        else {
          this.grid = j;
          if (j.dtes) this.adoptDtes(j.dtes);
        }
      } catch (e) {
        this.gridError = String(e.message || e); this.grid = null;
      } finally {
        this.gridLoading = false;
      }
    },

    setGridView(v) {
      if (this.gridView === v) return;
      this.gridView = v;
      this.loadGrid();
    },

    gridViews: EQ_GRID_VIEWS,

    gridCell(dte, dl) {
      if (!this.grid) return null;
      return this.grid.cells.find(c => c.dte === dte && c.put_delta === dl) || null;
    },

    /* Diverging blue/pink about zero, scaled to the view's own range.
     *
     * Scaled per view rather than on one fixed scale because the views are in
     * different units — raw IV is a level around 0.3, a 1-day change is a few
     * hundredths — and a shared scale would render four of the five flat. */
    gridRange() {
      if (!this.grid) return [0, 1];
      const vs = this.grid.cells.map(c => c.v).filter(v => v != null);
      if (!vs.length) return [0, 1];
      // IV is a level: a sequential ramp over its own range. Every other view
      // is signed and centred on zero.
      if (this.gridView === 'iv') return [Math.min(...vs), Math.max(...vs)];
      const m = Math.max(...vs.map(Math.abs));
      return [-m, m];
    },

    gridStyle(c) {
      if (!c || c.v == null) return 'background:transparent';
      const [lo, hi] = this.gridRange();
      if (this.gridView === 'iv') {
        const t = hi === lo ? 0.5 : (c.v - lo) / (hi - lo);
        return `background:${this.rgba(EQ_BLUE, 0.08 + t * 0.62)}`;
      }
      const m = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
      const t = Math.min(1, Math.abs(c.v) / m);
      const col = c.v >= 0 ? EQ_BLUE : EQ_PINK;
      return `background:${this.rgba(col, 0.06 + t * 0.64)}`;
    },

    /* Which grid rows were read straight off a listed expiry.
     *
     * `dte_actual` is the node's TRUE tenor. A row where it differs from the
     * target tenor came from a real expiry; a row where it matches exactly was
     * interpolated between the two that bracket the target. That is invisible
     * in the numbers and shows up as a step in the column — AAPL's 7d row
     * sitting below both 5d and 10d — which reads as a data fault until the
     * grid says which rows are which. It also MOVES as the expiry calendar
     * moves, so it cannot be learned once and remembered.
     *
     * The surface fit itself is built in the separate Open_Interest project,
     * so this is the stored signature of a direct read, not a claim about the
     * rule that produced it. */
    gridRow(dte) {
      if (!this.grid || !this.grid.rows) return null;
      return this.grid.rows.find(r => r.dte === dte) || null;
    },

    gridRowDirect(dte) {
      const r = this.gridRow(dte);
      return !!(r && r.direct);
    },

    gridRowTitle(dte) {
      const r = this.gridRow(dte);
      if (!r || r.dte_actual == null) return `${dte}-day tenor`;
      if (!r.direct) {
        return `${dte}-day target, blended from the expiries either side `
             + `(dte_actual ${r.dte_actual.toFixed(2)}).`;
      }
      return `${dte}-day target read DIRECTLY off a listed expiry at `
           + `${r.dte_actual.toFixed(2)} days — no blending. Rows around it are `
           + `interpolated, so a step here is the fit changing method, not the `
           + `surface changing shape.`;
    },

    gridDirectNote() {
      if (!this.grid || !this.grid.rows) return '';
      const hits = this.grid.rows.filter(r => r.direct).map(r => r.dte);
      if (!hits.length) return '';
      return `A · beside a tenor marks a row read directly off a listed expiry `
           + `rather than blended from the two either side (${hits.join(', ')}d `
           + `today). Those rows can sit a step away from their neighbours — `
           + `that is the fit changing method, not the surface changing shape, `
           + `and it moves as the expiry calendar moves.`;
    },

    gridFmt() {
      const hit = EQ_GRID_VIEWS.find(v => v.k === this.gridView);
      return hit ? hit.fmt : 'pt';
    },

    gridText(c) {
      if (!c || c.v == null) return '';
      const f = this.gridFmt();
      // Signed views say + explicitly; a rounded zero is never "-0.00".
      const signed = x => { const t = x.toFixed(2); return t === '-0.00' ? '0.00' : (x > 0 ? '+' + t : t); };
      if (f === 'iv')  return (c.v * 100).toFixed(2);
      if (f === 'pts' || f === 'pct') return signed(c.v * 100);
      if (f === 'z')   return signed(c.v);
      return (c.v * 100).toFixed(1);
    },

    /** Units for the tooltip, so a z is never read as vol points. */
    gridUnits() {
      const f = this.gridFmt();
      return f === 'z' ? 'σ' : (f === 'iv' || f === 'pct') ? '%' : 'vol pts';
    },

    /** The grid heading: what the numbers are, in what units, and for a z,
     *  against what -- so the cells can carry numbers alone. */
    gridHeading() {
      const hit = EQ_GRID_VIEWS.find(v => v.k === this.gridView);
      if (!hit) return '';
      let s = `${hit.label} · ${hit.unit}`;
      if (hit.fmt === 'z') {
        const b = this.grid && this.grid.basis;
        s += ` · last ${this.zWindow} daily (15:45) rows`
           + (b && b.spine_from ? ` ${b.spine_from} → ${b.spine_to}` : '')
           + (b && b.min_obs ? `, ≥ ${b.min_obs} valid` : '');
      }
      return s;
    },

    gridTitle(c) {
      if (!c) return '';
      const parts = [`${c.dte}d  ${this.deltaLabel(c.put_delta)}`];
      if (c.iv != null) parts.push(`IV ${this.fmt(c.iv, 'vol_decimal')}`);
      if (c.atm_iv != null) parts.push(`ATM ${this.fmt(c.atm_iv, 'vol_decimal')}`);
      if (c.strike != null) parts.push(`strike ${c.strike.toFixed(2)}`);
      if (c.v != null) {
        parts.push(`${this.gridViewLabel()} ${this.gridText(c)} ${this.gridUnits()}`);
      }
      if (c.n != null) parts.push(`${c.n} valid of the last ${this.zWindow} daily rows`);
      if (c.extrap) {
        // A skew cell rests on two inputs; say which one the fit fabricated.
        const skew = ['iv_minus_atm', 'z_iv_minus_atm', 'iv_rel_atm', 'z_iv_rel_atm']
          .includes(this.gridView);
        const why = [];
        if (c.extrap_node) why.push('this node');
        if (skew && c.extrap_atm) why.push('the ATM anchor (its 50-delta proxy)');
        parts.push(`fabricated by the smile fit (${why.join(' and ') || 'this node'}) — not an observation`);
      }
      return parts.join('\n');
    },

    gridViewLabel() {
      const hit = EQ_GRID_VIEWS.find(v => v.k === this.gridView);
      return hit ? hit.label : this.gridView;
    },

    gridNote() {
      const j = this.grid;
      if (!j) return '';
      let s = '';
      const skewView = ['iv_minus_atm', 'z_iv_minus_atm', 'iv_rel_atm', 'z_iv_rel_atm']
        .includes(this.gridView);
      if (skewView) {
        s = 'Anchored on equity_atm at k=0 (forward ATM), not put_delta 50 — they are '
          + 'different nodes and the difference is what is being measured. '
          + 'Spread-to-ATM rather than the cell’s own IV, because z-scoring '
          + 'IV lights the whole grid up together whenever vol is high or '
          + 'low and turns a heatmap into an expensive ATM readout. A skew '
          + 'cell is marked fabricated when the node OR the ATM anchor is.';
      } else if (j.reference_date) {
        s = `Change against the ${j.reference_date} close, per node.`;
      }
      if (this.gridView.startsWith('z_')) {
        s += `  z is scored exactly as the stored metrics are: against this `
           + `ticker's last ${this.zWindow} daily (15:45) rows before the date, `
           + `missing days counted in the ${this.zWindow}, at least `
           + `${(j.basis && j.basis.min_obs) || '?'} valid, sample stdev, `
           + `extrapolated history included, each past day normalised by its own `
           + `ATM. The Z window sets it; the History window does not.`;
      }
      if (j.n_thin_baseline) {
        s += `  ${j.n_thin_baseline} cell(s) had too little history to score and `
           + `are blank rather than shown at zero.`;
      }
      if (j.n_flat_baseline) {
        s += `  ${j.n_flat_baseline} cell(s) have a flat history (no variance) `
           + `and are blank.`;
      }
      return s;
    },

    // ── Row 8a: the time-scatter ────────────────────────────────────────

    tsXCol() { return this.resolve(this.tsBaseX, this.tsZX); },
    tsYCol() { return this.resolve(this.tsBaseY, this.tsZY); },

    onTsFamily(axis) {
      if (axis === 'x') {
        this.tsBaseX = this.firstMetric(this.tsFamX);
        if (!this.hasZ(this.tsBaseX)) this.tsZX = false;
      } else {
        this.tsBaseY = this.firstMetric(this.tsFamY);
        if (!this.hasZ(this.tsBaseY)) this.tsZY = false;
      }
      this.loadTimeScatter();
    },

    setTsForm(axis, useZ) {
      const base = axis === 'x' ? this.tsBaseX : this.tsBaseY;
      if (useZ && !this.hasZ(base)) return;   // no z variant — the toggle is inert
      if (axis === 'x') this.tsZX = useZ; else this.tsZY = useZ;
      this.loadTimeScatter();
    },

    /** Copy the Cross-section's current pair, for when the two should match. */
    tsCopyGlobal() {
      this.tsFamX = this.xFam; this.tsBaseX = this.xBase; this.tsZX = this.xZ;
      this.tsFamY = this.yFam; this.tsBaseY = this.yBase; this.tsZY = this.yZ;
      this.loadTimeScatter();
    },

    async loadTimeScatter() {
      this.tscatLoading = true; this.tscatError = '';
      try {
        const j = await eqGetJson('/api/equity-iv/time-scatter?' + this._sq({
          x: this.tsXCol(), y: this.tsYCol(),
        }));
        if (j.error) { this.tscatError = j.error; this.tscat = null; }
        else { this.tscat = j; this.renderTimeScatter(); }
      } catch (e) {
        this.tscatError = String(e.message || e); this.tscat = null;
      } finally {
        this.tscatLoading = false;
      }
    },

    renderTimeScatter() {
      if (typeof Chart === 'undefined') return;
      if (EQ_CHARTS.tscat) { EQ_CHARTS.tscat.destroy(); EQ_CHARTS.tscat = null; }
      this.$nextTick(() => this.paintTimeScatter());
    },

    /* ONE age-scatter renderer, shared by Path and Spot-vol.
     *
     * These were two implementations of the same rule -- older points on an
     * age gradient, the most recent EQ_RECENT_N in pink, the current reading
     * highlighted -- and they diverged on screen three times running despite
     * calling the same ramp helpers. A rule written twice is a rule that will
     * diverge again, so there is now one path and the callers differ only in
     * what they hand it.
     *
     * cfg: { key, el, hist, highlight, fit, xTitle, yTitle, xTick, yTick,
     *        label }
     *   hist       oldest-first. Order IS the age, so the caller must not
     *              re-sort it.
     *   highlight  the single current point, drawn brightest, or null.
     *   fit        [{x,y},{x,y}] for a regression line, or null.
     */
    paintAgeScatter(cfg) {
      if (typeof Chart === 'undefined') return;
      const el = document.getElementById(cfg.el);
      if (!el || !cfg.hist.length) return;
      if (EQ_CHARTS[cfg.key]) { EQ_CHARTS[cfg.key].destroy(); EQ_CHARTS[cfg.key] = null; }

      const self = this;
      const hist = cfg.hist;
      const hi   = cfg.highlight ? [cfg.highlight] : [];
      const datasets = [];

      if (cfg.fit && cfg.fit.length === 2) {
        datasets.push({
          label: 'fit', data: cfg.fit, parsing: false, showLine: true,
          borderColor: this.rgba(EQ_BLUE, 0.7), borderWidth: 1,
          borderDash: [5, 3], pointRadius: 0, order: 4,
        });
      }
      datasets.push({
        label: cfg.label || 'history',
        data: hist.map(p => ({ x: p.x, y: p.y })), parsing: false, showLine: false,
        pointRadius: hist.map((_, i) => eqRecentRadius(i, hist.length)),
        pointHoverRadius: 6,
        pointBackgroundColor: hist.map((_, i) => eqRecentColor(i, hist.length)),
        // A thin dark ring on the recent run only. Ten pink dots in a quiet
        // stretch land almost on top of each other and read as about five;
        // the ring keeps them individually countable without making the
        // older cloud noisier.
        pointBorderColor: hist.map((_, i) =>
          (hist.length - 1 - i) < EQ_RECENT_N ? 'rgba(20,20,20,0.85)' : 'transparent'),
        pointBorderWidth: hist.map((_, i) =>
          (hist.length - 1 - i) < EQ_RECENT_N ? 0.75 : 0),
        order: 2,
      });
      if (hi.length) {
        datasets.push({
          label: 'current', data: hi.map(p => ({ x: p.x, y: p.y })),
          parsing: false, showLine: false,
          pointRadius: 6, pointHoverRadius: 8,
          pointBackgroundColor: cfg.highlightHollow ? EQ_SURF : EQ_PINK,
          pointBorderColor: cfg.highlightHollow ? EQ_PINK : '#ffffff',
          pointBorderWidth: cfg.highlightHollow ? 2 : 1.5,
          order: 1,
        });
      }

      const fitOffset = (cfg.fit && cfg.fit.length === 2) ? 1 : 0;
      EQ_CHARTS[cfg.key] = eqChart(el.getContext('2d'), {
        type: 'scatter',
        data: { datasets },
        options: {
          responsive: true, maintainAspectRatio: false, animation: false,
          layout: { padding: { right: 10 } },
          scales: {
            x: { title: { display: true, text: cfg.xTitle, color: '#8a8a8a',
                          font: { size: 10 } },
                 ticks: { callback: v => cfg.xTick(v) },
                 grid: { color: 'rgba(255,255,255,0.05)' } },
            y: { title: { display: true, text: cfg.yTitle, color: '#8a8a8a',
                          font: { size: 10 } },
                 ticks: { callback: v => cfg.yTick(v) },
                 grid: { color: 'rgba(255,255,255,0.05)' } },
          },
          plugins: {
            legend: { display: false },
            tooltip: {
              filter: it => it.datasetIndex !== (fitOffset - 1),
              callbacks: {
                label: it => {
                  const src = it.datasetIndex === fitOffset ? hist : hi;
                  const p = src[it.dataIndex];
                  return p ? cfg.tip(p) : '';
                },
              },
            },
            eqZeroLines: { x: true, y: true },
          },
        },
        plugins: [eqZeroLines],
      });
    },

    /* The point of the panel is the PATH, and a path needs a direction. */
    paintTimeScatter() {
      const j = this.tscat;
      if (!j) return;
      const pts = j.points.filter(p => p.x != null && p.y != null);
      const today = pts.find(p => p.today) || null;
      const hist = pts.filter(p => !p.today);
      const self = this;
      this.paintAgeScatter({
        key: 'tscat', el: 'eq-tscat', hist, highlight: today,
        highlightHollow: false, fit: null,
        xTitle: eqMetricLabel(j.x), yTitle: eqMetricLabel(j.y),
        xTick: v => self.fmtShort(v, eqDispUnits(j.x)),
        yTick: v => self.fmtShort(v, eqDispUnits(j.y)),
        tip: p => `${p.date}  ${self.fmtShort(p.x, eqDispUnits(j.x))} / `
                + `${self.fmtShort(p.y, eqDispUnits(j.y))}`,
      });
    },

    // ── Row 8b: spot-vol scatter ────────────────────────────────────────

    async loadSpotVol() {
      this.svolLoading = true; this.svolError = '';
      try {
        const j = await eqGetJson('/api/equity-iv/spot-vol?'
          + this._sq({ dte: EQ_SPOTVOL_TENOR }));
        if (j.error) { this.svolError = j.error; this.svol = null; }
        else { this.svol = j; this.renderSpotVol(); }
      } catch (e) {
        this.svolError = String(e.message || e); this.svol = null;
      } finally {
        this.svolLoading = false;
      }
    },

    renderSpotVol() {
      if (typeof Chart === 'undefined') return;
      if (EQ_CHARTS.svol) { EQ_CHARTS.svol.destroy(); EQ_CHARTS.svol = null; }
      this.$nextTick(() => this.paintSpotVol());
    },

    paintSpotVol() {
      const j = this.svol;
      if (!j) return;
      const hist = j.points.filter(p => !p.partial);
      const live = j.points.find(p => p.partial) || null;
      if (!hist.length) return;

      const xs = hist.map(p => p.ret);
      const lo = Math.min(...xs), hi = Math.max(...xs);
      const fit = (j.fit && j.fit.beta != null)
        ? [{ x: lo, y: j.fit.alpha + j.fit.beta * lo },
           { x: hi, y: j.fit.alpha + j.fit.beta * hi }]
        : null;

      this.paintAgeScatter({
        key: 'svol', el: 'eq-svol',
        hist: hist.map(p => ({ x: p.ret, y: p.d_iv, date: p.date, partial: false })),
        // Hollow, like the live point on the history line and for the same
        // reason: a part-session move is not an overnight move.
        highlight: live ? { x: live.ret, y: live.d_iv, date: live.date, partial: true } : null,
        highlightHollow: true,
        fit,
        xTitle: 'underlying log return', yTitle: 'Δ ATM IV',
        xTick: v => (v * 100).toFixed(1) + '%',
        yTick: v => (v * 100).toFixed(1) + 'pt',
        tip: p => `${p.date}  ret ${(p.x * 100).toFixed(2)}%  `
                + `ΔIV ${(p.y * 100).toFixed(2)}pt`
                + (p.partial ? '  · partial session, not in the fit' : ''),
      });
    },

    svolNote() {
      const j = this.svol;
      if (!j || !j.fit) return '';
      const f = j.fit;
      if (f.beta == null) {
        return `Not enough overnight moves in this window to fit a line (${j.n_fit}).`;
      }
      return `β ${f.beta.toFixed(2)}  ·  R² ${f.r2 == null ? '—' : f.r2.toFixed(2)}`
           + `  ·  ${j.n_fit} overnight moves at ${j.dte}d. The header chips carry `
           + `the stored β; this is the cloud behind it. A respectable β can come `
           + `from two regimes averaged together or three outliers carrying the `
           + `fit, and only the shape says which.`;
    },

    // ── Row 9: open interest, from the existing chain endpoints ─────────

    async loadOi() {
      if (!this.oiOpen || !this.selectedTicker) return;
      this.oiLoading = true; this.oiError = ''; this.oiNote = '';
      try {
        // The chain store is a different dataset from equity_surface — parquet
        // per (ticker, year), keyed on daily_features dates. A ticker in the
        // IV universe is not guaranteed to be in it, and the honest answer
        // when it is not is to say so rather than draw an empty panel.
        if (!this.oiDates.length) {
          const dj = await eqGetJson('/api/ticker-analysis/chain/dates?ticker='
            + encodeURIComponent(this.selectedTicker));
          this.oiDates = dj.dates || [];
        }
        if (!this.oiDates.length) {
          this.oiError = `No option-chain history for ${this.selectedTicker}. `
            + `The OI store is a separate dataset from the IV surface and does `
            + `not cover every ticker in this universe.`;
          this.oi = null;
          return;
        }
        if (!this.oiDate || !this.oiDates.includes(this.oiDate)) {
          // Nearest chain date at or before the page's date; the two datasets
          // are captured independently and do not always have the same days.
          const want = this.date || this.oiDates[this.oiDates.length - 1];
          const usable = this.oiDates.filter(d => d <= want);
          this.oiDate = usable.length ? usable[usable.length - 1]
                                      : this.oiDates[0];
          if (this.oiDate !== want) {
            this.oiNote = `Nearest chain date at or before ${want} is ${this.oiDate}.`;
          }
        }

        const base = { ticker: this.selectedTicker, date: this.oiDate,
                       side: this.oiSide };
        const q = new URLSearchParams(base);
        const dteParam = this.oiDteParam();
        if (dteParam) q.set('dte_bands', dteParam);
        if (this.oiTab === 'doi') q.set('n', String(this.oiDoiN));
        if (this.oiTab === 'flow') { q.set('lookback', String(this.oiLookback)); q.set('mode', 'oi'); }
        const path = this.oiTab === 'profile' ? 'oi-profile'
                   : this.oiTab === 'doi' ? 'doi-profile' : 'flow';

        // The reference lines are computed from the OI PROFILE, which the
        // other two tabs do not return. Fetched alongside them, under the
        // same date / side / DTE filters, so the lines mean the same thing on
        // every tab rather than appearing on one.
        const wantRef = this.oiTab !== 'profile';
        const rq = new URLSearchParams(base);
        if (dteParam) rq.set('dte_bands', dteParam);

        /* The flow map's matrix is total OI per (strike, session) — the
         * endpoint sums both option types unless `side` filters — so a
         * per-session CALL and PUT weighted average cannot be derived from
         * it. It can be derived from two more flow fetches at side=call and
         * side=put, which is cheaper than it looks: each is one parquet pass
         * over the same window, cached server-side on the same key, and the
         * column-wise weighting afterwards is arithmetic on data already in
         * hand. So it costs two extra reads on the FIRST view of the flow tab
         * per (ticker, date, lookback, DTE band) and nothing on re-render or
         * zoom. */
        const sideFlow = (sd) => {
          const fq = new URLSearchParams(base);
          fq.set('side', sd);
          fq.set('lookback', String(this.oiLookback));
          fq.set('mode', 'oi');
          if (dteParam) fq.set('dte_bands', dteParam);
          return eqGetJson('/api/ticker-analysis/chain/flow?' + fq);
        };
        const wantFlowSides = this.oiTab === 'flow';

        const [j, rj, cf, pf] = await Promise.all([
          eqGetJson(`/api/ticker-analysis/chain/${path}?` + q),
          wantRef ? eqGetJson('/api/ticker-analysis/chain/oi-profile?' + rq)
                  : Promise.resolve(null),
          wantFlowSides ? sideFlow('call') : Promise.resolve(null),
          wantFlowSides ? sideFlow('put')  : Promise.resolve(null),
        ]);

        if (j.error) { this.oiError = j.error; this.oi = null; return; }
        this.oiRef = this.oiRefLevels(rj || j);
        this.oiFlowCall = this.oiWeightedPath(cf);
        this.oiFlowPut  = this.oiWeightedPath(pf);
        if (j.empty) {
          this.oi = j;
          this.oiError = `No chain rows for ${this.oiDate} at this DTE / side `
            + `filter. Widen the DTE range or pick another date.`;
        } else { this.oi = j; this.renderOi(); }
      } catch (e) {
        this.oiError = String(e.message || e); this.oi = null;
      } finally {
        this.oiLoading = false;
      }
    },

    /* Three reference levels, all computed from the CHAIN payload itself.
     *
     * This replaces the structure-strike overlay, and the change is not only
     * cosmetic: the structure's strikes come from equity_surface and the
     * chain's ladder is split-adjusted off daily_features, so that overlay
     * was drawing across two bases that do not agree. These three come from
     * one payload, so there is nothing to reconcile.
     *
     * OI-weighted average strike rather than max-OI strike: the single
     * largest strike is often an artefact of one old expiry, while the
     * weighted average says where the positioning actually sits. */
    oiRefLevels(j) {
      const out = { spot: (j && j.spot != null) ? Number(j.spot) : null,
                    call: null, put: null };
      const rows = (j && j.strikes) || [];
      let cw = 0, cs = 0, pw = 0, ps = 0;
      for (const r of rows) {
        const k = Number(r.strike);
        if (!isFinite(k)) continue;
        const c = Number(r.call_oi) || 0, p = Number(r.put_oi) || 0;
        cw += c; cs += c * k; pw += p; ps += p * k;
      }
      if (cw > 0) out.call = cs / cw;
      if (pw > 0) out.put = ps / pw;
      return out;
    },

    /* Column-wise OI-weighted average strike: sum(strike * oi) / sum(oi) per
     * session. Sessions with no OI at all yield null rather than 0, so the
     * line breaks instead of diving to the axis. */
    oiWeightedPath(j) {
      if (!j || j.error || j.empty) return null;
      const strikes = (j.strikes || []).map(Number);
      const matrix = j.matrix || [];
      const dates = j.dates || [];
      if (!strikes.length || !matrix.length) return null;
      const out = [];
      for (let di = 0; di < dates.length; di++) {
        let w = 0, ws = 0;
        for (let si = 0; si < matrix.length; si++) {
          const v = Number((matrix[si] || [])[di]);
          if (!isFinite(v) || v <= 0) continue;
          w += v; ws += v * strikes[si];
        }
        out.push(w > 0 ? { x: di, y: ws / w } : null);
      }
      return out.filter(Boolean);
    },

    toggleOi() {
      this.oiOpen = !this.oiOpen;
      if (this.oiOpen) this.loadOi();
    },

    setOiTab(t) { if (this.oiTab !== t) { this.oiTab = t; this.loadOi(); } },
    setOiSide(v) { if (this.oiSide !== v) { this.oiSide = v; this.loadOi(); } },
    /** Toggle one band. "all" is the empty selection, so picking it clears. */
    toggleOiDte(v) {
      if (!v) {
        if (!this.oiDteSel.length) return;
        this.oiDteSel = [];
      } else {
        const i = this.oiDteSel.indexOf(v);
        if (i >= 0) this.oiDteSel.splice(i, 1);
        else this.oiDteSel.push(v);
      }
      this.loadOi();
    },

    oiDteOn(v) {
      return v ? this.oiDteSel.includes(v) : this.oiDteSel.length === 0;
    },

    /** The CSV the chain endpoints want, or '' for every expiry. */
    oiDteParam() {
      // Ordered by their low bound so the value is stable regardless of the
      // order they were clicked -- it is a cache key on the server.
      return [...this.oiDteSel]
        .sort((a, b) => parseInt(a, 10) - parseInt(b, 10))
        .join(',');
    },

    setOiDateIdx(i) {
      const n = parseInt(i, 10);
      if (!isFinite(n) || !this.oiDates.length) return;
      const d = this.oiDates[Math.max(0, Math.min(this.oiDates.length - 1, n))];
      if (d === this.oiDate) return;
      this.oiDate = d;
      this.oiNote = '';
      this.loadOi();
    },

    /* One session per click. The slider spans the whole store — several
     * hundred sessions across a few hundred pixels — so it moves a week or
     * more per pixel and cannot land on a chosen day. */
    stepOiDate(delta) {
      if (!this.oiDates.length) return;
      this.setOiDateIdx(this.oiDateIdx + delta);
    },

    get oiDateIdx() {
      const i = this.oiDates.indexOf(this.oiDate);
      return i < 0 ? Math.max(0, this.oiDates.length - 1) : i;
    },

    get oiAtStart() { return this.oiDateIdx <= 0; },
    get oiAtEnd() { return this.oiDateIdx >= this.oiDates.length - 1; },

    oiStrikeList() {
      const j = this.oi;
      if (!j) return [];
      if (this.oiTab === 'flow') return (j.strikes || []).map(Number);
      return (j.strikes || []).map(r => Number(r.strike));
    },

    // ── flow zoom ───────────────────────────────────────────────────────

    /* The flow map's strike axis spans every strike ever listed, most of
     * which carry nothing. Drawn full-range the interesting band is a few
     * pixels tall, which is why the Ticker Analysis version reads better —
     * it is not bigger, it is zoomed.
     *
     * The default half-range is measured: the narrowest band around spot that
     * holds ~90% of the map's total absolute flow. Zoom multiplies it. */
    oiFlowRange() {
      const j = this.oi;
      if (!j || this.oiTab !== 'flow') return null;
      const strikes = (j.strikes || []).map(Number);
      const matrix = j.matrix || [];
      if (!strikes.length || !matrix.length) return null;
      const centre = (this.oiRef && this.oiRef.spot) || strikes[Math.floor(strikes.length / 2)];

      const weight = strikes.map((k, si) =>
        (matrix[si] || []).reduce((a, v) => a + Math.abs(Number(v) || 0), 0));
      const total = weight.reduce((a, w) => a + w, 0);
      let half;
      if (total > 0) {
        // Grow a window outward from spot until it holds 90% of the flow.
        const order = strikes.map((k, i) => ({ d: Math.abs(k - centre), w: weight[i] }))
                             .sort((a, b) => a.d - b.d);
        let acc = 0;
        half = order[order.length - 1].d;
        for (const o of order) {
          acc += o.w;
          if (acc >= total * 0.90) { half = o.d; break; }
        }
      } else {
        half = (Math.max(...strikes) - Math.min(...strikes)) / 2;
      }
      half = Math.max(half, centre * 0.02) * this.oiFlowZoom;
      return { min: centre - half, max: centre + half, centre };
    },

    setOiFlowZoom(mult) {
      const z = Math.max(0.15, Math.min(8, this.oiFlowZoom * mult));
      if (z === this.oiFlowZoom) return;
      this.oiFlowZoom = z;
      this.renderOi();
    },

    resetOiFlowZoom() {
      if (this.oiFlowZoom === 1) return;
      this.oiFlowZoom = 1;
      this.renderOi();
    },

    renderOi() {
      if (typeof Chart === 'undefined') return;
      if (EQ_CHARTS.oi) { EQ_CHARTS.oi.destroy(); EQ_CHARTS.oi = null; }
      this.$nextTick(() => this.paintOi());
    },

    /* One renderer per payload shape.
     *
     * The three chain endpoints return three DIFFERENT shapes, and the first
     * version of this panel pointed all three tabs at a single renderer that
     * only understood the profile's. ΔOI came back as {strike, doi} and drew
     * nothing; flow came back as a strike x time matrix whose `strikes` are
     * bare numbers, so reading r.strike gave undefined and the axis filled
     * with NaN. Both looked like "no data" rather than like a bug. */
    paintOi() {
      const j = this.oi;
      if (!j || typeof Chart === 'undefined' || j.empty) return;
      const el = document.getElementById('eq-oi');
      if (!el) return;
      if (this.oiTab === 'profile') return this.paintOiProfile(el, j);
      if (this.oiTab === 'doi') return this.paintOiDoi(el, j);
      return this.paintOiFlow(el, j);
    },

    _oiRefPlugin(horizontal) {
      const r = this.oiRef || {};
      const marks = [];
      if (r.spot != null) marks.push({ v: r.spot, color: '#e8e8e8', label: 'spot' });
      if (r.call != null) marks.push({ v: r.call, color: EQ_BLUE, label: 'call OI avg' });
      if (r.put  != null) marks.push({ v: r.put,  color: EQ_PINK, label: 'put OI avg' });
      return { marks, strikes: this.oiStrikeList(), horizontal: !!horizontal };
    },

    paintOiProfile(el, j) {
      const rows = j.strikes || [];
      EQ_CHARTS.oi = eqChart(el.getContext('2d'), {
        type: 'bar',
        data: {
          labels: rows.map(r => Number(r.strike).toFixed(2)),
          datasets: [
            { label: 'put',  data: rows.map(r => r.put_oi),
              backgroundColor: this.rgba(EQ_PINK, 0.6), borderWidth: 0 },
            { label: 'call', data: rows.map(r => r.call_oi),
              backgroundColor: this.rgba(EQ_BLUE, 0.6), borderWidth: 0 },
          ],
        },
        options: this._oiBarOptions('open interest'),
      });
    },

    paintOiDoi(el, j) {
      const rows = j.strikes || [];
      // Signed: a build and an unwind are opposite facts and must not share a
      // colour. Blue for a build, pink for an unwind — the page's directions.
      const vals = rows.map(r => r.doi);
      const self = this;
      EQ_CHARTS.oi = eqChart(el.getContext('2d'), {
        type: 'bar',
        data: {
          labels: rows.map(r => Number(r.strike).toFixed(2)),
          datasets: [{
            label: 'ΔOI', data: vals, borderWidth: 0,
            backgroundColor: vals.map(v =>
              self.rgba(v >= 0 ? EQ_BLUE : EQ_PINK, 0.65)),
          }],
        },
        options: this._oiBarOptions(
          'ΔOI  (' + (j.date_prev || '') + ' → ' + (j.date || '') + ')'),
      });
    },

    paintOiFlow(el, j) {
      const dates = j.dates || [];
      const strikes = (j.strikes || []).map(Number);
      const matrix = j.matrix || [];
      const scale = j.max || 1;
      const range = this.oiFlowRange();
      const pts = [];
      for (let si = 0; si < matrix.length; si++) {
        const k = strikes[si];
        // Clipped to the visible band rather than left to the scale: several
        // thousand off-screen points cost paint time and nothing else.
        if (range && (k < range.min || k > range.max)) continue;
        const row = matrix[si] || [];
        for (let di = 0; di < row.length; di++) {
          const v = row[di];
          if (v == null || v === 0) continue;
          pts.push({ x: di, y: k, v });
        }
      }
      const self = this;
      EQ_CHARTS.oi = eqChart(el.getContext('2d'), {
        type: 'scatter',
        data: {
          datasets: [
            { label: 'flow', data: pts, parsing: false,
              pointRadius: pts.map(p =>
                Math.max(1, Math.min(7, 1 + 6 * Math.sqrt(Math.abs(p.v) / scale)))),
              pointBackgroundColor: pts.map(p =>
                self.rgba(p.v >= 0 ? EQ_BLUE : EQ_PINK, 0.55)),
              pointBorderWidth: 0, order: 2 },
            // The spot path, so "where OI concentrated" can be read against
            // "where price went" — which is the whole point of the panel.
            { label: 'spot', parsing: false, showLine: true, pointRadius: 0,
              data: (j.spots || []).map((s, i) => (s == null ? null : { x: i, y: s }))
                                   .filter(Boolean),
              borderColor: '#e8e8e8', borderWidth: 1, order: 1 },
            // Where the call and put books sat, session by session. Their
            // spread against each other, and against the spot path, is the
            // thing a single end-of-window number cannot show.
            { label: 'call OI avg', parsing: false, showLine: true, pointRadius: 0,
              data: this.oiFlowCall || [],
              borderColor: this.rgba(EQ_BLUE, 0.9), borderWidth: 1,
              borderDash: [3, 2], order: 1 },
            { label: 'put OI avg', parsing: false, showLine: true, pointRadius: 0,
              data: this.oiFlowPut || [],
              borderColor: this.rgba(EQ_PINK, 0.9), borderWidth: 1,
              borderDash: [3, 2], order: 1 },
          ],
        },
        options: {
          responsive: true, maintainAspectRatio: false, animation: false,
          layout: { padding: { right: 10 } },
          scales: {
            x: { type: 'linear', grid: { display: false },
                 ticks: { maxTicksLimit: 8, maxRotation: 0,
                          callback: v => dates[Math.round(v)] || '' } },
            y: { type: 'linear', grid: { color: 'rgba(255,255,255,0.05)' },
                 min: range ? range.min : undefined,
                 max: range ? range.max : undefined,
                 ticks: { callback: v => Number(v).toFixed(0) } },
          },
          plugins: {
            legend: { display: false },
            tooltip: { filter: it => it.datasetIndex === 0, callbacks: {
              label: it => {
                const p = pts[it.dataIndex];
                if (!p) return '';
                return `${dates[p.x] || ''}  strike ${p.y}  `
                     + `${p.v >= 0 ? '+' : ''}${self.fmtShort(p.v, 'count')}`;
              },
            } },
            // Today's levels, drawn only at the right edge — see eqRefLines.
            eqRefLines: this._oiRefPlugin(true),
          },
        },
        plugins: [eqRefLines],
      });
    },

    _oiBarOptions(yLabel) {
      const self = this;
      return {
        responsive: true, maintainAspectRatio: false, animation: false,
        layout: { padding: { right: 10, top: 14 } },
        interaction: { mode: 'index', intersect: false },
        scales: {
          x: { grid: { display: false },
               ticks: { maxTicksLimit: 12, maxRotation: 0 } },
          y: { title: { display: true, text: yLabel, color: '#8a8a8a',
                        font: { size: 10 } },
               grid: { color: 'rgba(255,255,255,0.05)' },
               ticks: { callback: v => self.fmtShort(v, 'count') } },
        },
        plugins: {
          legend: { display: false },
          eqRefLines: this._oiRefPlugin(false),
        },
      };
    },

    oiRefNote() {
      const r = this.oiRef || {};
      const bits = [];
      if (r.spot != null) bits.push(`spot ${Number(r.spot).toFixed(2)}`);
      if (r.call != null) bits.push(`call OI avg ${r.call.toFixed(2)}`);
      if (r.put  != null) bits.push(`put OI avg ${r.put.toFixed(2)}`);
      return bits.join('  ·  ');
    },

    // ── formatting ───────────────────────────────────────────────────────

    /** Full-precision value for tooltips and table cells. A null metric is a
     *  legitimate absence — a thin chain lacks wing nodes — so it renders as
     *  an em dash, never as zero. */
    fmt(v, units) {
      if (v === null || v === undefined) return '—';
      if (typeof v === 'boolean') return v ? 'yes' : 'no';
      if (typeof v !== 'number') return String(v);
      const f = EQ_FMT[units];
      return f ? f(v) : (Math.abs(v) >= 1000 ? v.toFixed(0) : v.toFixed(3));
    },

    /** Compact form for axis ticks and ramp ends. */
    fmtShort(v, units) {
      if (v === null || v === undefined) return '—';
      if (typeof v !== 'number') return String(v);
      if (units === 'vol_decimal' || units === 'fraction' || units === 'log_return') {
        return (v * 100).toFixed(1) + '%';
      }
      if (units === 'z_score' || units === 'sigma') return v.toFixed(1);
      if (units === 'vol_pts') return (v * 100).toFixed(1) + 'pt';
      if (units === 'ratio_pct') return (v * 100).toFixed(1) + '%';
      if (Math.abs(v) >= 100) return v.toFixed(0);
      return v.toFixed(2);
    },
  }));
});
