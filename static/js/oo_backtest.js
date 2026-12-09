/* ============================================================================
 * OO/Mesosim Backtest page — analysis of an Option Omega CSV or DeltaRay
 * Mesosim JSON trade log. Replaces the Plotly Dash app in
 * Options-Backtest-Dashboard.
 *
 * EVERYTHING RENDERS OFF THE REGISTRY (/api/oo-backtest/registry). The
 * sidebar filters and the metric sections are loops over that list; no metric
 * column is named in this file. Adding a metric is one registry entry.
 *
 * FILTERING HAPPENS HERE, NOT ON THE SERVER. The whole trade log arrives once,
 * columnar, with ISO date strings; a filter change never makes a request.
 *
 * Phase 2: uploads are joined to main.index_ohlc on the server (VIX levels at
 * the entry bar, gaps against the prior session, both ratio bases); the
 * sidebar shows read-only market freshness, the ratio-basis toggle and per-
 * metric coverage.
 * Phase 2b: saved strategies -- save an upload (name + notes), pick one from
 * the dropdown and Load it (the stored file is re-parsed and re-joined), or
 * Delete it after a confirm.
 * Phase 3: filters (one date range, a dual slider per range metric bounded by
 * the loaded data, checkboxes per categorical metric), the ten summary stats
 * and the cumulative P/L + drawdown charts, all recomputed in the browser.
 * Phase 4: the ten metric sections -- avg and total P/L by bin, and P/L vs the
 * metric with an OLS line (categorical metrics: no scatter; year adds win
 * rate) -- recomputed on every filter change from the filtered rows.
 * Later: five more summary figures (Calmar, avg annual P/L, profit factor,
 * avg annual return %, avg P/L %), a capital-per-position input, and the
 * Deployment chart of concurrent positions per SPX session.
 * ==========================================================================*/

const OB_BLUE = '#3498db';   // positive (theme --accent)
const OB_PINK = '#e84393';   // negative

/* Trade columns live OUTSIDE the Alpine proxy. Thousands of values wrapped in
 * reactive getters is slow to build and slower to iterate, and nothing in the
 * template binds to an individual value. */
const OB_DATA = { columns: null, n: 0, file: null, idx: [], sessions: [], conc: null, autoBins: {}, rank: null,
                  logToken: 0,
                  // A sweep: `full` is every variant's trades; `columns`/`n`
                  // are the VIEW -- the full set at ALL, else one variant's
                  // rows sliced out, so with one variant selected every line
                  // of this file runs on exactly what loading that variant's
                  // file alone would give it. `files` are the uploaded Files
                  // (for saving); `vm` the per-variant figures in view.
                  full: null, files: [], vm: null };

/* ── Train / Test split (2026-10-25) ──────────────────────────────────────
 * Choose a filter threshold looking at the early period only, then see what
 * the same filter does to a later period that was never looked at. A trade
 * is TRAIN when its ENTRY date is on or before the cutoff, TEST after (a
 * missing entry date is test: it cannot be shown to be train). The default
 * cutoff is the entry date nearest OB_SPLIT_FRACTION of the calendar span
 * between the loaded log's first and last entry -- computed ONCE per load,
 * from every trade of it, and never again: a cutoff that moved with the
 * date filter or the variant would change the train period under the work
 * being done in it. */
const OB_SPLIT_FRACTION = 0.7;

function obDefaultCutoff(dates) {
  const seen = new Set();
  let lo = null, hi = null;
  for (const d of dates || []) {
    if (!d || seen.has(d)) continue;
    seen.add(d);
    if (lo === null || d < lo) lo = d;
    if (hi === null || d > hi) hi = d;
  }
  if (lo === null) return '';
  const target = obDay(lo) + OB_SPLIT_FRACTION * (obDay(hi) - obDay(lo));
  let best = null, gap = Infinity;
  for (const d of seen) {
    const g = Math.abs(obDay(d) - target);
    if (g < gap || (g === gap && d < best)) { best = d; gap = g; }   // a tie goes to the earlier date
  }
  return best;
}

/* The rows of idx in one period: 'train' (entry <= cutoff) or 'test'. One
 * pass; train and test of the same idx always sum to it. */
function obInPeriod(cols, idx, cutoff, period) {
  const d = cols.date_opened || [], out = [];
  if (period === 'train') { for (const i of idx) if (d[i] && d[i] <= cutoff) out.push(i); }
  else { for (const i of idx) if (!(d[i] && d[i] <= cutoff)) out.push(i); }
  return out;
}

/* A scatter draws at most this many points. A 240,000-trade sweep drew all of
 * them in every section on every filter change: 16 s of Chart.js per
 * recompute, against 3 ms to filter. Every single log seen so far is below
 * the cap and draws every point.
 *
 * Above it the sample ALWAYS holds the OB_SCATTER_TAIL highest and lowest
 * P/L -- outlier hunting is half of why the scatter is looked at, and a 2%
 * stride would miss nearly every extreme trade -- plus every k-th of the
 * rest, in trade order, up to the cap. The fitted line always uses every
 * point, and the section title says what was drawn. */
const OB_SCATTER_MAX = 5000;
const OB_SCATTER_TAIL = 200;

/* Indices into ys to draw: all of them under the cap; else the tails plus a
 * stride. Returns { pick, stride } (stride 1 = everything). Ties at a tail's
 * edge are taken in trade order until the tail is full. */
/* The k-th smallest of a (0-based), rearranging a: quickselect, linear on
 * average. A full sort for two order statistics was 40 ms a scatter. */
function obKth(a, k) {
  let lo = 0, hi = a.length - 1;
  while (hi > lo) {
    const pivot = a[(lo + hi) >> 1];
    let i = lo, j = hi;
    while (i <= j) {
      while (a[i] < pivot) i++;
      while (a[j] > pivot) j--;
      if (i <= j) { const t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
    }
    if (k <= j) hi = j; else if (k >= i) lo = i; else return a[k];
  }
  return a[k];
}

function obScatterPick(ys) {
  const n = ys.length;
  if (n <= OB_SCATTER_MAX) return { pick: null, stride: 1 };
  const work = Float64Array.from(ys);
  const loEdge = obKth(work, OB_SCATTER_TAIL - 1), hiEdge = obKth(work, n - OB_SCATTER_TAIL);
  let below = 0, above = 0;
  for (let i = 0; i < n; i++) { if (ys[i] < loEdge) below++; else if (ys[i] > hiEdge) above++; }
  let loEq = OB_SCATTER_TAIL - below;          // ties allowed at the low edge
  let hiEq = OB_SCATTER_TAIL - above;          // ties allowed at the high edge
  const tail = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const y = ys[i];
    if (y < loEdge || (y === loEdge && loEq-- > 0)) tail[i] = 1;
    else if (y > hiEdge || (y === hiEdge && hiEq-- > 0)) tail[i] = 1;
  }
  let tails = 0;
  for (let i = 0; i < n; i++) tails += tail[i];
  const stride = Math.ceil((n - tails) / Math.max(1, OB_SCATTER_MAX - tails));
  const pick = [];
  let k = 0;
  for (let i = 0; i < n; i++) {
    if (tail[i]) pick.push(i);
    else if (k++ % stride === 0) pick.push(i);
  }
  return { pick, stride };
}
/* Chart.js instances, also outside the proxy (Alpine would wrap their internals). */
const OB_CHARTS = { cum: null, dd: null, deploy: null, rank: null, rankAxis: null, sec: {} };
const OB_DEFAULT_CAPITAL = 10000;

/* ── pure helpers (exercised in node by scripts/check_oo_backtest.py) ─────── */

/* Which bin a value falls in, matching pd.cut over the registry's spec.
 * `edges` are the INNER edges; the outer two are -inf/+inf.
 *   closed "left"   bins are [e(i-1), e(i))  -> index = #edges <= v
 *   closed "right"  bins are (e(i-1), e(i)]  -> index = #edges <  v
 * The side is an explicit registry field; anything else is a registry bug and
 * throws rather than silently binning one way.
 * Null / NaN -> -1 (no bin), as pd.cut gives NaN. */
function obBinIndex(v, bins) {
  if (v === null || v === undefined || Number.isNaN(v)) return -1;
  if (bins.closed !== 'left' && bins.closed !== 'right') {
    throw new Error(`bin spec has no closed side: ${JSON.stringify(bins.closed)}`);
  }
  const e = bins.edges;
  let lo = 0, hi = e.length;
  if (bins.closed === 'right') {
    while (lo < hi) { const m = (lo + hi) >> 1; if (e[m] < v) lo = m + 1; else hi = m; }
  } else {
    while (lo < hi) { const m = (lo + hi) >> 1; if (e[m] <= v) lo = m + 1; else hi = m; }
  }
  return lo;
}












/* Where the BH boundary line goes in a sorted bar list: after the LAST bar
 * that survives. Benjamini-Hochberg is not a pure |r| threshold -- the
 * adjusted p also depends on each metric's n -- so survivors need not be an
 * unbroken run from the left. The line goes after the last one, and the bars
 * that sit on the wrong side of it are counted, so the line never quietly
 * misstates which bars survive.
 *   index         bars[0 .. index-1] are left of the line; null when none survive
 *   failLeft      non-survivors left of the line
 *   survivors     survivors in the list */
function obBhBoundary(bars) {
  let last = -1, survivors = 0;
  bars.forEach((b, i) => { if (b.survives) { last = i; survivors++; } });
  if (last < 0) return { index: null, failLeft: 0, survivors: 0 };
  return { index: last + 1, failLeft: last + 1 - survivors, survivors };
}

/* A row filter's range state from the row's own values (display units):
 * bounds snapped outward to a slider step one tenth of the bin step. */
function obRowFilterState(values, binStep, prevScope) {
  const ext = obExtent(values);
  if (!ext) return null;
  const step = obClean(binStep ? binStep / 10 : Math.max((ext.max - ext.min) / 100, 1e-6));
  const min = obSnap(ext.min, step, 'floor'), max = obSnap(ext.max, step, 'ceil');
  return { min, max, lo: min, hi: max, step, n: ext.n, scope: prevScope || 'row' };
}

/* ── surface metrics ranking (P6b) ─────────────────────────────────────── */

/* Family colours and form labels come from the server with the catalog
 * (surface.FAMILY_GROUPS / FORM_LABELS): the page names no metric family. */
const OB_BH_Q = 0.05;       // BH false-discovery level; the dashed line follows the last bar that clears it

function obSurfGroupOf(family, groups, other) {
  return (groups || []).find(g => g.families.includes(family)) || other || { label: 'Other', color: '#8a8a8a' };
}

/* The bars to draw, in order. rows: /surface/rank rows. opts:
 *   method       'spearman' | 'pearson' -- the value drawn, sorted on and
 *                whose BH p decides the outline
 *   form         'all' or one catalog form
 *   hidden       Set of hidden families
 *   groups/other the catalog's family_groups / other_group, for bar colour
 * Sorted by |value| descending, ties by column name. A metric with no value
 * for the method (too few trades, or constant) is not a bar; it is counted.
 * alpha is obBarAlpha against the largest n IN VIEW. */
function obRankView(rows, opts) {
  const m = opts.method;
  // Filter gain is a score, not a correlation: never negative, and 0 means no
  // edge cut helps -- those are counted (zeroInView), not drawn.
  const fg = m === 'filter_gain';
  const inView = rows.filter(r => (opts.form === 'all' || r.form === opts.form) && !opts.hidden.has(r.family));
  const bars = inView.filter(r => r[m] !== null && r[m] !== undefined && (!fg || r[m] > 0));
  const zeroInView = fg ? inView.filter(r => r[m] === 0).length : 0;
  bars.sort((a, b) => Math.abs(b[m]) - Math.abs(a[m]) || (a.column < b.column ? -1 : a.column > b.column ? 1 : 0));
  const maxN = bars.reduce((x, r) => Math.max(x, r.n), 0);
  return {
    bars: bars.map(r => ({ ...r, value: r[m], pBh: r[`${m}_p_bh`],
                           survives: r[`${m}_p_bh`] !== null && r[`${m}_p_bh`] < OB_BH_Q,
                           alpha: obBarAlpha(r.n, maxN), group: obSurfGroupOf(r.family, opts.groups, opts.other) })),
    inView: inView.length,
    undefinedInView: inView.length - bars.length - zeroInView,
    zeroInView,
    survivorsInView: bars.filter(r => r[`${m}_p_bh`] !== null && r[`${m}_p_bh`] < OB_BH_Q).length,
    survivorsAll: rows.filter(r => r[`${m}_p_bh`] !== null && r[`${m}_p_bh`] < OB_BH_Q).length,
    computedAll: rows.filter(r => r[m] !== null && r[m] !== undefined).length,
  };
}

/* The filter-gain hover line for a rank row, as the user reads it:
 * "+$75/trade · right 30.0% · removed 300 @ $25.00 · kept 700 @ $275.00",
 * then the cut as a rule in the metric's display units (u: {scale,
 * decimals, suffix}). [] when the row has no filter-gain fields. */
function obFgLines(b, u) {
  if (!b || b.filter_gain === undefined) return [];
  if (b.filter_gain === null) return ['Filter gain —  (too few trades with a value)'];
  if (!b.fg_side) return ['Filter gain $0 — no edge cut raises the average'];
  const show = x => (u ? (x * (u.scale || 1)).toFixed(u.decimals ?? 4) + (u.suffix ? ' ' + u.suffix : '') : String(x));
  const rule = b.fg_side === 'left' ? `skip if < ${show(b.fg_lo)}`
    : b.fg_side === 'right' ? `skip if ≥ ${show(b.fg_hi)}`
    : `skip if < ${show(b.fg_lo)} or ≥ ${show(b.fg_hi)}`;
  return [`Filter gain +${obMoney(b.filter_gain, 2)}/trade · ${b.fg_side} ${b.fg_removed_pct.toFixed(1)}% · ` +
          `removed ${b.fg_n_removed.toLocaleString()} @ ${obMoney(b.fg_removed_mean, 2)} · ` +
          `kept ${b.fg_n_kept.toLocaleString()} @ ${obMoney(b.fg_kept_mean, 2)}`, `  ${rule}`];
}

/* What "common coverage only" would cost, over the given trades. minDates:
 * the coverage start of every metric in view. commonStart is the LATEST of
 * them (every metric in view has data from there), earliestStart the earliest.
 * dropped counts trades entered in [earliestStart, commonStart): trades some
 * metric in view currently uses and that common coverage would remove. Trades
 * before earliestStart have no metric value either way and are not a cost. */
function obCommonCoverage(dates, idx, minDates) {
  const starts = minDates.filter(Boolean).sort();
  const out = { commonStart: null, earliestStart: null, dropped: 0, beforeEarliest: 0, kept: 0 };
  if (!starts.length) return out;
  out.earliestStart = starts[0];
  out.commonStart = starts[starts.length - 1];
  for (const i of idx) {
    const d = dates[i];
    if (!d) continue;
    if (d < out.earliestStart) out.beforeEarliest++;
    else if (d < out.commonStart) out.dropped++;
    else out.kept++;
  }
  return out;
}

/* The /surface/rank body for the trades in idx, optionally only those
 * entered on/after `from`: each DISTINCT entry bar once, and per trade its
 * bar's index and its P/L -- { bars, bar_of, pnl } (obEntryBars). The P/L
 * stays per trade; only the bar lookup is shared. */
function obRankBody(cols, idx, from) {
  const sel = from ? idx.filter(i => cols.date_opened[i] && cols.date_opened[i] >= from) : idx;
  const eb = obEntryBars(cols, sel);
  return { bars: eb.bars, bar_of: eb.barOf, pnl: sel.map(i => cols.pnl[i]) };
}

/* Wrap a long catalog description for a canvas tooltip. */
function obWrap(text, width) {
  const words = String(text || '').split(/\s+/).filter(Boolean);
  const lines = [];
  let line = '';
  for (const w of words) {
    if (line && (line + ' ' + w).length > width) { lines.push(line); line = w; } else line = line ? line + ' ' + w : w;
  }
  if (line) lines.push(line);
  return lines;
}

function obP(p) {
  if (p === null || p === undefined) return '—';
  return p < 0.001 ? p.toExponential(1) : p.toFixed(3);
}

/* P/L by bin for one metric section, as calculations.py calculate_bin_stats
 * over pd.cut: per bin count, total, mean and win rate (pnl > 0), bins in
 * label order. Empty bins: a range metric keeps them (see below), a
 * categorical one has none to keep. Trades with no value in `column` are in
 * no bin.
 *   range metric       bins from m.bins via obBinIndex
 *   categorical metric one bin per value: m.categories order first, then any
 *                      value the log has that the list lacks, labelled by the
 *                      value itself -- a Saturday trade is shown, not dropped.
 * Returns { valued, rows:[{label, count, total, avg, win}], xs, ys, rowsIdx }
 * where xs/ys/rowsIdx are the (value, pnl, row) triples the scatter plots. */
function obSectionData(cols, idx, m, column) {
  const vals = cols[column] || [], pnl = cols.pnl;
  // `extra` 0 sorts by bin/category index; 1 is a value outside a fixed
  // category list (or any value of a data-derived one), sorted by value.
  // Two stores rather than one Map keyed `extra + ':' + key`: building that
  // string for every trade in every section was 2 s of a 240,000-trade
  // sweep's recompute. `loose` is keyed String(v), which is what the
  // string key merged on.
  const fixed = [];          // bin / category index -> {extra: 0, key, label, count, total, wins}
  const loose = new Map();   // String(value) -> {extra: 1, ...}
  const xs = [], ys = [], rowsIdx = [];
  const cats = m.categories ? new Map(m.categories.map((c, i) => [c.value, { i, label: c.label }])) : null;
  const range = m.type === 'range';
  for (const i of idx) {
    const v = vals[i];
    if (obNull(v)) continue;
    let b;
    if (range) {
      const key = obBinIndex(v, m.bins);
      b = fixed[key] || (fixed[key] = { extra: 0, key, label: m.bins.labels[key], count: 0, total: 0, wins: 0 });
    } else if (cats && cats.has(v)) {
      const c = cats.get(v);
      b = fixed[c.i] || (fixed[c.i] = { extra: 0, key: c.i, label: c.label, count: 0, total: 0, wins: 0 });
    } else {
      const s = String(v);
      b = loose.get(s);
      if (!b) loose.set(s, b = { extra: 1, key: v, label: s, count: 0, total: 0, wins: 0 });
    }
    b.count++; b.total += pnl[i]; if (pnl[i] > 0) b.wins++;
    xs.push(v); ys.push(pnl[i]); rowsIdx.push(i);
  }
  // A range metric keeps EVERY bin, empty ones included, so the x axis stays
  // to scale: dropping them put ">40" beside "18-20". Deliberately unlike
  // calculate_bin_stats (observed=True). An empty bin is count 0 with null
  // avg/total/win, which Chart.js draws as nothing.
  if (range) {
    m.bins.labels.forEach((label, key) => {
      if (!fixed[key]) fixed[key] = { extra: 0, key, label, count: 0, total: 0, wins: 0 };
    });
  }
  const rows = [...fixed.filter(Boolean), ...loose.values()].sort((a, b) =>
    a.extra - b.extra || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0)
  ).map(b => (b.count
    ? { label: b.label, count: b.count, total: b.total, avg: b.total / b.count, win: b.wins / b.count * 100 }
    : { label: b.label, count: 0, total: null, avg: null, win: null }));
  return { valued: xs.length, rows, xs, ys, rowsIdx };
}

/* ── parameter sweeps: the mean per variant ─────────────────────────────
 *
 * A sweep at ALL pools every variant's trades. Figures that do not depend on
 * how many variants there are (avg P/L, win %, profit factor, avg/max win and
 * loss, avg days, avg P/L %) are computed over the pooled trades. Figures that
 * GROW with the count -- total P/L, Max DD, Calmar, avg annual P/L, ann ret %,
 * peak deployed -- are the MEAN OF EACH VARIANT'S OWN FIGURE, and the equity,
 * drawdown and capital-deployed charts draw the mean-per-variant curve.
 * Pooled, 75 variants read as 75 strategies run at once: a total 75x one
 * variant's and a drawdown set by how many variants happened to be selected
 * (settled with the user, 2026-10-18; the parameter grid uses the same rule).
 *
 * k is the number of variants with at least one trade in view. A variant a
 * filter leaves empty is not "in view", and averaging its zero in would shrink
 * every figure by an amount set by the filter rather than by the strategy. */

/* Map variant id -> its rows within idx, in idx order. */
function obByVariant(cols, idx) {
  const v = cols.variant || [];
  const out = new Map();
  for (const i of idx) {
    const id = v[i];
    let g = out.get(id);
    if (!g) out.set(id, g = []);
    g.push(i);
  }
  return out;
}

/* Each variant's own figures that do not depend on capital: {id, rows, stats,
 * conc}. obExtraStats is applied per variant by the caller, with capital. */
function obVariantFigures(cols, idx, sessions) {
  const out = [];
  for (const [id, rows] of obByVariant(cols, idx)) {
    out.push({ id, rows, stats: obStats(cols, rows), conc: obConcurrency(cols, rows, sessions) });
  }
  return out;
}

/* THE SUMMARY'S RULE, in one place (2026-10-25): scale-free figures POOL the
 * trades; at ALL over several variants the scale-dependent ones are the MEAN
 * of each variant's own (a variant counts when it has a trade in idx). It was
 * written out twice, in recompute() and recomputeCapital(); the Summary and
 * the Train vs Test panel now both call these, so they cannot disagree.
 *
 * obSummaryStats -> { pooled, stats, vm }: `per` is one entry per variant
 *   with a trade in idx ({ id, rows, stats[, conc] }, obVariantFigures'
 *   shape), or [] for a single log / one variant; vm is per when it holds
 *   several variants, else null.
 * obSummaryExtra -> obExtraStats' figures by the same rule. A variant's own
 *   concurrency peak is used when it has one (the Summary); the panel passes
 *   variants without it, and asks for nothing that needs capital. */
function obSummaryStats(cols, idx, per) {
  const pooled = obStats(cols, idx);
  const vm = per.length > 1 ? per : null;
  const stats = vm
    ? { ...pooled, total_pnl: obMeanOf(per.map(f => f.stats.total_pnl)),
        max_drawdown: obMeanOf(per.map(f => f.stats.max_drawdown)) }
    : pooled;
  return { pooled, stats, vm };
}

function obSummaryExtra(cols, idx, pooled, vm, capital, peak) {
  let extra = obExtraStats(cols, idx, pooled, capital, peak);
  if (vm) {
    // Profit factor and Avg P/L % pool; the annual figures are each
    // variant's own over its own span and peak, averaged.
    const per = vm.map(f => obExtraStats(cols, f.rows, f.stats, capital, f.conc ? f.conc.peak : 0));
    extra = { ...extra, years: null,
              avg_annual_pnl: obMeanOf(per.map(e => e.avg_annual_pnl)),
              calmar: obMeanOf(per.map(e => e.calmar)),
              avg_annual_return_pct: obMeanOf(per.map(e => e.avg_annual_return_pct)) };
  }
  return extra;
}

/* The ONE new mark on the performance charts (P3): a faint dashed vertical
 * line at the cutoff, labelled "entry cutoff YYYY-MM-DD" -- trades are
 * assigned by ENTRY date but plotted by CLOSE date, so train trades keep
 * closing past the line and the curve does not break there; the label says
 * why. Drawn in Full view only (OB_DATA.cutoffLine is null otherwise), on
 * both charts. It records what it drew on the chart ($cutoffDrawn) so the
 * gate can check it without reading pixels. */
const OB_CUTOFF_STYLE = { color: '#8a8a8a', width: 1, dash: [4, 4] };
const OB_CUTOFF_LINE = {
  id: 'obCutoffLine',
  afterDatasetsDraw(chart) {
    const c = OB_DATA.cutoffLine, x = chart.scales.x;
    chart.$cutoffDrawn = null;
    if (!c || !x) return;
    const v = obDay(c.date);
    if (v < x.min || v > x.max) { chart.$cutoffDrawn = { outside: true, date: c.date }; return; }
    const px = x.getPixelForValue(v), area = chart.chartArea, ctx = chart.ctx;
    const label = `entry cutoff ${c.date}`;
    ctx.save();
    ctx.strokeStyle = OB_CUTOFF_STYLE.color;
    ctx.lineWidth = OB_CUTOFF_STYLE.width;
    ctx.setLineDash(OB_CUTOFF_STYLE.dash);
    ctx.beginPath();
    ctx.moveTo(Math.round(px) + 0.5, area.top);
    ctx.lineTo(Math.round(px) + 0.5, area.bottom);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = OB_CUTOFF_STYLE.color;
    ctx.font = '10px sans-serif';
    const w = ctx.measureText(label).width;
    const right = px + 4 + w <= area.right;          // beside the line, inside the plot
    ctx.textAlign = right ? 'left' : 'right';
    ctx.textBaseline = 'top';
    ctx.fillText(label, right ? px + 4 : px - 4, area.top + 2);
    ctx.restore();
    chart.$cutoffDrawn = { date: c.date, px, label, ...OB_CUTOFF_STYLE };
  },
};

/* One row of the Train vs Test panel: the Summary's figures for the trades
 * in idx, by the Summary's rule (obSummaryStats / obSummaryExtra), or null
 * when there are none. `perVariant` at ALL over a sweep. No concurrency: the
 * panel shows nothing that needs it. k = variants with a trade here. */
function obPanelRow(cols, idx, perVariant, given) {
  if (!idx.length) return null;
  const per = perVariant ? (given || obPerVariantStats(cols, idx)) : [];
  const { pooled, stats, vm } = obSummaryStats(cols, idx, per);
  const extra = obSummaryExtra(cols, idx, pooled, vm, null, 0);
  const d = cols.date_opened;
  let lo = null, hi = null;
  for (const i of idx) { if (d[i] && (lo === null || d[i] < lo)) lo = d[i]; if (d[i] && (hi === null || d[i] > hi)) hi = d[i]; }
  return { n: stats.num_trades, win: stats.win_pct, avg: stats.avg_pnl, total: stats.total_pnl,
           dd: stats.max_drawdown, calmar: extra.calmar, pf: extra.profit_factor, k: per.length || 1, from: lo, to: hi };
}

/* Each variant's own rows and stats among idx: obVariantFigures without the
 * concurrency, for the split's panel rows and its two parameter grids. */
function obPerVariantStats(cols, idx) {
  return [...obByVariant(cols, idx)].map(([id, rows]) => ({ id, rows, stats: obStats(cols, rows) }));
}

/* Filtered minus unfiltered, per column, as the brief defines it. Anything
 * with nothing to divide by, or a side without the figure, is null ("—"). */
function obLift(u, f) {
  if (!u) return null;
  if (!f) return { kept: 0, win: null, avg: null, avgPct: null, dd: null, calmar: null, pf: null };
  const diff = (a, b) => (a === null || b === null || !Number.isFinite(a) || !Number.isFinite(b) ? null : a - b);
  return {
    kept: f.n / u.n * 100,
    win: f.win - u.win,
    avg: f.avg - u.avg,
    avgPct: u.avg ? (f.avg - u.avg) / Math.abs(u.avg) * 100 : null,
    // A SMALLER drawdown is a positive lift.
    dd: u.dd ? (Math.abs(u.dd) - Math.abs(f.dd)) / Math.abs(u.dd) * 100 : null,
    calmar: diff(f.calmar, u.calmar),
    pf: diff(f.pf, u.pf),
  };
}

/* Mean of the non-null values; null when there are none. */
function obMeanOf(values) {
  let s = 0, n = 0;
  for (const v of values) if (v !== null && v !== undefined && Number.isFinite(v)) { s += v; n++; }
  return n ? s / n : null;
}

/* The mean-per-variant equity and drawdown, one point per close date of the
 * pooled trades.
 *   cumulative  the mean of the variants' cumulative P/L = pooled / k
 *   drawdown    the mean of the variants' OWN drawdowns on that date (each
 *               variant's drawdown carried forward between its closes, 0
 *               before its first) -- not the drawdown of the mean curve,
 *               which would be the basket's shallower dip in disguise.
 * Its deepest point is shallower than the summary's Max DD (the mean of each
 * variant's deepest point) whenever variants bottom on different days; the
 * chart says so. Returns obEquity's shape plus `k`. */
function obMeanEquity(cols, idx, figures) {
  const k = figures.length;
  const pooled = obEquity(cols, idx);
  if (!k) return { points: [], maxDD: null, k };
  const dates = pooled.points.map(p => p.date);
  const ddSum = new Array(dates.length).fill(0);
  for (const f of figures) {
    const pts = obEquity(cols, f.rows).points;
    let j = 0, cur = 0;
    for (let t = 0; t < dates.length; t++) {
      while (j < pts.length && pts[j].date <= dates[t]) { cur = pts[j].drawdown; j++; }
      ddSum[t] += cur;
    }
  }
  const points = [];
  let maxDD = null;
  pooled.points.forEach((p, t) => {
    const pt = { date: p.date, pnl: p.pnl / k, cumulative: p.cumulative / k, peak: null, drawdown: ddSum[t] / k };
    points.push(pt);
    if (pt.drawdown < 0 && (maxDD === null || pt.drawdown < maxDD.drawdown)) maxDD = pt;
  });
  return { points, maxDD, k };
}

/* The parameter grid: one parameter across, one down (or none), a metric in
 * each cell. A cell is every variant sharing that pair of values -- across
 * every value of the parameters NOT on an axis. Its figures follow the page's
 * rule: avg P/L, win rate and trade count POOL the cell's trades; total P/L,
 * Max DD and Calmar are the MEAN OF EACH VARIANT'S OWN figure (a cell
 * holding more variants must not read bigger for that).
 *   variants  sweep.variants ([{id, params}])
 *   figures   Map id -> {stats, calmar} for the variants with a trade in view
 *   x, y      parameter names (y '' for one row)
 * Returns {xs, ys, cells[row][col]} with per cell {variants, inView, n, wins,
 * days, avg, win, total, maxdd, calmar} (n 0 and the figures null when empty).
 * `days` is the DISTINCT entry dates of the cell's trades (the union of its
 * variants' `dayBits`, obDayBits): variants of one sweep usually trade the
 * same days, so n -- the pooled trades -- counts a day once per variant and
 * is not independent evidence; null when the figures carry no dayBits. */
function obParamGrid(variants, values, figures, x, y) {
  const xs = values[x] || [], ys = y ? (values[y] || []) : [null];
  const cells = ys.map(yv => xs.map(xv => {
    const vs = variants.filter(v => v.params[x] === xv && (!y || v.params[y] === yv));
    const fs = vs.map(v => figures.get(v.id)).filter(Boolean);
    let n = 0, wins = 0, sum = 0, bits = null;
    for (const f of fs) {
      n += f.stats.num_trades;
      wins += Math.round(f.stats.win_pct * f.stats.num_trades / 100);
      sum += f.stats.total_pnl;
      if (f.dayBits) {
        if (!bits) bits = new Uint32Array(f.dayBits.length);
        for (let w = 0; w < bits.length; w++) bits[w] |= f.dayBits[w];
      }
    }
    return { variants: vs.length, inView: fs.length, n, wins,
             days: bits ? obPopcount(bits) : (fs.length ? null : 0),
             avg: n ? sum / n : null, win: n ? wins / n * 100 : null,
             total: fs.length ? obMeanOf(fs.map(f => f.stats.total_pnl)) : null,
             maxdd: fs.length ? obMeanOf(fs.map(f => f.stats.max_drawdown)) : null,
             calmar: fs.length ? obMeanOf(fs.map(f => f.calmar)) : null };
  }));
  return { xs, ys, cells };
}

/* Distinct entry dates as small integers, once per column set, so a grid
 * cell's distinct days are an OR of per-variant bitsets (~70 words at 2,217
 * dates) rather than a Set over every pooled trade. */
function obDayIndex(cols) {
  const d = cols.date_opened || [], map = new Map(), id = new Int32Array(d.length);
  for (let i = 0; i < d.length; i++) {
    const v = d[i];
    if (!v) { id[i] = -1; continue; }
    let k = map.get(v);
    if (k === undefined) map.set(v, k = map.size);
    id[i] = k;
  }
  return { id, words: Math.max(1, Math.ceil(map.size / 32)) };
}
function obDayBits(ix, rows) {
  const b = new Uint32Array(ix.words);
  for (const i of rows) { const k = ix.id[i]; if (k >= 0) b[k >>> 5] |= 1 << (k & 31); }
  return b;
}
function obPopcount(b) {
  let n = 0;
  for (let w of b) { w = w - ((w >>> 1) & 0x55555555); w = (w & 0x33333333) + ((w >>> 2) & 0x33333333); n += (((w + (w >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24; }
  return n;
}

/* Every unordered pair of sweep parameters, in the sweep's own parameter
 * order: (p0,p1), (p0,p2), ... (p1,p2), ... -- N-choose-2 grids, the first of
 * each pair across, the second down. Depends on nothing but the parameter
 * list, so the layout never reshuffles as filters or the view change. */
function obParamPairs(params) {
  const out = [];
  for (let i = 0; i < params.length; i++) for (let j = i + 1; j < params.length; j++) out.push([params[i], params[j]]);
  return out;
}

/* Grid shading is MAGNITUDE: |value| against the largest |value| in the grid,
 * from the bars' floor up (a balanced sweep gives every cell the same trade
 * count, so opacity by n -- the first spec -- showed nothing). A cell holding
 * fewer than OB_GRID_THIN x the median cell's TRADES PER VARIANT (pooled
 * trades / variants with trades) is THIN, marked by a dashed outline: under
 * a filter that thins some combinations much harder than others, that is
 * what makes it visible without hovering. Per variant, not pooled (changed
 * 2026-12-05, the user's call): pooled, a cell backed by fewer variants --
 * a combination built fewer times, e.g. a net delta reached by one (long,
 * short) pair where its neighbours have two or three -- read as thin, which
 * describes the sweep's design and nothing about the filters. */
const OB_GRID_THIN = 0.5;
function obGridAlpha(v, maxAbs) {
  return maxAbs > 0 ? OB_ALPHA_FLOOR + (1 - OB_ALPHA_FLOOR) * Math.abs(v) / maxAbs : OB_ALPHA_FLOOR;
}
/* A per-variant trade count: whole when it is, else one decimal; never abbreviated. */
function obGridNum(v) {
  return v === null || v === undefined ? '—' : v.toLocaleString(undefined, { maximumFractionDigits: 1 });
}
function obMedian(values) {
  const v = values.slice().sort((a, b) => a - b);
  if (!v.length) return null;
  const h = v.length >> 1;
  return v.length % 2 ? v[h] : (v[h - 1] + v[h]) / 2;
}

const OB_GRID_METRICS = [
  { key: 'avg', label: 'Avg P/L', fmt: v => obMoney(v, 2), signed: true },
  { key: 'total', label: 'Total P/L (mean per variant)', fmt: v => obMoney(v), signed: true },
  { key: 'win', label: 'Win rate', fmt: v => v.toFixed(1) + '%', signed: false },
  { key: 'maxdd', label: 'Max DD (mean per variant)', fmt: v => obMoney(v), signed: true },
  { key: 'calmar', label: 'Calmar (mean per variant)', fmt: v => v.toFixed(2), signed: true },
  { key: 'n', label: 'Trade count', fmt: v => v.toLocaleString(), signed: false },
];

/* The facet overlay (2026-12-06). The threshold slider's step per grid metric: the last digit its cells show. */
const OB_FACET_STEP = { avg: 0.01, total: 1, win: 0.1, maxdd: 1, calmar: 0.01, n: 1 };
/* A cell's value AS DISPLAYED -- what the threshold compares, so a cell
 * reading 3.00 (really 2.996) is never dimmed at 3. */
function obFacetNum(metric, v) {
  return metric.key === 'n' ? v : Number(metric.fmt(v).replace(/[$,%]/g, ''));
}

/* Bar opacity from a bin's trade count relative to the largest bin in that
 * chart: floor + (1 - floor) * (count / max) ^ gamma. Relative only -- a chart
 * whose bins are all small still spreads across the full range. Tuning knobs:
 * gamma 1 is linear; above 1 pushes thin bins dimmer, below 1 lifts them (0.5
 * was the square root, which left n=1 of 531 clearly visible). */
const OB_ALPHA_FLOOR = 0.12;
const OB_ALPHA_GAMMA = 1.0;
function obBarAlpha(count, maxCount) {
  if (!count || !maxCount) return 0;
  return OB_ALPHA_FLOOR + (1 - OB_ALPHA_FLOOR) * Math.pow(count / maxCount, OB_ALPHA_GAMMA);
}

/* Percentile by linear interpolation between order statistics -- numpy's
 * default, so the gate can compare against np.percentile. `sorted` ascending. */
function obPercentile(sorted, p) {
  if (!sorted.length) return null;
  const h = (sorted.length - 1) * p / 100, lo = Math.floor(h), hi = Math.min(lo + 1, sorted.length - 1);
  return sorted[lo] + (h - lo) * (sorted[hi] - sorted[lo]);
}

/* Candidate "nice" steps for a span: 1, 2, 2.5, 5 x 10^k for the decade of
 * span/target and the one either side, ascending. A zero span (every value in
 * p1..p99 equal) takes its decade from the value itself. */
function obNiceSteps(pLo, pHi, target, integer) {
  const span = pHi - pLo > 0 ? pHi - pLo : (Math.abs(pHi) || 1);
  const e = Math.floor(Math.log10(span / target));
  const out = [];
  if (integer) {
    // INTEGER data (units 'int'): whole-number steps only, 1/2/5 x 10^k with
    // k >= 0. A 2.5 or 0.5 step puts two integers in some bins and three (or
    // none) in others, which staggers the counts -- a run of bars that looks
    // like a pattern and is only the step.
    for (let k = Math.max(e - 1, 0); k <= Math.max(e + 1, 0); k++) for (const m of [1, 2, 5]) out.push(m * Math.pow(10, k));
    return out;
  }
  for (let k = e - 1; k <= e + 1; k++) for (const m of [1, 2, 2.5, 5]) out.push(obClean(m * Math.pow(10, k)));
  return out;
}

/* Round to 12 significant digits: 24 * 0.005 is 0.12000000000000001. */
function obClean(x) { return Number(x.toPrecision(12)); }

function obDecimals(x) {
  const s = String(obClean(x));
  if (s.includes('e-')) return Number(s.split('e-')[1]) + ((s.split('e-')[0].split('.')[1] || '').length);
  return (s.split('.')[1] || '').length;
}

/* Data-driven bins for a registry metric with binning 'auto'. The inner edges
 * run lo, lo+step, ..., hi where lo/hi are the pLo/pHi percentiles snapped
 * OUT to the step; each candidate step gives (hi - lo) / step bins and the one
 * nearest targetBins wins (a tie goes to the smaller step). Values below lo
 * and at/above hi land in the two end buckets, "<lo" and "≥hi" (left-closed,
 * so a value exactly at hi is in the top bucket -- hence ≥, not >).
 * auto.steps is a list, or "nice" (obNiceSteps). Edges are cleaned to 12
 * significant digits; labels use at least as many decimals as the step.
 * Returns a bins object obBinIndex/obSectionData take, plus `step`, or null
 * when the column has no values. */
function obAutoBins(values, auto, fmt) {
  const v = (values || []).filter(x => !obNull(x)).sort((a, b) => a - b);
  if (!v.length) return null;
  const pLo = obPercentile(v, auto.pLo), pHi = obPercentile(v, auto.pHi);
  let best = null;
  const steps = auto.steps === 'nice' ? obNiceSteps(pLo, pHi, auto.targetBins, !!auto.integer) : auto.steps;
  for (const step of steps) {
    const lo = obClean(Math.floor(pLo / step) * step);
    let hi = obClean(Math.ceil(pHi / step) * step);
    if (hi <= lo) hi = obClean(lo + step);
    const n = Math.round((hi - lo) / step);
    if (!best || Math.abs(n - auto.targetBins) < Math.abs(best.n - auto.targetBins)) best = { step, lo, hi, n };
  }
  const labelFmt = fmt && typeof fmt === 'object'
    ? { ...fmt, decimals: Math.max(fmt.decimals ?? 0, obDecimals(best.step)) } : fmt;
  const f = x => (fmt === 'usd' ? obMoney(x) : obFmt(x, labelFmt));
  const edges = [];
  for (let k = 0; k <= best.n; k++) edges.push(obClean(best.lo + k * best.step));
  const labels = [`<${f(best.lo)}`];
  for (let k = 0; k < best.n; k++) labels.push(`${f(edges[k])} to ${f(edges[k + 1])}`);
  labels.push(`≥${f(best.hi)}`);
  return { edges, labels, closed: 'left', labelEdge: 'both', step: best.step, auto: true };
}

/* '#3498db', 0.5 -> 'rgba(52,152,219,0.5)' */
function obRgba(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${+a.toFixed(3)})`;
}

/* Ordinary least squares of y on x, as scipy.stats.linregress (the fit
 * calculate_correlation reports). Null below 3 points, as that function
 * returns, or when every x is identical (no line exists). r is null when every
 * y is identical (Pearson r is undefined there). */
function obOLS(xs, ys) {
  const n = xs.length;
  if (n < 3) return null;
  let mx = 0, my = 0;
  for (let i = 0; i < n; i++) { mx += xs[i]; my += ys[i]; }
  mx /= n; my /= n;
  let sxx = 0, syy = 0, sxy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx, dy = ys[i] - my;
    sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
  }
  if (sxx === 0) return null;
  const slope = sxy / sxx;
  const r = syy === 0 ? null : Math.max(-1, Math.min(1, sxy / Math.sqrt(sxx * syy)));
  return { n, slope, intercept: my - slope * mx, r, r2: r === null ? null : r * r };
}



/* "SPX Iron Condor 45DTE (1,284 trades, 2021-01-04 – 2026-03-13)" */
function obSavedLabel(s) {
  if (!s) return '';
  const n = Number(s.trade_count || 0).toLocaleString('en-US');
  const sweep = s.variants ? `, sweep of ${Number(s.variants).toLocaleString('en-US')} variants` : '';
  return `${s.name} (${n} trade${s.trade_count === 1 ? '' : 's'}${sweep}, ${s.date_min || '—'} – ${s.date_max || '—'})`;
}

/* Snap a data extent outward to the slider's step, so the untouched slider
 * spans every value (a floor/ceil at 0.1 on 0.37 must not cut off 0.37). */
function obStepDecimals(step) { return (String(step).split('.')[1] || '').length; }
function obSnap(v, step, how) {
  const dec = obStepDecimals(step);
  return +((Math[how](v / step + (how === 'floor' ? 1e-9 : -1e-9))) * step).toFixed(dec);
}

function obFmt(v, fmt) {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  // An added surface row carries {decimals, suffix} from the catalog's units;
  // the number alone is formatted here (axes), the suffix is used in text.
  if (fmt && typeof fmt === 'object') return v.toFixed(fmt.decimals ?? 4);
  switch (fmt) {
    case 'usd':   return (v < 0 ? '-$' : '$') + Math.abs(v).toLocaleString(undefined, { maximumFractionDigits: 0 });
    case 'pct':   return v.toFixed(2) + '%';
    case 'ratio': return v.toFixed(3);
    case 'int':   return String(Math.round(v));
    case 'num':   return v.toFixed(2);
    default:      return String(v);
  }
}

/* The trade log's own columns, in export order. Market and surface values are
 * NOT here: an export carries one of those only when a filter judged it. A
 * column with no value anywhere in the log (CSV-only fields on a Mesosim log,
 * and the reverse) is left out by the caller. */
const OB_EXPORT_BASE = [
  'date_opened', 'time_opened', 'date_closed', 'time_closed', 'days_in_trade', 'strategy', 'position_id',
  'legs', 'contracts', 'premium', 'margin_req', 'pnl', 'pnl_pct', 'max_profit', 'max_loss',
  'highest_profit_pct', 'highest_loss_pct', 'exit_reason', 'spx_open_price', 'spx_close_price', 'missing_data_at_fill',
];

function obCsvCell(v) {
  if (v === null || v === undefined || (typeof v === 'number' && Number.isNaN(v))) return '';
  const s = String(v);
  return /[",\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}

/* fields: [{header, column, map?}] — one CSV column each, rows in idx order.
 * Values are written as held (full precision), never as the page formats them. */
/* A File as the page uploads it: gzipped where the browser can (the server
 * un-gzips any part that starts with the gzip magic), so a 75-file sweep
 * crosses the tunnel as ~4 MB instead of ~40. The name is kept. */
async function obGzipFile(file) {
  if (typeof CompressionStream !== 'function' || !file.stream) return file;
  const blob = await new Response(file.stream().pipeThrough(new CompressionStream('gzip'))).blob();
  return new File([blob], file.name, { type: 'application/octet-stream' });
}

function obTradeCsv(cols, idx, fields) {
  const lines = [fields.map(f => obCsvCell(f.header)).join(',')];
  for (const i of idx) {
    lines.push(fields.map(f => {
      const v = (cols[f.column] || [])[i];
      return obCsvCell(f.map && v !== null && v !== undefined ? f.map(v) : v);
    }).join(','));
  }
  return lines.join('\r\n') + '\r\n';
}

document.addEventListener('alpine:init', () => {
  Alpine.data('ooBacktest', () => ({
    registry: [],
    registryError: '',

    // loaded log (metadata only — values are in OB_DATA)
    loaded: false,
    meta: null,          // {n, filename, source, suggested_name, date_min, date_max, market_joined}
    presentColumns: [],  // columns in the payload with at least one non-null value

    uploading: false,
    uploadError: '',
    uploadCount: 0,      // files in the upload being parsed
    // Files behind the loaded log when it came from an upload. Reactive on
    // purpose: OB_DATA.files is outside the proxy, and a Save box keyed on it
    // stayed hidden after a single file replaced a sweep.
    fileCount: 0,
    dragOver: false,

    // A parameter sweep (payload.sweep): null for a single log. variantSel is
    // 'all' or one variant's id as a string; vk the number of variants with
    // trades in view (1 unless ALL pools several); viewN the trades in view.
    sweep: null,
    variantSel: 'all',
    // The parameter grid (P3): axes, metric, and the rendered cells; and the
    // per-parameter sections, registry-shaped, built once per sweep.
    gridMetric: 'avg',
    gridOff: {},          // parameter -> true when unticked "in grids" (display only)
    // EVERY pair of parameters at once (2026-10-27; it was one pivot with
    // Across / Down selectors): [{ key, x, y, train, test, note }], test
    // only in Full view. See computeGrid.
    grids: [],
    // The facet overlay: x / y / f the across, down and facet parameters; g
    // the second facet parameter ('' = off; on, f runs across the page and g
    // down it, `heads` naming both); th
    // the dragged threshold (null = the minimum, nothing dimmed). The rest is
    // computed from the grid's own per-variant figures. See computeFacets.
    facet: { open: false, down: false, x: '', y: '', f: '', g: '', th: null, gen: 0, lo: 0, hi: 0, step: 1, any: false, width: 4, heads: [], boxes: [] },
    paramRows: [],
    vk: 1,
    viewN: 0,
    filesOpen: false,

    // The train/test split. OFF, the page is exactly what it was before the
    // split existed (check_oo_offstate holds it to a recording). `view` is
    // 'train' (every computation on train trades; no test figure anywhere)
    // or 'full' (the full period, and the comparison). `cutoff` is set from
    // the log on load (obDefaultCutoff) and then only by the user; `auto`
    // keeps the default for the note and the reset.
    split: { on: false, view: 'train', cutoff: '', auto: '' },
    // {uTrain, uTest, fTrain, fTest}: the universe (date range + variant
    // selection) and the filtered trades, per period. Null while off.
    splitCounts: null,
    // The Train vs Test panel's rows, computed in FULL VIEW ONLY (null
    // otherwise): { cutoff, perVariant, train: {u, f}, test: {u, f} }.
    panel: null,

    market: null,
    marketLoading: false,
    marketError: '',
    marketDetail: false,
    coverageError: '',

    // Saved strategies. The dropdown lists them; Load re-parses the stored
    // file and re-joins market data (the same path as an upload).
    savedList: [],
    savedError: '',
    selectedSavedId: '',
    savedBusy: false,
    // Set when the loaded log came from an upload whose File the page still
    // holds -- only then can it be saved (the server re-parses the bytes).
    hasUploadFile: false,
    saveName: '',
    saveNotes: '',
    saveBusy: false,
    saveError: '',
    saveMsg: '',
    // Editing a LOADED saved strategy's notes (PUT .../notes). The draft is
    // separate from meta so Cancel leaves what was saved on screen.
    notesEditing: false,
    notesDraft: '',
    notesBusy: false,
    notesMsg: '',

    // Filters. `ranges` and `cats` are keyed by registry key and built from
    // the loaded data by initFilters(); nothing here is a static default.
    filters: { dateFrom: '', dateTo: '', ranges: {}, cats: {} },
    dateBounds: { min: '', max: '' },
    filteredCount: 0,
    stats: null,
    // Per metric-section summary {valued, bins, fit}, keyed by registry key;
    // the chart data itself stays outside the proxy.
    sections: {},
    _rafPending: false,

    // Which ratio basis the sections read: entry-time bars (default) or the
    // entry date's daily closes. Temporary -- one basis is deleted, and this
    // toggle with it, once both have been looked at on a real log.
    ratioBasis: 'entry',

    // Capital per position: a display input. It feeds Avg Annual Return %,
    // Avg P/L % and the Deployment chart's dollar axis, recomputed here with no
    // request -- except that on a SAVED strategy the committed value is
    // written back (PUT .../capital) so a reload keeps it.
    capitalInput: String(OB_DEFAULT_CAPITAL),
    capitalMsg: '',
    // What the LOADED saved strategy holds for the split ({on, cutoff}), to
    // tell an unsaved change; null for an upload (its Save box saves it).
    splitSaved: null,
    splitBusy: false,
    splitMsg: '',
    autoSteps: {},     // registry key -> step of that metric's auto bins for this log

    // Surface metrics ranking. Rank rows live in OB_DATA.rank; `result` is the
    // summary of the last computation, `sig` what it was computed on.
    surf: { catalog: null, catalogBusy: false, catalogError: '', catalogInfo: null,
            groups: [], other: null, formLabels: {}, unitFormats: {}, defaultUnitFormat: null, rowAutoBins: null,
            method: 'spearman', form: 'all', hidden: {}, common: false,
            busy: false, error: '', result: null },
    /* The OI / volume / price metrics (open_interest database,
     * /spx-metrics/*): their own catalog, loaded beside the surface one. A
     * metric's id is "<source>.<metric>"; the surface ids stay bare. */
    spx: { catalog: null, busy: false, error: '', sections: [], groups: [], sources: {},
           unitFormats: {}, defaultUnitFormat: null, rowAutoBins: null },
    /* Their ranking (P5): ONE request for the three sections, rows in
     * OB_DATA.rankSec[section]. Method, form and common coverage are the
     * surface ranking's (one set of controls for all four panes); hidden
     * families are per pane. */
    rk: { busy: false, error: '', result: null, hidden: { oi: {}, volume: {}, price: {} } },
    // The add-a-metric search: narrows the one dropdown over all 607.
    addQuery: '',
    // Bumped on every recompute. The filtered rows live outside the proxy
    // (OB_DATA.idx), so anything derived from them reads this to re-render
    // when they change -- without it the coverage headline stayed blank.
    idxTick: 0,
    surfRows: [],      // added surface metric sections, registry-shaped (P6c)
    marketChecksOpen: false,   // the diagnostics pane starts collapsed
    extra: null,       // obExtraStats
    deploy: null,      // {peak, peakDay, offSession, unclosed, days, hasSessions}

    async init() {
      await Promise.all([this.loadRegistry(), this.loadMarketStatus(), this.loadSavedList()]);
    },

    async loadRegistry() {
      try {
        const r = await fetch('/api/oo-backtest/registry');
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const body = await r.json();
        this.registry = body.metrics || [];
        this.coverageError = body.coverage_error || '';
      } catch (e) {
        console.error('oo-backtest registry', e);
        this.registryError = `Registry failed to load: ${e.message}`;
      }
    },

    async loadMarketStatus() {
      this.marketLoading = true;
      this.marketError = '';
      try {
        const r = await fetch('/api/oo-backtest/market-status');
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        this.market = await r.json();
      } catch (e) {
        console.error('oo-backtest market-status', e);
        this.marketError = e.message;
      } finally {
        this.marketLoading = false;
      }
    },

    /* ── ingestion ─────────────────────────────────────────────────────── */

    onDrop(ev) {
      this.dragOver = false;
      const fs = ev.dataTransfer && ev.dataTransfer.files;
      if (fs && fs.length) this.upload([...fs]);
    },

    onPick(ev) {
      const fs = ev.target.files;
      if (fs && fs.length) this.upload([...fs]);
      ev.target.value = '';   // re-picking the same file must fire change again
    },

    /* One file or a whole sweep, in ONE request: the server parses every
     * file, refuses the batch (naming the file) if they do not form one
     * sweep, and returns one payload. Nothing on the page changes until it
     * has answered. */
    async upload(files) {
      files = [...files];
      const bad = files.find(f => !/\.(csv|json)$/i.test(f.name || ''));
      if (bad) {
        this.uploadError = `${bad.name}: upload Option Omega .csv files or Mesosim .json`;
        return;
      }
      this.uploading = true;
      this.uploadCount = files.length;
      this.uploadError = '';
      try {
        const fd = new FormData();
        for (const f of files) fd.append('files', await obGzipFile(f), f.name);
        const r = await fetch('/api/oo-backtest/parse-batch', { method: 'POST', body: fd });
        const body = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
        this.setTrades(body);
        OB_DATA.files = files;
        OB_DATA.file = files.length === 1 ? files[0] : null;
        this.fileCount = files.length;
        this.hasUploadFile = true;
        this.selectedSavedId = '';
        this.saveName = body.suggested_name || '';
        this.saveNotes = '';
        this.saveError = '';
        this.saveMsg = '';
      } catch (e) {
        console.error('oo-backtest upload', e);
        this.uploadError = e.message;
      } finally {
        this.uploading = false;
      }
    },

    setTrades(payload) {
      OB_DATA.full = { columns: payload.columns, n: payload.n };
      // The cutoff for THIS log, from every trade of it, once. A new log
      // always opens in Train: arriving in Full would show test numbers
      // before they were asked for.
      const auto = obDefaultCutoff(payload.columns.date_opened);
      // A SAVED strategy restores its split (P4): on/off and its cutoff --
      // NULL, as every strategy saved before these columns has, means the
      // default -- and ALWAYS opens in Train. An upload keeps the page's
      // on/off with this log's default cutoff.
      const sv = payload.saved;
      const savedOn = !!(sv && sv.split_on === true), savedCut = (sv && sv.split_cutoff) || auto;
      this.split = sv ? { on: savedOn, view: 'train', cutoff: savedCut, auto }
                      : { on: this.split.on, view: 'train', cutoff: auto, auto };
      this.splitSaved = sv ? { on: savedOn, cutoff: savedCut } : null;
      this.splitMsg = '';
      OB_DATA.files = [];
      this.fileCount = 0;
      OB_DATA.logToken++;
      this.sweep = payload.sweep && payload.sweep.variants && payload.sweep.variants.length ? payload.sweep : null;
      this.variantSel = 'all';
      this.filesOpen = false;
      this.buildParams();
      this.applyView();
      const { columns, ...meta } = payload;
      OB_DATA.sessions = (payload.market && payload.market.spx_sessions) || [];
      if (payload.saved) {
        const c = payload.saved.capital_per_position;
        this.capitalInput = String(c === null || c === undefined ? OB_DEFAULT_CAPITAL : c);
      }
      this.capitalMsg = '';
      // A new log closes any notes edit of the previous one.
      this.notesEditing = false;
      this.notesMsg = '';
      this.meta = meta;
      this.computeAutoBins();
      // A new log invalidates any ranking of the previous one.
      OB_DATA.rank = null;
      this.surf.result = null;
      OB_DATA.rankSec = null;
      this.rk.result = null;
      this.rk.error = '';
      this.loaded = true;
      this.loadSurfaceCatalog();
      this.loadSpxCatalog();
      for (const row of this.surfRows) this.fetchSurfRow(row.key);
      this.initFilters();
      this.$nextTick(() => this.recompute());
    },

    /* ── parameter sweeps: the variant view ─────────────────────────────── */

    /* OB_DATA.columns/n become the selected variant's rows (or every row at
     * ALL). One variant is then, to every other line of this page, exactly
     * the log that variant's file would have been. */
    applyView() {
      const full = OB_DATA.full;
      if (!full) return;
      if (!this.sweep || this.variantSel === 'all') {
        OB_DATA.columns = full.columns;
        OB_DATA.n = full.n;
      } else {
        const id = Number(this.variantSel), v = full.columns.variant || [];
        const rows = [];
        for (let i = 0; i < full.n; i++) if (v[i] === id) rows.push(i);
        const cols = {};
        for (const [k, arr] of Object.entries(full.columns)) cols[k] = rows.map(i => arr[i]);
        OB_DATA.columns = cols;
        OB_DATA.n = rows.length;
      }
      this.viewN = OB_DATA.n;
      this.presentColumns = Object.keys(OB_DATA.columns)
        .filter(c => OB_DATA.columns[c].some(v => v !== null && v !== undefined));
    },

    /* Pick a variant (or 'all'). Auto bins and filter ranges are rebuilt from
     * the rows now in view, as a fresh load of that variant would build them;
     * what the user narrowed stays narrowed, clamped to the new ranges. */
    setVariant(sel) {
      if (!this.sweep || String(sel) === this.variantSel) return;
      this.variantSel = String(sel);
      this.applyView();
      this.computeAutoBins();
      this.reinitFiltersKeeping();
      for (const row of this.surfRows) if (row.rowFilter) this.initRowFilter(row);
      this.$nextTick(() => this.recompute());
    },

    reinitFiltersKeeping() {
      const old = this.filters, oldBounds = this.dateBounds;
      this.initFilters();
      const nf = this.filters;
      const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
      for (const [key, r] of Object.entries(old.ranges)) {
        const n = nf.ranges[key];
        if (!n || !(r.lo > r.min || r.hi < r.max)) continue;
        n.lo = clamp(r.lo, n.min, n.max);
        n.hi = clamp(r.hi, n.lo, n.max);
      }
      for (const [key, c] of Object.entries(old.cats)) {
        const n = nf.cats[key];
        if (!n || c.selected.length >= c.options.length) continue;
        const had = new Set(c.options.map(o => o.value)), kept = new Set(c.selected);
        // A value the old options did not have was never unticked: keep it.
        n.selected = n.options.map(o => o.value).filter(v => kept.has(v) || !had.has(v));
      }
      if (old.dateFrom && old.dateFrom > oldBounds.min) nf.dateFrom = old.dateFrom < nf.dateFrom ? nf.dateFrom : (old.dateFrom > nf.dateTo ? nf.dateTo : old.dateFrom);
      if (old.dateTo && old.dateTo < oldBounds.max) nf.dateTo = old.dateTo > nf.dateTo ? nf.dateTo : (old.dateTo < nf.dateFrom ? nf.dateFrom : old.dateTo);
    },

    variantK() { return this.vk; },

    /* Each parameter as a per-trade column (param__<name>, from the variant
     * table) and as a categorical section, registry-shaped, so the section
     * code draws it like any other. Built once per load, on the FULL set. */
    buildParams() {
      const sw = this.sweep, full = OB_DATA.full;
      OB_DATA.vparams = new Map((sw ? sw.variants : []).map(v => [v.id, v.params]));
      this.paramRows = [];
      this.grids = [];
      Object.assign(this.facet, { open: false, x: '', y: '', f: '', g: '', th: null, heads: [], boxes: [] });
      if (!sw) return;
      const vid = full.columns.variant || [];
      for (const p of sw.params) {
        full.columns[`param__${p}`] = vid.map(id => (OB_DATA.vparams.get(id) || {})[p] ?? null);
        const vals = sw.values[p] || [];
        this.paramRows.push({
          key: `param__${p}`, label: p, column: `param__${p}`, param: true,
          description: `sweep parameter · ${vals.length} value${vals.length === 1 ? '' : 's'}`,
          type: 'categorical', categories: vals.map(v => ({ value: v, label: String(v) })),
          section: true, filter: true, hasScatter: false, winRate: true, binning: null, bins: null,
          basis: null, series: [], pane: null, format: null, removable: false,
        });
      }
      this.gridMetric = 'avg';
      this.gridOff = {};
    },

    /* The parameter filters decide which variants exist; the selector chooses
     * among those. With one variant picked the parameter cards are greyed and
     * do not apply, keeping their ticks for the return to ALL -- so a variant
     * the filters exclude can never be selected, and the slice is never lost
     * to a click elsewhere (agreed with the user, 2026-10-19). */
    paramFiltersLive() { return this.variantSel === 'all'; },

    /* A sweep-parameter card while one variant is picked. ALWAYS A BOOLEAN:
     * the template's first version bound `m.param && ...`, which is
     * `undefined` for every registry card, and Alpine 3.14 SETS `disabled`
     * for undefined -- Day of Week and Exit Reason were disabled for good
     * (43312b4). */
    paramLocked(m) { return !!(m && m.param) && !this.paramFiltersLive(); },

    paramTicked(p, v) {
      const c = this.filters.cats[`param__${p}`];
      return !c || c.selected.includes(v);
    },

    sliceVariants() {
      const sw = this.sweep;
      if (!sw) return [];
      return sw.variants.filter(v => sw.params.every(p => this.paramTicked(p, v.params[p])));
    },

    allLabel() {
      const sw = this.sweep;
      if (!sw) return '';
      const n = this.sliceVariants().length, all = sw.variants.length;
      return n === all ? `ALL — ${all} variants` : `ALL — ${n} of ${all} variants (parameter filters)`;
    },

    /* The parameter sections and grid compare variants, so they show at ALL. */
    paramSections() { return this.sweep && this.variantSel === 'all' ? this.paramRows : []; },
    // A pair needs two parameters: a one-parameter sweep has no grid (its
    // parameter section shows the same comparison).
    gridShown() { return !!this.sweep && this.variantSel === 'all' && this.sweep.params.length >= 2; },
    gridMetrics() { return OB_GRID_METRICS; },
    // The overlay's threshold is a value of the metric, so it goes with it.
    setGridMetric(k) { if (k !== this.gridMetric) this.facet.th = null; this.gridMetric = k; this.computeGrid(); },
    /* The parameters that pair up into grids, in the sweep's order. */
    gridParams() { return this.sweep ? this.sweep.params.filter(p => !this.gridOff[p]) : []; },
    gridParamOn(p) { return !this.gridOff[p]; },
    toggleGridParam(p) { this.gridOff = { ...this.gridOff, [p]: !this.gridOff[p] }; this.computeGrid(); },
    gridTooFew() { return this.gridShown() && this.gridParams().length < 2; },

    /* Map id -> a variant's figures, with what a grid cell needs added once. */
    gridFigures(per) {
      const cols = OB_DATA.columns;
      if (!OB_DATA.dayIndex || OB_DATA.dayIndex.cols !== cols) OB_DATA.dayIndex = { cols, ix: obDayIndex(cols) };
      const dix = OB_DATA.dayIndex.ix;
      return new Map(per.map(f => {
        if (f.calmar === undefined) f.calmar = obExtraStats(cols, f.rows, f.stats, null, 0).calmar;
        if (f.dayBits === undefined || f.dayIx !== dix) { f.dayBits = obDayBits(dix, f.rows); f.dayIx = dix; }
        return [f.id, f];
      }));
    },
    // An axis lists only the TICKED values: filter pt to 75 and the grid
    // collapses to one column of it, which is the question being asked.
    tickedValues(p) { return ((this.sweep && this.sweep.values[p]) || []).filter(v => this.paramTicked(p, v)); },
    gridMetricDef() { return OB_GRID_METRICS.find(m => m.key === this.gridMetric) || OB_GRID_METRICS[0]; },

    computeGrid() {
      const sw = this.sweep;
      if (!this.gridShown()) { this.grids = []; this.closeFacets(); return; }
      const ticked = Object.fromEntries(sw.params.map(p => [p, this.tickedValues(p)]));
      // Full view (P3): TWO pivots of the same shape -- train on the left,
      // test on the right -- from the filtered trades of each period. One
      // variant picked out of 90 by its train figure is a 90-way search;
      // the test pivot beside it is how that pick is checked. Otherwise one
      // grid, from the trades in view (train, in Train view).
      const split = this.viewFull() && OB_DATA.splitPer;
      const sets = split ? [OB_DATA.splitPer.train, OB_DATA.splitPer.test] : [OB_DATA.per || []];
      // The per-variant figures are built ONCE per set; every pair only
      // regroups them (obParamGrid), which is cheap next to them.
      const figs = sets.map(per => this.gridFigures(per));
      // Only the parameters ticked "in grids" pair up (the user's toggle,
      // 2026-12-05 -- e.g. long and short delta, collinear with net delta,
      // add three mostly-blank grids). An unticked parameter is still
      // POOLED across, like any parameter off a grid's axes.
      const pairs = obParamPairs(this.gridParams());
      const raw = pairs.map(([x, y]) => figs.map(f => obParamGrid(sw.variants, ticked, f, x, y)));
      const metric = this.gridMetricDef();
      // ONE shading scale across EVERY grid and both periods: the same value
      // is the same colour anywhere on the card. A pair averaging over more
      // hidden variants looks washed out next to one averaging over fewer --
      // intended: it shows which pair carries the variation, so it is never
      // normalised per grid. THIN is against each pivot's OWN median: cells of
      // different grids (and periods) hold systematically different counts.
      const shown = raw.flat().flatMap(g => g.cells.flat().filter(c => c.n && c[metric.key] !== null));
      const maxAbs = Math.max(0, ...shown.map(c => Math.abs(c[metric.key])));
      this.grids = pairs.map(([x, y], i) => {
        const [tr, te] = raw[i].map(g => this.gridBuild(g, metric, maxAbs, x, y));
        const hidden = sw.params.filter(p => p !== x && p !== y);
        const none = [x, y].filter(p => !ticked[p].length);
        const thin = b => `median ${b.median === null ? '—' : obGridNum(b.median)} trades per variant, ${b.thin} thin`;
        // Never-run combinations are blank cells; this says how many cells
        // are anything else, over the ticked values on the two axes.
        const cells = raw[i][0].cells.flat();
        const run = cells.filter(c => c.variants).length;
        const note = (none.length ? `no ${none.join(' or ')} value ticked · ` : '') +
          (hidden.length ? `each cell pools across ${hidden.map(p => `${p} (${ticked[p].length} value${ticked[p].length === 1 ? '' : 's'})`).join(', ')}`
                         : 'each cell is one variant') +
          ` · ${run} of ${cells.length} combination${cells.length === 1 ? '' : 's'} run` +
          ` · ${te ? `train ${thin(tr)}; test ${thin(te)}` : thin(tr)}`;
        return { key: `${x}|${y}`, x, y, train: tr, test: te || null, note };
      });
      this.computeFacets();
    },

    /* ── the facet overlay: one pair's grid, once per value of a third, or
     * once per combination of a third and a fourth ─────────────────────── */

    facetable() { return this.gridShown() && this.sweep.params.length >= 3; },
    /* The second facet needs a fourth parameter. Switched off, it has none to
     * swap, so it offers only those no other selector holds. */
    facetable2() { return !!this.sweep && this.sweep.params.length >= 4; },
    facetOptions2() {
      const s = this.facet;
      return (this.sweep ? this.sweep.params : []).filter(p => s.g || ![s.x, s.y, s.f].includes(p));
    },

    openFacets() {
      if (!this.facetable()) return;
      const s = this.facet;
      if (!s.x) {
        // The first three parameters, those ticked "in grids" first.
        const on = this.gridParams(), order = [...on, ...this.sweep.params.filter(p => !on.includes(p))];
        [s.x, s.y, s.f] = order;
      }
      s.open = true;
      this.computeFacets();
    },
    closeFacets() { if (this.facet.open) Object.assign(this.facet, { open: false, down: false, heads: [], boxes: [] }); },

    /* Choosing a parameter another selector holds swaps the two; '' is the
     * second facet switched off. */
    setFacet(role, p) {
      const s = this.facet, other = p && ['x', 'y', 'f', 'g'].find(r => r !== role && s[r] === p);
      if (other) s[other] = s[role];
      s[role] = p;
      this.computeFacets();
    },

    /* Regroups the figures the last recompute() left, so there is no second
     * copy of the filters. With the split on it is TRAIN ONLY, in Full view
     * too: dragging a threshold to pick a value is selection, as ranking is.
     * Nothing here depends on the threshold -- the slider only toggles a
     * class -- so facets cannot move or rescale as it is dragged. */
    computeFacets() {
      const s = this.facet, sw = this.sweep;
      if (!s.open) return;
      const per = (this.viewFull() ? OB_DATA.splitPer && OB_DATA.splitPer.train : OB_DATA.per) || [];
      const figs = this.gridFigures(per), metric = this.gridMetricDef();
      const ticked = { [s.x]: this.tickedValues(s.x), [s.y]: this.tickedValues(s.y) };
      // Row by row: every value of f, for each value of g when it is on. A
      // combination never run keeps its place, blank.
      const fv = this.tickedValues(s.f), gv = s.g ? this.tickedValues(s.g) : [null];
      const at = gv.flatMap((g, r) => fv.map((f, k) => ({ f, g, r, k })));
      const raw = at.map(a => obParamGrid(sw.variants.filter(t => t.params[s.f] === a.f && (!s.g || t.params[s.g] === a.g)),
                                          ticked, figs, s.x, s.y));
      // ONE colour scale across every facet.
      const vals = raw.flatMap(g => g.cells.flat()).filter(c => c.n && c[metric.key] !== null).map(c => c[metric.key]);
      const maxAbs = Math.max(0, ...vals.map(Math.abs)), nums = vals.map(v => obFacetNum(metric, v));
      s.any = vals.length > 0;
      s.lo = s.any ? Math.min(...nums) : 0;
      s.hi = s.any ? Math.max(...nums) : 0;
      s.step = OB_FACET_STEP[metric.key];
      // Every column the widest value's width -- over EVERY metric, so all
      // facets are one size and changing metric does not re-wrap them.
      s.width = Math.max(4, ...raw.flatMap(g => g.cells.flat()).filter(c => c.n)
        .flatMap(c => OB_GRID_METRICS.filter(m => c[m.key] !== null).map(m => m.fmt(c[m.key]).length)));
      // Each computation's boxes are NEW elements (`id` carries a generation).
      // Alpine will not run one job twice in a flush: a cell's class, queued
      // by the threshold, ran against the OLD cell and was then not re-run
      // when the x-for handed it the new one -- cells stayed dimmed wrongly
      // after a metric change.
      s.gen++;
      s.boxes = raw.map((g, i) => {
        const a = at[i];
        const b = this.gridBuild(g, metric, maxAbs, s.x, s.y, `${s.f}=${a.f} · ` + (s.g ? `${s.g}=${a.g} · ` : ''));
        return { id: `${s.gen}:${i}`, key: String(a.f), area: s.g ? `${a.r + 2} / ${a.k + 2}` : 'auto', xs: b.xs, ys: b.ys, rows: b.rows.map((row, r) => row.map((c, k) => ({
          ...c, num: c.empty ? null : obFacetNum(metric, g.cells[r][k][metric.key]) }))) };
      });
      s.heads = !s.g ? [] : [
        ...fv.map((v, k) => ({ id: `${s.gen}:c${k}`, text: `${s.f} ${v}`, area: `1 / ${k + 2}`, row: false })),
        ...gv.map((v, r) => ({ id: `${s.gen}:r${r}`, text: `${s.g} ${v}`, area: `${r + 2} / 1`, row: true })),
      ];
    },

    /* The threshold in force: the dragged one within the range in view. */
    facetTh() { const s = this.facet; return s.th === null ? s.lo : Math.min(s.hi, Math.max(s.lo, s.th)); },
    /* In ONE effect and this order: a range input clamps `value` to the min
     * and max it has at that moment. */
    facetSlider(el) { const s = this.facet; el.min = s.lo; el.max = s.hi; el.step = s.step; el.value = this.facetTh(); },
    setFacetTh(v) { const s = this.facet, n = Number(v); s.th = n <= s.lo ? null : n; },
    facetBelow(c) { return !!c && c.num !== null && c.num < this.facetTh() - 1e-9; },
    facetThText() { return this.facet.any ? '≥ ' + this.gridMetricDef().fmt(this.facetTh()) : '—'; },
    facetNote() { return this.splitOn() ? `train trades only · entries on or before ${this.split.cutoff}` : ''; },

    gridBuild(g, metric, maxAbs, gx, gy, prefix = '') {
      // THIN is per VARIANT (see OB_GRID_THIN): pooled trades / variants with trades.
      const perVar = c => (c.n && c.inView ? c.n / c.inView : null);
      const median = obMedian(g.cells.flat().map(perVar).filter(v => v !== null));
      const thinBelow = median === null ? 0 : median * OB_GRID_THIN;
      const lab = (k, v) => `${k}=${v}`;
      // Under each cell: the variants behind it and their DISTINCT entry
      // days -- not the pooled trades, which count a shared day once per
      // variant (the user's call, 2026-12-05). The pooled count stays in the
      // hover, named as pooled.
      const sub = c => `${c.inView < c.variants ? `${c.inView} of ${c.variants}` : c.inView} variant${c.variants === 1 ? '' : 's'}` +
                       (c.days === null ? '' : ` · ${c.days.toLocaleString()} day${c.days === 1 ? '' : 's'}`);
      const rows = g.cells.map((row, r) => row.map((c, k) => {
        const v = c[metric.key];
        const where = prefix + lab(gx, g.xs[k]) + ' · ' + lab(gy, g.ys[r]);
        if (!c.variants) return { text: '', sub: '', bg: 'transparent', title: `${where}: no variant has this combination`, empty: true };
        if (!c.n || v === null) {
          return { text: '—', sub: c.n ? sub(c) : 'no trades', bg: 'transparent', empty: true,
                   title: `${where}: ${c.n ? 'no ' + metric.label + ' (no drawdown, or too short a span)' : 'no trades under the filters'}` };
        }
        const hue = metric.signed && v < 0 ? OB_PINK : OB_BLUE;
        const thin = perVar(c) < thinBelow;
        const f = OB_GRID_METRICS;
        const fig = (key, val) => (val === null ? '—' : f.find(m => m.key === key).fmt(val));
        return {
          text: metric.fmt(v), sub: sub(c), empty: false, thin,
          bg: obRgba(hue, obGridAlpha(v, maxAbs)),
          title: (thin ? `THIN: under ${Math.round(OB_GRID_THIN * 100)}% of the median cell's ${obGridNum(median)} trades per variant. ` : '') +
                 `${where}: ${c.inView} of ${c.variants} variant${c.variants === 1 ? '' : 's'} with trades` +
                 (c.days === null ? '' : `, ${c.days.toLocaleString()} distinct entry days`) +
                 `, ${c.n.toLocaleString()} trades pooled (${obGridNum(perVar(c))} per variant) · ` +
                 `Avg ${fig('avg', c.avg)} · Total ${fig('total', c.total)} per variant · ` +
                 `Win ${fig('win', c.win)} · Max DD ${fig('maxdd', c.maxdd)} · Calmar ${fig('calmar', c.calmar)}`,
        };
      }));
      return { xs: g.xs.map(String), ys: g.ys.map(String), rows, metric: metric.label,
               median, thin: rows.flat().filter(x => x.thin).length };
    },

    /* The heads over the two pivots in Full view. */
    gridHead(which) {
      const c = this.splitCounts, cut = this.split.cutoff;
      if (!c) return '';
      return which === 'train' ? `Train · entries on or before ${cut} · ${c.fTrain.toLocaleString()} trades`
                               : `Test · entries after ${cut} · ${c.fTest.toLocaleString()} trades`;
    },
    gridSub() {
      const m = (OB_GRID_METRICS.find(x => x.key === this.gridMetric) || OB_GRID_METRICS[0]).label;
      const pairs = this.grids.length;
      const what = `${pairs} pair${pairs === 1 ? '' : 's'} · ${m}`;
      return this.viewFull() && this.grids.some(g => g.test) ? `train and test · ${what}` : this.withPeriod(what);
    },

    /* Said under the grid: what a cell is when it holds several variants. */
    gridNote() {
      if (!this.sweep || !this.grids.length) return '';
      return 'Every pair of the parameters ticked "in grids", one grid each; a cell pools every variant sharing its two ' +
             'values, across the parameters not on its axes (said under each grid). Avg P/L, win rate and trade count ' +
             'pool the cell\'s trades; total P/L, Max DD and Calmar are the mean of each variant\'s own figure. Under ' +
             'each value: the variants with trades and their distinct entry days -- variants that trade the same days ' +
             'repeat those days in the pooled count, so it is not independent evidence (it is in the hover). A blank ' +
             'cell is a combination never run; "—" one run but emptied by the filters. Shade: blue profit, pink ' +
             'loss (win rate and count always blue), stronger the larger the value -- on ONE scale across every grid' +
             (this.grids.some(g => g.test) ? ' and both periods' : '') + ', so a grid that averages over more hidden ' +
             'variants looks paler: it carries less of the variation. Dashed outline: a THIN cell, under ' +
             `${Math.round(OB_GRID_THIN * 100)}% of the median cell's trades PER VARIANT in its OWN grid. ` +
             (this.grids.some(g => g.test) ? 'Full view: in each pair the left grid is the TRAIN trades, the right the ' +
                                             'TEST trades, cell for cell. ' : '') + 'All filters apply.';
    },

    variantNote() {
      if (!this.sweep) return '';
      const all = this.sweep.variants.length;
      if (this.variantSel !== 'all') return 'One variant: the page exactly as for that variant\'s own file.';
      if (this.vk <= 1) return all > 1 ? `${this.vk} of ${all} variants has trades under the filters.` : '';
      const of = this.vk < all ? ` (${this.vk} of ${all} have trades under the filters)` : '';
      return `ALL pools ${this.vk} variants${of}. Avg P/L, Win %, Profit Factor, Avg/Max Win and Loss, Avg Days and ` +
             `Avg P/L % use every trade. Total P/L, Max DD, Calmar, Avg Annual P/L, Avg Annual Return %, peak ` +
             `deployed and the cumulative, drawdown and deployment charts are the MEAN PER VARIANT, not the ` +
             `${this.vk} run at once.`;
    },

    /* The small tag on a summary box whose figure is a per-variant mean. */
    perVariantTag() { return this.vk > 1 ? 'mean / variant' : ''; },

    multiFile() { return this.fileCount > 1 && this.hasUploadFile; },

    /* What each file was read as -- said on load, so a filename misread shows. */
    sweepHeadline() {
      const sw = this.sweep;
      if (!sw) return '';
      const src = new Set(sw.files.map(f => f.source));
      const from = src.size === 1 ? ({ columns: 'param_* columns', filename: 'the filenames' }[[...src][0]] || '')
                                  : 'param_* columns and filenames';
      return `${sw.variants.length} variant${sw.variants.length === 1 ? '' : 's'} · ${sw.params.join(', ')}` +
             (from ? ` (from ${from})` : '') + ` · ${sw.files.length} file${sw.files.length === 1 ? '' : 's'}`;
    },

    sweepFileLines() {
      const sw = this.sweep;
      if (!sw) return [];
      return sw.files.map(f => {
        let what;
        if (f.source === 'columns') what = `${f.variants} variant${f.variants === 1 ? '' : 's'} from ${(f.columns || []).join(', ')}`;
        else if (f.source === 'filename') what = 'read as ' + sw.params.map(k => `${k}=${f.params[k]}`).join(' · ');
        else what = 'no parameters';
        const ign = f.ignored_tokens && f.ignored_tokens.length ? ` (not read: ${f.ignored_tokens.join(' ')})` : '';
        const drop = f.ignored_dropped ? ` · ${f.ignored_dropped.toLocaleString()} isIgnored dropped` : '';
        return { key: f.file, text: `${f.file}: ${what}${ign} · ${f.trades.toLocaleString()} trades${drop}` };
      });
    },

    /* ── saved strategies ──────────────────────────────────────────────── */

    savedLabel(s) { return obSavedLabel(s); },

    async loadSavedList() {
      this.savedError = '';
      try {
        const r = await fetch('/api/oo-backtest/strategies');
        const body = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
        this.savedList = body.strategies || [];
        if (this.selectedSavedId && !this.savedList.some(x => String(x.id) === String(this.selectedSavedId))) {
          this.selectedSavedId = '';
        }
      } catch (e) {
        console.error('oo-backtest saved list', e);
        this.savedError = `Saved strategies unavailable: ${e.message}`;
      }
    },

    selectedSaved() { return this.savedList.find(x => String(x.id) === String(this.selectedSavedId)) || null; },

    async loadSelected() {
      const s = this.selectedSaved();
      if (!s) return;
      this.savedBusy = true;
      this.savedError = '';
      this.uploadError = '';
      try {
        const r = await fetch(`/api/oo-backtest/strategies/${s.id}/load`);
        const body = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
        this.setTrades(body);
        // A loaded saved strategy is already saved; there is no File to send.
        OB_DATA.file = null;
        OB_DATA.files = [];
        this.hasUploadFile = false;
        this.saveMsg = '';
        this.saveError = '';
      } catch (e) {
        console.error('oo-backtest load saved', e);
        this.savedError = `Could not load "${s.name}": ${e.message}`;
      } finally {
        this.savedBusy = false;
      }
    },

    async saveStrategy(replace = false) {
      const files = OB_DATA.files || [];
      const sweepSave = files.length > 1;
      if (!OB_DATA.file && !sweepSave) return;
      this.saveBusy = true;
      this.saveError = '';
      this.saveMsg = '';
      try {
        const fd = new FormData();
        // A sweep is saved as ONE strategy holding every file; the server
        // re-reads them (and refuses exactly as the upload would).
        if (sweepSave) for (const f of files) fd.append('files', await obGzipFile(f), f.name);
        else fd.append('file', OB_DATA.file);
        fd.append('name', this.saveName);
        fd.append('notes', this.saveNotes);
        fd.append('capital_per_position', this.capital() === null ? '' : String(this.capital()));
        // The split saves with the strategy (the view does not).
        fd.append('split_on', this.split.on === true ? 'true' : 'false');
        fd.append('split_cutoff', this.split.cutoff || '');
        fd.append('replace', replace ? 'true' : 'false');
        const r = await fetch(sweepSave ? '/api/oo-backtest/strategies/sweep' : '/api/oo-backtest/strategies',
                              { method: 'POST', body: fd });
        const body = await r.json().catch(() => ({}));
        if (r.status === 409 && !replace) {
          this.saveBusy = false;
          if (confirm(`${body.detail} Replace it with this upload?`)) return this.saveStrategy(true);
          this.saveError = 'Not saved — choose a different name.';
          return;
        }
        if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
        const saved = body.strategy;
        await this.loadSavedList();
        this.selectedSavedId = String(saved.id);
        this.meta = { ...this.meta, saved };
        this.splitSaved = { on: saved.split_on === true, cutoff: saved.split_cutoff || this.split.auto };
        this.saveMsg = `Saved as ${obSavedLabel(saved)}` +
          (saved.same_file_as && saved.same_file_as.length ? ` — the same file is also saved as: ${saved.same_file_as.join(', ')}` : '');
      } catch (e) {
        console.error('oo-backtest save', e);
        this.saveError = `Save failed: ${e.message}`;
      } finally {
        this.saveBusy = false;
      }
    },

    async deleteSaved() {
      const s = this.selectedSaved();
      if (!s) return;
      if (!confirm(`Delete saved strategy "${obSavedLabel(s)}"? This cannot be undone.`)) return;
      this.savedError = '';
      try {
        const r = await fetch(`/api/oo-backtest/strategies/${s.id}`, { method: 'DELETE' });
        const body = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
        // The trades on screen stay; they are just no longer a saved record.
        if (this.meta && this.meta.saved && this.meta.saved.id === s.id) {
          const { saved, ...rest } = this.meta;
          this.meta = rest;
        }
        this.selectedSavedId = '';
        await this.loadSavedList();
      } catch (e) {
        console.error('oo-backtest delete', e);
        this.savedError = `Delete failed: ${e.message}`;
      }
    },

    /* ── train / test split ────────────────────────────────────────────── */

    // ALWAYS BOOLEANS. Alpine 3.14 sets a boolean attribute for `undefined`
    // and reads a truthy object as on; 43312b4 disabled two filters for good
    // that way. Every binding of this feature goes through these three.
    splitOn() { return this.split.on === true; },
    viewTrain() { return this.split.on === true && this.split.view === 'train'; },
    viewFull() { return this.split.on === true && this.split.view === 'full'; },

    setSplit(on) {
      on = on === true;
      if (this.split.on === on) return;
      // Turning it on (or off and on again) always starts in Train.
      this.split = { ...this.split, on, view: 'train' };
      this.onFilterChange();
    },
    setSplitView(v) {
      if (!this.splitOn() || (v !== 'train' && v !== 'full') || this.split.view === v) return;
      this.split = { ...this.split, view: v };
      this.onFilterChange();
    },
    /* A typed or picked date. Anything that is not a whole ISO date is
     * refused and the field shows the cutoff in force again. */
    setCutoff(raw, el) {
      const v = String(raw || '').trim();
      if (!/^\d{4}-\d{2}-\d{2}$/.test(v) || Number.isNaN(Date.parse(v + 'T00:00:00Z'))) {
        if (el) el.value = this.split.cutoff;
        return;
      }
      if (v === this.split.cutoff) return;
      this.split = { ...this.split, cutoff: v };
      this.onFilterChange();
    },
    resetCutoff() { this.setCutoff(this.split.auto); },

    /* A loaded saved strategy whose split differs from what it holds. The
     * view is not part of it. ALWAYS A BOOLEAN. */
    splitUnsaved() {
      const s = this.splitSaved;
      return !!(s && this.meta && this.meta.saved) && (this.split.on !== s.on || this.split.cutoff !== s.cutoff);
    },
    /* The explicit Save (P4). Nothing writes the split as the cutoff moves:
     * moving it after seeing results is how out-of-sample is defeated. */
    async saveSplit() {
      const sv = this.meta && this.meta.saved;
      if (!sv || this.splitBusy) return;
      this.splitBusy = true;
      this.splitMsg = '';
      try {
        const r = await fetch(`/api/oo-backtest/strategies/${sv.id}/split`, {
          method: 'PUT', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ split_on: this.split.on === true, split_cutoff: this.split.cutoff || null }) });
        const body = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
        this.meta = { ...this.meta, saved: body.strategy };
        this.splitSaved = { on: body.strategy.split_on === true, cutoff: body.strategy.split_cutoff || this.split.auto };
      } catch (e) {
        console.error('oo-backtest save split', e);
        this.splitMsg = `Not saved: ${e.message}`;
      } finally {
        this.splitBusy = false;
      }
    },

    cutoffNote() {
      const sp = this.split;
      if (!sp.auto) return '';
      return sp.cutoff === sp.auto
        ? `${Math.round(OB_SPLIT_FRACTION * 100)} / ${Math.round((1 - OB_SPLIT_FRACTION) * 100)} of this log's entry dates. ` +
          'Fixed on load; does not move when you change the date filter or the variant.'
        : `Default ${sp.auto} (${Math.round(OB_SPLIT_FRACTION * 100)} / ${Math.round((1 - OB_SPLIT_FRACTION) * 100)} of this log's entry dates).`;
    },

    /* The card's counts. Train view says TRAIN ONLY: a test count beside it
     * is a test figure. */
    splitCountLines() {
      const c = this.splitCounts;
      if (!c) return [];
      const f = n => n.toLocaleString();
      if (this.viewTrain()) return [`Unfiltered · Train ${f(c.uTrain)}`, `Filtered · Train ${f(c.fTrain)}`];
      return [`Unfiltered · Train ${f(c.uTrain)} · Test ${f(c.uTest)}`, `Filtered · Train ${f(c.fTrain)} · Test ${f(c.fTest)}`];
    },

    /* The universe the split divides: the date range and the variant
     * selection (the parameter filters choose which variants exist). The
     * metric filters are what is being tested, so they are not in it. */
    universeSpecs() {
      return this.activeSpecs().filter(sp => sp.kind === 'date' || (sp.kind === 'set' && /^param__/.test(sp.column)));
    },

    /* The period the page shows, in words, with its dates: from the start of
     * the date range to its end -- or to the cutoff, in Train view. */
    periodWord() { return this.viewTrain() ? 'train period' : 'full period'; },
    periodNote() {
      if (!this.splitOn()) return '';
      const from = this.filters.dateFrom || this.dateBounds.min, to = this.filters.dateTo || this.dateBounds.max;
      if (!this.viewTrain()) return `full period · ${from} – ${to}`;
      if (this.split.cutoff < from) return `train period · none (cutoff ${this.split.cutoff} is before ${from})`;
      return `train period · ${from} – ${this.split.cutoff < to ? this.split.cutoff : to}`;
    },
    /* A header that already says something gets the period in front. */
    withPeriod(text) { return this.splitOn() ? (text ? `${this.periodWord()} · ${text}` : this.periodWord()) : text; },

    emptyText() {
      if (this.viewTrain() && this.splitCounts && !this.splitCounts.uTrain) {
        return `No trades in the train period — the cutoff (${this.split.cutoff}) is before the first trade in the date range.`;
      }
      return this.viewTrain() ? 'No trades in the train period match the current filters.' : 'No trades match the current filters.';
    },

    /* COUNTS THAT ARE NOT OF THE FILTERED ROWS -- "of Y", option counts,
     * "N trades with a value", coverage, an added row's report, a variant's
     * trades -- are taken over the WHOLE view, test included. In Train view
     * each is taken over the train rows instead (one pass, cached until the
     * cutoff, the variant, the log or a column changes); otherwise every
     * caller below returns exactly what it returned before the split. */
    trainCounts() {
      void this.idxTick;
      if (!this.viewTrain() || !OB_DATA.columns) return null;
      const cols = OB_DATA.columns, full = OB_DATA.full;
      const key = [OB_DATA.logToken, this.variantSel, this.split.cutoff, this.ratioBasis,
                   this.surfRows.map(r => r.key + (cols[r.column] ? '+' : '')).join(',')].join('|');
      if (OB_DATA.trainCounts && OB_DATA.trainCounts.key === key) return OB_DATA.trainCounts;
      const all = Array.from({ length: OB_DATA.n }, (_, i) => i);
      const tr = obInPeriod(cols, all, this.split.cutoff, 'train');
      const out = { key, n: tr.length, range: {}, cat: {}, before: {}, valued: {}, variant: new Map() };
      for (const m of this.filterDefs()) {
        if (m.type === 'range') {
          const v = cols[this.metricColumn(m)] || [];
          out.range[m.key] = tr.reduce((k, i) => k + (v[i] !== null && v[i] !== undefined ? 1 : 0), 0);
        } else {
          // A parameter's counts come from every variant, as its options do.
          const src = m.param && full ? full.columns : cols;
          const rows = m.param && full ? obInPeriod(src, Array.from({ length: full.n }, (_, i) => i), this.split.cutoff, 'train') : tr;
          const v = src[m.column] || [], cnt = new Map();
          for (const i of rows) cnt.set(v[i], (cnt.get(v[i]) || 0) + 1);
          out.cat[m.key] = cnt;
        }
        if (m.minDate) out.before[m.key] = tr.reduce((k, i) => k + (cols.date_opened[i] < m.minDate ? 1 : 0), 0);
      }
      for (const r of this.surfRows) {
        const v = cols[r.column];
        if (v) out.valued[r.key] = tr.reduce((k, i) => k + (v[i] !== null && v[i] !== undefined ? 1 : 0), 0);
      }
      if (full && full.columns.variant) {
        const fr = obInPeriod(full.columns, Array.from({ length: full.n }, (_, i) => i), this.split.cutoff, 'train');
        for (const i of fr) out.variant.set(full.columns.variant[i], (out.variant.get(full.columns.variant[i]) || 0) + 1);
      }
      OB_DATA.trainCounts = out;
      return out;
    },
    statusTotal() { const t = this.trainCounts(); return t ? t.n : this.viewN; },
    optCount(m, o) {
      const t = this.trainCounts();
      return t && t.cat[m.key] ? (t.cat[m.key].get(o.value) || 0) : o.count;
    },
    variantOption(v) {
      const t = this.trainCounts();
      const n = t ? (t.variant.get(v.id) || 0) : v.n;
      return v.label + ' (' + n.toLocaleString() + ' trades)';
    },

    /* ── the Train vs Test panel (Full view only) ─────────────────────── */

    /* THE ONE CACHE (2026-10-25, the user's decision after measuring): the
     * two UNFILTERED rows are most of the panel's cost at sweep scale
     * (~190-250 ms at 288,000 trades / 90 variants) and depend on exactly
     * three things -- the date range, the variant selection (the selector
     * and the parameter filters) and the cutoff -- plus, trivially, which
     * log is loaded. Those, and nothing broader, are the key: a metric
     * filter moving does not rebuild them. A stale entry would be a wrong
     * panel, so check_oo_split_ui changes each trigger and holds the rows to
     * pandas, and a planted stale key fails it. */
    panelUnfiltered(cols, uni, cut, perV) {
      const key = JSON.stringify([
        OB_DATA.logToken, this.variantSel, cut,
        this.universeSpecs().map(sp => [sp.kind, sp.column, sp.from ?? null, sp.to ?? null,
                                        sp.allowed ? [...sp.allowed].map(String).sort() : null]),
      ]);
      const hit = OB_DATA.panelU;
      if (hit && hit.key === key) return hit;
      OB_DATA.panelUBuilds = (OB_DATA.panelUBuilds || 0) + 1;
      OB_DATA.panelU = { key, train: obPanelRow(cols, obInPeriod(cols, uni, cut, 'train'), perV),
                         test: obPanelRow(cols, obInPeriod(cols, uni, cut, 'test'), perV) };
      return OB_DATA.panelU;
    },

    /* The muted right-hand slot: what a drawdown here is, and -- at ALL over
     * several variants -- that the scale-dependent figures are per-variant
     * means, or Total P/L reads as total dollars. */
    panelNote() {
      const p = this.panel;
      if (!p) return '';
      const rows = [p.train.u, p.train.f, p.test.u, p.test.f].filter(Boolean);
      const means = p.perVariant && rows.some(r => r.k > 1);
      return (means ? 'Total P/L, Max DD and Calmar are MEANS PER VARIANT · ' : '') +
             'drawdown measured within each period from zero, not read off the full curve · ' +
             `cutoff ${p.cutoff} by entry date`;
    },

    /* Two blocks of three rows (unfiltered, filtered, lift), cells already
     * worded: { text, sub, cls }. A period with no trades is one line that
     * says so; nothing here is ever NaN. */
    panelBlocks() {
      const p = this.panel;
      if (!p) return [];
      const money = (v, d) => obMoney(v, d);
      const signed = (v, fmt) => (v === null ? { text: '—', cls: 'muted' }
        : { text: (v > 0 ? '+' : '') + fmt(v), cls: v > 0 ? 'pos' : v < 0 ? 'neg' : 'muted' });
      const figures = r => [
        { text: r.n.toLocaleString(), sub: p.perVariant ? `${r.k} variant${r.k === 1 ? '' : 's'}` : '' },
        { text: r.win.toFixed(1) + '%' },
        { text: money(r.avg, 2), cls: r.avg < 0 ? 'neg' : '' },
        { text: money(r.total), cls: r.total < 0 ? 'neg' : '' },
        { text: money(r.dd), cls: r.dd < 0 ? 'neg' : '' },
        { text: r.calmar === null ? '—' : r.calmar.toFixed(2), cls: r.calmar === null ? 'muted' : '' },
        { text: r.pf === null ? '—' : r.pf === Infinity ? '∞' : r.pf.toFixed(2), cls: r.pf === null ? 'muted' : '' },
      ];
      const liftCells = l => [
        { text: `${l.kept.toFixed(0)}% kept`, cls: 'muted' },
        signed(l.win, v => v.toFixed(1) + 'pp'),
        { ...signed(l.avg, v => money(v, 2)),
          sub: l.avgPct === null ? '' : (l.avgPct > 0 ? '+' : '') + l.avgPct.toFixed(1) + '%' },
        { text: 'n/a', cls: 'muted' },
        signed(l.dd, v => v.toFixed(0) + '%'),
        signed(l.calmar, v => v.toFixed(2)),
        signed(l.pf, v => v.toFixed(2)),
      ];
      return ['train', 'test'].map(key => {
        const b = p[key], label = key.toUpperCase();
        if (!b.u) {
          return { key, label, from: '', to: '', rows: [{ label: '', span: `no trades in the ${key} period`, cls: 'empty' }] };
        }
        const rows = [{ label: 'unfiltered', cells: figures(b.u), cls: 'unf' }];
        rows.push(b.f ? { label: 'filtered', cells: figures(b.f), cls: 'filt' }
                      : { label: 'filtered', span: `no ${key} trades pass the filters`, cls: 'filt empty' });
        rows.push({ label: 'lift', cells: liftCells(obLift(b.u, b.f)), cls: 'lift' });
        return { key, label, from: b.u.from, to: b.u.to, rows };
      });
    },

    /* What the surface ranking is computed on: the filtered trades, and with
     * the split on, ONLY their train part -- in Full view as well. A
     * 452-metric list carrying test correlations is a list to scroll until
     * one survives: selection on test. */
    rankIdx() {
      void this.idxTick;
      const idx = OB_DATA.idx || [];
      if (!this.splitOn() || !OB_DATA.columns) return idx;
      return this.viewTrain() ? idx : obInPeriod(OB_DATA.columns, idx, this.split.cutoff, 'train');
    },

    /* ── filters ───────────────────────────────────────────────────────── */

    /* Bounds and options from THE LOADED LOG, never static defaults: every
     * range slider opens spanning the data's own extent (snapped outward to
     * its step), every checkbox on. */
    initFilters() {
      const cols = OB_DATA.columns || {};
      const opened = (cols.date_opened || []).filter(Boolean);
      const dmin = opened.length ? opened.reduce((a, b) => (a < b ? a : b)) : '';
      const dmax = opened.length ? opened.reduce((a, b) => (a > b ? a : b)) : '';
      this.dateBounds = { min: dmin, max: dmax };
      const ranges = {}, cats = {};
      for (const m of this.filterDefs()) {
        if (m.type === 'range') {
          const r = this.rangeStateFor(m);
          if (r) ranges[m.key] = r;
        } else {
          // A parameter's values and counts come from the WHOLE sweep, never
          // the variant in view: its ticks are the slice ALL returns to, and
          // must survive a visit to one variant unchanged.
          const vals = (m.param && OB_DATA.full ? OB_DATA.full.columns : cols)[m.column] || [];
          const counts = new Map();
          for (const v of vals) counts.set(v, (counts.get(v) || 0) + 1);
          let options;
          if (m.categories) {
            options = m.categories.map(c => ({ value: c.value, label: c.label, count: counts.get(c.value) || 0 }));
          } else {
            options = obDistinct(vals).map(v => ({ value: v, label: String(v), count: counts.get(v) }));
            if (counts.has(null)) options.push({ value: null, label: '(none)', count: counts.get(null) });
          }
          cats[m.key] = { options, selected: options.map(o => o.value) };
        }
      }
      this.filters = { dateFrom: dmin, dateTo: dmax, ranges, cats };
    },

    rangeStateFor(m) {
      const ext = obExtent((OB_DATA.columns || {})[this.metricColumn(m)]);
      if (!ext) return null;
      const min = obSnap(ext.min, m.step, 'floor'), max = obSnap(ext.max, m.step, 'ceil');
      return { min, max, lo: min, hi: max, step: m.step, n: ext.n };
    },

    rangeOf(m) { return this.filters.ranges[m.key] || null; },
    catOf(m) { return this.filters.cats[m.key] || null; },

    dateActive() {
      return !!(this.dateBounds.min && ((this.filters.dateFrom && this.filters.dateFrom > this.dateBounds.min)
        || (this.filters.dateTo && this.filters.dateTo < this.dateBounds.max)));
    },

    isActive(m) {
      // With one variant selected the parameter filters do not apply (their
      // ticks are kept for ALL); they are not "active" and not counted.
      if (m.param && !this.paramFiltersLive()) return false;
      const r = this.rangeOf(m), c = this.catOf(m);
      if (m.type === 'range') return !!r && (r.lo > r.min || r.hi < r.max);
      return !!c && c.selected.length < c.options.length;
    },

    activeCount() {
      return (this.dateActive() ? 1 : 0) + this.filterDefs().filter(m => this.isActive(m)).length
        + this.surfRows.filter(m => this.rowFilterOnPage(m)).length;
    },

    setLo(m, raw) {
      const r = this.rangeOf(m);
      if (!r) return;
      r.lo = Math.min(+raw, r.hi);
      this.onFilterChange();
    },

    setHi(m, raw) {
      const r = this.rangeOf(m);
      if (!r) return;
      r.hi = Math.max(+raw, r.lo);
      this.onFilterChange();
    },

    toggleCat(m, value) {
      const c = this.catOf(m);
      if (!c || (m.param && !this.paramFiltersLive())) return;
      const i = c.selected.findIndex(v => v === value);
      if (i >= 0) c.selected.splice(i, 1); else c.selected.push(value);
      this.onFilterChange();
    },

    setAllCats(m, on) {
      const c = this.catOf(m);
      if (!c || (m.param && !this.paramFiltersLive())) return;
      c.selected = on ? c.options.map(o => o.value) : [];
      this.onFilterChange();
    },

    resetFilter(m) {
      if (m.type === 'range') {
        const r = this.rangeOf(m);
        if (r) { r.lo = r.min; r.hi = r.max; }
      } else {
        this.setAllCats(m, true);
        return;
      }
      this.onFilterChange();
    },

    resetDate() {
      this.filters.dateFrom = this.dateBounds.min;
      this.filters.dateTo = this.dateBounds.max;
      this.onFilterChange();
    },

    resetAllFilters() {
      this.initFilters();
      for (const m of this.surfRows) if (m.rowFilter) { m.rowFilter.lo = m.rowFilter.min; m.rowFilter.hi = m.rowFilter.max; }
      this.onFilterChange();
    },

    setRatioBasis(basis) {
      if (this.ratioBasis === basis) return;
      this.ratioBasis = basis;
      this.computeAutoBins();   // an auto-binned metric with a basis bins its new column
      // A basis switch changes the COLUMN a ratio filter reads, so its bounds
      // come from the new column and any narrowing on the old one is dropped.
      for (const m of this.registry.filter(x => x.basis && x.filter)) {
        const r = this.rangeStateFor(m);
        if (r) this.filters.ranges[m.key] = r; else delete this.filters.ranges[m.key];
      }
      this.onFilterChange();
    },

    activeSpecs() {
      const specs = [];
      if (this.dateActive()) {
        specs.push({ kind: 'date', column: 'date_opened', from: this.filters.dateFrom, to: this.filters.dateTo });
      }
      for (const m of this.filterDefs()) {
        if (!this.isActive(m)) continue;
        if (m.type === 'range') {
          const r = this.rangeOf(m);
          specs.push({ kind: 'range', column: this.metricColumn(m), lo: r.lo, hi: r.hi });
        } else {
          specs.push({ kind: 'set', column: m.column, allowed: new Set(this.catOf(m).selected) });
        }
      }
      // An added row's filter joins the page only in page scope.
      for (const m of this.surfRows) {
        if (this.rowFilterOnPage(m)) specs.push({ kind: 'range', column: m.column, lo: m.rowFilter.lo, hi: m.rowFilter.hi });
      }
      return specs;
    },

    /* Slider input fires continuously; recompute at most once per frame. */
    onFilterChange() {
      if (this._rafPending) return;
      this._rafPending = true;
      const run = () => { this._rafPending = false; this.recompute(); };
      if (typeof requestAnimationFrame === 'function') requestAnimationFrame(run); else run();
    },

    recompute() {
      if (!OB_DATA.columns) return;
      const cols = OB_DATA.columns;
      let idx = obApplyFilters(cols, OB_DATA.n, this.activeSpecs());
      if (this.splitOn()) {
        // The universe and the filtered trades, each cut at the cutoff by
        // entry date. In Train view everything below runs on train alone.
        const cut = this.split.cutoff;
        const uni = obApplyFilters(cols, OB_DATA.n, this.universeSpecs());
        const uTrain = obInPeriod(cols, uni, cut, 'train').length;
        const train = obInPeriod(cols, idx, cut, 'train');
        this.splitCounts = { uTrain, uTest: uni.length - uTrain, fTrain: train.length, fTest: idx.length - train.length };
        if (this.viewFull()) {
          // The panel: unfiltered = the universe, filtered = every filter,
          // each split at the cutoff. Never computed in Train view.
          const perV = !!this.sweep && this.variantSel === 'all';
          const u = this.panelUnfiltered(cols, uni, cut, perV);
          // The filtered trades' per-variant figures, ONE pass per period:
          // the panel's filtered rows and the two parameter grids share it.
          const test = obInPeriod(cols, idx, cut, 'test');
          OB_DATA.splitPer = perV ? { train: obPerVariantStats(cols, train), test: obPerVariantStats(cols, test) } : null;
          this.panel = {
            cutoff: cut, perVariant: perV,
            train: { u: u.train, f: obPanelRow(cols, train, perV, OB_DATA.splitPer && OB_DATA.splitPer.train) },
            test: { u: u.test, f: obPanelRow(cols, test, perV, OB_DATA.splitPer && OB_DATA.splitPer.test) },
          };
        } else {
          this.panel = null;
          OB_DATA.splitPer = null;
        }
        if (this.viewTrain()) idx = train;
      } else {
        this.splitCounts = null;
        this.panel = null;
        OB_DATA.splitPer = null;
      }
      OB_DATA.idx = idx;
      this.idxTick++;
      this.filteredCount = idx.length;
      // ALL over several variants: the scale-dependent figures are the mean
      // of each variant's own (obSummaryStats; see obVariantFigures).
      const per = this.sweep && this.variantSel === 'all' ? obVariantFigures(cols, idx, OB_DATA.sessions) : [];
      const sum = obSummaryStats(cols, idx, per);
      OB_DATA.pooledStats = sum.pooled;
      OB_DATA.vm = sum.vm;
      OB_DATA.per = per;            // every variant with a trade in view, even one alone (the grid)
      this.vk = OB_DATA.vm ? per.length : (per.length || 1);
      this.stats = sum.stats;
      OB_DATA.conc = obConcurrency(cols, idx, OB_DATA.sessions);
      OB_DATA.eq = OB_DATA.vm ? obMeanEquity(cols, idx, OB_DATA.vm) : obEquity(cols, idx);
      // Nothing in view: the cards hide, but a canvas keeps what it last drew
      // -- with the split on that can be FULL-view data under a Train view.
      // Cleared, so no test figure sits in the page even unseen.
      if (this.splitOn() && !idx.length) this.clearTradeCharts();
      this.renderPerformance(OB_DATA.eq);
      this.renderSections(idx);
      this.recomputeCapital();
      this.computeGrid();
    },


    /* ── surface metrics ranking (P6b) ─────────────────────────────────── */

    surfaceForms() {
      const labels = this.surf.formLabels || {};
      // One form toggle for every pane: the forms of all four sections.
      const present = new Set([...(this.surf.catalog || []), ...(this.spx.catalog || [])].map(m => m.form));
      return [{ value: 'all', label: 'All forms' },
              ...Object.keys(labels).filter(f => present.has(f)).map(f => ({ value: f, label: labels[f] })),
              ...[...present].filter(f => !(f in labels)).sort().map(f => ({ value: f, label: f }))];
    },
    surfaceGroups() {
      const fams = new Set((this.surf.catalog || []).map(m => m.family));
      const defs = this.surf.groups || [];
      const groups = defs.map(g => ({ ...g, families: g.families.filter(f => fams.has(f)) })).filter(g => g.families.length);
      const other = [...fams].filter(f => !defs.some(g => g.families.includes(f))).sort();
      if (other.length) groups.push({ ...(this.surf.other || { label: 'Other', color: '#8a8a8a' }), families: other });
      return groups;
    },
    familyCount(f) { return (this.surf.catalog || []).filter(m => m.family === f && (this.surf.form === 'all' || m.form === this.surf.form)).length; },
    familyHidden(f) { return !!this.surf.hidden[f]; },
    toggleFamily(f) {
      this.surf.hidden = { ...this.surf.hidden, [f]: !this.surf.hidden[f] };
      this.renderRanking();
    },
    setSurfMethod(m) { this.surf.method = m; this.renderRanking(); },
    setSurfForm(f) { this.surf.form = f; this.renderRanking(); },

    async loadSurfaceCatalog() {
      if (this.surf.catalog || this.surf.catalogBusy) return;
      this.surf.catalogBusy = true;
      this.surf.catalogError = '';
      try {
        const r = await fetch('/api/oo-backtest/surface/catalog');
        const body = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
        this.surf.catalog = body.metrics;
        this.surf.groups = body.family_groups || [];
        this.surf.other = body.other_group || null;
        this.surf.formLabels = body.form_labels || {};
        this.surf.unitFormats = body.unit_formats || {};
        this.surf.defaultUnitFormat = body.default_unit_format || null;
        this.surf.rowAutoBins = body.row_auto_bins || null;
        this.surf.catalogInfo = { first: body.first_date, last: body.last_date, lookahead: body.lookahead_confirmed };
      } catch (e) {
        console.error('oo-backtest surface catalog', e);
        this.surf.catalogError = `Surface metrics unavailable: ${e.message}`;
      } finally {
        this.surf.catalogBusy = false;
      }
    },

    /* The OI / volume / price catalog. Its failure (no OI_DATABASE_URL, the
     * database down) says so beside the dropdown and leaves the surface
     * metrics working. A refusal from the server is a STATE the page shows,
     * not an error it logs: an unconfigured database is a supported setup.
     * Only a failure to reach the server at all, or a bug, logs. */
    async loadSpxCatalog() {
      if (this.spx.catalog || this.spx.busy) return;
      this.spx.busy = true;
      this.spx.error = '';
      const unavailable = msg => (String(msg).startsWith('OI, volume') ? String(msg)
        : `OI, volume and price metrics unavailable: ${msg}`);
      try {
        const r = await fetch('/api/oo-backtest/spx-metrics/catalog');
        const body = await r.json().catch(() => ({}));
        if (!r.ok) { this.spx.error = unavailable(body.detail || `HTTP ${r.status}`); return; }
        this.spx.catalog = body.metrics;
        this.spx.sections = body.sections || [];
        this.spx.groups = body.family_groups || [];
        this.spx.sources = body.sources || {};
        this.spx.unitFormats = body.unit_formats || {};
        this.spx.defaultUnitFormat = body.default_unit_format || null;
        this.spx.rowAutoBins = body.row_auto_bins || null;
      } catch (e) {
        console.error('oo-backtest spx metrics catalog', e);
        this.spx.error = unavailable(e.message || e);
      } finally {
        this.spx.busy = false;
      }
    },

    /* Metrics the view shows (form + families), from the catalog -- the set
     * common coverage is computed over, available before any ranking. */
    surfViewMetrics() {
      return (this.surf.catalog || []).filter(m => (this.surf.form === 'all' || m.form === this.surf.form)
                                                  && !this.surf.hidden[m.family]);
    },

    surfCoverage() {
      void this.idxTick;
      if (!OB_DATA.columns) return null;
      return obCommonCoverage(OB_DATA.columns.date_opened, this.rankIdx(), this.surfViewMetrics().map(m => m.min_date));
    },

    /* Identifies what a ranking was computed on: the filtered rows and the
     * common-coverage start. A different one now means the chart is stale. */
    surfSignature() {
      void this.idxTick;
      const idx = this.rankIdx();
      let h = 0;
      for (const i of idx) h = (h * 31 + i + 1) % 1000000007;
      const cov = this.surf.common ? (this.surfCoverage() || {}).commonStart : '';
      // The view's rows are numbered from 0 in every variant: without the
      // selection, two variants of equal size would share a signature.
      return `${this.variantSel}:${idx.length}:${h}:${cov || ''}` + (this.splitOn() ? `:train<=${this.split.cutoff}` : '');
    },
    surfStale() { return !!this.surf.result && this.surf.result.sig !== this.surfSignature(); },

    async rankSurface() {
      if (!OB_DATA.columns || this.surf.busy) return;
      await this.loadSurfaceCatalog();
      const cov = this.surfCoverage();
      const from = this.surf.common && cov ? cov.commonStart : null;
      const rIdx = this.rankIdx();
      if (this.splitOn() && !rIdx.length) {
        this.surf.error = 'No filtered trades in the train period to rank.';
        return;
      }
      const body0 = obRankBody(OB_DATA.columns, rIdx, from);
      const trades = body0.pnl;              // one per trade sent (for the counts below)
      const sig = this.surfSignature();
      const beforeEarliest = cov ? obCommonCoverage(OB_DATA.columns.date_opened,
        rIdx.filter(i => !from || (OB_DATA.columns.date_opened[i] || '') >= from),
        (this.surf.catalog || []).map(m => m.min_date)).beforeEarliest : 0;
      this.surf.busy = true;
      this.surf.error = '';
      try {
        const t0 = performance.now();
        const r = await fetch('/api/oo-backtest/surface/rank', {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body0) });
        const body = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
        OB_DATA.rank = body.rows;
        const ns = body.rows.map(x => x.n).filter(n => n > 0);
        this.surf.result = {
          sig, from, sent: trades.length, filtered: rIdx.length, report: body.report,
          beforeCoverage: beforeEarliest, nMin: ns.length ? Math.min(...ns) : 0, nMax: ns.length ? Math.max(...ns) : 0,
          at: new Date().toTimeString().slice(0, 5), ms: Math.round(performance.now() - t0),
          lookahead: body.lookahead_confirmed,
          // Several variants pooled: the same market day is in the sample
          // once per variant, so n -- and every p-value -- is inflated.
          variants: this.splitOn() ? this.variantsIn(rIdx) : (OB_DATA.vm ? OB_DATA.vm.length : 1),
        };
        // On the frame AFTER Alpine's: the chart area is shown by x-show on
        // a frame, and renderRanking sizes the chart from its container. Run
        // on the tick, it raced that frame -- a hidden container measures 0
        // and a ranking of under ~90 bars drew 88 px wide (found when the
        // gates moved to real frames, 2026-10-25).
        this.$nextTick(() => requestAnimationFrame(() => this.renderRanking()));
      } catch (e) {
        console.error('oo-backtest surface rank', e);
        this.surf.error = `Ranking failed: ${e.message}`;
      } finally {
        this.surf.busy = false;
      }
    },

    /* The prominent line: how many of the trades actually count. */
    surfHeadline() {
      const res = this.surf.result;
      if (!res) {
        const cov = this.surfCoverage();
        if (!cov || !cov.earliestStart) return '';
        const n = this.rankIdx().length;
        return `${cov.beforeEarliest.toLocaleString()} of ${n.toLocaleString()} filtered trades entered before the metrics in view start (${cov.earliestStart}) and will have no value`;
      }
      const rep = res.report;
      const noBar = rep.no_bar;
      const other = Math.max(0, noBar - res.beforeCoverage);
      return `${rep.with_bar.toLocaleString()} of ${res.sent.toLocaleString()} trades have a metric bar` +
        (noBar ? ` — ${noBar.toLocaleString()} don't: ${res.beforeCoverage.toLocaleString()} entered before coverage` +
                 (other ? `, ${other.toLocaleString()} with no bar at the entry time (e.g. 09:30)` : '') : '');
    },

    surfSubline() {
      const res = this.surf.result;
      if (!res) return '';
      const parts = [];
      if (res.from) parts.push(`common coverage from ${res.from}: ${res.sent.toLocaleString()} of ${res.filtered.toLocaleString()} filtered trades sent`);
      parts.push(`n per metric ${res.nMin.toLocaleString()}–${res.nMax.toLocaleString()}`);
      parts.push(`${res.report.distinct_entries.toLocaleString()} distinct entries`);
      parts.push(`computed ${res.at} in ${(res.ms / 1000).toFixed(1)}s`);
      return parts.join(' · ');
    },

    surfCommonText() {
      const cov = this.surfCoverage();
      if (!cov || !cov.commonStart) return '';
      const shown = this.surfViewMetrics().length;
      if (cov.commonStart === cov.earliestStart) return `every metric in view starts ${cov.commonStart}; no cost`;
      return `from ${cov.commonStart} (latest start of the ${shown} metrics in view): drops ${cov.dropped.toLocaleString()} ` +
             `of ${(cov.dropped + cov.kept).toLocaleString()} covered trades`;
    },

    toggleCommon() {
      this.surf.common = !this.surf.common;
    },

    surfView() {
      // The rank rows live outside the proxy (OB_DATA.rank); reading
      // surf.result -- replaced on every ranking -- is what makes the footer
      // and the BH warning re-render. Without it both stayed blank on screen
      // while every direct call returned the right text.
      void this.surf.result;
      if (!OB_DATA.rank) return null;
      return obRankView(OB_DATA.rank, { method: this.surf.method, form: this.surf.form,
                                        hidden: new Set(Object.keys(this.surf.hidden).filter(k => this.surf.hidden[k])),
                                        groups: this.surf.groups, other: this.surf.other });
    },

    /* Variants with a trade among idx (1 for a single log or one variant). */
    variantsIn(idx) {
      const v = OB_DATA.columns && OB_DATA.columns.variant;
      if (!this.sweep || this.variantSel !== 'all' || !v) return 1;
      return Math.max(1, new Set(idx.map(i => v[i])).size);
    },

    surfPooled() { return !!this.surf.result && this.surf.result.variants > 1; },

    surfPooledNote() {
      if (!this.surfPooled()) return '';
      return `Significance is not marked: these trades pool ${this.surf.result.variants} variants, and the same ` +
             `market day appears once per variant, which inflates n and every p-value. The correlations stand; ` +
             `the Benjamini-Hochberg line cannot be computed this way. Select one variant to see it.`;
    },

    surfFooter() {
      const v = this.surfView();
      if (!v) return '';
      // Filter gain is a score with no p-value: no BH to report.
      if (this.surf.method === 'filter_gain') {
        return `${v.bars.length} bars by filter gain ($/trade, comparable within this backtest only)` +
               (v.undefinedInView ? ` · ${v.undefinedInView} in view with no score (too few values)` : '') +
               (v.zeroInView ? ` · ${v.zeroInView} in view with no edge cut that helps (filter gain 0)` : '') +
               ' · opacity by n · click a bar to add its section below';
      }
      if (this.surfPooled()) {
        return `${v.bars.length} bars · ${this.surf.result.variants} variants pooled, no significance marked` +
               (v.undefinedInView ? ` · ${v.undefinedInView} in view with no correlation (too few values or constant)` : '') +
               ' · opacity by n · click a bar to add its section below';
      }
      const name = this.surf.method === 'spearman' ? 'Spearman' : 'Pearson';
      const bh = obBhBoundary(v.bars);
      const line = bh.index === null ? 'none in view survive, so no line' : 'left of the dashed line';
      return `${v.bars.length} bars · ${v.survivorsInView} in view survive Benjamini-Hochberg at q ${OB_BH_Q} (${name}; ` +
             `${v.survivorsAll} of ${v.computedAll} computed), ${line}` +
             (v.undefinedInView ? ` · ${v.undefinedInView} in view with no correlation (too few values or constant)` : '') +
             ' · opacity by n · click a bar to add its section below';
    },

    /* The prominent note for bars left of the BH line that do NOT survive.
     * Not noise: metrics sharing a coverage start share an n, so a later-
     * starting form (z-scores) sits systematically at the low end of n and
     * can fail BH at an |r| that passes for a level metric. Said with the
     * forms and the n ranges, so the cause is visible. */
    surfBhWarning() {
      const v = this.surfView();
      if (!v || this.surfPooled()) return '';
      const bh = obBhBoundary(v.bars);
      if (!bh.failLeft) return '';
      const left = v.bars.slice(0, bh.index);
      const fail = left.filter(b => !b.survives), pass = left.filter(b => b.survives);
      const byForm = {};
      for (const b of fail) byForm[b.form] = (byForm[b.form] || 0) + 1;
      const labels = this.surf.formLabels || {};
      const forms = Object.entries(byForm).sort((a, b) => b[1] - a[1])
        .map(([f, k]) => `${k} ${labels[f] || f}`).join(', ');
      const range = bs => {
        const ns = bs.map(b => b.n);
        const lo = Math.min(...ns), hi = Math.max(...ns);
        return lo === hi ? lo.toLocaleString() : `${lo.toLocaleString()}–${hi.toLocaleString()}`;
      };
      const s = fail.length === 1 ? '' : 's';
      return `${fail.length} bar${s} left of the BH line do${fail.length === 1 ? 'es' : ''} NOT survive (${forms}): ` +
             `n ${range(fail)} against ${range(pass)} for the bars that do. A later coverage start means fewer trades, ` +
             `so the same |r| is weaker evidence. To compare like with like, view one form or use Common coverage only.`;
    },

    /* Tooltip text for the ranking's three statistical choices. */
    surfTip(which) {
      const n = this.surfView() ? this.surfView().computedAll : (this.surf.catalog || []).length || null;
      // Coverage starts per form, read from the catalog -- never written in.
      const starts = {};
      for (const m of this.surf.catalog || []) {
        if (m.min_date && (!starts[m.form] || m.min_date < starts[m.form])) starts[m.form] = m.min_date;
      }
      const labels = this.surf.formLabels || {};
      const startText = Object.entries(starts).sort((a, b) => (a[1] < b[1] ? -1 : 1))
        .map(([f, d]) => `${labels[f] || f} from ${d}`).join(', ');
      switch (which) {
        case 'spearman':
          return 'Spearman ρ: correlation of RANKS. Asks whether P/L tends to rise or fall as the metric rises, ' +
                 'whatever the shape of the relationship. One huge winner or an extreme metric value cannot ' +
                 'dominate it. Prefer it when a relationship may be monotone but not a straight line.';
        case 'pearson':
          return 'Pearson r: LINEAR correlation of the raw values — how well a straight line fits P/L against the ' +
                 'metric. A few large-P/L trades or extreme metric values can create or hide it. Where it disagrees ' +
                 'with Spearman, outliers or a curved relationship are usually the reason.';
        case 'bh':
          return `Benjamini-Hochberg false-discovery control at q ${OB_BH_Q}, over every metric computed` +
                 (n ? ` (${n})` : '') + ' — hidden families and other forms still count, because they were tested. ' +
                 'Bars left of the dashed line have an adjusted p below q: of those, about 5% are expected to be ' +
                 'false discoveries' + (n ? `, against ~${Math.round(n * 0.05)} of ${n} looking "significant" by chance at raw p < 0.05` : '') + '. ' +
                 'It is not a cutoff on |r|: the adjusted p also depends on each metric\'s n. The p-values assume ' +
                 'independent trades; trades sharing an entry bar share a value (see distinct bars in the hover).';
        case 'filter_gain':
          return 'Filter gain: how much the AVERAGE P/L PER TRADE rises if a contiguous block at one or both ends of ' +
                 'the metric is not traded -- improvement = removed × (kept avg − removed avg) ÷ all, in $/trade. ' +
                 'Cuts tried: 5–40% from the low end, 5–40% from the high end, 5–20% from each end; never more than ' +
                 '40% removed. A cut falls between two values (tied trades stay together), and only the run of cuts ' +
                 'from the edge inward whose removed block is WORSE than the rest counts. Dollars per trade: it ranks ' +
                 'metrics within THIS backtest; it is not comparable across backtests.';
        case 'common':
          return 'Each metric is correlated over the trades that have a value for it, and metrics start on different ' +
                 'dates' + (startText ? ` (${startText})` : '') + ', so without this a z-score bar and a level ' +
                 'bar describe different periods. Common coverage only sends trades from the latest start among the ' +
                 'metrics in view, so every bar is measured on the same trades — at the cost stated beside it.';
        default:
          return '';
      }
    },

    /* Every pane: the surface (IV) pane and the three below it. */
    renderRanking() {
      this.renderRankingIv();
      for (const sec of this.spxSecs()) this.renderSpxRanking(sec.key);
    },

    renderRankingIv() {
      if (typeof Chart === 'undefined') return;
      const v = this.surfView();
      if (!v) return;
      const cat = new Map((this.surf.catalog || []).map(m => [m.column_name, m]));
      this.drawRankChart({
        v, cat, method: this.surf.method, pooled: this.surfPooled(),
        ids: { chart: 'ob-rank-chart', axis: 'ob-rank-axis', inner: 'ob-rank-inner' }, keys: ['rank', 'rankAxis'],
        unit: m => this.surfUnitFormat(m.units), note: () => null,
      });
    },

    /* One ranking chart. o: v (obRankView), cat (key -> catalog entry), method,
     * pooled, ids {chart, axis, inner}, keys [bar chart, axis chart] in
     * OB_CHARTS, unit(meta) -> display format, note(bar) -> extra hover line
     * or null. A click on a bar adds that metric's section row. */
    drawRankChart(o) {
      const { v, cat, method, pooled } = o;
      const el = document.getElementById(o.ids.chart);
      const axisEl = document.getElementById(o.ids.axis);
      const inner = document.getElementById(o.ids.inner);
      if (!v || !el || !axisEl || !inner) return;
      const fg = method === 'filter_gain';
      const BAR_PX = 12, AXIS_PX = 52;
      inner.style.width = Math.max(inner.parentElement.clientWidth, v.bars.length * BAR_PX + 16) + 'px';
      let yScale, tickFmt;
      if (fg) {
        // Dollars per trade, never negative: zero at the bottom.
        const top = Math.max(1, ...v.bars.map(b => b.value)) * 1.1;
        const mag = Math.pow(10, Math.floor(Math.log10(top)));
        yScale = { min: 0, max: Math.ceil(top / mag) * mag, border: { display: false } };
        tickFmt = x => obMoney(x);
      } else {
        const maxAbs = Math.max(0.05, ...v.bars.map(b => Math.abs(b.value))) * 1.1;
        const lim = Math.ceil(maxAbs * 20) / 20;
        yScale = { min: -lim, max: lim, border: { display: false } };
        tickFmt = x => x.toFixed(2);
      }
      const tipLines = b => {
        const m = cat.get(b.column) || {};
        // Pooled variants: no p, no BH, no tick -- they would be wrong.
        const sig = (p, bh) => (pooled ? '' : ` (p ${obP(p)}, BH ${obP(bh)})`);
        const pr = `Pearson r ${b.pearson === null ? '—' : b.pearson.toFixed(3)}${sig(b.pearson_p, b.pearson_p_bh)}`;
        const sp = `Spearman ρ ${b.spearman === null ? '—' : b.spearman.toFixed(3)}${sig(b.spearman_p, b.spearman_p_bh)}`;
        const note = o.note(b);
        return [...obWrap(m.description, 60), ...(m.formula ? obWrap('= ' + m.formula, 60) : []),
                `n ${b.n.toLocaleString()} · ${b.bars.toLocaleString()} distinct bars · from ${m.min_date || '—'}`,
                ...(fg ? obFgLines(b, o.unit(m)) : []),
                method === 'spearman' ? sp + (b.survives && !pooled ? '  ✓ BH' : '') : sp,
                method === 'pearson' ? pr + (b.survives && !pooled ? '  ✓ BH' : '') : pr,
                ...(fg ? [] : obFgLines(b, o.unit(m))),
                ...(note ? obWrap(note, 60) : []),
                `${b.family} · ${b.form}${b.tenor ? ' · ' + b.tenor : ''}${b.wing ? ' · ' + b.wing : ''}`];
      };
      // The BH boundary: a faint vertical line after the last surviving bar,
      // drawn by a per-chart plugin (no outline on the bars themselves).
      // Filter gain has no p-value, so no line.
      const bh = pooled || fg ? { index: null } : obBhBoundary(v.bars);
      const bhLine = {
        id: 'obBhLine',
        afterDatasetsDraw(chart) {
          if (bh.index === null) return;
          const meta = chart.getDatasetMeta(0);
          const a = meta.data[bh.index - 1], b = meta.data[bh.index];
          if (!a) return;
          const x = b ? (a.x + b.x) / 2 : a.x + a.width;
          const { top, bottom } = chart.chartArea;
          const ctx = chart.ctx;
          ctx.save();
          ctx.strokeStyle = 'rgba(255,255,255,0.28)';
          ctx.lineWidth = 1;
          ctx.setLineDash([3, 3]);
          ctx.beginPath(); ctx.moveTo(x + 0.5, top); ctx.lineTo(x + 0.5, bottom); ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = 'rgba(255,255,255,0.45)';
          ctx.font = '10px sans-serif';
          ctx.fillText(`BH q ${OB_BH_Q}`, x + 4, top + 10);
          ctx.restore();
        },
      };
      const [barKey, axisKey] = o.keys;
      const cfg = {
        type: 'bar',
        plugins: [bhLine],
        data: { labels: v.bars.map(b => b.label || b.column), datasets: [{
          data: v.bars.map(b => b.value),
          backgroundColor: v.bars.map(b => obRgba(b.group.color, b.alpha)),
          borderSkipped: false, barPercentage: 0.8, categoryPercentage: 1.0 }] },
        options: {
          responsive: true, maintainAspectRatio: false, animation: false,
          layout: { padding: { top: 6, bottom: 6 } },
          // Click a bar: add that metric's section row below the ranking.
          onClick: (evt, _els, chart) => {
            const hit = (chart || OB_CHARTS[barKey]).getElementsAtEventForMode(evt, 'nearest', { intersect: true }, false);
            if (hit.length) this.rankClickBar(v, hit[0].index);
          },
          onHover: (evt, els, chart) => { (chart || OB_CHARTS[barKey]).canvas.style.cursor = els.length ? 'pointer' : 'default'; },
          scales: {
            x: { display: false },
            y: { ...yScale, ticks: { display: false }, afterFit: sc => { sc.width = 0; },
                 grid: { color: ctx => (ctx.tick && ctx.tick.value === 0 ? 'rgba(255,255,255,0.35)' : 'rgba(255,255,255,0.05)') } },
          },
          plugins: { legend: { display: false },
                     tooltip: { callbacks: { title: it => v.bars[it[0].dataIndex].label || v.bars[it[0].dataIndex].column,
                                             label: it => tipLines(v.bars[it.dataIndex]) } } },
        },
      };
      // The y axis lives in its own narrow chart OUTSIDE the scroller, so it
      // stays put while the bars scroll. Same scale, padding and no x axis,
      // so the two plot areas share their top and bottom exactly.
      const axisCfg = {
        type: 'bar', data: { labels: [''], datasets: [{ data: [null] }] },
        options: { responsive: true, maintainAspectRatio: false, animation: false,
                   layout: { padding: { top: 6, bottom: 6 } },
                   scales: { x: { display: false },
                             y: { ...yScale, grid: { display: false },
                                  afterFit: sc => { sc.width = AXIS_PX; },
                                  ticks: { color: '#9a9a9a', font: { size: 10 }, callback: tickFmt } } },
                   plugins: { legend: { display: false }, tooltip: { enabled: false } } },
      };
      for (const [key, node, c] of [[barKey, el, cfg], [axisKey, axisEl, axisCfg]]) {
        const ch = OB_CHARTS[key];
        // Plugins are fixed at construction, and the BH line closes over this
        // render's bars: rebuild the bar chart rather than update it.
        if (ch && (ch.canvas !== node || key === barKey)) { ch.destroy(); OB_CHARTS[key] = null; }
        if (OB_CHARTS[key]) { OB_CHARTS[key].data = c.data; OB_CHARTS[key].options = c.options; OB_CHARTS[key].resize(); OB_CHARTS[key].update('none'); }
        else OB_CHARTS[key] = new Chart(node.getContext('2d'), c);
      }
    },

    /* ── the OI / Volume / Price ranking panes (P5) ─────────────────────── */

    /* The three sections, in the server's order, when their catalog loaded. */
    spxSecs() { return this.spx.catalog ? (this.spx.sections || []) : []; },
    spxSecLabel(s) { return ((this.spx.sections || []).find(x => x.key === s) || {}).label || s; },

    /* A section's metrics, shaped like surface catalog rows (column_name =
     * the id) so the shared view and coverage code reads them unchanged. */
    spxSecCatalog(s) {
      return (this.spx.catalog || []).filter(m => (m.sections || []).includes(s))
        .map(m => ({ ...m, column_name: m.id }));
    },
    spxViewMetrics(s) {
      const hidden = this.rk.hidden[s] || {};
      return this.spxSecCatalog(s).filter(m => (this.surf.form === 'all' || m.form === this.surf.form) && !hidden[m.family]);
    },
    spxGroups(s) {
      const fams = new Set(this.spxSecCatalog(s).map(m => m.family));
      const order = ((this.spx.sections || []).find(x => x.key === s) || {}).families || [];
      return (this.spx.groups || []).filter(g => g.families.some(f => fams.has(f)))
        .map(g => ({ ...g, families: g.families.filter(f => fams.has(f)) }))
        .sort((a, b) => order.indexOf(a.families[0]) - order.indexOf(b.families[0]));
    },
    spxFamilyCount(s, f) {
      return this.spxSecCatalog(s).filter(m => m.family === f && (this.surf.form === 'all' || m.form === this.surf.form)).length;
    },
    spxFamilyHidden(s, f) { return !!(this.rk.hidden[s] || {})[f]; },
    toggleSpxFamily(s, f) {
      this.rk.hidden = { ...this.rk.hidden, [s]: { ...(this.rk.hidden[s] || {}), [f]: !this.spxFamilyHidden(s, f) } };
      this.renderSpxRanking(s);
    },
    spxCoverage(s) {
      void this.idxTick;
      if (!OB_DATA.columns) return null;
      return obCommonCoverage(OB_DATA.columns.date_opened, this.rankIdx(), this.spxViewMetrics(s).map(m => m.min_date));
    },
    /* What the pane's ranking was computed on: the shared signature (rows,
     * variant, split) plus THIS section's common-coverage start. */
    spxSig(s) {
      const base = this.surfSignature().split(':').slice(0, 3).join(':');
      const cov = this.surf.common ? (this.spxCoverage(s) || {}).commonStart : '';
      return `${base}:${cov || ''}` + (this.splitOn() ? `:train<=${this.split.cutoff}` : '');
    },
    spxStale(s) {
      const r = this.rk.result;
      return !!r && !!r.sigs && r.sigs[s] !== this.spxSig(s);
    },
    rankStale() { return this.surfStale() || this.spxSecs().some(x => this.spxStale(x.key)); },
    rankBusy() { return this.surf.busy || this.rk.busy; },

    /* ONE button for every pane: the surface ranking and, when their catalog
     * loaded, the three sections -- two requests, side by side. */
    async rankAll() {
      await Promise.all([this.rankSurface(), this.spx.catalog ? this.rankSpx() : null]);
    },

    async rankSpx() {
      if (!OB_DATA.columns || this.rk.busy || !this.spx.catalog) return;
      const rIdx = this.rankIdx();
      if (this.splitOn() && !rIdx.length) {
        this.rk.error = 'No filtered trades in the train period to rank.';
        return;
      }
      // Every filtered trade goes; each section's coverage start travels
      // with it and the server narrows that section alone.
      const body0 = obRankBody(OB_DATA.columns, rIdx, null);
      const from = {}, sigs = {};
      for (const sec of this.spxSecs()) {
        const cov = this.spxCoverage(sec.key);
        from[sec.key] = this.surf.common && cov ? cov.commonStart : null;
        sigs[sec.key] = this.spxSig(sec.key);
      }
      this.rk.busy = true;
      this.rk.error = '';
      try {
        const t0 = performance.now();
        const r = await fetch('/api/oo-backtest/spx-metrics/rank', {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...body0, from }) });
        const body = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
        const secs = {};
        for (const [k, rows] of Object.entries(body.sections || {})) {
          secs[k] = rows.map(x => ({ ...x, column: x.id, label: x.metric }));
        }
        OB_DATA.rankSec = secs;
        const n = {};
        for (const [k, rows] of Object.entries(secs)) {
          const ns = rows.map(x => x.n).filter(x => x > 0);
          n[k] = { min: ns.length ? Math.min(...ns) : 0, max: ns.length ? Math.max(...ns) : 0 };
        }
        this.rk.result = {
          sigs, from, sent: body0.pnl.length, report: body.report, n,
          at: new Date().toTimeString().slice(0, 5), ms: Math.round(performance.now() - t0),
          variants: this.splitOn() ? this.variantsIn(rIdx) : (OB_DATA.vm ? OB_DATA.vm.length : 1),
        };
        this.$nextTick(() => requestAnimationFrame(() => { for (const sec of this.spxSecs()) this.renderSpxRanking(sec.key); }));
      } catch (e) {
        console.error('oo-backtest spx metrics rank', e);
        this.rk.error = `OI / Volume / Price ranking failed: ${e.message}`;
      } finally {
        this.rk.busy = false;
      }
    },

    spxPooled() { return !!this.rk.result && this.rk.result.variants > 1; },

    spxView(s) {
      void this.rk.result;
      const rows = OB_DATA.rankSec && OB_DATA.rankSec[s];
      if (!rows) return null;
      const hidden = this.rk.hidden[s] || {};
      return obRankView(rows, { method: this.surf.method, form: this.surf.form,
                                hidden: new Set(Object.keys(hidden).filter(k => hidden[k])),
                                groups: this.spx.groups, other: { label: 'Other', color: '#8a8a8a' } });
    },

    /* The pane's prominent line: what the trades sent could be measured on. */
    spxHeadline(s) {
      const res = this.rk.result;
      if (!res || !res.n[s]) {
        const cov = this.spxCoverage(s);
        if (!cov || !cov.earliestStart) return '';
        const n = this.rankIdx().length;
        return `${cov.beforeEarliest.toLocaleString()} of ${n.toLocaleString()} filtered trades entered before the ` +
               `${this.spxSecLabel(s)} metrics in view start (${cov.earliestStart}) and will have no value`;
      }
      const from = res.from && res.from[s];
      const srcs = [...new Set(this.spxSecCatalog(s).map(m => m.source))];
      const miss = (res.report.not_present || {});
      const parts = srcs.filter(x => miss[x]).map(x => {
        const src = (this.spx.sources || {})[x] || {};
        return `${miss[x].toLocaleString()} with no ${src.join === 'date' ? 'row for the entry date' : 'bar at the entry time'} ` +
               `in ${src.label || x}`;
      });
      return `${res.n[s].min.toLocaleString()}–${res.n[s].max.toLocaleString()} of ${res.sent.toLocaleString()} trades ` +
             `have a value, per metric` + (from ? ` (only trades from ${from}: common coverage)` : '') +
             (parts.length ? ` — ${parts.join('; ')}` : '');
    },

    spxCommonText(s) {
      const cov = this.spxCoverage(s);
      if (!this.surf.common || !cov || !cov.commonStart) return '';
      if (cov.commonStart === cov.earliestStart) return `every metric in view starts ${cov.commonStart}; no cost`;
      return `common coverage from ${cov.commonStart}: drops ${cov.dropped.toLocaleString()} of ` +
             `${(cov.dropped + cov.kept).toLocaleString()} covered trades`;
    },

    spxFooter(s) {
      const v = this.spxView(s);
      if (!v) return '';
      const rows = (OB_DATA.rankSec || {})[s] || [];
      const tail = (v.undefinedInView ? ` · ${v.undefinedInView} in view with no ${this.surf.method === 'filter_gain' ? 'score (too few values)' : 'correlation (too few values or constant)'}` : '') +
                   (v.zeroInView ? ` · ${v.zeroInView} in view with no edge cut that helps (filter gain 0)` : '') +
                   ' · opacity by n · click a bar to add its section below';
      if (this.surf.method === 'filter_gain') {
        return `${v.bars.length} bars by filter gain ($/trade, comparable within this backtest only)` + tail;
      }
      if (this.spxPooled()) return `${v.bars.length} bars · ${this.rk.result.variants} variants pooled, no significance marked` + tail;
      const name = this.surf.method === 'spearman' ? 'Spearman' : 'Pearson';
      const bh = obBhBoundary(v.bars);
      const line = bh.index === null ? 'none in view survive, so no line' : 'left of the dashed line';
      return `${v.bars.length} bars · ${v.survivorsInView} in view survive Benjamini-Hochberg at q ${OB_BH_Q} (${name}; ` +
             `${v.survivorsAll} of ${v.computedAll} computed — BH over this section's ${rows.length} metrics only), ${line}` + tail;
    },

    /* A metric in two sections (the cross metrics): same r, p and filter
     * gain in both, a different adjusted p -- each section is its own BH
     * family. Said where it is shown. */
    spxCrossNote(s, b) {
      const m = (this.spx.catalog || []).find(x => x.id === b.column);
      const others = ((m && m.sections) || []).filter(x => x !== s).map(x => this.spxSecLabel(x));
      if (!others.length) return null;
      return `Also ranked in ${others.join(', ')}: the same r, p and filter gain there, but its BH-adjusted p differs — ` +
             `each section is its own Benjamini-Hochberg family.`;
    },

    renderSpxRanking(s) {
      if (typeof Chart === 'undefined') return;
      const v = this.spxView(s);
      if (!v) return;
      const cat = new Map(this.spxSecCatalog(s).map(m => [m.id, m]));
      this.drawRankChart({
        v, cat, method: this.surf.method, pooled: this.spxPooled(),
        ids: { chart: `ob-rank-chart-${s}`, axis: `ob-rank-axis-${s}`, inner: `ob-rank-inner-${s}` },
        keys: [`rank_${s}`, `rankAxis_${s}`],
        unit: m => (this.spx.unitFormats || {})[m.units] || this.spx.defaultUnitFormat || { scale: 1, decimals: 4, suffix: '' },
        note: b => this.spxCrossNote(s, b),
      });
    },


    /* ── added surface metric rows (P6c) ───────────────────────────────── */

    /* A metric picked from the ranking (bar click or dropdown) becomes a
     * section row shaped like a registry entry. Its values are fetched ONCE for
     * every trade in the log, stored as a client column (surface__<name>) and
     * scaled to display units; from then on the row is binned, filtered and
     * drawn by the same code as the built-in sections, with no request. A new
     * log refetches each row's values (the old ones belong to other trades). */
    builtinSections() { return this.registry.filter(m => m.section); },
    addedSections() { return this.surfRows; },

    surfUnitFormat(units) {
      return (this.surf.unitFormats || {})[units] || this.surf.defaultUnitFormat || { scale: 1, decimals: 4, suffix: '' };
    },

    surfRowFor(column) { return this.surfRows.find(r => r.surfColumn === column) || null; },

    /* The dropdown: families in legend order, each an optgroup of its metrics. */
    /* "607 metrics" / "12 of 607" / nothing matches, beside the search box. */
    addCount() {
      const total = (this.surf.catalog || []).length + (this.spx.catalog || []).length;
      if (!total) return '';
      const unique = new Set();
      for (const g of this.surfOptionGroups()) for (const o of g.options) unique.add(o.value);
      if (!(this.addQuery || '').trim()) return `${total.toLocaleString()} metrics`;
      return unique.size ? `${unique.size.toLocaleString()} of ${total.toLocaleString()}` : `nothing matches "${this.addQuery.trim()}"`;
    },

    surfOptionGroups() {
      const cat = this.surf.catalog || [];
      const out = [];
      const q = (this.addQuery || '').trim().toLowerCase();
      const hit = (name, desc) => !q || name.toLowerCase().includes(q) || String(desc || '').toLowerCase().includes(q);
      for (const g of this.surfaceGroups()) {
        for (const f of g.families) {
          const ms = cat.filter(m => m.family === f && hit(m.column_name, m.description))
            .sort((a, b) => (a.column_name < b.column_name ? -1 : 1));
          if (!ms.length) continue;
          out.push({ label: `IV · ${f}`, options: ms.map(m => ({
            value: m.column_name, added: !!this.surfRowFor(m.column_name),
            label: `${m.column_name}${m.description ? ' — ' + String(m.description).slice(0, 70) : ''}` })) });
        }
      }
      return out.concat(this.spxOptionGroups());
    },

    /* The OI / Volume / Price metrics for the same dropdown, one optgroup per
     * section and family; a `cross` metric is listed under both OI and
     * Volume (the same id either way). A family in no section: "Other". */
    spxOptionGroups() {
      const cat = this.spx.catalog || [];
      if (!cat.length) return [];
      const out = [];
      const opt = m => ({ value: m.id, added: !!this.surfRowFor(m.id),
                          label: `${m.metric}${m.description ? ' — ' + String(m.description).slice(0, 70) : ''}` });
      const byName = (a, b) => (a.metric < b.metric ? -1 : a.metric > b.metric ? 1 : (a.id < b.id ? -1 : 1));
      const q = (this.addQuery || '').trim().toLowerCase();
      const hit = m => !q || m.metric.toLowerCase().includes(q) || String(m.description || '').toLowerCase().includes(q);
      for (const sec of this.spx.sections) {
        for (const f of sec.families) {
          const ms = cat.filter(m => m.family === f && hit(m)).sort(byName);
          if (ms.length) out.push({ label: `${sec.label} · ${f}`, options: ms.map(opt) });
        }
      }
      const rest = cat.filter(m => !(m.sections || []).length && hit(m)).sort(byName);
      if (rest.length) out.push({ label: 'Other', options: rest.map(opt) });
      return out;
    },

    /* A click on bar `index` of a pane's view (any pane: IV or a section)
     * adds that metric's section row -- its column is the surface name or
     * the "<source>.<metric>" id, which addSurfRow tells apart. */
    rankClickBar(v, index) {
      if (v && v.bars[index]) this.addSurfRow(v.bars[index].column);
    },

    async addSurfRow(column) {
      if (!column || !OB_DATA.columns) return;
      await this.loadSurfaceCatalog();
      const existing = this.surfRowFor(column);
      if (existing) { this.scrollToRow(existing); return; }
      const meta = (this.surf.catalog || []).find(m => m.column_name === column);
      if (!meta) { await this.addSpxRow(column); return; }
      const u = this.surfUnitFormat(meta.units);
      const row = {
        key: `surf_${column}`, label: column, description: meta.description || '', surfColumn: column,
        column: `surface__${column}`, units: meta.units, type: 'range', binning: 'auto',
        auto: this.surf.rowAutoBins || { steps: 'nice', targetBins: 24, pLo: 1, pHi: 99 },
        bins: { edges: null, labels: null, closed: 'left', labelEdge: 'both' }, categories: null,
        hasScatter: true, section: true, filter: false, winRate: false, pane: null, basis: null, series: [],
        format: { decimals: u.decimals, suffix: u.suffix }, scale: u.scale, minDate: meta.min_date,
        family: meta.family, form: meta.form, removable: true, loading: true, error: '', report: null, rowFilter: null,
      };
      this.surfRows = [...this.surfRows, row];
      await this.fetchSurfRow(row.key);
      const added = this.surfRows.find(r => r.key === row.key);
      if (added) this.$nextTick(() => this.scrollToRow(added));
    },

    /* An OI / volume / price metric as an added row: the same registry-shaped
     * section as a surface row, read through /spx-metrics/values. `joinKind`
     * says what a trade is matched to (the entry DATE's row, or the entry
     * BAR), and `presentColumn` holds, per trade, whether that row/bar was
     * found -- these tables have values missing AFTER their data starts (a
     * missing spot, a z-score still warming up at that bar of day), which
     * is neither "before its data starts" nor "no bar". */
    async addSpxRow(id) {
      await this.loadSpxCatalog();
      const meta = (this.spx.catalog || []).find(m => m.id === id);
      if (!meta) { this.surf.error = `Unknown metric ${id}`; return; }
      const u = (this.spx.unitFormats || {})[meta.units] || this.spx.defaultUnitFormat || { scale: 1, decimals: 4, suffix: '' };
      const src = (this.spx.sources || {})[meta.source] || {};
      const auto = { ...(this.spx.rowAutoBins || { steps: 'nice', targetBins: 24, pLo: 1, pHi: 99 }) };
      if (u.integer) auto.integer = true;
      const safe = id.replace(/[^A-Za-z0-9_-]/g, '__');
      const row = {
        key: `spx_${safe}`, label: meta.metric,
        description: [src.label ? `${src.label} table` : '', meta.description || ''].filter(Boolean).join(' — '),
        surfColumn: id, column: `surface__${id}`, presentColumn: `surfpresent__${id}`, spx: true,
        joinKind: meta.join, units: meta.units, type: 'range', binning: 'auto', auto,
        bins: { edges: null, labels: null, closed: 'left', labelEdge: 'both' }, categories: null,
        hasScatter: true, section: true, filter: false, winRate: false, pane: null, basis: null, series: [],
        format: { decimals: u.decimals, suffix: u.suffix }, scale: u.scale, minDate: meta.min_date,
        family: meta.family, form: meta.form, removable: true, loading: true, error: '', report: null, rowFilter: null,
      };
      this.surfRows = [...this.surfRows, row];
      await this.fetchSurfRow(row.key);
      const added = this.surfRows.find(r => r.key === row.key);
      if (added) this.$nextTick(() => this.scrollToRow(added));
    },

    async fetchSurfRow(key) {
      const row = this.surfRows.find(r => r.key === key);
      if (!row || !OB_DATA.columns) return;
      if (row.spx) return this.fetchSpxRow(row);
      const token = OB_DATA.logToken;
      row.loading = true;
      row.error = '';
      // Every trade of the LOAD, every variant: the view is re-sliced from it.
      const cols = (OB_DATA.full || { columns: OB_DATA.columns }).columns;
      // Each DISTINCT entry bar once; the values come back per bar and are
      // given to every trade at that bar.
      const eb = obEntryBars(cols, cols.date_opened.map((_, i) => i));
      try {
        const r = await fetch('/api/oo-backtest/surface/values', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ column: row.surfColumn, bars: eb.bars }) });
        const body = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
        if (token !== OB_DATA.logToken || !this.surfRows.includes(row)) return;   // another log, or removed meanwhile
        if (body.values.length !== eb.bars.length) {
          throw new Error(`server returned ${body.values.length} values for ${eb.bars.length} entry bars`);
        }
        const perBar = body.values.map(v => (v === null || v === undefined ? null : v * row.scale));
        const vals = eb.barOf.map(b => perBar[b]);
        const barTimes = body.bar_times || [];
        const noBarTrades = eb.barOf.reduce((n, b) => n + (barTimes[b] === null || barTimes[b] === undefined ? 1 : 0), 0);
        cols[row.column] = vals;
        this.applyView();
        const inView = OB_DATA.columns[row.column];
        row.report = { withValue: inView.filter(v => v !== null).length, trades: inView.length, noBar: noBarTrades,
                       bars: eb.bars.length };
        this.computeAutoBins();
        this.initRowFilter(row);
      } catch (e) {
        console.error('oo-backtest surface values', e);
        if (token === OB_DATA.logToken) row.error = `Could not fetch ${row.surfColumn}: ${e.message}`;
      } finally {
        if (token === OB_DATA.logToken) {
          row.loading = false;
          this.$nextTick(() => this.recompute());
        }
      }
    },

    async fetchSpxRow(row) {
      const token = OB_DATA.logToken;
      row.loading = true;
      row.error = '';
      // Every trade of the LOAD, every variant: the view is re-sliced from it.
      const cols = (OB_DATA.full || { columns: OB_DATA.columns }).columns;
      const eb = obEntryBars(cols, cols.date_opened.map((_, i) => i));
      try {
        const r = await fetch('/api/oo-backtest/spx-metrics/values', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ id: row.surfColumn, bars: eb.bars }) });
        const body = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
        if (token !== OB_DATA.logToken || !this.surfRows.includes(row)) return;   // another log, or removed meanwhile
        if (body.values.length !== eb.bars.length || (body.present || []).length !== eb.bars.length) {
          throw new Error(`server returned ${body.values.length} values for ${eb.bars.length} entry bars`);
        }
        const perBar = body.values.map(v => (v === null || v === undefined ? null : v * row.scale));
        cols[row.column] = eb.barOf.map(b => perBar[b]);
        cols[row.presentColumn] = eb.barOf.map(b => !!body.present[b]);
        this.applyView();
        const inView = OB_DATA.columns[row.column];
        row.report = { withValue: inView.filter(v => v !== null).length, trades: inView.length, bars: eb.bars.length,
                       ...this.missingCounts(row, Array.from({ length: OB_DATA.n }, (_, i) => i)) };
        this.computeAutoBins();
        this.initRowFilter(row);
      } catch (e) {
        console.error('oo-backtest spx metric values', e);
        if (token === OB_DATA.logToken) row.error = `Could not fetch ${row.label}: ${e.message}`;
      } finally {
        if (token === OB_DATA.logToken) {
          row.loading = false;
          this.$nextTick(() => this.recompute());
        }
      }
    },

    /* Why the trades in idx have no value for an added row: entered before
     * its data starts, no row/bar matched, or matched with no value in it.
     * Only a row with a presence column (an OI / volume / price row) can tell
     * the last two apart; a surface row keeps its two reasons exactly. */
    missingCounts(m, idx) {
      const cols = OB_DATA.columns || {};
      const vals = cols[m.column], dates = cols.date_opened;
      const pres = m.presentColumn ? cols[m.presentColumn] : null;
      let before = 0, noBar = 0, noValue = 0;
      if (!vals) return { before, noBar, noValue };
      for (const i of idx) {
        if (vals[i] !== null && vals[i] !== undefined) continue;
        if (m.minDate && dates[i] && dates[i] < m.minDate) before++;
        else if (pres && pres[i]) noValue++;
        else noBar++;
      }
      return { before, noBar, noValue };
    },

    /* The three reasons in words. A date-joined table's "no bar" is "no row
     * for the entry date". */
    missingWords(m, c) {
      const date = m.joinKind === 'date';
      return [c.before ? `${c.before.toLocaleString()} entered before its data starts (${m.minDate})` : '',
              c.noBar ? `${c.noBar.toLocaleString()} with no ${date ? 'row for the entry date' : 'bar at the entry time'}` : '',
              c.noValue ? `${c.noValue.toLocaleString()} with ${date ? 'a row for the entry date' : 'a bar at the entry time'} but no value in it`
                        : ''].filter(Boolean).join(', ');
    },

    removeSurfRow(m) {
      const wasOnPage = this.rowFilterOnPage(m);
      for (const which of ['avg', 'total', 'win', 'scatter']) {
        const id = this.canvasId(m, which);
        if (OB_CHARTS.sec[id]) { OB_CHARTS.sec[id].destroy(); delete OB_CHARTS.sec[id]; }
      }
      if (OB_DATA.columns) delete OB_DATA.columns[m.column];
      if (OB_DATA.full) delete OB_DATA.full.columns[m.column];
      if (m.presentColumn) {
        if (OB_DATA.columns) delete OB_DATA.columns[m.presentColumn];
        if (OB_DATA.full) delete OB_DATA.full.columns[m.presentColumn];
      }
      this.presentColumns = this.presentColumns.filter(c => c !== m.column && c !== m.presentColumn);
      this.surfRows = this.surfRows.filter(r => r.key !== m.key);
      delete OB_DATA.autoBins[m.key];
      const { [m.key]: _gone, ...rest } = this.sections;
      this.sections = rest;
      if (wasOnPage) this.onFilterChange();
    },

    scrollToRow(m) {
      const el = typeof document !== 'undefined' && document.getElementById && document.getElementById('ob-sec-card-' + m.key);
      if (el && el.scrollIntoView) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    },

    /* What the skipped placeholder says: an added row has no column in the
     * log, only a coverage start the log's trades may all predate. */
    skippedText(m) {
      if (m.removable && m.presentColumn && OB_DATA.columns) {
        // Counted live over the view -- in Train view over the TRAIN trades
        // only (a count over the whole view would show test figures), and
        // after a variant switch over that variant.
        void this.idxTick;
        const all = Array.from({ length: OB_DATA.n }, (_, i) => i);
        const idx = this.viewTrain() ? obInPeriod(OB_DATA.columns, all, this.split.cutoff, 'train') : all;
        const why = this.missingWords(m, this.missingCounts(m, idx));
        return `No ${this.viewTrain() ? 'train trade' : 'trade in this log'} has a value for ${m.label}` + (why ? ` — ${why}` : '');
      }
      if (m.removable) {
        return `No trade in this log has a value for ${m.label}` + (m.minDate ? ` — its data starts ${m.minDate}` : '');
      }
      return 'Skipped — this log has no values in ' + this.metricColumn(m) +
             (this.meta && this.meta.market && !this.meta.market.joined ? ' (market data not joined)' : '');
    },

    columnLabel(m) { return m.param ? `parameter ${m.label}` : m.removable ? m.label : this.metricColumn(m); },


    /* ── per-row filters (P6d) ─────────────────────────────────────────── */

    /* Each added row has its own range filter with a scope:
     *   row   (default) narrows only that row's charts; the page is untouched
     *   page  a filter like the sidebar's: every stat, chart and section, and
     *         any trade WITHOUT a value for the metric is dropped once narrowed.
     * Page scope is the old app's "Filter Scope" trap -- a z-score filter
     * silently discarding every pre-2021 trade -- so its cost is stated while
     * the page scope is selected, before and while it narrows. */
    initRowFilter(row) {
      const prev = row.rowFilter ? row.rowFilter.scope : null;
      row.rowFilter = obRowFilterState((OB_DATA.columns || {})[row.column], this.autoSteps[row.key], prev);
    },

    rowFilterActive(m) { const f = m.rowFilter; return !!f && (f.lo > f.min || f.hi < f.max); },
    rowFilterOnPage(m) { return m.rowFilter && m.rowFilter.scope === 'page' && this.rowFilterActive(m); },

    setRowLo(m, raw) { const f = m.rowFilter; if (!f) return; f.lo = Math.min(+raw, f.hi); this.onFilterChange(); },
    setRowHi(m, raw) { const f = m.rowFilter; if (!f) return; f.hi = Math.max(+raw, f.lo); this.onFilterChange(); },
    resetRowFilter(m) { const f = m.rowFilter; if (!f) return; f.lo = f.min; f.hi = f.max; this.onFilterChange(); },
    setRowScope(m, scope) {
      if (!m.rowFilter || m.rowFilter.scope === scope) return;
      m.rowFilter.scope = scope;
      this.onFilterChange();
    },

    /* The page's filtered rows WITHOUT this row's own filter -- what the
     * row's cost and its row-scope narrowing are measured against. */
    idxWithout(m) {
      const own = m.column;
      const specs = this.activeSpecs().filter(sp => sp.column !== own);
      const idx = obApplyFilters(OB_DATA.columns, OB_DATA.n, specs);
      return this.viewTrain() ? obInPeriod(OB_DATA.columns, idx, this.split.cutoff, 'train') : idx;
    },

    /* What whole-page scope costs through the coverage gap: trades the page
     * would otherwise show that have no value for this metric, split into
     * "entered before its data starts" and "no bar at the entry time". */
    rowScopeCost(m) {
      void this.idxTick;
      if (!m.rowFilter || !OB_DATA.columns || !OB_DATA.columns[m.column]) return null;
      const vals = OB_DATA.columns[m.column], dates = OB_DATA.columns.date_opened;
      const base = this.idxWithout(m);
      if (m.presentColumn) {
        const c = this.missingCounts(m, base);
        return { base: base.length, dropped: c.before + c.noBar + c.noValue, ...c };
      }
      let before = 0, noBar = 0;
      for (const i of base) {
        if (vals[i] !== null && vals[i] !== undefined) continue;
        if (m.minDate && dates[i] && dates[i] < m.minDate) before++; else noBar++;
      }
      return { base: base.length, dropped: before + noBar, before, noBar };
    },

    rowScopeText(m) {
      const c = this.rowScopeCost(m);
      if (!c || m.rowFilter.scope !== 'page') return '';
      const why = m.presentColumn ? this.missingWords(m, c)
        : [c.before ? `${c.before.toLocaleString()} entered before its data starts (${m.minDate})` : '',
           c.noBar ? `${c.noBar.toLocaleString()} with no bar at the entry time` : ''].filter(Boolean).join(', ');
      if (!c.dropped) return 'Whole page: every filtered trade has a value — no coverage cost';
      const verb = this.rowFilterActive(m) ? 'dropping' : 'moving the slider will drop';
      return `Whole page: ${verb} ${c.dropped.toLocaleString()} of ${c.base.toLocaleString()} filtered trades with no value — ${why}`;
    },

    rowFilterText(m) {
      const f = m.rowFilter;
      if (!f) return '';
      const u = m.format && m.format.suffix ? ' ' + m.format.suffix : '';
      const dec = Math.max(m.format.decimals ?? 2, obDecimals(f.step));
      return `${f.lo.toFixed(dec)} – ${f.hi.toFixed(dec)}${u}`;
    },

    /* ── capital per position ──────────────────────────────────────────── */

    /* The entered amount, or null when blank / not a positive number. */
    capital() {
      const raw = String(this.capitalInput ?? '');
      const v = Number(raw.replace(/[$,\s]/g, ''));
      return raw.trim() !== '' && Number.isFinite(v) && v > 0 ? v : null;
    },

    /* Everything capital feeds, and nothing else: no re-filter, no re-bin. */
    recomputeCapital() {
      if (!OB_DATA.columns || !this.stats) return;
      const conc = OB_DATA.conc, cap = this.capital(), vm = OB_DATA.vm;
      this.extra = obSummaryExtra(OB_DATA.columns, OB_DATA.idx, OB_DATA.pooledStats || this.stats, vm, cap,
                                  conc ? conc.peak : 0);
      this.deploy = conc && { peak: vm ? obMeanOf(vm.map(f => f.conc.peak)) : conc.peak,
                              curvePeak: vm ? conc.peak / vm.length : conc.peak,
                              pooled: !!vm, peakDay: conc.peakDay, offSession: conc.offSession,
                              unclosed: conc.unclosed, sameSession: conc.sameSession,
                              counted: conc.counted, days: conc.days.length,
                              hasSessions: OB_DATA.sessions.length > 0 };
      this.renderDeployment();
    },

    /* On commit (change, not every keystroke): a saved strategy keeps it. */
    async commitCapital() {
      const sv = this.meta && this.meta.saved;
      this.capitalMsg = '';
      if (!sv) return;
      const cap = this.capital();
      if (cap === null && String(this.capitalInput ?? '').trim() !== '') {
        this.capitalMsg = 'Not saved — enter a positive dollar amount';
        return;
      }
      try {
        const r = await fetch(`/api/oo-backtest/strategies/${sv.id}/capital`, {
          method: 'PUT', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ capital_per_position: cap }) });
        const body = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
        this.meta = { ...this.meta, saved: { ...sv, capital_per_position: body.strategy.capital_per_position } };
        this.capitalMsg = `Saved with "${sv.name}"`;
      } catch (e) {
        console.error('oo-backtest capital', e);
        this.capitalMsg = `Not saved: ${e.message}`;
      }
    },

    /* NOTES of the loaded saved strategy: edit, then Save or Cancel. Only the
     * notes are written -- no re-parse, and the saved list keeps its order. */
    editNotes() {
      const sv = this.meta && this.meta.saved;
      if (!sv) return;
      this.notesDraft = sv.notes || '';
      this.notesMsg = '';
      this.notesEditing = true;
      this.$nextTick(() => {
        const t = document.querySelector('.ob-notes-edit textarea');
        if (t) t.focus();
      });
    },
    cancelNotes() {
      this.notesEditing = false;
      this.notesMsg = '';
    },
    async commitNotes() {
      const sv = this.meta && this.meta.saved;
      if (!sv || this.notesBusy) return;
      this.notesBusy = true;
      this.notesMsg = '';
      try {
        const r = await fetch(`/api/oo-backtest/strategies/${sv.id}/notes`, {
          method: 'PUT', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ notes: this.notesDraft }) });
        const body = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
        const notes = body.strategy.notes;
        // Both places the page shows them: the loaded strategy, and the
        // saved list the dropdown's note line reads.
        this.meta = { ...this.meta, saved: { ...this.meta.saved, notes } };
        this.savedList = this.savedList.map(x => (x.id === sv.id ? { ...x, notes } : x));
        this.notesEditing = false;
        this.notesMsg = 'Notes saved';
      } catch (e) {
        console.error('oo-backtest notes', e);
        this.notesMsg = `Not saved: ${e.message}`;
      } finally {
        this.notesBusy = false;
      }
    },

    deployTitle() {
      const d = this.deploy;
      if (!d || !d.peak) return '';
      const cap = this.capital();
      if (d.pooled) {
        return this.withPeriod(`mean peak ${d.peak.toFixed(1)} per variant` + (cap ? ` · ${obMoney(d.peak * cap)}` : '') +
               ` (curve ${d.curvePeak.toFixed(1)})`);
      }
      return this.withPeriod(`peak ${d.peak} on ${d.peakDay}` + (cap ? ` · ${obMoney(d.peak * cap)}` : ''));
    },

    deployNote() {
      const d = this.deploy;
      if (!d) return '';
      if (!d.hasSessions) return 'No session list — market data not joined';
      const parts = [];
      // A LOG THAT NEVER HOLDS OVERNIGHT reads as a flat zero line, which
      // looks like a broken pane. It is not: this pane measures capital held
      // THROUGH a close, and an intraday strategy holds none.
      if (d.counted && d.sameSession === d.counted) {
        parts.push(`Every trade opens and closes in one session — nothing is `
                 + `held overnight, so nothing is deployed by this measure `
                 + `(it counts capital still at risk at the close)`);
      } else if (d.sameSession) {
        parts.push(`${d.sameSession} of ${d.counted} trades open and close in `
                 + `one session and are not deployed overnight`);
      }
      if (d.offSession) parts.push(`${d.offSession} trade${d.offSession === 1 ? '' : 's'} open or close on a day with no SPX session`);
      if (d.unclosed) parts.push(`${d.unclosed} trade${d.unclosed === 1 ? '' : 's'} with no exit date, not counted`);
      return parts.join(' · ');
    },

    renderDeployment() {
      if (typeof Chart === 'undefined') return;
      const el = document.getElementById('ob-deploy-chart');
      const conc = OB_DATA.conc;
      if (OB_CHARTS.deploy && OB_CHARTS.deploy.canvas !== el) { OB_CHARTS.deploy.destroy(); OB_CHARTS.deploy = null; }
      if (!el || !conc) return;
      const cap = this.capital();
      // At ALL over several variants: the mean positions per variant.
      const kv = OB_DATA.vm ? OB_DATA.vm.length : 1;
      const pts = conc.days.map((d, k) => ({ x: obDay(d), y: conc.counts[k] / kv, d }));
      const peak = conc.peak / kv;
      const num = y => (kv > 1 ? y.toFixed(1) : String(y));
      // ONE line. The dollar axis is the position axis times capital: both
      // scales are pinned to the same range, so the right one only relabels.
      // A whole-number step from 1-2-5 giving about five ticks, the top rounded
      // up to it; the dollar axis ticks at the same step times capital, so the
      // two sets of labels sit level.
      const step = [1, 2, 5, 10, 20, 50, 100, 200, 500].find(s => peak * 1.05 / s <= 5) || 1000;
      const yMax = Math.max(step, Math.ceil(peak * 1.05 / step) * step);
      const tick = { color: '#9a9a9a', font: { size: 10 } };
      const xr = pts.length ? { min: pts[0].x, max: pts[pts.length - 1].x } : {};
      const cfg = {
        type: 'line',
        data: { datasets: [{ data: pts, stepped: true, borderColor: OB_BLUE, backgroundColor: 'rgba(52,152,219,0.10)',
                             fill: 'origin', borderWidth: 1, pointRadius: 0, pointHitRadius: 6 }] },
        options: {
          responsive: true, maintainAspectRatio: false, animation: false, parsing: false,
          interaction: { mode: 'nearest', axis: 'x', intersect: false },
          scales: {
            x: { type: 'linear', ...xr, grid: { color: 'rgba(255,255,255,0.05)' }, border: { display: false },
                 ticks: { ...tick, maxTicksLimit: 6, callback: v => obIsoDay(v).slice(0, 7) } },
            y: { min: 0, max: yMax, grid: { color: 'rgba(255,255,255,0.05)' }, border: { display: false },
                 ticks: { ...tick, precision: 0, stepSize: step },
                 title: { display: true, text: kv > 1 ? 'positions per variant (mean)' : 'positions', color: '#9a9a9a', font: { size: 10 } } },
            y2: { display: !!cap, position: 'right', min: 0, max: yMax * (cap || 1), grid: { display: false },
                  border: { display: false }, ticks: { ...tick, stepSize: step * (cap || 1), callback: v => obMoney(v) } },
          },
          plugins: { legend: { display: false },
                     tooltip: { callbacks: { title: it => it[0].raw.d,
                                             label: it => `${num(it.raw.y)} open` + (kv > 1 ? ' per variant' : '') + (cap ? ` · ${obMoney(it.raw.y * cap)} deployed` : '') } } },
        },
      };
      if (OB_CHARTS.deploy) { OB_CHARTS.deploy.data = cfg.data; OB_CHARTS.deploy.options = cfg.options; OB_CHARTS.deploy.update('none'); }
      else OB_CHARTS.deploy = new Chart(el.getContext('2d'), cfg);
    },

    fmtVal(m, v) { return obFmt(v, m.format); },

    rangeSummary(m) {
      const r = this.rangeOf(m);
      const t = this.trainCounts(), n = t && t.range[m.key] !== undefined ? t.range[m.key] : (r ? r.n : 0);
      return r ? `${n.toLocaleString()} trades with a value · data ${obFmt(r.min, m.format)} … ${obFmt(r.max, m.format)}` : '';
    },

    /* ── summary stats ─────────────────────────────────────────────────── */

    stat(key) {
      const st = this.stats;
      if (!st) return '—';
      switch (key) {
        case 'num_trades': return st.num_trades.toLocaleString();
        case 'win_pct': return st.win_pct.toFixed(1) + '%';
        case 'avg_days_in_trade': return st.avg_days_in_trade.toFixed(1);
        case 'avg_annual_pnl': return this.extraVal(key) === null ? '—' : obMoney(this.extraVal(key));
        case 'calmar': return this.extraVal(key) === null ? '—' : this.extraVal(key).toFixed(2);
        case 'profit_factor': {
          const v = this.extraVal(key);
          return v === null ? '—' : v === Infinity ? '∞' : v.toFixed(2);
        }
        // Blank, not "—", until a capital amount is entered.
        case 'avg_annual_return_pct':
        case 'avg_pnl_pct': {
          const v = this.extraVal(key);
          return v === null ? (this.capital() === null ? '' : '—') : v.toFixed(2) + '%';
        }
        default: return obMoney(st[key], ['avg_pnl', 'avg_win_pnl', 'avg_loss_pnl'].includes(key) ? 2 : 0);
      }
    },

    statNum(key) {
      if (this.stats && key in this.stats) return this.stats[key];
      const v = this.extraVal(key);
      // Profit factor reads blue at or above 1, pink below.
      if (key === 'profit_factor') return v === null ? 0 : v - 1;
      return v === null ? 0 : v;
    },

    extraVal(key) { return this.extra && this.extra[key] !== undefined ? this.extra[key] : null; },

    /* ── performance charts ────────────────────────────────────────────── */

    maxDDLine() {
      const st = this.stats;
      if (!st || !st.num_trades) return '';
      const eq = OB_DATA.eq || obEquity(OB_DATA.columns, OB_DATA.idx);
      if (this.vk > 1) {
        // Not the same number, and said so: the summary's Max DD is the mean
        // of each variant's deepest point; this curve's deepest point is
        // shallower whenever the variants bottom on different days.
        return `mean of the variants' drawdowns · deepest ${eq.maxDD ? obMoney(eq.maxDD.drawdown) : '—'}` +
               ` · Max DD ${obMoney(st.max_drawdown)} is each variant's deepest, averaged`;
      }
      return eq.maxDD ? `max ${obMoney(eq.maxDD.drawdown)} on ${eq.maxDD.date}` : 'no drawdown';
    },

    cumLine() {
      if (!this.stats) return '';
      return obMoney(this.stats.total_pnl) + (this.vk > 1 ? ` · mean of ${this.vk} variants` : '');
    },

    renderPerformance(eq) {
      if (typeof Chart === 'undefined') return;
      const cumEl = document.getElementById('ob-cum-chart');
      const ddEl = document.getElementById('ob-dd-chart');
      if (!cumEl || !ddEl) return;
      const pts = eq.points;
      const cum = pts.map(p => ({ x: obDay(p.date), y: p.cumulative, p }));
      const dd = pts.map(p => ({ x: obDay(p.date), y: p.drawdown, p }));
      const mark = eq.maxDD ? [{ x: obDay(eq.maxDD.date), y: eq.maxDD.drawdown, p: eq.maxDD }] : [];
      // The cutoff line (OB_CUTOFF_LINE): Full view only.
      OB_DATA.cutoffLine = this.viewFull() ? { date: this.split.cutoff } : null;

      const axis = (money) => ({
        type: 'linear',
        grid: { color: 'rgba(255,255,255,0.05)' },
        border: { display: false },
        ticks: { color: '#9a9a9a', font: { size: 10 }, maxTicksLimit: money ? 6 : 7,
                 callback: money ? (v => obMoney(v)) : (v => obIsoDay(v).slice(0, 7)) },
      });
      // The x axis spans exactly the plotted dates; Chart.js would otherwise
      // round a linear scale out to "nice" values months beyond the data.
      const xr = cum.length ? { min: cum[0].x, max: cum[cum.length - 1].x } : {};
      const base = (tooltipLabel) => ({
        responsive: true, maintainAspectRatio: false, animation: false, parsing: false,
        interaction: { mode: 'nearest', axis: 'x', intersect: false },
        scales: { x: { ...axis(false), ...xr }, y: axis(true) },
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { title: it => it[0].raw.p.date, label: tooltipLabel } },
        },
      });

      const cumData = { datasets: [{
        data: cum, borderColor: OB_BLUE, backgroundColor: 'rgba(52,152,219,0.10)', fill: 'origin',
        borderWidth: 1, pointRadius: 0, pointHitRadius: 6, tension: 0 }] };
      const ddData = { datasets: [
        { data: dd, borderColor: OB_PINK, backgroundColor: 'rgba(232,67,147,0.16)', fill: 'origin',
          borderWidth: 1, pointRadius: 0, pointHitRadius: 6, tension: 0 },
        // The deepest point: a marker with a surface-coloured ring so it reads
        // over the line, and hover-only like the rest.
        { data: mark, type: 'scatter', pointRadius: 5, pointHoverRadius: 6, pointBackgroundColor: OB_PINK,
          pointBorderColor: '#2d2d2d', pointBorderWidth: 2, showLine: false },
      ] };

      if (OB_CHARTS.cum) { OB_CHARTS.cum.data = cumData; Object.assign(OB_CHARTS.cum.options.scales.x, xr); OB_CHARTS.cum.update('none'); }
      else {
        OB_CHARTS.cum = new Chart(cumEl.getContext('2d'), { type: 'line', data: cumData, plugins: [OB_CUTOFF_LINE],
          options: base(c => `Cumulative ${obMoney(c.raw.p.cumulative)} · day ${obMoney(c.raw.p.pnl)}`) });
      }
      if (OB_CHARTS.dd) { OB_CHARTS.dd.data = ddData; Object.assign(OB_CHARTS.dd.options.scales.x, xr); OB_CHARTS.dd.update('none'); }
      else {
        OB_CHARTS.dd = new Chart(ddEl.getContext('2d'), { type: 'line', data: ddData, plugins: [OB_CUTOFF_LINE],
          options: base(c => (c.datasetIndex === 1 ? 'Max drawdown ' : 'Drawdown ') + `${obMoney(c.raw.p.drawdown)}` +
                             (c.raw.p.peak === null ? ' (mean per variant)' : ` · peak ${obMoney(c.raw.p.peak)}`)) });
      }
    },

    /* ── registry-driven views ─────────────────────────────────────────── */

    filterMetrics() { return this.filterDefs(); },

    /* Every filter card, in order: a sweep's parameters first (the slice is
     * the first thing chosen), then the registry's. A parameter is an
     * ordinary categorical filter -- same card, same spec, same reset. */
    filterDefs() { return [...(this.sweep ? this.paramRows : []), ...this.registry.filter(m => m.filter)]; },
    sectionMetrics() { return [...this.paramSections(), ...this.registry.filter(m => m.section), ...this.surfRows]; },

    /* The column a metric reads now: its basis column where it has more than
     * one (the ratios), else its only column. */
    metricColumn(m) { return m.basis ? m.basis[this.ratioBasis] : m.column; },

    hasColumn(m) { return this.presentColumns.includes(this.metricColumn(m)); },

    hasBasisMetrics() { return this.registry.some(m => m.basis); },

    /* Trades in the loaded log that open before a metric's coverage. A range
     * filter drops trades with no value, so filtering on this metric would
     * drop these too -- said before it happens, not discovered after. */
    tradesBeforeCoverage(m) {
      if (!this.loaded || !m.minDate || !OB_DATA.columns) return 0;
      const t = this.trainCounts();
      if (t && t.before[m.key] !== undefined) return t.before[m.key];
      let k = 0;
      for (const d of OB_DATA.columns.date_opened) if (d && d < m.minDate) k++;
      return k;
    },

    coverageNote(m) {
      const k = this.tradesBeforeCoverage(m);
      if (!k) return '';
      const s = k === 1 ? '' : 's';
      return this.isActive(m)
        ? `Data starts ${m.minDate} — this filter is dropping ${k.toLocaleString()} earlier trade${s}`
        : `Data starts ${m.minDate} — filtering on this drops ${k.toLocaleString()} earlier trade${s}`;
    },

    /* The bins a range metric uses now: the registry's fixed spec, or for
     * binning 'auto' the edges built from THIS log (all of it, not the
     * filtered rows -- a filter must not move the edges under the bars). */
    binsFor(m) { return m.binning === 'auto' ? (OB_DATA.autoBins[m.key] || null) : m.bins; },

    computeAutoBins() {
      OB_DATA.autoBins = {};
      const steps = {};
      for (const m of [...this.registry, ...this.surfRows].filter(x => x.binning === 'auto')) {
        const b = obAutoBins((OB_DATA.columns || {})[this.metricColumn(m)], m.auto, m.format);
        if (b) { OB_DATA.autoBins[m.key] = b; steps[m.key] = b.step; }
      }
      this.autoSteps = steps;
    },

    binCount(m) { const b = this.binsFor(m); return b ? b.labels.length : null; },

    binsTitle(m) {
      const b = this.binsFor(m);
      if (!b) return m.type === 'range' ? '' : 'categorical';
      return `${b.labels.length} bins, ${b.closed}-closed` + (b.labelEdge === 'left' ? ', labelled by left edge' : '')
        + (m.binning === 'auto' ? `, auto from this log's p${m.auto.pLo}–p${m.auto.pHi}` : '');
    },

    /* ── metric sections ───────────────────────────────────────────────── */

    /* Three states, each worded differently on screen so none reads as a
     * broken chart:
     *   skipped  the LOG has no values in the column (absent or all null)
     *   nodata   the log has values, but no trade in the current filter does
     *   ready    charts drawn from `sections[key]`
     * Filled by renderSections(); a section recompute never makes a request. */
    sectionState(m) {
      if (!this.loaded) return 'empty';
      if (m.loading) return 'loading';
      if (m.error) return 'error';
      if (!this.hasColumn(m)) return 'skipped';
      const s = this.sections[m.key];
      return s && s.valued ? 'ready' : 'nodata';
    },

    sectionSub(m) {
      const s = this.sections[m.key];
      const col = this.columnLabel(m);
      if (m.removable && m.report && (!s || !s.valued)) {
        const t = this.trainCounts();
        if (t && t.valued[m.key] !== undefined) {
          return this.withPeriod(`${t.valued[m.key].toLocaleString()} of ${t.n.toLocaleString()} train trades have a value`);
        }
        return this.withPeriod(`${m.report.withValue.toLocaleString()} of ${m.report.trades.toLocaleString()} trades in the log have a value`);
      }
      if (!s || !s.valued) return this.withPeriod(col);
      const of = s.valued === this.filteredCount ? '' : ` of ${this.filteredCount.toLocaleString()}`;
      // An auto-binned metric names its step: two logs with different steps
      // are not bar-for-bar comparable, and this is where that shows.
      const auto = m.binning === 'auto' && this.autoSteps[m.key] !== undefined
        ? ` · ${this.stepText(m)} bins (auto)` : '';
      const cover = (m.removable && m.minDate ? ` · data from ${m.minDate}` : '') +
        (m.rowFilter && m.rowFilter.scope === 'row' && this.rowFilterActive(m) ? ' · row filter applied' : '') +
        this.spxMissingSub(m);
      return this.withPeriod(`${col} · ${s.valued.toLocaleString()}${of} trades with a value · ${m.type === 'range' ? `${s.bins} of ${this.binCount(m)} bins filled` : `${s.bins} values`}${auto}${cover}`);
    },

    /* An OI / volume / price row says why the filtered trades without a
     * value have none, so the bar counts add up to something stated. */
    spxMissingSub(m) {
      if (!m.presentColumn || !OB_DATA.idx) return '';
      void this.idxTick;
      const why = this.missingWords(m, this.missingCounts(m, OB_DATA.idx));
      return why ? ` · no value: ${why}` : '';
    },

    stepText(m) {
      const step = this.autoSteps[m.key];
      if (step === undefined) return '';
      if (m.format && typeof m.format === 'object') {
        const t = step.toFixed(Math.max(m.format.decimals ?? 0, obDecimals(step)));
        return m.format.suffix ? `${t} ${m.format.suffix}` : t;
      }
      return obFmt(step, m.format);
    },

    fitText(m) {
      const f = this.sections[m.key] && this.sections[m.key].fit;
      if (!f) return 'no fit (fewer than 3 points, or one x value)';
      // Cents where the slope is small: premium's is well under $1 per $1.
      // An added surface row states the slope per ONE BIN STEP: "per 1 unit"
      // of a metric whose whole range is 0.008 reads as -$22,589.
      const step = this.autoSteps[m.key];
      if (m.format && typeof m.format === 'object' && step) {
        const d = f.slope * step;
        const slope = obMoney(d, Math.abs(d) < 10 ? 2 : 0) + ' per ' + this.stepText(m);
        return f.r === null ? `slope ${slope}` : `r ${f.r.toFixed(3)} · R² ${f.r2.toFixed(3)} · slope ${slope}`;
      }
      const per = m.format === 'pct' ? '1%' : m.format === 'ratio' ? '1.0' : m.format === 'usd' ? '$1' : '1 pt';
      const slope = obMoney(f.slope, Math.abs(f.slope) < 10 ? 2 : 0) + ' per ' + per;
      return f.r === null ? `slope ${slope}` : `r ${f.r.toFixed(3)} · R² ${f.r2.toFixed(3)} · slope ${slope}`;
    },

    canvasId(m, which) { return `ob-sec-${m.key}-${which}`; },

    scatterNote(m) {
      const s = this.sections[m.key];
      if (!s || !s.scatter || s.scatter.stride <= 1) return '';
      const sc = s.scatter;
      return `· ${sc.drawn.toLocaleString()} of ${s.valued.toLocaleString()} points drawn: the ${OB_SCATTER_TAIL} best and ` +
             `${OB_SCATTER_TAIL} worst P/L always, every ${sc.stride}th of the rest; the line fits all`;
    },

    totalTitle(m) { return 'Total P/L by ' + this.binNoun(m) + (this.vk > 1 ? ' · mean per variant' : ''); },

    /* "bin" for a range metric; the category's own name otherwise
     * ("Day of Week" -> "day of week", "P&L by Year" -> "year"). */
    binNoun(m) { return m.type === 'range' ? 'bin' : m.label.replace(/^P&L by /, '').toLowerCase(); },

    renderSections(idx) {
      const sections = {};
      for (const m of this.sectionMetrics()) {
        if (!this.hasColumn(m)) continue;
        const bins = m.type === 'range' ? this.binsFor(m) : null;
        if (m.type === 'range' && !bins) continue;
        // RAW, not the reactive registry entry: obSectionData reads the bins
        // once per trade, and through Alpine's proxy that was over a second
        // of a 240,000-trade recompute. Nothing here writes to them.
        const raw = o => (o && typeof Alpine !== 'undefined' && Alpine.raw ? Alpine.raw(o) : o);
        const mm = { ...raw(m), bins: raw(bins) };
        // A row-scoped filter narrows this section only.
        let rowIdx = idx;
        if (m.rowFilter && m.rowFilter.scope === 'row' && this.rowFilterActive(m)) {
          const vals = OB_DATA.columns[m.column], f = m.rowFilter;
          rowIdx = idx.filter(i => vals[i] !== null && vals[i] >= f.lo && vals[i] <= f.hi);
        }
        const d = obSectionData(OB_DATA.columns, rowIdx, mm, this.metricColumn(m));
        if (m.param) {
          // A parameter value's TOTAL is the mean over the variants holding
          // that value (and a trade in view) -- not over every variant, as a
          // metric bin's is: only those variants can be in this bar.
          const k = new Map();
          for (const f of OB_DATA.per || []) {
            const v = String((OB_DATA.vparams.get(f.id) || {})[m.label]);
            k.set(v, (k.get(v) || 0) + 1);
          }
          for (const r of d.rows) r.k = k.get(r.label) || 1;
        }
        const fit = m.hasScatter ? obOLS(d.xs, d.ys) : null;
        sections[m.key] = { valued: d.valued, bins: d.rows.filter(r => r.count).length, fit };
        // drawSection says what its scatter drew (the sample), for the title.
        if (d.valued) sections[m.key].scatter = this.drawSection(m, d, fit) || null;
      }
      this.sections = sections;
    },

    drawSection(m, d, fit) {
      if (typeof Chart === 'undefined') return;
      // Sign picks the hue; the bin's trade count picks the opacity, so a
      // thin bin recedes without losing its profit/loss colour.
      const maxCount = Math.max(0, ...d.rows.map(r => r.count));
      const signColor = (v, k) => obRgba(v >= 0 ? OB_BLUE : OB_PINK, obBarAlpha(d.rows[k].count, maxCount));
      const grid = { color: 'rgba(255,255,255,0.05)' };
      const tick = { color: '#9a9a9a', font: { size: 10 } };
      const labels = d.rows.map(r => r.label);
      // At ALL over several variants the bin's TOTAL is the mean per variant
      // (it grows with the variant count); its average and win rate pool.
      const kv = this.variantK();
      const kOf = r => r.k || kv;         // a parameter section's bar: its own variants
      const tot = r => (r.total === null ? null : r.total / kOf(r));
      const rowTip = r => [`${r.count.toLocaleString()} trade${r.count === 1 ? '' : 's'}`,
                           `Avg ${obMoney(r.avg, 2)} · Total ${obMoney(tot(r))}` + (kOf(r) > 1 ? ` (mean of ${kOf(r)} variants)` : ''),
                           `Win ${r.win.toFixed(1)}%`];
      const bar = (values, yTick, color) => ({
        type: 'bar',
        data: { labels, datasets: [{ data: values, backgroundColor: values.map((v, k) => (v === null ? 'transparent' : color(v, k))),
                                     borderRadius: 4, borderSkipped: 'start', maxBarThickness: 36 }] },
        options: {
          responsive: true, maintainAspectRatio: false, animation: false,
          scales: {
            x: { grid: { display: false }, border: { display: false },
                 ticks: { ...tick, autoSkip: true, maxRotation: 60, minRotation: 0 } },
            y: { grid, border: { display: false }, ticks: { ...tick, maxTicksLimit: 6, callback: yTick } },
          },
          plugins: { legend: { display: false },
                     tooltip: { callbacks: { title: it => it[0].label, label: it => rowTip(d.rows[it.dataIndex]) } } },
        },
      });
      this.upsertChart(this.canvasId(m, 'avg'), bar(d.rows.map(r => r.avg), v => obMoney(v), signColor));
      this.upsertChart(this.canvasId(m, 'total'), bar(d.rows.map(tot), v => obMoney(v), signColor));
      if (m.winRate) {
        const cfg = bar(d.rows.map(r => r.win), v => v + '%',
                        (v, k) => obRgba(OB_BLUE, obBarAlpha(d.rows[k].count, maxCount)));
        Object.assign(cfg.options.scales.y, { min: 0, max: 100 });
        this.upsertChart(this.canvasId(m, 'win'), cfg);
      }
      if (!m.hasScatter) return;

      const cols = OB_DATA.columns;
      const { pick, stride } = obScatterPick(d.ys);
      // Profit and loss as TWO datasets of one colour each, not one with a
      // colour per point: an indexable colour stops Chart.js sharing point
      // options, and resolving them per point was most of a scatter's cost.
      const pos = [], neg = [];
      const put = k => (d.ys[k] >= 0 ? pos : neg).push({ x: d.xs[k], y: d.ys[k], row: d.rowsIdx[k] });
      if (pick) pick.forEach(put); else for (let k = 0; k < d.xs.length; k++) put(k);

      let lo = Infinity, hi = -Infinity;
      for (const x of d.xs) { if (x < lo) lo = x; if (x > hi) hi = x; }
      const line = fit ? [{ x: lo, y: fit.intercept + fit.slope * lo }, { x: hi, y: fit.intercept + fit.slope * hi }] : [];
      this.upsertChart(this.canvasId(m, 'scatter'), {
        type: 'scatter',
        data: { datasets: [
          { data: pos, pointRadius: 2.5, pointHoverRadius: 5, pointHitRadius: 4, borderWidth: 0,
            pointBackgroundColor: 'rgba(52,152,219,0.55)' },
          { data: neg, pointRadius: 2.5, pointHoverRadius: 5, pointHitRadius: 4, borderWidth: 0,
            pointBackgroundColor: 'rgba(232,67,147,0.55)' },
          { data: line, type: 'line', borderColor: '#e0e0e0', borderWidth: 2, borderDash: [5, 4],
            pointRadius: 0, pointHitRadius: 0, fill: false },
        ] },
        options: {
          responsive: true, maintainAspectRatio: false, animation: false, parsing: false,
          scales: {
            x: { type: 'linear', grid, border: { display: false }, ticks: { ...tick, maxTicksLimit: 7, callback: v => obFmt(v, m.format) } },
            y: { grid, border: { display: false }, ticks: { ...tick, maxTicksLimit: 6, callback: v => obMoney(v) } },
          },
          plugins: { legend: { display: false },
                     tooltip: { filter: it => it.datasetIndex < 2,
                                callbacks: { title: it => cols.date_opened[it[0].raw.row],
                                             label: it => `${m.label} ${obFmt(it.raw.x, m.format)} · P/L ${obMoney(it.raw.y)}` } } },
        },
      });
      return { stride, drawn: pos.length + neg.length };
    },

    /* Create a section chart, or update it in place. A canvas Alpine has
     * replaced is a different element: that chart is destroyed, not updated
     * into a detached node. */
    clearTradeCharts() {
      for (const k of ['cum', 'dd', 'deploy']) if (OB_CHARTS[k]) { OB_CHARTS[k].destroy(); OB_CHARTS[k] = null; }
      for (const [id, ch] of Object.entries(OB_CHARTS.sec)) { ch.destroy(); delete OB_CHARTS.sec[id]; }
    },

    upsertChart(id, cfg) {
      const el = document.getElementById(id);
      const old = OB_CHARTS.sec[id];
      if (old && old.canvas !== el) { old.destroy(); delete OB_CHARTS.sec[id]; }
      if (!el) return;
      const ch = OB_CHARTS.sec[id];
      if (ch) { ch.data = cfg.data; ch.options = cfg.options; ch.update('none'); }
      else OB_CHARTS.sec[id] = new Chart(el.getContext('2d'), cfg);
    },

    /* What the parser dropped or had to decide, said on load rather than left
     * for the numbers to hide. `warn` lines are about trades the stats exclude
     * or fills that may not be trustworthy; the rest say where a field came
     * from when the export's version lacked the preferred one. */
    parseNotes() {
      const n = (this.meta && this.meta.notes) || {};
      const out = [];
      const plural = (k, one, many) => `${k} ${k === 1 ? one : many}`;
      if (n.ignored_dropped) {
        out.push({ warn: false, text: `${plural(n.ignored_dropped, 'trade', 'trades')} marked isIgnored dropped ` +
                                      `(wide bid-ask; the website export leaves them out)` });
      }
      if (n.open_positions) {
        out.push({ warn: true, text: `${plural(n.open_positions, 'position', 'positions')} still open at backtest end, excluded` });
      }
      if ((n.missing_data_at_fill || []).length) {
        out.push({ warn: true, text: `${plural(n.missing_data_at_fill.length, 'trade has', 'trades have')} MissingData on the entry or exit bar — that fill may be stale` });
      }
      if ((n.pnl_mismatch || []).length) {
        out.push({ warn: true, text: `${plural(n.pnl_mismatch.length, 'trade', 'trades')}: pos_realized_pnl ≠ pos_pnl (realized used)` });
      }
      if (n.multi_signal_positions) {
        out.push({ warn: false, text: `${plural(n.multi_signal_positions, 'position', 'positions')} fired several exit signals on the exit bar; resolved by precedence (price > adjustments > time)` });
      }
      if ((n.precedence_vs_order || []).length) {
        out.push({ warn: true, text: `${plural(n.precedence_vs_order.length, 'position', 'positions')}: precedence chose a different reason than the last signal in the file — MesoSim's ordering may have changed` });
      }
      if ((n.pnl_contradicts_reason || []).length) {
        out.push({ warn: true, text: `${plural(n.pnl_contradicts_reason.length, 'trade', 'trades')}: exit reason contradicts P/L (profit target with a loss, or stop with a gain)` });
      }
      if ((n.premium_leg_mismatch || []).length) {
        out.push({ warn: true, text: `${plural(n.premium_leg_mismatch.length, 'trade', 'trades')}: entry_net_premium ≠ sum of entry leg fills` });
      }
      if (n.pnl_field === 'pos_pnl') {
        out.push({ warn: false, text: 'P/L from pos_pnl — this MesoSim version has no realized P/L field' });
      }
      if ((n.premium_field || '').includes('leg fills')) {
        out.push({ warn: false, text: 'Premium summed from entry leg fills — no entry_net_premium in this export' });
      }
      return out;
    },

    /* The export's columns: the log's own, then for each ACTIVE page filter
     * the value it judged each trade on (the column it actually read — the
     * chosen ratio basis, a surface row in page scope), plus the entry bar
     * each index level came from. The same specs as recompute(), so the rows
     * are exactly the trades the page is showing. A date filter or one on a
     * log column (premium, exit reason) adds nothing: it is already there. */
    exportFields() {
      const cols = OB_DATA.columns || {};
      const has = c => (cols[c] || []).some(v => v !== null && v !== undefined);
      const fields = OB_EXPORT_BASE.filter(has).map(c => ({ header: c, column: c }));
      const seen = new Set(fields.map(f => f.column));
      // A sweep's trades carry their variant's parameters, as param_* -- the
      // MCP export's own naming, so a re-upload reads them back.
      if (this.sweep && cols.variant) {
        const byId = new Map(this.sweep.variants.map(v => [v.id, v.params]));
        fields.unshift(...this.sweep.params.map(k => ({ header: `param_${k}`, column: 'variant',
                                                        map: id => (byId.get(id) || {})[k] })));
      }
      const add = f => { if (!seen.has(f.column) && cols[f.column]) { seen.add(f.column); fields.push(f); } };
      for (const m of this.registry.filter(x => x.filter && this.isActive(x))) {
        const column = this.metricColumn(m);
        const basis = m.basis ? (this.ratioBasis === 'close' ? ' (daily close)' : ' (entry)') : '';
        const unit = m.format === 'pct' ? ' (%)' : '';
        const labels = m.type === 'categorical' && m.categories
          ? new Map(m.categories.map(o => [o.value, o.label])) : null;
        add({ header: m.label + basis + unit, column, map: labels ? v => labels.get(v) ?? v : null });
        if (m.basis && this.ratioBasis === 'close') continue;   // a daily close has no entry bar
        for (const s of m.series || []) add({ header: `${s.toUpperCase()} entry bar`, column: `${s}_bar_time` });
      }
      for (const m of this.surfRows.filter(r => this.rowFilterOnPage(r))) {
        const suffix = m.format && m.format.suffix ? ` (${m.format.suffix.trim()})` : '';
        add({ header: m.label + suffix, column: m.column });
      }
      return fields;
    },

    /* The file's text: the filtered trades (OB_DATA.idx, as recompute() left it). */
    exportText() { return obTradeCsv(OB_DATA.columns || {}, OB_DATA.idx || [], this.exportFields()); },

    exportCsv() {
      if (!OB_DATA.columns || !OB_DATA.idx.length) return;
      const csv = this.exportText();
      const name = ((this.meta.saved && this.meta.saved.name) || this.meta.suggested_name || 'trades')
        .replace(/[^\w.-]+/g, '_');
      const tag = this.activeCount() ? `filtered_${OB_DATA.idx.length}` : `all_${OB_DATA.idx.length}`;
      // BOM: Excel otherwise reads a UTF-8 file as the system code page.
      const url = URL.createObjectURL(new Blob(['﻿' + csv], { type: 'text/csv;charset=utf-8' }));
      const a = document.createElement('a');
      a.href = url;
      a.download = `${name}_${tag}.csv`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 0);
    },

    sourceLabel() {
      if (!this.meta) return '';
      return { mesosim_json: 'Mesosim JSON', oo_mcp_csv: 'Option Omega MCP CSV', mixed: 'mixed formats' }[this.meta.source]
        || 'Option Omega CSV';
    },

    loadedLabel() {
      if (!this.meta) return '';
      const name = (this.meta.saved && this.meta.saved.name) || this.meta.suggested_name;
      return `${name} (${this.meta.n.toLocaleString()} trades, ` +
             `${this.meta.date_min} – ${this.meta.date_max})`;
    },

    savedNotes() {
      const out = [];
      const sv = this.meta && this.meta.saved;
      if (sv && !this.hasUploadFile) {
        out.push({ warn: false, text: (sv.variants ? `Saved parameter sweep, ${sv.variants} variants` : 'Saved strategy') +
                                      `, saved ${String(sv.updated_at || '').slice(0, 10)}` });
      }
      const vc = this.meta && this.meta.saved_variants_changed;
      if (vc) {
        out.push({ warn: true, text: `The files now resolve to other variants than when this sweep was saved ` +
                                     `(${vc.when_saved.length} then: ${vc.when_saved.slice(0, 3).join(', ')}${vc.when_saved.length > 3 ? '…' : ''}; ` +
                                     `${vc.now.length} now: ${vc.now.slice(0, 3).join(', ')}${vc.now.length > 3 ? '…' : ''}) — the parser has changed since` });
      }
      const ch = this.meta && this.meta.saved_count_changed;
      if (ch) {
        out.push({ warn: true, text: `Trade count was ${ch.when_saved} when saved and is ${ch.now} now — the parser has changed since` });
      }
      return out;
    },

    /* ── market data: what the join did on this log ───────────────────── */

    /* Said on load, because each of these is invisible in the charts: a 0%
     * entry-time coverage makes every VIX metric a daily-open proxy, and an
     * off-by-one prior close shifts every gap while the page looks normal. */
    marketNotes() {
      const mk = this.meta && this.meta.market;
      if (!mk) return [];
      if (!mk.joined) {
        return [{ warn: true, text: `Market data not joined — ${mk.error || 'unknown reason'}. VIX and gap sections will show as skipped.` }];
      }
      const out = [];
      const e = mk.entry_time || {};
      out.push({
        warn: e.entry_time_found < e.trades,
        text: `Entry time found for ${(e.entry_time_found || 0).toLocaleString()} of ${(e.trades || 0).toLocaleString()} trades` +
              (e.entry_time_fallback_0930 ? ` — ${e.entry_time_fallback_0930} use the 09:30 bar` : ''),
      });
      if (e.before_open) out.push({ warn: true, text: `${e.before_open} entries before 09:30 — no bar that day, VIX levels null` });
      if (e.after_close) out.push({ warn: true, text: `${e.after_close} entries after 16:00 — check the log's time zone` });
      if (mk.trades_without_daily_row) {
        out.push({ warn: true, text: `${mk.trades_without_daily_row} trades open on a date index_ohlc has no session for` });
      }
      // Null levels WITH their reasons: a count alone cannot tell coverage
      // starting later from bars missing inside coverage.
      for (const s of ['vix', 'vix3m', 'vix9d']) {
        const r = mk.null_reasons && mk.null_reasons[s];
        if (r && r.null) {
          out.push({ warn: false, text: `${s.toUpperCase()} level null for ${r.null}: ` +
                     Object.entries(r.reasons).map(([why, n]) => `${n} ${why}`).join('; ') });
        }
      }
      const pushed = Object.entries(mk.entry_bars || {}).filter(([, v]) => v.earlier_than_entry_bar).map(([k, v]) => `${k.toUpperCase()} ${v.earlier_than_entry_bar}`);
      if (pushed.length) out.push({ warn: false, text: `Entry bar was NaN, earlier bar used: ${pushed.join(', ')}` });
      // All-null gaps are what the zero-filled weekends produced for a
      // Monday-only log, with nothing on screen saying so.
      for (const [name, v] of Object.entries(mk.gaps || {})) {
        const total = v.computed + v.null;
        if (v.null) {
          const r = mk.null_reasons && mk.null_reasons[`${name}_gap`];
          const why = r ? ' — ' + Object.entries(r.reasons).map(([k, n]) => `${n} ${k}`).join('; ') : '';
          out.push({ warn: v.null > total * 0.05,
                     text: `${name.toUpperCase()} gap computed for ${v.computed.toLocaleString()} of ${total.toLocaleString()} trades${why}` });
        }
      }
      return out;
    },

    /* ── market-data checks card (main column) ────────────────────────── */

    mk() { return (this.meta && this.meta.market) || {}; },
    hasMarketChecks() { return !!this.mk().null_reasons; },
    nullTrades() {
      const out = [];
      for (const [name, r] of Object.entries(this.mk().null_reasons || {})) {
        for (const t of r.trades || []) out.push({ name, ...t });
      }
      return out;
    },
    diagErrors() { return Object.entries(this.mk().diagnostic_errors || {}).map(([k, v]) => `${k}: ${v}`); },

    /* ── market freshness (read-only) ─────────────────────────────────── */

    marketSummary() {
      if (this.marketLoading) return 'Checking…';
      if (this.marketError) return `Status failed: ${this.marketError}`;
      if (!this.market) return '';
      if (!this.market.ok) return `index_ohlc unavailable — ${this.market.error}`;
      return `index_ohlc through ${this.market.latest_date} ${(this.market.latest_time || '').slice(0, 5)}`;
    },

    marketStale() { return !!(this.market && this.market.ok && this.market.stale); },
    staleText() {
      const m = this.market || {};
      // SESSIONS, not days: a weekend is not the data being late.
      if (m.age_sessions === null || m.age_sessions === undefined) {
        return 'Stale — no valid SPX bar found at all';
      }
      const miss = (m.missed_sessions || []).slice(0, 3).join(', ');
      return `Stale — ${m.age_sessions} completed session`
           + `${m.age_sessions === 1 ? '' : 's'} with no SPX bar `
           + `(limit ${m.stale_after_sessions})`
           + (miss ? `: ${miss}${(m.missed_sessions || []).length > 3 ? ', …' : ''}` : '');
    },

    fallbackLines() {
      const fb = (this.market && this.market.close_fallback) || {};
      return Object.entries(fb).map(([s, v]) =>
        `${s.toUpperCase()}: ${v.early_close_days.length} early-close, ${v.full_session_count} full-session` +
        (v.full_session_count ? ` (e.g. ${v.full_session_sample.slice(0, 3).join(', ')})` : '') +
        (v.no_close_days ? `, ${v.no_close_days} days with no close` : ''));
    },

    fallbackWarn() {
      const fb = (this.market && this.market.close_fallback) || {};
      return Object.values(fb).some(v => v.full_session_count > 0);
    },

    /* How the table measures up against the EXCHANGE CALENDAR.
     *
     * Two questions, reported apart: was the market open, and does this
     * series have usable data on a day it was. The second used to be
     * invisible -- a trading day with no SPX bars read as "not an SPX
     * session", the same as a holiday -- so the missing days are named. */
    sessionLines() {
      const z = this.market && this.market.sessions;
      if (!z) return [];
      const out = [
        `${z.market} calendar: ${z.sessions.toLocaleString()} sessions in range, ` +
          `${z.non_session_days.toLocaleString()} non-session days. Expected bars come ` +
          `from each day's own close; a series may be up to ${z.tolerance} short.`,
      ];
      if (z.artifact_days) {
        out.push(`${z.artifact_days} day(s) carry bars while the market was SHUT` +
          (z.artifacts.length ? `: ${z.artifacts.slice(0, 12).map(a => a.date).join(', ')}` +
                                (z.artifacts.length > 12 ? ', …' : '') : ''));
      }
      for (const [s, v] of Object.entries(z.by_series || {})) {
        let line = `${s.toUpperCase()}: ${v.summary}`;
        if (v.missing_days) {
          // THE DAYS THEMSELVES, because "12 sessions" is a number and
          // "2026-04-08" is something you can go and look at.
          line += ` — no data on ${v.missing.slice(0, 5).map(m => m.date).join(', ')}` +
                  (v.missing.length > 5 ? `, … (${v.missing_days} in all)` : '');
        }
        if (v.worst && v.worst.short && !v.worst.date.startsWith('x')) {
          line += `; worst ${v.worst.bars}/${v.worst.expected} on ${v.worst.date}`;
        }
        if (v.zero_bars_in_sessions || v.nan_bars_in_sessions) {
          line += `; invalid bars in sessions: ${v.zero_bars_in_sessions} zero, ${v.nan_bars_in_sessions} NaN`;
        }
        out.push(line);
      }
      return out;
    },

    coverageLines() {
      const c = (this.market && this.market.coverage) || {};
      return Object.entries(c).map(([s, d]) => `${s.toUpperCase()} from ${d || '—'}`);
    },
  }));
});
