# CLAUDE.md

Durable project knowledge for Claude Code sessions. Other docs at the repo root:
`system_inventory.md` (tables, scripts, endpoints, data flow), `dashboard_tables_to_ui.md`
(table → pane lookup), `DEPLOYMENT_NOTES.md`, `MIGRATION_PRINCIPLES.md`, `NEXT_SESSION.md`.

---

## OO/Mesosim Backtest page (`/oo-backtest`)

Replaces the old Dash/Render backtest app. Code: `app/oo_backtest/` (parsers, `market.py`,
`registry.py`, `payload.py`, `stats.py`, `store.py`), `app/routers/oo_backtest.py`,
`templates/oo_backtest.html`, `static/js/oo_backtest.js`.

Phases: P1 scaffold/parsers/registry (`3c34b28`), P2 market data (`4e509b9`),
P2b saved strategies (`10ec652`), P3 filters/stats/charts (`8e89003`), P4 the ten metric
sections. Remaining: P5 (docs).

**Metric sections (P4).** One card per registry entry with `section: true`: avg and total
P/L by bin, plus P/L vs metric with an OLS line (categorical: no scatter; `winRate` adds a
separate win-rate chart — never a second y-axis). Per-bin values follow
`calculate_bin_stats`, but **range metrics keep empty bins** (deliberately unlike its
`observed=True`) so the axis stays to scale — dropping them put ">40" beside "18–20"; empty
bins draw nothing. **Every bar chart's opacity** (avg, total, win rate, Day of Week) is
`OB_ALPHA_FLOOR + (1 − floor) × (count / largest bin) ^ OB_ALPHA_GAMMA` — 0.12 and 1.0,
named constants for tuning by eye; relative to the chart's largest bin, no absolute
thresholds. Hue stays profit/loss. Both are cosmetic and meant to be easy to revert.

**Binning `fixed` | `auto`** (registry field). Premium is `auto`: the page builds its edges
from the WHOLE loaded log (a filter never moves them) — p1..p99 snapped out to whichever of
$10/$25/$50/$100/$250 gives a bin count nearest 24 (tie → smaller step), outliers in `<lo` /
`≥hi` end buckets (≥ because bins are left-closed). The section header names the step
("$25 bins (auto)"): two logs with different steps are not bar-for-bar comparable. Auto
metrics are excluded from the fixed pd.cut parity; `check_auto_bins` tests them against a
numpy reference instead. Everything else stays `fixed`.

**Parameter sweeps** (in progress, 2026-10-18). Several logs of one strategy
with varied parameters, loaded as ONE trade set — the same client-side
filtering over more rows (75 variants ≈ 240,000 trades), not a new
architecture. Phases: **P1** server (batch parse, variants, isIgnored) —
done; **P2** page (multi-file drop, load report, variant selector, BH
suppression when pooled, surface-rank memory fix) — done; **P3** parameter grid +
per-parameter sections — done; **P4** save/load sweeps (child table of files),
docs — done. **The feature is complete.** Code: `app/oo_backtest/sweep.py`,
`POST /parse-batch`, `POST /strategies/sweep`.
- **Variant source, per file:** `param_*` columns (discovered; one MCP file
  can hold several variants) beat the filename (`dte45`, `dte_45`, `dte=45`;
  keys lower-cased; unread tokens REPORTED per file). A single file's NAME is
  never read — every log ever uploaded would sprout parameters ("v2").
  One file with no `param_*` columns is today's payload plus `sweep: null`.
- **Refused, nothing loaded, the file named:** a different parameter set
  (the majority set is the reference), the same variant twice (`"45"` from a
  column equals `45` from a name), a blank `param_*` cell, the same file
  twice, a batch with no parameters at all. The user's five MesoSim allantis
  exports are refused as one variant (`v=2 · spx=0.35` each — the weekday
  that differs is a bare word): rename them `day=mon` etc.
- **`isIgnored`** (MCP exports keep the wide-bid-ask trades the website's
  CSV omits) is dropped in `parse_csv`, for single files too; counted in
  `parse_notes.ignored_dropped`; a value neither true nor false is refused.
- **The MCP export is a THIRD input format** (`oo_mcp_csv`), camelCase and
  nothing like the website's header — detected by the header
  (`csv_format`: `dateOpened` and no `Date Opened`), both being .csv, and
  mapped by `MCP_COLUMN_MAPPING` onto the same names, never normalised away
  at export. It carries what the website does not:
  `highestProfitPercentage` / `highestLossPercentage` → `highest_profit_pct`
  / `highest_loss_pct` (max favourable / adverse excursion, % of premium, in
  the payload, wanted as metrics later) and `buyingPowerRequired` →
  `margin_req` (the trade's own margin; no statistic uses `margin_req` yet —
  capital is still the typed figure). Its `gap` is mapped to `csv_gap`, NOT
  `gap` (the vendor gap must never sit under our SPX gap heading).
  `daysInTrade` and `underlying` are deliberately unread. A zoned date keeps
  its WRITTEN date. The format travels as `df.attrs["source_format"]` →
  payload/store `source` (`mixed` for a batch of several). **Confirmed by
  the user against a real website export (2026-10-18):** `premiumPerContract`
  ≡ the website's `Premium` — per contract, dollars, positive credit /
  negative debit (both read −705 for one trade), so no conversion and no
  magnitude check (it would only false-alarm); the percentages are WHOLE
  percentages (35, not 0.35); `highestLossPercentage` is negative, bounded
  at 0.
- **Payload:** one int `variant` column (whitelisted) + `sweep: {params,
  values, variants: [{id, params, label, file, n}], files: [report],
  timing}`. Ids follow numeric order (5 < 10 < 45).
- **The 100 s tunnel.** Measured 75 × 3,200 trades through the shipped
  code (`scripts/measure_sweep_parse.py`, read-only, also runnable on the
  VPS): 11–12 s server-side with shared entries, 16–17 s with every variant
  entering at random times (230k distinct entry bars). Before P1 it was ~32 s:
  per-trade `strptime` in the entry join (memoised now), FastAPI's
  `jsonable_encoder` (5.8 s) and GZipMiddleware's level 9 (9.2 s) — the
  parse endpoints now return `json_gzip_response` (level 5; the middleware
  skips an encoded response; `encode_json` is gated byte-identical to
  JSONResponse). The page gzips each part before upload (~3.4 MB for 75;
  ~5 MB as MCP exports, which measure 15–20 s).
  `MAX_BATCH_BYTES` 300 MB uncompressed: ~5 MesoSim JSONs, not 75.
  **`MAX_FILES` 400 is a BACKSTOP, not a measurement** (raised from 200,
  2026-12-05, the user's call, for a 216-file sweep of ~2,200 rows each).
  A load costs per ROW; the byte cap bounds rows but was sized for MesoSim
  JSON and would admit ~1.3M CSV rows, far past anything driven in a
  browser, so the count stays as a second guard. A constant, never a
  setting (a setting is a second place a limit lives, tied to nothing).
- **Settled with the user (2026-10-18) for P2/P3 — every stat that SCALES
  with the number of variants is the MEAN across the selected variants**:
  total P/L, Max DD, Calmar, avg annual P/L, ann ret %, peak deployed; and
  the equity, drawdown and capital-deployed charts at ALL draw the
  mean-per-variant curve, said next to the selector. Scale-free stats (avg
  P/L, win %, profit factor, avg days, avg/max win/loss, avg P/L %) POOL all
  trades, as do the parameter sections and the grid's avg P/L / win rate /
  count. The grid's Max DD / Calmar cells are the mean of each variant's own
  figure — one rule for the summary and the grid. One variant selected = the
  page exactly as today (auto bins and slider ranges from that variant).
- **The Backtest Portfolio refuses a sweep** (P4), saying a single variant
  can be exported and saved as a normal strategy to use it there.
- **P2, the page (done 2026-10-18).** Every upload — one file or many —
  goes to `/parse-batch` as ONE request, each part gzipped in the browser
  (`obGzipFile`, CompressionStream); a refusal changes nothing on the page.
  The sidebar says what each file was read as. **The variant VIEW**:
  `OB_DATA.full` holds every trade, `OB_DATA.columns`/`n` the view — the
  full set at ALL, else one variant's rows SLICED OUT — so with one variant
  selected every other line of the page runs on exactly what that variant's
  file alone would give it (auto bins, slider ranges, date bounds, "Showing
  X of Y"); the UI gate compares the two screen by screen. Filters the user
  narrowed survive a switch, clamped. Surface rows fetch for `full` and
  re-slice. **At ALL** `recompute` builds `obVariantFigures` (per variant:
  rows, obStats, obConcurrency) and the summary's scale-dependent figures,
  the section TOTAL P/L bars, the cumulative curve (pooled / k), the
  drawdown (`obMeanEquity`: the mean of the variants' OWN drawdowns per
  date, carried forward — its trough is shallower than Max DD, the mean of
  each variant's trough, and the title says so) and deployment (pooled
  counts / k; title = mean of the variants' peaks) follow the mean rule;
  k = variants with a trade in view. The five boxes wear a "mean / variant"
  tag (`stat_box(tag_expr=…)`, optional, other pages unaffected).
  **Ranking over pooled variants** marks no significance — no BH line, no
  ✓, no p in the tooltip, a note — decided by `surf.result.variants`, the k
  at ranking time; the signature includes the variant, since every view's
  rows are numbered from 0. Export CSV leads with `param_*` columns.
  **Saving a multi-file sweep is P4**: no Save box, a note (a single MCP
  file holding several variants saves as usual — its param_* columns come
  back on reload).
- **Speed at 240,000 trades** (measured in Edge over CDP): the calculations
  were never the problem (filter 3 ms, stats 10 ms); the sections were —
  19.6 s per recompute, now 0.26–0.46 s at ALL, 29 ms for one variant, and a
  single log 62–78 ms (was 181–230). Three causes: (1) every scatter point
  drawn, 16 s — now at most `OB_SCATTER_MAX` 5,000, every k-th in trade
  order above that, the line fitted to all, the title says "every Nth of M";
  and profit/loss are TWO single-colour datasets, because an indexable
  per-point colour stops Chart.js sharing point options; (2) `obSectionData`
  built a string key per trade per section (Map of `extra + ':' + key`) —
  now an array plus a Map keyed String(v), identical output, parity gate
  green; (3) **the section metric was the reactive registry entry**, so
  every bin lookup went through Alpine's proxy — `renderSections` passes
  `Alpine.raw` copies. Any per-trade loop over a registry object needs the
  raw object.
- **P3: the parameter grid and parameter sections (done 2026-10-18).** Both
  show at ALL only (one variant has nothing to compare). The GRID
  (`obParamGrid`, a DOM table): one parameter across, one down or "(none)",
  choosing the other parameter across swaps them; metrics avg P/L, total P/L,
  win rate, Max DD, Calmar, trade count. A cell is every variant sharing its
  pair of values, across all values of the parameters on no axis (the note
  under it says which, with counts); avg/win/count POOL its trades, total/
  Max DD/Calmar are the MEAN OF EACH VARIANT'S OWN figure — the summary's
  rule. A combination no variant has is blank; one the filters emptied reads
  "—". Shade: hue by sign (win rate and count always blue), opacity by
  MAGNITUDE — |value| against the largest |value| in the grid, from the
  bars' floor (`obGridAlpha`). The first spec was opacity by trade count;
  in a balanced sweep every cell has the same count, so it showed nothing
  (the user's call, 2026-10-18: magnitude, grid only — the bar charts keep
  opacity by n). A THIN cell — under `OB_GRID_THIN` (50%) of the median
  non-empty cell's TRADES PER VARIANT (pooled ÷ variants with trades) —
  gets a dashed outline, never opacity (which now means magnitude); the
  note gives the threshold, the median and the count. **Per variant since
  2026-12-05** (the user's call): pooled, a combination built fewer times
  (the user's net-delta values come from 2, 2, 3, 2, 2, 1 (long, short)
  pairs) read as thin — the sweep's design, nothing about the filters.
  **Under each cell: the variants with trades and their DISTINCT entry
  days**, not the pooled trades (variants trading the same days repeat
  them; the pooled count is in the hover, named as pooled). Days are a
  per-variant bitset over the column set's distinct dates
  (`obDayIndex`/`obDayBits`), ORed per cell. **Each box's note says "N of M
  combinations run"** over its ticked axis values; a never-run combination
  is a BLANK cell ("no variant has this combination"), a run one the
  filters emptied is "—". **"In grids" checkboxes** (one per parameter,
  display only, reset per load) choose which parameters PAIR UP — collinear
  ones (long / short / net delta) otherwise add mostly-blank grids; an
  unticked parameter is still pooled across, and under two ticked the card
  says so. No automatic skipping of sparse pairs, by decision (a threshold
  would decide what the user sees). The "Trade count" grid METRIC is still
  the pooled count.
  PARAMETER SECTIONS: each parameter is a
  per-trade column `param__<name>` (built once from the variant table on the
  full set) and a registry-shaped categorical entry (`paramRows`) drawn by
  the ordinary section code, no scatter, win rate on. A value's TOTAL is the
  mean over the variants HOLDING that value (`r.k`), unlike a metric bin's,
  where every variant could have traded. The UI gate holds every cell of a
  2- and a 3-parameter sweep to stats.py per variant file, with and without
  a filter, and fails when a cell's total is summed instead of averaged.
- **EVERY PAIR AT ONCE (2026-10-27; the user's ask).** The grid's Across /
  Down selectors are gone: one box per unordered parameter pair (N-choose-2;
  `obParamPairs`, in `sweep.params` order, first across, second down —
  stable under filters, variants and view). Boxes take their tables' natural
  width in a wrapping flex row — no breakpoints. Full view: each box holds the
  train and test pivots (N-choose-2 boxes in both views, not double). ONE
  colour scale across every grid and both periods — a pair averaging over
  more hidden variants looks paler, which is the point (it carries less of
  the variation), so never normalise per grid; the THIN outline stays per
  pivot (each grid's own median). A parameter with one ticked value still
  has its grids (one row / column); none ticked says so in the box; a
  one-parameter sweep has no grid. The per-variant figures are built once
  per recompute and every pair regroups them: three pairs cost 0.9 ms
  against one pair's 0.4 ms at 108 variants / 345,600 trades (the figures
  themselves, ~134 ms there, already existed for the Summary). Gate:
  `check_oo_sweep_ui` — 1 / 3 / 0 pairs, every cell of every grid vs
  stats.py, the scale from the page's own cell colours, per-grid thin on a
  16-variant fixture where per-grid and global medians disagree, order
  stable; planted faults (per-grid normalisation, a missing pair, order
  from the filter state, a global median) each fail it. Since 2026-12-05
  also an UNBALANCED 10-variant fixture (long=1 built with four shorts,
  long=2 with one): coverage notes, blank never-run cells, variants · days
  under every cell, per-variant THIN where the pooled rule would flag, the
  "in grids" toggle; planted pooled THIN, pooled trades under the cell, no
  coverage note and an ignored toggle each fail it. It also found the
  sidebar filter cards' teardown trap (`catOf(m).options` read on a dying
  card when a sweep with other parameters loads) — guarded.
  **Header bands (2026-10-27, option 2 of `axis-labels-mock.html`):** a
  column band naming the column parameter over exactly the data columns, on
  each pivot; one rotated row band per box beside exactly the data rows (in
  Full view the test rows sit level with it, so it serves both); `#2b2b2b`
  ground, accent text, 9.5px uppercase — the one rotated text on the page,
  approved. The corner cell is empty. The gate checks names (column band =
  column parameter), spans and measured edges; swapped or mis-spanned bands
  fail it.
- **THE FACET OVERLAY (2026-12-06; the user's ask).** *Expand* on the
  Parameter grid card (three or more parameters): one pair's heatmap once per
  value of a third, full viewport, `x-if` — closed it costs no height (the
  user's first requirement). It regroups `OB_DATA.per` through `obParamGrid` /
  `gridBuild`: no second copy of the filters, and the metric IS the card's
  `gridMetric`. Settled: ONE colour scale over every facet, never moved by the
  slider; **facets never move** (no sorting; columns sized over all six
  metrics so changing metric does not re-wrap); text-sorted by the parameter's
  own order (a label that sorts badly is relabelled upstream, never worked
  around); headers say the value only, no counts; a single MINIMUM threshold,
  no direction toggle; a failing cell drops to opacity .07, **not a grey
  fill** (Max DD's passing cells are its palest) and loses its THIN outline;
  the threshold compares the value AS DISPLAYED. **Train only with the split
  on, Full view included** — picking by threshold is selection. Esc, × or a
  click in the 24px margin closes it.
  **The SECOND facet (2026-12-08):** "and per", `facet.g`, four or more
  parameters, off by default (off = the one-facet view unchanged). On, the
  first facet parameter runs across and the second down, at fixed grid places
  (it scrolls, never wraps); headers name parameter and value (the user's
  sketch), each once; a never-run combination keeps its place, blank, at full
  size; the hover names both. A cell then pools only the parameters on none of
  the four selectors. **No cap on facets, either view (the user's call; the
  old 24 is gone)** — what it costs is CELLS (blank ones included) and, past
  a few hundred, facets. Measured in headless Edge, no GPU, open / one drag
  step: 540 cells (15 × 6×6) 0.4 s / 32 ms; 1,440 0.9 s / 94 ms; 3,600
  (100 × 6×6) 2.7 s / 254 ms; 7,200 5.9 s / 0.6 s; 12,960 12 s / 1.2 s;
  28,800 throws (`Math.max(...)` over every figure).
  **Alpine will not run one job twice in a flush**: a cell's class effect,
  queued by the threshold, ran on the OLD x-for item and was not re-run when
  the item changed, so cells stayed dimmed after a metric change. Hence the
  generation in each box's key, and ONE `x-effect` for the slider's min / max
  / value. Gate: `check_oo_sweep_ui`.
- **Parameter FILTERS (2026-10-19).** The middle ground between one
  variant and ALL: each parameter is an ordinary categorical filter card
  (`paramRows` have `filter: true`; `filterDefs()` = parameters first, then
  the registry — every filter loop goes through it), so it narrows
  everything, counts as active and clears with "reset all filters". Its
  options and counts come from the FULL sweep, never the view. **Agreed
  interaction:** the parameter filters decide which variants exist; the
  selector chooses among them ("ALL — 15 of 90 variants (parameter
  filters)", listing only survivors). Picking one variant greys the cards
  (`paramFiltersLive()` false: they neither apply nor count) and KEEPS their
  ticks, so ALL returns to the same slice and an excluded variant can never
  be picked. The mean-per-variant figures already average only variants
  with trades in view, i.e. the survivors; one survivor drops the tags and
  restores BH, because both key off the variants in VIEW, not the selector.
  The grid lists only TICKED values on each axis (pt filtered to 75 → one
  column), and its note counts the hidden parameters' ticked values. The UI
  gate holds the slice to stats.py and fails when the grid stops collapsing.
- **Regression in 43312b4, fixed the next day: Day of Week and Exit Reason
  were DISABLED for good** — at ALL, with a variant picked, and on plain
  single logs. The checkbox bound `:disabled="m.param && !paramFiltersLive()"`;
  for a registry card `m.param` is undefined, so the expression is
  `undefined`, and **Alpine 3.14 SETS a boolean attribute for `undefined`**
  (the `:class` object treated the same value as off, so nothing looked
  greyed). Now `paramLocked(m)`, which always returns a boolean. **Any
  boolean-attribute binding (`:disabled`, `:checked`, `:selected`…) must
  evaluate to a real boolean — `!!` it.** 120 clicked assertions passed
  with the bug live, because every one drove those filters by calling
  `toggleCat`; the gate now CLICKS Day of Week and Exit Reason (enabled,
  narrows, counts, restores) at ALL, with a variant picked, with a
  parameter slice and on a single log, and asserts only the sweep-parameter
  cards grey out. Planted back, the bug fails 8 of them.
- **P4: a sweep saves as ONE strategy (done 2026-10-18).** The row in
  `oo_backtest_strategies` gains `sweep` (JSONB: params, variants, each
  file's reading — recorded at save, minus timing) and its files live in
  `oo_backtest_strategy_files` (FK ON DELETE CASCADE, upload order, each
  gzipped with its sha). The row's `file_gz` is an empty gzip and its
  `file_sha256` the MANIFEST hash (names + shas in order), so `same_file_as`
  still finds a duplicate sweep and a load checks the set is complete.
  `list_strategies` returns `variants` (NULL for a single log).
  `POST /strategies/sweep` takes the same gzipped parts as /parse-batch and
  decides the variants with the same `parse_batch` (so it refuses exactly as
  an upload does); one file is refused there (save it normally). A load
  re-parses every file through `analyze_batch` — the recorded list is only
  COMPARED (`saved_variants_changed`, said in the sidebar), never trusted
  over the files — and returns ALL selected. A changed or missing file is a
  500 naming it, not a smaller sweep. Saving a single file over a sweep's
  name removes its files and its `sweep`. `load_strategy_file` raises
  `SweepStrategy` for a sweep: the OO load handles it; the PORTFOLIO
  refuses — marked "(not for portfolios)" in its list, refused on Add with
  the way round it (re-export that variant from Option Omega, or re-run it
  through the MCP API, and save it as a normal strategy), and the same words
  from `/load` for a profile that names one. The first wording said "export
  that variant", which pointed at this page's Export CSV — a dead end (see
  below). **No one-click "save this variant"**, by decision: the user would
  rather have a fresh single-variant log. **No parse cache for sweep files**
  (CSVs parse in ~35 ms each), by decision — the user does not save MesoSim
  sweeps; revisit if that changes. Gates: `check_saved_sweeps` in
  check_oo_market_sql drives the real endpoints on the temp Postgres;
  check_oo_sweep_ui clicks Save and the saved-load; check_portfolio_ui the
  refusal.
- **Scatter tails (2026-10-18, the user's ask).** Above `OB_SCATTER_MAX`
  the sample ALWAYS holds the `OB_SCATTER_TAIL` (200) highest and lowest
  P/L, then every k-th of the rest up to the cap (`obScatterPick`; edges by
  quickselect, `obKth` — a full sort was 40 ms a scatter; ties at an edge
  filled in trade order). Outlier hunting is half of why a scatter is read;
  a 2% stride missed nearly every extreme. The title says so. No custom
  canvas renderer, by decision.
- **The VPS load time (2026-10-18).** The user's VPS timings at P2: 75 MCP
  files, shared entries, 45 s server-side (join + payload 32 s); random
  entries 53 s; plus ~5 MB each way. The hypothesis was a per-trade SQL
  lookup — it was not: `ENTRY_BAR_SQL` always ran once per DISTINCT (date,
  time) (3,167 keys, 0.08 s). The repetition was in PYTHON, per trade,
  over values that belong to the day or the bar. Now computed once per
  distinct date / bar / value and broadcast: `apply_market` (factorize +
  `_broadcast`, assigning a plain list so pandas infers the same dtype),
  `entry_dates`, `entry_bar_requests`' counts, `entry_bar_report` (distinct
  pairs), `null_reasons` (null rows only), `trades_to_payload` (numeric
  columns vectorised in `_numbers`, dates/text factorised, the FRAME
  reordered before conversion), `sweep.combine`, the CSV read ONCE (the
  separator from the header line; it used to read every file twice), the
  calendar (`_sched` slices one 1990..+2y schedule built once per process,
  vectorised; 300 random spans equal a direct build), and **orjson** for
  the response (0.24 s vs 2.3 s for 85 MB; requirements, SOFT — without it
  the stdlib encodes, slower, with a warning). **Verified byte-identical**:
  payloads from the old and new code on one database (75 MCP files, 20
  random-entry files, a tab-separated file of awkward times/dates, the real
  MesoSim fixture) differ only in the rollup's own build time. Locally the
  server side went 22.6 s → 6.9 s (3.3×); the VPS number is the user's to
  measure. `measure_sweep_parse.py` prints data-gap warnings in their own
  block AFTER the timings and ends PASS/OVER against `--budget` (20 s),
  exit 1 when over — the known 2026 ingestion gaps must not mask a timing
  regression.
- **Surface requests carry DISTINCT ENTRY BARS (2026-10-19).** A surface
  value depends on the entry (date, time) alone, so the page sends each bar
  once (`obEntryBars`, in backtest_core.js, used by the OO page and the
  portfolio): `/surface/values` `{column, bars}` answers per bar and the page
  maps back to trades (and counts no-bar per TRADE itself);
  `/surface/rank` `{bars, bar_of, pnl}` — P/L stays per trade. Both still
  accept the old `trades` form. A 90-variant sweep's 288,498 trades failed
  at the old cap, **20,000 TRADES**, which no gate reached (every check ran
  below it). Bars do not grow with variants (gate: 30 and 90 variants send
  the same count). **The caps, each from what it protects** (measured on a
  synthetic 85,800-bar × 452-metric table): `MAX_VALUE_BARS` 250,000 — one
  column of 85,800 bars looks up in 0.61 s; the bound is request size
  (~28 B a bar, ~7 MB). `MAX_RANK_BARS` 100,000 — memory: the bar matrix
  (3.6 KB a bar) plus the stats' blocks, 195 MB at 3,400 bars, 537 MB at
  83,000, ~630 MB at 100,000; the query is now CHUNKED
  (`QUERY_CHUNK_BARS` 2,000, `bars_matrix`) because fetched whole the driver
  held ~19 KB a bar of Python floats (424 MB at 22,000, ~1.6 GB at 86,000).
  `MAX_RANK_TRADES` 600,000 — TIME: stats scale with trades, not bars
  (10.7 s at 300,000, 22.3 s at 600,000). Messages name what they count.
  **Raised from 400,000 on 2026-12-05** (the user's call) to rank a
  216-variant sweep (478,768 trades, ~2,217 bars) at ALL and compare its
  top ten with ONE variant's — an experiment on whether pooling the same
  days 216 times changes the order. **Do not change the ranking maths,
  weighting or de-duplication for it**; the user will ask if they want a
  change after seeing the result. The worst case (100,000 bars AND 600,000
  trades) is now an estimated ~38 s here, ~65 s on the VPS, never run end
  to end.
  Gate: `check_surface_sweep_scale` (check_oo_market_sql) posts the page's
  own obEntryBars output for 288,540 trades to both routes, compares with
  the per-trade form, and trips every cap.
- **Surface ranking memory.** `/surface/rank` no longer builds trades × 452
  (~870 MB at 240k): `entry_matrix_gathered` returns the distinct bars +
  a per-trade index, `correlations_gathered` materialises at most
  `BLOCK_CELLS` (4M) cells at a time and ranks for Spearman from the
  distinct values weighted by trade count (`_ranks_by_count`: the same
  average ranks as rankdata on the trades). 240k × 452: 174 MB peak, 6.6 s.
  Bit-identical to the old path below the block size (the rank array is
  made column-major, as rankdata returns it — numpy's summation order
  follows the layout, and a C-ordered copy differed in the 16th digit).

**Train / Test split** (in progress, 2026-10-25). Choose a filter threshold
on the early period only, then see what the same filter does to a later
period never looked at. Phases: **P0** gates (crash/skip honesty, the
off-state recording) — done; **P1** split mechanics, the Train/Full view
through Summary, sections, ranking (train only) — done; **P2** the Train vs
Test panel — done; **P3** the cutoff line + the test pivot beside the parameter
grid — done; **P4** saving cutoff + Split on/off — done. The feature is
complete. The portfolio page is out of scope, by decision.
- **Split OFF is the page as it was** — `check_oo_offstate` holds it to a
  recording made at 8f996e8 (DOM, charts, figures, export, requests); the
  sidebar card (`data-gate-exclude="train-test-card"`) holds only Off/On.
  Everything new in the main column is inside `x-if` (renders nothing) or an
  expression that returns the old text when off.
- **The mechanism is ONE restriction in `recompute()`**: Train view
  intersects the filtered rows with entry date ≤ cutoff, so every consumer
  of `OB_DATA.idx` (stats, curves, sections, deployment, grid, parameter
  sections, export) follows. Bin edges and slider extents stay from the
  whole log (the user's decision: Train and Full histograms must stay
  bar-for-bar comparable). Universe = date range + variant selection
  (parameter filters); metric filters are what is tested.
- **Counts over the whole VIEW leak test counts** — the status "of Y",
  filter-option counts, "N trades with a value", coverage notes, an added
  row's report, the row-scope cost, a variant's "(N trades)". In Train view
  each comes from `trainCounts()` (cached per cutoff/variant/log/columns);
  off, each returns exactly its old value. **A new count over all rows must
  go through it**, or Train view shows a test figure.
- **Not train-restricted, knowingly**: the Data source card and the topbar
  label describe the FILE (its total trades, its date range, the load
  report, market checks), and the date-range bounds are the log's.
- **The ranking is train-only whenever the split is on, Full view
  included** (`rankIdx()`), says "ranked on train only", and switching view
  does not stale it. A test column in the 452-row list would be selection on
  test.
- **With nothing in view and the split on, the trade charts are destroyed**
  (`clearTradeCharts`): a hidden canvas kept FULL-view data under Train.
- Default cutoff: the entry date nearest 70% of the loaded log's entry span
  (`obDefaultCutoff`, every variant), computed once on load; the date range,
  filters and variant never move it. A malformed typed date is refused.
- Measured at 288,000 rows (node, shipped functions): the split adds ~12–14
  ms per recompute (filter pass 67 ms on the same data); Train-view counts
  ~26 ms, once per cutoff/variant change.
- **The Train vs Test panel (P2)**, Full view only, `x-if` (in Train view
  it does not exist and is not computed). Four rows — train / test ×
  unfiltered (the universe) / filtered — from `obPanelRow`, which uses
  **`obSummaryStats` / `obSummaryExtra`: the Summary's rule, extracted** out
  of `recompute()` / `recomputeCapital()` (where it was written twice; the
  off-state recording proved the extraction a no-op). At ALL over several
  variants Total P/L, Max DD and Calmar are per-variant means and each row
  prints its variant count (a filter that empties variants averages over
  fewer — the user wants the size shown). Max DD is each period's own trades
  from zero, NOT read off the full curve; the header says so, and says
  "MEANS PER VARIANT" when pooled. Lift per the brief (kept %, pp, $ with %,
  n/a, DD % improvement, plain differences); nothing to divide by is "—".
  **The one cache** (`panelUnfiltered`, the user's decision after the cost
  was measured): the two UNFILTERED rows, keyed on exactly the date range,
  the variant selection (selector + parameter ticks), the cutoff and the
  loaded log — never a metric filter. The gate changes each trigger and
  holds the rows to pandas (including between two partial parameter
  selections, where only the ticked values differ); planted stale keys —
  no cutoff, no variant, no date range, no ticked values — each fail it.
  Measured in Edge at 288,000 trades / 90 variants (loaded machine, so as
  ratios): recompute per filter change Off 794 ms, Train 586, Full with the
  cache 1,007, Full without 1,211 — the panel adds ~27% to a Full-view drag
  instead of ~52%.
- **P3.** The cutoff line is a Chart.js plugin (`OB_CUTOFF_LINE`) on both
  performance charts, drawn only in Full view (`OB_DATA.cutoffLine`),
  `#8a8a8a` 1px `4 4`, labelled "entry cutoff YYYY-MM-DD" (entry-assigned,
  close-plotted: train trades keep closing past it); it records what it drew
  (`chart.$cutoffDrawn`) for the gate. A cutoff outside the plotted span
  draws nothing. **The parameter grid in Full view is two pivots**: train
  (left, with the row labels) and test (right, none), from the filtered
  trades of each period, by the grid's existing rule; ONE shading scale
  across both, THIN against each grid's own median. One per-variant pass per
  period (`OB_DATA.splitPer`) feeds both the grids and the panel's filtered
  rows. Train view: one pivot of the train trades. No sortable table, no row
  highlight (the user withdrew them).
- **P4: saving.** Two columns on `oo_backtest_strategies`, added by
  `ensure_table` (`ADD COLUMN IF NOT EXISTS`, the store's pattern) and run by
  hand on the VPS first: `split_on BOOLEAN NOT NULL DEFAULT FALSE`,
  `split_cutoff DATE` (NULL = the page's 70% default — what every strategy
  saved before them reads as). The VIEW is never saved: a loaded strategy
  always opens in Train. An upload's Save (single or sweep) carries both. A
  LOADED strategy's split is written only by the card's explicit Save
  (`PUT /strategies/{id}/split`, `store.set_split`, list order untouched) —
  never as the cutoff moves (moving it after seeing results is how
  out-of-sample is defeated); "unsaved" + Save show only when the loaded
  strategy's split differs from what it holds (so a fresh Off page's card is
  still Off/On only). Gates: `check_saved_split` (real endpoints, temp
  Postgres, incl. a row from before the columns) and `check_oo_split_ui`'s
  "saving the split" flow (clicked).
- **Gate speed (the user's call, 2026-10-25):** each log's browser loads run
  three at a time (the flake was the rAF shim, not concurrency) — the split
  gate went 200 s → ~66 s; planted-fault runs are SCOPED (`--log`, `--runs`,
  `--grep`) to the browser work and assertions that should catch them, an
  empty scope failing; one clean full run closes each phase.
- **`check_oo_split_ui` is a DIFFERENTIAL**: the same log with every TEST
  trade's P/L and exit reason changed (B) and with every test trade doubled
  (C) must render Train view IDENTICALLY to the original — DOM, titles,
  charts, figures, export, rank request (C: bar the file-size label) — and
  must differ in Full view. Planted leaks (status total, option counts,
  ranking in Full, no restriction, cutoff following the date filter) each
  fail it. **It and `check_oo_offstate` drive Edge in REAL TIME over the
  DevTools protocol (`scripts/edge_cdp.py`)**, not `--virtual-time-budget`:
  twice the split page was printed partway under the parallel suite with
  most of its virtual budget unspent, cause not found (a planted async wait
  did not reproduce it), so the mechanism was removed. A timeout names the
  last step the page marked. Serial, one Edge per page, private profile —
  no concurrency added. **And no `requestAnimationFrame` shim**: it mapped
  frames to `setTimeout(0)` because virtual time runs none, but under real
  time it was itself a race — Alpine shows an x-show element on the next
  frame and hides one at once, so with zero-delay "frames" and an instant
  stubbed upload a late show landed after the hide ("Parsing 4 files…"
  stuck after every sweep-after-single upload: 12 of 12 with the shim, 0 of
  12 on real frames). It also hid a REAL page race, fixed: `renderRanking`
  ran on Alpine's tick, before the frame that shows the chart area, so the
  container measured 0 and a ranking of under ~90 bars drew 88 px wide (3
  of 4 runs with the old line, 0 of 6 now; it renders on the next frame).
  Real time costs: split gate ~200 s serial (was ~40 s), off-state ~12 s.
  The other browser gates stay on virtual time with the shim until these
  have run clean for a while (the user's call). **`check_oo_sweep_ui` was
  converted too (2026-10-27)**, after it flaked under the suite's load: its
  wait for a dropped sweep ran on virtual time while the gzip upload is real
  async work, expired, and the checks after it read the PREVIOUS sweep. Its
  waits are now two kinds: `poll` (inside an assertion, which fails on false)
  and `until`, which THROWS on expiry naming its condition — a planted stale
  sweep stops the run there (84 of 152 assertions, also under COVERS' 96).

**Editing a saved strategy's notes** (2026-10-14). With a SAVED strategy
loaded, *Edit notes* (or *Add notes*) under it opens a box; Save writes
`PUT /strategies/{id}/notes` (`store.set_notes`) — the notes only, trimmed,
≤ 4,000 characters; no re-parse, and like the capital it leaves `updated_at`
(the list order) alone. The page shows the notes the SERVER returned, in
both places it shows them (the loaded strategy and the saved-list line); a
refused save keeps the box and the draft. Esc cancels, Ctrl+Enter saves.
Gates: `check_oo_market_sql` (store) and `check_oo_notes_ui` (clicked, Edge).
**That gate maps `requestAnimationFrame` to `setTimeout`**: headless virtual
time runs no frames, and Alpine SHOWS an x-show element from a frame (it
hides synchronously), so without the shim every x-show stayed hidden while
x-text updated, and the gate failed or passed by luck.

**Export CSV is NOT re-importable.** It writes the page's INTERNAL column
names (`date_opened`, `pnl`, `param_dte`…), not any of the three input
formats (Option Omega's website CSV, its MCP export, MesoSim JSON), so the
file it produces cannot be uploaded or saved as a strategy. Never point a
user at it as a way to get trades back INTO the app — that advice was given
once (the portfolio's sweep refusal, 2026-10-18) and led nowhere.

**Export CSV** (status line, 2026-10-04) writes exactly the trades the page shows — the same
`activeSpecs()` as `recompute()`. Columns: the log's own (`OB_EXPORT_BASE`, minus any empty in
this log), then one per ACTIVE filter holding the column it read (the chosen ratio basis, a
page-scoped surface row) plus the entry bar time for index levels. Market values never ride
along unfiltered. Values are written as held, not as displayed. Gate: `check_export_csv`.

A value outside a fixed category list (e.g. a Saturday) gets its own bar, never dropped. Three section states, worded differently: **skipped** (the log has no values in
the column), **no data** (the current filter leaves none), **ready**. `check_oo_backtest`
holds JS parity with `calculate_bin_stats` / `calculate_correlation` on the full set and a
filtered subset.

**Summary stats, capital, Deployment.** 15 stats, three rows of five: # Trades · Win % ·
Total P/L · Avg P/L · Avg P/L % / Avg Win · Avg Loss · Max Win · Max Loss · Profit Factor /
Avg Annual P/L · Avg Annual Return % · Max DD · Calmar · Avg Days. The added five
(`obExtraStats`): years = (last exit − first entry) / 365.25 over the filtered trades;
Avg Annual P/L = total / years; Calmar = that / |max DD $|; Profit Factor = gross wins /
|gross losses|; Avg Annual Return % = avg annual P/L / (peak concurrency × capital); Avg
P/L % = avg P/L / capital. **Capital per position** is a display input (default $10,000):
it recomputes only those figures and the Deployment chart, no re-filter, no re-parse. It
is stored as `capital_per_position` on `oo_backtest_strategies` (NULL = default; column
added by `ADD COLUMN IF NOT EXISTS`); on a loaded saved strategy a committed change is
written with `PUT /strategies/{id}/capital`, which leaves `updated_at` (the list order)
alone. **Deployment** (a registry `pane`: its own card, on the Day of Week row beside that
section's card, not inside it) counts open positions per
**SPX session** from the rollup (`market.session_days`, sent as `market.spx_sessions`),
**half-open `[entry, exit)`** — overnight capital, so a position is counted on the
sessions it is held through and not on the one it closes on (changed 2026-09-25; see the
Backtest Portfolio section for why, and note it lowers peak concurrency and therefore Avg
Annual Return %). Every session in the span is a point, so a stretch with
nothing open is a run of zeros. One stepped line; the right axis is the left × capital,
pinned to the same range, not a second trace. Still-open MesoSim positions are excluded by
the parser and so contribute nothing (gate-checked against the v3.1 fixture). Trades
opening or closing off an exchange session (a weekend or holiday) are counted from the
next session and reported under the chart. 2026-04-08 is no longer an example of this —
it IS a session; see the exchange-calendar section.

## Live trading: the broker interface (2026-09-17)

A second broker (DAS Trader, CMD API) is coming, so Schwab moved behind an
interface. **`live/broker.py` is the façade** everything talks to — the pane,
`live/main.py`'s `/broker/*` endpoints, the checks. It owns the POLICY: the four
switches, the guards, and that a flatten needs trading allowed. **Adapters live in
`live/brokers/`**: `base.py` (the `Broker` ABC + `BrokerError`/`BrokerIndeterminate`
+ the shared shape-matching `match_placement`), `schwab.py` (all Schwab protocol,
moved verbatim), `__init__.py` (selection by `LIVE_BROKER`, default `schwab`,
unknown value raises rather than falling back).

**The safety property:** arming and the guards are checked ONCE in the façade,
above the adapter, so a new adapter cannot trade while disarmed or past the limits
by forgetting to ask. `check_broker.py` drives a FakeBroker and asserts the adapter
was NOT CALLED AT ALL when a switch or guard refuses, and scans every
`live/brokers/*.py` for policy tokens (`armed=`, `check_guards(`,
`trading_allowed(`, `_runtime_enabled`) so the DAS adapter is held to it too.
Exceptions kept deliberately: `cancel` is never gated on arming; `flatten` needs
trading allowed but not the pane's arm flag.

**`replace(qty=…, filled=…)`: `qty` is the order's TOTAL.** Brokers mean different
things by the number on the wire, so the caller sends the order's own two figures and
the adapter converts: DAS MODIFIES the resting order and sends the total (its own
record's, where it has one); Schwab cancels and places a new order and sends
`qty − filled`. The pane sending the remaining shrank partially filled DAS orders on
every nudge — 5 → 4 → 3 → 2 with no fills (2026-09-22) — because each reply's
remaining became the next request's total.

**An order with nothing left is not working, whatever its status says**
(`das.is_working`). DAS returns `Partial` after a cancel of a partly filled order
(`… 2 0 1 … Partial`: two ordered, zero left, one cancelled): the status records what
HAPPENED, not whether anything rests, so it outlives the order. Taking it as live kept
a ghost on the ladder that a nudge could not move and a cancel answered "order not
open". Exception: `HOLD`/`SENDING` with zero left stay working — nothing rests YET,
and hiding an order about to be live (with its cancel) is the direction this file
never takes. A layout without `lvqty` falls back to the status.

**Only a validated DUMP HEADER touches the DAS snapshot, and only an END marker
sets it.** Twice a line from the `#Order` family blinded the pane: `#OrderServer`
(2026-09-17, a prefix test) and again on 2026-09-21 despite exact-token matching —
because an `#Order` line carrying an ORDER has the same head as the header row and
cannot be told apart by the head at all. The rule is now structural, not a list of
exceptions: a dump opens only on the documented field-name row (`is_dump_header`:
first field `ID`/`SYMB`, no digits anywhere), the snapshot flag is NEVER cleared by
a header (only set by `#OrderEnd`/`#POSEND`, only reset on connect), and a dump that
never gets its END is abandoned after `DAS_DUMP_TIMEOUT_S` so pushes go back to the
live record. Anything else in the family is counted as `#ORDER(info)` in
`LINK.unhandled` → `health().socket.unhandled`. Symptoms when this breaks: every read
"order list has not arrived yet (6s)" (that 6s is `DAS_SNAPSHOT_S`, the wait, not an
age) plus CANCEL/REPLACE "order not open", because the process is targeting orders
DAS has already closed.

**DAS dispatch matches the EXACT first token**, never a prefix. `#OrderServer`
(a routine status push) shares its prefix with `#Order`, so a prefix test read it as
the header of a fresh order snapshot: it cleared `order_snapshot` — so `_ready`
refused every read for the session, the pane stayed empty, and `/broker/state`
answered "its order list has not arrived yet (6s)" forever (that 6s is
`DAS_SNAPSHOT_S`, the configured wait, not an age) — and it opened a staging
buffer no `#OrderEnd` ever closed, so orders pushed afterwards went where nothing
reads. Orders reached DAS and worked; none ever drew. Ordering the checks fixes
only the END markers; the next `#Order*` line breaks it again. Unrecognised heads
are counted in `LINK.unhandled` and surface in `health().socket.unhandled`
(`#SLOrder` is the standing example). The real login banner is captured verbatim in
`check_das.LOGIN_BANNER` — an account with NO orders sends only headers and END
markers, and that is a complete snapshot. The first `LIVE_DAS_LOG_LINES` (60) lines
of every connect are logged verbatim at INFO, the first line of each new kind once,
and — while `LIVE_DAS_LOG_ORDERS` is on (default) — EVERY `%ORDER` and `%OrderAct`,
because first-of-each-kind hides the stream that follows one order from sent to
filled. The `DAS placed` line prints the WIRE price (`fmt_price`), not the float it
came from: 1158.6000000000001 in the journal reads as a sub-penny limit nobody could
have placed, while the wire carried 1158.60.

**The DAS route list is the MONTAGE** (`LIVE_DAS_ROUTES`, 45 base names with the
montage's L/M suffix stripped), not `GET RouteStatus`: RouteStatus reports everything
the login can see — options, short-locate, test and PRO routes Cobra does not expose —
and none of those is somewhere to send an equity order. RouteStatus only MARKS each
montage entry in `health()["routing"]["states"]`: `enabled` / `disabled` / `unconfirmed`
(never mentioned, or nothing heard yet — PSMT is the standing case). Disabled entries
stay on the list, greyed, so the dropdown does not change shape between pre-market and
the session, and all three states stay selectable: DAS decides what it accepts, and a
stale snapshot here must not block a live venue. `check_das.case_route_list` plants a
reply with stray non-montage routes and a missing PSMT.

Adapter internals are now `schwab.*` — the checks and probes monkeypatch
`schwab._acall` / `schwab._account_hash`, not `broker.*`. Rate limits belong to the
adapter (a broker-API fact); the rule they serve — getting flat must never be
refused for quota — stays in the façade's `priority` flags.

### DAS Trader, the second adapter (2026-09-20)

`live/brokers/das.py`, selected with `LIVE_BROKER=das`. Schwab is untouched
and still the default. **It is a socket, not an API**, and that is the whole
difference: one persistent TCP connection to DAS Trader Pro on the Windows
machine (Tailscale address in `LIVE_DAS_HOST`, port 9910), plain-text lines,
CRLF. DAS must be running and logged in for the socket to exist.

**State is PUSHED** (`%ORDER`, `%OrderAct`, `%TRADE`, `%POS`), so a read is a
cache lookup, not a call — microseconds against Schwab's ~850 ms. Nothing
polls, which means no request's success stands in for freshness: `as_of` is
**when the socket was last proven alive**, and an `ECHO` heartbeat every
`LIVE_DAS_HEARTBEAT_S` (3s) produces that proof on a quiet name. A snapshot
(`#POS`/`#POSEND`, `#Order`/`#OrderEnd`) REPLACES the cache; the end markers
are tested before the start markers, because `#POSEND` starts with `#POS`.

**The token is a real client order id**, so `reconcile` is overridden and
matches on it exactly — `ambiguous` is unreachable, unlike Schwab's shape
match. The token→placement map is this process's; if the service restarted
between the placement and the reconcile it falls back to
`base.match_placement` and says `matched_on: "shape"`. Tokens are C ints,
minted high in the positive half so they cannot collide with the montage's.

**The acknowledgement is claimed before the command is written.** Over a
local socket the `%ORDER` can arrive inside the `await` that sends the
NEWORDER; registering after would lose it and report a resting order as
UNKNOWN. Gate-covered by pushing the reply synchronously from the write.

**`TimeOut` and `Send_Rej` are `BrokerIndeterminate`** and never retried; a
`%ORDER` status of `Rejected`, and `CancelRej`/`ReplaceRej`, are determinate
`BrokerError`. Working statuses: `Hold`, `Sending`, `Accepted`, `Partial`,
`Triggered`; terminal: `Closed`, `Canceled`, `Rejected`, `Executed`; an
unrecognised status resolves to **working**, as the interface requires.

**A quiet or dropped link still answers**, from the cache, with `as_of`
frozen so the age climbs — DAS Trader is on screen showing the same orders,
so blocking the pane would interrupt more than it protects. The one refusal
is a read taken before the first snapshot has EVER arrived: an empty list
there is a fabrication, not a stale answer.

**Deliberately absent:** no market data (`SB`, Level 1/2, time & sales,
charts) — the tape is Polygon's and there is no depth of book in this API;
`check_das.py` fails if a subscription command appears. `%POS Unrealized` is
not used (the manual says it is a snapshot from when the position was sent);
`day_pl` carries `Realized` and the pane computes open P&L from the tape.

**Routing is on the interface** (`place`/`replace` take `route`) because
venue control is the reason for the move to Cobra. `None` means the
adapter's default; Schwab accepts it, ignores it and reports
`routing.supported = False` from `health()`, so the page draws no control
there. The venue list comes from DAS itself (`GET RouteStatus`). DAS's
`REPLACE` carries no route, so a reprice onto a different venue is
**refused**, not silently ignored — changing venue means cancel and place.
`das.build_neworder` already builds `PostOnly`, `NotRouteOut`, `TIF`,
`Display`, `Minume` and `Pref`; wiring any of them up is interface, façade,
endpoint and control, and the protocol half is written and gate-covered.

Gate: `scripts/check_das.py`, 19 cases against a fake socket (no network, no
DAS). Runs on the VPS too — pure Python.

### The marketable-click guard: only a definite cross asks (2026-09-20)

`askFirst` used to raise the confirmation whenever `isMarketable` returned
null — no current NBBO — on the reasoning that unknown is not safe. Removed:
the names traded here are deliberately quiet, so a thirty-second-old quote
is the setup rather than a warning sign, and the banner fired on nearly
every click in exactly those names. A confirmation that always fires is one
that gets clicked through without being read. Live trade prints arrive
continuously, so a dead feed has no prints at all, and lagging quotes beside
arriving prints still say where the market is.

**What stays:** the warning for a price that crosses a CURRENT touch, and
`isMarketable` answering null rather than false for a stale or missing quote
(a definite "this will rest" off an unseen touch is a wrong warning, and the
wrong one is what moves money). The ladder hatching and the drag label now
mark only what is known to cross, for the same reason.

## Backtest Portfolio (`/backtest-portfolio`, in progress — 2026-09-24)

Several SAVED strategies combined: per-strategy filters, qty and capital,
and how the combination performs. Spec'd from the old Dash app
(`Options-Backtest-Dashboard/pages/portfolio.py`, `utils/portfolio_calcs.py`)
read as a specification, not a template.

**Phases:** P1 scaffold + load — done; P2 filters, allocation, summary
table with TOTAL row — done; P3 equity/drawdown/capital deployed/monthly
P&L — done; P4 correlation — done; P5 saved
profiles — done; P6 distribution, overlap, rolling risk — done; P7 docs.

**One core, two pages.** `static/js/backtest_core.js` holds every shared
calculation — `obApplyFilters`, `obStats`, `obEquity`, `obExtraStats`,
`obConcurrency`, `obSharpe`, `obDeployedSeries` and the formatters — moved
out of `oo_backtest.js` and read by both. The portfolio page defines no
statistic of its own; the gate asserts that in both directions (the page
calls them, the page does not define them, the core does, the OO page no
longer does). **The file has no `'use strict'` on purpose**: the gates run
the shipped functions by `eval`ing the core together with a page's bundle in
node, and a strict eval keeps its declarations to itself — every driver would
see `obStats is not defined`. `obNull` is a `const`, so the core and the
bundle must be evaluated in ONE eval, not two.

**P2's decisions.** Filters come from the shared registry, per strategy.
**They live in the MAIN COLUMN, not the sidebar** (moved 2026-09-25): the
sidebar is ~400px and permanent, filter editing is occasional and wants
width, so nine-and-growing metrics stacked one per row there were squeezing
the thing that is always on screen. A sidebar row's *Filters* button opens a
panel under the summary table — which is **sticky**, so every number stays in
view while a slider moves; watching the table move IS the filtering. The
panel is `x-if`, not `x-show`: hidden-but-present would evaluate every
expression in it against the null strategy. **qty and capital stay inline in
the strategy cards** — they are adjusted repeatedly while watching the table,
which is the opposite case — but on a **second line** beneath the name, with
labels. Laid out as right-hand columns beside the name they overlapped it:
400px does not hold a name, two number inputs and a button abreast, and the
name is the part that cannot be truncated away. The controls themselves (`ob-dual`, `ob-checks`)
are the OO page's, moved into `backtest.css`; slider bounds come from each
strategy's own values rather than the registry's nominal range.

**The Filters button is NOT gated on the portfolio being loaded.** It was
(`:disabled="!loaded.length"`), and that was a regression a user hit: the
button looked normal and did nothing, because `.bp-btn:disabled` kept the
text colour. Filters set before a load are applied by the load, so there is
nothing to protect; what the panel cannot show yet is RANGES, and it says
which of the two it is ("load the portfolio to see this strategy's values"
vs "no values in this log"). `ensureFilters()` back-fills any metric key a
strategy's filter map lacks, so a strategy added before `/registry` answered
cannot leave a hole that the panel reads into a TypeError.

**Every check of that panel passed while the button was dead**, including a
browser check that read its geometry — because they all opened it by calling
`toggleEdit()`. `scripts/check_portfolio_ui.py` now drives the page **by
clicking**, in headless Edge, and captures `window.onerror` and
`console.error`: an Alpine expression error does not stop a page, it logs and
leaves the control inert, which is this exact bug's shape. It found a second
one immediately — closing the panel logged an error on every click, because
Alpine re-evaluates an `x-for` inside a dying `x-if` with `editingRow()`
already null. Registered `can_skip`: no browser on the VPS means SKIP, not
PASS. A filter
drops trades with no value for it and the row states the cost (staggered
coverage). The TOTAL row pools the
filtered, qty-scaled trades and runs the same `obStats`/`obExtraStats` over
them. Two figures need their own definition at portfolio level and the page
says so under the table: **ann ret %** divides by the peak of the SUMMED
deployed-capital series (lower than the sum of per-strategy peaks unless they
all peak together), and **avg P/L %** pools per-trade percentages, each
against its own strategy's capital — which reduces to the single page's
definition when there is one strategy. **Sharpe is the old app's**, labelled
in the header tooltip and under the table: P/L summed by close date,
mean/stdev × √252, days without a close NOT zero-filled, dollars and no
risk-free rate, so it ranks rows against each other and is not comparable
with a published Sharpe.

**Settled with the user (2026-09-24), not to be re-opened:**
- **Our stat definitions win** over the old app's, unchanged — Max DD,
  Calmar, all of them, exactly as the single-backtest page computes them.
- **P/L is dated by CLOSE**, the same basis as the single page, so one
  strategy reads identically on both. No accrual, no switch, no third basis.
- **qty scales P/L linearly**, applied in the browser. Nothing server-side
  multiplies a P/L — two places that scale is a portfolio silently squared.
- **Capital** seeds from the strategy's saved `capital_per_position`,
  overridable on the page; portfolio capital is the SUM of per-strategy
  planned capital (× qty).
- **Date range** defaults to the UNION of the loaded spans, with
  intersection available.
- **Sharpe** is kept from the old app, with the rolling Sharpe/Sortino
  section (P6).
- **Surface metrics are not in v1.** (Added since as per-strategy
  filters, below, and the OI / volume / price metrics with them.)

**P3's decisions.** Equity and drawdown sit SIDE BY SIDE sharing an x axis
(stacked, the pair is two screens apart and the trough no longer lines up
with the dip). The curves are built in the SAME pass as the table, from the
same filtered indices — a second pass that re-derived them could disagree
with the numbers directly above, which is the one thing a chart beside a
table must not do. `obDailyCurve` reduces the trade-level equity to one point
per close date, keeping each day's day-END cumulative and its WORST
drawdown: the worst trade-level point always falls on some day, so the
chart's trough IS the table's Max DD rather than a shallower day-boundary
reading of it (the gate asserts the two strings match). Capital deployed is
the summed per-strategy series, stepped (it changes at a close), and its peak
is the figure `ann ret %` divides by. Monthly P/L is a DOM grid, not a canvas: twelve cells a year is
nothing to lay out and the numbers want to be readable; shade is the month's
size against the biggest month, the same opacity rule the bar charts use.
Everything is dated by CLOSE.

**Per-strategy lines and clickable legends (2026-10-14).** Drawdown and
Capital deployed now draw each strategy's own line beside the portfolio's
(which stays dataset 0, filled; the drawdown's deepest-point mark stays
dataset 1). Each card has ONE legend of buttons, which drives every chart
in that card: Performance → equity + drawdown, Capital deployed → its chart,
distribution/active-per-day → both. `hidden` (`{group: {rowKey: true}}`) is
**display only**: `toggleSeries` calls `renderCharts`, never `recompute`, so
hiding a strategy moves no table figure and no TOTAL line — a hidden
strategy is still in the sum. The UI gate clicks each legend and asserts
exactly that.

**Full screen, and compact card legends (2026-10-14).** Every chart is
wrapped in the `fig` Jinja macro: an expand button, and — only while full
screen — a title bar, its card's legend with FULL names, and the shading
keys. Full screen is the same Chart instance with its wrapper promoted to
`position:fixed` by `.bp-full`, not a copy, so it cannot disagree with the
card; Esc or Close returns it. Its legend reads the same `hidden[group]`, so
hiding a strategy on a full-screen drawdown hides it on equity too. Card
legends are swatches only (name on hover — and in the sidebar), with TOTAL
in words because it has no sidebar entry; the distribution's full legend
omits the total, which only the active-per-day chart draws. The tables
(monthly grid, correlation) do not expand, by decision. The portfolio
drawdown is drawn in `BP_TOTAL`, not pink: pink is in the strategy palette,
and beside per-strategy lines the portfolio read as one of them.

**The months and the annual bars are ONE grid** (2026-09-25). The bars were a
Chart.js canvas beside the table, and two elements placed side by side keep
their own vertical rhythm: a year's bar sat at a different height than that
year's row of months, and any change to either would have moved it again. Now
each year is one grid row carrying its twelve month cells AND its bar, so the
alignment is structural rather than tuned — `yearBar()` returns percentages of
the bar's own cell, zero centred only when some year lost money (reserving
half the column for a direction nothing uses halves every bar's resolution to
draw white space). The per-year TOTAL beside December is gone: the bar is that
figure, and printing both was the same number twice. Month tracks are
`minmax(0, 1fr)` — **never a fixed min-width**, which is what forced the
horizontal scrollbar — so twelve FULL figures fit without abbreviating and the
columns flex instead of overflowing.

**Measuring "does it fit" by asking for a scrollbar does not work**, and cost
two wrong gates before the right one. `.bp-mwrap` overflows visibly, and a
visible overflow reports `scrollWidth === clientWidth`, so the check passed
with the grid hanging 400 px out of the card. Comparing element edges passed
too: a grid item with a min-width overflows its TRACK while the container
keeps its width, so the grid's own right edge never moves. What the fault
actually produces is cells crossing each other and the bar column — so the
assertion is **overlap between neighbours, measured at three widths**
(`check_portfolio_ui`), and it is the one that fails when the min-width comes
back.

**A filter that cannot see the whole history no longer shortens the charts**
(2026-09-25). A filter either JUDGES a trade or is BLIND to it, and the two
are not the same thing. Day of Week judges every trade ever, so a Tuesday
excluded by a Monday filter is genuinely gone. VIX can only judge from
`index_ohlc`'s start and a surface z-score from its own; before that there is
nothing to judge by. `obApplyFilters` drops nulls, so a VIX filter silently
cut the equity curve back to 2017 while the date-range card went on
advertising 2013 — which is what made a filtered portfolio look like a
truncated one. Now **equity and drawdown draw the whole span** and HATCH the
stretch the filter was blind to.

- `obApplyFilters(cols, n, specs, lenient)` takes an optional set of columns
  whose nulls mean "no data to judge by" and therefore PASS. Omit it and the
  behaviour is exactly what it always was; the summary table always omits it.
- Which columns: active filters with a registry `minDate`. A metric with
  gaps but no coverage start (a missing `premium`) is NOT blind — those
  trades are dropped from the charts too, and a gate plants that.
- The shade ends at the **last unfiltered trade to CLOSE**, not at the
  coverage date, because the curves are drawn on a close-date axis: a trade
  entered before coverage can close after it, and ending at the coverage date
  would leave it drawn unfiltered OUTSIDE the shade. Gated as an invariant —
  every trade the chart adds back closes inside the shade.
- **A metric column holds TWO kinds of null and only one of them is a
  stretch** (2026-09-25). Everything before the metric's coverage begins, and
  a scattered few after it where the entry had no bar (a 09:30 entry). So
  `lenient` is a Map of column → COVERAGE DATE, and a null passes only for a
  trade entered before it; a no-bar trade is dropped from the charts exactly
  as the table drops it. Treating both as blind let a single late no-bar
  trade drag the shaded stretch to the last close in the series — six years
  past the coverage date, reported as "the shade ends 2026-09-11" on a log
  whose coverage starts 2018-06-08. The gate now asserts the shade stops
  within one holding period of the coverage date and nowhere near the end of
  the data, and the fixture carries both kinds of null. The key states the
  no-bar count separately, so the trades that are neither shaded nor counted
  are accounted for rather than missing.
- With several blind filters active the reason date is the **latest**
  coverage among them, not the earliest: nothing before it has passed all of
  them.
- **The charts and the summary now disagree on purpose.** While anything is
  hatched the curve ends above the table's Total P/L and the trough may be
  deeper than its Max DD. This is the documented exception to "built in the
  same pass from the same filtered indices" below; the card says so, and the
  gate asserts they match only when nothing is hatched. The summary keeps the
  strict trades, per the brief — there is no toggle.
- **All three charts in the pane draw the whole span** (2026-09-25).
  Capital deployed was clipped to the table's trades on the argument that it
  answers what would have been at risk UNDER the filter; three charts side by
  side behaving differently is worse than that inconsistency, so it is shaded
  like the other two. Its TABLE figure stays strict, so the drawn peak can
  run above **peak deployed** — and **ann ret %** divides by the table's
  figure, not the chart's. The card says so.
- **Two shades, THREE tones.** They compound where both hold, so the key has
  a third entry for the overlap whose colour is `1 - (1-a)(1-b)`, computed
  rather than a third constant to keep in step. Without it the darkest region
  on screen matched nothing in the key.
- **Both shadings are the same grey at two densities, and each is a BINARY
  state** (simplified 2026-09-25). Strategy coverage: either every loaded
  strategy is live or some is not — no band for "1 of 3" against "2 of 3",
  and bands merge by that flag rather than by count. Metric coverage: either
  every active filter could be evaluated or one could not — no per-metric
  treatment. Grading them invited the reading that the shade MEASURED
  something; an amber hatch (the first attempt) read as a different KIND of
  information, because blue and pink already carry profit and loss on every
  chart here. Where the two overlap they simply compound and the stretch is
  darker; that is not special-cased, because "neither condition holds here"
  is what darker should mean. `BP_SHADE` is the one colour, with
  `BP_SHADE_STRATEGY` and `BP_SHADE_METRIC` its two densities.
- Each has its own one-line key, and the metric key names the filter that
  SET the boundary — the latest coverage among the active ones — rather than
  listing every blind filter, because the boundary is one date and one
  metric put it there.
- **Ask before adding a colour or a pattern the page does not already use.**

**The date-range dropdown still knows nothing about metric coverage** — it is
`bpSpan()` over each strategy's `date_min`/`date_max` and nothing else. After
this change the tagline matches what is drawn: union draws the union, and
intersection genuinely clips because a date is a thing every trade has.

**P6's decisions.** The **distribution** is the old app's overlaid
histograms — one series per strategy at 0.6 opacity, **$100 bins** as it had
them, on the filtered qty-scaled trades; one bin set is computed across every
strategy so the bars line up (Chart.js `grouped: false` overlays rather than
interleaves). **Strategies active per day** draws a line per strategy plus a
dotted portfolio total, as the old app did — but on OUR concurrency
(half-open, per SPX session, no dedupe by open day) rather than the old
inclusive, deduplicated calendar count: two charts on one page disagreeing
about what a position is would be the same fault as the old app's weekly
matrix beside its daily rolling correlation. **Rolling risk** keeps the old
definitions exactly (mean ÷ stdev × √252, ÷ downside stdev for Sortino, win
rate as the share of those days that made money) with the 30/90/180 selector
and win rate on a second axis, because the old app had two axes and a ratio
does not share a scale with a percentage. **The window counts days that had a
close**, not calendar days — at a couple of closes a week, 90 of them is
closer to nine months than three, and the card says so. A window longer than
the portfolio's close-days draws nothing and says which it is: without that
the empty chart's linear x axis falls back to zero and renders as "1970",
which reads as broken rather than as a window that does not fit.

**The sidebar card carries its ACTIVE FILTER BADGES** — "VIX Level: 12.0–30.0",
"Day of Week: Fri" — ported from the old app's `METRIC_BADGE_COLORS` (pale
ground, darker same-hue text) and keyed by registry key, with the old
wording rules: a range shows one decimal, a categorical with everything
chosen shows just its label (all of them is not a narrowing), and a long list
shows the first two with an ellipsis. Without them you cannot tell which of
several strategies is filtered without opening each panel in turn, which is
the point of having them side by side. **This was in the brief and was
missed, not deferred** (2026-09-25) — as were the annual bars beside the
monthly grid (since rebuilt into that grid, above), and the old app's
arrangement of the correlation card (metric
and strategy tables side by side, scatter full width beneath). All three are
now built.

**Known departures from the old page, agreed rather than missed:** the
Strategy Builder is gone (qty and capital are inline in the cards, filters
are the main-column panel); the date range is a union/intersection toggle
where the old app had two date pickers; profile saving is an inline name box
with a 409-driven Replace prompt where the old app had a modal with a
checkbox; the summary table has 16 columns against the old 13 (our
definitions won); the rolling pairwise window is in WEEKS. **Still to build:
P6** — P&L distribution, trade overlap, and rolling risk metrics (the old
app's 30/90/180 selector, to be decided in weeks or days).

**Surface metrics as per-strategy filters** (2026-09-25/26). Any of the 452
`surface_metrics_core` columns can be added to ONE strategy's filter panel;
it appears on no other strategy's. Values come from the OO page's own
`/surface/values` for every trade of that strategy (so later filter changes
cost nothing) and are cached per `(strategy, metric)`; the catalog comes from
`/surface/catalog`, lazily on first panel open, since it is a ~4s index walk
on the VPS. `registryFor(c)` is the shared registry plus that strategy's
added metrics and replaces `this.registry` at every site that is about ONE
strategy. The pooled metric/PL correlation keeps built-ins only: pooling a
metric one strategy has would report what the portfolio moved with from a
third of its trades. **The coverage cost is stated before the slider moves**,
split into "entered before its data starts" and "no bar at the entry time",
because a surface filter silently dropping a third of a strategy is the
hazard the whole feature carries. A profile stores the metric LIST, not the
values (`clean_surface`, shape-checked only — the catalog owns what exists),
and re-fetches on load; without the list the saved filter came back as a
value describing nothing, since `bpSpecs` walks the registry and not the
filter map.

**OI / volume / price metrics too (P3 of that feature, built after its
P5; approved by the user in the browser).** The panel's picker is now "add a metric": ONE search box over both
catalogs (`/surface/catalog` and `/spx-metrics/catalog`, loaded together
when a panel first opens), results in optgroups headed `IV · <family>`
then `OI · ` / `Volume · ` / `Price · <family>` -- the OO page's grouping;
a `cross` metric under OI AND Volume, one id; the count is of distinct ids
("6 metrics", "1 of 6"). An OI id is the same per-strategy registry entry
as a surface column (`spxEntry`: label = metric name, the description
names the table, key = column = `surface__<id with . made safe>`) plus
`presentColumn` and `joinKind`, fetched from `/spx-metrics/values {id,
bars}`; the cache holds the presence column too. **Coverage cost has the
three reasons** (before its data starts / no row for the entry date or no
bar at the entry time / a row or bar with no value in it); surface metrics
keep their two word for word. The metric shade's key says "no value at
their entry" when an OI filter is on. `int` units step the slider by whole
numbers. **Profiles store the id in the same `surface` list**
(`clean_surface` now accepts `<source>.<metric>`: word characters, one
dot); a restore that cannot find a saved metric -- the OI database
unavailable, or a metric gone upstream -- SAYS so in the profile message,
naming it and the catalog's refusal, instead of leaving an inert filter
value (this was silent for surface metrics too). The OI catalog
unavailable is a state beside the picker; the surface metrics keep
working. Gate: `check_portfolio_ui` (picker groups and counts, the three
reasons against a hand count, units, removal of both columns, cache,
profile round trip, the refusal); planted -- no third reason, no
whole-number step, a silent loss -- each fails it.

Three bugs the browser gate caught here, all of which would have shipped:
`scaledCols` caches a COPY of the columns so a column added after it was
built was invisible to every filter — and a range spec drops nulls, so the
filter did not narrow the strategy, it emptied it; `obClampStep` rounds
through `toPrecision(12)` so a ceil can land a float's breadth BELOW the true
maximum, and a slider at its own maximum dropped the trades that set it
(extents now snap outward and never inside, which fixes the built-in sliders
too); and Alpine re-evaluates an `x-if`'s children as it tears down, so every
`key().field` read needs the `(key() || {})` guard `rangeOf` already had.

**P5: profiles are POINTERS, not snapshots.** A profile
(`backtest_portfolio_profiles`, JSONB) holds the strategy ids with their qty,
capital and filters, plus the range mode and rolling window — no trades and
no parse, so the saved strategy stays the one source of its file and
re-saving it there is picked up on the next profile load. The cost is stated
rather than discovered: `GET /profiles/{id}` reports which ids no longer
exist, and the page says "2 strategies have been deleted since" instead of
quietly loading a smaller portfolio. A name collision is a **409 carrying the
existing id**, so the page offers to replace THAT profile rather than asking
for a name it already knows is taken. The payload is validated into shape on
the way in (ids, positive qty, non-negative capital, registry-shaped
filters); **filter keys are stored as given** — the registry owns which
metrics exist and a second list here would drift from it.

**Two bugs P5's browser check caught, both invisible to source reading.**
`loadProfile()` held `busy` while calling `load()`, and `load()` refuses to
run while busy (its double-click guard) — so a profile restored every setting
and then fetched nothing. And `rangeOf(m)` returned `null` for a torn-down
panel, which Alpine evaluates once more on the way out: the expression error
does not stop the page, it leaves the rest of that render pass stale, which
is how a filter panel took the summary table down with it. `rangeOf` now
always returns a shape with a `missing` flag.

**P4's decisions.** **Both correlations are weekly** — the old app's matrix
was weekly and its rolling pairwise was daily, so the two disagreed about
what a correlation is. Strategies close on their own schedules, so a daily
series is mostly zeros and correlating mostly zeros measures how often two
strategies happened to close on the same day. The week is the SUNDAY ending
it, matching pandas' `'W'`, so the buckets are the old app's. Weeks where
every strategy is flat are dropped: matching zeros would pull every pair
toward +1. The matrix is Pearson; **Metric vs P/L is Spearman** (rank, ties
averaged, blank under ten values) because a monotone but non-linear relation
is what a metric usually has. That table pools every strategy's filtered
trades, which mixes strategies that traded at different times — it says what
the PORTFOLIO's P/L moved with, not what any one strategy's did, and the note
under it says so. The rolling chart draws every pair over a window of WEEKS
(13/26/52) with the selected pair in white.

**The filter panel is the TOP of the main column**, above the summary — the
old app's arrangement: configure, then read the results below. I first put it
underneath and justified it by wanting the table visible while filtering;
making the table sticky had already solved that, so the justification did not
hold. **When a brief says to match a layout, match it** and raise conflicts
before building.

**Numbers are never abbreviated.** `$31,247`, not `$31k` — in the table, the
monthly grid, the year totals, the axis ticks and the tooltips. Two rows that
abbreviate at different thresholds cannot be compared at a glance, which is
the whole job of a summary table; if something stops fitting, widen it. The
UI gate asserts no `$…k` or `$…M` appears anywhere on the page.

**Switching a categorical filter on keeps everything.** `bpSpecs` skips a set
filter with no members (matching the old app), so "on with nothing chosen"
was an ACTIVE-looking filter that changed nothing — the inert-filter failure
the scalp page already has a line about. Enabling one now selects every
category, and you untick what you do not want; if you untick them all the
cell says "nothing chosen — not filtering" rather than implying it keeps
none.

**The parse cache** (`app/oo_backtest/parsed_cache.py`). A 2,100-trade
MesoSim log is ~57 MB and takes **3.4 s** to parse here; five strategies is
17 s cold, and the VPS is about half this speed. So the PARSED FRAME is
cached beside the file: encode 0.7 s, decode **0.04 s**, blob 379 KB (the
gzipped source file is 4.5 MB), so a warm five-strategy load is ~0.2 s of
parse work. **Keyed on `file_sha256` + a fingerprint of `data_loader.py`'s
own source** — derived, not a constant to bump, because the failure it
prevents is a stale parse that looks plausible. **Only the parse is cached**;
the market join runs every time, since `index_ohlc` is backfilled and a
frozen join would pin a trade's VIX to whatever the table held on first load.
`df.attrs` travels with the columns — the parser's notes (open positions, the
BacktestName, the data-quality flags) live there, and a cache that carried
only columns dropped them silently. The gate compares **payloads**, not
frames, because the payload is what reaches the browser.

**One load path.** `/api/backtest-portfolio/load` enters
`oo_backtest._analyze` with the cached frame; the OO page's own saved-load
uses the same cache. A second parse/join/payload path would be two sets of
trade numbers for one file. **One stylesheet**: `static/css/backtest.css`
holds the shell (layout, card, type scale, controls, stat grid) both pages
wear — moved out of `oo_backtest.html` inline CSS, verified by rendering the
OO page before and after to an identical PNG.

**Where the old app differs from us** (for P2; ours wins unless noted):
- `avg_annual_pct` — old: `total_pnl / (planned_capital × qty) / years`,
  ignoring concurrency. Ours divides by **peak deployed capital** (peak
  concurrent × capital). The old figure reads ~5–8× higher at 5–8 concurrent
  positions.
- `years` — **close-to-close on both now** (changed 2026-09-25). Ours was
  open-to-close, which was never a decision: it stretched the window by the
  first position's holding period, inflating `years` and so understating
  **avg annual P/L**, **Calmar** and **ann ret %** — all three scale by
  exactly `years_old / years_new`. Close-to-close matches Max DD, Sharpe, the
  axis the equity curve is drawn on, and what the old Render app did. The
  parity gate's pandas reference moved with it, and a filtered set whose
  trades all close on one day now reports "—" rather than annualising a
  zero-length window.
- `calmar` — old is `avg_annual_pct / (|max_dd| / capital × 100)`, which is
  algebraically **the same number as ours** (capital cancels). No conflict.
- `sharpe` — `mean/std × √252` over days that HAD A CLOSE, not zero-filled
  calendar days; at ~2 closes a week that annualisation is generous. Kept as
  the old app had it, per the user.
- Old has no Profit Factor, Avg Days, Max DD %, Avg P/L %; we have all four.
- `capital_deployed` — **settled 2026-09-25: half-open `[open, close)` on
  BOTH pages.** The measure is OVERNIGHT capital, what is still at risk at
  the close, so a position is deployed on the sessions it is held through and
  not on the one it closes on. A strategy entering every Friday and closing
  the next Friday reads a constant 1, where inclusive counting drew 2 every
  Friday — the same position counted twice on the day it changes hands. The
  OO page's Deployment pane was wrong and now matches; its **peak concurrency
  falls**, so **Avg Annual Return % on that page changes too** (it divides by
  peak deployed capital). A trade opened and closed in one session is held
  overnight never and contributes nothing: correct for this measure, and a
  0DTE log therefore draws a flat zero, so `obConcurrency` counts those trades
  (`sameSession`/`counted`) and the pane says so instead of drawing nothing.
  **The old app's dedupe-by-open-day is NOT carried over**: it grouped every
  trade opened on one day into a single slot lasting until the latest of their
  closes, which assumes same-day rows are one position split across rows. In
  our data one MesoSim row is one PositionId, so genuine same-day entries
  would be undercounted, and a short trade opened beside a long one would be
  counted as deployed after it had closed.
- Strategy correlation — old uses **weekly** resampled P/L (deliberately, to
  avoid the daily zero-fill artifact) but its rolling pairwise correlation
  uses DAILY rows, so the two disagree about what a correlation is. **Both
  are weekly in P4** (agreed 2026-09-25).
- `SPEARMAN_METRICS` is a hardcoded list including the dropped SharpTwo/skew
  metrics; we use the registry.

## Strategy Signal (`/strategy-signal`, SPX menu — 2026-09-26)

A glance page: is each configured strategy eligible to enter right now?
Summary cards (name, the metrics that decide, one large state — **no values,
no prose**), then one section per strategy (state, charts, CHECK list, notes
as a footnote). Code: `app/strategy_signal/` (`library.py`, `evaluate.py`,
`store.py`), `app/routers/strategy_signal.py`, `templates/strategy_signal.html`,
`static/js/strategy_signal.js`.

- **Config is one JSONB row per strategy** (`strategy_signal_strategies`,
  lazy `CREATE TABLE IF NOT EXISTS`, the portfolio-profile pattern), validated
  into shape by `store.clean_config`; sources are checked against the live
  catalog, so only an existing metric can be saved.
- **A metric is a source, or A op B (+ − × ÷, not nested), with an optional
  transform.** Sources: `surface:<column>` = every ranked column of
  `surface_metrics_core` via `surface.get_catalog` (levels, `chg_d`, `chg_1w`,
  `z` — the existing derived metrics), and `index:<spx|vix|vix9d|vix3m>` =
  index_ohlc closes. One transform: `pctile_252` (the previous 252 session
  closes, ties half, no partial window). **Adding a metric = an entry in
  `INDEX_SERIES` or `TRANSFORMS`**, or a new surface column (appears on its own).
- **Values are RAW** (not the OO page's vol-point scaling): thresholds come
  from research on the raw columns.
- **One clock**: an index bar is stamped at its END (label + 5 min), matching
  the surface's point-in-time quote_time, so VIX / iv_30d divides one instant.
- **Daily = last observation per session**, including the session in
  progress, so a daily chart's last point is the value the decision uses.
  Past index sessions short of their own close are dropped
  (`market_calendar.is_complete`). `market.get_daily` is NOT reused: it omits
  the session in progress and rebuilds its whole-table rollup on every new
  bar, which on a 5-minute refresh is every refresh.
- **The schedule is NOT the signal** (2026-10-16, reverses the weekday gate
  below). `weekdays` (stored key unchanged, so no migration) is now the
  SCHEDULED entry days, plus optional `entry_times` `[{day, time}]`
  (09:30–16:00 ET, several per day). `decide` never reads them for the state;
  it reports `scheduled_today` only. A Wednesday strategy whose conditions
  pass on Thursday reads TRADE on Thursday, live and on a past date.
  `market_state` now equals `state` (kept for older readers). A strategy with
  no conditions reads its first state every day.
- **The top of the page is a weekly calendar + standalone cards.** `display`
  is `calendar` | `card` (mutually exclusive). Rows saved before these fields
  read back with defaults in `store.with_defaults` (calendar, no times) — the
  JSONB is never rewritten. A calendar strategy: one mini card per (day,
  time) in its 30-min row; a day with no time in a top "no time" row; NO day
  at all → shown beside the calendar, never nowhere (`ssPlace`). Every
  card reads `e.decision` — one decision, three places, gate-checked.
  The time line and today's column use ET via `Intl` (`ssEt`), the line is
  measured from the DOM (rows grow with cards), shown only live, on a session
  day, inside that day's own hours (`board.session`, so an early close ends
  it at 13:00); a past date shows no line and marks the evaluated weekday.
- **Risk graph images**: `strategy_signal_images` (BYTEA, FK ON DELETE
  CASCADE) — never in the JSONB. `images.prepare` decodes with Pillow (the
  decoded format is trusted, not the name), keeps the original, makes one
  ≤480×300 WebP thumb. URLs carry `?v=<upload ms>` and are served
  `immutable`. The editor STAGES upload/remove and Save sends them after the
  config; a failed image step keeps the panel open on the saved strategy.
- **Layout (full/two columns) and collapsed sections are localStorage**
  (`ss.layout`, `ss.collapsed`) — per screen, the Wall's convention. Order
  is the server's `position` (▲ ▼, unchanged). Opening a section resizes its
  charts explicitly: a chart drawn while hidden otherwise stays 0 px wide.
- **Trade Definition** (Phase 1.5, 2026-10-17): an optional `trade` object
  in the same JSONB (`v: 1`; `None` when empty, and on rows saved before it —
  `with_defaults`). Entry notes, legs, profit target, stop, exit fields,
  management notes. **Information only: `decide` never reads it** (gated:
  identical decisions with and without, live and past). Entry REUSES the
  schedule (`ssEntryText`), never a second copy. A leg is `{id, side, right,
  qty, dte, strike: {method: delta|atm|offset|same, value, ref}, note}`:
  delta is the MAGNITUDE, the chain side comes from `right`; "same strike as"
  holds the other leg's STABLE id, so reordering cannot repoint it, and a
  removed target is refused (server) and flagged (editor), never silently
  repointed. Nothing is inferred between legs. Target/stop units are % / $ /
  points with the basis in WORDS — never assumed. One formatter
  (`ssTradeRows`, partial `_strategy_signal_trade_row.html`) feeds both the
  hover popover and the section panel (collapsed by default).
  The popover opens after 220 ms, closes 300 ms after leaving, and the
  pointer may move into it; the card click still navigates; an ⓘ shown only
  under `(hover: none)` toggles it without navigating. **Its visibility is
  its `:style` object, not `x-show`**: `x-show` hides at once but shows a
  frame later, so a close inside that frame left an EMPTY popover on screen
  (intermittent — found by running the gate repeatedly); and a string
  `:style` would replace the whole attribute. On scroll it follows its card
  and closes once the card leaves the scrolling area (`.ss-main`, not the
  window — under the top bar is off screen). The gate dispatches `scroll`
  itself: headless virtual time does not reliably deliver the native one.
  **Phase 2 will need** (deliberately not built): an expiration rule per leg
  (nearest listed to the DTE, at-or-after, or exact; what 0 DTE means on a
  day with none), a strike-rounding / delta-tolerance rule and which delta
  (chain-reported vs model), price basis (mid / natural / mark) and quote
  staleness limits, the contract multiplier, and a STRUCTURED basis for
  % targets (credit, debit, max risk) before any of it can be computed.
- ~~**The decision** weekday first~~ (superseded above). Each signal condition has **one threshold per state but the
  last**; the first state whose conditions all (AND) / any (OR) pass wins, the
  last state is the fallback. **Missing is unknown, not false** (three-valued),
  and an unknown level reads **NO DATA** rather than falling through to a lower
  allocation. Manual requirements are shown on every state but the last and
  never change it. The decision uses the latest intraday value within 5
  sessions; `stale` flags data older than the session that should be latest.
- **Not yet a reader of the OI / volume / price tables, and when it becomes
  one, mind the rebuild** (noted 2026-11-17): the 5-minute `spx_oi_5min` /
  `spx_price_5min` rows for TODAY are rewritten every 5 minutes in session
  (all 78 written on the first cycle, unprinted bars blank). A live read can
  land mid-rewrite. The OO page cannot hit this (a vendor backtest never
  contains today); this page, which reads today live, can. Ask the
  Open_Interest side whether the rewrite is one transaction before relying
  on it.
- **`/board` is the one call**: each source fetched once for the deepest
  lookback any strategy asks of it; a failing metric is reported on that
  metric, never the page. Intraday charts are capped at 3 months.
- **Every section shows WHY** (2026-09-26): a checklist row for each
  condition — its value, what it needs, pass / fail / no value, a
  multi-level condition listing every level — and a summary naming the
  verdict, then whether today is a scheduled day, stated as information
  (the entry-day row and "blocked by the day" went with the weekday gate,
  2026-10-16). A card carries one phrase only when the state did not come
  from the market ("a signal value is missing"); still no values.
- **Charts shade the decision zones** of that one condition (the state each
  value range leads to, at alpha 0.13), not the combined decision; with
  several conditions the chart says so. `=` shades nothing.
- **`/board?as_of=DATE` re-runs everything at that day's close**: its
  weekday, its last observations, charts ending there; the surface query is
  bounded above and every series clipped at the day's end. The page's date
  picker pauses the 5-minute refresh and shows a "not live" banner.
- **The topbar is the page's own markup around `_nav.html`** — the partial is
  the menus only. This page first shipped with the bare include (no brand,
  no grey bar); `check_nav` now fails any page without the Equities Live
  block, with Equities Scan and Equities Wall listed as known offenders
  (the list may only shrink; Backtest Portfolio got its topbar 2026-11-23).
- **The panel opens on `editing`, never by nulling `draft`** — the Alpine
  teardown trap again (found by the browser gate: 13 TypeErrors on close).
  Selects whose options arrive by `x-for` after the model need `:selected`.

Gates: `check_strategy_signal.py` (offline, VPS-safe),
`check_strategy_signal_ui.py` (Edge, clicks, the real router's board over
fabricated bars; `can_skip`; maps `requestAnimationFrame` to `setTimeout`
like `check_oo_notes_ui`) and `check_strategy_signal_sql.py` (store +
image handlers on a temporary Postgres; `can_skip` without initdb — set
`PG_BIN`). **The SQL has not run against a real
index_ohlc/surface table** — no Postgres here; the first VPS load is its test.

## Factor Trades: metric filters (2026-09-26)

A population filter on a third (or fourth) metric's RAW `daily_features`
value, `<` or `>`, ANDed, up to four. Regime filtering: the same heatmap over
only the rows where, say, `ret_5d > 0.05`.

- **It removes rows and never re-bins.** A trade's cell comes from its stored
  `bin20_` column in `tt_bins`, so a filtered heatmap has the unfiltered one's
  cell boundaries. Bin-based filtering (per ticker) is a different question
  and is not designed out.
- **ONE builder for every query: `Population` in `factor_trades.py`.**
  `max_strike` used to be hand-written into eleven statements with
  hand-numbered placeholders (`$3`, `$6`, `$9`…); every trade-selecting
  statement now asks `Population.sql(start)` for its `PopSQL` (join, where,
  args), numbered from its own args. The client twin is `populationBody(src)`
  (six request builders used to spell out `max_strike`). **Adding a
  population filter = one place server-side, one client-side.**
- **The join is `LEFT JOIN LATERAL (… daily_features … LIMIT 1) df ON true`,
  keyed on `tp`** — `trade_paths tp` is the one alias every population query
  has (the grid has no `c`). LIMIT 1 so the join can never multiply a trade.
  NaN counts as no value (`NaN > x` is TRUE in Postgres); values are cast to
  float8. Performance depends on an index on `daily_features (ticker,
  trade_date)` — see the VPS check in the commit that added this.
- **The random baselines filter too** (settled with the user): "within this
  regime, do my cells beat random?" A baseline from outside the regime
  credits the regime's effect to the cells. Filtered zone ⊂ filtered universe
  per date, so the exact-count match still holds. Exit-only reuses the zone's
  entries and gets it automatically.
- **Guard:** names are checked against `metric_filter.daily_feature_columns()`
  — the SAME function `/api/factor-analysis/columns` now calls to build every
  metric dropdown — and forward returns are refused by name as well
  (`is_outcome`): one slipping through would be lookahead.
- **"No value" and "failed the threshold" are reported apart**
  (`filter_report`, per window, against the population without the metric
  filters; each filter counted on its own). `/run` reports over the whole
  heatmap population, `/zone` over the zone — portfolio mode has no `/run`.
- **Percentiles (`/filter-stats`) are TRAIN WINDOW ONLY** — test rows would
  leak into the threshold. Over binned rows with a trade path at the anchor,
  before exit rules and cells, so they do not move with the rail. No units
  map, by decision: it would rot across 100+ metrics.
- **Min n is on, default 50, with a slider** (Factor Analysis' rule: below it
  a cell is hatched and out of the colour scale), plus the share of non-empty
  cells below it — half the grid hatched says the filter is too aggressive.
- Filters are echoed by every endpoint, stored on saved cards (rail rows in
  the cfg snapshot, the echo in the payload), shown on the run card, in
  every CSV header (`_csvPopulationRows`; the trade CSV now has a `#`
  provenance block too), and a locked card over a different population
  raises its own banner (`lockedPopMismatch`). Portfolio mode keeps the
  filter rows; the signal list's n is labelled `n(FA, unfiltered)`.

**Min strike (2026-11-07)**: `entry_price >= min_strike` beside max strike
(rail: one row, two fields, `.ft-pair`; blank = off). It is a `Population`
bound like max_strike, so every trade-selecting statement gets it from the
builder — heatmap, zone, baselines, suite, grid, filter report — but through
`_pred`, the metric filters' NaN-safe predicate (`NaN >= x` is TRUE in
Postgres; max_strike's bare `<=` needs no such guard). Appended after
max_strike so a request without it is byte-identical to before. Echoed by
/run /zone /suite /grid; on the card, in `_popKey`/`_popText`, every CSV's
population block (`# min_strike`, `none` when off) and saved cards (a card
from before restores as off). A locked card refetches with ITS OWN floor
(`populationBody(src)`), never the rail's. min > max is refused.

**The trade CSV carries the selection's metric values (2026-11-07)**: per
trade, the primary (and secondary) raw value and `<metric>_bin` (0-based cell
index at the run's n_bins — the `# cells` numbering), and every filter
metric's raw value; portfolio runs get the filter metrics only (said in the
header). Fetched AT EXPORT TIME from `POST /trade-values` for the distinct
(ticker, trade_date) keys — /zone and every page load are untouched (a
design call; the cost is one request per export). The raw values come
through `Population`'s own daily_features join and column expression (the
keys aliased `tp`), so a filter value in the file is the value the filter
judged; bins through `_collapse_expr`. NaN/no row = blank. A metric that is
not a daily_features column, a forward return, or a metric with no
`bin20_` column is listed in `# metric values missing`; a failed request
writes `# metric values,UNAVAILABLE: …` and exports without the columns.
Gates: `check_ft_filters_ui` (values derived from each key, so a row given
another key's value fails — planted, it does), `check_ft_values_sql` (the
endpoint and the min-strike fragment on a temporary Postgres; `can_skip`,
needs initdb — **it has not run on the dev box that wrote it**). On the
VPS (root, no initdb) run it with `--live`: the same questions against the
existing OI database, READ-ONLY (default_transaction_read_only=on, a write
proven refused first), real keys sampled and each value compared with a
plain per-key lookup; NaN prices as VALUES lists. Live mode cannot plant a
NaN daily_features value or a metric with no bin column, so it checks those
only where the real tables happen to have them.

Gates: `check_ft_population.py` (offline) drives /run, /zone and all three
baselines, /suite and /grid, in signal AND portfolio mode, against a
recording fake pool: with no filters every statement is byte-identical to
the previous commit's code (`--ref`, default HEAD — so it is a pre-commit
check; after the commit it compares the builder with itself and says so);
with filters every trade-selecting statement carries both filters and
max_strike with each placeholder pointing at its own threshold.
`check_ft_filters_ui.py` clicks it in Edge against the real handlers'
payloads (`can_skip`). **Headless virtual time does not run Alpine's
transition frame**, so a hide-after-show via `x-show` never lands there:
assert on content, not visibility.

## Factor Trades: sector filter on the result panes (2026-11-07)

A DISPLAY filter over trades already in the browser — no request, no
refetch, no change to which trades exist or how they are sized. A chip row
above the stat rows (one chip per bucket, plus Unassigned when a zone holds
a ticker the map lacks), all on by default, drives every result pane:
equity & drawdown, annual P&L, exit reasons, avg return by entry price,
trade activity, P&L distribution, ticker breakdown and the stat bar —
EDITED AND LOCKED alike (a comparison looks at the same sectors on both
sides). Not the heatmap, the parameter grid or the baseline suite: those
are where cells and policies are chosen, and a sector filter must not steer
that. The filter persists across the train/test toggle and metric switches.

- **The map is `app/factor_sectors.py`: the 11 GICS sectors plus Crypto,
  Broad index and Bonds** (14; the user's call, 2026-11-07 — a first
  "what moves together" taxonomy of 17 was rejected as unrecognisable).
  Separate buckets only where GICS fails: Crypto (MSTR MARA RIOT CIFR COIN
  HOOD), Broad index (SPY QQQ IWM DIA ARKK), Bonds (TLT IEF). 2023 GICS
  applied (V/MA/PYPL Financials, WMT/COST/TGT Staples, UBER Industrials);
  sector ETFs at full weight in their own sector. Products with NO GICS
  sector are placed by judgement and say so in the file: country ETFs and
  VXX → Broad index, GLD/SLV → Materials, USO/UNG → Energy. 121 tickers;
  ALL AMC APLD CORZ ETHA GME IBIT QBTS removed (not in daily_features).
  Served by `GET /api/factor-trades/sectors`. The page diffs it against
  `/api/factor-analysis/tickers` (`SELECT DISTINCT ticker FROM
  daily_features`) and prints what is missing either way under the chips.
  A file, not a table, by decision: reviewable as a diff.
- **The chips are the site's `.chip` (theme.css: `--raised`, `--accent`
  when on) in a wrapping row — NOT `.ft-chip`.** That class is the
  Configure-sweep chips', defined later in the page with a fixed 88px
  monospace width and an ellipsis, so the first build's sector chips
  inherited it: names clipped, monospace, no side padding, and the sweep's
  hard-coded `#2a5a82` "on" blue. The UI gate now asserts no clipping, the
  page font, even padding, `--accent` when on, and wrapping at 420px.
  The Configure-sweep chips now wear `.chip` too, and `.ft-chip` is gone.
  **No page-local blue is left**: `#2a5a82` / `#3a7ab0` were hard-coded in
  three rules (the sweep chips, `.ft-btn.primary` — Run, Run suite, Done —
  and `.ft-savebtn`), all converted together to `--accent` with white text
  (theme.css's `.btn.primary`), by the user's rule: all or none, hover
  included (`#2980b9`, theme.css's value). The UI gate fails if any
  element paints either old value or a primary hovers differently.
- **Size once, then filter.** A trade's size is min($/trade, daily cap / N)
  with N the day's DISTINCT tickers across every sector (not firings — a
  ticker under several cells is one position). The page sizes the whole
  zone once (`ftStampSizes`, through `_computeDollarSeries` itself), stamps
  `usd_size` on each trade, and `_computeDollarSeries` keeps a stamped size.
  No other caller stamps, so for oi_analysis and every other page it is the
  old path (gated against HEAD's function). Re-sizing a filtered subset was
  the trap: fewer names per day, bigger positions, and sector curves that no
  longer add up to the total.
- **With every chip on the page is exactly what it was**: `zoneView()`
  returns the zone itself, the server's aggregates are shown and the equity
  pane is `_renderSecEquity`. Only a narrowed selection swaps in
  `ftSectorView`: the browser's copies of `/zone`'s single-window
  aggregates (`_window_stats`, `_price_bins`, `_pnl_dist`,
  `_ticker_breakdown`, `_exit_breakdown` — the last two pulled out of
  `/zone` into functions so they can be held to; `/zone` byte-identical to
  before) over the kept trades. Those are the SUBSET'S OWN stats, not its
  contribution, and the page says so.
- **Equity pane**: grey = every sector (the unfiltered curve); 1–4 chips
  selected → one line each in the first four of `SignalThumb.SLOT_PALETTE`
  (no new colours, by decision — sixteen lines are unreadable whatever the
  palette); 5+ → one combined line. Each line's drawdown is drawn in its
  colour on the right axis and labelled as not additive. The legend is
  HTML, read off the same state as the chips — one control, not two.
- **Peak sector exposure** follows the chips (2026-11-07, the user's ask):
  every sector with all on, that sector's OWN peak with one chip (click
  through to see which burst), the largest single-sector peak among
  several. Shown with its share of the WHOLE book open that session — the
  denominator never narrows with the chips. The peak is the
  largest dollar amount one bucket had OPEN on one session — entered on or
  before it and not exited before it (`[entry, entry + ceil(exit_bar/390) −
  1]`), i.e. what a cap checked at entry would see, same-day entries
  included. Higher than the Trade Activity pane's peak, which counts only
  what is held over a close; the ⓘ says so. It is the number Part B's cap
  will be set from.
- **Exit reasons is three charts and ONE label column** (2026-11-07, the
  user's ask): share of exits, avg hold, avg return (new: `avg_ret`, the mean
  `ret` of the trades each rule closed — server `_exit_breakdown` and
  `ftExitBreakdown` alike, gated equal). The rule names are drawn once,
  `#ft-exit-labels`, laid out from the share chart's plot area after every
  render, so they follow resize and full screen; the charts hide their y
  axes, keep their own x axes, never rotate ticks (a taller tick row moves a
  chart's rows off the labels). Avg return is signed, bars both ways from a
  `--muted` zero line; the other two stay left-anchored. No value labels: the
  hover gives all three values and n on every chart. Row colour = the rule,
  identical on all three. The UI gate measures label-to-bar alignment in all
  three, in and out of full screen (a planted 2 px offset fails it).
- **`dollarStatsAll`** keeps every sector's dollar figures: the suite's
  policy-row check compares against it, since the suite never filters.
- Pre-existing, noticed and left: the equity pane's "DD" checkbox (`showDD`)
  is not read by any renderer; the pane's subtitle claimed "locked grey,
  edited colour" though only the edited zone is drawn (subtitle corrected).
  `FactorCharts._renderSecBubble` keeps its old chart when given no tickers,
  so the page destroys it first (`_renderBubble`).

Gates: `check_ft_sectors.py` (offline, node: the map; `/zone` before/after
the refactor; every browser aggregate equal to the server's with all chips
on and to the server's Python on a subset; stamped sizes; per-sector P&L
adding up to the total, and the fixture proving re-sizing would differ;
`_computeDollarSeries` unchanged for unstamped trades; peak exposure against
a day-by-day count) and `check_ft_sectors_ui.py` (Edge, real time, clicked:
chips, stat bar, every pane, legend, locked row, TRAIN→TEST, "all").

**Part B, the concurrent sector cap, is BUILT, off by default** (2026-11-07;
the LEVEL is the user's to pick from the per-sector peaks — never default
one). Rail input *Sector cap ($)*, blank = off; one dollar figure for every
sector. It lives INSIDE `_computeDollarSeries` (an optional 5th arg, built
by `ftCapOpts`; absent = the old path exactly, which every other page
uses), so the stat bar, panes (`equityDollarParams.ft.cap`), grid and suite
size with one function. Holds: zone trades from `exit_bar` (`ftNights`);
grid combos and suite windows ship `h`/`hw` (one code per trade,
`_hold_pack`, base-64) plus `calendar` (the tt_bins sessions, = /zone's
`trading_days`). Memo keys go through `_sizingKey()` (includes the cap and
whether the sector map has loaded). Saved cards snapshot `sectorCap`; a card
from before it restores as OFF. The status line under the peak
(`capText`) reports scaled entries, sector-days bound and the worst
overshoot. **Provenance**: every export's population block (`_csvPopulationRows`,
beside max_strike and the filters) writes `# sector_cap` — `none` when off, and
"not applied" when set before the sector map loaded; every run card, edited and
locked, shows `capCardText()` (the rail's cap sizes both). **Soft, and the overshoot compounds**: each entry passes the cap
by at most one share, but on a name priced above its allocation those
1-share minimums stack for as long as they are held. Gate:
`check_ft_sectors` "cap" (sizes equal an independent Python reference;
planted earlier-days-only and desired-not-rounded variants must differ;
never skipped; peak = cap + reported overshoot) and "policy" (the REAL
/suite's policy row equals the stat bar, through the page's own methods,
cap off and on, to the cent; calmar to 1e-5 because the suite ships prices
at 4 dp; holds stripped must break it). The design that was agreed: GREEDY (each
position sized against the actual sizes already open in its sector), with
same-day entries in one sector scaled together against the room left
(they share the entry anchor, so they are simultaneous), exposure measured
with the ROUNDED dollar size, never skip a trade, 1-share minimum always,
sector ETFs at full weight, applied in the grid and the baseline suite at
the rail's setting but not swept. Sizing is a sequential browser loop
already, so greedy costs what the "vectorised" version would (~1.5 ms per
combination-window at 12,000 synthetic trades). What it does cost: the
grid and suite must ship each trade's hold per combination and the session
calendar (the grid's `dates` are entry dates only). Measured on a synthetic
221-combination × 5,430-trade grid (the `GRID_MAX_RETURNS` 1.2M limit):
returns alone 39 MB resident / 13.6 MB JSON / 5.1 MB gzip; holds as a JSON
int array +27% resident (→ ~174 combinations at the same budget); holds as
ONE base-36 string per combination +3% resident, +9% JSON, +18% gzip
(→ ~214). Ship the string.

## Equity IV: raw and relative skew (in progress, 2026-12-30)

The pipeline (Open_Interest `d8bbeb9`) stores two new families beside the
strike-normalised slope (`skew`): `skew_raw_{t}d_{a}_{b}` = iv_a − iv_b
(`vol_decimal`) and `skew_rel_{t}d_{a}_{b}` = iv_a / iv_b − 1 (`ratio`), each
with `_z_63` / `_z_252`. Positive = A is richer; `atm` is the forward ATM.
Phases agreed with the user: **A** metric integration — done; **C** surface
grid (raw/relative views, z estimator matching the pipeline) — done
2026-12-30 (the user's VPS parity run: 31,088 comparisons, no calculation
failure; the stale / missing stored z it found are all legacy IV metrics);
**D** skew curves and term — done 2026-12-30, awaiting the user's review.
- **Virtual raw put/call** (`skew_raw_{t}d_25p_25c`, `_10p_10c`): NOT stored —
  they are exactly −rr_{t}d_25 / −rr_{t}d_10, z included. `_add_virtual` in
  `equity_iv.py` adds catalog entries (`virtual: {source, sign}`) only where
  the rr column exists, and `_expr` emits `(-m."rr_…")`; every reader goes
  through `_expr`, so filters, sort, histograms, rails, series and retarget
  work unchanged. **Never interpolate a catalog name into SQL except through
  `_expr`** — a virtual name is not a column. `/unusual` ranks a virtual entry
  only when its source family (risk_reversal) is not also ranked.
- **`WING_NODES` needed `25c_atm`, `10c_atm`, `10p_10c`** (A-first naming);
  without them `_flags_for` returns no flags and a fabricated node is shown.
- **Display units are client-side** (`EQ_DISPLAY_UNITS`): raw shows as vol
  points, relative as %, base forms only. The catalog's `units` stays the
  stored unit. Relative skew pivots at 0 (a `ratio` otherwise pivots at 1).
- **Scanner thresholds for these two families are typed in display units**
  and converted at `commitFilter` (`eqToStored`); the wire, presets and saved
  structures keep STORED values, so nothing saved changes meaning. Every other
  family is still typed as stored — changing that is the user's decision.
- Labels (`eqMetricLabel`) lead with the family, lower case like every other
  family name: `raw skew · 30d · 25P − ATM`, `relative skew · 30d · 25P / ATM
  − 1`, `skew slope · 30d · 25P→ATM`, ` ·z63` on z; other families show their
  column name. Family pickers are alphabetical by what they show
  (`familyOptions()`; `families` itself is untouched — fallbacks read [0]).
- **Pickers: the METRIC is the selection, the family follows it**
  (`syncFamilies`, `EQ_PICKER_PAIRS`, run after the catalog and on a `$watch`
  of every metric var). The defaults had drifted (history opened on family
  `skew` with `iv_30d_atm`). Every picker `<option>` also binds `:selected`:
  a `<select x-model>` whose options arrive by `x-for` (or whose `x-if`
  renders later) otherwise shows its FIRST option while the model holds
  another value.
- The scatter tooltip over a cluster titles "N tickers" and heads each
  section `── TICKER ──`; one dot keeps its ticker as the title.
- **Known, not fixed** (older than this work): the universe scatter
  (`renderGlobalScatter`) destroys before `$nextTick` and creates inside it, so
  two renders in one tick throw "Canvas is already in use" (eq-gscat).
  `check_eq_pickers_ui` allow-lists exactly that message and prints it.
- **Phase C, the surface grid** (`surface_grid` in `equity_iv_surface.py`).
  Views `iv`, `iv_minus_atm` (raw skew; the id kept, still the default),
  `iv_rel_atm` (relative), `z_` of each, `chg_1d`/`chg_5d` (unchanged).
  **The z IS the pipeline's estimator**, not a second one: the window is the
  ticker's last 63/252 equity_metrics 15:45 rows strictly before the date (the
  SPINE, fetched first, surface and ATM LEFT JOINed onto it — a missing day is
  a NULL in the window, never a reason to reach further back), ≥ 21/63 valid,
  sample stdev, NULL at sd ≤ 1e-12, extrapolated history INCLUDED, each past
  day normalised by its own ATM. It follows the Z window; the History window
  no longer reaches the grid. **Computed in Python** (`grid_measure`,
  `grid_window_stats`, `grid_baselines` — operation for operation the
  pipeline's `_skew_spread` / `window_stats`), over one bounded fetch, so it
  is testable without Postgres: `check_grid_z` lifts the pipeline's own
  functions out of the Open_Interest checkout by AST and requires EXACT
  equality. The today query is now a LEFT JOIN to ATM (a node with no ATM row
  still shows its IV). A skew cell's `extrap` = node OR the 50-delta ATM
  proxy (`extrap_node`, `extrap_atm` both sent); iv/change cells keep the node
  flag. Two decimals for iv / raw / rel / z (1d/5d unchanged); units in the
  heading (`gridHeading`), not the cells. **No caching**, by the user's
  decision — response times to be measured after deployment.
- **`scripts/check_grid_z_parity.py --live`** (the user runs it on the VPS,
  read-only): the real handler vs stored `iv_*`, `skew_raw_*_atm`,
  `skew_rel_*_atm` and their z at all six tenors × 10p/25p/25c/10c, both
  windows, 15:45 and an intraday bucket; every z discrepancy classified
  against a reference recomputed from STORED history by the script's own
  transcription (never the dashboard's functions — a reference calling the
  code under test would excuse its bugs). Plus 15:45 surface/ATM coverage
  (start-of-dataset vs GAP, partial days) and per-bucket retention from
  equity_atm. `--selftest` is a gate; `check_grid_z` runs the live path end
  to end over a fake database with planted defects.
- **Phase D, `/curve-band`** gained `measure`: `skew` (by delta) takes
  `iv` (default, its SQL untouched) | `raw` | `rel`; `skew_term` (by tenor at
  a wing) takes `raw` (default, as before) | `rel`; `term` is iv only; any
  other pairing is a 400. Today's skew values are computed by the grid's own
  `grid_measure`, so curve, grid and stored columns are one number. History:
  SQL (`_SKEW_SQL`) transforms each past row by the ATM of its OWN (date,
  snapshot, dte) before `percentile_cont`; non-finite inputs and an ATM below
  1e-12 (relative) are NULL, never a NaN in a percentile. With exclude
  extrapolated a skew row is dropped when the node OR the 50-delta ATM proxy
  was fabricated (`_PROXY_JOIN`); IV rows only for the node. That is the BAND
  policy and differs from the z's on purpose (the z includes extrapolated
  history) — do not unify them. The term-skew band therefore now also drops
  proxy-fabricated sessions, which it did not before. Page: `cbMeasure`,
  `termMeasure` (`termKind` stays term | skew_term; `termView`/
  `setTermView`), units vol_pts / ratio_pct, a y-axis title per measure,
  `eqCurveZero` (zero inclusive; the axis `beginAtZero` for skew), "slope"
  wording for raw skew removed.
- **The IV bands ignore non-finite observations** (2026-12-30, the user's
  ask): the skew curve at `measure=iv`, the IV term panel and its ATM line go
  through `_finite_sql`, so a NaN / ±Infinity IV is NULL — before, Postgres
  counted it in `n` and sorted it above every value, lifting the upper
  percentiles. Valid observations pass untouched: `check_curve_band` holds the
  guarded bands equal to the old SQL on all-valid data, and equal to the
  same data with the invalid rows deleted when they are planted.
- Gates: `equity_iv_dryrun` (`check_skew_families`), `check_tenor_retarget`
  (virtual + new families), `check_eq_skew_display` (node, shipped JS),
  `check_eq_pickers_ui` (Edge: every picker pair on load, late render,
  preset, tenor, in code, by hand; the cluster tooltip; the curve panels per
  measure), `check_curve_band` (the handler's REAL SQL on DuckDB vs numpy
  percentiles; also the grid's spine SQL and z on a real engine).

## Equity IV: resizable rows, readable grid and headers (2026-12-30)

- **Rows** `universe` (scatter | universe panels), `history` (rails |
  History), `bands` (Tent / Skew curve / Term), `surface` (Sticky | grid),
  `path` (Path | Spot–vol) carry `.eq-rz` + `data-rz` + `x-init="rzInit($el)"`.
  `eqRzInit` (equity_iv.js) adds a height handle under the row and one width
  handle between each pair of panels (absolute children of the grid, so they
  take no cell). A drag sets **`--rz-h`** (the panels' MINIMUM height) and
  **`--rz-cols`** (grid columns as normalised fr weights) on the ROW; the
  existing grid/flex layout and Chart.js's resize observer do the rest. The
  media queries set columns outright, so a stacked layout ignores the weights
  and the width handles hide. Minimums: 240px a row, 260px a panel (wider for
  the universe and history rows, `EQ_RZ_MIN_W`).
- **Shared default height** `--eq-row-h: 407px` for the History row and the
  three below it (the History row's own height before this, measured in
  Edge). The universe row is `--eq-row1-h: 765px`, cross-section | six panels
  at 2fr | 1fr, the six panels 2 across × 3 down (each ~250 × 250 at 1600px,
  their old size); stacked (≤1100px) the scatter keeps 509px
  (`--eq-row1-h-stacked`). **Saved layouts carry `_v`** (`EQ_RZ_VERSION`, 2):
  a store older than that has its `universe` entry dropped ONCE on load and
  every other row kept — bump the version (and say which rows) whenever a
  row's default changes in a way an old saved size would hide. Visuals in rows are
  `flex:1 1 0` so a row can shrink below the visual's natural size; History's
  sub-panes keep 130px; the surface grid scrolls inside its panel.
- **Saved** in localStorage `eqiv.layout.v1` (`{row: {h, cols}}`), only by a
  drag — never by a structure, a help note or full screen. *Reset layout*
  (page controls) removes it and the row variables.
- **A help note in a resized row**: `holdNeighbours` now also freezes the
  panel's OWN visual (`flex: 0 0 <h>px`) while its note is open, so the
  panel lengthens instead of the chart shrinking; `releaseNeighbours` undoes
  both.
- **Pane-specific exceptions to the chart type scale** (2026-12-30, the user's
  call): the Term panel (all three views) and Sticky-strike draw NO axis
  titles — buttons and tick units carry the meaning, and the room goes to the
  plot. The skew curve keeps both titles.
- **Surface grid**: 12px cells and headers (headers weight 500), rows ≥ 22px,
  right-aligned tabular numerals, header row and tenor column sticky, scroll
  inside the panel.
- **Chart typography is one scale** (`EQ_TYPE` 12 ticks / 13 axis titles / 12
  legends / 13 tooltips / 12 annotations; `EQ_TYPE_MINI` 11/11/11/12/11 for
  anything inside `.eq-quad`). Every chart is built through **`eqChart()`**,
  never `new Chart()` directly: `eqTypeset` sets the sizes and recolours only
  GREY text (`eqIsGrey`; primary `#C5C5C5`, secondary `#B5B5B5`), so semantic
  pink / blue survive. Text a plugin draws itself uses `eqNoteFont(chart, w)`.
  Ticker bar, cross-section footer boxes, presets, `.eq-lbl`, the colour ramp
  and the rails are 12px labels (`#B5B5B5`) / 13px values (`#D5D5D5`), semantic
  colours kept.
- **Headers**: `.eq-section-sub`, `.eq-lbl` in panels, the "?" and full-screen
  icons `#B5B5B5` 12px; inactive `.seg-btn` / `.p-seg` in panels `#C5C5C5`
  12px; active stays theme blue; disabled stays dim. Titles unchanged.
- **`check_orphaned_handlers` reads any line indented exactly four spaces and
  starting `name(` as a method definition** — keep module-level code's
  statements off that shape (assign or `return` the call), or it reports a
  false orphan.
- Gate: `check_eq_layout_ui` (Edge, real pointer events on the handles;
  defaults, header and grid styles, height/width drags with minimums, charts
  resizing, a help note and full screen in a resized row, a structure, a real
  reload restoring sizes, Reset). Planted: no save, no reset, no shared
  default, small grid text — each fails it.

## Equity IV: cross-section presets belong to structures (2026-12-30)

The scatter's quick-access buttons are a STRUCTURE's `scatter_presets`
(JSONB payload of `equity_structure_presets`, through the ordinary structure
Save — no separate storage, nothing in localStorage): each `{label, x:{b,z},
y:{b,z}, color?, why?}`. `color` absent = leave the colour alone (the seven
defaults); `''` = none; a user-added preset always records it.
- **The seven former hardcoded buttons are `DEFAULT_SCATTER_PRESETS`** in
  `app/equity_presets.py` (moved out of the page JS), sent with `/structures`
  as `default_scatter_presets`. A structure with NO collection (built-ins, rows
  saved before this, a request without the field) lists the defaults,
  flagged `scatter_presets_default`; **an EMPTY list stays empty** — "none" and
  "never set" are different. `clean_scatter_presets` validates (trimmed,
  non-blank, ≤ 40 chars, unique ignoring case; shape-only columns); a bad
  collection is a 400 and writes nothing. The collection is passed through
  `resolve_preset`, not retargeted: the page retargets a preset to its tenor
  when clicked (`applyPreset`, alias first, as before).
- Page: `presets` is the WORKING structure's collection, deep-copied in on
  `applyStructure` (so a copy or an edit never reaches the listed structure),
  the defaults on the neutral page. "+ Add preset" opens a name box and
  appends the scatter as it stands; × deletes without applying; changes show
  "unsaved" until the structure is saved. Applying a preset touches only the
  scatter's axes, forms and colour.
- Gates: `check_scatter_presets` (real handlers, in-memory table),
  `check_eq_scatter_presets_ui` (Edge, clicked; a reload; planted no-copy,
  not-saved, delete-applies and empty-means-default each fail one of them);
  `check_tenor_retarget` checks the seven defaults against the catalog.

## "?" help notes: one style, in the flow (2026-12-30)

Every expandable help body opened by a "?" button — Equity IV (19 panels,
`.eq-note`) and Equities Scalp (5, `.sc-note`) — wears `.help-note` from
`theme.css`: 14px, `#D5D5D5`, line-height 1.6, weight 400, 14px/16px padding,
paragraphs as `.help-p` (0.7em apart). The page classes keep only the box.
**Equity IV's note is IN THE FLOW now** (it was an absolute overlay over the
bottom of its panel — the user's call: at readable size it covered the chart
and scrolled inside a clipped box). The panel grows; its NEIGHBOURS in the
same grid row are held at their pre-open height (`holdNeighbours` on the "?"
click, measured before the note shows; `releaseNeighbours` from each panel's
`x-effect`, so Esc releases too) — stretching would resize their charts. The
quad's rows are `minmax(min-content, 1fr)` with `min-height:100%` so an open
note in a small panel grows its row instead of overflowing. Full screen
scrolls. Hover tooltips (`title`, ⓘ) are not these notes and are untouched.
Gate: `check_help_notes_ui` (Edge: computed style on both pages; each Equity
IV note opened by click — not clipped, inside its panel, covers no canvas,
neighbours keep their height, collapses and releases, Esc).
`equity_iv_help_audit.md` (repo root) is the 2026-12-30 content audit, for
the user's review; no help TEXT has been changed.

## The topbar nav: six categories (2026-09-24)

One partial, `templates/_nav.html`, included by all 17 page templates — it is
the only file with nav markup, so this was one edit rather than seventeen.
Seventeen links in a row became six disclosure menus: **SPX · Factor · Equity
· Scalp · Backtest · Research**.

- **A category name is a button, not a link.** It has no page of its own, and
  the alternatives are inventing a landing page or promoting one child.
- **`nav_active` is unchanged and is the KEY, not the href.** Every page
  passes the same string it always did, so no page template and no route
  moved. The three Equities pages are on the other service and their key
  (`/equities-live`) is deliberately not their path there (`/`), which is why
  an item carries `live` separately; the href is still built from
  `request.url.hostname` and `live_port` (the box is reached by both Tailscale
  IP and name).
- **Plain JS (`static/js/nav.js`), not Alpine**: every page has its own
  component on `<body>`, and a nested one here would be a second thing for
  every page's gates to know about. The W3C *disclosure navigation* pattern —
  `aria-expanded` on the button, ordinary links Tab reaches — not
  `role="menu"`, which takes links out of the tab order and is for
  application commands.
- **The bubbling guard is load-bearing.** The category listener sits on an
  element containing the button, so a key the button handled arrives again
  with focus already in the menu: Down opened the menu, landed on the first
  page and stepped straight to the second, and **every arrow moved two**.
  `if (e.target === b) return;`. Only a browser could see it — found by
  driving the keyboard in headless Edge, and the gate now checks the guard is
  still there.
- The current page's category wears the accent; the page is marked again
  inside its menu, with a `::after` dot so it is not marked by colour alone.

Gate: `scripts/check_nav.py` renders every page and asks a person's
questions — is this page's key in exactly one category, is that category the
marked one, is the page marked once inside it, are the names buttons, do the
hrefs go anywhere, and does the nav link to any key no page claims (which is
what a renamed route leaves behind).

## Equities Scalp: the filter pane (2026-09-23/24)

**Two defects in a row, the first concealing the second.** Worth reading
together, because the second was invisible until the first was fixed.

**1. The ranges (2026-09-23).** `col_ranges` is keyed two ways, deliberately:
the pivot's columns under their ROLE key (`noise`, `ratio`, `price`), with
ranges taken from the rows the table is drawn from; and every metric the date
holds under its OWN NAME, from one grouped aggregate over the date
(`min`/`max`/`percentile_cont(0.5)`/`count`). The pane lists metrics by name
(from `/meta`, queried live) and looks each one up by name. Before this, only
the role-keyed columns had ranges, so every metric row read **"not on this
date"** with its ≥/≤ buttons disabled, and the only working row was the
DERIVED one (`$ vol/min`), whose key is its own. Live since `c6f4741`, which
introduced the pane — nothing to do with the metric cull, though the symptom
invites that reading. A metric that is present but entirely null still gets
no range and says so in the same words: there is nothing to screen on either
way.

**2. The constraints were never sent (2026-09-24).** `loadCandidates()` built
the query without `filters`, so a pane constraint lived only in the browser:
the chip appeared, the number was accepted, and the count never moved —
`> 0.40` and `> 40` behaved identically because neither was asked about. The
endpoint's half was complete all along (parses `filters`, pulls the named
metric into the pivot, evaluates it in the same loop as the sliders, reports
it inert if it could not run). It was hidden by defect 1: with every ≥/≤
button disabled, no pane constraint could be created — and `$ vol/min`, the
one metric that escaped, has a named SLIDER, and sliders were always sent.

**Gates, one per half.** `scalp_dryrun.check_filter_pane_ranges` asks the
page's own question — for each metric `/meta` lists, is there a range under
that exact key — and then that screening on an unchosen metric runs, is
reported active rather than inert, and rejects.
`scripts/check_scalp_filters.py` drives the SHIPPED page JS in node with the
network stubbed and reads the URL it builds; a source check would have passed
against the broken version, since the word "filters" appears throughout the
file.

**Export CSV on Ranked candidates** (2026-10-12) writes the table's rows —
passing only, or every row with `passes`/`excluded_by` when *show excluded* is
ticked — in its order, with its column labels, values as held. It builds its
request with the SAME `candidateQuery()` as `loadCandidates()` (a second copy
of the filter wiring is how the pane's constraints went missing once), and
when the endpoint's 600-row `limit` cut the table short it asks again with
`limit=5000`. Gated in `check_scalp_filters.py`.

**Reduced page, lookback, $ vol/min profile (2026-11-03).**
- `HIDDEN_SECTIONS` (top of `app/routers/equities_scalp.py`) is the one
  switch: the page route passes it, the template leaves those panels out of
  the jump bar and the DOM (`{% if '<id>' not in hidden %}`), the JS skips
  their fetches (`shown(id)`, from `window.SC_HIDDEN`). Markup, JS and
  endpoints are kept; empty the list to get the page back. Shown: Candidates,
  Replay, Ticker detail. The render gates pass no context, so they still
  check every panel.
- **/candidates aggregates over a window**: `window` (1/5/10/20, default 10)
  sessions ENDING at `date`, `stat` median | p25, per symbol per metric with
  `percentile_cont` (the /health pattern), in ONE statement (`day` → `obs` →
  `agg` → pivot). Derived columns ($ vol/min) are computed PER SESSION and
  then aggregated — never a product of percentiles. `n_sessions` per row;
  the pane's ranges (`metric_ranges`) and the sparkline follow the window.
  `window=1` is the old single-date result. The export name carries
  `<end>_<N>s_<stat>`. **p25 is the strict reading for a FLOOR only**
  (spread, $ vol/min); for a ceiling (`max_noise_bps`) it is the lenient one.
- **Ticker detail's profile has a 4th series, $ vol/min, on its own axis
  (`y3`)**: per bucket, `shares_per_min` (intraday) × that session's
  `reference_price` (daily_metrics, one value per date so the join cannot
  multiply rows), averaged across sessions. The parts come from
  `scalp_columns.DERIVED`. The monthly scope has no profile chart, so it has
  no $ vol/min.

## Equities Wall (`/wall`) — a rotation list (2026-11-06)

The whole watchlist (up to `WALL_MAX_SYMBOLS` 300) on ONE page, one row per
symbol: **ticker | spread bar | p90 in cents**, nothing else — no price,
prints, volume, sparkline or stale-quote marker. It replaced the grid of
small tapes (100 a page): the user sweeps the list alphabetically and works
whatever clears a minimum spread, and nobody was reading the prints. **It is
for watching** — no broker reference anywhere (gated).

- **Columns flow DOWN, then across** — CSS multi-column (`column-width:250px`,
  rows `break-inside:avoid`, 16 px, monospace, tabular numerals), read beside
  the DAS watchlist. Never a CSS grid (fills across). No height on the list:
  the browser balances the columns. At 2560 wide: 9 columns × 34 rows, 544 px
  — fits full screen and maximised; a 1440 laptop scrolls (5 × 60).
- **Two thresholds, presentation only**, saved with the list:
  `min_spread_cents` = floor (10–120, default 59; a saved 0 — the old "off" —
  reads as 59) and `wide_cents` (40–300 step 5, default 120). Below floor →
  dimmed 0.3 IN PLACE (`--dim` bar); floor..wide → tape blue; ≥ wide → tape
  pink (`TAPE_BLUE`/`TAPE_PINK` from `tape_theme.js`, set as CSS vars). Below
  the floor wins when floor > wide. The slider ranges must equal
  `WALL_FLOOR_*` / `WALL_WIDE_*` (check_wall).
- **A 30-SECOND WINDOW, DRIVEN BY ITS p90 (2026-11-09, the user's spec).**
  The latest quote made rows flash (20c, 57c, 35c, four repaints a second).
  The user rests limit orders inside the spread and is filled when it GAPS,
  so the question is "how wide does it get, often enough to catch" — a
  name at 20c that gaps to 57c a few seconds in thirty is a good one, and a
  mean or median (~35c) would dim it under a 59c floor. So: per symbol, a
  ring of `WALL_BUCKETS` (300) buckets of `WALL_BUCKET_MS` (100 ms), each
  the spread STANDING AT ITS END, CARRIED FORWARD through silence (a quote is
  a step function; empty buckets would make quiet names vanish) — so it is
  TIME-weighted, not quote-weighted. p10 / median / p90 are nearest-rank (a
  spread that actually stood). The row: a bar ANCHORED AT ZERO running to
  p90 on the common scale (wide = right-hand end), the row's colour at 34%
  up to p10 and full strength from p10 to p90 (22% below the floor, unless
  marked — a marked row is never dimmed), a 2 px `--text` tick at the
  median, the number p90. Long = wide, mostly dim = steady, mostly bright =
  jumpy. The bright part is never under 0.6% of the track
  (`WL_MIN_BRIGHT_PCT`), so a flat name keeps a sliver. **It first shipped
  FLOATING from p10 to p90 (425dbf0) and was reversed the same day, by the
  user**: length encoded variability, so a name steady at a dollar was a
  hairline and a jumpy 20–57c name a fat bar — the eye went to the wrong
  rows. Both segments are ONE element's `linear-gradient` (`--c` the tier
  colour, `--a` the dim strength, `--p` the p10 boundary as a share of the
  fill), not two elements: a second element is a third binding on every
  row, every frame. **The floor, the wide
  colour, hide below floor and widest first all compare p90** — the number
  read is the number that lit the row. `WALL_WINDOW_S` 30, `WALL_PCT_LO/HI`
  10/90 are the user's STARTING values, single-sourced in live/config.py and
  sent in the hello's caps (the page copies nothing); no UI control, by
  decision. **No dim delay or hysteresis**: the window is the smoothing, one
  mechanism. The tape wall's one-minute median (removed in d56f7b9) is the
  wrong statistic and stays gone. A dead feed carries its last spread
  forward — correct, that quote still stands. Clock: a quote is bucketed by
  its own timestamp clamped to [newest bucket, arrival]; the ring is rolled
  to the wall clock when read.
- **Marks**: a click toggles green (`--success`); "made money today". Memory
  only — no table, endpoint or browser storage (gated); a marked row is never
  dimmed or hidden.
- **Hide below floor**: off on load; drops dim rows (not marked ones), the
  rest reflow. **Sort**: A→Z on load; widest first (by p90) re-sorts on
  every frame — the frame IS the 2 s clock, no timer of its own — ties
  alphabetical, unquoted last.
- **Export CSV** (2026-11-12): one click, no dialog, a browser download
  (`wall_YYYY-MM-DD_HHMM.csv`, US Eastern via `Intl`, whatever the browser's
  zone) for pasting into a DAS watchlist. Rows whose p90 clears the floor —
  `wlTier`'s test, the one that lights a row — in the DISPLAYED `order`, so
  widest-first exports widest-first. Marks and hide-below-floor change
  nothing. One ticker a line, CRLF, no header, no quoting, no BOM. Disabled
  when nothing clears the floor. `check_wall_ui` clicks it A-Z and
  widest-first with hide on and marks set; an export that ignores the
  display order fails it.
- **Removed**: pages and `WALL_PER_PAGE`, pane width, window, spread share,
  the per-pane scale override and its controls, the tape rings and sampling.
  An entry's old `scale` is CARRIED unused in the file (`clean_scale`) so the
  first save does not discard it; `window_s`/`spread_share` are dropped.

**QUOTES ONLY, per channel, on the shared socket.** `Hub._wants(sym)` is the
one answer: pane or scan → T+Q, wall only → Q. Every add/drop (acquire,
release, scan_set, wall_set) takes `_wants` before and after the change under
the lock (`_diff`) and sends only the difference; reconnect subscribes each
symbol on its own channels (`_params`). So a pane opening on a wall symbol
sends `T.` alone and closing drops `T.` alone (Q stays for the wall); the scan
likewise. Before this every tier took both channels and a pane on a wall
symbol sent nothing. `tier_in["wall"]` trades stay 0.

**Server**: `WallSym` holds the window and the last two-sided quote
(crossed/one-sided dropped and counted — the previous spread goes on
standing); every quote taken, nothing sampled. `WallRunner` ticks every
`WALL_TICK_S` **2 s** (was 0.25 s; not slower, the user's call — a name just
opening up must show); it computes every window ONCE a tick (`windows()`)
and each socket's frame is `{ev:"tick", at, syms:{sym: [p10, median, p90] |
null}}` with only the symbols whose window differs from what THAT socket was
last sent; a new socket gets all, immediately on connect; the frame goes out
even when empty. Whole cents go as ints. **Wire, as Starlette sends it
(compact JSON): 17 bytes a symbol (`"AAPL":[20,35,57]`) against 11
(`"AAPL":57.0`)**; all 300 changing is ~5.4 KB a frame every 2 s, against
~3.6 KB four times a second before. Measured (`measure_wall_capacity.py`,
300 symbols, ~8,100 quotes/s — the 300 busiest names — spreads jumping 1–4×
so the windows move): ingest ~27 ms/s (was ~18: the ring write), windows +
frame ~3.5 ms/s, ~3% of a core here, ~6% on the VPS. Browser
(`check_wall_ui`): a tick changing all 300 rows ~46–59 ms through Alpine's
flush (was ~29–44: the tick element and two style strings a row; the row's
hover text is set on mouseenter, not bound, which saved ~20 ms), but one
every 2 s instead of four a second. **Its render limits are budgets, not
measurements** (the user's rule: a gate that fails at random stops being
trusted): a full 300-row repaint under 20% of the 2 s frame (400 ms) at the
MEDIAN, a 40-row tick under 50 ms at the median; the worst sample is
printed, never asserted. Under the parallel suite the full repaint ran
90–110 ms median with single runs past 300 ms, and the old limits (100 ms
median, 50 ms WORST) failed now and then. Gates: `check_wall` holds the window
to a brute-force step-function sampler on random feeds (bursts, silences,
gaps longer than the window), plus the carry-forward, time-weighting and
clock cases; planted quote-weighting and empty buckets each fail it.
`check_wall_ui` measures the bar (starts at 0, ends at p90, boundary at
p10 from the computed gradient, both segments' colour and dim strength),
the tick and the number from the rendered rows, and holds the user's cases:
20c gapping to 65c is lit and kept by hide-below-floor; a name steady at $1
draws longer than it and mostly dim; a flat 55c keeps its 0.6% sliver.
Planted: a floating bar, no 22% below the floor, no minimum sliver — each
fails it.

The watchlist is server-side (`data/wall_watchlist.json`, written whole via a
temp file and rename); `WallRunner.apply()` is the one path that sets the hub
tier, the file and every open page. One browser socket a page (`MAX_CLIENTS`
8); `x-init="init()"` is NOT on the body (it would run init twice).

Files: `live/wall.py`, `live/wall_store.py`, `live/wall_runner.py`, the wall
tier and `_wants` in `live/hub.py`, `/wall/*` in `live/main.py`,
`templates/equities_wall.html`, `static/js/equities_wall.js`. Gates:
`check_wall.py` (21 cases: per-channel subscriptions for every tier pair and
reconnect, frames, store, sliders = clamps, executed row functions, markup),
`check_wall_ui.py` (Edge, 77 assertions at 2560×1440, 2560×1300, 1440×860;
`can_skip`).

## Equities Scan: hidden, and held only while open (2026-11-06)

**Not in the nav** — `nav_hidden` in `_nav.html` (one list, the
`HIDDEN_SECTIONS` pattern; remove the key to restore). Its route, page and
tier stay. Reason: the nav links `//<host>:8001/scan`, and through the
Cloudflare hostname port 8001 is not forwarded, so the link never reached
the page. `check_nav`'s `HIDDEN_KEYS` holds that a hidden page's nav marks
nothing.

**The scan tier is held only while a scan page is connected.** It was never
eager at startup (nothing restores it — the page fills it with Seed/Apply),
but once filled it stayed held until the next restart, page or no page. Now
`ScanRunner` remembers the list (`wanted`), releases it
`SCAN_IDLE_GRACE_S` (60 s) after the last scan socket closes, and re-holds it
when one connects; a refresh inside the grace sends nothing upstream. Minutes
nobody watched are a gap in the grid. Gates: four cases in `check_live_hub`
(released, refresh does not churn, release spares pane/wall symbols, per-tier
counters). `/status` now carries `tier_in` (lifetime arrivals per tier,
counted before the wall's sampling); `scripts/live_rates.py` turns two
readings into rates — read-only, safe on the VPS in session.

### Surface metrics exploration (P6, in progress)

Phases (approved 2026-09-15): **P6a** server groundwork — done; **P6b** ranking chart —
done; **P6c** added metric rows — done; **P6d** per-row filters — done. **P6 is complete**; no
separate doc (user, 2026-09-15) — explanations live in tooltips (BH, Spearman vs Pearson,
common coverage only; `surfTip`, coverage dates and chance counts read from the data). **P6c** add-a-metric rows (generic "nice"-step auto bins, units
formatting); **P6d** per-row filters with row/page scope (row default; page scope shows the
trades a coverage gap would drop); P6e docs.

**`public.surface_metrics_core`** (verified by the data owner): 110,258 rows, 545 MB, 458
DOUBLE PRECISION columns, PK (trade_date, quote_time) + index on trade_date. Clean: no rows
on non-trading days, 78 bars per session 09:35–16:00, no NaN, no zeros — none of the
index_ohlc validity machinery applies. Start-labeled, aligned with index_ohlc (spot at T =
spx_open at T). NULL before a metric's coverage, **never gaps after**, so a missing value
is either "before coverage" or "no bar" (a 09:30 entry). Coverage moves with backfills —
`surface.get_catalog` reads each metric's first non-null date (index walk, ~4 s on the VPS,
cached; a full scan is no faster) and rebuilds when the table's first date, last date **or
row count** changes — dates alone missed a mid-range insert during a live backfill. An
UPDATE into existing rows is not detected. **Never hardcode coverage dates**.
**`surface_metrics_catalog`** is a real table (PK column_name); the repo CSV was diffed
identical on 2026-09-15. Ranked set = catalog minus families `meta`, `spot`, `forward`
(452 of 462); `log_ret` kept. Column names reach SQL only from that set.

**Entry bar: the entry's own bar, no lookahead (confirmed 2026-09-15).** Every metric is
point-in-time at quote_time with backward-looking windows, so `BAR_RULE =
"at_or_before_entry"`, `LOOKAHEAD_CONFIRMED = True`; the `previous_bar` alternative was
removed and a request naming it gets a 400. The bar is on the entry date only — never the
prior session.

Stats (`surface_stats.py`): pairwise n, distinct entry bars (effective sample, reported not
corrected), Pearson and Spearman r + p, Benjamini-Hochberg for both over every metric
computed (a hidden family is still a test). **Vectorised by null pattern**: columns sharing
a null mask (one group per coverage start) form a dense submatrix; P/L is ranked once PER
GROUP (ranking it once globally corrupts late-starting metrics' Spearman — gate-planted);
p from `special.betaincc` (Pearson) and `special.stdtr` (Spearman) as scipy does. VPS: the
per-metric scipy loop took 2.5 s; locally the rewrite does 2,097 × 452 in ~75 ms. Matches
per-metric scipy to r 2e-14 / p 1.6e-12 relative (gate: 1e-12 / 1e-9), not bit-identical.
The join (26 ms, fully cached, PK backward scan) needs no index or column reduction. Endpoints `GET /surface/catalog`,
`POST /surface/rank`, `POST /surface/values` (values fetched for ALL loaded trades, so a row
follows page filters without another call). `scripts/measure_surface_rank.py` is the
read-only VPS timing script for the 458-column join.

**Ranking chart (P6b)**, a card below the sections. Ranked on the server only when *Rank
metrics* / *Recompute* is pressed, for the current filtered trades; a later filter or
coverage change marks it **stale** (signature of the filtered rows + common start), no
auto-request. The **headline states prominently how many trades have a metric bar**, split
into "entered before coverage" and "no bar at the entry time" (on the OO log ~1,348 of
2,097; before ranking it states how many predate the metrics in view). Bars: fixed 12 px,
horizontal scroll, y axis in its own fixed chart beside the scroller; sorted by |value| of
the chosen method (Spearman default / Pearson); form filter; legend toggles single families
(hidden families re-pack; BH still counts them); opacity = `obBarAlpha(n, max n in view)`.
**BH is a faint dashed line after the last bar surviving q 0.05** (sorting method) — no bar
outlines (the user found white borders abrasive). BH is not a pure |r| threshold (adjusted p
depends on n), so survivors need not be a contiguous run: `obBhBoundary` puts the line after
the last survivor. Non-survivors left of it get a **prominent warning box**, not a footer
aside: metrics sharing a coverage start share n, so later-starting forms (z-scores) sit
SYSTEMATICALLY at the low end of n and fail at an |r| that passes for levels — the box names
their forms and n ranges. (An earlier note calling this "rare" was wrong.) **Common coverage only** sends
only trades from the latest `min_date` among metrics in view, and states its cost first:
trades in [earliest start, common start) that some metric in view would lose. Family hues
(`surface.FAMILY_GROUPS`, 8 groups for ~14 families; unassigned → grey "Other") and form
labels come with the catalog response — the page JS names no family (the dropped-scope
guard enforces it). **Reactivity trap, hit twice:** anything derived from data kept outside
the Alpine proxy must read a reactive value or it never re-renders — `OB_DATA.idx` →
`idxTick` (the headline was blank), `OB_DATA.rank` → `surf.result` in `surfView()` (the
footer and BH warning were blank on screen while direct calls, and so the node gates,
returned the right text). Gates call methods directly and cannot see this; only a rendered
check can. The fixed y-axis column needs `min-width:0; overflow:hidden` or its canvas's
intrinsic width widens it (~290 px) and shifts every bar.

**Added metric rows (P6c).** A ranking bar click or the family-grouped dropdown adds a
section row below the ranking card. The row fetches that ONE metric for EVERY trade in the
log (`POST /surface/values`), stores it as client column `surface__<name>` (never in the
payload whitelist), scaled to display units by `surface.UNIT_FORMATS` (vol_decimal ×100 →
vol pts, log_return ×100 → %; unit list sent with the catalog). From then on it is a
registry-shaped entry in `sectionMetrics()` — binned, filtered and drawn by the built-in
section code with no request. Bins: `ROW_AUTO_BINS`, Premium's rule with `steps: "nice"`
(1/2/2.5/5 × 10^k around span/24, edges cleaned to 12 significant digits, label decimals ≥
step's). Header: column, catalog description, n with a value, step, "data from"; OLS slope
is stated per bin step. A duplicate add scrolls to the row; a failed fetch leaves an error
row; a new log refetches every row (a log token discards late responses); remove drops the
column, bins and charts. The section card is one Jinja macro (`metric_section_card`) shared
by built-in and added rows. Rows are not saved with a strategy.

**Per-row filters (P6d).** Each added row with values gets a dual slider (display units,
step = bin step / 10) and a scope toggle. **This row** (default) narrows only that row's
charts — page count, stats, other sections and the active-filter count are untouched.
**Whole page** adds a range spec to `activeSpecs()` like a sidebar filter, so once narrowed
every trade WITHOUT a value is dropped (the old app's Filter Scope trap). While page scope is
selected the row states the cost against the page's other filters: trades with no value,
split "entered before its data starts" / "no bar at the entry time" — before narrowing
("moving the slider will drop N") and while narrowing ("dropping N"). Reset-all resets row
filters (keeps scope); removing a page-scoped row re-filters the page.

The **Market-data checks** pane is collapsed by default (header toggles it).

### OI / volume / price metrics (in progress, 2026-11-17)

155 metrics from four tables in the **open_interest** database, beside the
452 surface (IV) metrics: `spx_oi_daily`, `spx_price_daily` (one row per
trade_date), `spx_oi_5min`, `spx_price_5min` (per (trade_date, quote_time),
09:30-15:55), described by `spx_metric_catalog` (PK (table_name, metric)).
Built by the user's Open_Interest project. Phases (agreed 2026-11-17):
**P1** server, read-only — done; **P2** values into added-row histograms on
the analyzer page — done (the main step); **P4** ranking per section on the
server, with FILTER GAIN — done 2026-11-18; **P5** four ranking sections
(IV, OI, Volume, Price), ONE button, Filter gain in the sort toggle, and
ONE combined "add a metric" dropdown over all 607 grouped IV / OI / Volume
/ Price (the user's call, 2026-11-18 — not four scoped dropdowns: a metric
must be findable without knowing its category; it keeps the panes small)
— done 2026-11-19 (used and approved by the user; off-state re-recorded);
**P3** Backtest Portfolio (one search box, results grouped IV/OI/Volume/
Price, "add a metric") — done (approved by the user in the browser);
**P6** checks and docs — done. **The feature is complete.** **What the user does with
it**: ranking is triage; the HISTOGRAMS are read for a run of bars at one
edge with a lower average and enough trades — p-values are not read, so
histogram correctness (units, binning, counts) beats statistical polish.
- **RULES THAT LOOK ARBITRARY AND ARE NOT** (the user asked for these to be
  written down, 2026-11-19, so they are not "improved" away; each is also
  stated at its code):
  1. **Filter gain's 40 % cap** (`FG_ONE_SIDED` ends at 40, `FG_BOTH` at 20
     from each end). It is the ONLY thing stopping the score preferring
     "remove 90 % of the trades", which always maximises the remaining
     average and is never a filter. NOT a tuning parameter.
  2. **Filter gain's sign-flip walk** enforces "a contiguous block starting
     at the edge". Without it, a metric whose OUTERMOST bin is GOOD but
     whose next few are bad scores well on a deeper cut once the good bin is
     averaged away -- a real shape the user has an example of and would not
     trade (the rule would throw away the best trades with the bad).
     `check_filter_gain` fails if either rule goes, and pins the cut lists.
  3. **Row T for a trade on date T** is lookahead-free ONLY because the
     Open_Interest build already shifted it: row T holds open interest as of
     T-1's close and volume from session T-1. Nothing on the dashboard side
     can verify this (no as-of stamp to check); it relies entirely on the
     build's own assertion. Reading T-1 here would be a session staler, not
     safer.
  4. **The ten unsurfaced levels** (total_oi + nine; `surfaced = false`):
     raw levels whose yearly distributions barely overlap, so a percentile
     cut on one is a DATE filter in disguise. Their transformed forms are
     served. Honoured per row, never recomputed.
  5. **The grid mismatch**: surface is 09:35-16:00, these tables
     09:30-15:55, so the two ends of the session disagree about what
     exists -- a 09:30 entry has OI / volume / price values and no IV; a
     16:00 entry reads the 15:55 row here and its own 16:00 bar there.
  6. **Why only these metrics have a third missing-value reason**: they
     have nulls AFTER coverage (the spot guard; per-bar-of-day z warm-up);
     `surface_metrics_core` has none (its owner verified it), so an IV null
     is only ever "before its data starts" or "no bar".
- **Code:** `app/oo_backtest/spx_metrics.py`, `GET /spx-metrics/catalog`,
  `POST /spx-metrics/values` `{id, bars}`. The EXISTING open_interest pool
  (`get_oi_pool`, `OI_DATABASE_URL` — confirmed on the VPS). No pool or a
  failing database: 503, and the page says "OI, volume and price metrics
  unavailable" beside the dropdown — a STATE, not logged as an error; the
  surface metrics are untouched. The surface code (`surface.py`, its
  endpoints, its catalog response) is unchanged except UNIT_FORMATS.
- **Ids are `<source>.<metric>`** (`oi_daily`, `oi_5min`, `price_daily`,
  `price_5min`); surface ids stay bare column names, so nothing saved before
  moves. The composite key is structural: `spot` is in two tables (both
  unsurfaced). No served name collides with the 452 (user, 2026-11-17).
  Row keys and canvas ids replace the `.` (`spx_oi_5min__pct_x`).
- **Catalog read LIVE** (the user's decision): served = `surfaced` true PER
  ROW (10 unsurfaced levels -- total_oi and nine that drift -- sit inside
  surfaced families; 16
  `ingredient` rows), table one of the four, column present and numeric.
  Unsurfaced = not computed, not counted. Refusals are reported by name.
  Cache key: each table's first/last date and row count + an md5 of the
  catalog's rows (built_at included). The 5-minute job writes all 78 of
  today's rows on its first cycle (unprinted bars blank), so the count moves
  once a session. **The surface cache's key still has no catalog term** — an
  edit to `surface_metrics_catalog` waits for a new bar or a restart.
- **Sections** (`spx_metrics.SECTIONS`): OI = oi + oi_spot + cross (70),
  Volume = volume + volume_spot + cross (53), Price = price_trend +
  price_range + price_momentum + price_vol (45). `cross` is in BOTH (155
  unique, 168 displayed); its BH p will differ per section (P4) — say so where
  shown. Family colours are the eight validated hues, distinct within a
  section (`spx_metrics.FAMILY_GROUPS`, served with this catalog, not with
  the surface one).
- **Joins, taken on trust from the build (it asserts both every run):**
  daily = the row dated the ENTRY DATE, whatever the time — row T is already
  shifted (OI as of T-1's close, volume from T-1's session), so T-1 would be
  staler, not safer; 5-minute = last row at or before the entry time on the
  entry date (point-in-time at quote_time: that bar's spx_open, yesterday's
  OI and volume). Grid mismatch, documented not fixed: a 09:30 entry has
  these and no surface value; a 16:00 entry reads the 15:55 row here.
- **Nulls AFTER coverage exist here** (unlike surface_metrics_core): the
  spot guard (spx_open NULL/NaN/<=0 nulls the 12 spot-relative levels —
  index_ohlc writes NaN, so it recurs) and per-bar-of-day z warm-up. So
  `/values` returns `present` per bar and the page counts THREE reasons —
  before its data starts / no bar (daily: "no row for the entry date") / a
  bar or row but no value in it — in the row's subtitle, the whole-page
  scope cost and the skipped text (`missingCounts`, `missingWords`, a
  per-trade `surfpresent__<id>` column). Surface rows have no presence
  column and keep their two reasons word for word. Coverage is ONE date per
  metric (the first value at any bar); trades after it that a late-warming
  bar misses are the third reason, never "no bar".
- **Units** (`surface.UNIT_FORMATS`, additive — no RANKED surface metric has
  any of them; the surface catalog's price/int columns are all in excluded
  families): `pct` ×100 "%", `days` 1 dp, `index_0_100` 1 dp, `price` 2 dp,
  `int` 0 dp **with `integer: true`**: an int row's nice steps are 1/2/5 ×
  10^k, k >= 0 (`obNiceSteps(…, integer)`) — a 2.5 step on integers puts two
  values in some bins and three in others, a staggered run of bars that is
  only the step (the user acts on exactly that shape). Axis labels carry no
  unit, by decision (the user reads values off the sliders; obFmt untouched).
- **The dropdown** in the ranking card lists IV first, then OI · family,
  Volume · family, Price · family (a cross metric under OI and Volume, one
  id). Both catalogs load on each new log.
- **Gates:** `check_oo_backtest` → `check_auto_bins` (integer cases; TRAP:
  the same integers without the flag get 2.5 and staggered bins) and
  `check_spx_rows` (node, stubbed server: id request, pct ×100, int whole
  steps, three reasons adding up, date wording, cross in both, presence
  column removed, new log, database down). `check_spx_metrics_sql` (temp
  cluster: per-row surfaced, refusals, coverage with NaN and a later gap,
  bar/date joins with `present`, 400/503, cache on catalog edit and new row;
  `--live` read-only on the VPS: the agreed counts, every coverage date
  against its table, sampled real entries vs a per-key lookup; and the
  rank endpoint per metric against the values endpoint + scipy + the
  filter-gain reference, BH per section, with its timing). The temp-cluster
  mode has not run on the dev box (no initdb). `--live` ran clean on the
  VPS 2026-11-18 (P1/P2 part; its expected `not_surfaced` is 26: 16
  ingredients + total_oi + the nine drifting levels).
- **P4: `POST /spx-metrics/rank`** — /surface/rank's body plus optional
  `from: {section: date|null}` (each section's own coverage start: only
  trades entered on/after it are in that section's sample, and a start on
  one section moves no other's figures). One SQL per source
  (`spx_metrics.matrix_sql`, all its columns, chunked) into one matrix over
  the distinct entries; `rank_sections` runs `surface_stats.stat_rows` per
  source (distinct entries = DATES for a daily table, bars for a 5-minute
  one) and `with_bh` per SECTION — each section its own BH family; a cross
  metric is computed once per start and has the same r, p and filter gain in
  OI and Volume but each section's own adjusted p. `surface_stats.rank()` is
  now `stat_rows` + `with_bh` over every metric: the surface numbers are
  unchanged (check_surface_stats), its rows just gain the filter-gain
  fields. The page reads none of this until P5.
- **FILTER GAIN** (the user's spec, 2026-11-18; `surface_stats.filter_gain`,
  a third sort beside Pearson and Spearman — Spearman stays the default).
  What the user acts on is a CUTTABLE EDGE, which whole-range correlations
  miss (flat over 80 % and bad at one end scores poorly; a clean stairstep
  whose worse side still makes money scores well and is not a filter).
  `improvement = n_removed × (kept_mean − removed_mean) / n_total`, $/trade
  — the rise in the average P/L per trade from not trading that block — over
  20 cuts: left and right 5..40 % by 5, both-sides 5..20 % from EACH end.
  **The 40 % cap is the mechanism** (removing nearly everything always
  maximises the kept average and is never a filter) — never relax it.
  Pairwise (trades with a value and a P/L), MIN_N as the correlations, below
  it None. **Cuts are at VALUE boundaries** (tied trades — a daily metric's
  whole date — fall on one side, as "metric < X" does): a nominal p % takes
  the deepest boundary removing AT MOST p %, the ACTUAL share is reported,
  repeats are one cut, an empty cut is none, a both-sides cut needs a block
  at each end. **Sign flip**: each family is walked from its shallowest cut
  and only the contiguous run with gap = removed_mean − kept_mean < 0
  counts; the first gap ≥ 0 stops it, so a GOOD outermost bin in front of
  bad ones scores 0 on that side. Family score = best in its run; metric
  score = best of left/right/both; ties go to the shallower cut, then left,
  right, both. Row fields: `filter_gain`, `fg_side`, `fg_removed_pct`
  (actual), `fg_n_removed`, `fg_removed_mean`, `fg_n_kept`, `fg_kept_mean`,
  and the rule `fg_lo` (skip value < it) / `fg_hi` (skip value ≥ it) — the
  row reads "+$75/trade · right 30 % · removed 300 @ $25 · kept 700 @ $275".
  Comparable WITHIN one backtest only (dollars per trade) — the header must
  say so (P5). Train/Test: the page sends `rankIdx()`, so Train view ranks
  train trades, as the correlations do. Computed per DISTINCT entry bar
  (counts and P/L sums per bar, once per request), so a sweep costs its
  bars. **Measured** (dev box): one log, 2,100 trades × 452 — correlations
  0.16 s, filter gain 0.20 s (NOT noise: per-metric numpy overhead, ~0.45 ms
  a metric; the argsort is not shared with Spearman, whose ranks come from
  rankdata over a block); a sweep, 300,000 trades / 3,400 bars × 452 —
  correlations 9.3 s, filter gain 0.35 s. Batching all columns in one sort
  would cut the 0.2 s; not done, by judgement. Gates: `check_filter_gain`
  (a literal per-trade reference, `scripts/filter_gain_reference.py`: the
  worked example, sign flip both ends, both-sided, the cap, ties with the
  actual share, two/three values, constant, below MIN_N, 250 random metrics
  field by field, per-bar = per-trade) and `check_spx_rank_sections` (pure:
  sections, cross identical but own BH, per-section BH, a start narrows only
  its section, daily distinct entries = dates).
- **P5: the "Metrics vs P/L" card** (was "Surface metrics vs P/L"; the split
  gate finds it by that title). ONE controls row for every pane: the button
  (`rankAll()` — /surface/rank and, when the OI catalog loaded,
  /spx-metrics/rank, side by side, the SAME `rankIdx()` trades, so Train
  view ranks train trades everywhere; its label stays "Rank metrics" /
  "Recompute", which the gates click by), Spearman | Pearson | **Filter
  gain** (`surf.method`, shared), the form toggle (shared; the union of all
  four catalogs' forms), Common coverage only (shared toggle, each pane its
  OWN start — `spxCoverage(s)` from that section's metrics in view, sent as
  `from[section]`). Then "Add a metric": a search box (`addQuery`, name or
  description) narrowing the ONE dropdown, optgroups `<section> · <family>`
  (IV first; a cross metric under OI and Volume), and a count. Then the panes:
  **IV keeps every function, id and state it had** (`surf`, `surfView`,
  `surfFooter`, `#ob-rank-chart` / `-axis` / `-inner`, OB_CHARTS.rank) — the
  gates drive those; the OI / Volume / Price panes are an `x-for` over
  `spxSecs()` with their own functions (`spxView`, `spxHeadline`,
  `spxFooter`, `spxCommonText`, `spxStale`, per-pane hidden families in
  `rk.hidden[s]`), ids `ob-rank-chart-<s>` etc., rows in
  `OB_DATA.rankSec[s]` (each row's `column` is its id, `label` its name).
  **Every pane is 168 px** (2026-11-19, the user's call — was IV 320, the
  sections 240; the scroll down to a histogram row and back was the cost).
  Height is bar LENGTH only: bars are 12 px wide and the pane scrolls
  sideways, so 452 bars fit at any height. Both draw through ONE `drawRankChart(o)` (the old
  renderRanking body, parameterised; the IV config is unchanged). Filter
  gain: bars by $/trade from 0, zeros counted not drawn, no BH line, no "what
  is BH?", footers say "$/trade, comparable within this backtest only"; the
  hover leads with `obFgLines` ("Filter gain +$75.00/trade · right 30.0% ·
  removed 300 @ $25.00 · kept 700 @ $275.00" and the rule in display units)
  — under Spearman/Pearson the same line follows the correlations. A cross
  metric's hover (`spxCrossNote`): also ranked in the other section, same r,
  p and filter gain, its own BH-adjusted p. The OI catalog unavailable: no
  OI / Volume / Price panes, the button ranks IV alone. Gate:
  `check_rank_panes` (node). Browser gates green (notes 21, sweep 152, split
  262); off-state re-recorded 2026-11-19 after the user's review (see the
  off-state gate section).
- **The off-state recording** was re-recorded for P2 on 2026-11-18, after
  the user approved it in the browser (see the off-state gate section): a
  new request per load (`/spx-metrics/catalog`, stubbed 404 there) and the
  new error line, nothing else. (The aria-label change is not something
  the walker records.)

### Heatmap: the IV z-score views (3mZ / 1yZ)

Found uncommitted, dated 2026-10-25, author not remembered; kept by the user
on 2026-11-19 ON CONDITION it is gated like the rest. `GET
/api/heatmap/iv_zscore` (replaced the unused `/node_stats`): per node,
(IV at the viewed snapshot − mean) / stddev_samp of that node's **15:45**
IV over the 90 / 365 calendar days ending ON the viewed date ("as it read
that day" — so at 15:45 the viewed value is in its own sample, and |z| can
never exceed (n−1)/√n; the live gate asserts exactly that). Blank z, each
named in the hover: no IV at the node, n under 20, stdev ≤ 1e-6. **The colour
is a FIXED ±3 scale** (clamped; `zCell` in heatmap.js): a scale stretched to
each snapshot would make a colour mean a different thing on every date — the
same reason the drifting OI raw levels are unsurfaced on the OO page. The
user's reasoning; never make it adaptive. A malformed date/time is a 400
(was a 500). Gates: `check_heatmap` (handler on a recording fake pool, page
in node; planted window-off-by-one, a ±6 scale and swapped blank reasons each
fail it), `check_heatmap_sql` (a temporary Postgres vs a Python reference;
not yet run on the dev box — no initdb) and its `--live`.

### What `main.index_ohlc` actually looks like

5-minute bars, SPX/VIX/VIX3M/VIX9D full OHLC, 2017-01-01 → present.

- **Bars are labeled by start time.** 09:30 is the first bar; the 15:55 bar spans
  15:55–16:00, so its close is the session close. 16:00 rows are partial/NaN and never read.
- **Every non-trading day has 78 rows of zeros** (weekends and holidays alike). The table
  is a complete calendar scaffold with real data written only into sessions.
- **Holidays also carry 19–25 "artifact" VIX bars** — stale/partial rows on closed days.
  Not data. The calendar names them for what they are: values written while the market was
  shut, reported as artifacts with no threshold involved.
- **Postgres NaN:** NaN sorts above every number. `x <= 0` is false for NaN, `x > 0` is
  true, `x = 'NaN'` is true. A validity test needs `> 0 AND <> 'NaN'` (not null, not NaN,
  positive). Make values valid *before* any aggregate — `max()` over a column with one NaN
  returns NaN. This bit three separate times.
- **Coverage starts:** SPX 2017-01-03, VIX 2017-01-03, VIX3M 2017-10-24, VIX9D 2018-06-08.
- **2026-04-08** is a real trading day (full VIX session) with zero SPX bars — missing
  data, not a non-session.

### The exchange calendar decides what a session is (2026-09-25)

**This reverses "no trading-day calendar anywhere", which was wrong.** The old rule —
`MIN_SESSION_BARS = 34`, a series has a session when it has ≥ 34 valid bars in
09:30–15:55 — was reverse-engineered to sit between a real session (78 bars, 42 on an
early close) and the 11–25 stale bars VIX ingestion writes on holidays. The argument for
it was that a calendar would disagree with the table on days like 2026-04-08. **It
disagreed because the table was wrong**: 2026-04-08 was an ordinary NYSE session with a
full VIX session and zero SPX bars — a missing day in the upstream pipeline that the rule
reported as "not an SPX session", indistinguishable from a holiday. Do not restore the
data-derived rule as a cleanup.

**Two questions, answered separately.** `app/oo_backtest/market_calendar.py` (NYSE, via
`pandas_market_calendars`, rules bundled — no network) says whether a day was a SESSION.
The bars say whether a SERIES has usable data on one. `MIN_SESSION_BARS` is gone.

- **Expected bars come from each day's own close**: 78 for 09:30–16:00, 42 for a 13:00
  early close, so a SHORT half-day is detectable where a single floor could never see one.
  `BAR_SHORTFALL_TOLERANCE = 2` is set by this table's own behaviour — VIX3M and VIX9D can
  arrive a bar or two behind.
- **The rollup is one row per exchange session** in the table's range, sessions and
  expected counts passed in as two arrays. A session the writer left empty is a row with
  nulls and its flags off, not an absent day.
- **`session_report` reports three things apart**: non-session days; bars written while the
  market was SHUT (an artifact — no threshold needed to recognise one); and per series on a
  real session, complete / partial / **missing**. Shortfalls are grouped by size ("short by
  53 on 1 session") and a series with no data on a session gets a log WARNING naming the
  dates. It is a pipeline hole, not a quiet day.
- **The deployment axis is a market fact**: `session_days` asks the calendar, so it no
  longer stops where `index_ohlc` starts (a 2013 strategy had four years of blank capital
  deployed beside a full equity curve) and a session with SPX missing is still a day, since
  a position was held over it either way.
- **Freshness is counted in COMPLETED sessions** (`STALE_AFTER_SESSIONS = 1`), not five
  calendar days. A session that has not finished is not counted, so it cannot fire every
  afternoon; weekends and holidays cost nothing, which is what the five days used to buy.

Sessions are still **per series** for DATA: SPX's previous close is from the previous
session SPX had usable data on, VIX's from the previous session VIX did.

`scripts/check_market_calendar.py` (offline, runs on the VPS) pins the cases that decided
this, 2026-04-08 by name. The test helper's hand-written holiday list is gone too — a
second, worse trading calendar living in a gate.

**The dependency is hard, and install order matters**: `pandas_market_calendars>=5.0`, and
on the VPS it goes in BEFORE the pull (the command and the reason are in
`DEPLOYMENT_NOTES.md`, with every other pre-pull install). The
module raises ImportError rather than falling back, deliberately: a silent fallback to the
bar-count rule would restore exactly the hiding this removed.

**Known upstream data problems (not page bugs):**
- 2026 16:00 bars stopped: ~249 valid/year through 2025, 65 of 174 in 2026. Ingestion
  changed mid-year. The page uses 15:55, so unaffected.
- VIX hole May–July 2026: 23 session days with no VIX. Causes the 17 null VIX levels and
  clustered null VIX gaps.

### Decisions, and why

- **Max drawdown is evaluated at DAY END** (2026-09-25), in
  `app/oo_backtest/stats.py` and `obEquity` alike, and in the source app so the
  two still agree. Two trades closing on one day at −$5,000 and +$5,000 are not
  a $5,000 drawdown: the other position was open and offsetting, and only the
  day's net was ever at risk. `obEquity` sums P/L per close date and walks days,
  so its points ARE the daily curve — which is why `obByClose` and
  `obDailyCurve` no longer exist, and why the source app's unstable
  `sort_values("date_closed")` stopped mattering: a day's net does not depend on
  the order its trades are summed in. The table's Max DD and the chart's trough
  still agree, both on day end. Magnitude: none at all on a log with one close a
  day, ~1.7% shallower where closes occasionally coincide, ~7% with three a day
  — and most on the portfolio TOTAL, which pools every strategy's closes.
- **Filtering happens in the browser.** The full trade set ships once; filter changes
  recompute locally, no server round trip (the old Dash app round-tripped every slider
  nudge). Dates serialize as ISO strings deliberately.
- **Bin edges come from the server; binning happens in JS.** A gate asserts JS binning
  matches `pd.cut` at, just below, and just above every edge of every fixed range metric.
  Any new binning must be covered by that parity gate. The one exception is `binning:
  "auto"` (Premium): the server sends the rule (steps, target, percentiles), the page
  builds the edges from the log, and `check_auto_bins` holds that against numpy.
- **One metric registry** (`registry.py`) drives the filter sidebar, the sections, and the
  payload whitelist. Adding a metric should be one entry (the old app used five parallel
  dicts).
- **SharpTwo and skew are dropped** — columns removed, not just hidden, so no all-NaN
  series reach correlation/binning code. `minDate` on the registry (filled at request time
  from coverage) exists so skew can return without rebuilding the old app's cross-filter
  scope toggles for truncated-coverage metrics.
- **No cross-check against Option Omega's `Gap` column** (removed in `0a222e5`). OO's
  column has a different, undocumented definition (once matching a post-16:00 straggler,
  once not). Hand-verified 2018-05-07: computed 5.64 matches the OHLC exactly. The parser
  does not copy OO's `Gap` into `gap`.
- **No market-data cron.** `index_ohlc` is maintained by something else on the VPS; a
  fetch path would be a second writer. "Update Market Data" is a read-only freshness
  indicator: stale when more than `STALE_AFTER_SESSIONS = 1` COMPLETED
  exchange sessions have passed with no new SPX bar (changed 2026-09-25).
  It was five CALENDAR days, with a note saying a trading calendar was
  deliberately avoided — that is reversed; see the market-calendar section.
  Five days was the price of not knowing which days were sessions, and it let
  a stalled writer go unnoticed across a long weekend. A session that has not
  finished is not counted, so the warning cannot fire every afternoon, and
  the missed sessions are named rather than only counted.
- **No materialized view for the daily rollup.** It is a CTE run once per process and
  cached, rebuilt when `index_ohlc`'s latest row moves. A view wouldn't have prevented the
  session-rule bug and would add a shared-DB object needing a refresh owner.
- **Saved strategies store the original uploaded file, not processed trades.** Loading
  re-parses and re-joins, so saved logs never freeze save-day market data (the
  zero-filled-day fix would otherwise have left old saves with wrong Monday gaps).

### Open items

1. Pick a ratio basis (entry-time vs daily-close for `vix3m_vix_ratio` / `vix_vix9d_ratio`),
   then delete the losing columns and the temporary sidebar switch.
2. Confirm the status line reads "Showing 2,097 of 2,097" on the OO CSV (2,064 was the
   pre-fix count; 2,064 would mean untouched filters exclude null-valued trades).
3. Zero-P/L trades count toward Avg Loss but not as a win (matches the old app). Confirm
   whether the logs contain any.
4. **Split Off recompute at sweep scale** (the user's, 2026-10-25 — the page as it was,
   not the split): ~794 ms per filter change at 288,000 trades / 90 variants, measured in
   Edge on the real page (`recompute()` timed directly; the machine was loaded by other
   apps — CLAUDE.md's earlier quiet-machine figure was 260–460 ms at 240k). It is what
   will be felt dragging sliders. Not investigated, by instruction.
5. Noted, not acted on (2026-10-25; the user stopped gate and doc work):
   - The other seven browser gates still run on `--virtual-time-budget` with the
     `requestAnimationFrame` → `setTimeout(0)` shim. On the OO page that shim hid a real
     race (the ranking width) and created a false one (the drop zone); the same may hold
     for the pages those gates drive. Converting them waits on the two converted gates
     running clean for a while (the user's call).
   - **Waits that can expire and let assertions run anyway** (counted 2026-10-27, report
     only — the user's call): 40 call sites in 5 gates — `check_oo_split_ui` 15 `until` +
     1 inline loop, `check_oo_offstate` 9, `check_oo_notes_ui` 11 of 14, 
     `check_strategy_signal_ui` 3 inline loops, `check_ft_filters_ui` 1. Fixed sleeps with no
     condition (several gates) are a separate shape, not counted. `check_oo_sweep_ui` was
     the sixth and is fixed (below).
   - The `spx-dashboard` systemd unit file is not in the repo (only `deploy/spx-live.service`
     is); its contents are quoted in `DEPLOYMENT_NOTES.md`'s procedure only in part.

---

## Gates (`scripts/gates.py`)

Split by host (`872530c`). **Nothing reports PASS that it did not run**; under `--deploy`
a gate that could not run is a FAIL.

- **Dev machine:** everything, including `check_oo_backtest` (needs node and the
  Options-Backtest-Dashboard checkout) and `check_oo_market_sql` (needs `initdb`). Run
  before pushing, with `./.venv/Scripts/python.exe`.
- **VPS:** after `git pull`,
  `sudo -u gates .venv/bin/python scripts/gates.py --vps --deploy` — runs only
  the `vps=True` gates: `check_routes_smoke`, `check_template_render`,
  `check_market_calendar`, `check_oo_sweep`, `check_das` — each isolating its
  parts, since nobody reads that output. The VPS has no node and no Postgres
  server binaries (the DB is elsewhere), so the SQL gate can never run there.

One-time VPS setup for the gates: the `gates.py` docstring (its one copy).
**The Postgres gates have `--live` for the VPS** (root, no initdb; by
hand, not in `gates.py`): `check_ft_values_sql --live` and
`check_spx_metrics_sql --live` are READ-ONLY against OI_DATABASE_URL,
`check_heatmap_sql --live` READ-ONLY against DATABASE_URL; `check_oo_market_sql --live` and `check_strategy_signal_sql
--live` WRITE, so they run in a throwaway schema of DATABASE_URL
(`run_in_scratch`): created new (never adopted), every connection's
search_path that schema ALONE with an `init` guard refusing any other, the
real tables proven invisible first, dropped at the end; a killed run's
leftover is listed next time, never auto-dropped. `surface.TABLE_COLUMNS_SQL`
(`'public'`) is pointed at `current_schema()` for the run. Without node the
sweep-scale part SKIPs. **Never run `--live` from a dev session**: with no
`--dsn` it reads the real DSN from `.env`.
**Deploying, restarting, stopping and pre-pull installs:
`DEPLOYMENT_NOTES.md` "Deploying, restarting, stopping"** — the deploy link
on the VPS Dashboard (`git pull`, then `systemctl restart` of every unit of
the project) is the primary path; never stop a unit with `kill` (systemd
restarts it in 5 s).

**A CRASH is not a FAIL (2026-10-25).** `gates.py` reports a gate whose run
ENDED in an uncaught exception as `CRASH`, naming the gate function it died
in, counted apart from FAIL — because a crashed gate did not run whatever
came after, and its last line reads like any other failure. The audit that
added it found FOUR gates in that state, three of them read as "known"
failures:
- `check_oo_backtest` raised on a missing UNTRACKED fixture,
  `surface_metrics_catalog.csv` (now committed), so the surface-ranking UI,
  added rows, dropped scope, PARSERS, real MesoSim and surface stats never
  ran through the whole sweeps feature (they passed when run, at every
  commit of it). Its parts now run one by one (`CHECKS`): an exception is a
  FAIL naming the part, and the run goes on.
- `check_routes_smoke` (a VPS deploy gate) crashed in its SQL-placeholder
  stubs from 7499f72 (2026-09-26, the Population builder): the page sweep
  and the factor-trades API checks never ran on a deploy for a month. Behind
  that, two more breaks: no-DB runs died on `verify_pools()` (since a2ce2be,
  2026-08-31), and the active-nav regex missed the multi-line anchor of the
  six-category nav (2026-09-24), so every page read as having no active link.
- `check_chart_contract` (slow) failed from 2026-08-21 on two false
  positives: typeof-guarded opt-in calls, and a Jinja macro (`stat_bar_core`)
  read as an Alpine call because macro names were a hand-kept list.
- `equity_iv_dryrun` has never run on the dev machine: `sqlglot` (a dev
  tool, not in requirements) was missing, so it died at import. Now an
  ENV gap ("not run"), with the install named.
**Structural, not accidents**: the gates come in two shapes. The CASES-loop
ones (live hub, wall, DAS, broker, portfolio, replay, scalp fills) catch
per case and survive; the straight-line `main()` ones do not. Isolated
since: `check_oo_backtest` and the VPS deploy gates (`check_routes_smoke`,
`check_market_calendar`, `check_oo_sweep`); the other twelve rely on CRASH,
by decision. **Run `gates.py --slow`** — the slow gates are where two of
the four sat unseen.

**A part not run is a SKIP, never a PASS (2026-10-25).** A gate that could
not run one of its parts prints `SKIPPED: <what> -- <why>` and exits
EXIT_SKIPPED (it must be `can_skip`); the table says "ran, except", the
summary counts it and lists every part, and `--deploy` fails it. Three
gates used to PASS that way: `check_routes_smoke` without a DB (and on the
VPS its /run /zone without `SMOKE_METRIC` — it now finds a binned metric
itself), `check_scalp_fills`' xlsx case, `check_vendored` with a source
absent. The xlsx skip was the local venv missing `openpyxl`, which IS in
requirements.txt — an environment gap reading as PASS. **The runner refuses
an undeclared skip**: exit 0 with a line saying SKIP/SKIPPED in any other
form is a FAIL (`undeclared_skips`), which caught nothing at once and fires
when planted; `check_alpine_refs` (a template whose component could not be
built), `scalp_dryrun --live` and `check_grid_equivalence` (no DSN) were
converted. What it cannot see: a check that returns early SILENTLY, or one
whose loop runs over nothing (check_alpine_syntax's zero pages) — gates
print their counts for that reason; read them.

**Declared minimums (2026-10-25)**: every gate is in `COVERS` (a count it
prints, or its number of "ok" lines, and the least it must reach — about
three quarters of what it covered that day) or in `NO_NATURAL_COUNT` with a
reason; a gate in neither stops the runner. Under the minimum, or the count
line missing, is a FAIL. **On its first run it caught `node --check`
checking 4 of 26 page scripts** — a hand-kept list under a note saying "the
page JS parses"; it now globs `static/js`. When a gate legitimately grows or
shrinks a lot, move its minimum in the same commit and say why. A small
silent early return inside a large gate still passes; a large one does not. **Keep the dev venv
at requirements.txt** (`pip install -r requirements.txt`; Jinja2 is pinned
to 3.1.3); `sqlglot` is the one dev-only extra.

`live/config.py` probes three `.env` candidates (Open_Interest's for the
Polygon key, `SCHWAB_ENV_FILE` default `/root/Portfolio_Dashboard/.env` for
the Schwab credentials — deliberate, one place to rotate them — and its
own). An unreadable candidate is now skipped with a warning: `is_file()`
raises PermissionError rather than answering False, which killed
`check_das` at import for the `gates` user (2026-10-25).

**`check_oo_offstate`** holds the OO page, with no new feature switched on,
to a RECORDING made at 8f996e8 (before the train/test split):
`scripts/fixtures/oo_offstate_baseline.json.gz` — the inputs (registry,
catalog, payloads) and, per clicked step, the rendered DOM, every chart's
data, the computed figures, the Export CSV text and the requests sent.
Elements marked `data-gate-exclude="train-test-card"` are the one allowed
difference. `--record` re-records; do that only on a commit whose page is
the one to keep, and say why. **Re-recorded once, 2026-10-25, with
`--rerecord-from 8f996e8`** — the page from that commit, the same inputs,
the new real-time driver on real frames: the old recording held the shim's
artifact (the drop zone reading "Parsing 4 files…" after the upload had
finished). The two recordings differ in exactly those 8 DOM lines on each
of the three sweep steps; every figure, chart, the export and every request
are identical. **Re-recorded again, 2026-10-27, `--rerecord-from 1c01a4f`
— the SECOND legitimate reason (documented in the gate):** a deliberate,
user-approved change to what Split Off renders (the every-pair parameter
grid with header bands). Containment checked before (against the live page)
and after (old vs new recording): every DOM change inside the Parameter grid
card (12–115 lines a step: the Across/Down controls and the single table
out, the pair boxes and bands in), state only `grid` → `grids`, every chart,
the export and every request identical; the check was first shown to flag a
change outside the card. **Re-recorded a third time, 2026-11-18,
`--rerecord-from a24413d`** (reason 2: the OI / volume / price metrics' P2,
seen and approved by the user in the browser). Old vs new: inputs
identical; in every step exactly ONE added DOM line, the new `ob-err` line
for the OI catalog (hidden before a load, the stub's 404 text after); every
chart, figure and the export identical; the requests identical once the
three `/spx-metrics/catalog` requests are set aside (the IV rank body
unchanged). The one removed line per step is the nav's Equities Scan link,
hidden 2026-11-06 — the nav is not compared. **Re-recorded a fourth time,
2026-11-19, `--rerecord-from df9af7a`** (reason 2: P5's four-pane "Metrics
vs P/L" card and its 168 px panes, used and approved by the user in the
browser). Old vs new: inputs identical; every DOM change in every step
inside that card (36→45 lines empty, 48→57 loaded); every chart, figure,
the export and every request identical. The containment check was first
shown to flag a change planted outside the card. Reasons are only these two; never to make a failing
comparison pass. **The topbar nav is not compared (2026-11-07, the
user's call)**: `check_nav` guards it, and holding it to the recording made
every site-wide menu change fail here. Its subtree is dropped from both the
recording and the live page, exactly one each (asserted). **Nor is the ranking's
inline width (2026-11-07, the user's call)**: `#ob-rank-inner`'s lone
`width: Npx;` is `max(parent clientWidth, bars×12+16)` — a layout
measurement, like the canvas sizes the walker skips. A browser update moved
it 1069 → 1070px with the page unchanged (re-rendered at 1c01a4f: 1070);
any other style on that element is still compared.

**`check_alpine_syntax` checked NOTHING for weeks** (fixed 2026-09-26). It
rendered with `request=None`; once `_nav.html` read `request.url.hostname`
every page raised, was listed "SKIPPED", 0 expressions were checked, and the
gate said PASS. It now uses the stub request, fails on a render error or an
empty page, and checks ~6,900 expressions. It found two real errors at once —
multi-line string literals in Equities Live `:title`s, dead tooltips.

**`check_vendored` is green** (2026-09-26). It had failed for weeks on
`scalp_config.py` / `scalp_metric_docs.py`, dismissed as pre-existing. It was
not cosmetic: the copies predated the pipeline's move of its noise statistic
from **rms to p75**, so the page pinned the abandoned column, did not know
about three intraday columns, and showed no definition at all for ten
quiet-window metric families it reported as undocumented. `DEFAULT_FILTERS`
was identical throughout, so the sliders were never wrong — which is probably
why it went unnoticed.

Re-vendoring needed one structural change: the pipeline's `config.py` now
does `from scalp.quiet import ...`, and a VERBATIM copy cannot edit that line
while the rule stands that `rm -rf scalp/` leaves this app running.
`app/__init__.py` binds `scalp.quiet` to `app/scalp_quiet.py`, which
check_vendored already holds byte-identical to the pipeline's copy, so the
name resolves to the same source without reaching outside this repo. It
defers to a real `scalp` package when one is importable rather than
shadowing it.

`_STAT_PREFERENCE` in `equities_scalp.py` now leads with `p75`, not `rms`.
It is the fallback for a date missing the pinned column, and leaving rms
first meant a date carrying the pin showed p75 while a date without it showed
the statistic the pipeline had just abandoned. This matters most on
`intraday_monthly`, which KEEPS its old rms column and stops extending it, so
both statistics live in that table and the order here decides which is shown.

`scalp_dryrun`'s fixture hand-wrote the pinned family as rms and went stale
the same way; it builds those names from `scalp_config` now.
