# Equity IV page — "?" help text audit (2026-12-30)

For review only. Nothing here has been rewritten on the page. Each pane gives:

- **Static text**: verbatim from `templates/equity_iv.html` (markup removed,
  `code` names kept in backticks).
- **Generated text**: sentences the page builds in `static/js/equity_iv.js` and
  shows inside the same note, with `{…}` where a live value goes.
- **Review**: flagged items, tagged **Outdated**, **Inaccurate**,
  **Technical** (written for a developer rather than a reader) or
  **Incomplete**. These are suggestions to check, not decisions.

Panes are in page order (19 notes).

---

## 1. Cross-section (the universe scatter)

**Static text**
> Size is `median_n_strikes_clean` — surviving strikes per fitted expiry, a
> liquidity *proxy*. This database has no volume, ADV or market-cap column and
> no sector table, so the spec's "color by sector, size by liquidity" has no
> source; color is an optional metric on a diverging ramp instead.

**Review**
- **Incomplete**: says nothing about how to read the chart: the axes (any
  metric, value or z), the val/z toggle, the pink ring meaning a value rests on
  a fabricated node, the white ring for the selected ticker, the cluster
  tooltip. It explains only what is *not* there.
- **Technical**: "the spec's…" refers to an internal design document; the
  column name `median_n_strikes_clean` is exposed.
- **Outdated?**: "no sector table". There is still no sector table in the
  database, but the dashboard now has a sector map (`app/factor_sectors.py`,
  used by Factor Trades), so "has no source" is no longer strictly true.
- **Incomplete (skew)**: no mention of the three skew families now offered
  on either axis (raw skew, relative skew, skew slope) or their units.

## 2. IV level (universe histogram)

**Static text**
> Today's distribution of ATM IV z across the universe, median marked. If the
> median ticker sits at +0.4σ, a ticker at +2.0σ is riding a universe-wide move
> rather than standing out on its own — same number, different trade. Nothing
> else on the page answers "is this ticker unusual, or is everything unusual".
> The LEVEL rather than the skew, because the skew is already the subject of
> the two panels beside it.

**Generated text**
> σ is the stored z-score — the ticker against its own trailing daily history
> of this metric, not the tent panel's move-size sigma (atm_iv × √(dte/365)).
> Same letter, unrelated quantity.

**Review**
- **Outdated / ambiguous**: "the skew is already the subject of the two panels
  beside it": one of those panels is a *risk reversal* (Breadth) and the
  other a *skew slope* z (Skew × return). With three skew methodologies now on
  the page, "the skew" no longer identifies one thing.
- Otherwise accurate.

## 3. Breadth (risk-reversal tails over 60 sessions)

**Static text**
> A line rather than a second histogram: the panel beside it is already a
> distribution, and repeating that form would add a shape rather than a fact.
> This one says whether TODAY'S distribution is itself unusual, which a
> histogram of today cannot. Both tails, because breadth one way is not the
> complement of the other — 8% rich with 6% cheap is a dispersed universe, 8%
> rich with 0% cheap is a directional one. The risk reversal rather than the
> skew, so this is wing asymmetry as a raw vol difference rather than the
> scatter's slope measured again in different units.

**Generated text**
> {hot}% of the universe above +1.5σ on {rr column} and {cold}% below −1.5σ,
> against {avg}% rich averaged over {n} sessions. Both tails wide is
> dispersion; one tail wide is a direction.
>
> (plus the σ sentence from pane 2)

**Review**
- **Outdated**: "The risk reversal rather than the skew … a raw vol
  difference rather than the scatter's slope". The page now has *raw skew*,
  and the 25-delta risk reversal is exactly the negative of raw 25P − 25C skew.
  The contrast drawn ("rather than the skew") predates that.
- **Inaccurate / confusing direction**: "rich" is used for the +1.5σ tail of a
  risk reversal. A risk reversal is call − put, so a high z means calls rich /
  *put skew cheap*. A reader thinking in raw skew (put − call, positive = puts
  rich) would read "rich" the opposite way. The sign convention should be
  stated.
- **Technical**: the generated sentence names the column (`rr_30d_25`) rather
  than a label.

## 4. Skew × return (universe scatter of skew z against return)

**Static text**
> The adverse-selection check at universe level: are the rich-skew names the
> ones that fell? A tight cluster with a flat y-axis is a different universe
> from a downward slope. Colored by term state — blue contango, pink
> backwardation — and NOT by sector: this database has no sector table, nor a
> volume, ADV or market-cap column. Term state is the regime filter and the
> third axis of the same question, so it adds a dimension rather than
> decorating one. The y axis follows the page tenor.
>
> Read it as what it is: It runs through the PRIOR session's close, so it does
> not contain today — comparing it against a live spot to back out a starting
> price gives the wrong answer, because the return does not end where the spot
> is. The spot panel below is the one that moves intraday.
> (followed by the y metric's catalog description)

**Review**
- **Likely inaccurate / direction not stated**: the x axis is the z of
  `skew_{t}d_25p_atm`, the *skew slope*. The slope is negative when puts are
  rich, so **rich put skew sits on the LEFT (negative z)**, not the right. The
  note asks "are the rich-skew names the ones that fell?" without saying which
  side that is, and the natural reading (right = rich) is backwards for this
  metric. Should be checked and stated, or the axis moved to raw skew.
- **Outdated?**: "no sector table" (see pane 1).
- **Unclear**: "Read it as what it is: It runs through…". "It" is the y
  axis's return; the sentence reads as if the chart runs through the close.

## 5. Contango (term-state share over time)

**Static text**
> Two lines and a 50% rule rather than stacked pairs: contango and
> backwardation sum to the covered universe, so a stack would spend half the
> panel drawing the complement of the other half. A term ratio is near/far, so
> below 1 is contango. The two pairs are FIXED at 7/30 and 30/90 and do not
> follow the page tenor — the subject is the shape of the curve, and a shape
> needs two points on it. The front pair moving while the body holds is an
> event calendar; both moving together is a vol shock.

**Generated text**
> In contango: {7/30 label} at {x}% ({±d} pts), {30/90 label} at {y}% ({±d}
> pts) over {n} sessions. The front pair moving while the body holds is an
> event calendar; both moving together is a vol shock. The change is the
> reading, not either level.

**Review**
- **Duplicated**: the "front pair … vol shock" sentence appears in both the
  static and the generated text, so it shows twice.
- Mostly design rationale ("rather than stacked pairs"); the reading guidance
  is good. No skew impact.

## 6. Tape (share of stocks above close / open)

**Static text**
> The only panel here that moves through the session. Every other metric on
> this row is either a vol reading at the selected bucket or — in the scatter's
> case — a settled daily-close series that will not change until tonight. Two
> anchors: against last night's close is the gap plus the day, against today's
> open is the day alone. 60% above the close with 45% above the open is a
> universe that gapped up and has been sold since, which one line cannot say.
>
> The open comes from `underlying_ohlc`'s daily bar, not the 0935 snapshot —
> that bucket is minutes into the session and already carries whatever moved in
> them. The cost is that the daily bar is not written until after the close, so
> the open-anchored line is absent for the whole live session and says "open
> pending" rather than substituting a number that is not the open.
>
> Funds are counted OUT of the denominator — an index ETF is a weighted basket
> of the names being counted, so including one would double-count its
> constituents — but nothing replaces them on the chart. SPY/QQQ/IWM were drawn
> here as a benchmark and are gone: this row is an implied-vol view, and what
> the indices did is a question with better answers on a chart built for it.

**Generated text**
> {x}% of {n} stocks above last night's close at {snapshot}, {y}% above
> today's open. (Or: "The open-anchored line is pending: underlying_ohlc writes
> today's daily bar after the close, so the open is not available yet.")
> {k} funds excluded from the count. {m} dropped for a split on either session.

**Review**
- **Outdated (changelog)**: "SPY/QQQ/IWM were drawn here … and are gone"
  describes a past version, not the panel.
- **Technical**: `underlying_ohlc`, "0935 snapshot", "daily bar is not
  written".
- Long; the first paragraph carries the useful reading.

## 7. Premium (share of the universe with positive VRP)

**Static text**
> What share of the universe is being paid to sell vol at the page tenor. The
> LEVEL is the reading here, not the tail: 80% is a universe where short vol is
> the default and the edge is in picking; 45% is one where it is a position. No
> z on this line — a positive premium is a fact about the number itself, not
> about where the number sits in its own history, and scoring it would have
> turned "is it paid" into "is it paid more than usual", which the breadth panel
> already asks of another metric.

**Generated text**
> {x}% of the universe carries a positive premium on {vrp column}, against
> {avg}% over {n} sessions. Below the average, the usual short-vol trade is
> being paid less than usual across the board — which is a fact about the
> universe, not about any one name in it.

**Review**
- **Incomplete**: never defines the premium (implied minus realised vol, the
  `vrp_*` metric) or which realised window is used.
- **Technical**: generated text names the column.

## 8. Scanner

**Static text**
> (pink marker) marks a cell whose *own* nodes the smile fit fabricated —
> `skew_30d_25p_atm` is marked when 25p@30d or atm@30d did not reach, and not
> otherwise. Hover a column header for what that metric rests on. A pink —
> means the value existed and was excluded; a dim — means there was never one.
> The dot beside a ticker is its *chain-wide* rate across tenors ≤30d (• under
> 10%, • 10–25%, • over 25%) — context about how thin the surface is, not a
> verdict on any value in the row. A name at 40% can still carry a perfectly
> real 30-day skew reading if the two nodes it needs both trade.
>
> A `_z_` column here is read from `equity_metrics_z`, which scores every
> snapshot against that ticker's 1545 daily series and excludes the scored date
> from its own window. Filters and sorts run on the stored column, so "skew z >
> 1.5" selects from the whole universe rather than from whatever a page of rows
> happened to contain.

**Review**
- **Inaccurate (known pre-existing behaviour)**: "A pink — means the value
  existed and was excluded." Filters and sort run on the stored value *before*
  extrapolated values are blanked, so a row can pass a filter or sort to the top
  on a fabricated value and then display "—". The note implies exclusion also
  governs filtering.
- **Incomplete (Phase A)**: nothing on filter units. Raw and relative skew
  thresholds are typed in **displayed units** (vol pts, %), while every other
  family is typed in **stored units** (e.g. IV 0.30). A reader cannot know this.
- **Outdated example**: uses the column name `skew_30d_25p_atm`; the page now
  labels it "skew slope · 30d · 25P→ATM".
- **Technical**: `equity_metrics_z`, "1545 daily series".

## 9. Today, what's unusual (cards)

**Static text**
> With ~600 metrics per name, this is the entry point: the server ranks every
> metric that has a value and a score, and only the top {limit} come back.
> {z basis sentence} Percentile is over the {window} window of daily closes,
> ending at the prior session, with extrapolated observations dropped — so
> "normal range" never includes a value the spline invented, and today is
> never counted among the values it is being ranked against. Click a card to
> chart it.

**Generated text**
> z is read from equity_metrics_z: scored against {1545} daily closes over
> {63|252} sessions, with the scored date excluded from its own window.
>
> {n} metric(s) had a value today but no stored z — the window held fewer than
> {min} observations — so they carry no score and are not ranked.

**Review**
- **Outdated**: "~600 metrics per name". The catalog grew by 216 skew
  columns (Phase A); the figure no longer matches.
- **Incomplete (Phase A)**: the new family filter (All families / All skew /
  one family) is not mentioned; nor that raw, relative and slope skew are
  ranked separately (so one move can appear up to three times), nor that the
  virtual 25P−25C / 10P−10C raw skew is ranked only when risk reversals are
  not (it duplicates them).
- **Incomplete**: the "withheld (fabricated node)" counter in the header is
  explained only in its tooltip.
- **Technical**: `equity_metrics_z`, "1545", "the spline".

## 10. Where it sits (rails)

**Static text**
> Outer bar is P5–P95, the box is P25–P75, the tick is the median and the
> bright mark is today. When today falls outside P5–P95 the track stretches to
> contain it rather than pinning it to the end, so a reading just past the 95th
> and one far past it do not land in the same place. **Percentiles, not
> standard deviations** — these distributions are right-skewed and fat-tailed,
> so a symmetric ±2σ band would be too wide on the left and too narrow on the
> right, which is the tail that matters. Extrapolated observations are excluded
> from the distribution and from today's mark.
>
> The distribution is built from **{1545} daily closes** over the {window}
> window, ending at the prior session — not from the selected snapshot's own
> history. The mark is today at the selected snapshot, which is the point: an
> 11:25 reading placed against the daily range.

**Review**
- **Possibly inaccurate**: "right-skewed … the tail that matters is the
  right". True for IV levels; not for every metric (raw/relative skew, risk
  reversals, z-scores can be left-tailed or symmetric).
- **Incomplete**: each rail has its own 63/252 z window toggle; not
  mentioned.

## 11. History (time series)

**Static text**
> The faint grey line is the underlying, from `equity_atm.underlying_price` at
> each plotted (date, snapshot) — the daily view takes each session's 1545
> value, the intraday view each bucket's. It has its own hidden scale and no
> axis of its own; hover to read its level. It is background reference, not a
> plottable series, so it is absent from the metric picker and from the legend.
> Candles are the daily OHLC of the metric — open, high, low and close across
> that day's intraday buckets, colored blue when the metric rose through the day
> and pink when it fell. That is not the green/red of a price chart: a rising
> skew is not "good". A pink dot on a line marks a point resting on a
> fabricated node.

**Generated text**
> {n} points — intraday capture starts 2026-08-24 and is sparse before 11:25
> that day, so this view is short by construction.
>
> The final point is today ({date}) at {snapshot} — an unfinished session
> sampled at the selected bucket, not a close. Drawn hollow on a dashed segment,
> and kept out of both the envelope and the baseline that scores it. It advances
> as you move the snapshot.
>
> z read from equity_metrics_z ({column}), scored against the {1545} daily
> series over {63|252} sessions and excluding the scored date. Same yardstick
> on every view — the point moves, the scale does not.

**Review**
- **Outdated**: "intraday capture starts 2026-08-24 … short by construction".
  Months of intraday data exist now; what limits the intraday view today is
  the pruning of older five-minute snapshots (09:45 and 15:45 are kept), not
  the start date.
- **Incomplete**: the P10–P90 envelope (and its own window), the z toggle,
  and the left/right axis assignment are not explained.
- **Technical**: `equity_atm.underlying_price`, "1545".

## 12. Tent (zero-cost 1×2 structure)

**Static text**
> The shaded strip is where the zero-cost short usually sits — P25–P75 solid,
> P5–P95 dashed — so today's marker inside or outside it is the read. Both the
> strip and the marker are the stored `zc_width_sigma`, so they cannot disagree.
> σ here is `atm_iv × sqrt(dte/365)` in log-moneyness against spot — not strike
> or delta, because a strike axis moves with spot and a delta axis compresses
> exactly where the trade lives.

**Generated text**
> zero-cost short at {x}σ · delta-neutral at {y}σ · usual {m}σ (P25–P75 …,
> P5–P95 …)
>
> Zero-cost sits {g}σ further out than / closer in than delta-neutral — steep /
> flat skew. That gap, not either number on its own, is the skew reading in the
> units the entry uses.
>
> short σ from {source} = {v}σ, plotted as stored; long σ from {column} = {w}σ,
> likewise. (Or: "long σ placed on a scale calibrated from that same stored
> pair, pending the long_sigma backfill.")
>
> Grey "usual" tent: the median structure over the window (long …σ, short …σ,
> n=…), peak-matched to today's so only the geometry differs — …

**Review**
- **Possibly outdated**: "pending the long_sigma backfill". Check whether that
  backfill has run; if so, the calibrated branch and its wording may be stale.
- **Technical**: the whole note assumes knowledge of the 1×2 put ratio and its
  zero-cost geometry; `zc_width_sigma` exposed.
- "steep / flat skew" here is in σ-gap terms, a fourth skew notion beside raw,
  relative and slope. A cross-reference would help.

## 13. Skew curve

**Static text** (updated in Phase D)
> IV by delta at this tenor, today against the band — or raw skew (node IV −
> forward ATM IV, vol pts) or relative skew (node IV / forward ATM IV − 1, %).
> ATM is `equity_atm` at k=0, not the 50-delta node, which is why the 50 column
> does not sit on zero. put_delta is put-convention throughout: 25 is a 25Δ put,
> 75 is a 25Δ *call*. The band is a pointwise envelope across prior sessions,
> not a set of historical curves — a line tracing P95 at every delta is not a
> smile that ever traded. For a skew, each past session is measured against its
> OWN ATM before the percentiles are taken, and with "exclude extrapolated" a
> session is left out of the band when the node or the ATM anchor (its 50-delta
> proxy) was fabricated.

**Review**
- Current.
- **Technical**: `equity_atm`, "k=0", "50-delta proxy".
- **Incomplete**: band shading (P5–P95 outer, P25–P75 inner, dashed median)
  and the pink point for a fabricated node are not described.

## 14. Term

**Static text** (one of two, by view; updated in Phase D)
> *iv view:* IV by tenor, with the white dashed line the ATM term structure
> from `equity_atm` — evaluated at k=0, not put_delta 50.
>
> *raw / relative skew view:* The wing's raw skew (IV − forward ATM IV, vol pts)
> or relative skew (IV / forward ATM IV − 1, %) by tenor, each tenor against its
> own forward ATM. A parallel shift in the whole surface moves every tenor's IV
> and leaves every tenor's skew alone, which is exactly why this is a separate
> view rather than another series on the IV one. Past sessions are measured
> against their own ATM; with "exclude extrapolated" a session is left out when
> the node or the ATM anchor (its 50-delta proxy) was fabricated.

**Review**
- Current.
- **Slightly inaccurate**: "A parallel shift … leaves every tenor's skew
  alone" holds for *raw* skew only. A parallel IV shift changes *relative*
  skew (the denominator moves). The sentence now sits under both views.
- **Incomplete**: the wing selector and the delta choice for the iv view are
  not mentioned.

## 15. Sticky-strike vs sticky-delta

**Static text**
> Skew that is rich because flow bid the wings mean-reverts on its own. Skew
> that is rich because spot moved only reverts if spot bounces — a directional
> bet in disguise. Nothing else on this page separates those two, and they call
> for opposite decisions.

**Generated text**
> Spot {r}% since {prev date}. The dashed blue line is that session's smile
> re-read at today's spot — the part of any skew change that is strike
> migration, not repricing. Pink is the rest, and the rest is the trade.
> ({k} of today's strikes fall outside the prior session's fitted range, so
> they have no sticky-delta reading and no residual — the line stops rather
> than extrapolating one.)

**Review**
- **Assertive / unverified**: "mean-reverts on its own", "only reverts if spot
  bounces", "call for opposite decisions" are trading claims stated as fact.
- **Incomplete**: the static text does not say what the chart's axes and lines
  are; that is only in the generated text, and only when data loaded.
- "skew" here means the change in IV by strike, which differs again from the
  three skew families.

## 16. Surface grid

**Static text** (updated in Phase C)
> Rows are tenors, columns are put_delta. Blue above zero, pink below — color
> is direction, centred on zero and scaled to this view's own range, since the
> views are in different units and one shared scale would render most of them
> flat. The iv view is a level and shades from its own low to its own high.

**Generated text**
> A · beside a tenor marks a row read directly off a listed expiry rather than
> blended from the two either side ({tenors} today). Those rows can sit a step
> away from their neighbours — that is the fit changing method, not the surface
> changing shape, and it moves as the expiry calendar moves.
>
> *skew views:* Anchored on equity_atm at k=0 (forward ATM), not put_delta 50 —
> they are different nodes and the difference is what is being measured.
> Spread-to-ATM rather than the cell's own IV, because z-scoring IV lights the
> whole grid up together whenever vol is high or low and turns a heatmap into
> an expensive ATM readout. A skew cell is marked fabricated when the node OR
> the ATM anchor is.
>
> *change views:* Change against the {date} close, per node.
>
> *z views:* z is scored exactly as the stored metrics are: against this
> ticker's last {63|252} daily (15:45) rows before the date, missing days
> counted in the {63|252}, at least {21|63} valid, sample stdev, extrapolated
> history included, each past day normalised by its own ATM. The Z window sets
> it; the History window does not.
>
> {n} cell(s) had too little history to score and are blank rather than shown
> at zero. {n} cell(s) have a flat history (no variance) and are blank.

**Review**
- Current (Phase C).
- **Technical**: the z sentence is precise but dense ("sample stdev", "15:45
  rows").
- **Note**: the "Spread-to-ATM rather than the cell's own IV …" rationale is
  shown on the raw and relative views; it argues against the *iv z* view,
  which the grid also offers.

## 17. Path (time-scatter of two metrics for one ticker)

**Static text**
> One dot per prior session for this ticker. Older sessions are a uniform dim
> blue — they are context, not individually readable — and the most recent 10
> run faint to bright pink, with today brightest. A hysteresis loop, skew
> rising as IV falls then both retracing by a different route, is plainly a
> loop here and completely invisible as two lines against time.

**Review**
- **Inaccurate**: "Older sessions are a uniform dim blue". The code draws
  the older cloud on an **age gradient** (dark slate to blue, fading with
  age); `eqRecentColor` says it was deliberately changed away from one flat
  blue.
- **Incomplete**: the axes are any two metrics (val/z), now including the
  skew families. "skew rising as IV falls" does not say which skew.

## 18. Spot–vol

**Static text**
> Today is hollow because it is a part-session move measured against overnight
> moves — shown on the cloud, excluded from the fit.

**Generated text**
> β {b} · R² {r} · {n} overnight moves at {dte}d. The header chips carry the
> stored β; this is the cloud behind it. A respectable β can come from two
> regimes averaged together or three outliers carrying the fit, and only the
> shape says which. (Or: "Not enough overnight moves in this window to fit a
> line ({n}).")

**Review**
- **Incomplete**: the static text never says what the axes are (spot move vs
  ATM IV change) or what β means.
- **Technical**: β and R² unexplained.

## 19. Open interest (collapsible)

**Static text**
> Served by the existing chain endpoints under `/api/ticker-analysis/chain/` —
> the same data the Ticker Analysis page renders, not a second copy. That store
> is keyed on daily_features dates and does not cover every ticker in this IV
> universe, so a name with no chain history says so rather than drawing an
> empty panel.
>
> Three dashed reference lines: white spot, blue the OI-weighted average call
> strike, pink the OI-weighted average put strike. All three come from this
> chart's own payload, so nothing has to be reconciled across datasets — which
> the structure-strike overlay they replaced could not claim, since
> equity_surface's strikes and the split-adjusted chain ladder are not on the
> same basis. OI-weighted average rather than max-OI strike: the single largest
> strike is often one old expiry, while the weighted average says where
> positioning actually sits.
>
> *(change tab)* Signed: blue is a build, pink an unwind. Change is where
> positioning shows up — level is largely a function of how long a strike has
> been listed.
>
> *(flow tab)* Strikes down the side, sessions across, dot size by magnitude
> and color by sign, with the white line the spot path. This is the one that
> shows whether large-OI strikes mattered, because it puts where OI
> concentrated next to where price actually went. The strike axis defaults to
> the band around spot holding ~90% of the map's total flow — drawn full-range,
> the part worth reading is a few pixels tall. The two dashed paths are the
> OI-weighted average call (blue) and put (pink) strike, per session. Their
> spread against each other and against the spot path is what a single
> end-of-window number cannot show. Today's levels appear as short markers at
> the right edge only: they are current values, and running them back across
> the year would assert a level that never held.

**Generated text**
> {oiNote: data-coverage message from the server} · spot {x} · call OI avg {c}
> · put OI avg {p}

**Review**
- **Technical**: API paths, `daily_features`, "split-adjusted chain ladder",
  `equity_surface`.
- **Outdated (changelog)**: "the structure-strike overlay they replaced".
- Long; the reading guidance (what the lines and dots mean) is buried in the
  second half.

---

## Page-wide observations

1. **Terminology after Phase A–D.** The page now has three explicit skew
   families (raw skew, relative skew, skew slope), plus risk reversals (≡
   −raw put/call skew), the tent's σ-gap "skew", and sticky-strike "skew
   change". Several notes say just "skew" (panes 2, 3, 4, 15, 17). A short
   shared glossary, or one sentence per note naming which skew, would remove
   the ambiguity.
2. **Sign conventions** are not stated where they matter: risk reversal (call
   − put), skew slope (negative for put skew), raw/relative skew (positive = first
   node richer). Panes 3 and 4 are the most exposed.
3. **Database names** (`equity_metrics_z`, `equity_atm`, `underlying_ohlc`,
   `median_n_strikes_clean`, "1545") appear throughout. They are accurate but
   are for developers; readers need "stored z-score", "forward ATM", "the
   15:45 close".
4. **Design rationale vs reading guidance.** Many notes explain why a chart
   is *not* something else ("a line rather than a second histogram", "rather
   than stacked pairs") before, or instead of, how to read it.
5. **Changelog sentences** (panes 6 and 19) describe removed features.
6. **Display-unit filter rule** (pane 8) is the one piece of new behaviour a
   reader cannot discover without being told.
