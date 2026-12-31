"""Run every gate and report one table of exit codes.

WHY THIS EXISTS. The gates were being run as ten separate shell commands with
`echo "name=$?"` after each, which had two costs. Every invocation was a
slightly different string, so the permission allow-list accumulated ~180
one-off entries and still prompted. And "all gates pass" was ten results read
one at a time rather than a single verifiable answer, which is exactly the
shape of claim that gets asserted without being checked -- it has been wrong
here before, when `cmd | tail -1 && echo OK` reported success because a
pipeline's exit code is its LAST stage's.

So: one command, one exit code, and a table that names what ran.

SKIPPING IS LOUD. A gate that cannot run on this host is not a gate that
passed, and the whole point of these scripts is that silent success is the
failure mode. Anything skipped is listed with its reason, counted separately,
and the summary says so in words.

    python scripts/gates.py              every gate
    python scripts/gates.py scalp        only gates whose name contains 'scalp'
    python scripts/gates.py --live       pass --live to the harnesses that take it
    python scripts/gates.py --slow       include the slow ones (off by default)
    python scripts/gates.py --deploy     a gate that could not run on this host
                                         FAILS the run instead of being listed
    python scripts/gates.py --vps --deploy [--ref GITREF]
                                         ONLY the gates meant for the VPS (below);
                                         --ref defaults to ORIG_HEAD, the commit
                                         before the last `git pull`

WHERE GATES RUN. The VPS deliberately lacks node, the sibling checkouts, and
Postgres server binaries (initdb/pg_ctl) -- installing a server package there
would start a second cluster beside the live database. So:

  dev machine   everything except the vps-only pair; in particular
                check_oo_backtest (node, source checkout) and
                check_oo_market_sql (initdb). Run before pushing.
  VPS           the vps=True gates, five as of 2026-10-25:
                check_routes_smoke (the real app, real .env, real DB),
                check_template_render --report-diffs --ref ORIG_HEAD,
                check_market_calendar, check_oo_sweep, check_das. Run after
                `git pull`, via --vps. Nothing else is selected there, so a
                deploy check cannot fail on tooling that is absent by design.
                They run UNATTENDED, so each runs its parts one by one (an
                exception fails that part, not the rest of the gate).

VPS SETUP, once. The flow is: pull as root, gate as an unprivileged user
(initdb-style tools refuse root, and a gate has no business running as root).

    sudo useradd --system --create-home --shell /bin/bash gates
    # The repo is owned by root, so git refuses to read it as `gates`
    # ("detected dubious ownership") and check_template_render cannot export
    # the ORIG_HEAD templates. Trust this one path for that user only:
    sudo -u gates git config --global --add safe.directory /spx_analysis_dashboard
    # The repo and .venv must be readable by `gates`. So must .env, for
    # check_routes_smoke: app/db.py calls load_dotenv(), and python-dotenv
    # opens a .env that EXISTS without checking it is readable -- a 600 root
    # file raises PermissionError and the app does not import. Grant the
    # group read (this does give `gates` the DB credentials, which the smoke
    # test's real-database checks need anyway):
    sudo chgrp gates /spx_analysis_dashboard/.env && sudo chmod 640 /spx_analysis_dashboard/.env

Deploying (the pull and the restart) is described in ONE place,
DEPLOYMENT_NOTES.md "Deploying, restarting, stopping" -- normally the deploy
link on the VPS Dashboard, which pulls and restarts every unit of the
project. After any deploy:

    sudo -u gates .venv/bin/python scripts/gates.py --vps --deploy

(This docstring said `systemctl restart spx-dashboard.service  # never
spx-live` until 2026-10-25; the deploy link restarts both, by design.)

A CRASH IS NOT A FAIL (2026-10-25). A gate that died of an uncaught Python
exception did not run whatever came after the line that raised, and a FAIL
does not say so -- its last line is the exception, which reads like any other
failure, and an old known failure gets read past. That happened three times:
check_alpine_syntax checked zero pages for weeks; check_oo_backtest raised on
a missing untracked fixture and its parser checks never ran for a whole
feature; equity_iv_dryrun has never run on the dev machine (no sqlglot) and
read as a known FAIL. So a run that ENDS in a traceback is reported as CRASH,
naming the gate function it died in, and the summary counts crashes apart.
The fix for a gate that crashes is to make the gate run its parts
separately (check_oo_backtest's CHECKS), not to catch the exception here.

A PART NOT RUN IS A SKIP (2026-10-25). A gate that ran but could not run one
of its parts (no database for the API checks, no openpyxl for the xlsx case,
no source checkout to compare with) prints one line per part,

    SKIPPED: <what> -- <why>

and exits EXIT_SKIPPED when nothing failed. The table shows SKIP with those
parts named, the summary counts it as not run, and the end lists every
skipped part. Before, these gates exited 0 and read as PASS.

A GATE THAT COVERED NOTHING FAILS (2026-10-25). Every gate declares, in
COVERS, the least it expects to cover -- pages, templates, cases, assertions
-- read from a count it prints; or it is listed in NO_NATURAL_COUNT. A count
under its minimum, or a count line that is missing, is a FAIL: a loop that
ran over nothing (check_alpine_syntax checking zero pages for weeks) passes
every assertion it never made. The minimums are rough on purpose -- about
three quarters of what each covered when this was written -- to catch zero
and collapses, not to police exact numbers. "ok" means the number of lines
that start with "ok", for gates that print one per assertion. A gate in
neither table stops the runner before anything runs.

A gate declared can_skip exits EXIT_SKIPPED (3) when this host cannot run it
(no Postgres binaries, running as root). That is reported as SKIP, never PASS.
Under --deploy it is a FAIL: a deploy check that did not exercise the SQL has
not checked the SQL.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


EXIT_SKIPPED = 3


class Gate:
    def __init__(self, name, argv, note="", slow=False, live_flag=False, can_skip=False, vps=False):
        self.name = name
        self.argv = argv
        self.note = note
        self.slow = slow
        self.live_flag = live_flag
        # Only a gate that declares it may exit EXIT_SKIPPED has 3 read as a
        # skip; for any other gate a 3 is an ordinary failure.
        self.can_skip = can_skip
        # Selected by --vps: meant to run on the deployed host after a pull.
        self.vps = vps


def _s(script, *extra, **kw):
    return Gate(script.replace(".py", ""),
                [PY, str(ROOT / "scripts" / script), *extra], **kw)


GATES = [
    # ── syntax and references ────────────────────────────────────────────
    _s("check_alpine_syntax.py", note="every x-* expression parses"),
    _s("check_alpine_refs.py", can_skip=True,
       note="every Alpine call resolves to a component member"),
    _s("check_asset_versions.py", note="static assets are content-hashed"),
    # One partial, seventeen pages. A page that falls out of the nav is
    # unreachable while every route still answers, so nothing else notices.
    _s("check_nav.py",
       note="every page is in exactly one category, and marked in it"),
    # Renders each page with the REAL asset() and looks at the OUTPUT. The
    # four gates above it all passed while a template shipped a script tag
    # with an empty src — none of them looked at rendered markup.
    _s("check_rendered_assets.py",
       note="every rendered src/href resolves; tags balance"),
    # The OTHER direction from check_alpine_refs: a handler with no caller is
    # what a panel deleted from its template leaves behind.
    _s("check_orphaned_handlers.py",
       note="no component method is left with nothing calling it"),
    Gate("node --check", [], note="the page JS parses"),   # filled in below

    # ── the equity IV page ───────────────────────────────────────────────
    _s("equity_iv_dryrun.py", note="85+ endpoint cases, SQL, contamination"),
    _s("check_tenor_retarget.py",
       note="JS/Python retarget parity, presets, universe stems"),
    _s("check_eq_skew_display.py", can_skip=True,
       note="raw/relative skew labels, units, pivot, display-unit filters"),
    _s("check_eq_pickers_ui.py", can_skip=True,
       note="family/metric pickers agree; scatter cluster tooltip headings"),
    _s("check_help_notes_ui.py", can_skip=True,
       note='"?" help notes: shared style, not clipped, cover no chart'),
    _s("check_eq_layout_ui.py", can_skip=True,
       note="Equity IV rows: resize, persist, reset; grid and header readability"),
    _s("check_scatter_presets.py",
       note="cross-section presets in structures: shape, defaults, empty, copies"),
    _s("check_eq_scatter_presets_ui.py", can_skip=True,
       note="cross-section presets clicked: add, apply, delete, structures, reload"),
    # The grid's z is the pipeline's estimator, computed in Python so it can
    # be held to the pipeline's own functions (lifted from the Open_Interest
    # checkout; that part SKIPs without it) with no database.
    _s("check_grid_z.py", can_skip=True,
       note="grid views + z vs the pipeline's window_stats; parity script e2e"),
    _s("check_grid_z_parity.py", "--selftest",
       note="the VPS parity script's classifier and SQL (the live run is by hand)"),
    # /curve-band's bands are SQL percentiles; this runs that SQL on DuckDB.
    _s("check_curve_band.py",
       note="skew curve / term: iv, raw, rel; own-ATM bands; flags; grid agreement"),

    # ── the scalp page ───────────────────────────────────────────────────
    _s("scalp_dryrun.py", note="meta/health/candidates/calibration",
       live_flag=True, can_skip=True),
    _s("check_scalp_fills.py", can_skip=True, note="the Schwab statement parser"),
    _s("check_scalp_metrics.py", note="no hardcoded metric names"),
    # The pane accepted a constraint, chipped it, and never sent it. Only
    # driving the shipped page JS can see what the request carried.
    _s("check_scalp_filters.py", can_skip=True,
       note="pane constraints reach the request"),
    # Replay reads PARQUET, so its gate fabricates a session instead: which
    # minute a trade lands in, where the print/candle switch falls, and
    # whether the payload is valid JSON are all decidable without the store.
    _s("check_replay.py", note="replay candles, mode switch, readout"),
    # Runs the shipped component in node: a colour threshold must never
    # change which points draw or how far the axes reach.
    _s("check_scatter_invariants.py",
       note="colour thresholds cannot change membership or extent"),

    # ── the OO/Mesosim backtest page ─────────────────────────────────────
    # The exchange calendar is the authority on whether a day was a session,
    # so a wrong answer here is wrong in the rollup, the deployment axis,
    # coverage, the artifact report and the freshness check at once. Pure
    # Python and offline, so it runs on the VPS too.
    _s("check_market_calendar.py", note="NYSE sessions and expected bars",
       vps=True),
    # Parameter sweeps: several logs as one trade set. What a filename is read
    # as, which source wins, and every refusal fail quietly; pure Python.
    _s("check_oo_sweep.py", vps=True,
       note="sweep variants, filename parsing, refusals, isIgnored, batch endpoint"),
    # It bins in the browser against edges defined in Python; a disagreement
    # about which side of an edge a value falls on is invisible on screen.
    _s("check_oo_backtest.py", can_skip=True,
       note="JS binning == pd.cut; parsers; dev machine (node, source checkout)"),
    # Starts a throwaway Postgres and runs the shipped index_ohlc SQL: early
    # closes, 'NaN' bars, the prior-session row, the entry bar's open.
    # The portfolio page loads SAVED strategies through a cached parse. The
    # interesting failure is a cache that serves what the parser would no
    # longer produce, so the gate compares payloads, not frames.
    _s("check_portfolio.py",
       note="a cached parse produces the same payload as a fresh one"),
    # The page DRIVEN BY CLICKING, in a real browser. Every source-level
    # check passed while the Filters button was disabled and did nothing;
    # only clicking it could see that. Skips where there is no browser.
    _s("check_portfolio_ui.py", can_skip=True,
       note="the buttons a person presses actually do their thing"),
    # Editing a saved strategy's notes on the OO page, clicked in Edge.
    _s("check_oo_notes_ui.py", can_skip=True,
       note="OO page: a saved strategy's notes edit, save and cancel"),
    # A parameter sweep on the page, clicked: one batch request, the mean per
    # variant at ALL against stats.py per file, one variant == its own file.
    _s("check_oo_sweep_ui.py", can_skip=True,
       note="OO sweeps clicked: batch upload, ALL = mean per variant, one variant = its file"),
    # The page with no new feature on is the page RECORDED at 8f996e8 (before
    # the train/test split): DOM, charts, figures, export, requests.
    _s("check_oo_offstate.py", can_skip=True,
       note="OO page, split off = the recording (DOM, charts, figures, requests)"),
    # The train/test split clicked. Its core is a differential: Train view
    # must render identically when every TEST trade is changed.
    _s("check_oo_split_ui.py", can_skip=True,
       note="OO split clicked: Train view untouched by any test trade; counts, cutoff, ranking"),
    _s("check_oo_market_sql.py", can_skip=True,
       note="market SQL on a temp cluster; dev machine only (needs initdb)"),
    # Strategy Signal: the decision rule, the percentile, the index/surface
    # clock and the config store, offline; then the page clicked in Edge
    # against the real router's output over fabricated bars.
    # Factor Trades' population (max_strike + metric filters): every query
    # built by ONE helper, byte-identical to the previous code when unused,
    # present in every trade-selecting statement when used. Offline; reads
    # the previous code from git.
    _s("check_ft_population.py",
       note="filters reach every query; unchanged when unused; guarded"),
    _s("check_ft_filters_ui.py", can_skip=True,
       note="filter rows, min n, lock banner, CSV header — clicked in Edge"),
    # The sector filter on the result panes: map, the size-once rule, the
    # browser's copies of /zone's aggregates held to the server's Python,
    # peak sector exposure against a brute-force count. Offline (node).
    _s("check_ft_sectors.py",
       note="sector map; sizes kept under a filter; pane parity; peak exposure"),
    _s("check_ft_sectors_ui.py", can_skip=True,
       note="sector chips clicked in Edge: stat bar, every pane, legend, locked, window"),
    _s("check_ft_values_sql.py", can_skip=True,
       note="export metric values by key, bins, missing; min strike NaN-safe (needs initdb)"),
    _s("check_spx_metrics_sql.py", can_skip=True,
       note="OI/volume/price metrics: catalog per-row surfaced, coverage, date & bar joins, cache (needs initdb)"),
    _s("check_heatmap.py", can_skip=True,
       note="heatmap IV z-score: window, thresholds, 400s; fixed +/-3 colour, blank reasons, cache (node)"),
    _s("check_heatmap_sql.py", can_skip=True,
       note="heatmap IV z-score SQL vs a Python reference, every blank case (needs initdb)"),
    _s("check_strategy_signal.py",
       note="decision, percentile, one clock, one fetch per source, store"),
    _s("check_strategy_signal_ui.py", can_skip=True,
       note="calendar, side cards, time line, layout, images, Add/Save/Edit clicked; console clean"),
    _s("check_strategy_signal_sql.py", can_skip=True,
       note="legacy rows read with defaults, order persists, risk-graph images (needs initdb)"),

    # ── the live tape ────────────────────────────────────────────────────
    _s("check_live_hub.py",
       note="no aggregation, caps hold, resubscribe on reconnect"),
    # The third tier on the same upstream socket, and the page that is only
    # allowed to watch. Its worst failure is silent: an unsubscribe taken out
    # from under another tier looks like a symbol that went quiet.
    _s("check_wall.py",
       note="wall is quotes only; tiers keep each other's channels; no broker"),
    # The rotation list at 300 symbols, clicked in Edge: columns flow down,
    # thresholds colour and scale, marks, hide, sort; fits at 2560 wide.
    _s("check_wall_ui.py", can_skip=True,
       note="wall list clicked: flow, thresholds, marks, hide, sort"),
    # The band must hold still under a flat tape, and a rate must be a rate.
    _s("check_live_axis.py",
       note="price band steps only at the edge; trades/min is a fixed minute"),
    # The chart must not move under the cursor. Anything that appears on its
    # own belongs in an overlay, not in the flow above the canvas.
    _s("check_live_layout.py",
       note="no conditional block reflows the chart; controls are dark"),
    # A pane must not act on an order another application placed, and must
    # not stay blocked long after the broker has answered.
    _s("check_live_reconcile.py",
       note="primaryOrder refuses foreign orders; the unresolved window is 5s"),
    # Every way the arrival comparison can be wrong is invisible on screen.
    _s("check_arrival_norm.py",
       note="the 15-minute bucket is right at its edges; today is excluded"),
    # The one module where being wrong costs money rather than time.
    _s("check_broker.py",
       note="three switches, flatten cancels first, guards bound the end"),
    # The second broker: a socket instead of an API, so the failures are
    # different ones. Pure Python against a fake socket — no node, no DAS, no
    # network — so it runs anywhere, the VPS included.
    _s("check_das.py", vps=True,
       note="an unknown status draws; the token is the match; no market data"),

    # ── infrastructure ───────────────────────────────────────────────────
    _s("check_pool_wiring.py", note="pools bind their module-level names"),
    _s("check_vendored.py", can_skip=True, note="vendored files match their source"),

    # ── slower, and not usually what changed ─────────────────────────────
    _s("check_chart_contract.py", slow=True,
       note="chart modules route through window.FactorCharts"),
    _s("check_routes_smoke.py", slow=True, vps=True, can_skip=True, note="every route imports"),

    # ── listed so they appear as SKIP rather than not appearing ──────────
    #
    # A gate this runner cannot invoke has to be VISIBLE. Leaving them out of
    # the list entirely would make the table complete-looking and wrong, which
    # is the failure mode every script in it exists to prevent.
    _s("check_template_render.py", slow=True, vps=True),
    _s("check_grid_equivalence.py", slow=True, can_skip=True),
]

# EVERY page script, discovered. It was a hand-kept list of four while the
# gate's note said "the page JS parses" over 26 files; the coverage minimum
# (COVERS) is what caught it, on its first run (2026-10-25).
JS_FILES = sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "static" / "js").glob("*.js"))

# A gate can fail because THIS HOST lacks something rather than because the
# code is wrong. Those are reported as ENV, never as PASS -- but also not as
# FAIL, because a runner that is permanently red is one nobody reads.
#
# Narrow on purpose: each entry names the exact module, so a genuine
# ImportError in our own code still fails.
ENV_GAPS = {
    "check_routes_smoke": ("No module named 'anthropic'",
                           "anthropic is not installed on this host"),
    # A dev-machine tool, not an app dependency (not in requirements.txt).
    # Without it the gate dies at import and runs NONE of its 87 cases.
    "equity_iv_dryrun": ("No module named 'sqlglot'",
                         "sqlglot is not installed (pip install sqlglot) -- none of its cases ran"),
}


def crash_of(gate: str, err: str) -> str | None:
    """If the run ENDED in an uncaught exception, 'ExcType: msg (in fn)' --
    fn being the innermost frame in the gate's own file, i.e. the part of
    the gate that died -- else None. A traceback a gate prints and then
    carries on from does not end its stderr, so it is not a crash."""
    lines = [l.rstrip() for l in err.splitlines() if l.strip()]
    if not lines or "Traceback (most recent call last):" not in err:
        return None
    last = lines[-1]
    if not re.match(r"^[A-Za-z_][\w.]*(Error|Exception|Interrupt|Exit|Warning)\b", last):
        return None
    # The last traceback in the stream is the one that ended it.
    tail = err[err.rfind("Traceback (most recent call last):"):]
    frames = re.findall(r'File "([^"]+)", line (\d+), in (\S+)', tail)
    mine = [f for f in frames if Path(f[0]).name == gate + ".py"]
    where = f" (in {mine[-1][2]}, line {mine[-1][1]})" if mine else ""
    return last + where

# The least each gate must cover: (regex with one number group, or "ok" for
# the count of "ok" lines; minimum). See the docstring. Set from what each
# covered on 2026-10-25 -- the comment after each is that count.
COVERS = {
    "check_alpine_syntax":       [(r"expressions checked: (\d+)", 5000)],          # 7,520
    "check_alpine_refs":         [(r"templates checked\s*: (\d+)", 15)],           # 19
    "check_asset_versions":      [(r"templates checked\s*: (\d+)", 15)],           # 23
    "check_nav":                 [(r"nav: (\d+) pages rendered", 15)],              # 19
    "check_rendered_assets":     [(r"pages rendered: (\d+)", 15)],                  # 19
    "check_orphaned_handlers":   [(r"pages checked: (\d+)", 15)],                   # 23
    "node --check":              [(r"files checked: (\d+)", 20)],                   # 26 (it checked 4)
    "equity_iv_dryrun":          [(r"cases: (\d+)", 70), (r"sql statements checked: (\d+)", 280)],  # 87, 380; 107, 491 (2026-12-30)
    "check_tenor_retarget":      [(r"retarget cases : (\d+)", 20)],                 # 27
    "check_eq_skew_display":     [(r"skew display assertions: (\d+)", 850)],       # 1,140 (2026-12-30)
    "check_eq_pickers_ui":       [(r"equity IV pickers UI: (\d+) assertions", 125)],  # 169 (2026-12-30)
    "check_help_notes_ui":       [(r"help notes UI: (\d+) assertions", 200)],      # 279 (2026-12-30)
    "check_eq_layout_ui":        [(r"equity IV layout UI: (\d+) assertions", 75)],  # 101, wide + narrow (2026-12-30)
    "check_scatter_presets":     [(r"scatter preset checks: (\d+)", 20)],          # 26 (2026-12-30)
    "check_eq_scatter_presets_ui": [(r"cross-section presets UI: (\d+) assertions", 28)],  # 37 (2026-12-30)
    "check_grid_z":              [(r"grid z checks: (\d+)", 700)],                  # 937 (2026-12-30)
    "check_grid_z_parity":       [(r"parity selftest: (\d+) assertions", 15)],    # 20
    "check_curve_band":          [(r"curve band checks: (\d+)", 350)],             # 479 (2026-12-30)
    "scalp_dryrun":              [(r"metrics: (\d+), failures", 20)],               # 29
    "check_scalp_fills":         [(r"parser cases: (\d+)", 9)],                     # 12
    "check_scalp_metrics":       [(r"files scanned: (\d+)", 2)],                    # 2
    "check_replay":              [(r"replay cases: (\d+)", 5)],                     # 6
    "check_scatter_invariants":  [(r"threshold positions swept: (\d+)", 30)],       # 63
    "check_market_calendar":     [("ok", 40)],                                      # 54
    "check_oo_sweep":            [("ok", 55)],                                      # 74
    "check_oo_backtest":         [("ok", 260)],                                     # 346
    "check_portfolio":           [(r"portfolio cases: (\d+)", 8)],                  # 10
    "check_portfolio_ui":        [(r"(\d+) clicked assertions", 200)],              # 265
    "check_oo_notes_ui":         [(r"(\d+) clicked assertions", 16)],               # 21
    "check_oo_sweep_ui":         [(r"(\d+) clicked assertions", 198)],              # 265 (the second facet)
    "check_oo_offstate":         [(r"(\d+) comparisons with the recording", 23)],   # 30
    "check_oo_split_ui":         [(r"(\d+) assertions, failures", 130)],            # 176
    "check_oo_market_sql":       [("ok", 150)],                                     # 197
    "check_ft_population":       [("ok", 90)],                                      # 119
    "check_ft_filters_ui":       [(r"(\d+) assertions, failures", 24)],             # 32 (+ min strike, export values; 2026-11-07)
    "check_ft_values_sql":       [("ok", 11)],                                      # 15
    "check_spx_metrics_sql":     [("ok", 22)],                                      # 29 (+ rank, 2026-11-18; temp mode not yet run here -- no initdb)
    "check_heatmap":             [(r"heatmap: (\d+) ok", 28)],                     # 38 (2026-11-19)
    "check_heatmap_sql":         [("ok", 17)],                                      # 23 (2026-11-19; temp mode not yet run here -- no initdb)
    "check_ft_sectors":          [(r"check_ft_sectors: (\d+) ok", 82)],             # 109 (+ cap provenance, exit avg_ret; 2026-11-07)
    "check_ft_sectors_ui":       [(r"(\d+) assertions, failures", 53)],             # 71 (+ exit pane layout; 2026-11-07)
    "check_strategy_signal":     [("ok", 85)],                                      # 112
    "check_strategy_signal_ui":  [(r"(\d+) assertions, failures", 100)],            # 137
    "check_strategy_signal_sql": [("ok", 16)],                                      # 21
    "check_live_hub":            [(r"hub cases: (\d+)", 20)],                       # 32
    "check_wall":                [(r"wall cases: (\d+)", 20)],                      # 26 (the 30 s window)
    "check_wall_ui":             [(r"wall ui: (\d+) assertions", 71)],              # 95 (range bars)
    "check_live_axis":           [(r"band positions checked: (\d+) flat", 300)],    # 400
    "check_broker":              [(r"broker cases: (\d+)", 13)],                    # 18
    "check_das":                 [(r"DAS cases: (\d+)", 22)],                       # 29
    "check_pool_wiring":         [(r"pool wiring cases: (\d+)", 7)],                # 9
    "check_vendored":            [(r"vendored files checked: (\d+) verbatim", 3),
                                  (r"\+ (\d+) fingerprinted", 1)],                  # 4 + 2
    "check_chart_contract":      [(r"state contract: (\d+) required", 10)],         # 20
    "check_routes_smoke":        [(r"page routes healthy: (\d+)/", 15)],            # 16
    "check_template_render":     [(r": \d+/(\d+) pages", 15)],                     # 19
}
# Gates with no natural count: each asserts fixed properties of one thing.
NO_NATURAL_COUNT = {
    "check_scalp_filters":    "drives one page's request builder through fixed cases",
    "check_live_layout":      "asserts the layout of one page",
    "check_live_reconcile":   "asserts fixed behaviours of one pane",
    "check_arrival_norm":     "asserts the edges of one bucketing function",
    "check_grid_equivalence": "a targeted comparison run by hand with --sweep",
}


def coverage_shortfalls(name: str, out: str) -> list[str]:
    """What the gate printed against what it declared it would cover."""
    bad = []
    for rx, least in COVERS.get(name, []):
        if rx == "ok":
            got, what = len(re.findall(r"^\s+ok\b", out, re.M)), '"ok" lines'
        else:
            m = re.findall(rx, out)
            if not m:
                bad.append(f"no count line matching {rx!r} -- it cannot show it covered anything")
                continue
            got, what = int(str(m[-1]).replace(",", "")), rx
        if got < least:
            bad.append(f"covered {got:,} ({what}), at least {least:,} expected")
    return bad


# Gates that need an argument this runner does not supply. Listed rather than
# discovered, so a gate that starts needing one does not quietly become a skip.
NEEDS_ARGS = {
    "check_template_render": "needs --ref GITREF — run it directly when a "
                             "template changed, comparing against a git ref",
    "check_grid_equivalence": "needs --sweep SWEEP — a targeted comparison, "
                              "run by hand against a specific sweep",
}


def _with_ref(g: Gate, ref: str, report: bool) -> Gate:
    """check_template_render with its --ref supplied (and, for a deploy,
    --report-diffs: an intended template change is listed, not failed)."""
    if g.name != "check_template_render":
        return g
    argv = [*g.argv, "--ref", ref] + (["--report-diffs"] if report else [])
    out = Gate(g.name, argv, note=f"rendered vs {ref}", slow=g.slow, vps=g.vps)
    out.ref_supplied = True
    return out


def run_one(g: Gate, live: bool):
    t0 = time.monotonic()
    if g.name == "node --check":
        outs, codes = [], []
        for f in JS_FILES:
            p = subprocess.run(["node", "--check", str(ROOT / f)],
                               capture_output=True, text=True, cwd=ROOT,
                               encoding="utf-8", errors="replace")
            codes.append(p.returncode)
            if p.returncode:
                outs.append(f"{f}: {(p.stderr or '').strip().splitlines()[:1]}")
        outs.append(f"files checked: {len(JS_FILES)}")
        return g, max(codes or [0]), "\n".join(outs), time.monotonic() - t0, ""

    argv = list(g.argv)
    if live and g.live_flag:
        argv.append("--live")
    # UTF-8 explicitly: these scripts print em-dashes and sigma, and the
    # default console codepage on Windows turns them into mojibake in the
    # captured text even though they render correctly when run directly.
    p = subprocess.run(argv, capture_output=True, text=True, cwd=ROOT,
                       encoding="utf-8", errors="replace")
    # stdout and stderr kept APART. A gate's summary is its last stdout line,
    # and several of these configure logging, so a stray WARNING on stderr
    # would otherwise become the line the table reports.
    return g, p.returncode, (p.stdout or ""), time.monotonic() - t0, (p.stderr or "")


SKIPPED_LINE = re.compile(r"^\s*SKIPPED: (.+)$", re.M)


# A line that SAYS it skipped something without the SKIPPED: form. Exit 0
# with one of these is an undeclared skip: a PASS the gate did not earn.
UNDECLARED_SKIP = re.compile(r"^\s*(SKIP|SKIPPED)\b(?!: )|\bSKIPPED\b(?!:)", re.M)


def undeclared_skips(out: str) -> list[str]:
    return [l.strip() for l in out.splitlines() if UNDECLARED_SKIP.search(l) and not SKIPPED_LINE.match(l)]


def skipped_parts(out: str) -> list[str]:
    """The parts a gate said it did not run (see SKIPPED: in the docstring)."""
    return [m.strip() for m in SKIPPED_LINE.findall(out)]


def last_line(text: str) -> str:
    lines = [l.rstrip() for l in text.splitlines() if l.strip()]
    return lines[-1] if lines else ""


def main() -> int:
    undeclared = [g.name for g in GATES if g.name not in COVERS and g.name not in NO_NATURAL_COUNT]
    if undeclared:
        print("every gate must declare what it covers (COVERS) or why it has no count (NO_NATURAL_COUNT); "
              "not declared: " + ", ".join(undeclared))
        return 2
    args = [a for a in sys.argv[1:]]
    live = "--live" in args
    slow = "--slow" in args
    deploy = "--deploy" in args
    vps = "--vps" in args
    ref = None
    if "--ref" in args:
        i = args.index("--ref")
        if i + 1 >= len(args):
            print("--ref needs a git ref")
            return 2
        ref = args.pop(i + 1)
        args.pop(i)
    if vps and ref is None:
        ref = "ORIG_HEAD"
    pats = [a for a in args if not a.startswith("--")]

    if vps:
        gates = [g for g in GATES if g.vps]
    else:
        gates = [g for g in GATES if slow or not g.slow]
    if ref:
        gates = [_with_ref(g, ref, report=vps) for g in gates]
    if pats:
        gates = [g for g in gates if any(p in g.name for p in pats)]
    if not gates:
        print(f"no gate matches {pats}")
        return 2

    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(lambda g: run_one(g, live), gates))
    # By NAME: _with_ref() hands back a new Gate for template_render, which is
    # not the object in GATES.
    order = {g.name: i for i, g in enumerate(GATES)}
    results.sort(key=lambda r: order[r[0].name])

    width = max(len(g.name) for g, *_ in results)
    passed = failed = skipped = crashed = 0
    failures = []
    not_run = []          # (gate, what, why) -- every skip, listed at the end
    # Details are WRAPPED under their own column, never cut: a message cut
    # mid-sentence ("-- what cam") is unreadable output, which is how every
    # failure P0 found went unread.
    term = shutil.get_terminal_size((140, 24)).columns
    lead = 2 + 5 + 1 + width + 2 + 6 + 2
    wrap_at = max(60, min(term, 160) - lead)

    print()
    for g, code, out, secs, err in results:
        status, detail = "PASS", g.note
        parts = skipped_parts(out)
        if g.name in NEEDS_ARGS and not getattr(g, "ref_supplied", False):
            status, detail = "SKIP", NEEDS_ARGS[g.name]
            not_run.append((g.name, "the whole gate", NEEDS_ARGS[g.name]))
        elif g.can_skip and code == EXIT_SKIPPED:
            what = ("not run: " + "; ".join(parts)) if parts else (last_line(out) or "could not run on this host")
            if deploy:
                status, detail = "FAIL", "could not run on this host (--deploy): " + what
                failures.append((g.name, (out + err)))
            else:
                status, detail = "SKIP", (f"ran, except -- {what}" if parts else what)
                for p_ in parts or [what]:
                    not_run.append((g.name, *(p_.split(" -- ", 1) if " -- " in p_ else (p_, ""))))
        elif code != 0:
            gap = ENV_GAPS.get(g.name)
            if gap and gap[0] in (out + err) and deploy:
                # Same rule as a skip: a deploy check that could not run a
                # gate has not checked what that gate checks.
                status, detail = "FAIL", f"could not run on this host (--deploy): {gap[1]}"
                failures.append((g.name, (out + err)))
            elif gap and gap[0] in (out + err):
                status, detail = "SKIP", gap[1]
                not_run.append((g.name, "the whole gate", gap[1]))
            elif crash_of(g.name, err):
                status, detail = "CRASH", "died of " + crash_of(g.name, err) + "; the rest of this gate did not run"
                failures.append((g.name, (out + err)))
            else:
                status, detail = "FAIL", (last_line(out) or last_line(err)
                                          or f"exit {code}")
                failures.append((g.name, (out + err)))

        # THE CLASS-CLOSER (2026-10-25): exit 0 but the output says something
        # was skipped in its own words -- the shape of all four instances of
        # "PASS without running". Refused until the gate declares it.
        # Ran, but over too little to mean anything (PASS, or SKIP of a part).
        if status == "PASS" or (status == "SKIP" and parts):
            short = coverage_shortfalls(g.name, out)
            if short:
                status, detail = "FAIL", "covered too little: " + "; ".join(short)
                failures.append((g.name, (out + err)))
        if status == "PASS" and undeclared_skips(out):
            status, detail = "FAIL", ("says it skipped something but exited 0 (declare it as 'SKIPPED: what -- why' "
                                      "and exit EXIT_SKIPPED): " + undeclared_skips(out)[0])
            failures.append((g.name, (out + err)))

        if status == "PASS":
            passed += 1
            summary = last_line(out)
            detail = summary if summary else detail
        elif status == "FAIL":
            failed += 1
        elif status == "CRASH":
            crashed += 1
        else:
            skipped += 1

        lines = textwrap.wrap(detail.strip(), wrap_at) or [""]
        print(f"  {status:<5} {g.name:<{width}}  {secs:5.1f}s  {lines[0]}")
        for more in lines[1:]:
            print(" " * lead + more)

    # The full output of anything that failed, after the table, so the table
    # stays readable and the detail is still one screen away.
    for name, out in failures:
        print(f"\n{'─' * 70}\n{name}\n{'─' * 70}")
        print(out.rstrip()[:4000])

    print()
    bits = [f"{passed} passed"]
    if failed:
        bits.append(f"{failed} FAILED")
    if crashed:
        bits.append(f"{crashed} CRASHED (each stopped part-way)")
    if skipped:
        bits.append(f"{skipped} SKIPPED in whole or part")
    print("  " + ", ".join(bits))
    if not_run:
        # Named again at the bottom, part by part. A skip mentioned once in
        # a table is a skip that gets read as a pass.
        print("  not run:")
        for gate, what, why in not_run:
            for i, line in enumerate(textwrap.wrap(f"{gate}: {what}" + (f" -- {why}" if why else ""), 120)):
                print(("    " if i == 0 else "      ") + line)
        if not deploy and any(g.can_skip and code == EXIT_SKIPPED for g, code, *_ in results):
            print("  (under --deploy every skip is a FAIL)")
    if not slow and not vps:
        n = sum(1 for g in GATES if g.slow)
        print(f"    {n} slow gates omitted; add --slow to include them")
    print()
    return 1 if failed or crashed else 0


if __name__ == "__main__":
    sys.exit(main())
