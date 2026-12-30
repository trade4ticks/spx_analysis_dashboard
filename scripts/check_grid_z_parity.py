"""Surface grid vs the stored metrics, READ-ONLY on the live database.

    .venv/bin/python scripts/check_grid_z_parity.py --live            # the VPS
    .venv/bin/python scripts/check_grid_z_parity.py --live --tickers ADBE,AAPL
    .venv/bin/python scripts/check_grid_z_parity.py --selftest        # offline

Where the grid and the precomputed metrics describe the same quantity, they
must agree. The overlap is every stored tenor (7/14/21/30/60/90) at the four
wing nodes (10p = put_delta 10, 25p = 25, 25c = 75, 10c = 90):

  grid view        stored column                        z columns
  iv               iv_{t}d_{x}                          _z_63, _z_252
  iv_minus_atm     skew_raw_{t}d_{x}_atm                _z_63, _z_252
  iv_rel_atm       skew_rel_{t}d_{x}_atm                _z_63, _z_252

For a sample of tickers, dates (recent, mid, the start of each ticker's
history, and any date the coverage check finds a gap on) and snapshots (15:45
and an intraday bucket), the REAL /surface-grid handler is called for all nine
views (three bases, three z views at both windows) and every overlapping cell
is compared with the stored value BEFORE any rounding or masking -- the
handler returns unrounded, unmasked values. NULL against non-NULL is a
discrepancy like any other.

  base values   expected bit-identical (reported if |diff| > 1e-12)
  z-scores      |diff| <= 1e-9
  extrap flag   the grid's skew-cell flag must equal the stored metric's
                (node OR ATM's 50-delta proxy)

Every z discrepancy is CLASSIFIED, never dropped. A third z is computed the
pipeline's way from the STORED history (equity_metrics, the same window), and
the two histories are compared day by day:

  STALE_STORED_Z           the grid equals the z recomputed from stored
                           history; the stored z does not (written before a
                           backfill / recompute)
  STORED_Z_MISSING         stored z NULL where stored history scores it
  MISSING_SURFACE_HISTORY  a history day has a stored value but no surface /
                           ATM row -- pruned or never written
  STORED_HISTORY_SHORTER   a history day has a surface value but no stored
                           value (e.g. before a family's backfill start)
  SURFACE_VS_STORED        both have the day, the values differ
  CALC_ERROR               same inputs, different z: the grid is wrong

Base-value discrepancies are MISSING_SURFACE_TODAY / STORED_NULL_TODAY /
BASE_MISMATCH. Exit 1 on any CALC_ERROR, BASE_MISMATCH or flag mismatch; the
data categories are printed in full and summarised, and do not fail the run.

COVERAGE (the second half): per sampled ticker, every equity_metrics 15:45
date in the ticker's history is checked for a 15:45 surface and ATM, with the
node count per day; a missing day BEFORE the ticker's first 15:45 surface is
"start of dataset", one AFTER it is an unexpected GAP. And per snapshot bucket,
how far back equity_atm keeps it -- which is how the retention policy (09:45
and 15:45 kept, older five-minute buckets pruned) is verified rather than
assumed.

Read-only: every connection has default_transaction_read_only=on and a write
is proven refused before anything else runs. Nothing is written, ever.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.metrics_config import (  # noqa: E402
    BASELINE_MIN_N, BASELINE_SNAPSHOT, MIN_IV_DENOMINATOR, TENORS, Z_MIN_OBS, Z_WINDOWS,
)

NODES = {"10p": 10, "25p": 25, "25c": 75, "10c": 90}
BASE_VIEWS = {"iv": "iv_{t}d_{x}", "iv_minus_atm": "skew_raw_{t}d_{x}_atm",
              "iv_rel_atm": "skew_rel_{t}d_{x}_atm"}
Z_VIEW = {"iv": "z_iv", "iv_minus_atm": "z_iv_minus_atm", "iv_rel_atm": "z_iv_rel_atm"}
KIND = {"iv": "iv", "iv_minus_atm": "raw", "iv_rel_atm": "rel"}
BASE_TOL, Z_TOL = 1e-12, 1e-9
FAILING = {"CALC_ERROR", "BASE_MISMATCH", "FLAG_MISMATCH"}

# ── SQL (module constants so --selftest can parse every one) ────────────────

SQL_LATEST = "SELECT max(trade_date) FROM equity_metrics WHERE snapshot = $1"
SQL_TICKERS = "SELECT DISTINCT ticker FROM equity_metrics WHERE trade_date = $1 AND snapshot = $2"
SQL_DATES = ("SELECT trade_date FROM equity_metrics WHERE ticker = $1 AND snapshot = $2 "
             "ORDER BY trade_date")
SQL_SNAPS = ("SELECT DISTINCT snapshot FROM equity_metrics WHERE ticker = $1 AND trade_date = $2 "
             "ORDER BY snapshot")
SQL_STORED_HIST = ("SELECT trade_date, {col} AS v FROM equity_metrics "
                   "WHERE ticker = $1 AND snapshot = $2 AND trade_date < $3 "
                   "ORDER BY trade_date DESC LIMIT $4")
SQL_SURF_HIST = ("SELECT s.trade_date, s.iv, a.atm_iv FROM equity_surface s "
                 "LEFT JOIN equity_atm a ON a.ticker = s.ticker AND a.trade_date = s.trade_date "
                 "AND a.snapshot = s.snapshot AND a.dte = s.dte "
                 "WHERE s.ticker = $1 AND s.snapshot = $2 AND s.dte = $3 AND s.put_delta = $4 "
                 "AND s.trade_date = ANY($5::date[])")
SQL_COV_SURF = ("SELECT trade_date, count(*) AS n FROM equity_surface "
                "WHERE ticker = $1 AND snapshot = $2 AND trade_date >= $3 GROUP BY trade_date")
SQL_COV_ATM = ("SELECT trade_date, count(*) AS n FROM equity_atm "
               "WHERE ticker = $1 AND snapshot = $2 AND trade_date >= $3 GROUP BY trade_date")
SQL_FIRST_SURF = ("SELECT min(trade_date) FROM equity_atm WHERE ticker = $1 AND snapshot = $2")
SQL_RETENTION = ("SELECT snapshot, count(DISTINCT trade_date) AS days, min(trade_date) AS first, "
                 "max(trade_date) AS last FROM equity_atm WHERE ticker = $1 GROUP BY snapshot "
                 "ORDER BY snapshot")


def _f(v):
    import math
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def stored_cols():
    """Every stored column the overlap needs, base and z, plus the flags."""
    base, z, flags = [], [], []
    for t in TENORS:
        for x in NODES:
            for view, pat in BASE_VIEWS.items():
                c = pat.format(t=t, x=x)
                base.append(c)
                z += [f"{c}_z_{w}" for w in Z_WINDOWS]
            flags.append(f"extrap_{x}_{t}d")
        flags.append(f"extrap_atm_{t}d")
    return base, z, flags


def sql_stored_row():
    base, z, flags = stored_cols()
    sel = ([f'm."{c}"' for c in base + flags] + [f'z."{c}"' for c in z])
    return ("SELECT " + ", ".join(sel) + " FROM equity_metrics m "
            "LEFT JOIN equity_metrics_z z ON z.ticker = m.ticker AND z.trade_date = m.trade_date "
            "AND z.snapshot = m.snapshot "
            "WHERE m.ticker = $1 AND m.trade_date = $2 AND m.snapshot = $3")


# ── the pure parts (held by --selftest) ─────────────────────────────────────
#
# The REFERENCE is this script's own transcription of the pipeline
# (metrics_store.window_stats, metrics_compute._skew_spread), deliberately NOT
# the dashboard's grid_window_stats / grid_measure: a reference that called
# the code under test would vouch for its bugs, and a wrong grid would come
# out as "stale stored z" instead of CALC_ERROR.

def pipe_window_stats(series, window):
    vals = [v for v in series if v is not None]
    if len(vals) < max(Z_MIN_OBS[window], BASELINE_MIN_N):
        return None
    m = sum(vals) / len(vals)
    var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1)
    sd = var ** 0.5
    return (m, sd) if sd > 1e-12 else None


def pipe_measure(kind, iv, atm):
    iv, atm = _f(iv), _f(atm)
    if iv is None:
        return None
    if kind == "iv":
        return iv
    if atm is None:
        return None
    if kind == "raw":
        return _f(iv - atm)
    return _f(iv / atm - 1.0) if atm >= MIN_IV_DENOMINATOR else None


def close(a, b, tol):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol


def classify_base(grid_v, stored_v):
    if close(grid_v, stored_v, BASE_TOL):
        return None
    if grid_v is None:
        return "MISSING_SURFACE_TODAY"
    if stored_v is None:
        return "STORED_NULL_TODAY"
    return "BASE_MISMATCH"


def classify_z(grid_z, stored_z, ref_z, hist_stored, hist_surface, today_missing=False):
    """One z discrepancy -> its category. None when they agree.

    ref_z         the pipeline's z over the STORED history (same window)
    today_missing the grid has no base value today where the stored row has
                  one -- the z cannot exist, and the base comparison already
                  reported the day as MISSING_SURFACE_TODAY
    hist_stored   {date: value} the stored history, NULLs included
    hist_surface  {date: value} the same days computed from surface / ATM
    """
    if close(grid_z, stored_z, Z_TOL):
        return None
    if close(grid_z, ref_z, Z_TOL):
        return "STORED_Z_MISSING" if stored_z is None else "STALE_STORED_Z"
    if grid_z is None and today_missing:
        return "MISSING_SURFACE_TODAY"
    days = sorted(hist_stored)
    if any(hist_stored[d] is not None and hist_surface.get(d) is None for d in days):
        return "MISSING_SURFACE_HISTORY"
    if any(hist_stored[d] is None and hist_surface.get(d) is not None for d in days):
        return "STORED_HISTORY_SHORTER"
    if any(not close(hist_stored[d], hist_surface.get(d), BASE_TOL) for d in days):
        return "SURFACE_VS_STORED"
    return "CALC_ERROR"


def classify_day(d, first_surface):
    return "start of dataset" if (first_surface is None or d < first_surface) else "GAP"


OKS: list = []
LAST_RUN: dict = {}


def selftest() -> int:
    import datetime as dt
    fails = []

    def ok(c, what):
        OKS.append(what)
        if not c:
            fails.append(what)
            print("  FAIL", what)

    d1, d2 = dt.date(2026, 1, 2), dt.date(2026, 1, 5)
    ok(classify_z(1.0, 1.0 + 5e-10, 1.0, {}, {}) is None, "within 1e-9 agrees")
    ok(classify_z(1.0, 1.1, 1.0, {}, {}) == "STALE_STORED_Z", "grid = ref, stored off -> stale")
    ok(classify_z(1.0, None, 1.0, {}, {}) == "STORED_Z_MISSING", "stored NULL, ref scores -> missing")
    ok(classify_z(1.0, 1.1, 1.2, {d1: 0.1, d2: 0.2}, {d1: 0.1}) == "MISSING_SURFACE_HISTORY",
       "a stored day without surface -> missing surface history")
    ok(classify_z(1.0, 1.1, 1.2, {d1: None, d2: 0.2}, {d1: 0.1, d2: 0.2}) == "STORED_HISTORY_SHORTER",
       "a surface day without stored -> stored history shorter")
    ok(classify_z(1.0, 1.1, 1.2, {d1: 0.1}, {d1: 0.2}) == "SURFACE_VS_STORED", "values differ -> divergence")
    ok(classify_z(1.0, 1.1, 1.2, {d1: 0.1}, {d1: 0.1}) == "CALC_ERROR", "same inputs, different z -> calc error")
    ok(classify_z(None, 1.0, None, {d1: 0.1}, {d1: 0.1}) == "STALE_STORED_Z",
       "stored z where its own history no longer scores one -> stale")
    ok(classify_z(None, 1.0, 1.0, {d1: 0.1}, {d1: 0.1}) == "CALC_ERROR",
       "a NULL grid z where identical inputs score -> calc error")
    ok(classify_z(None, None, None, {}, {}) is None, "both NULL agree")
    ok(classify_z(None, 1.0, 1.0, {d1: 0.1}, {d1: 0.1}, today_missing=True) == "MISSING_SURFACE_TODAY",
       "no surface today -> the z is missing for that reason, not a calc error")
    ok(classify_base(None, 0.3) == "MISSING_SURFACE_TODAY", "grid NULL today")
    ok(classify_base(0.3, None) == "STORED_NULL_TODAY", "stored NULL today")
    ok(classify_base(0.3, 0.3 + 1e-9) == "BASE_MISMATCH", "base values must be bit-close")
    ok(classify_base(0.3, 0.3) is None, "equal base values agree")
    ok(classify_day(d1, d2) == "start of dataset" and classify_day(d2, d1) == "GAP", "coverage day classes")
    ok(pipe_measure("rel", 0.3, 1e-13) is None and pipe_measure("raw", 0.3, 0.2) == 0.3 - 0.2,
       "reference measure: rel denominator, raw spread")
    ok(pipe_window_stats([None] * 43 + [0.1, 0.2] * 10, 63) is None, "reference: 20 valid of 63 is NULL")
    ok(pipe_window_stats([None] * 42 + [0.1, 0.2] * 10 + [0.3], 63) is not None, "reference: 21 valid scores")
    base, z, flags = stored_cols()
    ok(len(base) == 72 and len(z) == 144 and len(flags) == 30, "the overlap: 72 base, 144 z, 30 flags")
    try:
        import sqlglot
        stmts = [SQL_LATEST, SQL_TICKERS, SQL_DATES, SQL_SNAPS,
                 SQL_STORED_HIST.format(col='"iv_30d_10p"'), SQL_SURF_HIST, SQL_COV_SURF,
                 SQL_COV_ATM, SQL_FIRST_SURF, SQL_RETENTION, sql_stored_row()]
        for s in stmts:
            try:
                sqlglot.parse_one(re.sub(r"\$\d+", "NULL", s).replace("::date[]", ""), dialect="postgres")
            except Exception as e:
                ok(False, f"SQL does not parse: {s[:80]} ({e})")
        print(f"sql statements parsed: {len(stmts)}")
    except ImportError:
        print("  (sqlglot not installed: SQL parse skipped)")
    print(f"parity selftest: {len(OKS)} assertions, failed: {len(fails)}")
    return 1 if fails else 0


# ── live ─────────────────────────────────────────────────────────────────────

async def coverage(conn, ticker, axes_n, out):
    """Every 15:45 metrics day: is there a 15:45 surface / ATM, and how full?"""
    days = [r["trade_date"] for r in await conn.fetch(SQL_DATES, ticker, BASELINE_SNAPSHOT)]
    if not days:
        out.append(f"  {ticker}: no 15:45 metrics rows")
        return set()
    first_atm = await conn.fetchval(SQL_FIRST_SURF, ticker, BASELINE_SNAPSHOT)
    surf = {r["trade_date"]: r["n"] for r in await conn.fetch(SQL_COV_SURF, ticker, BASELINE_SNAPSHOT, days[0])}
    atm = {r["trade_date"]: r["n"] for r in await conn.fetch(SQL_COV_ATM, ticker, BASELINE_SNAPSHOT, days[0])}
    miss_s = [d for d in days if d not in surf]
    miss_a = [d for d in days if d not in atm]
    partial = [d for d in days if d in surf and axes_n and surf[d] < axes_n]
    gaps_s = [d for d in miss_s if classify_day(d, first_atm) == "GAP"]
    gaps_a = [d for d in miss_a if classify_day(d, first_atm) == "GAP"]
    last = days[-252:]
    out.append(
        f"  {ticker}: {len(days)} metrics 15:45 days {days[0]} -> {days[-1]}; "
        f"first 15:45 ATM {first_atm}; surface missing {len(miss_s)} "
        f"({len(miss_s) - len(gaps_s)} start of dataset, {len(gaps_s)} GAP); "
        f"ATM missing {len(miss_a)} ({len(gaps_a)} GAP); partial surface days {len(partial)} "
        f"(< {axes_n} nodes); last 252 rows: {sum(1 for d in last if d in surf)} with surface, "
        f"{sum(1 for d in last if d in atm)} with ATM, window spans {last[0]} -> {last[-1]}")
    for label, ds in (("surface GAP", gaps_s), ("ATM GAP", gaps_a), ("partial surface", partial)):
        if ds:
            out.append(f"      {label}: " + ", ".join(str(d) for d in ds[:20])
                       + (f" ... (+{len(ds) - 20})" if len(ds) > 20 else ""))
    ret = await conn.fetch(SQL_RETENTION, ticker)
    keep = [r for r in ret if r["snapshot"] in ("0945", BASELINE_SNAPSHOT)]
    rest = [r for r in ret if r["snapshot"] not in ("0945", BASELINE_SNAPSHOT)]
    for r in keep:
        out.append(f"      retention {r['snapshot']}: {r['days']} days {r['first']} -> {r['last']}")
    if rest:
        firsts = sorted(r["first"] for r in rest)
        out.append(f"      retention other buckets: {len(rest)} buckets, earliest kept day "
                   f"{firsts[0]} .. {firsts[-1]}, days kept {min(r['days'] for r in rest)}"
                   f"..{max(r['days'] for r in rest)} (pruned if far later than 09:45 / 15:45)")
    return set(gaps_s) | set(gaps_a)


async def run_live(dsn, tickers, n_tickers, n_dates, seed, show):
    import asyncpg
    import app.routers.equity_iv_surface as eivs

    pool = await asyncpg.create_pool(
        dsn, min_size=1, max_size=3,
        server_settings={"default_transaction_read_only": "on", "statement_timeout": "180000"})
    rnd = random.Random(seed)
    disc, counts, cov_out = [], Counter(), []
    n_cmp = Counter()
    try:
        async with pool.acquire() as conn:
            ro = await conn.fetchval("SHOW default_transaction_read_only")
            if ro != "on":
                print("FAIL: the connection is not read-only; stopping")
                return 1
            try:
                await conn.execute("CREATE TEMP TABLE grid_parity_probe (x int)")
                print("FAIL: a write was NOT refused; stopping")
                return 1
            except asyncpg.exceptions.ReadOnlySQLTransactionError:
                print("read-only: confirmed (a write was refused)")

            latest = await conn.fetchval(SQL_LATEST, BASELINE_SNAPSHOT)
            if not tickers:
                allt = sorted(r["ticker"] for r in await conn.fetch(SQL_TICKERS, latest, BASELINE_SNAPSHOT))
                tickers = rnd.sample(allt, min(n_tickers, len(allt)))
            print(f"latest 15:45 date {latest}; tickers: {', '.join(tickers)}")

        stored_sql = sql_stored_row()
        for tk in tickers:
            eivs._axes_cache.pop(tk, None)
            ax = await eivs._axes(pool, tk)
            async with pool.acquire() as conn:
                gaps = await coverage(conn, tk, len(ax["dtes"]) * len(ax["deltas"]), cov_out)
                days = [r["trade_date"] for r in await conn.fetch(SQL_DATES, tk, BASELINE_SNAPSHOT)]
                if not days:
                    continue
                # recent, the very start (thin history), mid, and any gap day
                pick = {days[-1]}
                pick |= set(days[:3]) | {days[min(len(days) - 1, 30)], days[min(len(days) - 1, 70)]}
                pick |= set(rnd.sample(days, min(n_dates, len(days))))
                pick |= set(sorted(gaps)[:2]) & set(days)
                samples = []
                for d in sorted(pick):
                    snaps = [r["snapshot"] for r in await conn.fetch(SQL_SNAPS, tk, d)]
                    use = [BASELINE_SNAPSHOT] if BASELINE_SNAPSHOT in snaps else []
                    others = [s for s in snaps if s != BASELINE_SNAPSHOT]
                    if others:
                        use.append(others[-1] if d == days[-1] else rnd.choice(others))
                    samples += [(d, s) for s in use]

            for d, snap in samples:
                async with pool.acquire() as conn:
                    srow = await conn.fetchrow(stored_sql, tk, d, snap)
                if srow is None:
                    continue
                for bview, pat in BASE_VIEWS.items():
                    g = await eivs.surface_grid(ticker=tk, view=bview, date=str(d), snapshot=snap,
                                                window="1y", exclude_extrapolated=True,
                                                z_window=63, pool=pool)
                    cells = {(c["dte"], c["put_delta"]): c for c in g["cells"]}
                    zg = {}
                    for w in Z_WINDOWS:
                        jz = await eivs.surface_grid(ticker=tk, view=Z_VIEW[bview], date=str(d),
                                                     snapshot=snap, window="1y",
                                                     exclude_extrapolated=True, z_window=w, pool=pool)
                        zg[w] = {(c["dte"], c["put_delta"]): c for c in jz["cells"]}
                    for t in TENORS:
                        for x, pd in NODES.items():
                            col = pat.format(t=t, x=x)
                            c = cells.get((t, pd))
                            gv = None if c is None else c["v"]
                            sv = _f(srow[col])
                            n_cmp["base"] += 1
                            ex_in = bool(srow[f"extrap_{x}_{t}d"]) or (
                                bview != "iv" and bool(srow[f"extrap_atm_{t}d"]))
                            if ex_in:
                                n_cmp["with extrapolated input"] += 1
                            cat = classify_base(gv, sv)
                            if cat:
                                counts[cat] += 1
                                disc.append((cat, tk, d, snap, t, pd, col, "-", gv, sv))
                            if c is not None and bview != "iv":
                                n_cmp["flag"] += 1
                                if bool(c["extrap"]) != ex_in:
                                    counts["FLAG_MISMATCH"] += 1
                                    disc.append(("FLAG_MISMATCH", tk, d, snap, t, pd, col, "-",
                                                 c["extrap"], ex_in))
                            for w in Z_WINDOWS:
                                zc = zg[w].get((t, pd))
                                gz = None if zc is None else zc["v"]
                                sz = _f(srow[f"{col}_z_{w}"])
                                n_cmp["z"] += 1
                                if gz is None and sz is None:
                                    n_cmp["both NULL z"] += 1
                                if close(gz, sz, Z_TOL):
                                    continue
                                async with pool.acquire() as conn:
                                    hs = await conn.fetch(SQL_STORED_HIST.format(col=f'"{col}"'),
                                                          tk, BASELINE_SNAPSHOT, d, w)
                                    hist_stored = {r["trade_date"]: _f(r["v"]) for r in hs}
                                    sh = await conn.fetch(SQL_SURF_HIST, tk, BASELINE_SNAPSHOT, t, pd,
                                                          list(hist_stored))
                                hist_surface = {r["trade_date"]: pipe_measure(KIND[bview], r["iv"], r["atm_iv"])
                                                for r in sh}
                                st = pipe_window_stats([hist_stored[k] for k in sorted(hist_stored)], w)
                                ref = None if (st is None or sv is None) else (sv - st[0]) / st[1]
                                cat = classify_z(gz, sz, ref, hist_stored, hist_surface,
                                                 today_missing=(gv is None and sv is not None))
                                if cat:
                                    counts[cat] += 1
                                    disc.append((cat, tk, d, snap, t, pd, col, w, gz, sz))
            print(f"  {tk}: {len(samples)} (date, snapshot) samples compared")
    finally:
        await pool.close()

    print("\nCOVERAGE (15:45 surface / ATM behind the equity_metrics spine)")
    for line in cov_out:
        print(line)

    print("\nPARITY")
    for k, v in sorted(n_cmp.items()):
        print(f"  compared {k}: {v}")
    if not n_cmp["with extrapolated input"]:
        print("  NOTE: no compared cell had an extrapolated input; widen the sample (--n-tickers)")
    by_cat = defaultdict(list)
    for row in disc:
        by_cat[row[0]].append(row)
    for cat in sorted(by_cat):
        rows = by_cat[cat]
        tag = "FAIL" if cat in FAILING else "DATA"
        print(f"\n  [{tag}] {cat}: {len(rows)}")
        for (_, tk, d, snap, t, pd, col, w, gv, sv) in rows[:show]:
            print(f"    {tk} {d} {snap} {t}d delta={pd} {col} window={w} grid={gv!r} stored={sv!r}")
        if len(rows) > show:
            print(f"    ... {len(rows) - show} more (raise --show to list them)")
    bad = sum(v for k, v in counts.items() if k in FAILING)
    data = sum(v for k, v in counts.items() if k not in FAILING)
    LAST_RUN.clear()
    LAST_RUN.update(counts=dict(counts), compared=dict(n_cmp), disc=disc)
    print(f"\ngrid parity: {sum(n_cmp[k] for k in ('base', 'z', 'flag'))} comparisons, "
          f"calculation failures: {bad}, data discrepancies: {data}")
    return 1 if bad else 0


def main() -> int:
    sys.stdout.reconfigure(errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--live", action="store_true", help="read-only run against OI_DATABASE_URL")
    ap.add_argument("--selftest", action="store_true", help="offline: classifier and SQL")
    ap.add_argument("--dsn")
    ap.add_argument("--tickers", help="comma list; default a random sample")
    ap.add_argument("--n-tickers", type=int, default=6)
    ap.add_argument("--n-dates", type=int, default=4, help="random dates per ticker, besides the fixed ones")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--show", type=int, default=40, help="discrepancies listed per category")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.live:
        ap.print_help()
        return 2
    dsn = a.dsn
    if not dsn:
        try:
            from dotenv import load_dotenv
            load_dotenv(ROOT / ".env")
        except ImportError:
            pass
        dsn = os.getenv("OI_DATABASE_URL")
    if not dsn:
        print("FAIL: --live needs OI_DATABASE_URL (environment or .env) or --dsn")
        return 1
    tickers = [t.strip().upper() for t in a.tickers.split(",")] if a.tickers else None
    return asyncio.run(run_live(dsn, tickers, a.n_tickers, a.n_dates, a.seed, a.show))


if __name__ == "__main__":
    sys.exit(main())
