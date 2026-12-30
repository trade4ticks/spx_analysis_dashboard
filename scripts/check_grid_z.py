"""Gate: the surface grid's views and z-scores, offline, against the pipeline.

The grid now scores its z exactly as the stored metrics are scored, and it
computes that in Python precisely so it can be held to the pipeline without a
database. This drives the REAL /surface-grid handler over an in-memory fake of
equity_metrics / equity_surface / equity_atm (the fake answers the handler's
own SQL by shape: the spine honours `trade_date < d ORDER BY DESC LIMIT w`),
and checks the result against:

  - the PIPELINE's own functions, lifted out of the Open_Interest checkout by
    AST (metrics_store.window_stats, metrics_compute._skew_spread and _f) --
    so the comparison is with the code that writes the stored columns, not
    with a restatement of it. Without the checkout that part SKIPS, declared.
  - an independent textbook reference (statistics.mean / stdev).

Cases: raw / relative / IV values; relative's denominator rule; each history
day normalised by ITS OWN ATM (a today's-ATM variant is shown to differ); NULL
days counted in the window (a reach-further-back variant is shown to differ);
the 21 / 63 thresholds at the boundary; a flat history; the scored date never
in its own window; Z window independent of the History window; extrapolated
history included and the toggle not touching z; the ATM proxy flag on skew
cells only; a missing ATM row; 1d / 5d unchanged; a bad z_window refused.
"""
from __future__ import annotations

import ast
import asyncio
import re
import datetime as dt
import math
import os
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app.routers.equity_iv_surface as eivs  # noqa: E402
from app.metrics_config import (  # noqa: E402
    BASELINE_MIN_N, MIN_IV_DENOMINATOR, SKEW_SPREADS, Z_MIN_OBS,
)

OI_ROOT = Path(os.getenv("OI_PROJECT_ROOT", ROOT.parent / "Open_Interest"))
EXIT_SKIPPED = 3
FAILS: list[str] = []
N = [0]


def check(ok: bool, what: str) -> None:
    N[0] += 1
    if not ok:
        FAILS.append(what)
        print("  FAIL", what)


def close(a, b, tol=1e-12):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol


# ── the pipeline's own functions, lifted by AST ──────────────────────────────

def pipeline_funcs():
    """window_stats, _skew_spread, _f from the Open_Interest checkout, or None."""
    store = OI_ROOT / "lib" / "metrics_store.py"
    comp = OI_ROOT / "lib" / "metrics_compute.py"
    if not (store.exists() and comp.exists()):
        return None
    ns = {"Z_MIN_OBS": Z_MIN_OBS, "BASELINE_MIN_N": BASELINE_MIN_N,
          "SKEW_SPREADS": SKEW_SPREADS, "MIN_IV_DENOMINATOR": MIN_IV_DENOMINATOR,
          "math": math}
    for path, names in ((store, {"window_stats"}), (comp, {"_f", "_skew_spread"})):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                exec(compile(ast.Module([node], []), str(path), "exec"), ns)
                names = names - {node.name}
        if names:
            return None
    return ns


# ── an in-memory database that answers the handler's SQL ────────────────────

SNAP = "1545"
DTES = [7, 14, 30]
DELTAS = [10, 25, 50, 75, 90]


class Rec(dict):
    def get(self, k, default=None):
        return dict.get(self, k, default)


class DB:
    def __init__(self):
        self.metrics = set()         # {(date, snap)}  -- the spine source
        self.surface = {}            # (date, snap, dte, pd) -> (iv, extrap)
        self.atm = {}                # (date, snap, dte) -> atm_iv

    def nodes(self, d, snap):
        return sorted((k[2], k[3]) for k in self.surface if k[0] == d and k[1] == snap)


class Conn:
    def __init__(self, db):
        self.db = db

    async def fetchval(self, sql, *args):
        flat = " ".join(sql.split())
        if "max(trade_date)" in flat:
            return max(d for d, _ in self.db.metrics)
        if "max(snapshot)" in flat:
            return max(s for d, s in self.db.metrics if d == args[0])
        if "SELECT DISTINCT trade_date FROM equity_atm" in flat:     # chg reference
            ticker, snap, d, back = args
            ds = sorted({k[0] for k in self.db.atm if k[1] == snap and k[0] < d}, reverse=True)
            ds = ds[:back]
            return min(ds) if ds else None
        raise AssertionError("unexpected fetchval: " + flat[:120])

    async def fetch(self, sql, *args):
        flat = " ".join(sql.split())
        db = self.db
        if flat.startswith("SELECT DISTINCT dte, put_delta"):        # _axes
            return [Rec(dte=t, put_delta=p) for t in DTES for p in DELTAS]
        if flat.startswith("WITH spine AS"):                          # z history
            ticker, snap, d, w = args
            # The fake honours the ARGS; these hold the SQL to the same shape,
            # so a widened bound cannot pass here and fail only on live data.
            assert re.search(r"trade_date < \$3 ORDER BY trade_date DESC LIMIT \$4\s*\)", flat), \
                "spine is not strict / bounded at the z window"
            # ...and is drawn from equity_metrics, the pipeline's row sequence
            # (a surface-derived spine would skip exactly the missing days).
            assert flat.startswith("WITH spine AS ( SELECT trade_date FROM equity_metrics "
                                   "WHERE ticker = $1 AND snapshot = $2"), "spine is not equity_metrics' rows"
            assert "LEFT JOIN equity_surface s" in flat, "the surface must be LEFT JOINed onto the spine"
            spine = sorted((x for x, s in db.metrics if s == snap and x < d), reverse=True)[:w]
            with_atm = "a.atm_iv" in flat
            out = []
            for x in sorted(spine):
                ns = db.nodes(x, snap)
                if not ns:
                    out.append(Rec(trade_date=x, dte=None, put_delta=None, iv=None,
                                   **({"atm_iv": None} if with_atm else {})))
                for t, p in ns:
                    r = Rec(trade_date=x, dte=t, put_delta=p, iv=db.surface[(x, snap, t, p)][0])
                    if with_atm:
                        r["atm_iv"] = db.atm.get((x, snap, t))
                    out.append(r)
            return out
        if "FROM equity_surface s LEFT JOIN equity_atm a" in flat:    # today
            ticker, d, snap = args
            return [Rec(dte=t, put_delta=p, iv=db.surface[(d, snap, t, p)][0], strike=100.0,
                        extrapolated=db.surface[(d, snap, t, p)][1], dte_actual=float(t),
                        atm_iv=db.atm.get((d, snap, t)), spot=100.0)
                    for t, p in db.nodes(d, snap)]
        if flat.startswith("SELECT s.dte, s.put_delta, s.iv FROM equity_surface s"):   # chg prior
            ticker, ref, snap = args
            return [Rec(dte=t, put_delta=p, iv=db.surface[(ref, snap, t, p)][0])
                    for t, p in db.nodes(ref, snap)]
        raise AssertionError("unexpected fetch: " + flat[:160])


class Acq:
    def __init__(self, db): self.db = db
    async def __aenter__(self): return Conn(self.db)
    async def __aexit__(self, *a): return False


class Pool:
    def __init__(self, db): self.db = db
    def acquire(self): return Acq(self.db)


def grid(db, view, z_window=63, window="1y", ex=True, date=None, snap=SNAP):
    eivs._axes_cache.clear()
    return asyncio.run(eivs.surface_grid(
        ticker="TST", view=view, date=date, snapshot=snap, window=window,
        exclude_extrapolated=ex, z_window=z_window, pool=Pool(db)))


def cell(j, t, p):
    return next(c for c in j["cells"] if c["dte"] == t and c["put_delta"] == p)


# ── fixture ──────────────────────────────────────────────────────────────────

def build(n_days=320, seed=7, holes=(), atm_holes=(), today_atm=True):
    """n_days of 1545 history and a today with 1545 and an intraday bucket.

    `holes`: day indexes with an equity_metrics row but NO surface (pruned /
    missing). `atm_holes`: day indexes with a surface but no ATM row.
    """
    rnd = random.Random(seed)
    db = DB()
    day0 = dt.date(2025, 1, 2)
    days = [day0 + dt.timedelta(days=i) for i in range(n_days + 1)]
    today = days[-1]
    for i, d in enumerate(days):
        snaps = [SNAP] + (["1200"] if d == today else [])
        for snap in snaps:
            db.metrics.add((d, snap))
            if i in holes and d != today:
                continue
            for t in DTES:
                atm = 0.25 + 0.10 * rnd.random()               # varies day by day
                if (i not in atm_holes) and (today_atm or d != today):
                    db.atm[(d, snap, t)] = atm
                for p in DELTAS:
                    iv = atm + (50 - p) * 0.002 + 0.02 * rnd.random()
                    db.surface[(d, snap, t, p)] = (iv, rnd.random() < 0.15)
    # Today's ATM proxy (the 50-delta node) fabricated at 30d with the 30d/25
    # node itself NOT fabricated, so the proxy is the only reason that skew
    # cell is flagged -- the case the flag propagation exists for.
    for snap in (SNAP, "1200"):
        iv, _ = db.surface[(today, snap, 30, 50)]
        db.surface[(today, snap, 30, 50)] = (iv, True)
        iv, _ = db.surface[(today, snap, 30, 25)]
        db.surface[(today, snap, 30, 25)] = (iv, False)
    return db, days


def history_values(db, days_before, kind, t, p):
    out = []
    for d in days_before:
        iv = db.surface.get((d, SNAP, t, p), (None,))[0]
        atm = db.atm.get((d, SNAP, t))
        out.append(eivs.grid_measure(kind, iv, atm))
    return out


def ref_z(today, window_vals, w):
    vals = [v for v in window_vals if v is not None]
    if today is None or len(vals) < max(Z_MIN_OBS[w], BASELINE_MIN_N):
        return None
    sd = statistics.stdev(vals)
    if sd <= 1e-12:
        return None
    return (today - statistics.mean(vals)) / sd


# ── the cases ────────────────────────────────────────────────────────────────

# ── the VPS parity script, end to end, against a fake database ─────────────

def parity_end_to_end(pf):
    """Run check_grid_z_parity.run_live over an in-memory database whose
    equity_metrics / equity_metrics_z are written the PIPELINE's way, with
    planted data defects, and check each lands in its category -- then plant
    a bug in the grid's estimator and check it is a CALC_ERROR, not excused.
    """
    import importlib.util
    import types
    spec = importlib.util.spec_from_file_location("gzp", ROOT / "scripts" / "check_grid_z_parity.py")
    gzp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gzp)
    from app.metrics_config import TENORS, Z_WINDOWS

    # history: 5 metrics days with no surface at all (start of dataset), then
    # a full surface; built, stored, THEN one mid-window day's surface deleted.
    db, days = build(n_days=320, seed=21, holes=set(range(5)))
    nodes = {"10p": 10, "25p": 25, "25c": 75, "10c": 90}
    pats = {"iv": ("iv", "iv_{t}d_{x}"), "raw": ("raw", "skew_raw_{t}d_{x}_atm"),
            "rel": ("rel", "skew_rel_{t}d_{x}_atm")}
    stored = {}
    for (d, snap) in db.metrics:
        row = {}
        for t in TENORS:
            for x, pd_ in nodes.items():
                node = db.surface.get((d, snap, t, pd_))
                atm = db.atm.get((d, snap, t))
                for kind, pat in pats.values():
                    row[pat.format(t=t, x=x)] = gzp.pipe_measure(kind, node[0] if node else None, atm)
                row[f"extrap_{x}_{t}d"] = node[1] if node else None
            proxy = db.surface.get((d, snap, t, 50))
            row[f"extrap_atm_{t}d"] = proxy[1] if proxy else None
        stored[(d, snap)] = row
    by_day = sorted(d for d, s_ in db.metrics if s_ == SNAP)
    for (d, snap), row in stored.items():
        prior = [x for x in by_day if x < d]
        for col in [c for c in list(row) if not c.startswith("extrap_")]:
            for w in Z_WINDOWS:
                st = gzp.pipe_window_stats([stored[(x, SNAP)][col] for x in prior[-w:]], w)
                v = row[col]
                row[f"{col}_z_{w}"] = None if (st is None or v is None) else (v - st[0]) / st[1]
    today = days[-1]
    # planted: a stale stored z, on a sampled day (days[70]) whose window the
    # deleted history day below does not reach
    stored[(days[70], SNAP)]["iv_30d_25p_z_63"] += 0.5
    gone = days[-10]                                          # planted: pruned history day
    for k in [k for k in db.surface if k[0] == gone and k[1] == SNAP]:
        del db.surface[k]

    class ROErr(Exception):
        pass

    class PConn(Conn):
        async def execute(self, sql, *a):
            raise ROErr("read-only")

        async def fetchval(self, sql, *args):
            if sql == "SHOW default_transaction_read_only":
                return "on"
            if sql == gzp.SQL_LATEST:
                return max(d for d, s_ in self.db.metrics if s_ == args[0])
            if sql == gzp.SQL_FIRST_SURF:
                return min(k[0] for k in self.db.atm if k[1] == args[1])
            return await super().fetchval(sql, *args)

        async def fetchrow(self, sql, *args):
            if sql == gzp.sql_stored_row():
                return stored.get((args[1], args[2]))
            raise AssertionError("unexpected fetchrow: " + sql[:100])

        async def fetch(self, sql, *args):
            if sql == gzp.SQL_TICKERS:
                return [Rec(ticker="TST")]
            if sql == gzp.SQL_DATES:
                return [Rec(trade_date=d) for d in sorted(d for d, s_ in self.db.metrics if s_ == args[1])]
            if sql == gzp.SQL_SNAPS:
                return [Rec(snapshot=s_) for s_ in sorted(s_ for d, s_ in self.db.metrics if d == args[1])]
            if sql == gzp.SQL_COV_SURF:
                c = Counter(k[0] for k in self.db.surface if k[1] == args[1] and k[0] >= args[2])
                return [Rec(trade_date=d, n=n) for d, n in c.items()]
            if sql == gzp.SQL_COV_ATM:
                c = Counter(k[0] for k in self.db.atm if k[1] == args[1] and k[0] >= args[2])
                return [Rec(trade_date=d, n=n) for d, n in c.items()]
            if sql == gzp.SQL_RETENTION:
                out = {}
                for d, s_, t in self.db.atm:
                    out.setdefault(s_, set()).add(d)
                return [Rec(snapshot=s_, days=len(v), first=min(v), last=max(v)) for s_, v in sorted(out.items())]
            m = re.fullmatch(re.escape(gzp.SQL_STORED_HIST).replace(re.escape("{col}"), '"(\\w+)"'), sql)
            if m:
                col = m.group(1)
                tk, snap, d, w = args
                ds = sorted((x for x, s_ in self.db.metrics if s_ == snap and x < d), reverse=True)[:w]
                return [Rec(trade_date=x, v=stored[(x, snap)][col]) for x in ds]
            if sql == gzp.SQL_SURF_HIST:
                tk, snap, t, pd_, dates = args
                return [Rec(trade_date=d, iv=self.db.surface[(d, snap, t, pd_)][0],
                            atm_iv=self.db.atm.get((d, snap, t)))
                        for d in dates if (d, snap, t, pd_) in self.db.surface]
            return await super().fetch(sql, *args)

    class PAcq:
        async def __aenter__(self): return PConn(db)
        async def __aexit__(self, *a): return False

    class PPool:
        def acquire(self): return PAcq()
        async def close(self): pass

    async def create_pool(dsn, **kw):
        check(kw.get("server_settings", {}).get("default_transaction_read_only") == "on",
              "parity: the pool is opened read-only")
        return PPool()

    fake = types.ModuleType("asyncpg")
    fake.create_pool = create_pool
    fake.exceptions = types.SimpleNamespace(ReadOnlySQLTransactionError=ROErr)
    real = sys.modules.get("asyncpg")
    sys.modules["asyncpg"] = fake
    import io
    import contextlib
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = asyncio.run(gzp.run_live("fake", None, 1, 4, 1, 5))
        text = buf.getvalue()
        got = gzp.LAST_RUN["counts"]
        cmp_ = gzp.LAST_RUN["compared"]
        check(rc == 0, f"parity: a correct grid passes (exit {rc}; {got})")
        check(not any(k in gzp.FAILING for k in got),
              f"parity: no calculation failure on a correct grid: {got} "
              f"{[r for r in gzp.LAST_RUN['disc'] if r[0] in gzp.FAILING][:3]}")
        check(got.get("STALE_STORED_Z", 0) >= 1, f"parity: the planted stale stored z is found: {got}")
        check(any(r[0] == "STALE_STORED_Z" and r[6] == "iv_30d_25p" and r[7] == 63
                  for r in gzp.LAST_RUN["disc"]), "parity: ... and named by column and window")
        check(got.get("MISSING_SURFACE_HISTORY", 0) >= 1, f"parity: the pruned history day is found: {got}")
        check(got.get("MISSING_SURFACE_TODAY", 0) >= 1, f"parity: the pruned day, sampled, is missing today: {got}")
        check(cmp_.get("base", 0) > 0 and cmp_.get("z", 0) > 0 and cmp_.get("flag", 0) > 0,
              f"parity: it compared base, z and flags: {cmp_}")
        check(cmp_.get("with extrapolated input", 0) > 0, "parity: extrapolated inputs were among the compared")
        check(cmp_.get("both NULL z", 0) > 0, "parity: thin-history samples (both NULL) were compared")
        check("1 GAP" in text and "5 start of dataset" in text,
              "parity coverage: the deleted day is a GAP, the first five are start of dataset")
        # a planted estimator bug in the GRID must surface as a calculation error
        orig = eivs.grid_window_stats

        def popsd(series, window):
            vals = [v for v in series if v is not None]
            if len(vals) < max(Z_MIN_OBS[window], BASELINE_MIN_N):
                return None
            m = sum(vals) / len(vals)
            return (m, (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5)
        eivs.grid_window_stats = popsd
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                rc2 = asyncio.run(gzp.run_live("fake", None, 1, 4, 1, 5))
        finally:
            eivs.grid_window_stats = orig
        got2 = gzp.LAST_RUN["counts"]
        check(rc2 == 1 and got2.get("CALC_ERROR", 0) > 0,
              f"parity: a wrong grid estimator is a CALC_ERROR, not excused as data: {got2}")
    finally:
        if real is not None:
            sys.modules["asyncpg"] = real
        else:
            sys.modules.pop("asyncpg", None)


def main() -> int:
    sys.stdout.reconfigure(errors="backslashreplace")
    pf = pipeline_funcs()

    db, days = build(holes={300, 305, 310}, atm_holes={302})
    today, spine_all = days[-1], days[:-1]

    # 1. base values, today, at 1545 and at an intraday bucket
    for snap in (SNAP, "1200"):
        jr, jl, ji = grid(db, "iv_minus_atm", snap=snap), grid(db, "iv_rel_atm", snap=snap), grid(db, "iv", snap=snap)
        for t in DTES:
            atm = db.atm[(today, snap, t)]
            for p in DELTAS:
                iv = db.surface[(today, snap, t, p)][0]
                check(cell(ji, t, p)["v"] == iv, f"iv value {snap} {t}d/{p}")
                check(cell(jr, t, p)["v"] == iv - atm, f"raw = iv − atm {snap} {t}d/{p}")
                check(cell(jl, t, p)["v"] == iv / atm - 1.0, f"rel = iv/atm − 1 {snap} {t}d/{p}")
                if pf:
                    # the pipeline's own _skew_spread on the same two IVs
                    lbl = {10: "10p", 25: "25p", 75: "25c", 90: "10c"}.get(p)
                    if lbl and t in (7, 14, 30):
                        row = pf["_skew_spread"]({(t, lbl): iv, (t, "atm"): atm})
                        check(row[f"skew_raw_{t}d_{lbl}_atm"] == cell(jr, t, p)["v"],
                              f"raw bit-identical to the pipeline {t}d {lbl}")
                        check(row[f"skew_rel_{t}d_{lbl}_atm"] == cell(jl, t, p)["v"],
                              f"rel bit-identical to the pipeline {t}d {lbl}")

    # 2. relative skew's denominator rule
    check(eivs.grid_measure("rel", 0.3, 1e-13) is None, "rel NULL below MIN_IV_DENOMINATOR")
    check(eivs.grid_measure("rel", 0.3, MIN_IV_DENOMINATOR) is not None, "rel defined AT the minimum")
    check(eivs.grid_measure("raw", 0.3, None) is None and eivs.grid_measure("iv", None, 0.2) is None,
          "a missing input is NULL")
    check(eivs.grid_measure("iv", float("nan"), None) is None, "NaN is not a value")
    if pf:
        for atm in (1e-13, MIN_IV_DENOMINATOR, 0.2):
            row = pf["_skew_spread"]({(30, "25p"): 0.3, (30, "atm"): atm})
            check(row["skew_rel_30d_25p_atm"] == eivs.grid_measure("rel", 0.3, atm),
                  f"rel denominator rule equals the pipeline at atm={atm}")

    # 3. z: every view, both windows, against the pipeline and a textbook ref
    for view, kind in (("z_iv", "iv"), ("z_iv_minus_atm", "raw"), ("z_iv_rel_atm", "rel")):
        for w in (63, 252):
            for snap in (SNAP, "1200"):
                j = grid(db, view, z_window=w, snap=snap)
                spine = spine_all[-w:]
                check(j["basis"]["spine_rows"] == len(spine), f"{view} w={w} spine is the last {w} rows")
                check(j["basis"]["spine_to"] == str(spine[-1]) and spine[-1] < today,
                      f"{view} w={w} the scored date is not in its own window")
                for t in DTES:
                    for p in DELTAS:
                        c = cell(j, t, p)
                        iv = db.surface[(today, snap, t, p)][0]
                        tv = eivs.grid_measure(kind, iv, db.atm.get((today, snap, t)))
                        hv = history_values(db, spine, kind, t, p)
                        want = ref_z(tv, hv, w)
                        check(close(c["v"], want, 1e-9), f"{view} w={w} {snap} {t}d/{p} vs textbook")
                        check(c["n"] == sum(v is not None for v in hv), f"{view} w={w} {t}d/{p} n valid")
                        if pf:
                            st = pf["window_stats"](hv, w)
                            pz = None if (st is None or tv is None) else (tv - st[0]) / st[1]
                            check(close(c["v"], pz, 0.0), f"{view} w={w} {snap} {t}d/{p} equals the pipeline exactly")

    # 4. history normalised by its OWN ATM: a today's-ATM variant must differ
    j = grid(db, "z_iv_rel_atm")
    c = cell(j, 30, 10)
    spine = spine_all[-63:]
    atm_today = db.atm[(today, SNAP, 30)]
    wrong = [None if db.surface.get((d, SNAP, 30, 10)) is None else
             db.surface[(d, SNAP, 30, 10)][0] / atm_today - 1 for d in spine]
    tv = db.surface[(today, SNAP, 30, 10)][0] / atm_today - 1
    check(not close(c["v"], ref_z(tv, wrong, 63), 1e-6), "rel z is NOT normalised by today's ATM")
    # the day with no ATM row is a NULL in the rel / raw windows, not in iv's
    jr = grid(db, "z_iv_minus_atm")
    ji = grid(db, "z_iv")
    check(cell(jr, 30, 10)["n"] == cell(ji, 30, 10)["n"] - 1,
          "a history day without an ATM row is NULL for skew, still valid for iv")

    # 5. NULL days COUNT toward the window (holes at 300/305/310 are inside it)
    reach_back = [v for v in history_values(db, spine_all, "iv", 30, 25) if v is not None][-63:]
    tv = db.surface[(today, SNAP, 30, 25)][0]
    check(not close(cell(ji, 30, 25)["v"], ref_z(tv, reach_back, 63), 1e-9),
          "the window does not reach further back past missing days")
    check(cell(ji, 30, 25)["n"] == 63 - 3, "three missing surface days leave 60 of 63 valid")

    # 6. thresholds at the boundary: 21 valid of 63, 63 valid of 252
    for w, need in ((63, 21), (252, 63)):
        for have, scored in ((need - 1, False), (need, True)):
            dbt, dts = build(n_days=have, seed=11)
            jt = grid(dbt, "z_iv", z_window=w)
            ct = cell(jt, 14, 25)
            check((ct["v"] is not None) == scored, f"w={w}: {have} valid -> {'scored' if scored else 'NULL'}")
            if not scored:
                check(jt["n_thin_baseline"] > 0, f"w={w}: a thin window is counted")
    # ...and NULLs inside the window count against the minimum, not around it
    dbt, dts = build(n_days=63, seed=12, holes=set(range(0, 43)))     # 20 valid of 63
    check(cell(grid(dbt, "z_iv", z_window=63), 14, 25)["v"] is None, "20 valid of 63 rows is NULL")

    # 7. a flat history: stdev at or below 1e-12 is NULL, and counted apart
    dbf, dfs = build(n_days=80, seed=13)
    for d in dfs[:-1]:
        for t in DTES:
            for p in DELTAS:
                dbf.surface[(d, SNAP, t, p)] = (0.3, False)
    jf = grid(dbf, "z_iv")
    check(cell(jf, 30, 25)["v"] is None and jf["n_flat_baseline"] > 0, "flat history -> NULL, counted flat")
    if pf:
        check(pf["window_stats"]([0.3] * 63, 63) is None
              and eivs.grid_window_stats([0.3] * 63, 63) is None, "flat: pipeline agrees")

    # 8. Z window independent of the History window; z_window changes it
    a = grid(db, "z_iv_minus_atm", window="3m")
    b = grid(db, "z_iv_minus_atm", window="all")
    check([c["v"] for c in a["cells"]] == [c["v"] for c in b["cells"]], "History window does not move z")
    c252 = grid(db, "z_iv_minus_atm", z_window=252)
    check([c["v"] for c in a["cells"]] != [c["v"] for c in c252["cells"]], "Z window does move z")

    # 9. extrapolation: history included, toggle does not touch z; flags
    on, off = grid(db, "z_iv_rel_atm", ex=True), grid(db, "z_iv_rel_atm", ex=False)
    check([c["v"] for c in on["cells"]] == [c["v"] for c in off["cells"]], "the extrap toggle does not move z")
    check(on["basis"]["extrapolated_history"] == "included", "basis says extrapolated history is included")
    n_ex_hist = sum(1 for k, v in db.surface.items() if v[1] and k[0] in spine_all[-63:])
    check(n_ex_hist > 0, "the fixture HAS extrapolated history (so the above is not vacuous)")
    for view, skewish in (("iv", False), ("z_iv", False), ("chg_1d", False),
                          ("iv_minus_atm", True), ("iv_rel_atm", True), ("z_iv_minus_atm", True)):
        jv = grid(db, view)
        for t in DTES:
            proxy = db.surface[(today, SNAP, t, 50)][1]
            for p in DELTAS:
                node = db.surface[(today, SNAP, t, p)][1]
                c = cell(jv, t, p)
                want = node or (skewish and proxy)
                check(c["extrap"] == want, f"{view} {t}d/{p}: flag node={node} atm={proxy} -> {want}")
                check(c["extrap_node"] == node and c["extrap_atm"] == proxy, f"{view} {t}d/{p}: both flags reported")

    check(cell(grid(db, "iv_rel_atm"), 30, 25)["extrap"] is True
          and cell(grid(db, "iv"), 30, 25)["extrap"] is False,
          "the ATM proxy alone flags a skew cell, and never an iv cell")

    # 10. today without ATM: iv still drawn (LEFT JOIN), skew NULL
    dbn, _ = build(n_days=70, seed=14, today_atm=False)
    check(cell(grid(dbn, "iv"), 30, 25)["v"] is not None, "no ATM today: the iv cell is still drawn")
    check(cell(grid(dbn, "iv_minus_atm"), 30, 25)["v"] is None, "no ATM today: raw skew is NULL")
    check(cell(grid(dbn, "z_iv"), 30, 25)["v"] is not None, "no ATM today: the iv z is still scored")

    # 11. 1d / 5d unchanged: today's IV minus the reference close's
    for view, back in (("chg_1d", 1), ("chg_5d", 5)):
        jc = grid(db, view)
        ref = sorted(d for d in spine_all if (d, SNAP, 30) in db.atm)[-back]
        check(jc["reference_date"] == str(ref), f"{view} reference date")
        for p in DELTAS:
            iv, pr = db.surface[(today, SNAP, 30, p)][0], db.surface.get((ref, SNAP, 30, p), (None,))[0]
            check(cell(jc, 30, p)["v"] == (None if pr is None else iv - pr), f"{view} 30d/{p}")

    # 12. a bad z window is refused
    try:
        grid(db, "z_iv", z_window=99)
        check(False, "z_window=99 refused")
    except HTTPException as e:
        check(e.status_code == 400, "z_window=99 refused with 400")

    parity_end_to_end(pf)

    print(f"grid z checks: {N[0]}, failed: {len(FAILS)}")
    if pf is None:
        print(f"SKIPPED: pipeline parity part -- no Open_Interest checkout at {OI_ROOT} "
              f"(the textbook reference still ran)")
        return 1 if FAILS else EXIT_SKIPPED
    print("pipeline functions: window_stats, _skew_spread, _f lifted from", OI_ROOT)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
