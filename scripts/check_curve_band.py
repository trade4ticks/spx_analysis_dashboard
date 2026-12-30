"""Gate: the skew curve and term panels (/curve-band), on a real SQL engine.

/curve-band's historical bands are SQL (percentile_cont over a transformed
expression), so a fake that only matched statement shapes could not tell a
right percentile from a wrong one. This runs the handler's ACTUAL SQL on
DuckDB (a requirement already; Postgres-compatible for everything used here:
$n parameters, percentile_cont WITHIN GROUP, 'NaN'::float8 ordering), over an
in-memory equity_metrics / equity_surface / equity_atm, and holds the result
to a Python reference. The one rewrite the shim makes is `= ANY($n::int[])`
(the IV term query), which DuckDB spells `IN (SELECT unnest($n))`.

It checks, per measure (iv / raw / rel) and panel (skew curve by delta, term
by tenor at a wing):

  values     today's raw and relative skew are the GRID's numbers -- the same
             handler data run through /surface-grid gives identical cells --
             and the 50-delta column is not forced to zero
  history    each past session transformed by ITS OWN ATM before the
             percentiles (a today's-ATM variant is shown to differ); the
             percentiles equal numpy's linear ones over exactly the rows the
             policy keeps; counts too
  ATM        missing ATM row, ATM of 0 (relative NULL, raw kept), NaN ATM and
             NaN IV -- none reaches a band as a value
  extrap     with the toggle, a skew session is dropped when the node OR the
             ATM's 50-delta proxy was fabricated; an IV session only for its
             node; toggle off keeps all. Today's flags likewise.
  window     the History window bounds the bands
  term       each tenor's skew uses that tenor's ATM; the IV term panel and
             its ATM line are unchanged
  refusals   measures a panel does not have are 400s

And, since the engine is real, the Phase C grid z on the same data is held
to the pipeline estimator (a real-SQL check of the spine query).
"""
from __future__ import annotations

import asyncio
import datetime as dt
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app.routers.equity_iv_surface as eivs  # noqa: E402
from app.metrics_config import BASELINE_MIN_N, MIN_IV_DENOMINATOR, Z_MIN_OBS  # noqa: E402

FAILS: list[str] = []
N = [0]
SNAP = "1545"
DTES = [7, 14, 30, 60]
DELTAS = [10, 25, 50, 75, 90]
TK = "TST"


def check(ok, what):
    N[0] += 1
    if not ok:
        FAILS.append(what)
        print("  FAIL", what)


# ── DuckDB behind an asyncpg-shaped pool ─────────────────────────────────────

class Rec(dict):
    pass


class Conn:
    def __init__(self, con):
        self.con = con

    def _run(self, sql, args):
        sql = re.sub(r"= ANY\((\$\d+)::int\[\]\)", r"IN (SELECT unnest(\1::INTEGER[]))", sql)
        cur = self.con.execute(sql, list(args))
        cols = [c[0] for c in cur.description]
        return [Rec(zip(cols, row)) for row in cur.fetchall()]

    async def fetch(self, sql, *args):
        return self._run(sql, args)

    async def fetchrow(self, sql, *args):
        r = self._run(sql, args)
        return r[0] if r else None

    async def fetchval(self, sql, *args):
        r = self._run(sql, args)
        return next(iter(r[0].values())) if r else None


class Acq:
    def __init__(self, con): self.con = con
    async def __aenter__(self): return Conn(self.con)
    async def __aexit__(self, *a): return False


class Pool:
    def __init__(self, con): self.con = con
    def acquire(self): return Acq(self.con)


# ── fixture ──────────────────────────────────────────────────────────────────

def build(seed=5, n_days=400, plant=True):
    import duckdb
    rnd = random.Random(seed)
    con = duckdb.connect()
    con.execute("CREATE TABLE equity_metrics (ticker VARCHAR, trade_date DATE, snapshot VARCHAR)")
    con.execute("CREATE TABLE equity_surface (ticker VARCHAR, trade_date DATE, snapshot VARCHAR, "
                "dte INTEGER, put_delta INTEGER, iv DOUBLE, strike DOUBLE, extrapolated BOOLEAN, "
                "dte_actual DOUBLE)")
    con.execute("CREATE TABLE equity_atm (ticker VARCHAR, trade_date DATE, snapshot VARCHAR, "
                "dte INTEGER, atm_iv DOUBLE, underlying_price DOUBLE)")
    surf, atm, met = {}, {}, []
    day0 = dt.date(2025, 1, 2)
    days = [day0 + dt.timedelta(days=i) for i in range(n_days)]
    today = days[-1]
    for i, d in enumerate(days):
        for snap in ([SNAP, "1200"] if d == today else [SNAP]):
            met.append((TK, d, snap))
            for t in DTES:
                a = 0.22 + 0.12 * rnd.random()
                atm_missing = rnd.random() < 0.03 and d != today
                if not atm_missing:
                    atm[(d, snap, t)] = a
                for p in DELTAS:
                    iv = a + (50 - p) * 0.002 + 0.015 * rnd.random()
                    surf[(d, snap, t, p)] = (iv, rnd.random() < 0.12)
    # planted invalid inputs in history
    if not plant:
        return _load(con, surf, atm, met, days)
    bad = days[-20]
    atm[(bad, SNAP, 30)] = 0.0                               # relative NULL, raw kept
    atm[(days[-21], SNAP, 30)] = float("nan")                # both NULL
    iv0, ex0 = surf[(days[-22], SNAP, 30, 25)]
    surf[(days[-22], SNAP, 30, 25)] = (float("nan"), ex0)    # node NaN
    # today: proxy fabricated at 30d with the 30d/25 node clean -> skew flagged by ATM alone
    for snap in (SNAP, "1200"):
        iv, _ = surf[(today, snap, 30, 50)]
        surf[(today, snap, 30, 50)] = (iv, True)
        iv, _ = surf[(today, snap, 30, 25)]
        surf[(today, snap, 30, 25)] = (iv, False)
    return _load(con, surf, atm, met, days)


def _load(con, surf, atm, met, days):
    con.executemany("INSERT INTO equity_metrics VALUES (?, ?, ?)", met)
    con.executemany("INSERT INTO equity_surface VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [(TK, d, s, t, p, v[0], 100.0 + p, v[1], float(t))
                     for (d, s, t, p), v in surf.items()])
    con.executemany("INSERT INTO equity_atm VALUES (?, ?, ?, ?, ?, ?)",
                    [(TK, d, s, t, a, 100.0) for (d, s, t), a in atm.items()])
    return con, surf, atm, days


def measure(kind, iv, a):
    """The reference definition, written out (not the handler's)."""
    if iv is None or not math.isfinite(iv):
        return None
    if kind == "iv":
        return iv
    if a is None or not math.isfinite(a):
        return None
    if kind == "raw":
        return iv - a
    return iv / a - 1.0 if a >= MIN_IV_DENOMINATOR else None


def ref_band(surf, atm, days, kind, xs, node_of, tenor_of, start, excl, atm_for_hist=None):
    """{x: (p5, p25, p50, p75, p95, n)} over prior 15:45 sessions."""
    today = days[-1]
    out = {}
    for x in xs:
        t, p = tenor_of(x), node_of(x)
        vals = []
        for d in days[:-1]:
            if start and d < start:
                continue
            node = surf.get((d, SNAP, t, p))
            if node is None:
                continue
            if kind != "iv" and (d, SNAP, t) not in atm:
                continue                                   # the inner ATM join
            if excl:
                if node[1]:
                    continue
                if kind != "iv":
                    px = surf.get((d, SNAP, t, 50))
                    if px is not None and px[1]:
                        continue
            a = atm_for_hist if atm_for_hist is not None else atm.get((d, SNAP, t))
            v = measure(kind, node[0], a)
            if v is not None:
                vals.append(v)
        if vals:
            q = np.percentile(np.array(vals), [5, 25, 50, 75, 95], method="linear")
            out[x] = (*[float(v) for v in q], len(vals))
        else:
            out[x] = (None,) * 5 + (0,)
    return out


def call(pool, **kw):
    eivs._axes_cache.clear()
    base = dict(ticker=TK, dte=30, wing=25, deltas="25,75", date=None, snapshot=None,
                window="1y", exclude_extrapolated=True, measure=None)
    base.update(kw)
    return asyncio.run(eivs.curve_band(pool=pool, **base))


def grid(pool, view, snap=SNAP, z_window=63):
    eivs._axes_cache.clear()
    return asyncio.run(eivs.surface_grid(ticker=TK, view=view, date=None, snapshot=snap,
                                         window="1y", exclude_extrapolated=True,
                                         z_window=z_window, pool=pool))


def band_close(got, want):
    if got is None:
        return want[5] == 0
    keys = ("p5", "p25", "p50", "p75", "p95")
    for k, w in zip(keys, want[:5]):
        g = got[k]
        if (g is None) != (w is None) or (g is not None and abs(g - w) > 1e-12):
            return False
    return got["n"] == want[5]


def nan_iv_bands():
    """The IV bands (skew curve at measure=iv, the IV term panel and its ATM
    line) ignore NaN and infinite observations, and are untouched otherwise.

    1. On a fixture with only valid observations, the guarded bands equal the
       UNGUARDED expression's, value for value and count for count -- the
       guard changes nothing where nothing is invalid.
    2. With NaN / +-Infinity IVs and ATM IVs planted in history, every IV band
       is EXACTLY the band of the same data with those rows deleted: an
       invalid observation counts for nothing (n included), and every valid
       one still counts, at every lookback and exclusion setting.
    3. The unguarded expression over the planted data differs -- so (2) is not
       passing because the plant missed the window.
    """
    con, surf, atm, days = build(seed=9, plant=False)
    pool = Pool(con)
    today = days[-1]

    def iv_bands(window, excl):
        sk = call(pool, kind="skew", measure="iv", window=window, exclude_extrapolated=excl)
        tm = call(pool, kind="term", deltas="10,25,75,90", window=window, exclude_extrapolated=excl)
        return {"skew": sk["band"], "term": tm["band"], "atm": tm["atm_band"]}

    def unguarded(window, excl):
        """The bands as the pre-fix SQL computed them."""
        start = {"1y": today - dt.timedelta(days=365), "3m": today - dt.timedelta(days=91)}.get(window)
        keep = " AND NOT s.extrapolated" if excl else ""
        lo = f" AND s.trade_date >= DATE '{start}'" if start else ""
        loa = f" AND a.trade_date >= DATE '{start}'" if start else ""
        c = Conn(con)
        q = lambda sql: c._run(sql, [TK, SNAP, today])
        sk = q(f"SELECT s.put_delta AS x, {eivs._band_aggs('s.iv', 'b')} FROM equity_surface s "
               f"WHERE s.ticker = $1 AND s.snapshot = $2 AND s.trade_date < $3{keep}{lo} AND s.dte = 30 "
               f"GROUP BY s.put_delta ORDER BY s.put_delta")
        tm = q(f"SELECT s.dte AS x, s.put_delta AS series, {eivs._band_aggs('s.iv', 'b')} "
               f"FROM equity_surface s WHERE s.ticker = $1 AND s.snapshot = $2 AND s.trade_date < $3"
               f"{keep}{lo} AND s.put_delta IN (10, 25, 75, 90) "
               f"GROUP BY s.dte, s.put_delta ORDER BY s.put_delta, s.dte")
        at = q(f"SELECT a.dte AS x, {eivs._band_aggs('a.atm_iv', 'b')} FROM equity_atm a "
               f"WHERE a.ticker = $1 AND a.snapshot = $2 AND a.trade_date < $3{loa} "
               f"GROUP BY a.dte ORDER BY a.dte")
        pk = lambda rows, keyed: [{"x": int(r["x"]), **eivs._band_of(r, "b"),
                                   **({"series": int(r["series"])} if keyed else {})} for r in rows]
        return {"skew": pk(sk, False), "term": pk(tm, True), "atm": pk(at, False)}

    combos = [(w, e) for w in ("1y", "3m", "all") for e in (True, False)]
    clean = {}
    for w, e in combos:
        clean[(w, e)] = iv_bands(w, e)
        check(clean[(w, e)] == unguarded(w, e),
              f"all valid, {w} excl={e}: the guarded IV bands equal the old SQL exactly")
        check(all(b["n"] > 0 for k in clean[(w, e)] for b in clean[(w, e)][k]),
              f"all valid, {w} excl={e}: every IV band has observations")

    # plant NaN / Infinity into history, inside every lookback (and one row
    # outside the 3m window), on unflagged nodes so the exclusion toggle
    # cannot be what removes them
    planted, planted_atm = [], []
    for back, val in ((5, "NaN"), (12, "Infinity"), (40, "NaN"), (200, "-Infinity")):
        d = days[-1 - back]
        for t, p in ((30, 25), (30, 50), (30, 75), (7, 10), (60, 90)):
            con.execute("UPDATE equity_surface SET iv = CAST(? AS DOUBLE), extrapolated = false "
                        "WHERE ticker = ? AND trade_date = ? AND snapshot = ? AND dte = ? AND put_delta = ?",
                        [val, TK, d, SNAP, t, p])
            planted.append((d, t, p))
        for t in (30, 60):
            planted_atm.append((d, t))
            con.execute("UPDATE equity_atm SET atm_iv = CAST(? AS DOUBLE) "
                        "WHERE ticker = ? AND trade_date = ? AND snapshot = ? AND dte = ?",
                        [val, TK, d, SNAP, t])
    # and the planted rows must have been real, valid observations before
    check(len(planted) == 20, "twenty IV observations and eight ATM observations planted")

    got = {c: iv_bands(*c) for c in combos}
    old = {c: unguarded(*c) for c in combos}
    # the same data with the invalid rows removed outright
    for d, t, p in planted:
        con.execute("DELETE FROM equity_surface WHERE ticker = ? AND trade_date = ? AND snapshot = ? "
                    "AND dte = ? AND put_delta = ?", [TK, d, SNAP, t, p])
    for d, t in planted_atm:
        con.execute("DELETE FROM equity_atm WHERE ticker = ? AND trade_date = ? AND snapshot = ? "
                    "AND dte = ?", [TK, d, SNAP, t])
    for w, e in combos:
        want = iv_bands(w, e)
        for k in ("skew", "term", "atm"):
            check(got[(w, e)][k] == want[k],
                  f"NaN/Infinity planted, {w} excl={e}: the {k} IV band equals the band without those rows")
        check(old[(w, e)] != want, f"NaN/Infinity planted, {w} excl={e}: the old SQL would have differed")
        check(got[(w, e)] != clean[(w, e)],
              f"NaN/Infinity planted, {w} excl={e}: the plant replaced real observations")
    # the counts in particular: a NaN used to be counted
    b_old = next(b for b in old[("all", True)]["skew"] if b["x"] == 25)
    b_new = next(b for b in got[("all", True)]["skew"] if b["x"] == 25)
    check(b_old["n"] == b_new["n"] + 4, f"the old SQL counted the four planted 30d/25 values "
                                        f"({b_old['n']} vs {b_new['n']})")
    b_clean = next(b for b in clean[("all", True)]["skew"] if b["x"] == 25)
    check(b_new["n"] <= b_clean["n"] and b_new["n"] >= b_clean["n"] - 4,
          "the guard removes only the planted observations, no valid one")
    # the percentile levels and their keys are untouched
    check(set(b_new) == {"x", "p5", "p25", "p50", "p75", "p95", "n"}, "band keys unchanged")
    check([q for q, _ in eivs.BAND_QUANTILES] == [0.05, 0.25, 0.50, 0.75, 0.95], "percentile levels unchanged")


def main() -> int:
    sys.stdout.reconfigure(errors="backslashreplace")
    try:
        import duckdb  # noqa: F401
    except ImportError:
        print("FAIL: duckdb is in requirements.txt but not installed")
        return 1
    con, surf, atm, days = build()
    pool = Pool(con)
    today = days[-1]
    start_1y = today - dt.timedelta(days=365)
    start_3m = today - dt.timedelta(days=91)

    # ── the skew curve, by delta at a tenor ──────────────────────────────
    for meas in ("iv", "raw", "rel"):
        for excl in (True, False):
            for win, start in (("1y", start_1y), ("3m", start_3m), ("all", None)):
                j = call(pool, kind="skew", measure=meas, exclude_extrapolated=excl, window=win)
                check(j["measure"] == meas and j["axis"]["dte"] == 30, f"skew {meas}: echo")
                ref = ref_band(surf, atm, days, meas, DELTAS, lambda x: x, lambda x: 30, start, excl)
                for b in j["band"]:
                    check(band_close(b, ref[b["x"]]), f"skew {meas} excl={excl} {win} Δ{b['x']}: "
                                                      f"band {b} vs {ref[b['x']]}")
                check(len(j["band"]) == len(DELTAS), f"skew {meas} {win}: a band at every delta")
    # the default is still the IV smile, and its SQL is the old one
    jd = call(pool, kind="skew")
    check(jd["measure"] == "iv", "skew: default measure is iv")
    ji = call(pool, kind="skew", measure="iv")
    check(jd["band"] == ji["band"] and jd["today"] == ji["today"], "skew: default == measure=iv")

    # ── today's values ARE the grid's ────────────────────────────────────
    for snap in (SNAP, "1200"):
        for meas, view in (("iv", "iv"), ("raw", "iv_minus_atm"), ("rel", "iv_rel_atm")):
            jc = call(pool, kind="skew", measure=meas, snapshot=snap)
            g = grid(pool, view, snap=snap)
            gc = {c["put_delta"]: c for c in g["cells"] if c["dte"] == 30}
            for t in jc["today"]:
                check(t["v"] == gc[t["x"]]["v"], f"skew {meas} {snap} Δ{t['x']}: curve {t['v']} == grid {gc[t['x']]['v']}")
                if meas != "iv":
                    check(t["extrap"] == gc[t["x"]]["extrap"], f"skew {meas} {snap} Δ{t['x']}: flag == grid flag")
            # and the reference definition, with today's own ATM
            a = atm[(today, snap, 30)]
            for t in jc["today"]:
                check(t["v"] == measure(meas, surf[(today, snap, 30, t["x"])][0], a),
                      f"skew {meas} {snap} Δ{t['x']}: value")
    jr = call(pool, kind="skew", measure="raw")
    at50 = next(t for t in jr["today"] if t["x"] == 50)
    check(at50["v"] is not None and at50["v"] != 0.0, "the 50-delta column is not forced to zero")

    # ── flags: skew by node OR proxy; iv by node ─────────────────────────
    for meas in ("raw", "rel", "iv"):
        jc = call(pool, kind="skew", measure=meas)
        proxy = surf[(today, SNAP, 30, 50)][1]
        for t in jc["today"]:
            node = surf[(today, SNAP, 30, t["x"])][1]
            want = node or (meas != "iv" and proxy)
            check(bool(t["extrap"]) == want, f"skew {meas} Δ{t['x']}: today flag {t['extrap']} want {want}")
    c25 = next(t for t in call(pool, kind="skew", measure="rel")["today"] if t["x"] == 25)
    check(c25["extrap"] and not c25["extrap_node"] and c25["extrap_atm"],
          "the ATM proxy alone flags a skew point, and says so")

    # ── own-ATM normalisation: today's ATM would give a different band ───
    j = call(pool, kind="skew", measure="rel")
    wrong = ref_band(surf, atm, days, "rel", [10], lambda x: x, lambda x: 30, start_1y, True,
                     atm_for_hist=atm[(today, SNAP, 30)])
    b10 = next(b for b in j["band"] if b["x"] == 10)
    check(not band_close(b10, wrong[10]), "relative band is NOT normalised by today's ATM")

    # ── invalid ATM / IV never reaches a band as a value ─────────────────
    for meas in ("raw", "rel"):
        for b in call(pool, kind="skew", measure=meas, exclude_extrapolated=False, window="all")["band"]:
            check(all(v is None or math.isfinite(v) for k, v in b.items() if k != "x"),
                  f"skew {meas} Δ{b['x']}: no NaN in the band")
    # ATM of 0 on one day: raw keeps it, relative drops it; a NaN ATM and a
    # NaN IV drop from both (exclusion off, so only validity decides)
    bad = days[-20]
    nr = next(b["n"] for b in call(pool, kind="skew", measure="raw", exclude_extrapolated=False)["band"] if b["x"] == 10)
    nl = next(b["n"] for b in call(pool, kind="skew", measure="rel", exclude_extrapolated=False)["band"] if b["x"] == 10)
    check(nr == nl + 1, f"an ATM of 0 drops from relative only; NaN ATM / NaN IV from both ({nr} vs {nl})")

    # ── the term panel: skew by tenor at a wing, per-tenor ATM ───────────
    for meas in ("raw", "rel"):
        for wing in (10, 25, 75, 90):
            for excl in (True, False):
                j = call(pool, kind="skew_term", measure=meas, wing=wing, exclude_extrapolated=excl)
                check(j["measure"] == meas and j["axis"]["wing"] == wing, f"skew_term {meas} {wing}: echo")
                ref = ref_band(surf, atm, days, meas, DTES, lambda x: wing, lambda x: x, start_1y, excl)
                for b in j["band"]:
                    check(band_close(b, ref[b["x"]]), f"skew_term {meas} wing={wing} excl={excl} {b['x']}d")
                for t in j["today"]:
                    check(t["v"] == measure(meas, surf[(today, SNAP, t["x"], wing)][0],
                                            atm.get((today, SNAP, t["x"]))),
                          f"skew_term {meas} wing={wing} {t['x']}d: today uses that tenor's ATM")
    check(call(pool, kind="skew_term")["measure"] == "raw", "skew_term: default measure stays raw")
    # the term-skew today equals the grid's column at that wing
    g = grid(pool, "iv_rel_atm")
    jt = call(pool, kind="skew_term", measure="rel", wing=75)
    gc = {c["dte"]: c["v"] for c in g["cells"] if c["put_delta"] == 75}
    check(all(t["v"] == gc[t["x"]] for t in jt["today"]), "skew_term rel today == grid column 75")

    # ── the IV term panel is unchanged ───────────────────────────────────
    jt = call(pool, kind="term", deltas="25,75")
    check(jt["measure"] == "iv", "term: measure iv")
    for b in jt["band"]:
        ref = ref_band(surf, atm, days, "iv", [b["x"]], lambda x: b["series"], lambda x: x, start_1y, True)
        check(band_close(b, ref[b["x"]]), f"term iv Δ{b['series']} {b['x']}d unchanged")
    check(len(jt["atm_band"]) == len(DTES) and len(jt["atm_today"]) == len(DTES), "term: the ATM line is still drawn")

    # ── refusals ──────────────────────────────────────────────────────────
    for kind, meas in (("term", "raw"), ("skew_term", "iv"), ("skew", "z")):
        try:
            call(pool, kind=kind, measure=meas)
            check(False, f"{kind} measure={meas} refused")
        except HTTPException as e:
            check(e.status_code == 400, f"{kind} measure={meas} refused with 400")

    # ── Phase C on a real engine: the grid's spine SQL and its z ─────────
    for view, kind in (("z_iv", "iv"), ("z_iv_minus_atm", "raw"), ("z_iv_rel_atm", "rel")):
        for w in (63, 252):
            g = grid(pool, view, z_window=w)
            spine = days[:-1][-w:]
            check(g["basis"]["spine_rows"] == len(spine), f"grid {view} w={w}: spine on DuckDB")
            for c in g["cells"]:
                if c["dte"] != 30:
                    continue
                hv = [measure(kind, surf[(d, SNAP, 30, c["put_delta"])][0], atm.get((d, SNAP, 30)))
                      for d in spine]
                vals = [v for v in hv if v is not None]
                tv = measure(kind, surf[(today, SNAP, 30, c["put_delta"])][0], atm.get((today, SNAP, 30)))
                if tv is None or len(vals) < max(Z_MIN_OBS[w], BASELINE_MIN_N):
                    want = None
                else:
                    m = sum(vals) / len(vals)
                    sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
                    want = None if sd <= 1e-12 else (tv - m) / sd
                ok = (c["v"] is None and want is None) or (
                    c["v"] is not None and want is not None and abs(c["v"] - want) <= 1e-12)
                check(ok, f"grid {view} w={w} Δ{c['put_delta']}: {c['v']} vs {want}")

    nan_iv_bands()

    print(f"curve band checks: {N[0]}, failed: {len(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
