"""Gate: cross-section presets inside structures -- the server half.

The REAL /structures handlers (list, save, delete) over an in-memory
equity_structure_presets table, plus the validator:

  shape      labels trimmed, non-blank, <= 40 characters, unique ignoring
             case; axes need a column; colour optional ('' = none); order kept
  None / []  a request without the field stores NO collection (an older
             client) and the structure reads the seven defaults; an EMPTY
             list is stored and comes back empty
  old rows   a structure saved before collections existed lists with the
             defaults, flagged `scatter_presets_default`
  copies     every listed collection is its own object: editing one cannot
             reach another structure, the defaults, or a built-in
  refusals   a bad collection is a 400 and nothing is written
"""
from __future__ import annotations

import asyncio
import copy
import json
import sys
from pathlib import Path

from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app.routers.equity_iv as eiv  # noqa: E402
import app.routers.equity_structures as st  # noqa: E402
from app.equity_presets import (  # noqa: E402
    DEFAULT_SCATTER_PRESETS, clean_scatter_presets, default_scatter_presets,
)
from app.metrics_config import BASE_COLUMNS, Z_COLUMNS  # noqa: E402

FAILS: list[str] = []
N = [0]


def check(ok, what):
    N[0] += 1
    if not ok:
        FAILS.append(what)
        print("  FAIL", what)


class Conn:
    """equity_structure_presets, in memory, for exactly the handlers' SQL."""
    rows: dict = {}
    next_id = [1]

    async def execute(self, sql, *a):
        return "OK"

    async def fetch(self, sql, *a):
        assert "FROM equity_structure_presets" in sql
        return sorted(self.rows.values(), key=lambda r: r["name"].lower())

    async def fetchrow(self, sql, *a):
        assert sql.startswith("INSERT INTO equity_structure_presets")
        name, tenor, payload, note = a
        json.loads(payload)                      # what Postgres would demand
        hit = next((r for r in self.rows.values() if r["name"] == name), None)
        if hit:
            hit.update(tenor=tenor, payload=payload, note=note)
            return dict(hit)
        rid = self.next_id[0]
        self.next_id[0] += 1
        self.rows[rid] = {"id": rid, "name": name, "tenor": tenor, "payload": payload, "note": note}
        return dict(self.rows[rid])

    async def fetchval(self, sql, *a):
        return self.rows.pop(a[0], {}).get("id")


class Acq:
    async def __aenter__(self): return Conn()
    async def __aexit__(self, *a): return False


class Pool:
    def acquire(self): return Acq()


def seed_catalog():
    by = {}
    for c in list(BASE_COLUMNS) + list(Z_COLUMNS):
        by[c.name] = {"column_name": c.name, "family": c.family, "tenor": c.tenor, "wing": c.wing,
                      "form": c.form, "base_column": c.base, "units": c.units,
                      "description": "", "formula": "", "extrap_flags": []}
    eiv._catalog_cache = {"by_col": by, "extrap_cols": set(), "live_metric_cols": set(by)}


def run(coro):
    return asyncio.run(coro)


def listed(pool):
    j = run(st.list_structures(tenor=None, pool=pool))
    return j, {s["name"]: s for s in j["structures"]}


def save(pool, name, presets="__absent__", **kw):
    body = dict(name=name, tenor=21, rails=[], scanner_columns=[], scanner_filters=[],
                scanner_sort=None, scatter_x={"b": "skew_21d_25p_atm", "z": True},
                scatter_y={"b": "log_ret_21d", "z": False}, note=None)
    body.update(kw)
    if presets != "__absent__":
        body["scatter_presets"] = presets
    return run(st.save_structure(body=st.StructureIn(**body), pool=pool))


MINE = [{"label": "raw z × atm", "x": {"b": "skew_raw_30d_25p_atm", "z": True},
         "y": {"b": "iv_30d_atm", "z": False}, "color": "rv_30d"},
        {"label": "rel × term", "x": {"b": "skew_rel_30d_25p_atm", "z": False},
         "y": {"b": "term_ratio_30d_90d", "z": False}, "color": ""}]


def main() -> int:
    seed_catalog()
    pool = Pool()

    # ── the validator ───────────────────────────────────────────────────
    check(clean_scatter_presets(None) is None, "None stays None (not sent)")
    check(clean_scatter_presets([]) == [], "an empty list stays empty")
    got = clean_scatter_presets([dict(MINE[0], label="  padded  "), MINE[1]])
    check([p["label"] for p in got] == ["padded", "rel × term"], "labels trimmed, order kept")
    check(got[0]["color"] == "rv_30d" and got[1]["color"] == "", "colour kept, '' = none")
    check("color" not in clean_scatter_presets(DEFAULT_SCATTER_PRESETS)[0], "no colour key stays absent")
    for bad, why in (([dict(MINE[0], label="  ")], "blank name"),
                     ([MINE[0], dict(MINE[1], label="RAW Z × ATM")], "duplicate name, any case"),
                     ([dict(MINE[0], label="x" * 41)], "name too long"),
                     ([dict(MINE[0], x={"z": True})], "axis with no column"),
                     ([dict(MINE[0], x={"b": "bad; drop table", "z": True})], "column of the wrong shape"),
                     ("not a list", "not a list")):
        try:
            clean_scatter_presets(bad)
            check(False, f"refused: {why}")
        except ValueError:
            check(True, f"refused: {why}")

    # ── listing: built-ins and old rows read the defaults ──────────────
    j, by = listed(pool)
    check(j["default_scatter_presets"] == DEFAULT_SCATTER_PRESETS, "the defaults are sent with the list")
    pr = by["Put Ratio"]
    check(pr["scatter_presets"] == DEFAULT_SCATTER_PRESETS and pr.get("scatter_presets_default"),
          "a built-in without a collection lists the defaults, flagged")
    Conn.rows[99] = {"id": 99, "name": "Old", "tenor": 30, "note": None,
                     "payload": json.dumps({"rails": [], "scanner_columns": [], "scanner_filters": [],
                                            "scanner_sort": None, "scatter_x": None, "scatter_y": None})}
    j, by = listed(pool)
    check(by["Old"]["scatter_presets"] == DEFAULT_SCATTER_PRESETS and by["Old"].get("scatter_presets_default"),
          "a structure saved before collections existed reads the defaults")
    by["Old"]["scatter_presets"][0]["label"] = "edited"
    check(DEFAULT_SCATTER_PRESETS[0]["label"] == "skew z × 5d return" and default_scatter_presets()[0]["label"] == "skew z × 5d return",
          "editing a listed default does not reach the defaults")

    # ── saving ──────────────────────────────────────────────────────────
    r = save(pool, "S1", MINE)
    check(r["saved"]["scatter_presets"] == clean_scatter_presets(MINE), "save returns the collection")
    save(pool, "S2", [])
    save(pool, "Legacy client")                         # no field at all
    j, by = listed(pool)
    check(by["S1"]["scatter_presets"] == clean_scatter_presets(MINE) and not by["S1"].get("scatter_presets_default"),
          "S1 lists exactly its collection, in order")
    check(by["S2"]["scatter_presets"] == [] and not by["S2"].get("scatter_presets_default"),
          "an intentionally empty collection stays empty")
    stored = json.loads(next(r for r in Conn.rows.values() if r["name"] == "Legacy client")["payload"])
    check("scatter_presets" not in stored, "a request without the field stores no collection")
    check(by["Legacy client"]["scatter_presets"] == DEFAULT_SCATTER_PRESETS,
          "... and that structure reads the defaults")

    # a copy is saved independently, and re-saving one structure leaves the other
    copy_of = copy.deepcopy(by["S1"]["scatter_presets"])[:1]
    save(pool, "S1 copy", copy_of)
    j, by = listed(pool)
    check(len(by["S1"]["scatter_presets"]) == 2 and len(by["S1 copy"]["scatter_presets"]) == 1,
          "a copy's collection is independent of the original's")
    check(by["S1"]["scatter_presets"] is not by["S1 copy"]["scatter_presets"], "listed collections are separate objects")
    save(pool, "S1", MINE[::-1])
    j, by = listed(pool)
    check([p["label"] for p in by["S1"]["scatter_presets"]] == ["rel × term", "raw z × atm"]
          and len(by["S1 copy"]["scatter_presets"]) == 1, "re-saving S1 (new order) touches only S1")
    check(by["S1"]["scanner_columns"] == [] and by["S1"]["tenor"] == 21, "the rest of the structure is as before")

    # ── refusals write nothing ──────────────────────────────────────────
    before = json.dumps(Conn.rows, sort_keys=True, default=str)
    try:
        save(pool, "S1", [MINE[0], dict(MINE[0])])
        check(False, "a duplicate-name collection is refused")
    except HTTPException as e:
        check(e.status_code == 400 and "Cross-section presets" in e.detail, "a duplicate-name collection is a 400")
    check(json.dumps(Conn.rows, sort_keys=True, default=str) == before, "a refused save writes nothing")

    print(f"scatter preset checks: {N[0]}, failed: {len(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
