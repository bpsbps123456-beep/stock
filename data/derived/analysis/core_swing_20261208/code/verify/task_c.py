"""(c) baseline 7-stock rule and K-slot-R N4 (top 4 of the selected 7 by residual rank, 1/7 each, rest cash)
re-implemented with a share-count ledger on desk.strategies.load_book data (only momentum_ranking / select /
project_caps are called). Compared with A1 equity CSVs.

Price source: desk.marketdata.history is patched IN THIS PROCESS to read a CSV folder read-only (never download):
  'live'  = data/derived/desk/prices_*.csv (the desk cache as it is now)
  'a1'    = cache/core_topn/desk_prices (A1's frozen snapshot), to separate data from logic differences."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vlib as V  # noqa: E402

C = V.C
from desk import config, marketdata  # noqa: E402
from desk import strategies as S  # noqa: E402

SOURCES = {"live": os.path.join(C.ROOT, "data", "derived", "desk"),
           "a1": os.path.join(C.CACHE, "core_topn", "desk_prices")}
A1 = os.path.join(C.RESULTS, "core_topn")
WINS = ("Y26", "SEL", "CONF", "Q", "JUL", "OCTNOV", "REB")


def reader(folder):
    def history(tickers, force=False):
        out = {}
        for f in marketdata.FIELDS:
            out[f] = pd.read_csv(os.path.join(folder, f"prices_{f.replace(' ', '_').lower()}.csv"),
                                 index_col=0, parse_dates=True)
        return out
    return history


def load(source):
    marketdata.history = reader(SOURCES[source])
    return S.load_book(through=C.END)


def decisions(book):
    """weekly decisions exactly as the rule prescribes (first session, then each new ISO week)."""
    assert config.RULE == {"score": "res", "lookback": 60, "n": 7, "buffer": 5, "stock_cap": 0.25,
                           "sector_cap": 0.60, "semis_cap": 0.50}
    days = [d for d in book.days if d >= config.MODEL_START]
    k0 = book.days.index(days[0])
    out, selected, have = {}, set(), False
    for k in range(k0, len(book.days)):
        day = book.days[k]
        if have and S.iso_week(day) == S.iso_week(book.days[k - 1]):
            continue
        pdf, ranked = S.momentum_ranking(book, k, day)
        if not ranked:
            continue
        sel = S.select(ranked, selected)
        tw = {r["key"]: r["time_weight"] for r in ranked}
        tot = sum(tw[x] for x in sel)
        raw = {x: tw[x] / tot for x in sel}
        rank = {r["key"]: r["rank"] for r in ranked}
        base = S.project_caps(raw, book.sector)
        top4 = sorted(sel, key=lambda x: rank[x])[:4]
        out[k] = {"day": day, "base": base, "kslot4": {x: 1 / 7 for x in top4}, "sel": sel, "rank": rank}
        selected, have = set(sel), True
    return k0, out


def ledger(book, k0, targets, cost):
    """share ledger: buy/sell at the session open, mark at the close; a missing price keeps the last one."""
    days = book.days[k0:]
    tk = book.ticker
    opn = book.opn.ffill()
    cls = book.cls.ffill()
    sh: dict[str, float] = {}
    cash = 1.0
    closes, inv = [], []
    for k in range(k0, len(book.days)):
        day = book.days[k]
        po = {x: float(opn[tk[x]].iloc[k]) for x in set(sh) | set(targets.get(k, {}))}
        if k in targets:
            V0 = cash + sum(n * po[x] for x, n in sh.items())
            old = {x: n * po[x] for x, n in sh.items()}
            new = {x: w * V0 for x, w in targets[k].items()}
            traded = sum(abs(new.get(x, 0) - old.get(x, 0)) for x in set(old) | set(new))
            fee = cost * traded
            V1 = V0 - fee
            new = {x: w * V1 for x, w in targets[k].items()}
            sh = {x: v / po[x] for x, v in new.items()}
            cash = V1 - sum(new.values())
        pc = {x: float(cls[tk[x]].iloc[k]) for x in sh}
        val = cash + sum(n * pc[x] for x, n in sh.items())
        closes.append(val)
        inv.append(sum(n * pc[x] for x, n in sh.items()) / val)
        _ = day
    return days, np.array(closes), np.array(inv)


def a1_close(name, col):
    e = pd.read_csv(os.path.join(A1, f"equity_{name}.csv"))
    return e["session"].tolist(), e[col].to_numpy(float)


def main():
    res = {}
    for src in ("live", "a1"):
        book = load(src)
        k0, dec = decisions(book)
        r = {"sessions": len(book.days) - k0, "rebalances": len(dec)}
        for variant, a1name in (("base", "BASE"), ("kslot4", "K_slot_R_N4")):
            for cost, col in ((0.0, "close"), (0.001, "close_10bp")):
                days, cl, inv = ledger(book, k0, {k: d[variant] for k, d in dec.items()}, cost)
                ad, ac = a1_close(a1name, col)
                assert ad == days, (len(ad), len(days))
                mine = {w: V.window_ret(days, cl, w) for w in WINS}
                theirs = {w: V.window_ret(days, ac, w) for w in WINS}
                key = f"{variant}_{int(cost * 1e4)}bp"
                r[key] = {"mine": {w: round(mine[w]["ret"] * 100, 3) for w in WINS},
                          "a1": {w: round(theirs[w]["ret"] * 100, 3) for w in WINS},
                          "max_abs_close_rel_diff": float(np.max(np.abs(cl / ac - 1))),
                          "first_day_rel_diff_gt_1e-6": next((days[i] for i in range(len(days))
                                                              if abs(cl[i] / ac[i] - 1) > 1e-6), None),
                          "mine_mdd_Y26": round(mine["Y26"]["mdd"] * 100, 2),
                          "mine_avg_invested_Y26": round(float(inv.mean()), 4)}
        # price source difference (live desk cache vs A1 snapshot) on the names ever held
        res[src] = r
        if src == "live":
            live_book = book
    # data diff
    a1b = load("a1")
    held = sorted({live_book.ticker[x] for x in live_book.keys})
    dd = {}
    for fr in ("opn", "cls"):
        A, B = getattr(live_book, fr), getattr(a1b, fr)
        cols = [c for c in held if c in A.columns and c in B.columns]
        sub_a = A.loc[[d for d in A.index if d >= config.MODEL_START], cols]
        sub_b = B.loc[sub_a.index, cols]
        rel = (sub_a / sub_b - 1).abs()
        dd[fr] = {"max_rel_diff": float(np.nanmax(rel.to_numpy())),
                  "cells_rel_gt_1e-6": int((rel > 1e-6).sum().sum()),
                  "nan_mismatch": int((sub_a.isna() != sub_b.isna()).sum().sum()),
                  "worst": (rel.max().sort_values(ascending=False).head(5).round(6).to_dict())}
    res["price_diff_live_vs_a1_snapshot"] = dd
    res["book_days_live_last"] = live_book.days[-1]
    with open(os.path.join(V.OUT, "task_c.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
