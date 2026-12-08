"""Switch path (docs/desk_system.md §3.1): weekly rule while SOXX previous close >= its 100-session SMA,
else the FINVIZ monthly 1/7 basket (balance recipe). Reuses switched_targets from
desk_defense_20261119/switch.py (the routing used by desk_etf_validation_20261121) and the monthly
baskets of finviz_size_20261120/monthly_baskets.csv (balance/published). The December 2026 basket was
never captured: the November basket is held through 12/07 (labelled hold_november_scenario).

Reproduction: our baseline switch path (USD, 0bp) is compared with desk_etf_validation_20261121
results/daily.csv (rule res60, execution timely, strategy switch, column usd) through 2026-11-19.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E  # noqa: E402
import run as R  # noqa: E402

ANALYSIS = os.path.join(E.C.ROOT, "data/derived/analysis")
sys.path.append(os.path.join(ANALYSIS, "desk_defense_20261119"))
from switch import switched_targets  # noqa: E402

EXTRA = os.path.join(E.C.CACHE, "core_topn", "extra_prices")
LEDGER = os.path.join(ANALYSIS, "desk_etf_validation_20261121/results/daily.csv")
BASKETS = os.path.join(ANALYSIS, "finviz_size_20261120/monthly_baskets.csv")
COST = 0.001


def panel(book, k0, basket_syms):
    days = book.days[k0:]
    xo = pd.read_csv(os.path.join(EXTRA, "open.csv"), index_col=0)
    xc = pd.read_csv(os.path.join(EXTRA, "close.csv"), index_col=0)
    xo.index = pd.to_datetime(xo.index).strftime("%Y-%m-%d")
    xc.index = pd.to_datetime(xc.index).strftime("%Y-%m-%d")
    syms = list(dict.fromkeys([book.ticker[k] for k in book.keys] + sorted(basket_syms)))
    o = np.full((len(days), len(syms)), np.nan)
    c = np.full((len(days), len(syms)), np.nan)
    for i, s in enumerate(syms):
        if s in book.opn.columns:
            o[:, i] = book.opn[s].reindex(days).to_numpy(float)
            c[:, i] = book.cls[s].reindex(days).to_numpy(float)
        else:
            o[:, i] = xo[s].reindex(days).to_numpy(float)
            c[:, i] = xc[s].reindex(days).to_numpy(float)
    return days, syms, o, c


def soxx_gate(book, k0):
    xc = pd.read_csv(os.path.join(EXTRA, "close.csv"), index_col=0)["SOXX"]
    xc.index = pd.to_datetime(xc.index).strftime("%Y-%m-%d")
    close = xc.reindex(book.days)
    assert close.notna().all()
    sma = close.rolling(100, min_periods=100).mean()
    above = (close >= sma).to_numpy()
    valid = sma.notna().to_numpy()
    gate = np.array([bool(above[k - 1]) for k in range(k0, len(book.days))])
    assert valid[k0 - 1]
    return gate


def basket_plans(days, loc):
    b = pd.read_csv(BASKETS).query("recipe == 'balance' and size == 'published'").set_index("trade_open")
    plans = {}
    for j, d in enumerate(days):
        if d in b.index:
            w = np.zeros(len(loc))
            names = b.at[d, "executable"].split("|") if isinstance(b.at[d, "executable"], str) else []
            for s in names:
                w[loc[s]] = 1 / 7
            plans[j] = w
    return plans


def price(days, o, c, schedule, cost=0.0):
    n, m = o.shape
    with np.errstate(divide="ignore", invalid="ignore"):
        r_on = np.zeros_like(o)
        r_on[1:] = np.where(np.isfinite(o[1:]) & np.isfinite(o[:-1]) & (o[:-1] > 0), o[1:] / o[:-1] - 1, 0)
        r_id = np.where(np.isfinite(o) & np.isfinite(c) & (o > 0) & (c > 0), c / o - 1, 0)
    w = np.zeros(m)
    v = 1.0
    val, cl, inv, turn = np.empty(n), np.empty(n), np.empty(n), np.zeros(n)
    W = np.zeros((n, m))
    for t in range(n):
        if t:
            r = r_on[t]
            if np.any((w > 0) & ~np.isfinite(o[t])):
                raise ValueError(f"missing open for held name on {days[t]}")
            tot = float(w @ (1 + r)) + 1 - w.sum()
            v *= 1 + float(w @ r)
            w = w * (1 + r) / tot
        if t in schedule:
            new = schedule[t]
            turn[t] = float(np.abs(new - w).sum())
            v *= 1 - cost * turn[t]
            w = new.copy()
        val[t], W[t], inv[t] = v, w, w.sum()
        cl[t] = v * (1 + float(w @ r_id[t]))
    return {"value": val, "close": cl, "invested": inv, "turnover": turn, "W": W,
            "rebalance_mask": turn > 0}


def main():
    book = E.load_book()
    k0 = E.decision_days(book)
    ranks = E.rankings(book, k0)
    base_dec, s_dec = R.decisions_all(book, k0, ranks)
    variants = R.build_targets(book, base_dec, s_dec)
    b = pd.read_csv(BASKETS).query("recipe == 'balance' and size == 'published'")
    basket_syms = {s for x in b.executable.dropna() for s in x.split("|")}
    days, syms, o, c = panel(book, k0, basket_syms)
    loc = {s: i for i, s in enumerate(syms)}
    gate = soxx_gate(book, k0)
    alt = basket_plans(days, loc)

    def vec_plan(targets):
        out = {}
        for k, t in targets.items():
            w = np.zeros(len(syms))
            for key, x in t.items():
                w[loc[book.ticker[key]]] += x
            out[k - k0] = w
        return out

    names = ["BASE"] + [f"K_{s}_R_N{n}" for s in ("slot", "orig") for n in (3, 4, 5, 7)]
    res, eq = {}, {}
    for nm in names:
        sched = switched_targets(days, o, vec_plan(variants[nm]["targets"]), alt, gate)
        for tag, cost in (("0bp", 0.0), ("10bp", COST)):
            sim = price(days, o, c, sched, cost)
            res.setdefault(nm, {})[tag] = E.all_windows(days, sim)
            eq[(nm, tag)] = sim
        # weekly-only (no switch) for the same variant, for reference
    # reproduction vs validation ledger
    led = pd.read_csv(LEDGER).query("rule == 'res60' and execution == 'timely'")
    sw = led.query("strategy == 'switch'").set_index("date")
    common = [d for d in days if d in sw.index]
    mine = pd.Series(eq[("BASE", "0bp")]["close"], index=days).loc[common]
    rel = (mine / sw.loc[common, "usd"] - 1).abs()
    gate_led = sw.loc[common, "gate_on"].astype(bool).to_numpy()
    gate_mine = pd.Series(gate, index=days).loc[common].to_numpy()
    repro = {"days_compared": len(common), "first": common[0], "last": common[-1],
             "max_rel_err_usd_close": float(rel.max()), "day_of_max": str(rel.idxmax()),
             "gate_mismatch_days": [d for d, a, bb in zip(common, gate_led, gate_mine) if a != bb]}
    print(repro)
    os.makedirs(E.OUT, exist_ok=True)
    rows = []
    for (nm, tag), sim in eq.items():
        if tag == "0bp":
            s1 = eq[(nm, "10bp")]
            pd.DataFrame({"session": days, "open": sim["value"], "close": sim["close"], "open_10bp": s1["value"],
                          "close_10bp": s1["close"], "invested": sim["invested"], "gate_on": gate,
                          "status": np.where(np.asarray(days) >= "2026-12-01", "hold_november_scenario", "replay")}
                         ).to_csv(os.path.join(E.OUT, f"equity_switch_{nm}.csv"), index=False, float_format="%.10f")
    out = {"reproduction_vs_desk_etf_validation_20261121": repro,
           "gate_off_sessions": int((~gate).sum()),
           "gate_off_sessions_Q": int((~gate[np.asarray(days) >= "2026-09-08"]).sum()),
           "december_note": "no December 2026 FINVIZ basket captured: November basket held 12/01-12/07 (hold_november_scenario)",
           "variants": res}
    with open(os.path.join(E.OUT, "switch_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for nm in names:
        m = res[nm]["0bp"]
        print(nm.ljust(14), " ".join(f"{w}:{m[w]['ret']*100:6.1f}" for w in ("Y26", "SEL", "CONF", "Q", "JUL", "OCTNOV", "REB")),
              f"mdd {m['Y26']['mdd']*100:.1f}", "| 10bp Y26", f"{res[nm]['10bp']['Y26']['ret']*100:.1f}",
              "Q", f"{res[nm]['10bp']['Q']['ret']*100:.1f}")


if __name__ == "__main__":
    main()
