"""Stream V task (b): own minimal switch-path simulator.

Independent pieces: price source (Alpaca SIP daily, split-adjusted, fetched by v_sources), SOXX 100-day gate,
basket ranking (own filter code on results/build/inputs_monthly.csv), the shadow-book switching and the
open-to-open pricing loop. Shared inputs (not re-derived here): weekly 7-stock target weights from the desk
research engine (core_swing_20261208 engine.rule_walk, res60; weights are not equal because of the semiconductor
cap) and deal terms in results/build/terminal_status.csv. The validation ledger is used only as a check.

Rules (BRIEF.md + desk_system §3.1): gate on day t = SOXX close(t-1) >= SMA100(t-1); gate on -> weekly 7-stock
book, off -> monthly FINVIZ basket (top 7 by relvol, 1/7 each, blocked/duplicate issuer = cash, no promotion),
bought at the first session open of the month from the previous month-end signal. Both books are tracked as
shadows; a switch moves the account into the other book's drifted shadow weights. Cost = rate x |dw|.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v_sources as V  # noqa: E402

STUDY = HERE.parents[1]
ANALYSIS = STUDY.parent
OUT = STUDY / "results" / "verify"
LEDGER = ANALYSIS / "desk_etf_validation_20261121/results/daily.csv"
RENAMED = {"AHH": "AHRT", "ATGE": "CVSA", "AXL": "DCH", "EXPI": "AGNT", "FDP": "DMC", "HLX": "HOS",
           "IAC": "PPLI", "KAR": "OPLN", "MODG": "CALY", "MPW": "MPT", "VSCO": "VSXY"}
SIZES = {"S0": (2e9, None, False), "S1": (3e8, None, False), "S2": (3e8, 2e9, True), "S3": (3e8, 1e10, False)}
VARIANTS = ["S0", "S1", "S2", "S3", "S0o", "S1o", "S2o", "S3o", "S0L", "S0Lo"]
WIN = {"Y26": ("2026-01-02", "2026-12-07"), "H1": ("2026-01-02", "2026-06-30"), "H2": ("2026-07-01", "2026-12-07"),
       "Q1": ("2026-01-02", "2026-03-31"), "Q2": ("2026-04-01", "2026-06-30"), "Q3": ("2026-07-01", "2026-09-30"),
       "Q4": ("2026-10-01", "2026-12-07"), "OPEN": ("2026-10-13", "2026-12-07")}


def to_bool(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def load_inputs():
    d = pd.read_csv(STUDY / "results/build/inputs_monthly.csv", dtype={"cik": str}, float_precision="round_trip")
    for c in ("technical_pass", "fin_tight", "fin_original", "own_pass"):
        d[c] = to_bool(d[c])
    return d


def ranked(d, signal, variant):
    """Own screen: technical & financial level & inst. own > 40% & size band; relvol desc, symbol asc."""
    live = variant.startswith("S0L")
    size = "S0" if live else variant[:2]
    fin = "fin_original" if variant.endswith("o") else "fin_tight"
    x = d[d.signal_date.eq(signal)]
    if live:
        x = x[x.source.ne("smallcap")]
    lo, hi, incl = SIZES[size]
    cap = x.cap_usd
    ok = x.technical_pass & x[fin] & x.own_pass & (cap > lo)
    if hi is not None:
        ok &= (cap <= hi) if incl else (cap < hi)
    x = x[ok.fillna(False)]
    x = x.assign(neg=-x.relvol).sort_values(["neg", "symbol"], kind="mergesort")
    return list(zip(x.symbol, x.cik))


def bars_for(sym):
    if sym == "SUPN":
        b = V.sip_daily("SUPN", asof="2026-10-30")
        return None if b is None else b.loc[:"2026-10-30"]
    return V.sip_daily(RENAMED.get(sym, sym))


class Market:
    def __init__(self, syms):
        spy = V.sip_daily("SPY")
        self.days = [d.strftime("%Y-%m-%d") for d in spy.loc["2026-01-02":"2026-12-07"].index]
        self.syms = list(dict.fromkeys(syms))
        self.loc = {s: i for i, s in enumerate(self.syms)}
        n, m = len(self.days), len(self.syms)
        self.o, self.c = np.full((n, m), np.nan), np.full((n, m), np.nan)
        self.missing = []
        idx = pd.DatetimeIndex(self.days)
        for s in self.syms:
            b = bars_for(s)
            if b is None:
                self.missing.append(s)
                continue
            self.o[:, self.loc[s]] = b.open.reindex(idx).to_numpy()
            self.c[:, self.loc[s]] = b.close.reindex(idx).to_numpy()
        self.settle = {}
        term = pd.read_csv(STUDY / "results/build/terminal_status.csv").set_index("symbol")
        for s in self.syms:
            j = self.loc[s]
            fin = np.flatnonzero(np.isfinite(self.o[:, j]))
            if not len(fin) or fin[-1] == n - 1:
                continue
            row, mark, how = fin[-1] + 1, self.c[fin[-1], j], "last_close"
            if s in term.index and isinstance(term.at[s, "consideration"], str) and term.at[s, "settlement_open"] in self.days:
                t = term.loc[s]
                row = self.days.index(t.settlement_open)
                mm = re.match(r"cash ([\d.]+)(?: \+ ([\d.]+) x (\S+))?", t.consideration)
                mark = float(mm.group(1))
                if mm.group(2):
                    acq = bars_for(mm.group(3))
                    mark += float(mm.group(2)) * float(acq.open.loc[t.settlement_open])
                how = "terms " + t.consideration
            self.o[row, j] = mark
            self.o[row + 1:, j] = np.nan
            self.settle[s] = (self.days[row], float(mark), how)
        self.tradable = np.isfinite(self.o) & (self.o > 0)
        for s, (day, _, _) in self.settle.items():
            self.tradable[self.days.index(day):, self.loc[s]] = False


def soxx_gate(days):
    b = V.sip_daily("SOXX")
    c = b.close
    sma = c.rolling(100).mean()
    above = (c >= sma)
    out = []
    for d in days:
        i = c.index.get_loc(pd.Timestamp(d))
        out.append(bool(above.iloc[i - 1]))
    return np.array(out)


_DESK = {}


def desk_targets():
    """Weekly 7-stock targets (weights, semiconductor cap) from the desk research engine
    core_swing_20261208/code/core_topn/engine.py (rule res60). Shared input, not re-derived here."""
    if not _DESK:
        sys.path.insert(0, str(ANALYSIS / "core_swing_20261208/code/core_topn"))
        import engine as E  # noqa: E402
        book = E.load_book()
        k0 = E.decision_days(book)
        dec = E.rule_walk(book, k0, E.rankings(book, k0))
        _DESK.update({book.days[k]: {book.ticker[a]: float(w) for a, w in x["target"].items()} for k, x in dec.items()})
    return _DESK


def desk_plan(M: Market):
    plan = {}
    for day, tgt in desk_targets().items():
        if day not in M.days:
            continue
        w = np.zeros(len(M.syms))
        for s, x in tgt.items():
            w[M.loc[s]] += x
        plan[M.days.index(day)] = w
    return plan


def basket_plan(M: Market, lists, trade_open, months=None, drop=()):
    plan, held = {}, {}
    for sig, lst in lists.items():
        if months is not None and sig not in months:
            continue
        j = M.days.index(trade_open[sig])
        w = np.zeros(len(M.syms))
        used, names = set(), []
        for s, cik in [x if x[0] not in drop else ("__CASH__", None) for x in lst][:7]:
            if s == "__CASH__":
                continue
            if M.tradable[j, M.loc[s]] and cik not in used:
                w[M.loc[s]] = 1 / 7
                used.add(cik)
                names.append(s)
        plan[j] = w
        held[sig] = names
    return plan, held


def simulate(M: Market, gate, desk, fv, cost):
    """Shadow books 0 = desk, 1 = finviz; account follows the gate. cost: scalar or per-symbol vector."""
    n, m = M.o.shape
    costv = np.broadcast_to(np.asarray(cost, float), (m,))
    o = np.where(np.isfinite(M.o), M.o, np.nan)
    sh = np.zeros((2, m))
    cash = np.ones(2)
    acct_sh, acct_cash = np.zeros(m), 1.0
    close, inv, pre, pnl = np.empty(n), np.empty(n), np.empty(n), np.zeros((n, m))
    prev_active = None
    last_val = np.zeros(m)
    for t in range(n):
        px = np.nan_to_num(o[t])
        # settlement / terminated holdings convert to cash at today's mark
        for book in (0, 1):
            dead = (sh[book] != 0) & ~M.tradable[t] & (px > 0)
            cash[book] += float((sh[book][dead] * px[dead]).sum())
            sh[book][dead] = 0
        if np.any((acct_sh != 0) & ~(px > 0)):
            raise ValueError(f"held name without open on {M.days[t]}")
        dead = (acct_sh != 0) & ~M.tradable[t] & (px > 0)
        if t:
            pnl[t] = acct_sh * px - last_val
        acct_cash += float((acct_sh[dead] * px[dead]).sum())
        acct_sh[dead] = 0
        nav_b = (sh * px).sum(axis=1) + cash
        for book, plan in ((0, desk), (1, fv)):
            if t in plan:
                w = plan[t]
                sh[book] = np.divide(w * nav_b[book], px, out=np.zeros(m), where=w > 0)
                cash[book] = nav_b[book] * (1 - w.sum())
        active = 0 if gate[t] else 1
        nav = float((acct_sh * px).sum() + acct_cash)
        pre[t] = nav
        target = None
        if t in (desk if active == 0 else fv):
            target = (desk if active == 0 else fv)[t]
        elif active != prev_active:
            vb = sh[active] * px
            tot = vb.sum() + cash[active]
            target = vb / tot if tot > 0 else np.zeros(m)
        if target is not None:
            cur = np.divide(acct_sh * px, nav, out=np.zeros(m), where=nav > 0)
            nav *= 1 - float(np.abs(target - cur) @ costv)
            acct_sh = np.divide(target * nav, px, out=np.zeros(m), where=target > 0)
            acct_cash = nav * (1 - target.sum())
        prev_active = active
        cl = np.nan_to_num(M.c[t])
        held = acct_sh != 0
        if np.any(held & ~(cl > 0)):
            # a settlement row has no close: carry the mark
            cl = np.where(held & ~(cl > 0), px, cl)
        close[t] = float((acct_sh * cl).sum() + acct_cash)
        inv[t] = float((acct_sh * cl).sum() / close[t]) if close[t] > 0 else 0
        pnl[t] += acct_sh * cl - acct_sh * px
        last_val = acct_sh * cl
    # pnl: per-name open->close + close->next open in value units
    return {"close": close, "invested": inv, "pre": pre, "pnl": pnl}


def windows(days, sim):
    d = np.asarray(days)
    out = {}
    for k, (a, b) in WIN.items():
        idx = np.flatnonzero((d >= a) & (d <= b))
        i0, i1 = idx[0], idx[-1]
        start = 1.0 if i0 == 0 else sim["close"][i0 - 1]
        path = np.r_[start, sim["close"][i0:i1 + 1]]
        out[k] = {"ret": float(path[-1] / path[0] - 1), "mdd": float((path / np.maximum.accumulate(path) - 1).min()),
                  "avg_invested": float(sim["invested"][i0:i1 + 1].mean())}
    return out


def setup():
    d = load_inputs()
    signals = sorted(d.signal_date.unique())
    trade_open = d.groupby("signal_date").trade_open.first().to_dict()
    lists = {v: {s: ranked(d, s, v) for s in signals} for v in VARIANTS}
    desk_names = sorted({s for t in desk_targets().values() for s in t})
    fv_names = sorted({s for v in lists for s in lists[v] for s, _ in lists[v][s][:12]})
    M = Market(desk_names + fv_names)
    gate = soxx_gate(M.days)
    return d, signals, trade_open, lists, M, gate


def main():
    d, signals, trade_open, lists, M, gate = setup()
    desk = desk_plan(M)
    res = {"missing_price_symbols": M.missing, "settlements": M.settle}
    # gate vs ledger and vs test daily file
    led = pd.read_csv(LEDGER)
    sw = led[(led.rule == "res60") & (led.execution == "timely") & (led.strategy == "switch")].set_index("date")
    g_led = sw.gate_on.astype(bool).reindex(M.days)
    common = g_led.notna()
    res["gate_mismatch_vs_ledger"] = [dd for dd, a, b in zip(M.days, gate, g_led) if pd.notna(b) and bool(a) != bool(b)]
    tdaily = pd.read_csv(STUDY / "results/test/daily_10bp_dec_rebuilt.csv").set_index("date")
    res["gate_mismatch_vs_test"] = [dd for dd, a in zip(M.days, gate) if bool(tdaily.gate_on.get(dd)) != bool(a)]
    res["gate_off_sessions"] = int((~gate).sum())
    # basket comparison with the test stream's baskets.csv
    tb = pd.read_csv(STUDY / "results/test/baskets.csv")
    plans, helds = {}, {}
    for v in VARIANTS:
        plans[v], helds[v] = basket_plan(M, lists[v], trade_open)
        plans[v + "|hold_nov"], _ = basket_plan(M, lists[v], trade_open, months=[s for s in signals if s != "2026-11-30"])
    mism = []
    for r in tb.itertuples():
        mine = helds[r.variant].get(r.signal, [])
        theirs = r.held_names.split("|") if isinstance(r.held_names, str) else []
        if mine != theirs:
            mism.append([r.variant, r.signal, "|".join(mine), "|".join(theirs)])
    res["basket_mismatch_vs_test"] = mism
    res["basket_rows_compared"] = int(len(tb))
    # reproduction: S0L, 0bp, hold November vs validation ledger switch usd (through 11/19)
    sim = simulate(M, gate, desk, plans["S0L|hold_nov"], 0.0)
    mine = pd.Series(sim["close"], index=M.days)
    rel = (mine[common.to_numpy()] / sw.usd.reindex(M.days)[common.to_numpy()] - 1).abs()
    res["repro_S0L_0bp_holdnov_vs_ledger"] = {"days": int(common.sum()), "max_rel_err": float(rel.max()),
                                              "day_of_max": str(rel.idxmax()), "Y26_ret": windows(M.days, sim)["Y26"]["ret"]}
    base = led[(led.rule == "res60") & (led.execution == "timely") & (led.strategy == "base")].set_index("date")
    simb = simulate(M, np.ones(len(M.days), bool), desk, {}, 0.0)
    mb = pd.Series(simb["close"], index=M.days)
    cb = base.usd.reindex(M.days).notna().to_numpy()
    res["repro_desk_only_0bp_vs_ledger_base"] = {"max_rel_err": float((mb[cb] / base.usd.reindex(M.days)[cb] - 1).abs().max())}
    # all variants
    out = {}
    for v in VARIANTS:
        for mode in ("dec_rebuilt", "hold_nov"):
            for tag, cst in (("0bp", 0.0), ("10bp", 0.001), ("25bp", 0.0025)):
                p = plans[v] if mode == "dec_rebuilt" else plans[v + "|hold_nov"]
                out[f"{v}|{mode}|{tag}"] = windows(M.days, simulate(M, gate, desk, p, cst))
    res["metrics"] = out
    # compare with test variant_metrics (switch ledger)
    vm = pd.read_csv(STUDY / "results/test/variant_metrics.csv")
    vm = vm[vm.ledger.eq("switch")]
    cmp = []
    for r in vm.itertuples():
        key = f"{r.variant}|{r.dec_mode}|{r.cost}"
        if key not in out:
            continue
        for w in ("Y26", "H1", "H2", "Q4", "OPEN"):
            cmp.append({"variant": r.variant, "dec_mode": r.dec_mode, "cost": r.cost, "window": w,
                        "test": float(getattr(r, f"USD_{w}_ret")), "verify": out[key][w]["ret"],
                        "diff_pp": 100 * (out[key][w]["ret"] - float(getattr(r, f"USD_{w}_ret")))})
    cmp = pd.DataFrame(cmp)
    cmp.to_csv(OUT / "switch_compare.csv", index=False, float_format="%.6f")
    res["compare_max_abs_diff_pp"] = float(cmp.diff_pp.abs().max()) if len(cmp) else None
    res["compare_worst"] = cmp.loc[cmp.diff_pp.abs().idxmax()].to_dict() if len(cmp) else None
    (OUT / "switch_recompute.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    show = cmp[(cmp.cost == "10bp") & (cmp.dec_mode == "dec_rebuilt")].pivot(index="variant", columns="window", values="verify")
    print((show * 100).round(2))
    print({k: v for k, v in res.items() if k not in ("metrics", "settlements")})


if __name__ == "__main__":
    main()
