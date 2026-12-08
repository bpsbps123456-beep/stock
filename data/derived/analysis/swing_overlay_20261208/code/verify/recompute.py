"""Independent recomputation of the swing-overlay study (BRIEF.md), written without reading or importing
the builder's code (code/run.py, code/overlay.py). Uses only engine.load_book / rankings / rule_walk / Panel
(the frozen snapshot and the weekly rule); indicators, the overlay state machine, the daily simulator, the
same-exposure control, diag 3 and the random-timing control are reimplemented here from the BRIEF.

py -X utf8 data/derived/analysis/swing_overlay_20261208/code/verify/recompute.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(STUDY, "results")
TOPN = os.path.abspath(os.path.join(STUDY, "..", "core_swing_20261208", "code", "core_topn"))
REF = os.path.abspath(os.path.join(STUDY, "..", "core_swing_20261208", "results", "core_topn"))
sys.path.insert(0, TOPN)
import engine as E  # noqa: E402
from desk import strategies as S  # noqa: E402

TOL = 1e-6
COSTS = {"10bp": 0.001, "0bp": 0.0}
# Cost basis of the builder's selection / verdict / grid.csv after the 2026-12-08 round-2 fix (docs/desk_system.md §1:
# research default cost 0%). This script checks the builder's outputs on that basis.
BASIS = "0bp"
WINDOWS = {
    "Y26": ("2026-01-02", "2026-12-07"), "SEL": ("2026-01-02", "2026-08-31"),
    "CONF": ("2026-09-01", "2026-12-07"), "Q": ("2026-09-08", "2026-12-07"),
    "H2": ("2026-07-01", "2026-12-07"), "NOV": ("2026-11-01", "2026-12-07"),
}


# ───────────────────────── book ─────────────────────────
def load_book():
    """Frozen snapshot; TIME PDFs dated after THROUGH dropped (12/08 PDF adds NET, absent from the snapshot)."""
    orig = S.load_fund_snapshots
    S.load_fund_snapshots = lambda fid, through: {d: s for d, s in orig(fid, through).items() if d <= E.THROUGH}
    try:
        return E.load_book()
    finally:
        S.load_fund_snapshots = orig


# ───────────────────────── indicators (per name, on its valid closes) ─────────────────────────
def _ema(x, n):
    a = 2.0 / (n + 1)
    out = np.empty(len(x))
    e = x[0]
    for i, xi in enumerate(x):
        e = xi if i == 0 else a * xi + (1 - a) * e
        out[i] = e
    return out


def _rsi(x, n=14):
    out = np.full(len(x), np.nan)
    if len(x) <= n:
        return out
    d = np.diff(x)
    g, l = np.clip(d, 0, None), np.clip(-d, 0, None)
    ag, al = g[:n].mean(), l[:n].mean()
    for i in range(n, len(x)):
        if i > n:
            ag = (ag * (n - 1) + g[i - 1]) / n
            al = (al * (n - 1) + l[i - 1]) / n
        out[i] = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    return out


def _bb_up(x, k, n=20):
    s = pd.Series(x)
    return (s.rolling(n).mean() + k * s.rolling(n).std(ddof=0)).to_numpy()


def _ret(x, h):
    out = np.full(len(x), np.nan)
    out[h:] = x[h:] / x[:-h] - 1
    return out


class Ind:
    """Signal arrays over all book days x panel keys."""

    def __init__(self, book, panel):
        self.c = panel.c
        n, m = self.c.shape
        self.n, self.m = n, m
        days = list(book.days)
        wk = [dt.date.fromisoformat(d).isocalendar()[:2] for d in days]
        self.week_end = np.array([i == n - 1 or wk[i] != wk[i + 1] for i in range(n)])
        self.valid = np.isfinite(self.c) & (self.c > 0)
        self._cache = {}

    def _daily(self, key, fn):
        if key not in self._cache:
            out = np.full((self.n, self.m), np.nan)
            for j in range(self.m):
                v = self.valid[:, j]
                if v.sum() == 0:
                    continue
                out[v, j] = fn(self.c[v, j])
            self._cache[key] = out
        return self._cache[key]

    def ema(self, n):
        return self._daily(("ema", n), lambda x: _ema(x, n))

    def rsi(self):
        return self._daily(("rsi",), _rsi)

    def bb(self, k):
        return self._daily(("bb", k), lambda x: _bb_up(x, k))

    def r10(self):
        return self._daily(("r10",), lambda x: _ret(x, 10))

    def wema(self, n):
        """Weekly EMA_n of week-end closes, defined only on week-end days."""
        key = ("wema", n)
        if key not in self._cache:
            out = np.full((self.n, self.m), np.nan)
            for j in range(self.m):
                v = self.valid[:, j] & self.week_end
                if v.sum() == 0:
                    continue
                out[v, j] = _ema(self.c[v, j], n)
            self._cache[key] = out
        return self._cache[key]

    @staticmethod
    def _b(a):
        return np.where(np.isfinite(a), a, np.nan)

    def cond(self, tag):
        """Boolean (n, m) for a sell/rebuy tag."""
        c = self.c
        with np.errstate(invalid="ignore"):
            if tag.startswith("RSI"):
                r = self.rsi()
                return np.isfinite(r) & (r >= float(tag[3:]))
            if tag.startswith("R10u"):
                r = self.r10()
                return np.isfinite(r) & (r >= float(tag[4:]) / 100 - 1e-12)
            if tag.startswith("BB"):
                u = self.bb(float(tag[2:]))
                return np.isfinite(u) & self.valid & (c > u)
            if tag.startswith("BE"):          # branch B daily: close < EMA_n
                e = self.ema(int(tag[2:]))
                return np.isfinite(e) & self.valid & (c < e)
            if tag.startswith("BW"):          # branch B weekly: week-end close < weekly EMA_n
                e = self.wema(int(tag[2:]))
                return np.isfinite(e) & self.valid & (c < e)
            if tag.startswith("W"):           # weekly overheat W{n}x{x}
                n, x = tag[1:].split("x")
                e = self.wema(int(n))
                return np.isfinite(e) & self.valid & (c >= e * (1 + float(x) / 100))
            if tag.startswith("E") and "x" in tag:   # daily overheat E{n}x{x}
                n, x = tag[1:].split("x")
                e = self.ema(int(n))
                return np.isfinite(e) & self.valid & (c >= e * (1 + float(x) / 100))
            if tag.startswith("E") and "y" in tag:   # rebuy E{m}y{y}
                m_, y = tag[1:].split("y")
                e = self.ema(int(m_))
                return np.isfinite(e) & self.valid & (c <= e * (1 - float(y) / 100))
            if tag == "NONE":
                return np.zeros((self.n, self.m), bool)
        raise ValueError(tag)

    def rec(self, sell_tag):
        """Branch B 'REC': back above the sell line (daily) / weekly close >= weekly EMA at week end."""
        c = self.c
        with np.errstate(invalid="ignore"):
            if sell_tag.startswith("BE"):
                e = self.ema(int(sell_tag[2:]))
            else:
                e = self.wema(int(sell_tag[2:]))
            return np.isfinite(e) & self.valid & (c >= e)


# ───────────────────────── simulator (own implementation of the engine's drift rules) ─────────────────────────
class Mkt:
    def __init__(self, book, panel, k0):
        o, c = panel.o, panel.c
        n = len(book.days)
        self.k0, self.T, self.m = k0, n - k0, o.shape[1]
        r_on = np.zeros_like(o)
        r_id = np.zeros_like(o)
        for k in range(1, n):
            ok = np.isfinite(o[k]) & np.isfinite(o[k - 1]) & (o[k - 1] > 0)
            r_on[k, ok] = o[k, ok] / o[k - 1, ok] - 1
        ok2 = np.isfinite(o) & np.isfinite(c) & (o != 0) & (c != 0)
        r_id[ok2] = c[ok2] / o[ok2] - 1
        self.r_on, self.r_id = r_on, r_id


def _drift(w, r):
    tot = w @ (1 + r) + (1 - w.sum())
    return w * (1 + r) / tot, w @ r


def _mark(v, w, ri):
    close = v * (1 + w @ ri)
    tot = w @ (1 + ri) + (1 - w.sum())
    return close, (w @ (1 + ri)) / tot if tot > 0 else 0.0


def sim_base(mkt, tgt_vec, cost):
    """tgt_vec: {t: (m,) target}. Returns value/close/invested/inv_close/W."""
    T, m = mkt.T, mkt.m
    w, v = np.zeros(m), 1.0
    out = {f: np.zeros(T) for f in ("value", "close", "invested", "inv_close")}
    W = np.zeros((T, m))
    for t in range(T):
        k = mkt.k0 + t
        if t > 0:
            w, g = _drift(w, mkt.r_on[k])
            v *= 1 + g
        if t in tgt_vec:
            new = tgt_vec[t]
            v *= 1 - cost * np.abs(new - w).sum()
            w = new.copy()
        out["value"][t] = v
        W[t] = w
        out["invested"][t] = w.sum()
        out["close"][t], out["inv_close"][t] = _mark(v, w, mkt.r_id[k])
    out["W"] = W
    return out


def sim_overlay(mkt, tgt_vec, Wb, sell, buy, mode, cost, forced_Z=None):
    """Overlay on BASE. sell/buy: (n_book, m) bool signals at closes. Signal at close k-1 -> trade at open k.
    mode R1/R2. forced_Z: (T, m) bool zero-mask to replay instead of signals (random timing).
    Returns sim dict + Z (T, m) + per-open sell/rebuy counts."""
    T, m = mkt.T, mkt.m
    w, v = np.zeros(m), 1.0
    out = {f: np.zeros(T) for f in ("value", "close", "invested", "inv_close")}
    W = np.zeros((T, m))
    Z = np.zeros((T, m), bool)
    n_sell, n_buy = np.zeros(T, int), np.zeros(T, int)
    sold = np.zeros(m, bool)       # overlay state: in BASE target but held as cash
    cur = np.zeros(m, bool)        # names with BASE target weight > 0 this week
    ledger = []
    for t in range(T):
        k = mkt.k0 + t
        if t > 0:
            w, g = _drift(w, mkt.r_on[k])
            v *= 1 + g
        held = cur & ~sold
        if forced_Z is not None:
            want = forced_Z[t]
        if t in tgt_vec:
            tgt = tgt_vec[t]
            newcur = tgt > 0
            if forced_Z is not None:
                ns = want & newcur
                n_sell[t] = int((ns & held).sum())
            else:
                sig_sell = held & newcur & sell[k - 1]
                if mode == "R1":
                    ns = sig_sell
                else:
                    ns = (sold & newcur & ~buy[k - 1]) | sig_sell
                n_sell[t] = int(sig_sell.sum())
                n_buy[t] = int((sold & newcur & ~ns).sum())
                for j in np.flatnonzero(sig_sell):
                    ledger.append((t, j, "sell", 0.0))
                for j in np.flatnonzero(sold & newcur & ~ns):
                    ledger.append((t, j, "rebuy", float(tgt[j])))
            new = np.where(ns, 0.0, tgt)
            v *= 1 - cost * np.abs(new - w).sum()
            w = new
            sold, cur = ns.copy(), newcur
        else:
            if forced_Z is not None:
                s_mask = held & want
                b_mask = sold & ~want
            else:
                s_mask = held & sell[k - 1]
                b_mask = sold & buy[k - 1]
            new = w.copy()
            new[s_mask] = 0.0
            if b_mask.any():
                want_w = Wb[t] * b_mask
                cash = 1.0 - new.sum()
                need = want_w.sum()
                scale = 1.0 if need <= cash + 1e-15 else max(cash, 0.0) / need
                new = new + want_w * scale
            v *= 1 - cost * np.abs(new - w).sum()
            w = new
            n_sell[t], n_buy[t] = int(s_mask.sum()), int(b_mask.sum())
            for j in np.flatnonzero(s_mask):
                ledger.append((t, j, "sell", 0.0))
            for j in np.flatnonzero(b_mask):
                ledger.append((t, j, "rebuy", float(new[j])))
            sold = (sold | s_mask) & ~b_mask
        Z[t] = sold & cur
        out["value"][t] = v
        W[t] = w
        out["invested"][t] = w.sum()
        out["close"][t], out["inv_close"][t] = _mark(v, w, mkt.r_id[k])
    out.update(W=W, Z=Z, n_sell=n_sell, n_buy=n_buy, ledger=ledger)
    return out


def control(base, var):
    """BASE returns scaled by (overlay invested / BASE invested); overnight uses the previous close's fraction."""
    T = len(base["value"])
    v = 1.0
    out = np.zeros(T)
    for t in range(T):
        if t > 0:
            bi = base["inv_close"][t - 1]
            f = var["inv_close"][t - 1] / bi if bi > 0 else 0.0
            v *= 1 + f * (base["value"][t] / base["close"][t - 1] - 1)
        bi = base["invested"][t]
        f = var["invested"][t] / bi if bi > 0 else 0.0
        v *= 1 + f * (base["close"][t] / base["value"][t] - 1)
        out[t] = v
    return {"close": out}


def wmetrics(days, s, w):
    a, b = WINDOWS[w]
    d = np.asarray(days)
    idx = np.flatnonzero((d >= a) & (d <= b))
    i0, i1 = idx[0], idx[-1]
    start = 1.0 if i0 == 0 else s["close"][i0 - 1]
    curve = np.r_[start, s["close"][i0:i1 + 1]]
    out = {"ret": float(curve[-1] / curve[0] - 1),
           "mdd": float((curve / np.maximum.accumulate(curve) - 1).min())}
    if "invested" in s:
        out["avg_invested"] = float(s["invested"][i0:i1 + 1].mean())
    if "n_sell" in s:
        out["sells"] = int(s["n_sell"][i0:i1 + 1].sum())
    return out


# ───────────────────────── configs ─────────────────────────
def parse(name):
    br, sl, by, mode = name.split("_")
    return br, sl, by, mode


def signals(ind, name):
    br, sl, by, mode = parse(name)
    sell = ind.cond(sl)
    buy = ind.rec(sl) if by == "REC" else ind.cond(by)
    return sell, buy, mode


# ───────────────────────── main ─────────────────────────
def main():
    book = load_book()
    k0 = E.decision_days(book)
    days = list(book.days[k0:])
    T = len(days)
    panel = E.Panel(book)
    ranks = E.rankings(book, k0)
    decs = E.rule_walk(book, k0, ranks)
    m = len(panel.keys)
    tgt_vec = {}
    for k, d in decs.items():
        x = np.zeros(m)
        for key, wt in d["target"].items():
            x[panel.idx[key]] = wt
        tgt_vec[k - k0] = x
    mkt = Mkt(book, panel, k0)
    ind = Ind(book, panel)
    rep = {"days": [days[0], days[-1], T], "rebalances": len(decs)}

    # BASE reproduction vs core_topn equity_BASE.csv
    base = {tag: sim_base(mkt, tgt_vec, c) for tag, c in COSTS.items()}
    ref = pd.read_csv(os.path.join(REF, "equity_BASE.csv"))
    assert list(ref["session"]) == days
    rep["base_vs_equity_BASE_csv"] = {
        "close_0bp": float(np.abs(ref["close"].to_numpy() - base["0bp"]["close"]).max()),
        "open_0bp": float(np.abs(ref["open"].to_numpy() - base["0bp"]["value"]).max()),
        "close_10bp": float(np.abs(ref["close_10bp"].to_numpy() - base["10bp"]["close"]).max()),
        "invested": float(np.abs(ref["invested"].to_numpy() - base["0bp"]["invested"]).max()),
    }
    Wb = base["0bp"]["W"]   # BASE weights after each open's trades (cost does not change weights)

    summ = json.load(open(os.path.join(RES, "summary.json"), encoding="utf8"))
    grid = pd.read_csv(os.path.join(RES, "grid.csv")).set_index("name")
    fields = summ["meta"]["fields_all_metrics"]   # ret, mdd, avg_invested, sells, buys, ctl_ret, ctl_mdd
    mism = []

    def cmp(label, mine, theirs, tol=TOL):
        if theirs is None:
            return None
        d = abs(float(mine) - float(theirs))
        if not d <= tol:
            mism.append(f"{label}: mine {mine:.9g} vs builder {theirs:.9g} (|d|={d:.3g})")
        return d

    # BASE metrics vs summary BASE_metrics
    base_rows = {}
    maxd = {"ret": 0.0, "mdd": 0.0, "avg_invested": 0.0, "ctl_ret": 0.0}
    for tag in COSTS:
        for w in WINDOWS:
            mm = wmetrics(days, base[tag], w)
            th = summ["BASE_metrics"][tag][w]
            base_rows[f"{tag}/{w}"] = mm
            for f in ("ret", "mdd", "avg_invested"):
                maxd[f] = max(maxd[f], cmp(f"BASE {tag} {w} {f}", mm[f], th[f]))

    # chosen configs
    names_all = list(grid.index)
    A = [n for n in names_all if n.startswith("A_")]
    B = [n for n in names_all if n.startswith("B_")]
    fixed = ["A_E20x15_E20y0_R2", "A_RSI85_E5y0_R1", "A_RSI85_E50y0_R2", "B_BW10_E20y10_R2"]
    rng = np.random.default_rng(20261208)
    randA = list(rng.choice([n for n in A if n not in fixed], 5, replace=False))
    randB = list(rng.choice([n for n in B if n not in fixed], 2, replace=False))
    chosen = fixed + randA + randB

    cfg_rows, simsB = {}, {}
    for name in chosen:
        sell, buy, mode = signals(ind, name)
        th_all = summ["all_metrics"][name]
        cfg_rows[name] = {}
        for tag, c in COSTS.items():
            s = sim_overlay(mkt, tgt_vec, Wb, sell, buy, mode, c)
            ctl = control(base[tag], s)
            if tag == BASIS:
                simsB[name] = s
            for w in WINDOWS:
                mm = wmetrics(days, s, w)
                mm["ctl_ret"] = wmetrics(days, ctl, w)["ret"]
                cfg_rows[name][f"{tag}/{w}"] = mm
                th = dict(zip(fields, th_all[tag][w]))
                for f in ("ret", "mdd", "avg_invested", "ctl_ret"):
                    maxd[f] = max(maxd[f], cmp(f"{name} {tag} {w} {f}", mm[f], th[f]))
                if mm["sells"] != int(th["sells"]):
                    mism.append(f"{name} {tag} {w} sells: mine {mm['sells']} vs builder {int(th['sells'])}")
        # grid.csv (basis cost, rounded to 6 decimals)
        g = grid.loc[name]
        for w in WINDOWS:
            mm = cfg_rows[name][f"{BASIS}/{w}"]
            for f, col in (("ret", "ret"), ("mdd", "mdd"), ("avg_invested", "avg_inv")):
                cmp(f"{name} grid {w} {f}", mm[f], g[f"{w}_{col}"], tol=6e-7)
            if mm["sells"] != int(g[f"{w}_sells"]):
                mism.append(f"{name} grid {w} sells: mine {mm['sells']} vs {int(g[f'{w}_sells'])}")

    # full-grid sweep (basis cost, Y26/SEL/CONF/Q/H2/NOV ret + sells) as an extra check
    full_maxd, full_bad, my_sel, my_c1 = 0.0, [], {}, {}
    b10 = {w: wmetrics(days, base[BASIS], w)["ret"] for w in ("SEL", "CONF", "Q")}
    for name in names_all:
        sell, buy, mode = signals(ind, name)
        s = sim_overlay(mkt, tgt_vec, Wb, sell, buy, mode, COSTS[BASIS])
        th_all = summ["all_metrics"][name][BASIS]
        sm = wmetrics(days, s, "SEL")
        my_sel[name] = (sm["ret"], sm["ret"] / abs(sm["mdd"]) if sm["mdd"] < 0 else np.inf)
        # c1 (CONF and Q: beat BASE and the same-exposure control) for the multiple-comparison count
        ctl10 = control(base[BASIS], s)
        my_c1[name] = all(wmetrics(days, s, w)["ret"] > b10[w] + 1e-12 and
                          wmetrics(days, s, w)["ret"] > wmetrics(days, ctl10, w)["ret"] + 1e-12 for w in ("CONF", "Q"))
        for w in WINDOWS:
            mm = wmetrics(days, s, w)
            th = dict(zip(fields, th_all[w]))
            d = abs(mm["ret"] - th["ret"])
            full_maxd = max(full_maxd, d)
            if d > TOL or mm["sells"] != int(th["sells"]):
                full_bad.append(f"{name} {w}: ret {mm['ret']:.8f} vs {th['ret']:.8f}, sells {mm['sells']} vs {int(th['sells'])}")
    sel1 = max(my_sel, key=lambda n: my_sel[n][0])
    cal1 = max(my_sel, key=lambda n: my_sel[n][1])
    b1 = max((n for n in names_all if n.startswith("B_")), key=lambda n: my_sel[n][0])
    if b1 != summ["finalist"]["branch_B_1"]:
        mism.append(f"branch B #1: mine {b1} vs builder {summ['finalist']['branch_B_1']}")
    if summ.get("cost_basis", "")[:3] != BASIS:
        mism.append(f"summary cost_basis {summ.get('cost_basis')} != {BASIS}")

    def sim_b(name):
        if name not in simsB:
            sl_, by_, md_ = signals(ind, name)
            simsB[name] = sim_overlay(mkt, tgt_vec, Wb, sl_, by_, md_, COSTS[BASIS])
        return simsB[name]
    selrank = {"sel_ret_1": sel1, "sel_ret_1_value": my_sel[sel1][0], "sel_calmar_1": cal1,
               "sel_calmar_1_value": my_sel[cal1][1], "builder_finalist": summ["finalist"]["name"],
               "builder_calmar_1": summ["finalist"]["sel_calmar_1"],
               "builder_calmar_1_value": summ["finalist"]["sel_calmar_1_value"]}
    if sel1 != summ["finalist"]["name"]:
        mism.append(f"SEL #1: mine {sel1} vs builder {summ['finalist']['name']}")
    if cal1 != summ["finalist"]["sel_calmar_1"] or abs(my_sel[cal1][1] - summ["finalist"]["sel_calmar_1_value"]) > 1e-6:
        mism.append(f"SEL calmar #1: mine {cal1} {my_sel[cal1][1]:.6f} vs builder {summ['finalist']['sel_calmar_1']}")
    # multiple-comparison count (review fix): c1 passers and c1 passers with SEL >= BASE
    mine_pass = sorted(n for n in names_all if my_c1[n])
    mine_pass_sel = sorted(n for n in mine_pass if my_sel[n][0] >= b10["SEL"] - 1e-12)
    mc = summ.get("multiple_comparison_c1", {})
    multi_chk = {"mine_n_pass_c1": len(mine_pass), "builder_n_pass_c1": mc.get("n_pass_c1"),
                 "mine_pass_c1_and_SEL_ge_BASE": mine_pass_sel,
                 "builder_pass_c1_and_SEL_ge_BASE": sorted(mc.get("pass_c1_and_SEL_ge_BASE", {}))}
    if len(mine_pass) != mc.get("n_pass_c1") or mine_pass_sel != multi_chk["builder_pass_c1_and_SEL_ge_BASE"]:
        mism.append(f"multiple comparison: mine {len(mine_pass)} / {mine_pass_sel} vs builder "
                    f"{mc.get('n_pass_c1')} / {multi_chk['builder_pass_c1_and_SEL_ge_BASE']}")

    # trades ledger vs results/trades_<cfg>.csv: sells (incl. at weekly open) and rebuys (incl. R1 reset) + weights
    trades_chk = {}
    for name in dict.fromkeys((sel1, "A_E20x15_E20y0_R2")):
        tr = pd.read_csv(os.path.join(RES, f"trades_{name}.csv"))
        th = {}
        for r in tr.itertuples():
            if r.action.startswith("sell"):
                th[(r.session, r.symbol, "sell")] = r.weight_after
            elif r.action.startswith("rebuy"):
                th[(r.session, r.symbol, "rebuy")] = r.weight_after
        mine = {(days[t], book.ticker[panel.keys[j]], a): x for t, j, a, x in sim_b(name)["ledger"]}
        common = set(th) & set(mine)
        wd = max([abs(th[q] - mine[q]) for q in common] or [0.0])
        trades_chk[name] = {"builder_rows": len(th), "mine_rows": len(mine), "identical_keys": set(th) == set(mine),
                            "weight_after_max_abs_diff_6dp": float(wd)}
        if set(th) != set(mine) or wd > 6e-7:
            mism.append(f"trades {name}: ledger differs ({len(mine)} vs {len(th)}), weight diff {wd:.3g}; "
                        f"only mine {sorted(set(mine) - set(th))[:5]}, only builder {sorted(set(th) - set(mine))[:5]}")

    # equity.csv curves (10 decimals) vs my closes
    eq = pd.read_csv(os.path.join(RES, "equity.csv"))
    assert list(eq["session"]) == days
    eq_chk = {}
    curves = {"BASE_close_10bp": base["10bp"]["close"], "BASE_close_0bp": base["0bp"]["close"]}
    for col, name in (("final", sel1), ("user_default", "A_E20x15_E20y0_R2"),
                      ("sel_calmar1", cal1), ("branchB1", b1)):
        sell, buy, mode = signals(ind, name)
        s10 = sim_overlay(mkt, tgt_vec, Wb, sell, buy, mode, 0.001)
        s0 = sim_overlay(mkt, tgt_vec, Wb, sell, buy, mode, 0.0)
        curves[f"{col}_close_10bp"] = s10["close"]
        curves[f"{col}_close_0bp"] = s0["close"]
        curves[f"{col}_same_exposure_close_10bp"] = control(base["10bp"], s10)["close"]
        curves[f"{col}_same_exposure_close_0bp"] = control(base["0bp"], s0)["close"]
        curves[f"{col}_invested"] = s0["invested"]
    for col, arr in curves.items():
        d = float(np.abs(eq[col].to_numpy() - arr).max())
        eq_chk[col] = d
        if d > 1e-9:
            mism.append(f"equity.csv {col}: max |d| {d:.3g}")
    maxd["equity_csv_curves"] = max(eq_chk.values())

    # ── diag 3 (two representative signals): BASE-held stock-days, forward open(t+1)->open(t+1+h)
    o = panel.o
    diag = {}
    sf = pd.read_csv(os.path.join(RES, "signal_forward.csv"))
    for tag in ("E20x15", "RSI80"):
        cond = ind.cond(tag)
        rows = []
        for t in range(T):
            k = k0 + t
            for j in np.flatnonzero(Wb[t] > 0):
                f = {}
                for h in (5, 10):
                    if t + 1 + h < T and np.isfinite(o[k + 1, j]) and np.isfinite(o[k + 1 + h, j]) and o[k + 1, j] > 0:
                        f[h] = o[k + 1 + h, j] / o[k + 1, j] - 1
                    else:
                        f[h] = np.nan
                rows.append((days[t], j, bool(cond[k, j]), f[5], f[10]))
        df = pd.DataFrame(rows, columns=["session", "j", "sig", "f5", "f10"])
        # ledger match
        mine_led = df[df.sig].assign(symbol=lambda x: [book.ticker[panel.keys[j]] for j in x.j])
        th_led = sf[sf.signal == tag]
        led_ok = (sorted(zip(mine_led.session, mine_led.symbol)) == sorted(zip(th_led.session, th_led.symbol)))
        mg = mine_led.merge(th_led, on=["session", "symbol"])
        led_d = float(np.nanmax(np.abs(np.r_[mg.f5 - mg.fwd5_open, mg.f10 - mg.fwd10_open]))) if len(mg) else 0.0
        diag[tag] = {"ledger_events_mine": int(len(mine_led)), "ledger_events_builder": int(len(th_led)),
                     "ledger_identical_keys": led_ok, "ledger_fwd_max_abs_diff_6dp": led_d, "windows": {}}
        if not led_ok:
            mism.append(f"diag3 {tag}: ledger keys differ ({len(mine_led)} vs {len(th_led)})")
        for w in ("Y26", "SEL", "CONF", "H2", "NOV"):
            a, b = WINDOWS[w]
            sub = df[(df.session >= a) & (df.session <= b)]
            res = {}
            for h in (5, 10):
                col = f"f{h}"
                ss = sub[np.isfinite(sub[col])]
                ns = ss[~ss.sig].groupby("j")[col].mean()
                ev = ss[ss.sig & ss.j.isin(ns.index)].copy()
                if len(ev) == 0:
                    res[f"h{h}"] = {"n_events": 0}
                    continue
                ev["ex"] = ev[col] - ev.j.map(ns)
                byd = ev.groupby("session")["ex"].mean()
                tt = byd.mean() / (byd.std(ddof=1) / np.sqrt(len(byd))) if len(byd) > 1 else np.nan
                # HAC (review fix): Bartlett long-run variance of the date-mean series (lag h-1) and of the
                # ISO-week means of the date means (lag 1 for h5, 2 for h10); absolute forward date means.
                def hac_t(x, lag):
                    x = np.asarray(x, float)
                    n = len(x)
                    if n < 3:
                        return None
                    u = x - x.mean()
                    lrv = sum((1.0 if L == 0 else 2.0 * (1 - L / (lag + 1))) * float(np.dot(u[L:], u[:n - L])) / n
                              for L in range(0, min(lag, n - 1) + 1))
                    return float(x.mean() / np.sqrt(lrv / n)) if lrv > 0 else None
                wkey = [tuple(dt.date.fromisoformat(d).isocalendar())[:2] for d in byd.index]
                wk = pd.Series(byd.values, index=pd.MultiIndex.from_tuples(wkey)).groupby(level=[0, 1]).mean()
                absd = ev.groupby("session")[col].mean()
                res[f"h{h}"] = {"n_events": int(len(ev)), "n_dates": int(len(byd)), "mean_excess": float(ev.ex.mean()),
                                "date_cluster_mean": float(byd.mean()), "date_cluster_t": float(tt),
                                "signal_mean_fwd": float(ev[col].mean()),
                                "date_cluster_t_NW": hac_t(byd.values, h - 1),
                                "week_mean_t_NW": hac_t(wk.values, 1 if h == 5 else 2),
                                "signal_abs_fwd_date_mean": float(absd.mean()),
                                "signal_abs_fwd_t_NW": hac_t(absd.values, h - 1),
                                "signal_abs_fwd_share_positive": float((ev[col] > 0).mean())}
                th = summ["signal_forward"][tag][w][f"h{h}"]
                for f in ("date_cluster_t_NW", "week_mean_t_NW", "signal_abs_fwd_t_NW"):
                    a_, b_ = res[f"h{h}"][f], th.get(f)
                    if (a_ is None) != (b_ is None):
                        mism.append(f"diag3 {tag} {w} h{h} {f}: mine {a_} vs builder {b_}")
                    elif a_ is not None:
                        cmp(f"diag3 {tag} {w} h{h} {f}", a_, b_, tol=1e-6)
                for f in ("signal_abs_fwd_date_mean", "signal_abs_fwd_share_positive"):
                    cmp(f"diag3 {tag} {w} h{h} {f}", res[f"h{h}"][f], th.get(f))
                if th.get("n_events", 0) != res[f"h{h}"]["n_events"]:
                    mism.append(f"diag3 {tag} {w} h{h} n_events: mine {res[f'h{h}']['n_events']} vs {th.get('n_events')}")
                for f in ("mean_excess", "date_cluster_mean", "date_cluster_t", "signal_mean_fwd"):
                    if f in th:
                        cmp(f"diag3 {tag} {w} h{h} {f}", res[f"h{h}"][f], th[f])
            diag[tag]["windows"][w] = res

    # ── random timing (20 seeds), two nulls on the basis cost:
    #    spell: re-place each zero interval inside its continuous BASE holding spell (builder: random_timing)
    #    week:  cut spells at every weekly rebalance open; each piece of an interval re-placed inside its own week
    #           piece (builder: random_timing_week, the main null)
    rand_out = {}
    reb_ix = sorted(tgt_vec)
    cB = COSTS[BASIS]
    for name in dict.fromkeys((sel1, "A_E20x15_E20y0_R2")):
        s = sim_b(name)
        Z = s["Z"]
        # sanity: replaying the real mask reproduces the overlay book
        rep_s = sim_overlay(mkt, tgt_vec, Wb, None, None, None, cB, forced_Z=Z)
        replay_d = float(np.abs(rep_s["close"] - s["close"]).max())
        held = Wb > 0
        res = {"replay_real_mask_max_abs_diff": replay_d}
        for null, key in (("spell", "random_timing"), ("week", "random_timing_week")):
            plan = []   # (j, block_start, block_len, [interval lengths])
            for j in range(m):
                t = 0
                while t < T:
                    if not held[t, j]:
                        t += 1
                        continue
                    a = t
                    while t < T and held[t, j]:
                        t += 1
                    edges = [a] + ([c for c in reb_ix if a < c < t] if null == "week" else []) + [t]
                    for lo_, hi_ in zip(edges[:-1], edges[1:]):
                        zz = Z[lo_:hi_, j]
                        lens, i = [], 0
                        while i < len(zz):
                            if zz[i]:
                                i0 = i
                                while i < len(zz) and zz[i]:
                                    i += 1
                                lens.append(i - i0)
                            else:
                                i += 1
                        if lens:
                            plan.append((j, lo_, hi_ - lo_, lens))
            draws = {w: [] for w in WINDOWS}
            for seed in range(20):
                r = np.random.default_rng(seed)
                Zr = np.zeros_like(Z)
                for j, a, L, lens in plan:
                    order = r.permutation(len(lens))
                    free = L - sum(lens)
                    cuts = np.sort(r.choice(free + len(lens), len(lens), replace=False))
                    gaps = np.diff(np.r_[-1, cuts]) - 1          # composition of `free` into len+1 parts
                    pos = a
                    for g, li in zip(gaps, order):
                        pos += g
                        Zr[pos:pos + lens[li], j] = True
                        pos += lens[li]
                assert Zr.sum() == Z.sum()
                if null == "week":
                    for lo_, hi_ in zip(reb_ix, reb_ix[1:] + [T]):
                        assert (Zr[lo_:hi_].sum(0) == Z[lo_:hi_].sum(0)).all()
                sr = sim_overlay(mkt, tgt_vec, Wb, None, None, None, cB, forced_Z=Zr)
                for w in WINDOWS:
                    draws[w].append(wmetrics(days, sr, w)["ret"])
            th = summ.get(key, {}).get(name, {}).get(BASIS)
            if th is None:
                mism.append(f"random {null} {name}: missing in summary {key}")
                continue
            rw = {"intervals_or_pieces": sum(len(x[3]) for x in plan), "windows": {}}
            for w in WINDOWS:
                if w not in th:
                    continue
                x = np.array(draws[w])
                lo, hi = th[w]["rand_p10"], th[w]["rand_p90"]
                med = float(np.median(x))
                inside = lo - 1e-9 <= med <= hi + 1e-9
                real = wmetrics(days, s, w)["ret"]
                cmp(f"random {null} {name} {w} real", real, th[w]["real"], tol=1e-9)
                pct = float(100 * ((x < real - 1e-12).sum() + 0.5 * (np.abs(x - real) <= 1e-12).sum()) / len(x))
                rw["windows"][w] = {"my_median_20": med, "my_p10_20": float(np.percentile(x, 10)),
                                    "my_p90_20": float(np.percentile(x, 90)),
                                    "builder_p10": lo, "builder_p50": th[w]["rand_p50"], "builder_p90": hi,
                                    "median_inside_builder_p10_p90": bool(inside),
                                    "share_draws_inside": float(((x >= lo - 1e-9) & (x <= hi + 1e-9)).mean()),
                                    "my_percentile_20": pct, "builder_percentile_200": th[w]["percentile"]}
                if not inside:
                    mism.append(f"random {null} {name} {w}: my 20-seed median {med:.4f} outside builder p10~p90 "
                                f"[{lo:.4f}, {hi:.4f}]")
                if abs(pct - th[w]["percentile"]) > 25:
                    mism.append(f"random {null} {name} {w}: my 20-seed percentile {pct:.1f} vs builder "
                                f"{th[w]['percentile']:.1f}")
            res[null] = rw
        if replay_d > 1e-12:
            mism.append(f"random {name}: real-mask replay differs {replay_d:.3g}")
        rand_out[name] = res

    # BASE vs engine.simulate (independent simulator sanity)
    es = E.simulate(book, panel, {k: decs[k]["target"] for k in decs}, k0, cost=0.001)
    rep["my_sim_vs_engine_simulate_10bp"] = float(np.abs(es["close"] - base["10bp"]["close"]).max())
    es0 = E.simulate(book, panel, {k: decs[k]["target"] for k in decs}, k0, cost=0.0)
    rep["my_sim_vs_engine_simulate_0bp"] = float(np.abs(es0["close"] - base["0bp"]["close"]).max())

    for k, v in rep["base_vs_equity_BASE_csv"].items():
        if v > 1e-9:
            mism.append(f"BASE reproduction {k}: {v:.3g} > 1e-9")

    out = {
        "what": "independent recomputation (BRIEF only; builder code not imported/copied)",
        "tolerance_ret": TOL,
        "note": ("summary.json all_metrics and grid.csv are stored at 6 decimals, so ~5e-7 there is rounding; "
                 "full-precision sources (BASE_metrics, random_timing 'real', equity.csv at 10 dp) agree to <=5e-11."),
        "meta": rep,
        "configs": {"fixed": fixed, "random_A_seed20261208": randA, "random_B_seed20261208": randB},
        "max_abs_diff": {k: float(v) for k, v in maxd.items()},
        "cost_basis": BASIS,
        "full_grid_basis": {"cost": BASIS, "configs": len(names_all), "max_abs_ret_diff": full_maxd,
                           "mismatches": len(full_bad), "first": full_bad[:20]},
        "base": base_rows,
        "recomputed": cfg_rows,
        "selection": selrank,
        "trades_ledger": trades_chk,
        "equity_csv_max_abs_diff": eq_chk,
        "diag3": diag,
        "multiple_comparison_c1": multi_chk,
        "random_timing_20seeds_basis": rand_out,
        "mismatches": mism,
        "matches": len(mism) == 0 and not full_bad,
    }
    with open(os.path.join(RES, "verify.json"), "w", encoding="utf8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps({"matches": out["matches"], "max_abs_diff": out["max_abs_diff"], "meta": rep,
                      "full_grid": out["full_grid_basis"], "trades": trades_chk,
                      "n_mismatch": len(mism), "mism": mism[:30]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
