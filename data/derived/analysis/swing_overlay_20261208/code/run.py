"""7종목 위 과열 익절 → 눌림 재매수 얹기 연구 (2026-12-08, 설계서 BRIEF.md — 결과 보기 전 고정).

py -X utf8 data/derived/analysis/swing_overlay_20261208/code/run.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
OUT = os.path.join(STUDY, "results")
TOPN = os.path.abspath(os.path.join(STUDY, "..", "core_swing_20261208", "code", "core_topn"))
REF = os.path.abspath(os.path.join(STUDY, "..", "core_swing_20261208", "results", "core_topn"))
sys.path.insert(0, HERE)
sys.path.insert(0, TOPN)
import engine as E  # noqa: E402
import overlay as O  # noqa: E402

# core_topn/run.py is imported under the name "run" so switch_path's `import run as R` finds it, not this file.
_spec = importlib.util.spec_from_file_location("run", os.path.join(TOPN, "run.py"))
R = importlib.util.module_from_spec(_spec)
sys.modules["run"] = R
_spec.loader.exec_module(R)
import switch_path as SP  # noqa: E402

from desk import strategies as S  # noqa: E402

COSTS = {"0bp": 0.0, "10bp": 0.001, "25bp": 0.0025}
# Research default cost is 0% (docs/desk_system.md §1: "연구·백테스트 본값은 거래비용 0%다 ... 같은 날 다른 연구의 틀이
# 10bp를 본값으로 써도 이 조건이 앞선다"). BRIEF fixed 10bp; the repository rule overrides it. 10bp/25bp = sensitivity.
BASIS = "0bp"
COST_BASIS_TXT = "0bp (docs/desk_system.md §1)"
SENS = ("10bp", "25bp")
N_SEEDS = 200
WINS = list(O.WIN)
RT_WINS = ("Y26", "SEL", "CONF", "Q", "H2", "NOV")
USER_DEFAULT = "A_E20x15_E20y0_R2"
REPRESENTATIVE = ["A_E20x20_E10y0_R2", "A_RSI80_E10y0_R1", "A_R10u30_NONE_R1", "A_BB2.0_E20y0_R2",
                  "A_W10x20_E20y0_R2"]
DIAG3 = ["E20x10", "E20x15", "E20x20", "RSI75", "RSI80", "R10u20", "R10u30", "W10x20"]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def r1(x):
    return None if x is None else round(100 * float(x), 1)


TOL = 1e-12  # float-noise tolerance for 'beats' and percentile ties (identical books differ by ~1e-16)


def pct(real, arr):
    arr = np.asarray(arr)
    tie = np.abs(arr - real) <= TOL
    return float(100 * ((arr < real - TOL).sum() + 0.5 * tie.sum()) / len(arr))


# ───────────────────────── book (frozen snapshot) ─────────────────────────
def load_book():
    """engine.load_book with TIME PDFs dated after THROUGH dropped (the 12/08 PDF adds NET, absent from the frozen
    price snapshot; decisions through 12/07 never read it). Same as rank_tilt_20261208."""
    orig = S.load_fund_snapshots

    def upto(fid, through):
        return {d: s for d, s in orig(fid, through).items() if d <= E.THROUGH}

    S.load_fund_snapshots = upto
    try:
        return E.load_book()
    finally:
        S.load_fund_snapshots = orig


def setup(book):
    k0 = E.decision_days(book)
    ranks = E.rankings(book, k0)
    panel = E.Panel(book)
    decs = E.rule_walk(book, k0, ranks)
    targets = {k: d["target"] for k, d in decs.items()}
    T, m = len(book.days) - k0, len(panel.keys)
    reb = np.zeros(T, bool)
    tgt_vec = np.zeros((T, m))
    in_tgt = np.zeros((T, m), bool)
    cur = np.zeros(m)
    for t in range(T):
        k = k0 + t
        if k in targets:
            reb[t] = True
            cur = np.zeros(m)
            for key, x in targets[k].items():
                cur[panel.idx[key]] = x
            tgt_vec[t] = cur
        in_tgt[t] = cur > 0
    base = {tag: E.simulate(book, panel, targets, k0, cost=c) for tag, c in COSTS.items()}
    closes = pd.DataFrame({key: (book.cls[book.ticker[key]] if book.ticker[key] in book.cls.columns
                                 else pd.Series(np.nan, index=book.cls.index)) for key in panel.keys}).reindex(book.days)
    ind = O.indicator_panel(closes, book.days)
    lib = O.signal_library(ind)
    return {"book": book, "k0": k0, "days": book.days[k0:], "panel": panel, "decs": decs, "targets": targets,
            "T": T, "m": m, "reb": reb, "tgt_vec": tgt_vec, "in_tgt": in_tgt, "base": base, "Wb": base["0bp"]["W"],
            "r_on": panel.r_on[k0:], "r_id": panel.r_id[k0:], "lib": lib, "ind": ind}


def run_configs(st, cfgs, keep_W=False):
    sl = slice(st["k0"], None)
    sig = [O.config_signals(c, st["lib"], sl) for c in cfgs]
    S_sell = np.stack([s for s, _ in sig])
    S_buy = np.stack([b for _, b in sig])
    r1m = np.array([c["mode"] == "R1" for c in cfgs])
    Z = O.zero_mask(st["in_tgt"], st["reb"], S_sell, S_buy, r1m)
    p = O.batch_path(st["r_on"], st["r_id"], st["reb"], st["tgt_vec"], st["Wb"], st["in_tgt"], Z, keep_W=keep_W)
    p["Z"] = Z
    p["S_buy"] = S_buy
    for tag, c in COSTS.items():
        p["value_" + tag], p["close_" + tag] = O.price_path(p, c)
    return p


def trade_targets(st, p, j):
    """{k: {key: weight}} on every overlay/rebalance trade day of row j (for engine.simulate / switch path)."""
    out = {}
    for t in np.flatnonzero(p["trade"][j]):
        w = p["W"][j, t]
        out[st["k0"] + t] = {st["panel"].keys[i]: float(w[i]) for i in np.flatnonzero(w > 0)}
    return out


def metrics_block(days, close, inv, sells, buys, ctl_close=None):
    out = {}
    for w in WINS:
        d = {"ret": O.win_ret(days, close, w), "mdd": O.win_mdd(days, close, w),
             "avg_invested": O.win_mean(days, inv, w), "sells": O.win_count(days, sells, w),
             "buys": O.win_count(days, buys, w)}
        if ctl_close is not None:
            d["ctl_ret"] = O.win_ret(days, ctl_close, w)
            d["ctl_mdd"] = O.win_mdd(days, ctl_close, w)
        out[w] = d
    return out


# ───────────────────────── diagnostics ─────────────────────────
def periods(days, dec_t, w):
    i0, i1 = O.widx(days, w)
    b = sorted({i0 - 1} | {t - 1 for t in dec_t if i0 < t <= i1} | {i1})
    return list(zip(b[:-1], b[1:]))


def close_at(c, i):
    return 1.0 if i < 0 else c[i]


def concentration(st, Zc, var, w, cost=0.0, base_key=None):
    """Weekly excess vs BASE: drop the 3 biggest weeks; drop the top contributing stock's overlay (that stock follows
    BASE: its zero intervals removed, the rest of the overlay unchanged; re-simulated). `cost` prices both the
    overlay re-simulation and picks the BASE book of the same cost (base_key overrides)."""
    key = base_key or {v: k for k, v in COSTS.items()}.get(cost)
    if key not in st["base"]:
        key = next(iter(st["base"]))  # critic scripts pass a one-book dict
    days, base = st["days"], st["base"][key]
    cv, cb = var["close"], base["close"]
    dec_t = list(np.flatnonzero(st["reb"]))
    per = periods(days, dec_t, w)
    rv = np.array([close_at(cv, j) / close_at(cv, i) - 1 for i, j in per])
    rb = np.array([close_at(cb, j) / close_at(cb, i) - 1 for i, j in per])
    d = rv - rb
    excess = float(np.prod(1 + rv) - np.prod(1 + rb))
    top3 = np.argsort(-d)[:3]
    rv3 = rv.copy()
    rv3[top3] = rb[top3]
    ex3 = float(np.prod(1 + rv3) - np.prod(1 + rb))
    i0, i1 = O.widx(days, w)
    Wv, Wbs = var["W"], base["W"]
    Vv, Vb = var["value"], base["value"]
    sv, sb = close_at(cv, i0 - 1), close_at(cb, i0 - 1)
    contrib = np.zeros(st["m"])
    for t in range(max(i0, 1), i1 + 1):
        contrib += (Vv[t - 1] / sv * Wv[t - 1] - Vb[t - 1] / sb * Wbs[t - 1]) * st["r_on"][t]
    contrib += (Vv[i1] / sv * Wv[i1] - Vb[i1] / sb * Wbs[i1]) * st["r_id"][i1]
    order = np.argsort(-contrib)
    drops = []
    for ix in order[:3]:
        Z2 = Zc.copy()
        Z2[:, ix] = False
        p2 = O.batch_path(st["r_on"], st["r_id"], st["reb"], st["tgt_vec"], st["Wb"], st["in_tgt"], Z2[None])
        _, c2 = O.price_path(p2, cost)
        drops.append({"symbol": st["book"].ticker[st["panel"].keys[ix]], "contribution": float(contrib[ix]),
                      "excess_after_drop": float(O.win_ret(days, c2[0], w) - O.win_ret(days, cb, w))})
    return {"window": w, "n_weeks": len(d), "excess": excess, "weekly_diff_mean": float(d.mean()),
            "weekly_diff_t": float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if len(d) > 1 and d.std() > 0 else None,
            "win_week_share": float((d > 0).mean()),
            "top3_weeks": [days[per[i][0] + 1] for i in top3], "top3_diffs": [float(d[i]) for i in top3],
            "excess_without_top3_weeks": ex3, "top_contributor": drops[0]["symbol"],
            "excess_without_top_contributor": drops[0]["excess_after_drop"], "top3_contributors": drops}


def random_split_masks(Zc, in_tgt, cuts, seeds):
    """Random-timing null. Each BASE holding spell (continuous run of a name in BASE's target) is split at `cuts`
    (session indices); each zero interval is clipped at the split, and every piece keeps its stock, length and count
    and is re-placed uniformly (stars and bars, random order, non-overlapping) inside its own piece of the spell.
    cuts = [] is overlay.random_masks exactly (same rng draws); cuts = weekly rebalance opens is the BRIEF's
    'same weekly holding period (between rebalances)' null: per-name, per-week cash days are preserved exactly."""
    T, m = Zc.shape
    cuts = sorted(int(c) for c in cuts)
    plan, n_orig, n_cross = [], 0, 0
    for i in range(m):
        for s0, s1 in O.runs(in_tgt[:, i]):
            for a, b in O.runs(Zc[s0:s1, i]):
                n_orig += 1
                n_cross += any(s0 + a < c < s0 + b for c in cuts)
            bd = [s0] + [c for c in cuts if s0 < c < s1] + [s1]
            for a0, a1 in zip(bd[:-1], bd[1:]):
                ls = [y - x for x, y in O.runs(Zc[a0:a1, i])]
                if ls:
                    plan.append((i, a0, a1 - a0, ls))
    out = np.zeros((len(seeds), T, m), bool)
    for si, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        for i, s0, H, ls in plan:
            mm = len(ls)
            free = H - sum(ls)
            order = rng.permutation(mm)
            pos = np.sort(rng.choice(free + mm, mm, replace=False))
            cur = 0
            for j in range(mm):
                L = ls[order[j]]
                a = s0 + (pos[j] - j) + cur
                out[si, a:a + L, i] = True
                cur += L
    return out, {"intervals_real": n_orig, "intervals_crossing_a_cut": n_cross,
                 "pieces_placed": sum(len(p[3]) for p in plan), "blocks_with_intervals": len(plan),
                 "impossible_placements": 0,
                 "block_fill_share_mean": float(np.mean([sum(p[3]) / p[2] for p in plan])) if plan else None}


def nw_t(x, lag):
    """Newey-West (Bartlett, lag `lag`) t of the mean of series x (observation order)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 3:
        return None
    e = x - x.mean()
    s = (e @ e) / n
    for L in range(1, lag + 1):
        if L >= n:
            break
        s += 2 * (1 - L / (lag + 1)) * (e[L:] @ e[:-L]) / n
    return float(x.mean() / np.sqrt(s / n)) if s > 0 else None


HAC_CRIT = 1.96
WEEK_LAG = {5: 1, 10: 2}  # forward 5/10 sessions span 1-2 later ISO weeks


def hac_block(days, tt, vals, h):
    """Date-mean series of vals (grouped by session index tt): naive t, NW t (lag h-1 on the date series) and
    NW t on ISO-week means of the date means (lag 1 for h5, 2 for h10)."""
    by_date = pd.Series(vals).groupby(tt).mean()
    nd = len(by_date)
    sd = by_date.std(ddof=1) if nd > 1 else 0.0
    naive = float(by_date.mean() / (sd / np.sqrt(nd))) if nd > 1 and sd > 0 else None
    wk = pd.Series(by_date.values, index=[tuple(pd.Timestamp(days[t]).isocalendar()[:2]) for t in by_date.index])
    wk = wk.groupby(level=0).mean()
    return by_date, {"mean": float(by_date.mean()), "t_naive": naive, "t_NW": nw_t(by_date.values, h - 1),
                     "t_week_NW": nw_t(wk.values, WEEK_LAG[h]), "n_weeks": int(len(wk))}


def signal_forward(st):
    """Diag 3: BASE-held stock-days with a branch-A sell condition at close t; forward open(t+1) -> open(t+1+h).
    Overlapping h-session forwards make the plain date-cluster t too large: HAC t (NW lag h-1 on the date-mean series)
    and a week-mean NW t are reported next to it; 'significant' uses the HAC pair. The absolute forward after the
    signal (vs cash = 0) is reported too, since the overlay sells to cash."""
    book, k0, panel, days = st["book"], st["k0"], st["panel"], st["days"]
    o = panel.o
    T, m = st["T"], st["m"]
    held = st["in_tgt"]
    F = {}
    for h in (5, 10):
        f = np.full((T, m), np.nan)
        for t in range(T):
            a, b = k0 + t + 1, k0 + t + 1 + h
            if b < len(book.days):
                with np.errstate(divide="ignore", invalid="ignore"):
                    f[t] = o[b] / o[a] - 1
        F[h] = f
    sell_a = st["lib"][0]
    rows, stats = [], {}
    dd = np.asarray(days)
    for s in DIAG3:
        sig = sell_a[s][k0:] & held
        for t, i in zip(*np.nonzero(sig)):
            rows.append({"signal": s, "session": days[t], "symbol": book.ticker[panel.keys[i]],
                         "fwd5_open": F[5][t, i], "fwd10_open": F[10][t, i]})
        stats[s] = {}
        for w in ("Y26", "SEL", "CONF", "H2", "NOV"):
            a, b = O.WIN[w]
            inw = ((dd >= a) & (dd <= b))[:, None]
            rec = {}
            for h in (5, 10):
                f = F[h]
                ok = np.isfinite(f)
                ev = sig & inw & ok
                non = held & ~sell_a[s][k0:] & inw & ok
                base_i = np.array([f[non[:, i], i].mean() if non[:, i].any() else np.nan for i in range(m)])
                ex = f - base_i[None, :]
                use = ev & np.isfinite(base_i)[None, :]
                tt, ii = np.nonzero(use)
                exv = ex[tt, ii]
                if len(exv) == 0:
                    rec[f"h{h}"] = {"n_events": 0}
                    continue
                by_date = pd.Series(exv).groupby(tt).mean()
                nd = len(by_date)
                tstat = float(by_date.mean() / (by_date.std(ddof=1) / np.sqrt(nd))) if nd > 1 and by_date.std(ddof=1) > 0 else None
                _, hx = hac_block(days, tt, exv, h)
                absv = f[tt, ii]
                _, ha = hac_block(days, tt, absv, h)
                neg_sig = bool(hx["t_NW"] is not None and hx["t_week_NW"] is not None and
                               hx["t_NW"] <= -HAC_CRIT and hx["t_week_NW"] <= -HAC_CRIT)
                rec[f"h{h}"] = {"n_events": int(len(exv)), "n_dates": int(nd), "n_stocks": int(len(set(ii))),
                                "mean_excess": float(exv.mean()), "date_cluster_mean": float(by_date.mean()),
                                "date_cluster_t": tstat, "date_cluster_t_NW": hx["t_NW"],
                                "week_mean_t_NW": hx["t_week_NW"], "n_weeks": hx["n_weeks"],
                                "excess_negative_significant_HAC": neg_sig,
                                "signal_mean_fwd": float(absv.mean()),
                                "signal_abs_fwd_date_mean": ha["mean"], "signal_abs_fwd_t_NW": ha["t_NW"],
                                "signal_abs_fwd_share_positive": float((absv > 0).mean()),
                                "nonsignal_mean_fwd_same_stocks": float(np.nanmean(base_i[ii]))}
            stats[s][w] = rec
    return pd.DataFrame(rows), stats


DIAG3_KO = {"E20x10": "EMA20+10%", "E20x15": "EMA20+15%", "E20x20": "EMA20+20%", "RSI75": "RSI75", "RSI80": "RSI80",
            "R10u20": "10일+20%", "R10u30": "10일+30%", "W10x20": "주봉EMA10+20%"}


def diag3_conclusion(stats):
    """Data-driven reading of diag 3 per window: which signals have an HAC-significant negative excess at both
    horizons, and which still have a non-positive absolute forward (the only case where selling to cash helps)."""
    out = {"rule": f"HAC-significant = date-mean NW t <= -{HAC_CRIT} and week-mean NW t <= -{HAC_CRIT}; "
                   "'cash case' = signal-day absolute forward (vs cash) <= 0 at h5 or h10", "by_window": {}}
    for w in ("Y26", "SEL", "CONF", "H2", "NOV"):
        sig_both, sig_any, naive_any, cash_case, abs_rows = [], [], [], [], {}
        for s in DIAG3:
            r5, r10 = stats[s][w].get("h5", {}), stats[s][w].get("h10", {})
            if not r5.get("n_events") or not r10.get("n_events"):
                continue
            f5, f10 = r5["excess_negative_significant_HAC"], r10["excess_negative_significant_HAC"]
            if f5 and f10:
                sig_both.append(s)
            if f5 or f10:
                sig_any.append(s)
            if any(r.get("date_cluster_t") is not None and r["date_cluster_t"] <= -HAC_CRIT for r in (r5, r10)):
                naive_any.append(s)
            a5, a10 = r5["signal_mean_fwd"], r10["signal_mean_fwd"]
            abs_rows[s] = {"abs_fwd5": a5, "abs_fwd10": a10, "excess5": r5["mean_excess"], "excess10": r10["mean_excess"],
                           "n_events": r5["n_events"]}
            if a5 <= 0 or a10 <= 0:
                cash_case.append(s)
        out["by_window"][w] = {"naive_t_negative_significant_any_h": naive_any,
                               "HAC_negative_significant_both_h": sig_both, "HAC_negative_significant_any_h": sig_any,
                               "abs_fwd_nonpositive": cash_case, "abs_and_excess": abs_rows}
    s = out["by_window"]["SEL"]
    ko = lambda xs: "·".join(DIAG3_KO[x] for x in xs) if xs else "없음"
    pos = [x for x in s["abs_and_excess"] if x not in s["abs_fwd_nonpositive"]]
    out["text_ko"] = (
        f"1~8월(SEL): 과열 신호 뒤 5·10일 수익은 같은 종목의 다른 보유일보다 낮지만, 겹침 보정(HAC) 뒤 두 기간 모두 "
        f"유의한 음수는 {ko(s['HAC_negative_significant_both_h'])}뿐이다(보정 전 단순 t로는 "
        f"{ko(s['naive_t_negative_significant_any_h'])}). 신호 뒤 절대 수익(현금 대비)은 {ko(pos)}에서 5·10일 모두 양수라 "
        f"다른 보유일보다는 덜 오르지만 여전히 오른다. 현금으로 파는 근거는 {ko(s['abs_fwd_nonpositive'])}에만 약하게 있다. "
        "9월 이후(CONF)는 신호 건수가 적어 판단 근거가 약하다.")
    return out


def curve_window(days, curve, w, first_valid):
    a, b = O.WIN[w]
    d = np.asarray(days)
    idx = np.flatnonzero((d >= a) & (d <= b) & (np.arange(len(d)) >= first_valid))
    if len(idx) == 0:
        return None
    i0, i1 = idx[0], idx[-1]
    start = curve[i0 - 1] if i0 > 0 and np.isfinite(curve[i0 - 1]) else 1.0
    c = np.r_[start, curve[i0:i1 + 1]]
    return {"ret": float(c[-1] / c[0] - 1), "mdd": float((c / np.maximum.accumulate(c) - 1).min()),
            "from": days[i0], "to": days[i1]}


# ───────────────────────── main ─────────────────────────
def main():
    os.makedirs(OUT, exist_ok=True)
    book = load_book()
    st = setup(book)
    days, T, m, k0, panel = st["days"], st["T"], st["m"], st["k0"], st["panel"]
    base = st["base"]
    log("book", days[0], days[-1], T, "rebalances", int(st["reb"].sum()), "names", m)

    # ── BASE reproduction
    ref = pd.read_csv(os.path.join(REF, "equity_BASE.csv"))
    assert list(ref["session"]) == days
    rep = {}
    for col, tag, fld in (("open", "0bp", "value"), ("close", "0bp", "close"),
                          ("open_10bp", "10bp", "value"), ("close_10bp", "10bp", "close")):
        rep[col] = float(np.max(np.abs(ref[col].to_numpy() - base[tag][fld])))
    rep["invested"] = float(np.max(np.abs(ref["invested"].to_numpy() - base["0bp"]["invested"])))
    # zero-overlay batch path == engine BASE
    p0 = O.batch_path(st["r_on"], st["r_id"], st["reb"], st["tgt_vec"], st["Wb"], st["in_tgt"],
                      np.zeros((1, T, m), bool))
    for tag, c in COSTS.items():
        v, cl = O.price_path(p0, c)
        rep[f"batch_path_no_overlay_vs_engine_{tag}"] = float(max(np.max(np.abs(cl[0] - base[tag]["close"])),
                                                                  np.max(np.abs(v[0] - base[tag]["value"]))))
    log("BASE reproduction", rep)
    assert max(rep.values()) < 1e-9, rep

    # ── all configurations
    cfgs = O.configs()
    names = [c["name"] for c in cfgs]
    ix = {n: i for i, n in enumerate(names)}
    P = run_configs(st, cfgs, keep_W=True)
    sells, buys = O.events(P["Z"], st["in_tgt"])
    log("configs simulated", len(cfgs))

    # engine.simulate cross-check on representative rows
    vchk = {}
    for n in dict.fromkeys([USER_DEFAULT] + REPRESENTATIVE + [names[0], names[300], names[611], names[650], names[-1]]):
        j = ix[n]
        s = E.simulate(book, panel, trade_targets(st, P, j), k0, cost=0.001)
        vchk[n] = float(max(np.max(np.abs(s["close"] - P["close_10bp"][j])), np.max(np.abs(s["value"] - P["value_10bp"][j]))))
    log("engine check", max(vchk.values()))
    assert max(vchk.values()) < 1e-9, vchk

    # ── metrics (all configs x costs x windows) + same-exposure control
    base_inv = base["0bp"]["invested"]
    base_invc = base["0bp"]["invested_close"]
    M, BM, CTL = {}, {}, {}
    for tag in COSTS:
        b = base[tag]
        ctl = O.control(b["value"], b["close"], base_inv, base_invc, P["inv"], P["inv_close"])
        CTL[tag] = ctl
        M[tag] = metrics_block(days, P["close_" + tag], P["inv"], sells, buys, ctl)
        BM[tag] = {w: {"ret": float(O.win_ret(days, b["close"], w)), "mdd": float(O.win_mdd(days, b["close"], w)[0]),
                       "avg_invested": float(O.win_mean(days, b["invested"], w)[0])} for w in WINS}

    def mt(n, w, tag=BASIS, f="ret"):
        return float(M[tag][w][f][ix[n]])

    # ── selection on SEL (basis 0bp; 10bp/25bp selection kept as sensitivity)
    def select(tag):
        s_ = M[tag]["SEL"]
        o_ = np.argsort(-s_["ret"], kind="stable")
        cal_ = s_["ret"] / np.abs(np.where(s_["mdd"] < 0, s_["mdd"], np.nan))
        b_rows_ = [i for i, c in enumerate(cfgs) if c["branch"] == "B"]
        return {"order": o_, "final": names[o_[0]], "calmar": cal_, "cal1": names[int(np.nanargmax(cal_))],
                "b1": names[max(b_rows_, key=lambda i: (s_["ret"][i], -i))], "top10": [names[i] for i in o_[:10]]}

    SELX = {tag: select(tag) for tag in COSTS}
    sel = M[BASIS]["SEL"]
    order, final, calmar = SELX[BASIS]["order"], SELX[BASIS]["final"], SELX[BASIS]["calmar"]
    cal1, b1, top10 = SELX[BASIS]["cal1"], SELX[BASIS]["b1"], SELX[BASIS]["top10"]
    log("finalist", final, "calmar#1", cal1, "B#1", b1, "| 10bp finalist", SELX["10bp"]["final"])

    def c1_vec(tag):
        fc_, fq_ = M[tag]["CONF"], M[tag]["Q"]
        return ((fc_["ret"] > BM[tag]["CONF"]["ret"] + TOL) & (fc_["ret"] > fc_["ctl_ret"] + TOL) &
                (fq_["ret"] > BM[tag]["Q"]["ret"] + TOL) & (fq_["ret"] > fq_["ctl_ret"] + TOL))

    C1 = {tag: c1_vec(tag) for tag in COSTS}
    SELGE = {tag: M[tag]["SEL"]["ret"] >= BM[tag]["SEL"]["ret"] - TOL for tag in COSTS}

    # ── grid.csv (basis 0bp; ret columns at 10bp/25bp as sensitivity)
    rows = []
    for j, c in enumerate(cfgs):
        r = {k: c[k] for k in ("name", "branch", "sell", "buy", "mode", "sell_family", "buy_family")}
        r["cost_basis"] = BASIS
        for w in WINS:
            r[f"{w}_ret"] = M[BASIS][w]["ret"][j]
            r[f"{w}_mdd"] = M[BASIS][w]["mdd"][j]
            r[f"{w}_avg_inv"] = M[BASIS][w]["avg_invested"][j]
            r[f"{w}_sells"] = int(M[BASIS][w]["sells"][j])
            r[f"{w}_ctl_ret"] = M[BASIS][w]["ctl_ret"][j]
        for tag in SENS:
            for w in RT_WINS:
                r[f"{w}_ret_{tag}"] = M[tag][w]["ret"][j]
        r["SEL_calmar"] = calmar[j]
        r["c1"] = bool(C1[BASIS][j])
        r["restores"] = int(P["n_restore"][j])
        r["restores_scaled"] = int(P["n_restore_scaled"][j])
        rows.append(r)
    grid = pd.DataFrame(rows)
    grid.to_csv(os.path.join(OUT, "grid.csv"), index=False, float_format="%.6f")

    # ── grid overview (basis; share_beat at 10bp as sensitivity)
    def overview(tag):
        o_ = {"share_beat_BASE": {}, "share_beat_same_exposure": {}, "share_beat_both": {}, "all_configs": {},
              "median_excess_by_group": {}}
        for w in RT_WINS + ("H2B",):
            r = M[tag][w]["ret"]
            ctl_ = M[tag][w]["ctl_ret"]
            o_["share_beat_BASE"][w] = float((r > BM[tag][w]["ret"] + TOL).mean())
            o_["share_beat_same_exposure"][w] = float((r > ctl_ + TOL).mean())
            o_["share_beat_both"][w] = float(((r > BM[tag][w]["ret"] + TOL) & (r > ctl_ + TOL)).mean())
            ex_b, ex_c, expo = r - BM[tag][w]["ret"], r - ctl_, ctl_ - BM[tag][w]["ret"]
            o_["all_configs"][w] = {"median_excess_vs_BASE": float(np.median(ex_b)),
                                    "median_excess_vs_same_exposure": float(np.median(ex_c)),
                                    "median_exposure_effect_ctl_minus_BASE": float(np.median(expo)),
                                    "mean_excess_vs_BASE": float(ex_b.mean()),
                                    "mean_exposure_effect_ctl_minus_BASE": float(expo.mean()),
                                    "median_avg_invested": float(np.median(M[tag][w]["avg_invested"])),
                                    "BASE_avg_invested": BM[tag][w]["avg_invested"]}
        for key in ("branch", "sell_family", "buy_family", "mode"):
            g = {}
            for val in sorted(set(c[key] for c in cfgs)):
                sel_i = [i for i, c in enumerate(cfgs) if c[key] == val]
                g[val] = {"n": len(sel_i)}
                for w in RT_WINS + ("H2B",):
                    ex = M[tag][w]["ret"][sel_i] - BM[tag][w]["ret"]
                    exc = M[tag][w]["ret"][sel_i] - M[tag][w]["ctl_ret"][sel_i]
                    g[val][w] = {"median_excess_vs_BASE": float(np.median(ex)),
                                 "median_excess_vs_same_exposure": float(np.median(exc)),
                                 "median_avg_invested": float(np.median(M[tag][w]["avg_invested"][sel_i])),
                                 "median_sells": float(np.median(M[tag][w]["sells"][sel_i])),
                                 "share_beat_BASE": float((ex > TOL).mean())}
            o_["median_excess_by_group"][key] = g
        return o_

    ov = overview(BASIS)
    ov["cost_basis"] = BASIS
    ov["sensitivity_10bp"] = {k: v for k, v in overview("10bp").items() if k != "median_excess_by_group"}
    log("grid overview", {w: round(v, 3) for w, v in ov["share_beat_BASE"].items()})

    # ── random timing control: two nulls, 200 seeds each
    #   week  (main, BRIEF wording): re-placed inside the same weekly holding period (between rebalances)
    #   spell (first run, kept):     re-placed inside the same continuous BASE holding spell
    week_cuts = [int(t) for t in np.flatnonzero(st["reb"])]
    KEY_EXTRA = ["A_BB2.0_E10y0_R1", "A_BB2.0_E5y3_R1", "A_RSI80_E5y0_R1"]
    cand = list(dict.fromkeys(top10 + [cal1, USER_DEFAULT, b1]))
    mc_set = [names[j] for j in np.flatnonzero(C1[BASIS] & SELGE[BASIS])]
    sens_need = [SELX["10bp"]["final"]] + [names[j] for j in np.flatnonzero(C1["10bp"] & SELGE["10bp"])]
    rt_names = list(dict.fromkeys(cand + mc_set + KEY_EXTRA + sens_need))
    rt, rt_week, rt_stats, rt_cache = {}, {}, {}, {}
    seeds = list(range(N_SEEDS))
    for n in rt_names:
        j = ix[n]
        Zc = P["Z"][j]
        hkey = Zc.tobytes()
        if hkey not in rt_cache:
            res_ = {}
            for lab, cuts in (("week", week_cuts), ("spell", [])):
                Zr, pst = random_split_masks(Zc, st["in_tgt"], cuts, seeds)
                pst["same_zero_name_days_all_seeds"] = bool((Zr.sum((1, 2)) == Zc.sum()).all())
                if lab == "week":  # per-name, per-week cash days preserved exactly
                    bd = week_cuts + [T]
                    ok = all(np.array_equal(Zr[:, a:b_].sum(1), np.broadcast_to(Zc[a:b_].sum(0), (len(seeds), m)))
                             for a, b_ in zip(bd[:-1], bd[1:]))
                    pst["same_zero_days_per_name_week_all_seeds"] = bool(ok)
                    assert ok
                else:
                    Zo, _ = O.random_masks(Zc, st["in_tgt"], seeds)
                    pst["identical_to_overlay_random_masks"] = bool(np.array_equal(Zo, Zr))
                    assert pst["identical_to_overlay_random_masks"]
                pr = O.batch_path(st["r_on"], st["r_id"], st["reb"], st["tgt_vec"], st["Wb"], st["in_tgt"], Zr)
                inv_m = {w: float(O.win_mean(days, pr["inv"], w).mean()) for w in RT_WINS}
                cl_ = {tag: O.price_path(pr, COSTS[tag])[1] for tag in COSTS}
                res_[lab] = (pst, inv_m, {tag: {w: O.win_ret(days, cl_[tag], w) for w in RT_WINS} for tag in COSTS})
            rt_cache[hkey] = res_
        res_ = rt_cache[hkey]
        for lab, dest in (("spell", rt), ("week", rt_week)):
            pst, inv_m, arrs = res_[lab]
            rec = {}
            for tag in COSTS:
                rec[tag] = {}
                for w in RT_WINS:
                    arr = arrs[tag][w]
                    real = mt(n, w, tag)
                    rec[tag][w] = {"real": real, "percentile": pct(real, arr), "rand_p50": float(np.median(arr)),
                                   "rand_p10": float(np.percentile(arr, 10)), "rand_p90": float(np.percentile(arr, 90)),
                                   "real_avg_invested": mt(n, w, tag, "avg_invested"),
                                   "rand_avg_invested_mean": inv_m[w]}
            dest[n] = rec
        rt_stats[n] = {"week": res_["week"][0], "spell": res_["spell"][0]}
        log("random", n, "week", {w: round(rt_week[n][BASIS][w]["percentile"], 1) for w in RT_WINS},
            "spell", {w: round(rt[n][BASIS][w]["percentile"], 1) for w in RT_WINS})

    # ── diag 3
    sf, sf_stats = signal_forward(st)
    sf.to_csv(os.path.join(OUT, "signal_forward.csv"), index=False, float_format="%.6f")
    log("signal forward", {s: (sf_stats[s]["Y26"]["h5"].get("mean_excess"), sf_stats[s]["Y26"]["h5"].get("n_events"))
                           for s in DIAG3})
    sf_concl = diag3_conclusion(sf_stats)
    log("diag3 conclusion", sf_concl["text_ko"])

    # ── single-row helpers (B=1 paths, W kept)
    def single(n, stx=st, cfg_lookup=None):
        c = cfgs[ix[n]]
        p = run_configs(stx, [c], keep_W=True)
        return p

    def var_of(p, tag="10bp"):
        return {"close": p["close_" + tag][0], "value": p["value_" + tag][0], "W": p["W"][0]}

    singles = {n: single(n) for n in dict.fromkeys([final, cal1, USER_DEFAULT, b1] + REPRESENTATIVE)}
    for n, p in singles.items():
        assert np.max(np.abs(p["close_10bp"][0] - P["close_10bp"][ix[n]])) < 1e-9

    # ── diag 4 concentration (basis 0bp; 10bp kept as sensitivity for the CONF window)
    def var_row(j, tag):
        return {"close": P["close_" + tag][j], "value": P["value_" + tag][j], "W": P["W"][j]}

    conc, conc_sens = {}, {}
    conc_names = list(dict.fromkeys([final, cal1, USER_DEFAULT, b1] + KEY_EXTRA))
    for n in conc_names:
        j = ix[n]
        conc[n] = {w: concentration(st, P["Z"][j], var_row(j, BASIS), w, cost=COSTS[BASIS])
                   for w in ("CONF", "Q", "SEL", "H2", "NOV")}
        conc_sens[n] = {"10bp": {w: concentration(st, P["Z"][j], var_row(j, "10bp"), w, cost=COSTS["10bp"])
                                 for w in ("CONF", "SEL")}}
    log("concentration", {n: (round(v["CONF"]["excess"], 4), round(v["CONF"]["excess_without_top3_weeks"], 4),
                              round(v["CONF"]["excess_without_top_contributor"], 4)) for n, v in conc.items()})

    # ── diag 5 rolling forward over all 696
    roll, roll_curves = {}, {}
    for tag in ("10bp", "0bp"):
        sims = {(n, tag): {"close": P["close_" + tag][j], "W": P["W"][j]} for j, n in enumerate(names)}
        for lb in (1, 3):
            curve, picks, fi = R.rolling(days, sims, names, tag, lb)
            bc = base[tag]["close"]
            res = {"picks": picks}
            for w in ("Y26", "H2", "H2A", "H2B", "CONF", "Q", "NOV", "JUL", "OCTNOV"):
                res[w] = curve_window(days, curve, w, fi)
                res["BASE_" + w] = curve_window(days, bc, w, fi)
            roll[f"{tag}_trail{lb}m"] = res
            roll_curves[(tag, lb)] = curve
    def h2_forward(tag):
        h2a, h2b = M[tag]["H2A"]["ret"], M[tag]["H2B"]["ret"]
        oa = np.argsort(-h2a, kind="stable")
        rank_b = (-h2b).argsort(kind="stable").argsort()
        return {"cost": tag, "H2A_best": names[oa[0]], "H2A_best_H2A": float(h2a[oa[0]]), "H2A_best_H2B": float(h2b[oa[0]]),
                "H2A_best_H2B_rank_of_696": int(rank_b[oa[0]] + 1), "BASE_H2A": BM[tag]["H2A"]["ret"],
                "BASE_H2B": BM[tag]["H2B"]["ret"],
                "H2A_top10_H2B": [(names[i], float(h2a[i]), float(h2b[i])) for i in oa[:10]],
                "H2A_top10_H2B_median": float(np.median(h2b[oa[:10]])),
                "H2A_top10_beat_BASE_in_H2B": int((h2b[oa[:10]] > BM[tag]["H2B"]["ret"] + TOL).sum()),
                "rank_corr_H2A_H2B_spearman": float(pd.Series(h2a).rank().corr(pd.Series(h2b).rank()))}

    h2fwd = h2_forward(BASIS)
    h2fwd["sensitivity_10bp"] = h2_forward("10bp")
    log("rolling", {k: (round(v["H2"]["ret"], 4), round(v["BASE_H2"]["ret"], 4)) for k, v in roll.items()}, "H2A->H2B", h2fwd["H2A_best"], h2fwd["H2A_best_H2B"])

    # ── diag 6 switch path
    bsk = pd.read_csv(SP.BASKETS).query("recipe == 'balance' and size == 'published'")
    basket_syms = {x for e in bsk.executable.dropna() for x in e.split("|")}
    sdays, syms, so, sc = SP.panel(book, k0, basket_syms)
    assert list(sdays) == days
    loc = {x: i for i, x in enumerate(syms)}
    gate = SP.soxx_gate(book, k0)
    alt_plans = SP.basket_plans(sdays, loc)

    def vec_plan(targets):
        out = {}
        for k, t in targets.items():
            wv = np.zeros(len(syms))
            for key, x in t.items():
                wv[loc[book.ticker[key]]] += x
            out[k - k0] = wv
        return out

    sw_eq, sw = {}, {}
    sched = SP.switched_targets(sdays, so, vec_plan(st["targets"]), alt_plans, gate)
    for tag in COSTS:
        sw_eq[("BASE", tag)] = SP.price(sdays, so, sc, sched, COSTS[tag])
        sw.setdefault("BASE", {})[tag] = {w: {"ret": float(O.win_ret(days, sw_eq[("BASE", tag)]["close"], w)),
                                               "mdd": float(O.win_mdd(days, sw_eq[("BASE", tag)]["close"], w)[0])} for w in WINS}
    sref = pd.read_csv(os.path.join(REF, "equity_switch_BASE.csv"))
    sw_rep = {"close": float(np.max(np.abs(sref["close"].to_numpy() - sw_eq[("BASE", "0bp")]["close"]))),
              "close_10bp": float(np.max(np.abs(sref["close_10bp"].to_numpy() - sw_eq[("BASE", "10bp")]["close"])))}
    log("switch BASE reproduction", sw_rep)
    assert max(sw_rep.values()) < 1e-9, sw_rep

    # FINVIZ basket overlay inputs: basket plan path (own drift), signals on the switch panel
    with np.errstate(divide="ignore", invalid="ignore"):
        s_ron = np.zeros_like(so)
        s_ron[1:] = np.where(np.isfinite(so[1:]) & np.isfinite(so[:-1]) & (so[:-1] > 0), so[1:] / so[:-1] - 1, 0)
        s_rid = np.where(np.isfinite(so) & np.isfinite(sc) & (so > 0) & (sc > 0), sc / so - 1, 0)
    ms = len(syms)
    a_reb = np.zeros(T, bool)
    a_tgt = np.zeros((T, ms))
    a_in = np.zeros((T, ms), bool)
    cur = np.zeros(ms)
    for t in range(T):
        if t in alt_plans:
            a_reb[t] = True
            cur = alt_plans[t]
            a_tgt[t] = cur
        a_in[t] = cur > 0
    pa0 = O.batch_path(s_ron, s_rid, a_reb, a_tgt, np.zeros((T, ms)), a_in, np.zeros((1, T, ms), bool), keep_W=True)
    a_Wb = pa0["W"][0]
    xc = pd.read_csv(os.path.join(SP.EXTRA, "close.csv"), index_col=0)
    xc.index = pd.to_datetime(xc.index).strftime("%Y-%m-%d")
    s_close = pd.DataFrame({s: (book.cls[s] if s in book.cls.columns else xc[s]).reindex(book.days) for s in syms})
    s_lib = O.signal_library(O.indicator_panel(s_close, book.days))
    a_warm = {s: str(s_close[s].first_valid_index()) for s in syms if s not in book.cls.columns}

    def alt_overlay(cfg):
        sl = slice(k0, None)
        s_, b_ = O.config_signals(cfg, s_lib, sl)
        Z = O.zero_mask(a_in, a_reb, s_[None], b_[None], np.array([cfg["mode"] == "R1"]))
        p = O.batch_path(s_ron, s_rid, a_reb, a_tgt, a_Wb, a_in, Z, keep_W=True)
        plan = {int(t): p["W"][0, t].copy() for t in np.flatnonzero(p["trade"][0])}
        se, bu = O.events(Z, a_in)
        return plan, int(se.sum()), int(bu.sum())

    # sanity: FINVIZ overlay machinery without signals reproduces the plain basket schedule
    plan_chk = {int(t): pa0["W"][0, t].copy() for t in np.flatnonzero(pa0["trade"][0])}
    chk = SP.price(sdays, so, sc, SP.switched_targets(sdays, so, vec_plan(st["targets"]), plan_chk, gate), 0.001)
    sw_rep["finviz_no_overlay_close_10bp"] = float(np.max(np.abs(chk["close"] - sw_eq[("BASE", "10bp")]["close"])))
    assert sw_rep["finviz_no_overlay_close_10bp"] < 1e-9, sw_rep
    sw_counts = {}
    for n in dict.fromkeys([final, USER_DEFAULT, cal1, b1]):
        p = singles[n]
        plan7 = vec_plan(trade_targets(st, p, 0))
        planF, fse, fbu = alt_overlay(cfgs[ix[n]])
        for label, alt in (("7only", alt_plans), ("7+finviz", planF)):
            sched = SP.switched_targets(sdays, so, plan7, alt, gate)
            for tag in COSTS:
                sm = SP.price(sdays, so, sc, sched, COSTS[tag])
                sw_eq[(f"{n}|{label}", tag)] = sm
                sw.setdefault(f"{n}|{label}", {})[tag] = {w: {"ret": float(O.win_ret(days, sm["close"], w)),
                                                               "mdd": float(O.win_mdd(days, sm["close"], w)[0])}
                                                           for w in WINS}
        sw_counts[n] = {"finviz_basket_sells": fse, "finviz_basket_buys": fbu}
    log("switch", {k: round(v[BASIS]["H2"]["ret"], 4) for k, v in sw.items()})

    # ── diag 7 look-ahead
    pb = E.perturbed_book(book, after="2026-09-01")
    pst_ = setup(pb)
    cut_day = "2026-09-01"
    cut = days.index(cut_day)
    la = {"cut_day": cut_day, "checked": []}
    same_dec = all(pst_["targets"].get(k) == st["targets"][k] for k in st["targets"] if book.days[k] < cut_day)
    for n in dict.fromkeys([final, cal1, USER_DEFAULT, b1] + REPRESENTATIVE):
        p0_ = singles[n]
        p1_ = run_configs(pst_, [cfgs[ix[n]]], keep_W=True)
        tb = [t for t in range(cut) if p0_["trade"][0, t]]
        rec = {"config": n, "base_decisions_before_identical": bool(same_dec),
               "zero_mask_before_identical": bool(np.array_equal(p0_["Z"][0, :cut], p1_["Z"][0, :cut])),
               "trades_before_identical": bool(np.array_equal(p0_["trade"][0, :cut], p1_["trade"][0, :cut]) and
                                               all(np.array_equal(p0_["W"][0, t], p1_["W"][0, t]) for t in tb)),
               "equity_before_identical": bool(all(np.array_equal(p0_["close_" + tg][0, :cut], p1_["close_" + tg][0, :cut])
                                                   for tg in COSTS)),
               "n_trade_days_before": len(tb),
               "zero_mask_after_changed": bool(not np.array_equal(p0_["Z"][0, cut:], p1_["Z"][0, cut:]))}
        la["checked"].append(rec)
    la["all_identical"] = all(r["base_decisions_before_identical"] and r["zero_mask_before_identical"] and
                              r["trades_before_identical"] and r["equity_before_identical"] for r in la["checked"])
    log("look-ahead", la["all_identical"])

    # ── verdict (basis 0bp; c2 on the per-week null). The same verdict at 10bp is kept as sensitivity.
    def conc_at(n, tag, w="CONF"):
        if tag == BASIS and n in conc:
            return conc[n][w]
        j = ix[n]
        return concentration(st, P["Z"][j], var_row(j, tag), w, cost=COSTS[tag])

    def tests(n, tag):
        j = ix[n]
        cc = conc_at(n, tag)
        pw, ps = rt_week[n][tag]["CONF"]["percentile"], rt[n][tag]["CONF"]["percentile"]
        return {"c1": bool(C1[tag][j]), "c2": bool(pw >= 90), "c3": bool(cc["excess"] > TOL and
                                                                       cc["excess_without_top3_weeks"] > TOL and
                                                                       cc["excess_without_top_contributor"] > TOL),
                "CONF_random_percentile_week": pw, "CONF_random_percentile_spell": ps,
                "c2_spell_reference": bool(ps >= 90),
                "SEL": mt(n, "SEL", tag), "CONF": mt(n, "CONF", tag), "CONF_ctl": mt(n, "CONF", tag, "ctl_ret"),
                "Q": mt(n, "Q", tag), "Q_ctl": mt(n, "Q", tag, "ctl_ret"), "NOV": mt(n, "NOV", tag),
                "NOV_ctl": mt(n, "NOV", tag, "ctl_ret"),
                "CONF_excess": cc["excess"], "CONF_excess_without_top3_weeks": cc["excess_without_top3_weeks"],
                "CONF_top_contributor": cc["top_contributor"],
                "CONF_excess_without_top_contributor": cc["excess_without_top_contributor"]}

    def verdict_at(tag):
        fin = SELX[tag]["final"]
        tt = tests(fin, tag)
        c4_ = bool(all(roll[f"{tag}_trail{lb}m"]["H2"]["ret"] > roll[f"{tag}_trail{lb}m"]["BASE_H2"]["ret"] + TOL
                       for lb in (1, 3)))
        lab = "채택 후보" if (tt["c1"] and tt["c2"] and tt["c3"] and c4_) else ("관찰 후보" if (tt["c1"] and tt["c2"]) else "기각")
        return {"cost": tag, "c1": tt["c1"], "c2": tt["c2"], "c3": tt["c3"], "c4": c4_, "label": lab, "finalist": fin,
                "c2_null": "week (same weekly holding period between rebalances); spell percentile is reference",
                "evidence": {
                    "c1": {"final_CONF": tt["CONF"], "BASE_CONF": BM[tag]["CONF"]["ret"], "ctl_CONF": tt["CONF_ctl"],
                           "final_Q": tt["Q"], "BASE_Q": BM[tag]["Q"]["ret"], "ctl_Q": tt["Q_ctl"]},
                    "c2": {"CONF_random_percentile_week": tt["CONF_random_percentile_week"],
                           "CONF_random_percentile_spell": tt["CONF_random_percentile_spell"]},
                    "c3": {"excess": tt["CONF_excess"], "excess_without_top3_weeks": tt["CONF_excess_without_top3_weeks"],
                           "top_contributor": tt["CONF_top_contributor"],
                           "excess_without_top_contributor": tt["CONF_excess_without_top_contributor"]},
                    "c4": {f"trail{lb}m": {"H2": roll[f"{tag}_trail{lb}m"]["H2"]["ret"],
                                           "BASE_H2": roll[f"{tag}_trail{lb}m"]["BASE_H2"]["ret"]} for lb in (1, 3)}}}

    verdict = verdict_at(BASIS)
    verdict["cost_basis"] = COST_BASIS_TXT
    verdict_sens = {"10bp": verdict_at("10bp")}
    jf = ix[final]
    log("verdict", verdict)
    log("verdict 10bp", {k: verdict_sens["10bp"][k] for k in ("finalist", "c1", "c2", "c3", "c4", "label")})

    # reference rows (NOT the verdict): same tests c1-c3 for calmar #1, the user default, branch B #1 and key rows
    reference = {}
    for n in dict.fromkeys([cal1, USER_DEFAULT, b1] + KEY_EXTRA):
        reference[n] = {**tests(n, BASIS), "note": "reference only; the verdict is on the finalist (SEL return #1)"}
    log("reference", {n: (v["c1"], v["c2"], v["c3"]) for n, v in reference.items()})

    # multiple-comparison context for c1 (basis): how many of the 696 pass it, and the c2 (week null) / c3 tests for
    # every config that passes c1 with SEL >= BASE (200 seeds each, same concentration code)
    def multi_at(tag):
        c1_all = C1[tag]
        rows_ = {}
        for j in np.flatnonzero(c1_all & SELGE[tag]):
            n = names[j]
            tt = tests(n, tag)
            rows_[n] = {**{w: {"ret": mt(n, w, tag), "BASE": BM[tag][w]["ret"], "ctl_ret": mt(n, w, tag, "ctl_ret"),
                               "sells": int(mt(n, w, tag, "sells"))} for w in ("SEL", "CONF", "Q", "H2", "NOV")},
                        **{k: tt[k] for k in ("CONF_random_percentile_week", "CONF_random_percentile_spell", "c2",
                                              "c2_spell_reference", "CONF_excess", "CONF_excess_without_top3_weeks",
                                              "CONF_top_contributor", "CONF_excess_without_top_contributor", "c3")}}
        n_c1 = int(c1_all.sum())
        fail = [n for n, v in rows_.items() if not (v["c2"] and v["c3"])]
        books = {}
        for n, v in rows_.items():
            books.setdefault(P["Z"][ix[n]].tobytes(), []).append(n)
        txt = (f"①은 {n_c1}/{len(names)}개({100 * n_c1 / len(names):.1f}%)가 넘는 약한 조건이다(하락 구간에서 현금을 들면 "
               f"쉽게 넘는다). ①과 SEL ≥ BASE를 함께 넘는 설정은 {len(rows_)}개(서로 다른 판 {len(books)}개)다: "
               + "; ".join(f"{'·'.join(g)} SEL {100 * rows_[g[0]]['SEL']['ret']:+.1f}%, CONF 무작위 백분위 주 단위 "
                           f"{rows_[g[0]]['CONF_random_percentile_week']:.1f}/연속 구간 "
                           f"{rows_[g[0]]['CONF_random_percentile_spell']:.1f}, CONF 초과 "
                           f"{100 * rows_[g[0]]['CONF_excess']:+.2f}%p, 최고 3주 빼면 "
                           f"{100 * rows_[g[0]]['CONF_excess_without_top3_weeks']:+.2f}%p"
                           for g in books.values())
               + ". " + ("이들 모두 ②(주 단위 귀무)·③ 중 하나 이상에서 실패한다." if rows_ and len(fail) == len(rows_)
                         else f"②·③을 모두 넘는 것: {[n for n in rows_ if n not in fail]}."))
        return {"cost": tag, "n_configs": len(names), "n_pass_c1": n_c1, "share_pass_c1": n_c1 / len(names),
                "n_pass_c1_and_SEL_ge_BASE": len(rows_), "n_distinct_books": len(books),
                "pass_c1_and_SEL_ge_BASE": rows_, "all_fail_c2_or_c3": len(fail) == len(rows_), "text_ko": txt}

    multi_comp = multi_at(BASIS)
    multi_comp["sensitivity_10bp"] = {k: v for k, v in multi_at("10bp").items() if k != "pass_c1_and_SEL_ge_BASE"}
    mc_txt = multi_comp["text_ko"]
    verdict["evidence"]["multiple_comparison_c1"] = {k: multi_comp[k] for k in
                                                     ("n_configs", "n_pass_c1", "share_pass_c1",
                                                      "n_pass_c1_and_SEL_ge_BASE", "all_fail_c2_or_c3", "text_ko")}
    log("multiple comparison", mc_txt)

    # ── trades ledgers (weights are cost-free; the same at every cost)
    def ledger(n, write=True):
        p = singles[n]
        Z, W = p["Z"][0], p["W"][0]
        rows = []
        for t in range(1, T):
            r = st["r_on"][t]
            prev = W[t - 1]
            tot = prev @ (1 + r) + 1 - prev.sum()
            before = prev * (1 + r) / tot
            for i in range(m):
                a, b = Z[t - 1, i], Z[t, i]
                if a == b:
                    continue
                if b:
                    act = "sell_at_weekly_open" if st["reb"][t] else "sell"
                elif st["in_tgt"][t, i]:
                    if not st["reb"][t]:
                        act = "rebuy"
                    elif cfgs[ix[n]]["mode"] == "R1" and not p["S_buy"][0, t - 1, i]:
                        act = "rebuy_R1_weekly_reset"
                    else:
                        act = "rebuy_at_weekly_open"
                else:
                    act = "state_cleared_dropped_by_rule"
                rows.append({"session": days[t], "signal_close": days[t - 1], "symbol": book.ticker[panel.keys[i]],
                             "action": act, "weight_before": before[i], "weight_after": W[t, i],
                             "base_weight": st["Wb"][t, i], "reb_day": bool(st["reb"][t])})
        df = pd.DataFrame(rows, columns=["session", "signal_close", "symbol", "action", "weight_before", "weight_after",
                                         "base_weight", "reb_day"])
        if write:
            df.to_csv(os.path.join(OUT, f"trades_{n}.csv"), index=False, float_format="%.6f")
        return df

    led = {n: ledger(n) for n in dict.fromkeys([final, USER_DEFAULT])}

    def sells_in(df, w):
        a, b = O.WIN[w]
        x = df[df.action.str.startswith("sell") & (df.session >= a) & (df.session <= b)]
        return [f"{r.session} {r.symbol}" for r in x.itertuples()]

    # ── equity.csv (basis 0bp columns first; 10bp kept as sensitivity)
    eq = {"session": days, "BASE_close_0bp": base["0bp"]["close"], "BASE_close_10bp": base["10bp"]["close"]}
    for n, role in ((final, "final"), (USER_DEFAULT, "user_default"), (cal1, "sel_calmar1"), (b1, "branchB1")):
        j = ix[n]
        eq[f"{role}_close_0bp"] = P["close_0bp"][j]
        eq[f"{role}_close_10bp"] = P["close_10bp"][j]
        eq[f"{role}_same_exposure_close_0bp"] = CTL["0bp"][j]
        eq[f"{role}_same_exposure_close_10bp"] = CTL["10bp"][j]
        eq[f"{role}_invested"] = P["inv"][j]
    for lb in (1, 3):
        for tag in ("0bp", "10bp"):
            eq[f"rolling_trail{lb}m_close_{tag}"] = roll_curves[(tag, lb)]
    for tag in ("0bp", "10bp"):
        eq[f"switch_BASE_close_{tag}"] = sw_eq[("BASE", tag)]["close"]
        for n, role in ((final, "final"), (USER_DEFAULT, "user_default")):
            for label in ("7only", "7+finviz"):
                eq[f"switch_{role}_{label}_close_{tag}"] = sw_eq[(f"{n}|{label}", tag)]["close"]
    pd.DataFrame(eq).to_csv(os.path.join(OUT, "equity.csv"), index=False, float_format="%.10f")
    eq_roles = {"final": final, "user_default": USER_DEFAULT, "sel_calmar1": cal1, "branchB1": b1}

    # ── key table (basis 0bp; 10bp return as sensitivity in the same row)
    KT_W = ("Y26", "SEL", "CONF", "Q", "H2", "H2B", "NOV", "JUL")
    key_names = list(dict.fromkeys([final, cal1, USER_DEFAULT, b1] + KEY_EXTRA + REPRESENTATIVE))
    key_table = {"BASE": {w: {"ret": r1(BM[BASIS][w]["ret"]), "mdd": r1(BM[BASIS][w]["mdd"]),
                              "avg_inv": r1(BM[BASIS][w]["avg_invested"]), "ret_10bp": r1(BM["10bp"][w]["ret"])}
                          for w in KT_W}}
    for n in key_names:
        key_table[n] = {w: {"ret": r1(mt(n, w)), "mdd": r1(mt(n, w, f="mdd")), "avg_inv": r1(mt(n, w, f="avg_invested")),
                            "sells": int(mt(n, w, f="sells")), "ctl_ret": r1(mt(n, w, f="ctl_ret")),
                            "ret_10bp": r1(mt(n, w, "10bp"))} for w in KT_W}
    key_roles = {"final": final, "sel_calmar1": cal1, "user_default": USER_DEFAULT, "branchB1": b1}

    cost_sens = {n: {tag: {w: r1(mt(n, w, tag)) for w in ("Y26", "SEL", "CONF", "Q", "H2", "NOV")} for tag in COSTS}
                 for n in dict.fromkeys([final, USER_DEFAULT, cal1, b1] + KEY_EXTRA)}
    cost_sens["BASE"] = {tag: {w: r1(BM[tag][w]["ret"]) for w in ("Y26", "SEL", "CONF", "Q", "H2", "NOV")} for tag in COSTS}

    # ── user default block (reference row fixed before results)
    U = USER_DEFAULT
    cu = conc[U]
    user_default = {
        "name": U, "rule": "daily close >= EMA20 x 1.15 -> sell; close <= EMA20 -> rebuy; R2 (fixed before results)",
        "by_window": {w: {"ret": mt(U, w), "BASE": BM[BASIS][w]["ret"], "ctl_ret": mt(U, w, f="ctl_ret"),
                          "avg_invested": mt(U, w, f="avg_invested"), "BASE_avg_invested": BM[BASIS][w]["avg_invested"],
                          "sells": int(mt(U, w, f="sells")), "ret_10bp": mt(U, w, "10bp"),
                          "BASE_10bp": BM["10bp"][w]["ret"]} for w in KT_W},
        "random_percentile_week": {w: rt_week[U][BASIS][w]["percentile"] for w in RT_WINS},
        "random_percentile_spell": {w: rt[U][BASIS][w]["percentile"] for w in RT_WINS},
        "concentration": {w: {k: cu[w][k] for k in ("excess", "excess_without_top3_weeks", "top3_weeks",
                                                      "top_contributor", "excess_without_top_contributor")}
                          for w in ("CONF", "Q", "NOV", "SEL")},
        "sells_CONF": sells_in(led[U], "CONF"), "sells_SEL_count": len(sells_in(led[U], "SEL")),
        "switch_path": {lab: {w: sw[f"{U}|{lab}"][BASIS][w]["ret"] for w in ("Y26", "SEL", "CONF", "Q", "H2", "NOV")}
                        for lab in ("7only", "7+finviz")},
        "switch_path_BASE": {w: sw["BASE"][BASIS][w]["ret"] for w in ("Y26", "SEL", "CONF", "Q", "H2", "NOV")},
        "tests": reference[U]}

    # ── conclusion sentences (basis 0bp)
    def p1(x):
        return f"{100 * x:+.1f}%"

    def pp(x):
        return f"{100 * x:+.1f}%p"

    fs = {w: int(mt(final, w, f="sells")) for w in ("SEL", "CONF", "Q", "NOV")}
    fsel = conc[final]["SEL"]
    same_book_after = fs["CONF"] == 0 and abs(mt(final, "CONF") - BM[BASIS]["CONF"]["ret"]) < 1e-9
    s_final = (f"최종 후보 {final}(SEL 수익 1위, 0bp)는 "
               + (f"9월 이후 매도 {fs['CONF']}건이라 CONF·Q·NOV에서 BASE와 같은 판이다(CONF {p1(mt(final, 'CONF'))} = "
                  f"BASE {p1(BM[BASIS]['CONF']['ret'])}) → ①·③ 불충족, 기각. "
                  if same_book_after else
                  f"CONF {p1(mt(final, 'CONF'))} 대 BASE {p1(BM[BASIS]['CONF']['ret'])}, 판정 {verdict['label']}. ")
               + f"SEL 우위 {pp(fsel['excess'])}는 매도 {fs['SEL']}건에서 나왔고, 최고 3주를 빼면 "
                 f"{pp(fsel['excess_without_top3_weeks'])}다.")
    ub = user_default["by_window"]

    def cmpw(w):
        d = ub[w]
        return (f"{w} {p1(d['ret'])} 대 BASE {p1(d['BASE'])}·같은 노출 {p1(d['ctl_ret'])}"
                f"(무작위 주 단위 {user_default['random_percentile_week'].get(w, float('nan')):.1f})")

    beat_conf = ub["CONF"]["ret"] > ub["CONF"]["BASE"] + TOL and ub["CONF"]["ret"] > ub["CONF"]["ctl_ret"] + TOL
    s_user = (f"미리 고정한 사용자 기본안 {U}는 9월 이후 하락장(CONF)에서 "
              + ("BASE·같은 노출 대조를 이겼고" if beat_conf else "BASE·같은 노출 대조를 다 이기지는 못했고")
              + f"({cmpw('CONF')}, 연속 구간 귀무 {user_default['random_percentile_spell']['CONF']:.1f}), "
              f"1~8월 상승장(SEL)에서는 {p1(ub['SEL']['ret'])} 대 BASE {p1(ub['SEL']['BASE'])}로 "
              f"{pp(ub['SEL']['ret'] - ub['SEL']['BASE'])} 잃었다(장세에 따라 갈림, 2026 전체 Y26 {p1(ub['Y26']['ret'])} 대 "
              f"BASE {p1(ub['Y26']['BASE'])}). 최근 분기: {cmpw('Q')}. 11월 이후: {cmpw('NOV')}. "
              f"CONF 초과는 최고 3주를 빼면 {pp(cu['CONF']['excess_without_top3_weeks'])}, 기여 1위 "
              f"{cu['CONF']['top_contributor']}를 빼면 {pp(cu['CONF']['excess_without_top_contributor'])}.")
    ga = ov["all_configs"]

    def gw(w):
        g = ga[w]
        return (f"{w} 대 BASE 중앙값 {pp(g['median_excess_vs_BASE'])}, 노출 효과(같은 노출 대조 − BASE) 중앙값 "
                f"{pp(g['median_exposure_effect_ctl_minus_BASE'])}, 같은 노출 대조 대비 중앙값 "
                f"{pp(g['median_excess_vs_same_exposure'])}")

    s_grid = (f"격자 696개 중앙값 기준으로는 9월 이후 이득 대부분이 노출 효과다: {gw('CONF')}; {gw('Q')}; {gw('NOV')}. "
              f"1~8월은 {gw('SEL')}.")
    conclusion = {"cost_basis": COST_BASIS_TXT, "finalist_ko": s_final, "user_default_ko": s_user, "grid_ko": s_grid,
                  "verdict_label": verdict["label"],
                  "recent": {"Q": {n: {"ret": mt(n, "Q"), "ctl": mt(n, "Q", f="ctl_ret")} for n in key_roles.values()},
                             "NOV": {n: {"ret": mt(n, "NOV"), "ctl": mt(n, "NOV", f="ctl_ret")} for n in key_roles.values()},
                             "BASE_Q": BM[BASIS]["Q"]["ret"], "BASE_NOV": BM[BASIS]["NOV"]["ret"]}}
    log("conclusion", s_final, "|", s_user, "|", s_grid)

    # compact all-config metrics
    fields = ["ret", "mdd", "avg_invested", "sells", "buys", "ctl_ret", "ctl_mdd"]
    allm = {}
    for j, n in enumerate(names):
        allm[n] = {tag: {w: [round(float(M[tag][w][f][j]), 6) for f in fields] for w in WINS} for tag in COSTS}

    n_rt_books = len(rt_cache)
    scope = {"cost_basis": BASIS, "configs": len(cfgs), "branch_A": 612, "branch_B": 84, "costs": list(COSTS),
             "sims_config_x_cost": len(cfgs) * 3, "windows": WINS, "sessions": T, "rebalances": int(st["reb"].sum()),
             "names_in_book": m,
             "random_timing_candidates_core": len(cand), "random_timing_candidates_all": len(rt_names),
             "random_timing_candidates_list": rt_names, "random_timing_distinct_books": n_rt_books,
             "random_nulls": ["week (main)", "spell (reference)"], "random_seeds": N_SEEDS,
             "random_books": n_rt_books * N_SEEDS * 2,
             "total_overlay_sells_all_configs_Y26": int(sells.sum()), "total_overlay_buys_all_configs_Y26": int(buys.sum()),
             "finalist_sells_Y26": int(sells[jf].sum()), "user_default_sells_Y26": int(sells[ix[USER_DEFAULT]].sum()),
             "diag3_signals": DIAG3, "diag3_events": {s: int((sf["signal"] == s).sum()) for s in DIAG3},
             "rolling_candidates": len(cfgs), "rolling_lookbacks_months": [1, 3],
             "rebuy_restores_all_configs": int(P["n_restore"].sum()),
             "rebuy_restores_scaled_for_cash_all_configs": int(P["n_restore_scaled"].sum()),
             "rebuy_min_scale_all_configs": float(P["min_restore_scale"].min())}
    definitions = {
        "price": "book.cls (unadjusted regular close, the engine's return basis) for signals; trades at the next regular open",
        "EMA": "standard EMA of closes, alpha = 2/(n+1), recursion seeded with the first valid close (2025-06-02), no adjustment",
        "RSI14": "Wilder: first avg gain/loss = simple mean of the first 14 close changes, then (prev*13 + cur)/14",
        "Bollinger": "SMA20 + k x population std (ddof=0) of the last 20 closes; signal = close > upper band",
        "RET10": "close / close 10 sessions earlier - 1",
        "weekly": "weekly close = close on the last trading day of each ISO week; weekly EMA recursion over those closes; "
                  "weekly signals only on that day's close, executed next session's open (the weekly rebalance open)",
        "branch_B_recovery": "REC = close >= sell EMA (daily) / weekly close >= weekly EMA_n at week end",
        "state_machine": "held names (BASE target, not sold) read the sell condition at close t -> weight 0 at open t+1; sold "
                         "names read the rebuy condition at close t -> back to BASE's drifted weight at open t+1 (a held "
                         "name's sell day never rebuys = same-day rule, sell only). R1: at each weekly open the state is "
                         "cleared (BASE target) and sell signals from the previous close for names held then and still "
                         "selected are applied at that same open. R2: sold names still selected stay cash at the weekly "
                         "open (others get BASE's target) until a rebuy signal; names leaving the target are cleared.",
        "rebuy_weight": "BASE's drifted weight that open (engine W); if the overlay's cash is short (its other names drifted "
                        "heavier because the sold name rose), the restore is scaled down pro rata to the cash on hand",
        "costs": "one-way cost x sum |new - drifted| at every weekly and overlay trade. Basis (selection, verdict, "
                 "multiple comparison, key table, rolling forward, diag 4/6) = 0bp per docs/desk_system.md §1; 10bp "
                 "and 25bp are sensitivity columns",
        "same_exposure_control": "core_topn/run.py control(): BASE daily returns x (overlay invested / BASE invested); "
                                 "overnight uses the previous close's invested fraction. The control is BASE of the "
                                 "same cost book scaled by exposure: it pays BASE's weekly rebalance cost but none of "
                                 "the overlay's own sell/rebuy costs (moot at the 0bp basis; at 10bp/25bp this favours "
                                 "the control, i.e. it is conservative for the overlay)",
        "random_timing": "two nulls, 200 seeds each (np.random.default_rng(seed), seeds 0-199), percentile = 100 x "
                         "(#rand < real + 0.5 #ties)/200. MAIN = random_timing_week (BRIEF wording 'same weekly holding "
                         "period'): BASE holding spells are cut at every weekly rebalance open; a zero interval that "
                         "crosses a cut (R2 carry-over, or an R1 Friday sale re-applied at the Monday open) is split at "
                         "the cut, and each piece keeps its stock and length and is re-placed uniformly (stars and bars, "
                         "random order, non-overlapping) inside its own week piece -> per-name, per-week cash days are "
                         "preserved exactly. REFERENCE = random_timing (first run): intervals re-placed inside the whole "
                         "continuous BASE holding spell (can move cash across 09-01)",
        "signal_forward": "BASE-held stock-days (in BASE target) with the condition at close t; forward = open(t+1) -> "
                          "open(t+1+h), h = 5, 10 sessions; excess = forward - mean forward of the same stock's non-signal "
                          "held days in the same window; date-cluster t over signal dates (naive, overlapping forwards); "
                          "date_cluster_t_NW = Newey-West (Bartlett, lag h-1) t on the date-mean series; week_mean_t_NW = "
                          "NW t (lag 1 for h5, 2 for h10) on ISO-week means of the date means; "
                          "excess_negative_significant_HAC = both NW t <= -1.96; signal_mean_fwd = absolute forward after "
                          "the signal (vs cash), with its date-mean NW t and share of positive events",
        "rolling": "core_topn/run.py rolling(): every month from April the best trailing 1/3-month config of the 696 "
                   "(closes of the same cost book; basis 0bp = no switch cost; 10bp sensitivity = switch turnover "
                   "charged 10bp at the month's first open). Approximation: on a switch day the chained return is the "
                   "new config's close(t-1) -> close(t), so the switch day's overnight gap is earned as if the new "
                   "config had been held from the previous close (the real book would hold the old config overnight and "
                   "trade at the open); the two differ only in names whose overlay cash differs between the configs",
    }
    deviations = [
        "TIME PDFs dated after 2026-12-07 are dropped before load_book (12/08 PDF adds NET, absent from the frozen price "
        "snapshot); BASE reproduces equity_BASE.csv to < 1e-9 (same as rank_tilt_20261208).",
        "R1 weekly open: state cleared, then sell signals from the previous close are applied at that open (a Friday "
        "overheat sells at Monday's weekly open instead of being dropped). Rebuy signals at that close are moot under R1.",
        "Rebuys restore BASE's drifted weight but are scaled down when the overlay lacks cash (no leverage): "
        f"{int(P['n_restore_scaled'].sum())} of {int(P['n_restore'].sum())} restores across all 696 configs were scaled "
        f"(minimum scale {float(P['min_restore_scale'].min()):.3f}).",
        "Random timing: every interval fits by construction (the real placement is valid), so 0 impossible placements; "
        "adjacent random intervals may touch (merge) - lengths and total zero name-days are preserved exactly.",
        "Signals for names with missing closes are False on those days; indicators run on each name's valid closes.",
        "Windows H2A (07-01~09-30), H2B (10-01~12-07), NOV (11-01~12-07) added to the engine's windows; JUL/OCTNOV/REB "
        "use common.py's definitions (JUL = 06-22~07-29).",
        "Diag 3 forward returns that run past 2026-12-07 are dropped (not partial).",
        "Diag 3: BRIEF's date-cluster t is kept (date_cluster_t) but overlapping 5/10-session forwards inflate it; "
        "significance statements use HAC t (date-mean NW lag h-1 and week-mean NW) instead (review fix 2026-12-08).",
        "Same-day rule reading: sell conditions are read only for held names and rebuy conditions only for sold names, so "
        "a name never sells and rebuys at one open; branch B rebuys can fire one session after the sale while the price "
        "is still below the sell line (BRIEF: '조건 충족 즉시 다음 시가').",
        "Switch path FINVIZ overlay: the same signal/config on the monthly 1/7 basket (monthly basket open = 'weekly' "
        "rebalance for R1/R2); extra-name closes from cache/core_topn/extra_prices (warm-up from 2025-06-02).",
    ]

    nz = {w: int(M[BASIS][w]["sells"][jf]) for w in ("SEL", "CONF", "Q", "H2", "H2B", "NOV")}
    n_tie_top10 = len(set(round(float(sel["ret"][ix[n]]), 12) for n in top10))
    rt_cross = {n: v["week"]["intervals_crossing_a_cut"] for n, v in rt_stats.items()}
    deviations += [
        "Cost basis changed to 0bp (docs/desk_system.md §1, 2026-12-08: research default cost 0%, 10bp/25bp only as "
        "sensitivity; 'same-day study frames using 10bp are overridden'). BRIEF fixed 10bp; selection (SEL return #1, "
        "calmar #1, branch B #1), c1-c4, the multiple-comparison block, key table, rolling forward (no switch cost), diag "
        "4 and diag 6 now use 0bp. The 10bp verdict is kept in verdict_sensitivity, 10bp/25bp returns in "
        "cost_sensitivity_pct, grid.csv *_ret_10bp/_25bp and key_table ret_10bp.",
        "Random timing: the per-week null (random_timing_week) is the main null and c2 uses it (BRIEF wording 'same weekly "
        "holding period between rebalances'); the first run's continuous-spell null is kept as random_timing. Rule for "
        "intervals crossing a weekly rebalance (R2 carry-over, R1 sale re-applied at the weekly open): split at the "
        "rebalance open, each piece re-placed inside its own week (so the random book may sell/rebuy a name at the week "
        "boundary where the real book stayed in cash). Intervals split this way per candidate: "
        + ", ".join(f"{n} {c}" for n, c in rt_cross.items()) + ".",
        f"Random-timing set: SEL top 10 + calmar #1 + user default + branch B #1 at 0bp ({len(cand)} distinct), every "
        f"config passing c1 with SEL >= BASE at 0bp ({len(mc_set)}), key-table rows {KEY_EXTRA}, and the 10bp "
        f"finalist/c1 set for the sensitivity verdict: {len(rt_names)} names, {n_rt_books} distinct books x 200 seeds x 2 "
        "nulls (identical books share one draw set).",
        f"Finalist {final} (SEL return #1, 0bp) sells {nz} times by window: with no overlay trades and no leftover cash in "
        "CONF/Q it is the same book as BASE there, so c1 and c3 fail by construction (CONF excess ~1e-16; the "
        "concentration 'top contributor' for a zero excess is arbitrary). Comparisons use a 1e-12 tolerance."
        if nz["CONF"] == 0 else f"Finalist {final} (SEL return #1, 0bp) sells {nz} times by window.",
        f"SEL top 10 (0bp) holds only {n_tie_top10} distinct SEL returns (rare-signal x R1 rebuy variants collapse to one "
        "book); random timing is still reported for every listed name.",
        "Reference rows (calmar #1, user default, branch B #1, key rows) get the same c1-c3 tests in reference_tests; "
        "they are not the verdict (BRIEF: finalist = SEL return #1).",
        "Same-exposure control does not pay the overlay's own trade costs (moot at 0bp; conservative for the overlay at "
        "10bp/25bp). Rolling forward chains the new config's close-to-close return on a switch day (overnight gap "
        "approximation, see definitions.rolling).",
    ]

    def tr(x):
        return None if x is None else round(float(x), 2)

    t_rows = []
    for s in DIAG3:
        for w in ("Y26", "SEL"):
            for h in (5, 10):
                r = sf_stats[s][w].get(f"h{h}", {})
                if r.get("n_events"):
                    t_rows.append({"signal": s, "window": w, "h": h, "t_before_naive": tr(r["date_cluster_t"]),
                                   "t_after_date_NW": tr(r["date_cluster_t_NW"]), "t_after_week_NW": tr(r["week_mean_t_NW"]),
                                   "significant_negative_after": r["excess_negative_significant_HAC"]})
    fixes = [
        {"issue": "diag 3 t overstated: 5/10-session forwards overlap day to day; the date-cluster t ignored it",
         "fix": "added Newey-West HAC t (lag h-1) on the date-mean series and a week-mean NW t; significance now uses "
                "both (<= -1.96). The naive date_cluster_t is kept for comparison.",
         "before_after_t": t_rows,
         "SEL_negative_significant_before_naive_any_h": sf_concl["by_window"]["SEL"]["naive_t_negative_significant_any_h"],
         "SEL_negative_significant_after_HAC_both_h": sf_concl["by_window"]["SEL"]["HAC_negative_significant_both_h"],
         "Y26_negative_significant_after_HAC_both_h": sf_concl["by_window"]["Y26"]["HAC_negative_significant_both_h"]},
        {"issue": "diag 3 conclusion ('맞았다' in Jan-Aug) read only the relative excess; the overlay sells to cash, so "
                  "the absolute forward after the signal matters",
         "fix": "added the absolute forward (vs cash) columns (signal_mean_fwd, signal_abs_fwd_date_mean, its NW t, share "
                "positive) and a data-driven conclusion (signal_forward_conclusion)",
         "before": "1~8월에는 사용자 가설이 맞았다(신호 뒤 수익 < 같은 종목 다른 보유일)",
         "after": sf_concl["text_ko"],
         "SEL_abs_fwd_pct": {s: (r1(v["abs_fwd5"]), r1(v["abs_fwd10"]))
                             for s, v in sf_concl["by_window"]["SEL"]["abs_and_excess"].items()}},
        {"issue": "no multiple-comparison context for c1",
         "fix": "count of the 696 passing c1 and the c2/c3 tests for every config that passes c1 with SEL >= BASE "
                "(verdict.evidence.multiple_comparison_c1, multiple_comparison_c1)",
         "before": "not reported", "after": mc_txt},
        {"note": "(round 1) no simulation numbers changed: grid, equity, trades, random timing, verdict c1-c4 and "
                 "label were the same; only diag 3 fields and verdict evidence were added"},
        {"issue": "(round 2) cost basis: BRIEF fixed 10bp but docs/desk_system.md §1 sets the research default to 0% and "
                  "overrides same-day 10bp frames",
         "fix": "selection, c1-c4, multiple comparison, key table, rolling forward, diag 4/6 at 0bp; 10bp/25bp kept as "
                "sensitivity (verdict_sensitivity, cost_sensitivity_pct, grid *_ret_10bp/_25bp, key_table ret_10bp)",
         "before_10bp": {k: verdict_sens["10bp"][k] for k in ("finalist", "c1", "c2", "c3", "c4", "label")},
         "after_0bp": {k: verdict[k] for k in ("finalist", "c1", "c2", "c3", "c4", "label")}},
        {"issue": "(round 2) random-timing null re-placed intervals inside the whole continuous holding spell, not the "
                  "BRIEF's 'same weekly holding period'; spells crossing 09-01 move cash between SEL and CONF",
         "fix": "per-week null added as the main null (c2 uses it); spell null kept as reference; candidates extended "
                "to every config passing c1 with SEL >= BASE",
         "user_default_CONF_percentile_week_vs_spell": (rt_week[USER_DEFAULT][BASIS]["CONF"]["percentile"],
                                                        rt[USER_DEFAULT][BASIS]["CONF"]["percentile"])},
        {"issue": "(round 2) conclusions mixed the finalist, the user default and the grid",
         "fix": "three separate sentences in conclusion (finalist / user default / grid median), Q and NOV separately"},
        {"issue": "(round 2) minor wording",
         "fix": "rolling switch-day overnight approximation stated (definitions.rolling); same-exposure control pays no "
                "overlay trade cost (definitions.same_exposure_control); finalist SEL edge stated with its sell count and "
                "the top-3-weeks drop (conclusion.finalist_ko)"},
    ]

    summary = {
        "cost_basis": COST_BASIS_TXT,
        "conclusion": conclusion,
        "fixes": fixes,
        "meta": {"brief": "BRIEF.md", "days": [days[0], days[-1], T], "base_reproduction": rep,
                 "engine_check_max_abs_err": vchk, "switch_base_reproduction": sw_rep, "windows": O.WIN,
                 "fields_all_metrics": fields},
        "scope": scope,
        "definitions": definitions,
        "finalist": {"name": final, "rule": f"SEL return #1 of 696 ({BASIS})",
                     "sel_ret_top10": [(n, mt(n, "SEL")) for n in top10],
                     "sel_calmar_1": cal1, "sel_calmar_1_value": float(calmar[ix[cal1]]),
                     "branch_B_1": b1, "user_default": USER_DEFAULT,
                     "BASE_SEL": BM[BASIS]["SEL"], "BASE_SEL_calmar": BM[BASIS]["SEL"]["ret"] / abs(BM[BASIS]["SEL"]["mdd"]),
                     "finalist_sells_by_window": nz, "finalist_SEL_sells": sells_in(led[final], "SEL"),
                     "finalist_SEL_concentration": {k: conc[final]["SEL"][k] for k in
                                                    ("excess", "excess_without_top3_weeks", "top3_weeks", "top3_diffs")},
                     "sensitivity": {tag: {k: SELX[tag][k] for k in ("final", "cal1", "b1", "top10")} for tag in SENS}},
        "equity_csv_roles": eq_roles,
        "key_table_roles": key_roles,
        "key_table_pct_0bp": key_table,
        "user_default": user_default,
        "cost_sensitivity_pct": cost_sens,
        "grid_overview": ov,
        "BASE_metrics": BM,
        "all_metrics": allm,
        "random_timing_week": rt_week,
        "random_timing": rt,
        "random_timing_placement": rt_stats,
        "signal_forward": sf_stats,
        "signal_forward_conclusion": sf_concl,
        "multiple_comparison_c1": multi_comp,
        "concentration": conc,
        "concentration_sensitivity": conc_sens,
        "rolling_forward": roll,
        "h2a_to_h2b": h2fwd,
        "switch_path": {"note": "§3.1 SOXX 100-day switch; December FINVIZ basket missing -> November basket held to 12/07; "
                                "'7only' = overlay on the 7-stock plan only; '7+finviz' = overlay also on the FINVIZ basket",
                        "gate_off_sessions": int((~gate).sum()), "extra_name_first_close": a_warm,
                        "finviz_overlay_counts": sw_counts, "variants": sw},
        "lookahead": la,
        "verdict": verdict,
        "verdict_sensitivity": verdict_sens,
        "reference_tests": reference,
        "deviations": deviations,
    }
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=float)
    log("done", {n: len(d) for n, d in led.items()})


if __name__ == "__main__":
    main()
