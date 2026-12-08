"""Overheat take-profit / pullback rebuy overlay on the weekly 7-stock rule (BRIEF.md, fixed before results).

Pieces shared by run.py:
- indicators and signal library (close-confirmed, executed at the next regular open),
- the 696 overlay configurations (branch A 612 + branch B 84),
- a weight-independent state machine (signals -> zero mask Z[t, name] = 'overlay holds 0 at open t'),
- a batch simulator of 'BASE with zero intervals' that matches engine.simulate (weights path is cost-free,
  so every cost is priced from the same path).
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

WIN = {
    "Y26": ("2026-01-02", "2026-12-07"),
    "SEL": ("2026-01-02", "2026-08-31"),
    "CONF": ("2026-09-01", "2026-12-07"),
    "Q": ("2026-09-08", "2026-12-07"),
    "H2": ("2026-07-01", "2026-12-07"),
    "H2A": ("2026-07-01", "2026-09-30"),
    "H2B": ("2026-10-01", "2026-12-07"),
    "JUL": ("2026-06-22", "2026-07-29"),
    "OCTNOV": ("2026-10-05", "2026-11-20"),
    "REB": ("2026-11-20", "2026-12-07"),
    "NOV": ("2026-11-01", "2026-12-07"),
}


# ───────────────────────── indicators ─────────────────────────
def _valid(x):
    x = np.asarray(x, float)
    return np.flatnonzero(np.isfinite(x) & (x > 0)), x


def ema(x, n):
    """Standard EMA on the valid closes, alpha = 2/(n+1), seeded with the first valid close (2025-06-02)."""
    idx, x = _valid(x)
    out = np.full(len(x), np.nan)
    a = 2.0 / (n + 1)
    e = None
    for i in idx:
        e = x[i] if e is None else a * x[i] + (1 - a) * e
        out[i] = e
    return out


def rsi_wilder(x, n=14):
    """Wilder RSI: first average gain/loss = simple mean of the first n changes, then (prev*(n-1)+cur)/n."""
    idx, x = _valid(x)
    out = np.full(len(x), np.nan)
    v = x[idx]
    if len(v) <= n:
        return out
    d = np.diff(v)
    g, l_ = np.maximum(d, 0), np.maximum(-d, 0)
    ag, al = g[:n].mean(), l_[:n].mean()
    for j in range(n, len(v)):
        if j > n:
            ag = (ag * (n - 1) + g[j - 1]) / n
            al = (al * (n - 1) + l_[j - 1]) / n
        out[idx[j]] = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    return out


def bollinger_upper(x, k, n=20):
    idx, x = _valid(x)
    out = np.full(len(x), np.nan)
    s = pd.Series(x[idx])
    up = s.rolling(n, min_periods=n).mean() + k * s.rolling(n, min_periods=n).std(ddof=0)
    out[idx] = up.to_numpy()
    return out


def ret_n(x, n=10):
    idx, x = _valid(x)
    out = np.full(len(x), np.nan)
    v = x[idx]
    r = np.full(len(v), np.nan)
    r[n:] = v[n:] / v[:-n] - 1
    out[idx] = r
    return out


def week_end_mask(days):
    """True on the last trading day of each ISO week; the final day of the book is False (week not finished)."""
    wk = [date.fromisoformat(d).isocalendar()[:2] for d in days]
    m = np.array([i + 1 < len(days) and wk[i + 1] != wk[i] for i in range(len(days))])
    return m


def weekly_ema(x, wend, n):
    """EMA over week-end closes (alpha 2/(n+1)); value only on week-end days with a valid close."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    a = 2.0 / (n + 1)
    e = None
    for i in np.flatnonzero(wend & np.isfinite(x) & (x > 0)):
        e = x[i] if e is None else a * x[i] + (1 - a) * e
        out[i] = e
    return out


def indicator_panel(closes, days):
    """closes: DataFrame (full book.days x symbols). Returns dict of (n_days_full x n_sym) arrays."""
    X = closes.to_numpy(float)
    ns = X.shape[1]
    wend = week_end_mask(days)
    ind = {"close": X, "wend": wend}
    for n in (5, 10, 20, 50):
        ind[f"ema{n}"] = np.column_stack([ema(X[:, j], n) for j in range(ns)])
    ind["rsi14"] = np.column_stack([rsi_wilder(X[:, j]) for j in range(ns)])
    for k in (2.0, 2.5):
        ind[f"bb{k}"] = np.column_stack([bollinger_upper(X[:, j], k) for j in range(ns)])
    ind["ret10"] = np.column_stack([ret_n(X[:, j]) for j in range(ns)])
    for n in (5, 10, 20):
        ind[f"wema{n}"] = np.column_stack([weekly_ema(X[:, j], wend, n) for j in range(ns)])
    return ind


def _ge(a, b):
    with np.errstate(invalid="ignore"):
        return np.isfinite(a) & np.isfinite(b) & (a >= b)


def _le(a, b):
    with np.errstate(invalid="ignore"):
        return np.isfinite(a) & np.isfinite(b) & (a <= b)


def _lt(a, b):
    with np.errstate(invalid="ignore"):
        return np.isfinite(a) & np.isfinite(b) & (a < b)


def signal_library(ind):
    """name -> bool array (n_days_full x n_sym), True = condition holds at that close."""
    c, W = ind["close"], ind["wend"][:, None]
    sell_a, buy_a, sell_b, buy_b = {}, {}, {}, {}
    for n in (10, 20, 50):
        for x in (5, 10, 15, 20, 30):
            sell_a[f"E{n}x{x}"] = _ge(c, ind[f"ema{n}"] * (1 + x / 100))
    for v in (70, 75, 80, 85):
        sell_a[f"RSI{v}"] = _ge(ind["rsi14"], np.full_like(c, v))
    for u in (15, 20, 30, 50):
        sell_a[f"R10u{u}"] = _ge(ind["ret10"], np.full_like(c, u / 100))
    for k in (2.0, 2.5):
        with np.errstate(invalid="ignore"):
            sell_a[f"BB{k}"] = np.isfinite(ind[f"bb{k}"]) & np.isfinite(c) & (c > ind[f"bb{k}"])
    for n in (5, 10, 20):
        for x in (10, 20, 30):
            sell_a[f"W{n}x{x}"] = W & _ge(c, ind[f"wema{n}"] * (1 + x / 100))
    for m in (5, 10, 20, 50):
        for y in (0, 3):
            buy_a[f"E{m}y{y}"] = _le(c, ind[f"ema{m}"] * (1 - y / 100))
    buy_a["NONE"] = np.zeros_like(c, bool)
    for n in (5, 10, 20, 50):
        sell_b[f"BE{n}"] = _lt(c, ind[f"ema{n}"])
    for n in (5, 10):
        sell_b[f"BW{n}"] = W & _lt(c, ind[f"wema{n}"])
    for m in (20, 50):
        for y in (0, 5, 10):
            buy_b[f"E{m}y{y}"] = _le(c, ind[f"ema{m}"] * (1 - y / 100))
    # recovery above the sell line (complement of the sell condition; weekly: at week-end closes)
    rec = {}
    for n in (5, 10, 20, 50):
        rec[f"BE{n}"] = _ge(c, ind[f"ema{n}"])
    for n in (5, 10):
        rec[f"BW{n}"] = W & _ge(c, ind[f"wema{n}"])
    return sell_a, buy_a, sell_b, buy_b, rec


def configs():
    out = []
    sa = [f"E{n}x{x}" for n in (10, 20, 50) for x in (5, 10, 15, 20, 30)] + [f"RSI{v}" for v in (70, 75, 80, 85)] + \
        [f"R10u{u}" for u in (15, 20, 30, 50)] + ["BB2.0", "BB2.5"] + [f"W{n}x{x}" for n in (5, 10, 20) for x in (10, 20, 30)]
    ba = [f"E{m}y{y}" for m in (5, 10, 20, 50) for y in (0, 3)] + ["NONE"]
    sb = [f"BE{n}" for n in (5, 10, 20, 50)] + ["BW5", "BW10"]
    bb = [f"E{m}y{y}" for m in (20, 50) for y in (0, 5, 10)] + ["REC"]
    assert len(sa) == 34 and len(ba) == 9 and len(sb) == 6 and len(bb) == 7
    for s in sa:
        for b in ba:
            for mode in ("R1", "R2"):
                out.append({"name": f"A_{s}_{b}_{mode}", "branch": "A", "sell": s, "buy": b, "mode": mode})
    for s in sb:
        for b in bb:
            for mode in ("R1", "R2"):
                out.append({"name": f"B_{s}_{b}_{mode}", "branch": "B", "sell": s, "buy": b, "mode": mode})
    for c in out:
        s = c["sell"]
        c["sell_family"] = ("EMA_over" if s[0] == "E" else "RSI" if s.startswith("RSI") else "RET10" if s.startswith("R10")
                            else "BOLL" if s.startswith("BB") else "WEEKLY_EMA_over" if s[0] == "W"
                            else "B_daily_below" if s.startswith("BE") else "B_weekly_below")
        c["buy_family"] = c["buy"] if c["buy"] in ("NONE", "REC") else ("EMA" + c["buy"].split("y")[0][1:] + "_y" + c["buy"].split("y")[1])
    assert len(out) == 696
    return out


def config_signals(cfg, lib, sl):
    """(sell, buy) bool arrays (sliced by sl) for a config."""
    sell_a, buy_a, sell_b, buy_b, rec = lib
    if cfg["branch"] == "A":
        return sell_a[cfg["sell"]][sl], buy_a[cfg["buy"]][sl]
    s = sell_b[cfg["sell"]][sl]
    b = rec[cfg["sell"]][sl] if cfg["buy"] == "REC" else buy_b[cfg["buy"]][sl]
    return s, b


# ───────────────────────── state machine ─────────────────────────
def zero_mask(in_tgt, reb, S_sell, S_buy, r1):
    """Vectorised over configs.

    in_tgt (T x m): name has BASE target weight this week. reb (T): weekly rebalance open.
    S_sell / S_buy (C x T x m): condition at close t. r1 (C,): R1 rule.
    Signals at close t act at open t+1. Sell signals are read only for held names (in target, not sold);
    rebuy signals only for sold names, so a held name's sell day never also rebuys (same-day rule = sell only).
    R1: at the weekly open the overlay state is cleared (BASE target), then sell signals from the previous
        close (names held then and still selected) are applied at that same open.
    R2: sold names still selected stay in cash until a rebuy signal; names leaving the target are cleared.
    Returns Z (C x T x m): overlay holds 0 at open t (while BASE holds the name)."""
    C, T, m = S_sell.shape
    Z = np.zeros((C, T, m), bool)
    sold = np.zeros((C, m), bool)
    ps = np.zeros((C, m), bool)
    pb = np.zeros((C, m), bool)
    r1c = r1[:, None]
    for t in range(T):
        tg = in_tgt[t][None, :]
        if reb[t]:
            sold = np.where(r1c, ps & tg, ((sold & ~pb) | ps) & tg)
        else:
            sold = ((sold | ps) & ~pb) & tg
        Z[:, t] = sold
        held = tg & ~sold
        ps = held & S_sell[:, t]
        pb = sold & S_buy[:, t]
    return Z


# ───────────────────────── simulator ─────────────────────────
def batch_path(r_on, r_id, reb, tgt_vec, Wb, in_tgt, Z, keep_W=False):
    """Weights path of 'BASE with zero intervals' for a batch of zero masks Z (B x T x m).

    Weekly open: BASE target with zeroed names set to 0 (cash). Other days: names entering Z go to 0, names
    leaving Z (still in target) go back to BASE's drifted weight Wb[t] (scaled down pro rata only if the
    cash on hand is short); every other name keeps its own drifted weight. No trade otherwise.
    Returns gross arrays (cost-free): g_on, tr, g_id, inv, inv_close, and stats; W if keep_W."""
    B, T, m = Z.shape
    w = np.zeros((B, m))
    g_on = np.zeros((B, T))
    g_id = np.zeros((B, T))
    tr = np.zeros((B, T))
    inv = np.zeros((B, T))
    invc = np.zeros((B, T))
    trade = np.zeros((B, T), bool)
    W = np.zeros((B, T, m)) if keep_W else None
    n_restore = np.zeros(B, int)
    n_scaled = np.zeros(B, int)
    min_scale = np.ones(B)
    zprev = np.zeros((B, m), bool)
    for t in range(T):
        if t > 0:
            r = r_on[t]
            g_on[:, t] = w @ r
            total = w @ (1 + r) + (1.0 - w.sum(1))
            w = w * (1 + r) / total[:, None]
        zt = Z[:, t]
        if reb[t]:
            new = np.where(zt, 0.0, tgt_vec[t][None, :])
            trade[:, t] = True
        else:
            newz = zt & ~zprev
            rest = ~zt & zprev & in_tgt[t][None, :]
            act = newz.any(1) | rest.any(1)
            new = w
            if act.any():
                new = np.where(newz, 0.0, w)
                desired = np.where(rest, Wb[t][None, :], 0.0)
                cash = np.maximum(1.0 - new.sum(1), 0.0)
                dsum = desired.sum(1)
                scale = np.ones(B)
                short = dsum > cash + 1e-15
                scale[short] = cash[short] / dsum[short]
                new = new + desired * scale[:, None]
                hasr = rest.any(1)
                n_restore += rest.sum(1)
                n_scaled += (short & hasr) * rest.sum(1)
                min_scale = np.where(hasr, np.minimum(min_scale, scale), min_scale)
                trade[:, t] = act
        tr[:, t] = np.abs(new - w).sum(1)
        w = new
        inv[:, t] = w.sum(1)
        ri = r_id[t]
        g_id[:, t] = w @ ri
        tot = w @ (1 + ri) + (1 - w.sum(1))
        invc[:, t] = np.where(tot > 0, (w @ (1 + ri)) / np.where(tot > 0, tot, 1), 0.0)
        if keep_W:
            W[:, t] = w
        zprev = zt
    return {"g_on": g_on, "g_id": g_id, "tr": tr, "inv": inv, "inv_close": invc, "trade": trade, "W": W,
            "n_restore": n_restore, "n_restore_scaled": n_scaled, "min_restore_scale": min_scale}


def price_path(p, cost):
    f = (1 + p["g_on"]) * (1 - cost * p["tr"])
    value = np.cumprod(f, axis=1)
    close = value * (1 + p["g_id"])
    return value, close


def control(base_v, base_c, base_inv, base_invc, inv, invc):
    """core_topn/run.py control(): BASE returns x (variant invested / BASE invested), vectorised over rows."""
    B, T = inv.shape
    fo = np.divide(invc, base_invc[None, :], out=np.zeros((B, T)), where=base_invc[None, :] > 0)
    fi = np.divide(inv, base_inv[None, :], out=np.zeros((B, T)), where=base_inv[None, :] > 0)
    out_c = np.empty((B, T))
    v = np.ones(B)
    for t in range(T):
        if t > 0:
            v = v * (1 + fo[:, t - 1] * (base_v[t] / base_c[t - 1] - 1))
        out_c[:, t] = v * (1 + fi[:, t] * (base_c[t] / base_v[t] - 1))
        v = out_c[:, t]
    return out_c


# ───────────────────────── metrics ─────────────────────────
def widx(days, w):
    a, b = WIN[w]
    d = np.asarray(days)
    idx = np.flatnonzero((d >= a) & (d <= b))
    return idx[0], idx[-1]


def win_ret(days, close, w):
    i0, i1 = widx(days, w)
    start = 1.0 if i0 == 0 else close[..., i0 - 1]
    return close[..., i1] / start - 1


def win_mdd(days, close, w):
    i0, i1 = widx(days, w)
    close = np.atleast_2d(close)
    start = np.ones(close.shape[0]) if i0 == 0 else close[:, i0 - 1]
    curve = np.concatenate([start[:, None], close[:, i0:i1 + 1]], axis=1)
    return (curve / np.maximum.accumulate(curve, axis=1) - 1).min(1)


def win_mean(days, arr, w):
    i0, i1 = widx(days, w)
    return np.atleast_2d(arr)[:, i0:i1 + 1].mean(1)


def win_count(days, ev, w):
    i0, i1 = widx(days, w)
    return np.atleast_2d(ev)[:, i0:i1 + 1].sum(1)


def events(Z, in_tgt):
    """Sell / rebuy counts per (batch, t): sells = names entering Z at open t, buys = names leaving Z while
    still in BASE's target (R1 weekly resets included)."""
    zp = np.zeros_like(Z)
    zp[:, 1:] = Z[:, :-1]
    sells = (Z & ~zp).sum(2)
    buys = (~Z & zp & in_tgt[None]).sum(2)
    return sells, buys


def runs(mask):
    """[(start, end_exclusive)] of True runs in a 1-D bool array."""
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def random_masks(Zc, in_tgt, seeds):
    """Random-timing control: every zero interval keeps its stock, length and count, and is re-placed at random
    (uniform over non-overlapping arrangements, stars and bars, random order) inside the same continuous BASE
    holding spell it came from. Returns (len(seeds) x T x m) and placement stats."""
    T, m = Zc.shape
    plan = []  # (name, spell_start, spell_len, [lengths])
    for i in range(m):
        for s0, s1 in runs(in_tgt[:, i]):
            ls = [b - a for a, b in runs(Zc[s0:s1, i])]
            if ls:
                plan.append((i, s0, s1 - s0, ls))
    out = np.zeros((len(seeds), T, m), bool)
    for si, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        for i, s0, H, ls in plan:
            mm = len(ls)
            free = H - sum(ls)
            order = rng.permutation(mm)
            pos = np.sort(rng.choice(free + mm, mm, replace=False))
            cur_len = 0
            for j in range(mm):
                L = ls[order[j]]
                start = s0 + (pos[j] - j) + cur_len
                out[si, start:start + L, i] = True
                cur_len += L
    n_int = sum(len(p[3]) for p in plan)
    return out, {"intervals": n_int, "spells_with_intervals": len(plan),
                 "impossible_placements": 0,
                 "spell_fill_share_mean": float(np.mean([sum(p[3]) / p[2] for p in plan])) if plan else None}
