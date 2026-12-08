"""Second, differently coded recomputation (verifier, 2026-12-08; 0bp re-check 2026-12-09).

Written from BRIEF.md and summary.json's own definitions only: the builder's code/run.py, code/overlay.py
and the first verifier's code/verify/recompute.py are NOT imported or copied. Engine use is limited to
what BRIEF prescribes (load_book snapshot, decision_days, rankings, rule_walk, Panel, simulate as a BASE
check). Own parts: pandas ewm EMA, a loop Wilder RSI, per-name ISO-week bars, a dollar-position simulator
(cash + positions, open-to-open drift), the same-exposure control, a stars-and-bars per-week random-timing
null, the monthly rolling-forward chain and the top-3-week drop.

Cost basis 0bp (docs/desk_system.md §1). Writes results/verify_0bp_crosscheck.json only.

py -X utf8 data/derived/analysis/swing_overlay_20261208/code/verify/crosscheck.py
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
ANA = os.path.dirname(STUDY)
TOPN = os.path.join(ANA, "core_swing_20261208", "code", "core_topn")
REF_BASE = os.path.join(ANA, "core_swing_20261208", "results", "core_topn", "equity_BASE.csv")
OUT = os.path.join(RES, "verify_0bp_crosscheck.json")
sys.path.insert(0, TOPN)
import engine as E  # noqa: E402
from desk import strategies as DS  # noqa: E402

COST = 0.0
TOL = 1e-6
WIN = {"Y26": ("2026-01-02", "2026-12-07"), "SEL": ("2026-01-02", "2026-08-31"),
       "CONF": ("2026-09-01", "2026-12-07"), "Q": ("2026-09-08", "2026-12-07"),
       "H2": ("2026-07-01", "2026-12-07"), "NOV": ("2026-11-01", "2026-12-07")}


def load_book():
    """Engine snapshot book; fund PDFs later than the engine's THROUGH day are ignored (the 12/08 TIME PDF
    names a stock the frozen price snapshot lacks). Checked below against equity_BASE.csv (1e-9)."""
    real = DS.load_fund_snapshots

    def capped(fid, through):
        snaps = real(fid, through)
        return {day: snap for day, snap in snaps.items() if day <= E.THROUGH}

    DS.load_fund_snapshots = capped
    try:
        return E.load_book()
    finally:
        DS.load_fund_snapshots = real


# ── indicators ──
def build_ind(book, panel):
    c = pd.DataFrame(panel.c, index=pd.Index(book.days))
    c = c.where(c > 0)
    iso = [dt.date.fromisoformat(d).isocalendar()[:2] for d in book.days]
    cache = {}

    def per_col(fn, key):
        if key not in cache:
            out = pd.DataFrame(np.nan, index=c.index, columns=c.columns)
            for j in c.columns:
                s = c[j].dropna()
                if len(s):
                    out.loc[s.index, j] = fn(s).to_numpy()
            cache[key] = out.to_numpy()
        return cache[key]

    def ema(n):
        return per_col(lambda s: s.ewm(span=n, adjust=False).mean(), ("e", n))

    def rsi(s, n=14):
        x = s.to_numpy()
        out = np.full(len(x), np.nan)
        if len(x) > n:
            up = dn = 0.0
            for i in range(1, n + 1):
                d = x[i] - x[i - 1]
                up += max(d, 0.0)
                dn += max(-d, 0.0)
            up, dn = up / n, dn / n
            out[n] = 100.0 if dn == 0 else 100.0 - 100.0 / (1.0 + up / dn)
            for i in range(n + 1, len(x)):
                d = x[i] - x[i - 1]
                up = (up * (n - 1) + max(d, 0.0)) / n
                dn = (dn * (n - 1) + max(-d, 0.0)) / n
                out[i] = 100.0 if dn == 0 else 100.0 - 100.0 / (1.0 + up / dn)
        return pd.Series(out, index=s.index)

    def bbu(k):
        return per_col(lambda s: s.rolling(20).mean() + k * s.rolling(20).std(ddof=0), ("bb", k))

    def r10():
        return per_col(lambda s: s / s.shift(10) - 1, ("r10",))

    def wema(n):
        """Weekly EMA on each name's last valid close of every ISO week; value placed on that day only."""
        key = ("w", n)
        if key not in cache:
            out = np.full(c.shape, np.nan)
            pos = {d: i for i, d in enumerate(book.days)}
            for j in c.columns:
                s = c[j].dropna()
                if not len(s):
                    continue
                wk = pd.Series([iso[pos[d]] for d in s.index], index=s.index)
                last = s.groupby(wk.values).tail(1)
                # a week whose book-last day is missing for this name: keep the name's own last close
                e = last.ewm(span=n, adjust=False).mean()
                for d, v in e.items():
                    out[pos[d], j] = v
            cache[key] = out
        return cache[key]

    C = panel.c

    def cond(tag):
        with np.errstate(invalid="ignore"):
            if tag == "NONE":
                return np.zeros(C.shape, bool)
            if tag.startswith("RSI"):
                r = per_col(rsi, ("rsi",))
                return r >= float(tag[3:])
            if tag.startswith("R10u"):
                return r10() >= float(tag[4:]) / 100 - 1e-12
            if tag.startswith("BB"):
                return C > bbu(float(tag[2:]))
            if tag.startswith("BE"):
                return C < ema(int(tag[2:]))
            if tag.startswith("BW"):
                return C < wema(int(tag[2:]))
            if tag.startswith("W"):
                n, x = tag[1:].split("x")
                return C >= wema(int(n)) * (1 + float(x) / 100)
            if "x" in tag:
                n, x = tag[1:].split("x")
                return C >= ema(int(n)) * (1 + float(x) / 100)
            m, y = tag[1:].split("y")
            return C <= ema(int(m)) * (1 - float(y) / 100)

    def rec(sl):
        with np.errstate(invalid="ignore"):
            return C >= (ema(int(sl[2:])) if sl.startswith("BE") else wema(int(sl[2:])))

    return cond, rec


# ── dollar simulator ──
def run(panel, k0, T, targets, cost, sell=None, buy=None, mode=None, Wb=None, forced=None,
        sold_both_stays=False, r1_sell_all_targets=False):
    o, c = panel.o, panel.c
    m = o.shape[1]
    h = np.zeros(m)          # dollars per name at the current open (after trades)
    cash = 1.0
    cur = np.zeros(m, bool)
    sold = np.zeros(m, bool)
    rec = {k: np.zeros(T) for k in ("open", "close", "inv", "inv_close", "sells")}
    W = np.zeros((T, m))
    Z = np.zeros((T, m), bool)
    for t in range(T):
        k = k0 + t
        if t > 0:
            g = np.ones(m)
            ok = np.isfinite(o[k]) & np.isfinite(o[k - 1]) & (o[k - 1] > 0)
            g[ok] = o[k, ok] / o[k - 1, ok]
            h = h * g
        V = cash + h.sum()
        w = h / V
        if t in targets:
            tgt = targets[t]
            newcur = tgt > 0
            if sell is None and forced is None:
                z = np.zeros(m, bool)
            elif forced is not None:
                z = forced[t] & newcur
                rec["sells"][t] = (z & cur & ~sold).sum()
            else:
                pool = newcur if r1_sell_all_targets and mode == "R1" else (cur & ~sold & newcur)
                sig = pool & sell[k - 1]
                z = sig if mode == "R1" else (sig | (sold & newcur & ~buy[k - 1]))
                rec["sells"][t] = sig.sum()
            new = np.where(z, 0.0, tgt)
            sold, cur = z.copy(), newcur
        else:
            new = w.copy()
            if forced is not None:
                s_m = cur & ~sold & forced[t]
                b_m = sold & ~forced[t]
            elif sell is not None:
                s_m = cur & ~sold & sell[k - 1]
                b_m = sold & buy[k - 1]
                if sold_both_stays:
                    b_m = b_m & ~sell[k - 1]
            else:
                s_m = b_m = np.zeros(m, bool)
            new[s_m] = 0.0
            add = Wb[t] * b_m if b_m.any() else np.zeros(m)
            room = 1.0 - new.sum()
            if add.sum() > room + 1e-15:
                add = add * max(room, 0.0) / add.sum()
            new = new + add
            rec["sells"][t] = s_m.sum()
            sold = (sold | s_m) & ~b_m
        V *= 1 - cost * np.abs(new - w).sum()
        h = new * V
        cash = V - h.sum()
        rec["open"][t] = V
        W[t] = new
        Z[t] = sold & cur
        rec["inv"][t] = new.sum()
        ri = np.zeros(m)
        ok2 = np.isfinite(o[k]) & np.isfinite(c[k]) & (o[k] != 0) & (c[k] != 0)
        ri[ok2] = c[k, ok2] / o[k, ok2]
        ri[~ok2] = 1.0
        hc = h * ri
        Vc = cash + hc.sum()
        rec["close"][t] = Vc
        rec["inv_close"][t] = hc.sum() / Vc if Vc > 0 else 0.0
        # positions for the next overnight start from the open positions (open-to-open drift)
    rec["W"], rec["Z"] = W, Z
    return rec


def metrics(days, s, w):
    a, b = WIN[w]
    sel = [i for i, d in enumerate(days) if a <= d <= b]
    i0, i1 = sel[0], sel[-1]
    curve = np.r_[1.0 if i0 == 0 else s["close"][i0 - 1], s["close"][i0:i1 + 1]]
    peak = np.maximum.accumulate(curve)
    return {"ret": float(curve[-1] / curve[0] - 1), "mdd": float((curve / peak - 1).min()),
            "avg_invested": float(np.mean(s["inv"][i0:i1 + 1])), "sells": int(s["sells"][i0:i1 + 1].sum())}


def ctl(base, var, T):
    """Same-exposure control: BASE's overnight move scaled by (overlay / BASE) invested at the previous
    close, BASE's intraday move scaled by (overlay / BASE) invested after the open trades."""
    out = np.zeros(T)
    v = 1.0
    for t in range(T):
        if t > 0:
            r_on = base["open"][t] / base["close"][t - 1] - 1
            f = var["inv_close"][t - 1] / base["inv_close"][t - 1] if base["inv_close"][t - 1] > 0 else 0.0
            v *= 1 + f * r_on
        f = var["inv"][t] / base["inv"][t] if base["inv"][t] > 0 else 0.0
        v *= 1 + f * (base["close"][t] / base["open"][t] - 1)
        out[t] = v
    return out


def win_idx(days, w):
    a, b = WIN[w] if w in WIN else w
    sel = [i for i, d in enumerate(days) if a <= d <= b]
    return sel[0], sel[-1]


def seg_ret(close, i0, i1):
    prev = 1.0 if i0 == 0 else close[i0 - 1]
    return float(close[i1] / prev - 1)


# ── random timing, per-week null (stars and bars) ──
def week_blocks(held, rebal, T):
    """[(j, a, b)]: name j held by BASE on every session a..b-1 of one weekly holding period."""
    cuts = sorted(rebal) + [T]
    out = []
    for i in range(len(cuts) - 1):
        a, b = cuts[i], cuts[i + 1]
        for j in np.flatnonzero(held[a]):
            # BASE holding is constant inside a week; guard anyway by splitting on gaps
            col = np.r_[False, held[a:b, j], False].astype(int)
            st, en = np.flatnonzero(np.diff(col) == 1), np.flatnonzero(np.diff(col) == -1)
            for s, e in zip(st, en):
                out.append((j, a + s, a + e))
    return out


def runs(mask):
    col = np.r_[False, mask, False].astype(int)
    st, en = np.flatnonzero(np.diff(col) == 1), np.flatnonzero(np.diff(col) == -1)
    return list(zip(st, en))


def random_mask(Z, blocks, rg):
    Zr = np.zeros_like(Z)
    for j, a, b in blocks:
        lens = [e - s for s, e in runs(Z[a:b, j])]
        if not lens:
            continue
        B, k = b - a, len(lens)
        free = B - sum(lens)
        order = rg.permutation(k)
        # stars and bars: k bars among free + k slots -> gaps g0..gk (each >= 0)
        bars = np.sort(rg.choice(free + k, size=k, replace=False))
        gaps = np.diff(np.r_[-1, bars]) - 1          # gaps before each interval
        p = 0
        for gi, ii in enumerate(order):
            p += gaps[gi]
            L = lens[ii]
            Zr[a + p:a + p + L, j] = True
            p += L
        assert p <= B
    return Zr


def pctile(real, x):
    x = np.asarray(x)
    lt = (x < real - 1e-12).sum()
    eq = (np.abs(x - real) <= 1e-12).sum()
    return float(100.0 * (lt + 0.5 * eq) / len(x))


def main():
    book = load_book()
    k0 = E.decision_days(book)
    days = list(book.days[k0:])
    T = len(days)
    panel = E.Panel(book)
    decs = E.rule_walk(book, k0, E.rankings(book, k0))
    m = len(panel.keys)
    targets = {}
    for k, d in decs.items():
        x = np.zeros(m)
        for key, wt in d["target"].items():
            x[panel.idx[key]] = wt
        targets[k - k0] = x
    rebal = sorted(targets)
    cond, recf = build_ind(book, panel)
    summ = json.load(open(os.path.join(RES, "summary.json"), encoding="utf8"))
    fields = summ["meta"]["fields_all_metrics"]
    mism, out = [], {"cost": "0bp", "what": "second implementation, independent of run.py/overlay.py/recompute.py"}

    # ── BASE ──
    base = run(panel, k0, T, targets, COST)
    es = E.simulate(book, panel, {k: decs[k]["target"] for k in decs}, k0, cost=COST)
    ref = pd.read_csv(REF_BASE)
    d_eng = float(np.abs(es["close"] - base["close"]).max())
    d_ref = float(np.abs(ref["close"].to_numpy() - base["close"]).max())
    d_ref_o = float(np.abs(ref["open"].to_numpy() - base["open"]).max())
    out["base_check"] = {"vs_engine_simulate_close": d_eng, "vs_equity_BASE_csv_close": d_ref,
                         "vs_equity_BASE_csv_open": d_ref_o, "sessions": T, "rebalances": len(rebal)}
    if max(d_eng, d_ref, d_ref_o) > 1e-9:
        mism.append(f"BASE reproduction: engine {d_eng:.3g}, equity_BASE.csv close {d_ref:.3g} open {d_ref_o:.3g}")
    Wb = base["W"]
    for w in WIN:
        mm = metrics(days, base, w)
        th = summ["BASE_metrics"]["0bp"][w]
        for f in ("ret", "mdd", "avg_invested"):
            if abs(mm[f] - th[f]) > TOL:
                mism.append(f"BASE 0bp {w} {f}: {mm[f]:.8f} vs {th[f]:.8f}")
    out["BASE_0bp"] = {w: metrics(days, base, w)["ret"] for w in WIN}

    # ── 1) full grid at 0bp ──
    names = list(summ["all_metrics"].keys())
    sims, rows = {}, {}
    maxd = {"ret": 0.0, "mdd": 0.0, "avg_invested": 0.0, "ctl_ret": 0.0}
    worst = {}
    n_sells_mism = 0
    for name in names:
        br, sl, by, mode = name.split("_")
        sell = cond(sl)
        buy = recf(sl) if by == "REC" else cond(by)
        s = run(panel, k0, T, targets, COST, sell, buy, mode, Wb)
        cc = ctl(base, s, T)
        s["ctl_close"] = cc
        sims[name] = s
        rows[name] = {}
        for w in WIN:
            mm = metrics(days, s, w)
            i0, i1 = win_idx(days, w)
            mm["ctl_ret"] = seg_ret(cc, i0, i1)
            rows[name][w] = mm
            th = dict(zip(fields, summ["all_metrics"][name]["0bp"][w]))
            for f in maxd:
                d = abs(mm[f] - th[f])
                if d > maxd[f]:
                    maxd[f], worst[f] = d, f"{name} {w}"
                if d > TOL:
                    mism.append(f"{name} 0bp {w} {f}: {mm[f]:.8f} vs {th[f]:.8f}")
            if mm["sells"] != int(th["sells"]):
                n_sells_mism += 1
    sel_ret = {n: rows[n]["SEL"]["ret"] for n in names}
    sel_cal = {n: rows[n]["SEL"]["ret"] / abs(rows[n]["SEL"]["mdd"]) if rows[n]["SEL"]["mdd"] < 0 else np.inf
               for n in names}
    top_ret = sorted(names, key=lambda n: -sel_ret[n])[:3]
    top_cal = sorted(names, key=lambda n: -sel_cal[n])[:3]
    fin = summ["finalist"]
    out["grid_0bp"] = {"configs": len(names), "windows": list(WIN), "max_abs_diff": maxd, "worst_at": worst,
                       "sells_count_mismatches": n_sells_mism,
                       "SEL_ret_top3_mine": [[n, sel_ret[n]] for n in top_ret],
                       "SEL_calmar_top3_mine": [[n, sel_cal[n]] for n in top_cal],
                       "builder_SEL_ret_1": fin["name"], "builder_SEL_calmar_1": fin["sel_calmar_1"],
                       "builder_SEL_calmar_1_value": fin["sel_calmar_1_value"]}
    if top_ret[0] != fin["name"]:
        mism.append(f"SEL ret #1: mine {top_ret[0]} vs builder {fin['name']}")
    if top_cal[0] != fin["sel_calmar_1"] or abs(sel_cal[top_cal[0]] - fin["sel_calmar_1_value"]) > 1e-6:
        mism.append(f"SEL calmar #1: mine {top_cal[0]} {sel_cal[top_cal[0]]:.6f} vs builder "
                    f"{fin['sel_calmar_1']} {fin['sel_calmar_1_value']:.6f}")
    if n_sells_mism:
        mism.append(f"sell counts differ in {n_sells_mism} config-windows")

    # ── 2) named configs ──
    UD = "A_E20x15_E20y0_R2"
    named = [UD, "A_BB2.0_E10y0_R1", "A_BB2.0_E5y3_R1", "A_RSI85_E5y0_R1"]
    out["named_0bp"] = {}
    for n in named:
        out["named_0bp"][n] = {}
        for w in WIN:
            th = dict(zip(fields, summ["all_metrics"][n]["0bp"][w]))
            out["named_0bp"][n][w] = {"ret": rows[n][w]["ret"], "ctl_ret": rows[n][w]["ctl_ret"],
                                      "BASE": out["BASE_0bp"][w], "builder_ret": th["ret"],
                                      "builder_ctl_ret": th["ctl_ret"], "sells": rows[n][w]["sells"]}
    # key table / user_default cross-reference
    ud = summ["user_default"]["by_window"]
    for w in WIN:
        for f_m, f_t in (("ret", "ret"), ("ctl_ret", "ctl_ret")):
            if abs(rows[UD][w][f_m] - ud[w][f_t]) > TOL:
                mism.append(f"user_default by_window {w} {f_t}: {rows[UD][w][f_m]:.8f} vs {ud[w][f_t]:.8f}")

    # ── 3) per-week random timing null, 50 seeds ──
    held = np.zeros((T, m), bool)
    cur = np.zeros(m, bool)
    for t in range(T):
        if t in targets:
            cur = targets[t] > 0
        held[t] = cur
    blocks = week_blocks(held, rebal, T)
    out["random_week_50"] = {}
    for n in (UD, "A_BB2.0_E10y0_R1"):
        Z = sims[n]["Z"]
        # sanity: forcing the real zero mask reproduces the real book
        fr = run(panel, k0, T, targets, COST, Wb=Wb, forced=Z)
        d_force = float(np.abs(fr["close"] - sims[n]["close"]).max())
        if d_force > 1e-9:
            mism.append(f"{n}: forced real mask differs from overlay by {d_force:.3g}")
        draws = {w: [] for w in ("CONF", "Q", "SEL", "Y26")}
        zdays_ok = True
        n_int = sum(len(runs(Z[a:b, j])) for j, a, b in blocks)
        n_cross = 0
        for seed in range(50):
            rg = np.random.default_rng(777000 + seed)
            Zr = random_mask(Z, blocks, rg)
            for j, a, b in blocks:
                if Zr[a:b, j].sum() != Z[a:b, j].sum():
                    zdays_ok = False
            sr = run(panel, k0, T, targets, COST, Wb=Wb, forced=Zr)
            for w in draws:
                draws[w].append(metrics(days, sr, w)["ret"])
        th = summ["random_timing_week"][n]["0bp"]
        res = {"intervals_after_week_cut": n_int, "zero_days_per_name_week_preserved": zdays_ok,
               "forced_real_mask_max_abs_diff": d_force}
        for w in draws:
            real = rows[n][w]["ret"]
            p = pctile(real, draws[w])
            res[w] = {"real": real, "percentile_50": p, "median_50": float(np.median(draws[w])),
                      "p10_50": float(np.percentile(draws[w], 10)), "p90_50": float(np.percentile(draws[w], 90)),
                      "builder_percentile_200": th[w]["percentile"], "builder_p50": th[w]["rand_p50"],
                      "within_10": bool(abs(p - th[w]["percentile"]) <= 10)}
            if w in ("CONF", "Q") and not res[w]["within_10"]:
                mism.append(f"random week {n} {w}: {p:.1f} vs builder {th[w]['percentile']:.1f}")
        if not zdays_ok:
            mism.append(f"random week {n}: zero days per name-week not preserved")
        out["random_week_50"][n] = res

    # ── 4) rolling forward (trailing 1/3 months, April start, 0bp, no switch cost) ──
    closes = np.vstack([sims[n]["close"] for n in names])  # (N, T)
    months = sorted({d[:7] for d in days})
    first = {mo: min(i for i, d in enumerate(days) if d[:7] == mo) for mo in months}
    last = {mo: max(i for i, d in enumerate(days) if d[:7] == mo) for mo in months}
    out["rolling_0bp"] = {}
    for L, key in ((1, "0bp_trail1m"), (3, "0bp_trail3m")):
        th = summ["rolling_forward"][key]
        active = np.full(T, -1)
        picks = []
        for mi, mo in enumerate(months):
            if mo < "2026-04":
                continue
            end = last[months[mi - 1]]
            st_mo = months[mi - 1 - L] if mi - 1 - L >= 0 else None
            prev = closes[:, last[st_mo]] if st_mo else np.ones(len(names))
            tr = closes[:, end] / prev - 1
            bi = int(np.argmax(tr))
            ties = [names[i] for i in np.flatnonzero(np.abs(tr - tr[bi]) <= 1e-12)]
            picks.append({"month": mo, "variant": names[bi], "trailing_ret": float(tr[bi]), "n_tied": len(ties)})
            active[first[mo]:last[mo] + 1] = bi
        # chain: active config's close(t-1) -> close(t)
        eq = np.ones(T)
        for t in range(T):
            if active[t] < 0:
                eq[t] = 1.0 if t == 0 else eq[t - 1]
                continue
            r = closes[active[t], t] / (closes[active[t], t - 1] if t > 0 else 1.0)
            eq[t] = eq[t - 1] * r
        i0, i1 = win_idx(days, "H2")
        h2 = float(eq[i1] / eq[i0 - 1] - 1)
        bh2 = out["BASE_0bp"]["H2"]
        pk_same = [p["variant"] for p in picks] == [p["variant"] for p in th["picks"]]
        tied_ok = all(p["variant"] == q["variant"] or
                      abs(p["trailing_ret"] - q["trailing_ret"]) <= 1e-9 for p, q in zip(picks, th["picks"]))
        out["rolling_0bp"][key] = {"picks": picks, "picks_same_as_builder": pk_same, "H2": h2, "BASE_H2": bh2,
                                   "beats_BASE_H2": bool(h2 > bh2), "builder_H2": th["H2"]["ret"],
                                   "builder_BASE_H2": th["BASE_H2"]["ret"]}
        if not tied_ok:
            mism.append(f"rolling {key}: picks differ {[p['variant'] for p in picks]} vs {[p['variant'] for p in th['picks']]}")
        if abs(h2 - th["H2"]["ret"]) > TOL or abs(bh2 - th["BASE_H2"]["ret"]) > TOL:
            mism.append(f"rolling {key} H2: {h2:.8f}/{bh2:.8f} vs builder {th['H2']['ret']:.8f}/{th['BASE_H2']['ret']:.8f}")
    c4 = all(out["rolling_0bp"][k]["beats_BASE_H2"] for k in out["rolling_0bp"])
    out["c4_mine"] = c4
    out["c4_builder"] = summ["verdict"]["c4"]
    if c4 != summ["verdict"]["c4"]:
        mism.append(f"c4 mine {c4} vs builder {summ['verdict']['c4']}")

    # ── 5) top-3-week drop, user default CONF (weeks = weekly holding periods, cut to the window) ──
    def top3(n, w):
        i0, i1 = win_idx(days, w)
        cuts = [t for t in rebal if i0 < t <= i1]
        segs = list(zip([i0] + cuts, cuts + [i1 + 1]))
        ov, bs = sims[n]["close"], base["close"]
        r_o = np.array([seg_ret(ov, a, b - 1) for a, b in segs])
        r_b = np.array([seg_ret(bs, a, b - 1) for a, b in segs])
        diff = r_o - r_b
        top = np.argsort(-diff)[:3]
        r_drop = r_o.copy()
        r_drop[top] = r_b[top]
        exc = float(np.prod(1 + r_o) - np.prod(1 + r_b))
        exc_drop = float(np.prod(1 + r_drop) - np.prod(1 + r_b))
        lab = [days[segs[i][0]] if segs[i][0] in rebal else days[max(t for t in rebal if t <= segs[i][0])]
               for i in top]
        return {"n_weeks": len(segs), "excess": exc, "excess_without_top3_weeks": exc_drop,
                "top3_weeks": lab, "top3_diffs": [float(diff[i]) for i in top]}

    th = summ["concentration"][UD]["CONF"]
    mine = top3(UD, "CONF")
    mine.update({"builder_excess": th["excess"], "builder_excess_without_top3_weeks": th["excess_without_top3_weeks"],
                 "builder_top3_weeks": th["top3_weeks"]})
    out["top3_drop_user_default_CONF"] = mine
    if abs(mine["excess"] - th["excess"]) > TOL or abs(mine["excess_without_top3_weeks"] - th["excess_without_top3_weeks"]) > TOL \
            or sorted(mine["top3_weeks"]) != sorted(th["top3_weeks"]):
        mism.append(f"top3 drop UD CONF: {mine['excess']:.6f}/{mine['excess_without_top3_weeks']:.6f} {mine['top3_weeks']} vs "
                    f"{th['excess']:.6f}/{th['excess_without_top3_weeks']:.6f} {th['top3_weeks']}")

    out["mismatches"] = mism
    out["matches"] = not mism
    with open(OUT, "w", encoding="utf8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("base_check", "grid_0bp", "c4_mine", "matches")}, ensure_ascii=False, indent=1))
    print("\n".join(mism[:30]))


if __name__ == "__main__":
    main()
