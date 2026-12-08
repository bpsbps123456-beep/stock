"""Stream A5 combo: core top-N of the weekly 7-stock rule + (7-N) sleeve slots.

py -X utf8 data/derived/analysis/core_swing_20261208/code/combo/run.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib as L  # noqa: E402
from lib import C, CE  # noqa: E402

T0 = time.time()
SEED = 20261208
N_PLACEBO = 100
NS = (3, 4, 5)
ORDERS = ("R", "W")
SLEEVES = ("S0", "S1", "S2reg", "S2ext", "S3", "S4", "S4b")
CUT = "2026-09-30"
SW = os.path.join(C.RESULTS, "trend_carry", "sleeve_weekly.parquet")


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def ut_symbols(ctx):
    s = set()
    for d in ctx.days:
        s |= set(C.time_members(d))
    return sorted(s)


def weekly_parts(ctx, core, n, sleeve, wp, sw):
    """weekly targets/labels by day index for core (+ S1 rest names or S4 trend names)."""
    tg, lab, picks = {}, {}, {}
    for day, c in core.items():
        t = ctx.days.index(day) if day in ctx.days else None
        if t is None:
            continue
        w = {"K:" + k: 1.0 / 7 for k in c["kept_keys"]}
        lb = {key: 0 for key in w}
        if sleeve == "S1":
            for k in c["rest_keys"]:
                w["K:" + k] = 1.0 / 7
                lb["K:" + k] = 1
        elif sleeve in ("S4", "S4b"):
            grades = ("S",) if sleeve == "S4" else ("S", "A")
            g = sw[(sw["rebalance_session"] == day) & (sw["grade"].isin(grades))]
            g = g.sort_values(["trend_pct", "symbol"], ascending=[False, True])
            chosen = []
            for s in g["symbol"]:
                if s in c["kept"] or "T:" + s not in wp.idx:
                    continue
                o = wp.trend_open[s][t]
                if not (np.isfinite(o) and o > 0):
                    continue
                chosen.append(s)
                if len(chosen) >= 7 - n:
                    break
            for s in chosen:
                w["T:" + s] = 1.0 / 7
                lb["T:" + s] = 1
            picks[day] = chosen
        tg[t], lab[t] = w, lb
    return tg, lab, picks


def build_all(ctx, cands, sw, wp, minpx, ns=NS, orders=ORDERS, sleeves=SLEEVES, nomargin=False, core_cost=L.CORE_COST):
    sims, extra = {}, {}
    for n in ns:
        for order in orders:
            core = ctx.core_tickers(n, order)
            for sl in sleeves:
                name = f"N{n}{order}_{sl}"
                tg, lab, picks = weekly_parts(ctx, core, n, sl, wp, sw)
                trades, info = None, {}
                if sl in ("S2reg", "S2ext", "S3"):
                    trades, info = L.select_trades(ctx, cands[sl], core, 7 - n)
                sim = L.simulate_account(ctx, wp, tg, lab, trades, minpx, core_cost=core_cost, nomargin=nomargin)
                sims[name] = sim
                extra[name] = {"trades": trades, "select_info": info, "picks": picks, "core": core}
    return sims, extra


def score_sel(m):
    return m["ret"] / abs(m["mdd"]) if m["mdd"] < 0 else np.inf


def rolling(days, closes: dict, lookback_m):
    names = list(closes)
    ms = [i for i, d in enumerate(days) if i == 0 or d[:7] != days[i - 1][:7]]
    mi = {days[i][:7]: i for i in ms}
    allm = sorted(mi)
    months = [m for m in allm if m >= "2026-04"]
    curve = np.full(len(days), np.nan)
    v = 1.0
    picks = []

    def c_at(n, i):
        return 1.0 if i < 0 else closes[n][i]

    for j, m in enumerate(months):
        i0 = mi[m]
        i1 = mi[months[j + 1]] - 1 if j + 1 < len(months) else len(days) - 1
        pos = allm.index(m)
        back = allm[pos - lookback_m] if pos - lookback_m >= 0 else None
        s_prev = (mi[back] - 1) if back is not None else -1
        score = {n: c_at(n, i0 - 1) / c_at(n, s_prev) - 1 for n in names}
        best = max(names, key=lambda n: (score[n], -names.index(n)))
        picks.append({"month": m, "variant": best, "trailing_ret": float(score[best])})
        for i in range(i0, i1 + 1):
            v *= closes[best][i] / c_at(best, i - 1)
            curve[i] = v
    return curve, picks, mi[months[0]]


def curve_window(days, curve, name, first):
    a, b = C.WINDOWS[name]
    d = np.asarray(days)
    idx = np.flatnonzero((d >= a) & (d <= b) & (np.arange(len(d)) >= first))
    if not len(idx):
        return None
    i0, i1 = idx[0], idx[-1]
    start = curve[i0 - 1] if i0 > first else 1.0
    c = np.r_[start, curve[i0:i1 + 1]]
    return {"ret": float(c[-1] / c[0] - 1), "mdd": float((c / np.maximum.accumulate(c) - 1).min()),
            "from": days[i0], "to": days[i1]}


# ───────────────────────── placebo ─────────────────────────
def x1_eligible(M):
    n = len(M["mts"])
    return M["nxt_x1"][:n] == np.arange(n)


def placebo_symbol(ctx, taken, core, minpx, rng):
    """P1: same entry/exit times and count, random U_T symbol (not core, not already held in the sleeve)."""
    rows = []
    held = []  # (sym, t_out)
    for r in taken.sort_values("t_in").itertuples(index=False):
        rf = ctx.in_force(r.in_day)
        kept = set(core[rf]["kept"]) if rf else set()
        held = [(s, o) for s, o in held if o > r.t_in]
        pool = [s for s in C.time_members(r.in_day) if s not in kept and s not in {h[0] for h in held}]
        for _ in range(40):
            s = pool[rng.integers(len(pool))]
            M = minpx.arrays(s)
            if M is None:
                continue
            i = int(np.searchsorted(M["mts"], r.t_in))
            if i >= len(M["mts"]) or M["mts"][i] - r.t_in > 60 * L.NS_MIN:
                continue
            if r.t_out == np.iinfo(np.int64).max:
                j, xo = None, np.iinfo(np.int64).max
            else:
                j = int(np.searchsorted(M["mts"], r.t_out))
                xo = int(M["mts"][j]) if j < len(M["mts"]) else np.iinfo(np.int64).max
            rows.append({"symbol": s, "t_in": int(M["mts"][i]), "t_out": xo, "entry_px": float(M["mop"][i]),
                         "exit_px": float(M["mop"][j]) if (j is not None and j < len(M["mts"])) else np.nan,
                         "ce": C.COST_REG if M["mreg"][i] else C.COST_EXT,
                         "cx": (C.COST_REG if M["mreg"][j] else C.COST_EXT) if (j is not None and j < len(M["mts"])) else 0.0,
                         "in_day": r.in_day})
            held.append((s, xo))
            break
    return pd.DataFrame(rows)


def placebo_timing(ctx, taken, core, minpx, rng, slots, last_close_ns):
    """P2: same symbol, random X1-allowed entry minute in the same calendar month, same holding time;
    then the same slot allocation (count can differ, reported)."""
    rows = []
    for r in taken.itertuples(index=False):
        M = minpx.arrays(r.symbol)
        el = x1_eligible(M)
        month = (M["mday"] * L.NS_DAY).astype("datetime64[ns]").astype("datetime64[M]")
        m0 = np.datetime64(pd.Timestamp(r.in_day).to_period("M").start_time, "M")
        cand = np.flatnonzero(el & (month == m0) & (M["mts"] < last_close_ns) & (M["mday"] >= L.XE.FIRST_DAY))
        if not len(cand):
            continue
        i = int(cand[rng.integers(len(cand))])
        if r.t_out == np.iinfo(np.int64).max:
            xo, xp, cx = np.iinfo(np.int64).max, np.nan, 0.0
        else:
            dur = int(r.t_out) - int(r.t_in)
            j0 = int(np.searchsorted(M["mts"], M["mts"][i] + dur))
            j = int(M["nxt_x1"][min(j0, len(M["mts"]))])
            if j >= len(M["mts"]):
                xo, xp, cx = np.iinfo(np.int64).max, np.nan, 0.0
            else:
                xo, xp, cx = int(M["mts"][j]), float(M["mop"][j]), C.COST_REG if M["mreg"][j] else C.COST_EXT
        day = str(pd.Timestamp(int(M["mts"][i]), tz="UTC").tz_convert(C.ET).date())
        rows.append({"symbol": r.symbol, "t_in": int(M["mts"][i]), "t_out": xo, "entry_px": float(M["mop"][i]),
                     "exit_px": xp, "ce": C.COST_REG if M["mreg"][i] else C.COST_EXT, "cx": cx, "in_day": day})
    df = pd.DataFrame(rows)
    sel, _ = L.select_trades(ctx, df, core, slots)
    return sel


def pctile(x, dist):
    dist = np.asarray(dist)
    return float(np.mean(dist < x) + 0.5 * np.mean(dist == x))


def r4(x):
    return None if x is None else round(float(x), 6)


def main():
    os.makedirs(L.OUT, exist_ok=True)
    os.makedirs(L.CACHE, exist_ok=True)
    ctx = L.Ctx()
    days = ctx.days
    log("days", days[0], days[-1], len(days), "rebalances", len(ctx.dec))
    sw = pd.read_parquet(SW)
    wp = L.WeeklyPanel(ctx, sorted(sw["symbol"].unique()))
    minpx = L.MinPx()
    syms = ut_symbols(ctx)
    log("U_T symbols", len(syms), "weekly keys", len(wp.keys))
    missing_trend = sorted(set(sw["symbol"]) - {k[2:] for k in wp.keys if k.startswith("T:")})

    cands = {}
    for sl, cfg in (("S2reg", L.CFG_S2_REG), ("S2ext", L.CFG_S2_EXT), ("S3", L.CFG_S3)):
        cands[sl] = L.candidate_trades(ctx, cfg, syms)
        log(sl, cfg.cid, "candidate trades", len(cands[sl]))

    # baseline (A1 BASE, orig weights, 10bp) and reproduction checks
    base = CE.simulate(ctx.book, ctx.panel, {k: d["target"] for k, d in ctx.dec.items()}, ctx.k0, cost=L.CORE_COST)
    base0 = CE.simulate(ctx.book, ctx.panel, {k: d["target"] for k, d in ctx.dec.items()}, ctx.k0, cost=0.0)
    a1_base = pd.read_csv(os.path.join(C.RESULTS, "core_topn", "equity_BASE.csv"))
    err_base = float(np.max(np.abs(a1_base["close_10bp"].to_numpy() - base["close"])))

    sims, extra = build_all(ctx, cands, sw, wp, minpx)
    log("variants", len(sims))
    checks = {"baseline_vs_A1_csv_max_abs": err_base}
    for n in NS:
        for o in ORDERS:
            a1 = pd.read_csv(os.path.join(C.RESULTS, "core_topn", f"equity_K_slot_{o}_N{n}.csv"))
            checks[f"N{n}{o}_S0_vs_A1_K_slot_10bp_max_abs"] = float(np.max(np.abs(a1["close_10bp"].to_numpy() - sims[f"N{n}{o}_S0"]["close"])))
    a17 = pd.read_csv(os.path.join(C.RESULTS, "core_topn", "equity_K_slot_R_N7.csv"))
    checks["S1_vs_A1_K_slot_R_N7_10bp_max_abs"] = float(np.max(np.abs(a17["close_10bp"].to_numpy() - sims["N4R_S1"]["close"])))
    log("checks", checks)

    # metrics
    summ = {name: L.all_windows(days, s) for name, s in sims.items()}
    summ_base = {w: CE.window_metrics(days, base, w) for w in C.WINDOWS}
    summ_base0 = {w: CE.window_metrics(days, base0, w) for w in C.WINDOWS}
    for name, s in sims.items():
        summ[name]["_min_cash_frac"] = s["min_cash_frac"]
        summ[name]["_select_info"] = extra[name]["select_info"]

    # files
    for name, s in sims.items():
        pd.DataFrame({"session": days, "open": s["open"], "close": s["close"],
                      "sleeve_value": s["sleeve_val"], "cum_sleeve_pnl": s["cum_sleeve_pnl"],
                      "cum_core_pnl": s["cum_core_pnl"], "sleeve_entries": s["n_entries"]}).to_csv(
            os.path.join(L.OUT, f"equity_{name}.csv"), index=False, float_format="%.10f")
        tr = extra[name]["trades"]
        if tr is not None and len(tr):
            cols = ["symbol", "entry_sig", "entry_fill", "entry_px", "exit_sig", "exit_fill", "exit_px", "reason",
                    "bars_held", "net", "entry_ext", "exit_ext", "delayed", "_prio"]
            tr[cols].to_csv(os.path.join(L.OUT, f"trades_{name}.csv"), index=False)
        if extra[name]["picks"]:
            pd.DataFrame([{"rebalance_session": d, "symbols": " ".join(v)} for d, v in extra[name]["picks"].items()]).to_csv(
                os.path.join(L.OUT, f"picks_{name}.csv"), index=False)
    pd.DataFrame({"session": days, "open": base["value"], "close": base["close"], "open_0bp": base0["value"],
                  "close_0bp": base0["close"]}).to_csv(os.path.join(L.OUT, "equity_BASE.csv"), index=False, float_format="%.10f")
    log("files written")

    # forward (i): choose on SEL by ret/|MDD|
    names = list(sims)
    ranked = sorted(names, key=lambda n: -score_sel(summ[n]["SEL"]))
    best = ranked[0]
    fwd = {"rule": "SEL ret/|MDD| over 42 combo variants (pre-declared)", "chosen": best,
           "chosen_sel_score": score_sel(summ[best]["SEL"]),
           "top10": [(n, score_sel(summ[n]["SEL"])) for n in ranked[:10]],
           "chosen_metrics": {w: summ[best][w] for w in ("SEL", "CONF", "Q", "Y26", "JUL", "OCTNOV", "REB")},
           "baseline_metrics": {w: summ_base[w] for w in ("SEL", "CONF", "Q", "Y26")},
           "baseline_sel_score": score_sel(summ_base["SEL"])}
    # forward (ii): rolling monthly
    closes = {n: sims[n]["close"] for n in names}
    roll = {}
    for lb in (3, 1):
        curve, picks, fi = rolling(days, closes, lb)
        # 기준 곡선을 이동 검증 시작(4월 첫 세션 직전 종가)에 맞춰 1.0으로 다시 맞춘다. 전에는 연초 1.0을 그대로 써서
        # '4~12월 기준'이 연간 수익(+156.4%)으로 잘못 나왔다(2026-12-08 V2 지적, 바른 값 +81.8%).
        bc = np.asarray(base["close"], float)
        base_rebased = np.where(np.arange(len(bc)) >= fi, bc / bc[fi - 1], np.nan)
        roll[f"trail{lb}m"] = {"picks": picks,
                               **{w: curve_window(days, curve, w, fi) for w in ("Y26", "CONF", "Q", "OCTNOV", "REB")},
                               "baseline": {w: curve_window(days, base_rebased, w, fi) for w in ("Y26", "CONF", "Q")},
                               "note": "Y26 here = from first rolling month (April) to 12-07; no switch cost charged"}
    log("forward done", best)

    # sensitivities for the headline (N4R)
    sens = {}
    s_nm, _ = build_all(ctx, cands, sw, wp, minpx, ns=(4,), orders=("R",), sleeves=("S2reg", "S2ext", "S3"), nomargin=True)
    for k, s in s_nm.items():
        sens[k + "_nomargin"] = {w: L.window_metrics(days, s, w) for w in ("Y26", "SEL", "CONF", "Q")}
        sens[k + "_nomargin"]["min_cash_frac"] = s["min_cash_frac"]
    cands0 = {sl: L.candidate_trades(ctx, cfg, syms, cost_reg=0.0, cost_ext=0.0)
              for sl, cfg in (("S2reg", L.CFG_S2_REG), ("S2ext", L.CFG_S2_EXT), ("S3", L.CFG_S3))}
    s0c, _ = build_all(ctx, cands0, sw, wp, minpx, ns=(4,), orders=("R",), sleeves=SLEEVES, core_cost=0.0)
    for k, s in s0c.items():
        sens[k + "_cost0"] = {w: L.window_metrics(days, s, w) for w in C.WINDOWS}
    sens["BASE_cost0"] = summ_base0
    log("sensitivities done")

    # placebo of S2 (N4R, reg and ext): P1 random symbol same times; P2 same symbol random time in month
    rng = np.random.default_rng(SEED)
    plac = {}
    head = 4
    core4 = extra["N4R_S0"]["core"]
    wk_tg, wk_lab, _ = weekly_parts(ctx, core4, head, "S0", wp, sw)
    for sl in ("S2reg", "S2ext", "S3"):
        name = f"N4R_{sl}"
        taken = extra[name]["trades"]
        actual = {w: summ[name][w]["ret"] for w in C.WINDOWS}
        for ptype in ("P1_symbol", "P2_timing"):
            dist = {w: [] for w in C.WINDOWS}
            counts = []
            for _ in range(N_PLACEBO):
                if ptype == "P1_symbol":
                    ptr = placebo_symbol(ctx, taken, core4, minpx, rng)
                else:
                    ptr = placebo_timing(ctx, taken, core4, minpx, rng, 7 - head, int(ctx.close_ns[-1]))
                counts.append(len(ptr))
                s = L.simulate_account(ctx, wp, wk_tg, wk_lab, ptr, minpx)
                for w in C.WINDOWS:
                    dist[w].append(L.window_metrics(days, s, w)["ret"])
            plac[f"{name}_{ptype}"] = {
                "n_draws": N_PLACEBO, "actual_trades": int(len(taken)),
                "placebo_trades_mean": float(np.mean(counts)), "placebo_trades_min": int(np.min(counts)),
                "percentile": {w: pctile(actual[w], dist[w]) for w in C.WINDOWS},
                "placebo_median": {w: float(np.median(dist[w])) for w in C.WINDOWS},
                "placebo_p05_p95": {w: [float(np.percentile(dist[w], 5)), float(np.percentile(dist[w], 95))] for w in C.WINDOWS},
                "actual": actual}
            log("placebo", name, ptype, {w: round(plac[f'{name}_{ptype}']['percentile'][w], 3) for w in ("Y26", "SEL", "CONF", "Q")})

    # lookahead: truncate all data after CUT, rebuild headline variants, compare through CUT
    ctx_c = L.Ctx(cut=CUT)
    wp_c = L.WeeklyPanel(ctx_c, sorted(sw["symbol"].unique()))
    sw_c = sw[sw["rebalance_session"] <= CUT]
    minpx_c = L.MinPx(cut=CUT)
    cands_c = {sl: L.candidate_trades(ctx_c, cfg, syms)
               for sl, cfg in (("S2reg", L.CFG_S2_REG), ("S2ext", L.CFG_S2_EXT), ("S3", L.CFG_S3))}
    sims_c, extra_c = build_all(ctx_c, cands_c, sw_c, wp_c, minpx_c, ns=(4,), orders=("R",))
    nc = len(ctx_c.days)
    la = {"cut": CUT, "days_compared": nc, "variants": {}}
    assert ctx_c.days == days[:nc]
    base_c = CE.simulate(ctx_c.book, ctx_c.panel, {k: d["target"] for k, d in ctx_c.dec.items()}, ctx_c.k0, cost=L.CORE_COST)
    la["variants"]["BASE"] = {"max_abs_close_diff": float(np.max(np.abs(base_c["close"][:nc] - base["close"][:nc])))}
    for k, s in sims_c.items():
        d = float(np.max(np.abs(s["close"] - sims[k]["close"][:nc])))
        rec = {"max_abs_close_diff": d}
        t_full, t_cut = extra[k]["trades"], extra_c[k]["trades"]
        if t_full is not None:
            cut_ns = int(ctx_c.close_ns[-1])
            a = t_full[t_full["t_in"] < cut_ns][["symbol", "t_in", "entry_px"]].reset_index(drop=True)
            b = t_cut[t_cut["t_in"] < cut_ns][["symbol", "t_in", "entry_px"]].reset_index(drop=True)
            rec["entries_before_cut_identical"] = bool(a.equals(b))
            rec["n_entries_before_cut"] = int(len(a))
        la["variants"][k] = rec
    la["all_identical"] = all(v["max_abs_close_diff"] < 1e-12 and v.get("entries_before_cut_identical", True)
                              for v in la["variants"].values())
    log("lookahead", la["all_identical"])

    meta = {
        "days": [days[0], days[-1], len(days)], "rebalances": len(ctx.dec),
        "u_t_symbols": len(syms), "trend_symbols_missing_prices": missing_trend,
        "variants": len(sims), "distinct_note": "S1 is the same book for every N/order (= equal-slot 7 = A1 K_slot_N7)",
        "configs": {"S2reg": L.CFG_S2_REG.cid, "S2ext": L.CFG_S2_EXT.cid, "S3": L.CFG_S3.cid},
        "candidate_trades": {k: int(len(v)) for k, v in cands.items()},
        "costs": "core/S1/S4 weekly: 0.10% one-way x traded weight; intraday sleeve: common.fill_cost (0.10% reg, 0.25% outside)",
        "checks": checks,
        "n_placebo": N_PLACEBO,
    }
    out = {"meta": meta, "baseline": summ_base, "variants": summ, "forward_sel": fwd, "rolling": roll,
           "sensitivity": sens, "placebo": plac, "lookahead": la}
    with open(os.path.join(L.OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    log("done")


if __name__ == "__main__":
    main()
