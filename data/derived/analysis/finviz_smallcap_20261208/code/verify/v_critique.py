"""Stream V task (c): adversarial checks of the test stream's conclusions, on the own simulator (v_sim).

Outputs results/verify/critique.json (+ csv side tables). Every number is computed here.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v_sim as S  # noqa: E402
import v_sources as V  # noqa: E402
import v_screen as VS  # noqa: E402

STUDY = HERE.parents[1]
OUT = STUDY / "results" / "verify"
H2 = S.WIN["H2"]
MAIN = ["S0", "S1", "S2", "S3", "S0o", "S1o", "S2o", "S3o"]


def window_ret(days, close, a, b, mask=None):
    d = np.asarray(days)
    idx = np.flatnonzero((d >= a) & (d <= b))
    start = 1.0 if idx[0] == 0 else close[idx[0] - 1]
    return float(close[idx[-1]] / start - 1)


def daily_ret(close):
    return np.r_[close[0] - 1, close[1:] / close[:-1] - 1]


def spells(gate):
    out, prev = [], True
    for i, g in enumerate(gate):
        if not g and prev:
            out.append([i, i])
        if not g:
            out[-1][1] = i
        prev = g
    return out


def abdi_ranaldo(b: pd.DataFrame):
    """Abdi & Ranaldo (2017) two-day close-high-low spread estimate (fraction of price), mean of daily estimates."""
    eta = np.log((b.high * b.low).clip(lower=1e-12)) / 2
    c = np.log(b.close)
    s2 = 4 * (c - eta) * (c - eta.shift(-1))
    return float(np.sqrt(np.maximum(s2.dropna(), 0)).mean())


def minute_open(sym, day):
    """SIP 1-minute bars 09:30-09:45 ET for one session; returns open print, 5-min VWAP, 5-min dollar volume."""
    p = V.CACHE / "min1" / f"{sym}_{day}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        try:
            b = pd.read_csv(p)
        except pd.errors.EmptyDataError:
            b = pd.DataFrame()
    else:
        head = V._alpaca_keys()
        start = pd.Timestamp(f"{day} 09:30", tz="America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        end = pd.Timestamp(f"{day} 09:45", tz="America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        params = {"symbols": sym.replace("-", "."), "timeframe": "1Min", "start": start, "end": end, "limit": 10000,
                  "adjustment": "split", "feed": "sip"}
        for attempt in range(6):
            try:
                r = requests.get("https://data.alpaca.markets/v2/stocks/bars", params=params, headers=head, timeout=40)
                if r.status_code != 429:
                    break
            except requests.RequestException:
                pass
            import time
            time.sleep(3 * (attempt + 1))
        rows = (r.json().get("bars") or {}).get(sym.replace("-", ".")) or []
        b = pd.DataFrame(rows)
        b.to_csv(p, index=False)
    if b.empty:
        return None
    b = b.sort_values("t")
    f5 = b.iloc[:5]
    vwap5 = float((f5.vw * f5.v).sum() / f5.v.sum()) if "vw" in f5 and f5.v.sum() > 0 else np.nan
    return {"open1": float(b.o.iloc[0]), "vwap5": vwap5, "dollar5": float((f5.vw * f5.v).sum()) if "vw" in f5 else np.nan,
            "range5": float(f5.h.max() / f5.l.min() - 1)}


def main():
    d, signals, trade_open, lists, M, gate = S.setup()
    desk = S.desk_plan(M)
    days = M.days
    plans, helds = {}, {}
    for v in S.VARIANTS:
        plans[v], helds[v] = S.basket_plan(M, lists[v], trade_open)
    sims = {v: S.simulate(M, gate, desk, plans[v], 0.001) for v in S.VARIANTS}
    res = {}
    base = sims["S0L"]
    h2 = {v: window_ret(days, sims[v]["close"], *H2) for v in S.VARIANTS}
    res["H2_10bp"] = h2
    res["H2_margin_vs_S0L_pp"] = {v: 100 * (h2[v] - h2["S0L"]) for v in MAIN}
    res["n_variants_beating_S0L_H2_10bp"] = int(sum(h2[v] > h2["S0L"] for v in MAIN))

    # ---- episodes (exit open -> recovery open / last close)
    sp = spells(gate)
    ep = []
    for a, b in sp:
        row = {"exit_open": days[a], "last_off": days[b], "sessions": b - a + 1}
        for v in ["S0L", "S0", "S1", "S2", "S3", "S3o"]:
            s = sims[v]
            end = s["pre"][b + 1] if b + 1 < len(days) else s["close"][b]
            row[v] = float(end / s["pre"][a] - 1)
        ep.append(row)
    res["episodes_10bp"] = ep
    off = ~gate
    # ---- monthly decomposition of H2 difference
    dd = pd.DatetimeIndex(days)
    mon = {}
    for v in ["S1", "S3o", "S3", "S2"]:
        r_v = pd.Series(daily_ret(sims[v]["close"]), index=dd)
        r_0 = pd.Series(daily_ret(base["close"]), index=dd)
        h = (dd >= H2[0]) & (dd <= H2[1])
        mv = (1 + r_v[h]).groupby(dd[h].to_period("M")).prod() - 1
        m0 = (1 + r_0[h]).groupby(dd[h].to_period("M")).prod() - 1
        diff = (mv - m0) * 100
        loo = {}
        for k in mv.index:
            keep = mv.index != k
            loo[str(k)] = 100 * (float((1 + mv[keep]).prod()) - float((1 + m0[keep]).prod()))
        # daily excess on gate-off days and block bootstrap of the H2 margin
        ex = (r_v - r_0)[h]
        exo = ex[off[h]]
        rng = np.random.default_rng(1)
        arr_v, arr_0 = r_v[h].to_numpy(), r_0[h].to_numpy()
        n = len(arr_v)
        boots = []
        for _ in range(4000):
            idx = []
            while len(idx) < n:
                s0 = rng.integers(0, n)
                idx += [(s0 + i) % n for i in range(5)]
            idx = np.array(idx[:n])
            boots.append(np.prod(1 + arr_v[idx]) - np.prod(1 + arr_0[idx]))
        boots = np.array(boots)
        mon[v] = {"month_diff_pp": {str(k): float(x) for k, x in diff.items()},
                  "leave_one_month_out_margin_pp": loo,
                  "gate_off_days_H2": int(off[h].sum()), "share_of_days_differing": float((ex.abs() > 1e-12).mean()),
                  "daily_excess_mean_bp_gate_off": float(exo.mean() * 1e4), "daily_excess_t_gate_off": float(exo.mean() / exo.std(ddof=1) * np.sqrt(len(exo))),
                  "block5_bootstrap_P_margin_gt0": float((boots > 0).mean()),
                  "block5_bootstrap_margin_p5_p95_pp": [float(np.percentile(boots, 5) * 100), float(np.percentile(boots, 95) * 100)]}
    res["H2_decomposition"] = mon
    # ---- data-snooping: best of 8 variants under a null that centres every variant's daily excess at 0
    h = (dd >= H2[0]) & (dd <= H2[1])
    ex_all = np.column_stack([daily_ret(sims[v]["close"])[h] - daily_ret(base["close"])[h] for v in MAIN])
    obs_max = max(res["H2_margin_vs_S0L_pp"].values())
    rng = np.random.default_rng(2)
    cen = ex_all - ex_all.mean(axis=0)
    n = len(cen)
    mx = []
    for _ in range(4000):
        idx = []
        while len(idx) < n:
            s0 = rng.integers(0, n)
            idx += [(s0 + i) % n for i in range(5)]
        idx = np.array(idx[:n])
        mx.append(100 * cen[idx].sum(axis=0).max())
    mx = np.array(mx)
    res["reality_check_best_of_8"] = {"observed_best_margin_pp_additive": float(100 * ex_all.sum(axis=0).max()),
                                      "null_p": float((mx >= 100 * ex_all.sum(axis=0).max()).mean()),
                                      "null_p95_pp": float(np.percentile(mx, 95)),
                                      "note": "additive sum of daily excess on H2 days, 5-day circular blocks, 4000 draws"}
    # ---- drop top-k contributing stocks (cash slot), re-simulate variant and S0L
    contrib = {}
    for v in ["S1", "S3o", "S3"]:
        s = sims[v]
        i0 = np.flatnonzero(h)[0]
        c = pd.Series(s["pnl"][h].sum(axis=0) / s["close"][i0 - 1], index=M.syms)
        names = {x for sig in signals for x in helds[v][sig]}
        c = c[[x for x in M.syms if x in names]].sort_values(ascending=False)
        out = {"top5": {k: float(x * 100) for k, x in c.head(5).items()}, "bottom3": {k: float(x * 100) for k, x in c.tail(3).items()}}
        for k in (1, 2, 3):
            drop = set(c.index[:k])
            pv, _ = S.basket_plan(M, lists[v], trade_open, drop=drop)
            p0, _ = S.basket_plan(M, lists["S0L"], trade_open, drop=drop)
            rv = window_ret(days, S.simulate(M, gate, desk, pv, 0.001)["close"], *H2)
            r0 = window_ret(days, S.simulate(M, gate, desk, p0, 0.001)["close"], *H2)
            out[f"drop_top{k}_margin_pp"] = 100 * (rv - r0)
            out[f"drop_top{k}_margin_vs_unchanged_S0L_pp"] = 100 * (rv - h2["S0L"])
        # alternative c1 reading: drop the variant's own 3 best weeks (absolute) from both paths
        wv = pd.Series(daily_ret(s["close"]), index=dd)[h]
        w0 = pd.Series(daily_ret(base["close"]), index=dd)[h]
        gv = (1 + wv).groupby(wv.index.to_period("W")).prod() - 1
        g0 = (1 + w0).groupby(w0.index.to_period("W")).prod() - 1
        best = gv.sort_values(ascending=False).index[:3]
        keep = ~gv.index.isin(best)
        out["c1_alt_own_best3_weeks"] = [str(x.end_time.date()) for x in best]
        out["c1_alt_margin_pp"] = 100 * (float((1 + gv[keep]).prod()) - float((1 + g0[keep]).prod()))
        rel = (gv - g0).sort_values(ascending=False).index[:3]
        keep2 = ~gv.index.isin(rel)
        out["c1_test_reading_rel_best3_weeks"] = [str(x.end_time.date()) for x in rel]
        out["c1_test_reading_margin_pp"] = 100 * (float((1 + gv[keep2]).prod()) - float((1 + g0[keep2]).prod()))
        contrib[v] = out
    res["concentration"] = contrib
    # ---- exposure
    res["exposure"] = {v: {"H2_avg_invested": float(sims[v]["invested"][h].mean()),
                           "gate_off_H2_avg_invested": float(sims[v]["invested"][h & off].mean())} for v in S.VARIANTS}
    # ---- execution realism for small caps actually held while the gate was off
    roster = set(pd.read_csv(STUDY / "cache/build/roster_raw.csv", dtype=str).symbol)
    entries = sorted({a for a, _ in sp} | {j for j in plans["S1"] if off[j]})
    ex_rows = []
    for v in ["S0L", "S1", "S2", "S3", "S3o"]:
        for j in entries:
            sig = max(s for s in signals if trade_open[s] <= days[j])
            for sym in helds[v][sig]:
                b = S.bars_for(sym)
                if b is None:
                    continue
                pre = b.loc[:pd.Timestamp(days[j])].iloc[-21:-1]
                mo = minute_open(S.RENAMED.get(sym, sym) if sym != "SUPN" else "SUPN", days[j])
                daily_open = float(b.open.get(pd.Timestamp(days[j]), np.nan))
                ex_rows.append({"variant": v, "entry_day": days[j], "symbol": sym, "sp600": sym in roster,
                                "cap_usd": float(d[(d.signal_date == sig) & (d.symbol == sym)].cap_usd.iloc[0]),
                                "adv20_usd": float((pre.close * pre.volume).median()),
                                "ar_spread_20d": abi if (abi := abdi_ranaldo(pre)) == abi else np.nan,
                                "open_vs_vwap5": (mo["vwap5"] / mo["open1"] - 1) if mo else np.nan,
                                "first5_dollar": mo["dollar5"] if mo else np.nan,
                                "range5": mo["range5"] if mo else np.nan,
                                "daily_open": daily_open})
    ex = pd.DataFrame(ex_rows).drop_duplicates(["variant", "entry_day", "symbol"])
    ex.to_csv(OUT / "execution_check.csv", index=False, float_format="%.6g")
    g = ex.groupby(["variant", "sp600"])
    res["execution"] = {f"{k[0]}|{'sp600' if k[1] else 'other'}": {
        "n": int(len(x)), "median_adv20_usd": float(x.adv20_usd.median()), "min_adv20_usd": float(x.adv20_usd.min()),
        "median_AR_spread_bp": float(x.ar_spread_20d.median() * 1e4), "p90_AR_spread_bp": float(x.ar_spread_20d.quantile(.9) * 1e4),
        "median_abs_open_vs_vwap5_bp": float(x.open_vs_vwap5.abs().median() * 1e4),
        "median_first5min_dollar": float(x.first5_dollar.median()), "min_first5min_dollar": float(x.first5_dollar.min()),
        "median_range5_bp": float(x.range5.median() * 1e4)} for k, x in g}
    res["execution_entry_days"] = [days[j] for j in entries]
    # ---- survivorship: names added to the S&P 600 during 2026 (latest Wikipedia revision vs frozen roster)
    c = json.load(open(V.CACHE / "wiki/sp600_latest.json", encoding="utf-8"))
    t = c["content"][c["content"].find('id="constituents"'):].split("\n|}", 1)[0]
    syms = re.findall(r"\{\{(?:nysesymbol|nasdaqsymbol|bzx link|nyse american symbol|amex)\s*\|\s*([^|}]+)", t, re.I)
    syms += re.findall(r"\{\{#invoke:Stock tickers/[^|]+\|GetURL\|([^|}]+)", t, re.I)
    latest = {x.strip().replace(".", "-") for x in syms}
    universe = set(d.symbol)
    renamed_to = set(S.RENAMED.values()) | {"SUPN"}
    adds = sorted(latest - roster - renamed_to)
    missing = [a for a in adds if a not in universe]
    deleted = sorted(roster - latest - set(S.RENAMED))
    sc = d[d.source.eq("smallcap")]
    res["roster"] = {"latest_revision": c["revid"], "latest_timestamp": c["timestamp"], "latest_count": len(latest),
                     "adds_2026_excl_renames": len(adds), "adds_already_in_sample_universe": len(adds) - len(missing),
                     "adds_missing_from_universe": missing, "roster_names_no_longer_in_index": len(deleted),
                     "deleted_names_still_screened_rows_by_month": sc[sc.symbol.isin(deleted)].groupby("signal_date").size().to_dict()}
    tickers = json.loads(V._sec_get("https://www.sec.gov/files/company_tickers.json"))
    by_tic = {r["ticker"].replace(".", "-"): int(r["cik_str"]) for r in tickers.values()}
    add_rows = []
    for a in missing:
        b = V.sip_daily(a)
        cik = by_tic.get(a)
        f = VS.filings(cik) if cik else pd.DataFrame()
        cty = VS.country_now(cik) if cik else None
        for sig in signals:
            tech = VS.technicals(b, sig) if b is not None else None
            if not tech:
                continue
            rec = {"symbol": a, "signal_date": sig, **tech, "cik": cik, "country_now": cty}
            if len(f):
                seen = f[f.filed < sig].sort_values(["filed", "period", "accn"])
                if len(seen):
                    x = seen.iloc[-1]
                    de, _ = VS.debt_equity(x.to_dict())
                    ca, cl = x.get("f_AssetsCurrent"), x.get("f_LiabilitiesCurrent")
                    sm = b.raw_close / b.close
                    sd = sm.loc[:pd.Timestamp(x.share_date)]
                    fac = float((sd.iloc[-1] if len(sd) else sm.iloc[0]) / sm.loc[:pd.Timestamp(sig)].iloc[-1])
                    fac = 1.0 if abs(fac - 1) < .01 else fac
                    age = (pd.Timestamp(sig) - pd.Timestamp(x.period)).days
                    rec.update(cr=ca / cl if pd.notna(ca) and pd.notna(cl) and cl > 0 else np.nan, de=de,
                               cap=(x.shares * fac * tech["v_close_usd"]) if pd.notna(x.shares) else np.nan, recent=0 <= age <= 170)
            add_rows.append(rec)
    ad = pd.DataFrame(add_rows)
    ad["fin_tight"] = ad.country_now.eq("US") & ad.recent.eq(True) & (ad.cr > 1.5) & (ad.de >= 0) & (ad.de < .5)
    ad["fin_original"] = ad.country_now.eq("US") & ad.recent.eq(True) & (ad.cr > 1) & (ad.de >= 0) & (ad.de < 1)
    ad["pass_S1_ex_own"] = ad.v_technical_pass & ad.fin_tight & (ad.cap > 3e8)
    ad["pass_S3o_ex_own"] = ad.v_technical_pass & ad.fin_original & (ad.cap > 3e8) & (ad.cap < 1e10)
    ad.to_csv(OUT / "roster_adds_screen.csv", index=False, float_format="%.6g")
    # would they enter the top 7?  (ownership assumed to pass: upper bound)
    intr = {}
    for v, col in (("S1", "pass_S1_ex_own"), ("S3o", "pass_S3o_ex_own")):
        rows = []
        for sig in signals:
            cut = [rv for s_, _ in lists[v][sig][:7] for rv in d[(d.signal_date == sig) & (d.symbol == s_)].relvol]
            cut7 = min(cut) if len(cut) >= 7 else 0.0
            x = ad[(ad.signal_date == sig) & ad[col]]
            ins = x[x.v_relvol > cut7].symbol.tolist()
            if ins:
                rows.append({"signal": sig, "would_enter": ins, "cut_relvol": cut7})
        intr[v] = rows
    res["roster_adds_intrusions_upper_bound"] = intr
    # re-simulate S1 / S3o with the adds merged into the universe (ownership assumed > 40%)
    resim = {}
    for v, col in (("S1", "pass_S1_ex_own"), ("S3o", "pass_S3o_ex_own")):
        lst2 = {}
        for sig in signals:
            base_l = [(s_, c_, float(d[(d.signal_date == sig) & (d.symbol == s_)].relvol.iloc[0])) for s_, c_ in lists[v][sig]]
            x = ad[(ad.signal_date == sig) & ad[col]]
            base_l += [(r.symbol, f"add_{r.symbol}", float(r.v_relvol)) for r in x.itertuples()]
            base_l.sort(key=lambda z: (-z[2], z[0]))
            lst2[sig] = [(a_, b_) for a_, b_, _ in base_l]
        extra = sorted({a_ for sig in signals for a_, _ in lst2[sig][:7]} - set(M.syms))
        if extra:
            M2 = S.Market(M.syms + extra)
            desk2 = S.desk_plan(M2)
        else:
            M2, desk2 = M, desk
        p2, held2 = S.basket_plan(M2, lst2, trade_open)
        sim2 = S.simulate(M2, gate, desk2, p2, 0.001)
        p0, _ = S.basket_plan(M2, lists["S0L"], trade_open)
        sim0 = S.simulate(M2, gate, desk2, p0, 0.001)
        resim[v] = {"H2_with_adds": window_ret(days, sim2["close"], *H2), "H2_S0L": window_ret(days, sim0["close"], *H2),
                    "margin_pp": 100 * (window_ret(days, sim2["close"], *H2) - window_ret(days, sim0["close"], *H2)),
                    "Y26_with_adds": window_ret(days, sim2["close"], *S.WIN["Y26"]),
                    "changed_baskets": {sig: held2[sig] for sig in signals if held2[sig] != helds[v][sig]}}
    res["resim_with_2026_adds"] = resim
    (OUT / "critique.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("execution",)}, indent=1, default=str)[:12000])
    print(json.dumps(res["execution"], indent=1))


if __name__ == "__main__":
    main()
