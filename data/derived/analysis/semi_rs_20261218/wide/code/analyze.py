"""5세대 판정·표(BRIEF §4~6). engine.py 결과를 읽는다. 실행: py analyze.py → ../results/main/summary.json 등"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E  # noqa: E402

OUT = E.OUT
U = E.UNIVERSES
EXP = [u for u in U if u != "U51"]
PER = {"P1": ("2026-01-02", "2026-04-30"), "P2": ("2026-05-01", "2026-06-30"), "P3": ("2026-07-01", "2026-10-30"),
       "P4": ("2026-11-02", "2026-12-17"), "Q4": ("2026-10-01", "2026-12-17"), "Y26": ("2026-01-02", "2026-12-17"),
       "Y25": ("2025-03-10", "2025-12-31")}


def cum(s):
    return float(np.prod(1 + np.asarray(s, float)) - 1)


def load(k=3):
    d = {u: pd.read_parquet(os.path.join(OUT, f"daily_{u}_K{k}.parquet")) for u in U}
    idx = d["U51"].index
    for u in U:
        assert d[u].index.equals(idx), u   # 같은 진입일
    return d


def sl(s, a, b):
    return s[(s.index >= a) & (s.index <= b)]


def mdd(r):
    v = np.cumprod(1 + np.asarray(r, float))
    peak = np.maximum.accumulate(np.concatenate([[1.0], v]))[1:]
    return float((v / peak - 1).min())


def judge(d, bench):
    res = {"periods": {}, "criteria": {}, "monthly": {}}
    base = d["U51"]["ret"]
    for name, (a, b) in PER.items():
        row = {}
        for u in U:
            r, ew = sl(d[u]["ret"], a, b), sl(d[u]["ew"], a, b)
            row[u] = {"cum": round(cum(r) * 100, 2), "ew": round(cum(ew) * 100, 2),
                      "vs_ew_pp": round((cum(r) - cum(ew)) * 100, 2),
                      "delta_vs_U51_pp": round((cum(r) - cum(sl(base, a, b))) * 100, 2), "n": int(len(r)),
                      "mdd": round(mdd(r) * 100, 2), "sd_daily": round(float(np.std(r)) * 100, 3)}
        for bsym in ("QQQ", "SOXX", "SPY"):
            bs = bench[bsym].reindex(sl(base, a, b).index)
            row[bsym] = round(cum(bs.fillna(0)) * 100, 2)
        res["periods"][name] = row
    months = sorted({x[:7] for x in d["U51"].index if x.startswith("2026")})
    for u in EXP:
        P = res["periods"]
        y26 = sl(d[u]["ret"], *PER["Y26"])
        b26 = sl(base, *PER["Y26"])
        gap = y26 - b26
        bd = gap.idxmax()
        wo = (cum(y26.drop(bd)) - cum(b26.drop(bd))) * 100
        mon = {}
        for m in months:
            a, b = m + "-01", m + "-31"
            mon[m] = round((cum(sl(d[u]["ret"], a, b)) - cum(sl(base, a, b))) * 100, 2)
        npos = sum(1 for v in mon.values() if v > 0)
        c = {"1_Y26": P["Y26"][u]["delta_vs_U51_pp"], "2_Q4": P["Q4"][u]["delta_vs_U51_pp"],
             "3_P1": P["P1"][u]["delta_vs_U51_pp"], "4_Y25": P["Y25"][u]["delta_vs_U51_pp"],
             "5_Y26_without_best_day": round(wo, 2), "5_best_day": bd, "5_best_day_gap_pp": round(float(gap.max()) * 100, 2),
             "6_months_positive": f"{npos}/{len(months)}"}
        passed = [c["1_Y26"] > 0, c["2_Q4"] > 0, c["3_P1"] > 0, c["4_Y25"] > 0, c["5_Y26_without_best_day"] > 0, npos >= 7]
        c["pass"] = passed
        c["verdict"] = "확대가 낫다 — 관찰 후보" if all(passed) else "확대 이득 없음 — 연구 기록"
        res["criteria"][u] = c
        res["monthly"][u] = mon
        # 33진입일 이동 Δ 양수 비율(2026)
        r = sl(d[u]["ret"], "2025-11-01", "2026-12-17")
        bb = sl(base, "2025-11-01", "2026-12-17")
        lr = np.log1p(r) - np.log1p(bb)
        roll = lr.rolling(33).sum()
        roll = roll[roll.index >= "2026-01-02"].dropna()
        res["criteria"][u]["rolling33_positive_2026"] = round(float((roll > 0).mean()) * 100, 1)
    res["monthly"]["U51_cum"] = {m: round(cum(sl(base, m + "-01", m + "-31")) * 100, 2) for m in months}
    return res


def moving_select(d, look=42):
    """매달 첫 진입일 F의 종목은 그 전날(마지막 진입일 L) 종가에 정한다. 그때 아는 것은 L 전날까지 진입분 수익이다
    (L 진입분은 F 시가에 끝난다). 그래서 창은 F 앞 look+1 ~ 2번째 진입일(검토자 지적 M1, 2026-12-19 고침)."""
    idx = d["U51"].index
    months = sorted({x[:7] for x in idx})
    ret = pd.Series(np.nan, index=idx)
    chosen = {}
    for m in months:
        mi = [i for i, x in enumerate(idx) if x.startswith(m)]
        first = mi[0]
        if first < look + 1:
            continue
        win = idx[first - look - 1:first - 1]
        best = max(U, key=lambda u: (cum(d[u]["ret"].loc[win]), -U.index(u)))
        chosen[m] = best
        ret.iloc[mi] = d[best]["ret"].iloc[mi].to_numpy()
    out = {"chosen": chosen}
    base = d["U51"]["ret"]
    for name in ("P1", "P2", "P3", "P4", "Q4", "Y26", "Y25"):
        a, b = PER[name]
        r = sl(ret, a, b)
        if r.isna().any():
            out[name] = None
            continue
        out[name] = {"cum": round(cum(r) * 100, 2), "delta_vs_U51_pp": round((cum(r) - cum(sl(base, a, b))) * 100, 2)}
    return out


def k_sens():
    out = {}
    for k in (1, 5, 10):
        d = load(k)
        out[f"K{k}"] = {}
        for name in ("P1", "Q4", "Y26", "Y25"):
            a, b = PER[name]
            base = cum(sl(d["U51"]["ret"], a, b))
            out[f"K{k}"][name] = {u: {"cum": round(cum(sl(d[u]["ret"], a, b)) * 100, 2),
                                      "delta_vs_U51_pp": round((cum(sl(d[u]["ret"], a, b)) - base) * 100, 2)} for u in U}
    return out


def spread_sens(d, k=3):
    """편도 c: 날마다 바뀐 비중만큼 사고판다(같은 종목을 이어 들면 거래 없음). r_net = r − c × 회전율."""
    out = {}
    for u in U:
        p = pd.read_csv(os.path.join(OUT, f"picks_{u}.csv"))
        p = p[(p["rank"] <= k) & p.held]
        hold = p.groupby("entry_date")["ticker"].apply(set)
        idx = d[u].index
        turn = []
        prev = set()
        for x in idx:
            cur = hold.get(x, set())
            w_new = {t: 1 / len(cur) for t in cur} if cur else {}
            w_old = {t: 1 / len(prev) for t in prev} if prev else {}
            names = set(w_new) | set(w_old)
            turn.append(sum(abs(w_new.get(t, 0) - w_old.get(t, 0)) for t in names))
            prev = cur
        turn = pd.Series(turn, index=idx)
        out[u] = {"avg_daily_turnover": round(float(turn.mean()), 3)}
        for c in (0.001, 0.0025):
            net = d[u]["ret"] - c * turn
            out[u][f"{c * 100:g}%"] = {n: round(cum(sl(net, *PER[n])) * 100, 2) for n in ("Q4", "Y26", "Y25")}
    return out


def pick_profile(k=3):
    """고른 종목 성격: 결정일 종가·DV20, DV20 < $20M 비율, U115·U51 출신 비율, 서로 다른 종목 수, 기여 상위."""
    st = E.symbols_table()
    u51, u115 = set(st.loc[st.semi51, "symbol"]), set(st.loc[st.ai115, "symbol"])
    DV = np.load(os.path.join(E.CACHE, "wide_dv20.npy"))
    raw = pd.read_parquet(os.path.join(E.CACHE, "alp1d_wide_raw.parquet"), columns=["symbol", "date", "Close"])
    rawc = raw.set_index(["symbol", "date"])["Close"]
    T = pd.read_csv(os.path.join(E.CACHE, "wide_panel_tickers.csv")).iloc[:, 0].tolist()
    tix = {t: i for i, t in enumerate(T)}
    days = [str(x) for x in E.yahoo_days()]
    dix = {d: i for i, d in enumerate(days)}
    out = {}
    for u in U:
        p = pd.read_csv(os.path.join(OUT, f"picks_{u}.csv"))
        p = p[(p["rank"] <= k) & (p.entry_date >= "2025-03-10") & (p.entry_date <= "2026-12-17")]
        dv = np.array([DV[tix[t], dix[d]] for t, d in zip(p.ticker, p.decision_date)])
        h = p[p.held].copy()
        h["contrib"] = np.log1p(h.ret) / k
        y26 = h[h.entry_date >= "2026-01-02"]
        top = y26.groupby("ticker")["contrib"].sum().sort_values(ascending=False)
        out[u] = {"picks": int(len(p)), "distinct": int(p.ticker.nunique()),
                  "median_decision_px_raw": round(float(np.nanmedian([rawc.get((t, d), np.nan) for t, d in zip(p.ticker, p.decision_date)])), 2),
                  "median_dv20_musd": round(float(np.median(dv)) / 1e6, 1),
                  "share_dv20_lt_20m": round(float((dv < 20e6).mean()) * 100, 1),
                  "share_in_U115": round(float(p.ticker.isin(u115).mean()) * 100, 1),
                  "share_in_U51": round(float(p.ticker.isin(u51).mean()) * 100, 1),
                  "not_held": int((~p.held).sum()), "exit_fallback": int(p.exit_fallback.sum()),
                  "top5_contrib_2026_logpp": {t: round(v * 100, 2) for t, v in top.head(5).items()},
                  "bottom5_contrib_2026_logpp": {t: round(v * 100, 2) for t, v in top.tail(5).items()},
                  "abs_ret_gt_30pct": int((h.ret.abs() > 0.3).sum()),
                  "ANT_picks": int((p.ticker == "ANT").sum()), "PLTR_picks": int((p.ticker == "PLTR").sum())}
        # 가장 큰 기여 종목 하나를 빼면(그 종목 매수를 빼고 나머지 평균) 2026 Δ
        if u != "U51" and len(top):
            drop = top.index[0]
            hh = h[h.ticker != drop]
            r = hh.groupby("entry_date")["ret"].mean()
            d = load(k)
            r = r.reindex(d[u].index).fillna(0.0)
            base = d["U51"]["ret"]
            out[u]["Y26_delta_without_top_name"] = {"name": drop, "pp": round(
                (cum(sl(r, *PER["Y26"])) - cum(sl(base, *PER["Y26"]))) * 100, 2)}
    return out


def big_trades(k=3):
    """|수익| > 30% 거래와 Alpaca 일봉 시가 대조(잘못 찍힌 체결 확인), 고른 종목 전부의 시가 차 > 2% 건수."""
    al = pd.read_parquet(os.path.join(E.CACHE, "alp1d_wide.parquet"))[["symbol", "date", "Open"]]
    ao = al.set_index(["symbol", "date"])["Open"]
    days = [str(x) for x in E.yahoo_days()]
    nxt = {days[i]: days[i + 1] for i in range(len(days) - 1)}
    out = {}
    for u in U:
        p = pd.read_csv(os.path.join(OUT, f"picks_{u}.csv"))
        p = p[(p["rank"] <= k) & p.held & (p.entry_date >= "2025-03-10") & (p.entry_date <= "2026-12-17")].copy()
        p["exit_date"] = p.entry_date.map(nxt)
        p["a_ent"] = [ao.get((t, d), np.nan) for t, d in zip(p.ticker, p.entry_date)]
        p["a_ex"] = [ao.get((t, d), np.nan) for t, d in zip(p.ticker, p.exit_date)]
        de = (p.entry_px / p.a_ent - 1).abs()
        dx = (p.exit_px / p.a_ex - 1).abs()
        p["ret_alpaca_open"] = p.a_ex / p.a_ent - 1
        big = p[p.ret.abs() > 0.3]
        out[u] = {"n": int(len(p)), "entry_open_diff_gt_2pct": int((de > 0.02).sum()),
                  "exit_open_diff_gt_2pct": int((dx > 0.02).sum()), "alpaca_missing": int(p.a_ent.isna().sum()),
                  "big": big[["entry_date", "ticker", "entry_px", "exit_px", "ret", "a_ent", "a_ex", "ret_alpaca_open"]]
                  .round(4).to_dict("records")}
        # Alpaca 일봉 시가로 다시 잰 누적(설명용)
        r2 = p.assign(r2=p.ret_alpaca_open.fillna(p.ret)).groupby("entry_date")["r2"].mean()
        d = load(k)
        r2 = r2.reindex(d[u].index).fillna(0.0)
        out[u]["alpaca_open_cum"] = {n: round(cum(sl(r2, *PER[n])) * 100, 2) for n in ("Q4", "Y26", "Y25")}
    return out


def source_check():
    """BRIEF §6 (나): Yahoo U51 vs Alpaca 5분봉 U51(3세대 결과) 고른 종목이 다른 날 비율과 누적 차이."""
    out = {}
    A2 = os.path.join(E.F, "accel2", "results", "indep")
    y = pd.read_csv(os.path.join(OUT, "picks_U51.csv"))
    y = y[y["rank"] <= 3]
    for yr, ref, a, b in ((2026, "picks_2026.csv", "2026-05-08", "2026-12-16"), (2025, "picks_2025.csv", "2025-03-10", "2025-12-30")):
        o = pd.read_csv(os.path.join(A2, ref))
        o = o[(o.entry_date >= a) & (o.entry_date <= b)]
        yy = y[(y.entry_date >= a) & (y.entry_date <= b)]
        so = o.groupby("entry_date")["ticker"].apply(frozenset)
        sy = yy.groupby("entry_date")["ticker"].apply(frozenset)
        com = so.index.intersection(sy.index)
        same_set = sum(so[x] == sy[x] for x in com)
        overlap = np.mean([len(so[x] & sy[x]) / 3 for x in com])
        ro = o[o.held].groupby("entry_date")["ret"].mean().reindex(com).fillna(0)
        ry = yy[yy.held].groupby("entry_date")["ret"].mean().reindex(com).fillna(0)
        out[str(yr)] = {"days": int(len(com)), "same_set_days_pct": round(same_set / len(com) * 100, 1),
                        "avg_overlap_pct": round(float(overlap) * 100, 1),
                        "cum_alpaca": round(cum(ro) * 100, 2), "cum_yahoo": round(cum(ry) * 100, 2)}
    return out


def bootstrap(d, reps=5000, block=10):
    """설명용: 일별 log(1+U) − log(1+U51)을 10일 묶음으로 되뽑아 합이 0보다 큰 비율(정상 정지 아님, 고정 길이 블록)."""
    rng = np.random.default_rng(20261219)
    out = {}
    for u in EXP:
        out[u] = {}
        for name in ("P1", "Q4", "Y26", "Y25"):
            a, b = PER[name]
            x = (np.log1p(sl(d[u]["ret"], a, b)) - np.log1p(sl(d["U51"]["ret"], a, b))).to_numpy()
            n = len(x)
            nb = int(np.ceil(n / block))
            starts = rng.integers(0, n - block + 1, size=(reps, nb))
            sums = np.array([x[(s[:, None] + np.arange(block)).ravel()[:n]].sum() for s in starts])
            out[u][name] = {"obs_logsum": round(float(x.sum()), 3), "p_gt0": round(float((sums > 0).mean()), 3)}
    return out


def openfix_sens():
    """민감도: Yahoo 시가가 Alpaca 공식 시가와 2% 넘게 다른 칸을 Alpaca로 바꾼 판에서 다시 잰 K3."""
    d = {u: pd.read_parquet(os.path.join(OUT, f"daily_{u}_K3_openfix.parquet")) for u in U}
    out = {}
    for name in ("P1", "Q4", "Y26", "Y25"):
        a, b = PER[name]
        base = cum(sl(d["U51"]["ret"], a, b))
        out[name] = {u: {"cum": round(cum(sl(d[u]["ret"], a, b)) * 100, 2),
                         "delta_vs_U51_pp": round((cum(sl(d[u]["ret"], a, b)) - base) * 100, 2),
                         "vs_ew_pp": round((cum(sl(d[u]["ret"], a, b)) - cum(sl(d[u]["ew"], a, b))) * 100, 2)} for u in U}
    return out


def main():
    d = load(3)
    bench = pd.read_parquet(os.path.join(OUT, "bench.parquet"))
    s = judge(d, bench)
    s["moving_select_42"] = moving_select(d, 42)
    s["k_sensitivity"] = k_sens()
    s["spread_sensitivity"] = spread_sens(d)
    s["pick_profile"] = pick_profile()
    s["big_trades"] = big_trades()
    s["source_check_U51"] = s_ = source_check()
    s["bootstrap_delta"] = bootstrap(d)
    s["openfix_sensitivity"] = openfix_sens()
    s["members"] = json.load(open(os.path.join(OUT, "members.json"), encoding="utf-8"))
    json.dump(s, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    pd.DataFrame(s["monthly"]).to_csv(os.path.join(OUT, "monthly.csv"))
    for name in PER:
        print(name, {u: (v["cum"], v["delta_vs_U51_pp"], v["vs_ew_pp"]) for u, v in s["periods"][name].items() if isinstance(v, dict)})
    for u in EXP:
        print(u, s["criteria"][u])
    print("이동", s["moving_select_42"])
    print("출처", s_)
    print("부트스트랩", s["bootstrap_delta"])
    print("시가 보정", json.dumps(s["openfix_sensitivity"], ensure_ascii=False))


if __name__ == "__main__":
    main()
