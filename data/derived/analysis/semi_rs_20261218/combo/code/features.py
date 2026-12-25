"""10세대 종목×결정일 표: 나스닥 상위 100 전 종목의 가속 점수, 결정 때 아는 추격 위험 특징, 이후 수익. 성적은 출력하지 않는다.
출력 ../../cache/combo/panel.parquet (Git 제외). 실행: py -W ignore features.py  (약 1분)
시점: t 결정일 종가까지(저녁 고르기). pm_*만 진입일 09:25 ET까지. 뉴스 창은 t−2 마감 ~ t 마감(가속이 재는 두 세션), on_*은 t 마감 ~ 진입일 09:25.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
F = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.abspath(os.path.join(F, "..", "..", "..", ".."))
sys.path[:0] = [os.path.join(F, "wide", "code"), os.path.join(F, "adapt", "code"), ROOT]
import engine as E  # noqa: E402
import methods as MT  # noqa: E402
from desk import accel_context as AC  # noqa: E402

LAST_ENTRY = "2026-12-23"
NEWS_FROM = "2026-05-01"


def scores(mem, syms):
    """{결정일: DataFrame(ticker, s2, s0)} — 12/17까지는 연구 엔진, 그 뒤는 데스크가 잠근 순위."""
    panel = E.from_yahoo(sorted(set(syms) | {"SPY", "QQQ", "SOXX"}))
    R, LR = E.bar_returns(panel)
    ix = {s: i for i, s in enumerate(panel.T)}
    out = {}
    for i, day in enumerate(panel.days):
        t = str(day)
        if t not in mem or mem[t]["src"] != "engine":
            continue
        M = np.array([ix[s] for s in mem[t]["members"]])
        s2, s0 = E.score(panel, R, LR, M, i)
        out[t] = pd.DataFrame({"ticker": mem[t]["members"], "s2": s2, "s0": s0})
    for f in glob.glob(os.path.join(ROOT, "data/derived/desk/semi_accel/n100/picks/*.json")):
        r = json.load(open(f, encoding="utf-8"))
        out[r["decision_date"]] = pd.DataFrame([{"ticker": x["ticker"], "s2": x["s2"], "s0": x["s0"]} for x in r["ranking"]])
    return out


def news_table(days):
    n = pd.read_parquet(os.path.join(F, "cache", "combo", "news.parquet"))
    n["t"] = n.created_at.dt.tz_convert("America/New_York")
    rows = []
    prof = {}
    for a in n.itertuples():
        syms = a.symbols.split(",")
        tag, tone = AC.classify(a.headline, a.summary)
        for s in syms:
            if s not in prof:
                prof[s] = AC.profile(s)["aliases"] if s in KEEP else None
            if s in KEEP and AC.relevant({"headline": a.headline, "summary": a.summary, "symbols": syms}, s, prof[s]):
                rows.append((s, a.t, tag, tone))
    return pd.DataFrame(rows, columns=["ticker", "t", "tag", "tone"])


def main():
    global KEEP
    P = MT.load()
    mem = {t: x for t, x in P["mem"].items() if MT.FIRST <= x["entry"] <= LAST_ENTRY}
    KEEP = {s for x in mem.values() for s in x["members"]}
    sc = scores(mem, KEEP)
    days, di, si = P["days"], P["di"], P["si"]
    d = pd.read_parquet(os.path.join(F, "cache", "adapt", "bars1d.parquet"))
    d["d"] = d.t.dt.strftime("%Y-%m-%d")
    piv = lambda c: d.pivot(index="symbol", columns="d", values=c).reindex(index=P["sym"], columns=days).to_numpy(float)
    Od, H, L, C, V = (piv(c) for c in "ohlcv")
    lr = np.full_like(C, np.nan)
    lr[:, 1:] = np.log(C[:, 1:] / C[:, :-1])
    on = np.full_like(C, np.nan)
    on[:, 1:] = np.log(Od[:, 1:] / C[:, :-1])
    O, C1 = P["O"], P["C1"]
    pre = MT._bars([os.path.join(MT.CA, "bars5m_pre_h1.parquet"), os.path.join(MT.CX, "bars5m_ext.parquet")], ["c"], 240, 5, 65, P["sym"], di)["c"]
    pre = pd.DataFrame(pre.reshape(-1, 65)).ffill(axis=1).to_numpy()[:, -1].reshape(pre.shape[:2])   # 09:20~09:25 봉까지 마지막 체결
    nw = news_table(days)
    ts = {k: g for k, g in nw.groupby("ticker")}
    close = {x: pd.Timestamp(f"{x} {'13:00' if x in ('2026-11-27', '2026-12-24') else '16:00'}", tz="America/New_York") for x in days}
    out = []
    for t, x in sorted(mem.items()):
        i, e = di[t], di[x["entry"]]
        s = sc[t]
        assert set(s.ticker) == set(x["members"]) or x["src"] != "engine", t
        s = s[s.s2.notna()].sort_values(["s2", "s0", "ticker"], ascending=[False, False, True], kind="mergesort").reset_index(drop=True)
        assert s.ticker.tolist()[:10] == x["ranking"], (t, s.ticker.tolist()[:10], x["ranking"])
        a = np.array([si[z] for z in s.ticker])
        sd = np.nanstd(lr[a, max(0, i - 21):i - 1], axis=1, ddof=1)                     # t−21..t−2: 가속이 재는 두 세션은 빼고 잰 하루 변동
        ma = np.nanmean(C[a, max(0, i - 19):i + 1], 1)
        rng = H[a, i] - L[a, i]
        r = pd.DataFrame({"t": t, "e": x["entry"], "ticker": s.ticker, "rank": np.arange(1, len(s) + 1), "s2": s.s2, "s0": s.s0, "sd20": sd,
                          "ret2": lr[a, i] + lr[a, i - 1], "ret1": lr[a, i], "ret5": np.log(C[a, i] / C[a, i - 5]), "ret20": np.log(C[a, i] / C[a, i - 20]) if i >= 20 else np.nan,
                          "maxday": np.maximum(lr[a, i], lr[a, i - 1]) / sd, "gapmax": np.maximum(on[a, i], on[a, i - 1]) / sd, "on2": on[a, i] + on[a, i - 1],
                          "relvol": np.maximum(V[a, i], V[a, i - 1]) / np.nanmean(V[a, max(0, i - 21):i - 1], 1),
                          "clv": np.where(rng > 0, (C[a, i] - L[a, i]) / np.where(rng > 0, rng, 1), .5), "ext": np.log(C[a, i] / ma) / (sd * np.sqrt(20)),
                          "pm_gap": pre[a, e] / C[a, i] - 1, "gap_open": O[a, e] / C[a, i] - 1})
        lo, hi, e0 = close[days[i - 2]], close[t], pd.Timestamp(f"{x['entry']} 09:25", tz="America/New_York")
        z = []
        for q in s.ticker:
            g = ts.get(q)
            w = g[(g.t > lo) & (g.t <= hi)] if g is not None else nw.iloc[:0]
            o = g[(g.t > hi) & (g.t <= e0)] if g is not None else nw.iloc[:0]
            solid = lambda k: k[(k.tone == "pos") & ~k.tag.isin(["주가 상승"])]
            z.append((len(w), len(solid(w)), (w.tone == "neg").sum(), w.tag.str.contains("실적 호조|실적 부진|실적 발표|가이던스").sum(), len(o), len(solid(o)), (o.tone == "neg").sum()))
        r[["n_news", "n_pos", "n_neg", "n_earn", "on_news", "on_pos", "on_neg"]] = np.array(z, float)
        if t < NEWS_FROM:
            r[["n_news", "n_pos", "n_neg", "n_earn", "on_news", "on_pos", "on_neg"]] = np.nan
        nx = np.where(np.isfinite(O[a, e + 1]), O[a, e + 1], C[a, e])
        r["r_next"], r["r_1000"], r["r_0935"] = nx / O[a, e] - 1, C1[a, e, 29] / O[a, e] - 1, C1[a, e, 4] / O[a, e] - 1
        for h in (3, 5):
            r[f"r_{h}"] = O[a, e + h] / O[a, e] - 1 if e + h < len(days) else np.nan
        out.append(r)
    p = pd.concat(out, ignore_index=True)
    p.to_parquet(os.path.join(F, "cache", "combo", "panel.parquet"), index=False)
    print("행", len(p), "결정일", p.t.nunique(), p.t.min(), p.t.max(), "하루 종목", p.groupby("t").size().describe()[["min", "mean"]].round(1).to_dict())
    print("결측 비율", p.isna().mean().round(3)[lambda v: v > 0].to_dict())
    m = pd.read_csv(os.path.join(F, "adapt", "results", "methods.csv"), index_col=0)
    k = p[p["rank"] <= 3].groupby("e")
    for c, nm in (("r_next", "E1|NEXT"), ("r_1000", "E1|1000")):
        print(nm, "앞 연구와 다른 날", int(((k[c].sum(min_count=1) / 3 - m[nm]).abs().dropna() > 1e-6).sum()))
    h = p[(p.e >= "2026-07-01") & (p["rank"] <= 10)]
    print("상위 10 특징 분포(7월 이후):"); print(h[["maxday", "gapmax", "relvol", "clv", "ext", "pm_gap", "n_news", "n_pos", "n_earn", "on_pos"]].quantile([.1, .25, .5, .75, .9]).round(2).to_string())


if __name__ == "__main__":
    main()
