"""경고·대피·재매수(기본값: 일봉 EMA10·20 두 줄 띠, 종가 확인, 다음 정규장 시가)를 보편 종목에 — 11/2~12/8 (2026-12-10).
사용자(2026-12-10): "딱 그 종목만 돼? 나는 보편적인 종목에도 적용하고 싶었던 건데."
종목: 11/23 넓은 종목 연구와 같은 129개(watchlist.AI_SUBSECTOR 미국 상장 115 + ETF 12 + SOXL·TQQQ) + SOXS·KORU.
자료: yfinance 일봉(분할만 반영, 트레이딩뷰와 같은 기준), 2024-06-03부터 상태를 이어 온다. 비용 0%(편도 0.1%·0.25% 민감도).
창: 11/2 시가 ~ 12/8 정규장 종가. 2026 전체(1/2 시가~12/8 종가)와 최근 분기(9/1~)도.
지표: 규칙 수익 대 보유 수익, 종가 기준 최대 낙폭, 창 시작 때 이미 대피였나, 시점 값(창 평균 비중 기준, 1단계 1순위와 같은 정의).
결과: results/broad_exitband_nov.json, results/broad_exitband_nov_per_symbol.csv
"""
import json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../../../.."))
sys.path.insert(0, ROOT)
import watchlist  # noqa: E402

AI = sorted(s for s in watchlist.AI_SUBSECTOR if "." not in s)
ETF = ["SOXX", "SMH", "QQQ", "SPY", "IWM", "DIA", "XLK", "IGV", "XLF", "XLE", "XLV", "XLI"]
LEV = ["SOXL", "TQQQ", "SOXS", "KORU"]
SYMS = AI + [s for s in ETF + LEV if s not in AI]
GROUP = {s: ("ETF 12" if s in ETF else "레버리지·인버스 4" if s in LEV else "AI 종목 115") for s in SYMS}
CACHE = os.path.join(HERE, "..", "cache")
OUT = os.path.join(HERE, "..", "results")
WIN = {"11/2~12/8": ("2026-11-02", "2026-12-08"), "최근 분기 9/1~": ("2026-09-01", "2026-12-08"), "2026 전체": ("2026-01-02", "2026-12-08")}


def load():
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, "broad_daily.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    import yfinance as yf
    d = yf.download(SYMS, start="2024-06-01", end="2026-12-09", auto_adjust=False, progress=False, group_by="ticker", threads=True)
    rows = []
    for s in SYMS:
        if s not in d.columns.get_level_values(0):
            continue
        x = d[s][["Open", "High", "Low", "Close"]].dropna(how="all").copy()
        x["sym"] = s
        rows.append(x)
    out = pd.concat(rows)
    out.index = pd.DatetimeIndex(out.index).tz_localize(None)
    out.index.name = "date"
    out.to_parquet(p)
    return out


def states(c):
    """종가 뒤 상태(True=보유). 2024-06부터 보유로 시작."""
    ea = c.ewm(span=10, adjust=False).mean()
    eb = c.ewm(span=20, adjust=False).mean()
    w, r = np.minimum(ea, eb).to_numpy(), np.maximum(ea, eb).to_numpy()
    cv = c.to_numpy()
    st, out = True, np.zeros(len(c), bool)
    for i in range(len(c)):
        if i >= 19:
            if st and cv[i] < w[i]:
                st = False
            elif (not st) and cv[i] > r[i]:
                st = True
        out[i] = st
    return pd.Series(out, c.index)


def window(x, a, b, cost=0.0):
    """x: 한 종목 일봉 + after(종가 뒤 상태). 날 d의 보유 = 전날 종가 뒤 상태. 손익: 시가→다음 시가, 마지막 날은 시가→종가."""
    x = x.copy()
    x["pos"] = x["after"].shift(1).fillna(True).astype(bool)
    w = x.loc[a:b]
    if len(w) < 5:
        return None
    o, c = w["Open"].to_numpy(), w["Close"].to_numpy()
    nxt = np.r_[o[1:], c[-1]]
    r = nxt / o - 1
    pos = w["pos"].to_numpy()
    trades = np.abs(np.diff(np.r_[pos[0], pos])).sum()
    rule_r = np.where(pos, r, 0.0)
    eq_rule = np.cumprod(1 + rule_r) * (1 - cost) ** trades
    eq_hold = np.cumprod(1 + r)
    lr = np.log1p(r)
    f = pos.mean()
    tv = float(((pos - f) * lr).sum())
    def mdd(eq):
        eq = np.r_[1.0, eq]
        return float((eq / np.maximum.accumulate(eq) - 1).min())
    return dict(rule=float(eq_rule[-1] - 1), hold=float(eq_hold[-1] - 1), mdd_rule=mdd(eq_rule), mdd_hold=mdd(eq_hold),
                start_out=bool(not pos[0]), expo=float(f), switches=int(trades), tv=tv)


def main():
    d = load()
    per = []
    for s, x in d.groupby("sym"):
        x = x.sort_index()
        x["after"] = states(x["Close"])
        for wn, (a, b) in WIN.items():
            for cost in (0.0, 0.001, 0.0025):
                m = window(x, a, b, cost)
                if m:
                    per.append(dict(sym=s, group=GROUP[s], win=wn, cost=cost, **m))
    P = pd.DataFrame(per)
    P.to_csv(os.path.join(OUT, "broad_exitband_nov_per_symbol.csv"), index=False, encoding="utf-8-sig")
    res = {}
    lines = []
    for wn in WIN:
        for grp in ["전체", "AI 종목 115", "ETF 12", "레버리지·인버스 4"]:
            q = P[(P.win == wn) & (P.cost == 0.0)]
            if grp != "전체":
                q = q[q.group == grp]
            if q.empty:
                continue
            row = dict(n=len(q), rule_beats_hold=round(float((q.rule > q.hold).mean()) * 100, 1),
                       mdd_smaller=round(float((q.mdd_rule > q.mdd_hold).mean()) * 100, 1),
                       rule_med=round(float(q.rule.median()) * 100, 1), hold_med=round(float(q.hold.median()) * 100, 1),
                       mdd_rule_med=round(float(q.mdd_rule.median()) * 100, 1), mdd_hold_med=round(float(q.mdd_hold.median()) * 100, 1),
                       start_out=round(float(q.start_out.mean()) * 100, 1), tv_pos=round(float((q.tv > 0).mean()) * 100, 1),
                       tv_med=round(float(q.tv.median()) * 100, 2), switches_med=float(q.switches.median()))
            res[f"{wn}|{grp}"] = row
            lines.append(f"{wn} | {grp} | n {row['n']} | 규칙>보유 {row['rule_beats_hold']}% | 낙폭 작음 {row['mdd_smaller']}% | 수익 중앙 {row['rule_med']}% 대 {row['hold_med']}% | 낙폭 중앙 {row['mdd_rule_med']}% 대 {row['mdd_hold_med']}% | 시작 때 대피 {row['start_out']}% | 시점값 양수 {row['tv_pos']}% (중앙 {row['tv_med']}%p) | 전환 중앙 {row['switches_med']}")
    for cost in (0.001, 0.0025):
        q = P[(P.win == "11/2~12/8") & (P.cost == cost)]
        lines.append(f"비용 편도 {cost*100:.2f}% 11/2~12/8 전체: 규칙>보유 {(q.rule > q.hold).mean()*100:.1f}%, 수익 중앙 {q.rule.median()*100:.1f}%")
    key = P[(P.win == "11/2~12/8") & (P.cost == 0.0) & P.sym.isin(["SOXX", "SMH", "QQQ", "SPY", "XLV", "XLE", "SOXL", "SOXS", "KORU", "MU", "NVDA", "TQQQ"])]
    for _, r in key.sort_values("sym").iterrows():
        lines.append(f"  {r.sym}: 규칙 {r.rule*100:+.1f}% (낙폭 {r.mdd_rule*100:.1f}%) 대 보유 {r.hold*100:+.1f}% ({r.mdd_hold*100:.1f}%), 시작 때 {'대피' if r.start_out else '보유'}, 전환 {r.switches}")
    json.dump(res, open(os.path.join(OUT, "broad_exitband_nov.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    txt = "\n".join(lines)
    open(os.path.join(OUT, "broad_exitband_nov.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
