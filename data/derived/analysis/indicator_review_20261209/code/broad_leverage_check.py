"""경고·대피 기본값이 레버리지 배수에 따라 다른가 — 1배(개별주·ETF) 대 2배·3배 롱 대 3배 인버스 (2026-12-10).
사용자(2026-12-10): "이렇게 수익률이 안 좋으면 그냥 빼야 하는 거 아니야? 3배 레버리지 말고도 1배수 상품에도 그런 거면?"
규칙: broad_exitband_nov.py와 같다(일봉 EMA10·20 두 줄 띠, 종가 확인, 다음 정규장 시가, 2024-06부터 상태). 비용 0%(편도 0.1% 민감도).
종목(결과 보기 전에 고정): 1배 = broad_exitband_nov.py의 AI 종목 115·ETF 12.
  2배 롱 = QLD SSO USD ROM UWM DDM UYG NVDL TSLL CONL
  3배 롱 = SOXL TQQQ KORU TECL SPXL UPRO UDOW TNA LABU FAS ERX NAIL DPST CURE YINN NUGT DFEN MIDU HIBL BULZ FNGU RETL UTSL DUSL EDC URTY
  3배 인버스 = SOXS SQQQ SPXU SDOW TZA LABD FAZ TECS YANG SPXS ERY
  자료가 없는 종목은 뺀다(yfinance에 없거나 상장폐지).
구간: 2026 전체(1/2~12/8), 11/2~12/8, 최근 분기 9/1~12/8, 2025(1/2~12/31, 보조).
결과: results/broad_leverage_check.txt, results/broad_leverage_per_symbol.csv
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import broad_exitband_nov as B  # noqa: E402

LEV2 = "QLD SSO USD ROM UWM DDM UYG NVDL TSLL CONL".split()
LEV3 = "SOXL TQQQ KORU TECL SPXL UPRO UDOW TNA LABU FAS ERX NAIL DPST CURE YINN NUGT DFEN MIDU HIBL BULZ FNGU RETL UTSL DUSL EDC URTY".split()
INV3 = "SOXS SQQQ SPXU SDOW TZA LABD FAZ TECS YANG SPXS ERY".split()
WIN = {"2026 전체": ("2026-01-02", "2026-12-08"), "11/2~12/8": ("2026-11-02", "2026-12-08"),
       "최근 분기 9/1~": ("2026-09-01", "2026-12-08"), "2025(보조)": ("2025-01-02", "2025-12-31")}


def load_extra():
    p = os.path.join(B.CACHE, "lev_daily.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    import yfinance as yf
    syms = sorted(set(LEV2 + LEV3 + INV3) - set(B.SYMS))
    d = yf.download(syms, start="2024-06-01", end="2026-12-09", auto_adjust=False, progress=False, group_by="ticker", threads=True)
    rows = []
    for s in syms:
        if s not in d.columns.get_level_values(0):
            continue
        x = d[s][["Open", "High", "Low", "Close"]].dropna(how="all").copy()
        if x.empty:
            continue
        x["sym"] = s
        rows.append(x)
    out = pd.concat(rows)
    out.index = pd.DatetimeIndex(out.index).tz_localize(None)
    out.index.name = "date"
    out.to_parquet(p)
    return out


def group(s):
    if s in INV3:
        return "3배 인버스"
    if s in LEV3:
        return "3배 롱"
    if s in LEV2:
        return "2배 롱"
    if s in B.ETF:
        return "1배 ETF"
    return "1배 개별주(AI)"


def main():
    d = pd.concat([B.load(), load_extra()])
    d = d[~d.reset_index().duplicated(["date", "sym"]).to_numpy()]
    per = []
    for s, x in d.groupby("sym"):
        x = x.sort_index().dropna(subset=["Open", "Close"])
        if len(x) < 60:
            continue
        x["after"] = B.states(x["Close"])
        for wn, (a, b) in WIN.items():
            # 2025는 그해 첫날 전에 자료가 20일 이상 있어야 센다
            if x.index[0] > pd.Timestamp(a) - pd.Timedelta(days=40):
                continue
            for cost in (0.0, 0.001):
                m = B.window(x, a, b, cost)
                if m:
                    per.append(dict(sym=s, group=group(s), win=wn, cost=cost, **m))
    P = pd.DataFrame(per)
    P.to_csv(os.path.join(B.OUT, "broad_leverage_per_symbol.csv"), index=False, encoding="utf-8-sig")
    lines = []
    order = ["1배 개별주(AI)", "1배 ETF", "2배 롱", "3배 롱", "3배 인버스"]
    for wn in WIN:
        for g in order:
            q = P[(P.win == wn) & (P.cost == 0.0) & (P.group == g)]
            if q.empty:
                continue
            lines.append(f"{wn} | {g} | n {len(q)} | 규칙>보유 {(q.rule > q.hold).mean()*100:.0f}% | 낙폭 작음 {(q.mdd_rule > q.mdd_hold).mean()*100:.0f}% | 수익 중앙 {q.rule.median()*100:+.1f}% 대 {q.hold.median()*100:+.1f}% | 낙폭 중앙 {q.mdd_rule.median()*100:.1f}% 대 {q.mdd_hold.median()*100:.1f}% | 차이 중앙 {(q.rule - q.hold).median()*100:+.1f}%p")
        lines.append("")
    q = P[(P.win == "2026 전체") & (P.cost == 0.001)]
    for g in order:
        z = q[q.group == g]
        if len(z):
            lines.append(f"비용 0.1% 2026 전체 | {g} | 규칙>보유 {(z.rule > z.hold).mean()*100:.0f}% | 차이 중앙 {(z.rule - z.hold).median()*100:+.1f}%p")
    lines.append("")
    lines.append("종목 목록(2026 전체 자료 있는 것): " + ", ".join(f"{g}: {' '.join(sorted(P[(P.win=='2026 전체')&(P.cost==0)&(P.group==g)].sym))}" for g in order if g not in ("1배 개별주(AI)",)))
    z = P[(P.win == "2026 전체") & (P.cost == 0.0) & P.group.isin(["2배 롱", "3배 롱", "3배 인버스", "1배 ETF"])].sort_values(["group", "sym"])
    for _, r in z.iterrows():
        lines.append(f"  {r.group} {r.sym}: 규칙 {r.rule*100:+.1f}% (낙폭 {r.mdd_rule*100:.1f}%) 대 보유 {r.hold*100:+.1f}% ({r.mdd_hold*100:.1f}%)")
    txt = "\n".join(lines)
    open(os.path.join(B.OUT, "broad_leverage_check.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
