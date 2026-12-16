"""K1 EPS 기준 점검 5단계 — 일회성을 뺀 EPS로 바꿨을 때 K1 명단과 성적(비용 0%).

실행: py .../code/evaluate.py → results/live_k1.csv, results/summary.json, inputs_manifest.json
수정 명단은 회사 발표문을 읽고 정했다(REVIEW). 성적을 보고 고른 값이 아니다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from gbrc import manifest  # noqa: E402

CACHE, RESULTS = HERE / "cache", HERE / "results"
DAY = "2026-12-15"
# 회사 발표문으로 확인한 정정: (구분, 티커, 반응일) → (일회성을 뺀 EPS, 근거)
REVIEW = {
    ("live", "WSM", "2026-11-19"): (2.19, "회사 조정 EPS 2.19. 야후 2.38은 관세 환급 0.19가 든 GAAP"),
    ("live", "IPAR", "2026-11-05"): (2.13 - 7.9 * (1 - 0.249) / 32.05, "GAAP 2.13에서 환급 790만 달러(세후 약 0.185)를 뺀 자체 계산. 야후는 2.00"),
    ("research", "FLS", "2026-04-30"): (0.85 - 0.19, "조정 EPS 0.85에 관세 환급 0.19 포함(회사 문장)"),
    ("research", "GAP", "2026-08-28"): (0.52, "회사 조정 EPS 0.52. 야후 1.38은 환급이 든 GAAP"),
    ("research", "CHKP", "2026-02-12"): (3.40 - 0.52, "조정 EPS 3.40에 일회성 세금 이익 0.52 포함(회사 문장)"),
    ("research", "TPG", "2026-02-05"): (0.71, "회사 세후 분배가능이익 주당 0.71. 야후 0.29는 GAAP"),
}


def ok(s):
    return (s >= 3) & (s < 15)


def est_exact(r) -> float:
    return r["y_rep"] / (1 + r["eps_yahoo"] / 100) if r["y_est"] > 0 and r["eps_yahoo"] > -99 else r["y_est"]


def closes(tickers: list[str]) -> dict:
    """12/15 정규장 마지막 5분봉 종가(야후 일봉 12/15가 비어 있음)와 진입일 시가."""
    p = CACHE / "close_1215.json"
    if not p.exists():
        import yfinance as yf
        t = sorted(set(tickers) | {"SPY"})
        h = yf.download(t, period="5d", interval="5m", auto_adjust=True, progress=False, threads=False)["Close"]
        h = h[h.index.tz_convert("America/New_York").strftime("%Y-%m-%d") == DAY].ffill().iloc[-1]
        d = yf.download(t, start="2026-11-16", auto_adjust=True, progress=False, threads=False)["Open"]
        p.write_text(json.dumps({"close": {k: float(h[k]) for k in t},
                                 "open": {k: {i.strftime("%Y-%m-%d"): float(v) for i, v in d[k].dropna().items()} for k in t}}), encoding="utf-8")
    return json.loads(p.read_text(encoding="utf-8"))


def research_returns(R: pd.DataFrame) -> pd.DataFrame:
    """정본(select2026.py o5_h20)과 같은 진입: 반응 6거래일째 시가 → 25거래일째 종가. 실제 수익과 SPY 대비."""
    w = ROOT / "data/derived/analysis/earnings_trend/cache/wide"
    C, O = pd.read_parquet(w / "close.parquet"), pd.read_parquet(w / "open.parquet")
    C.index, O.index = pd.to_datetime(C.index), pd.to_datetime(O.index)
    pos = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(C.index)}
    raw, x = [], []
    for _, r in R.iterrows():
        k = pos[r["reaction"]]
        a, b = k + 6, k + 25
        if b >= len(C):
            raw.append(np.nan); x.append(np.nan)
            continue
        y = (C[r["ticker"]].iloc[b] / O[r["ticker"]].iloc[a] - 1) * 100
        raw.append(y)
        x.append(y - (C["SPY"].iloc[b] / O["SPY"].iloc[a] - 1) * 100)
    return R.assign(raw=raw, x=x)


def stats(v: pd.Series) -> dict:
    v = v.dropna()
    return {"n": int(len(v)), "plus": int((v > 0).sum()), "plus_pct": round(float((v > 0).mean() * 100), 1),
            "mean": round(float(v.mean()), 2), "median": round(float(v.median()), 2)}


def main() -> None:
    c = pd.read_csv(RESULTS / "candidates.csv")
    c["est"] = c.apply(est_exact, axis=1)
    c["fix_eps"], c["why"] = np.nan, ""
    for (s, t, d), (v, why) in REVIEW.items():
        m = (c["set"] == s) & (c["ticker"] == t) & (c["reaction"] == d)
        assert m.sum() == 1, (s, t, d, int(m.sum()))
        c.loc[m, "fix_eps"], c.loc[m, "why"] = v, why
    c["surp_fix"] = np.where(c["fix_eps"].notna(), (c["fix_eps"] - c["est"]) / c["est"].abs() * 100, c["eps_yahoo"])
    c["K1"], c["K1_fix"] = ok(c["eps_yahoo"]), ok(c["surp_fix"])
    print(c[c["fix_eps"].notna()][["set", "ticker", "reaction", "est", "y_rep", "eps_yahoo", "fix_eps", "surp_fix", "K1", "K1_fix", "x_research"]].round(3).to_string())

    live = {f"{e['ticker']}|{e['reaction']}": e for e in json.loads((CACHE / "live_events.json").read_text(encoding="utf-8"))["events"]}
    L = c[(c["set"] == "live") & (c["K1"] | c["K1_fix"])].copy()
    px = closes([t for t in L["ticker"]])
    rows = []
    for _, r in L.iterrows():
        e = live[f"{r['ticker']}|{r['reaction']}"]
        raw, x, closed = e["out"]["raw"], e["out"]["x"], e["out"]["closed"]
        if raw is None:   # 보유 중: 12/15 종가로 평가
            o, so = px["open"][r["ticker"]][e["entry"]], px["open"]["SPY"][e["entry"]]
            raw = (px["close"][r["ticker"]] / o - 1) * 100
            x = raw - (px["close"]["SPY"] / so - 1) * 100
        rows.append({"ticker": r["ticker"], "reaction": r["reaction"], "entry": e["entry"], "closed": closed, "est": round(r["est"], 3),
                     "eps_yahoo": r["y_rep"], "surp_yahoo": r["eps_yahoo"], "eps_fixed": round(r["fix_eps"], 3) if pd.notna(r["fix_eps"]) else r["y_rep"],
                     "surp_fixed": round(r["surp_fix"], 2), "K1": r["K1"], "K1_fix": r["K1_fix"], "raw": round(raw, 2), "x": round(x, 2), "why": r["why"]})
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "live_k1.csv", index=False, encoding="utf-8")
    no_wsm = T["ticker"] != "WSM"
    out = {"live": {}, "research": {}}
    for name, m in {"기존": T["K1"], "WSM 제외": T["K1"] & no_wsm, "WSM·IPAR 제외": T["K1_fix"]}.items():
        out["live"][name] = {"종료": stats(T[m & T["closed"]]["raw"]), "종료+보유": stats(T[m]["raw"]), "SPY 대비(종료+보유)": stats(T[m]["x"])}
    R = research_returns(c[(c["set"] == "research") & (c["K1"] | c["K1_fix"])])
    R[["ticker", "reaction", "est", "y_rep", "eps_yahoo", "surp_fix", "K1", "K1_fix", "raw", "x", "why"]].round(3).to_csv(
        RESULTS / "research_k1.csv", index=False, encoding="utf-8")
    for name, col in {"기존": "K1", "정정": "K1_fix"}.items():
        out["research"][name] = {"SPY 대비": stats(R[R[col]]["x"]), "실제 수익": stats(R[R[col]]["raw"])}
    q3 = R["reaction"] >= "2026-07-01"
    out["research"]["기존 7~9월"] = {"SPY 대비": stats(R[R["K1"] & q3]["x"]), "실제 수익": stats(R[R["K1"] & q3]["raw"])}
    out["research"]["정정 7~9월"] = {"SPY 대비": stats(R[R["K1_fix"] & q3]["x"]), "실제 수익": stats(R[R["K1_fix"] & q3]["raw"])}
    print(R[R["why"] != ""][["ticker", "reaction", "raw", "x"]].round(2).to_string())
    (RESULTS / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    pr = [CACHE / "pr" / f"{r['ticker']}_{r['reaction']}.txt" for _, r in L.iterrows()] + \
         [CACHE / "pr" / f"{t}_{d}.txt" for s, t, d in REVIEW if s == "research"]
    src = ROOT / "data/derived/analysis/earnings_trend/results"
    m = manifest.write(HERE / "inputs_manifest.json", [CACHE / "live_events.json", CACHE / "zacks.json", CACHE / "yahoo_eps.json",
                       CACHE / "close_1215.json", src / "events_wide.csv", src / "wide_eps.csv",
                       src.parent / "cache/wide/close.parquet", src.parent / "cache/wide/open.parquet", *pr],
                       provider="yfinance EPS·가격, 나스닥 earnings-surprise(잭스), SEC 8-K Ex.99")
    print("입력", manifest.sha12(m))


if __name__ == "__main__":
    main()
