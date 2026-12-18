"""데스크 관찰 탭(desk/semi_accel.py)이 연구 기준 알고리즘(code/indep/run.py)과 같은 답을 내는지 맞춰 본다.

라이브 탭은 결정일로 끝나는 XNYS 7세션만 Alpaca에서 받는다. 그래서 연구 5분봉 캐시를 세션마다
[09:30, 마감] 봉만 남기도록 잘라(라이브가 보는 것과 같은 창) 데스크 순수 함수에 넣고 아래를 비교한다.

- 달력: 캐시 구간의 XNYS 세션 = 연구 SPY 세션, 조기 폐장(42칸) = 연구 HALF.
- 순위: picks_2026.csv·picks_2025.csv의 모든 결정일 상위 3(티커·순서), csv S2·S0W2와의 최대 차이.
  연구 signals(D, "strict") 전체 행렬과도 맞춰 신호가 나는 종목 집합과 전 종목 S2·S0 차이를 잰다.
- 2026-12-17(연구 캐시 마지막 날, 첫 라이브 결정일): 상위 10이 AAOI·ALAB·CRDO·NVDA·AXTI·COHR·AEHR·SNDK·STX·TSEM.
- 가격: 진입·청산 시가(라이브 채점과 같은 09:30~10:00 창만 잘라)를 csv entry_px·exit_px와,
  desk score()의 EW·전략 수익을 returns_*.parquet와 비교한다(마지막 진입일의 당일 종가 청산은 라이브에 없어 뺀다).
2025 캐시에는 CBRS가 없다(라이브처럼 51종목을 넘기고 없는 종목은 결측으로 둔다).

실행: py desk_parity.py  (작업 폴더 무관, 연구 결과·데스크 기록을 고치지 않는다) → results/desk_parity.json
"""
import json
import os
import sys
import time
from datetime import date

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.abspath(os.path.join(HERE, ".."))
F = os.path.dirname(A)
ROOT = os.path.abspath(os.path.join(A, "..", "..", "..", "..", ".."))
OUT = os.path.join(A, "results", "desk_parity.json")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(HERE, "indep"))
import run as ref  # noqa: E402  연구 기준 구현
from desk import semi_accel as sa  # noqa: E402

NY = "America/New_York"
EXPECT_1217 = ["AAOI", "ALAB", "CRDO", "NVDA", "AXTI", "COHR", "AEHR", "SNDK", "STX", "TSEM"]
S2_TOL = 1e-9


def load(cache, uni):
    out = {}
    for T in uni:
        p = os.path.join(cache, f"{T}.parquet")
        if os.path.exists(p):
            df = pd.read_parquet(p).sort_index()
            out[T] = df
    return out


def cut(bars, windows):
    """라이브 fetch 창만 남긴다: windows = [(시작, 끝)] 양끝 포함."""
    out = {}
    for T, df in bars.items():
        parts = [df.loc[s:e] for s, e in windows]
        parts = [p for p in parts if len(p)]
        if parts:
            out[T] = pd.concat(parts)
    return out


def calendar_check(year):
    """XNYS 세션·조기 폐장이 연구 SPY 세션·HALF와 같은지."""
    days = ref.sessions_from_spy(ref.YEARS[year])
    cal = sa.config.market_calendar()
    xs = cal.sessions_in_range(days[0].isoformat(), days[-1].isoformat())
    xdays = [d.date() for d in xs]
    slots = {d.date(): sa.slot_count(cal.session_close(d)) for d in xs}
    early = sorted(d for d, n in slots.items() if n == 42)
    half = sorted(d for d in ref.HALF if days[0] <= d <= days[-1])
    return {"first": days[0].isoformat(), "last": days[-1].isoformat(), "sessions": len(days),
            "xnys_equal_spy_days": xdays == list(days), "slot_counts": sorted(set(slots.values())),
            "early_closes": [d.isoformat() for d in early], "half": [d.isoformat() for d in half],
            "early_equal_half": early == half}


def main():
    t0 = time.time()
    uni = sa.universe()
    ref_uni = sorted(ref.universe())
    assert sorted(uni) == ref_uni, "데스크 유니버스가 연구 유니버스와 다릅니다"
    out = {"generated_at": pd.Timestamp.now(tz="Asia/Seoul").floor("s").isoformat(),
           "desk_module": "desk/semi_accel.py (rank_signals, sessions_ending, opens, score)",
           "reference": "data/derived/analysis/semi_rs_20261218/accel2/code/indep/run.py (build, signals strict, backtest)",
           "slice": "결정일로 끝나는 XNYS 7세션, 세션마다 [09:30, 마감] 봉(라이브 fetch 창); 시가는 [09:30, 10:00] 창",
           "universe_n": len(uni), "s2_tol": S2_TOL, "years": {}, "mismatches": []}
    mism = out["mismatches"]
    for year in (2026, 2025):
        cal_chk = calendar_check(year)
        if not (cal_chk["xnys_equal_spy_days"] and cal_chk["early_equal_half"]):
            mism.append({"year": year, "kind": "calendar", "detail": cal_chk})
        bars = load(ref.YEARS[year], uni)
        D = ref.build(year)
        S2m, S0m = ref.signals(D, "strict")
        didx = {d.isoformat(): i for i, d in enumerate(D["days"])}
        picks = pd.read_csv(os.path.join(A, "results", "indep", f"picks_{year}.csv"))
        rets = pd.read_parquet(os.path.join(A, "results", "indep", f"returns_{year}.parquet"))
        dates = sorted(picks["decision_date"].unique())
        if year == 2026 and "2026-12-17" not in dates:
            dates.append("2026-12-17")
        y = {"calendar": cal_chk, "tickers_in_cache": len(bars), "absent": sorted(set(uni) - set(bars)),
             "decision_dates": 0, "top3_compared": 0, "top3_mismatch": 0,
             "max_abs_s2_diff_top3": 0.0, "max_abs_s0_diff_top3": 0.0,
             "full": {"pairs": 0, "signal_set_mismatch": 0, "max_abs_s2_diff": 0.0, "max_abs_s0_diff": 0.0},
             "prices": {"rows": 0, "mismatch": 0, "max_abs_diff": 0.0},
             "returns": {"n": 0, "max_abs_ew_diff": 0.0, "max_abs_strategy_diff": 0.0}}
        open_memo = {}

        def opens_of(day):
            if day not in open_memo:
                o = sa._session_open(day)
                open_memo[day] = sa.opens(cut(bars, [(o, o + pd.Timedelta(minutes=30))]), day)
            return open_memo[day]

        for d in dates:
            sess = sa.sessions_ending(d)
            windows = [(sa._session_open(s), c) for s, c in sess]
            res = sa.rank_signals(cut(bars, windows), sess, uni)
            y["decision_dates"] += 1
            got = {r["ticker"]: r for r in res["ranking"]}
            # 전 종목 행렬 비교
            i = didx[d]
            want = {D["T"][a] for a in range(len(D["T"])) if np.isfinite(S2m[a, i])}
            if want != set(got):
                y["full"]["signal_set_mismatch"] += 1
                mism.append({"year": year, "kind": "signal_set", "decision_date": d,
                             "only_desk": sorted(set(got) - want), "only_research": sorted(want - set(got))})
            for a, T in enumerate(D["T"]):
                if T in got and np.isfinite(S2m[a, i]):
                    y["full"]["pairs"] += 1
                    y["full"]["max_abs_s2_diff"] = max(y["full"]["max_abs_s2_diff"], abs(got[T]["s2"] - S2m[a, i]))
                    y["full"]["max_abs_s0_diff"] = max(y["full"]["max_abs_s0_diff"], abs(got[T]["s0"] - S0m[a, i]))
            if d == "2026-12-17":
                top10 = [r["ticker"] for r in res["ranking"][:10]]
                out["2026-12-17"] = {"top10": top10, "expected": EXPECT_1217, "match": top10 == EXPECT_1217,
                                     "n_signals": res["n_signals"], "missing": res["missing"],
                                     "top10_s2": {r["ticker"]: round(r["s2"], 6) for r in res["ranking"][:10]}}
                if top10 != EXPECT_1217:
                    mism.append({"year": year, "kind": "top10_1217", "got": top10, "expected": EXPECT_1217})
                continue
            g = picks[picks["decision_date"] == d].sort_values("rank")
            exp = list(g["ticker"])
            top3 = [r["ticker"] for r in res["picks"]]
            y["top3_compared"] += 1
            if top3 != exp:
                y["top3_mismatch"] += 1
                mism.append({"year": year, "kind": "top3", "decision_date": d, "got": top3, "expected": exp})
            for _, row in g.iterrows():
                r = got.get(row["ticker"])
                if r is None:
                    continue
                y["max_abs_s2_diff_top3"] = max(y["max_abs_s2_diff_top3"], abs(r["s2"] - row["S2"]))
                y["max_abs_s0_diff_top3"] = max(y["max_abs_s0_diff_top3"], abs(r["s0"] - row["S0W2"]))
            # 가격·수익
            entry_day, exit_day = g["entry_date"].iloc[0], g["exit_date"].iloc[0]
            same_day = g["exit_type"].iloc[0].startswith("same_day")
            eo = opens_of(entry_day)
            xo = None if same_day else opens_of(exit_day)
            for _, row in g.iterrows():
                pairs = [(eo.get(row["ticker"], np.nan), row["entry_px"])]
                if xo is not None:
                    pairs.append((xo.get(row["ticker"], np.nan), row["exit_px"]))
                for mine, theirs in pairs:
                    y["prices"]["rows"] += 1
                    both_nan = np.isnan(mine) and np.isnan(theirs)
                    if not both_nan:
                        diff = abs(mine - theirs) if np.isfinite(mine) and np.isfinite(theirs) else np.inf
                        y["prices"]["max_abs_diff"] = max(y["prices"]["max_abs_diff"], diff)
                        if diff > 0:
                            y["prices"]["mismatch"] += 1
                            mism.append({"year": year, "kind": "price", "decision_date": d, "ticker": row["ticker"],
                                         "desk": mine, "research": theirs})
            if xo is not None:
                rec = {"decision_date": d, "entry_date": entry_day, "exit_date": exit_day,
                       "picks": [{"ticker": T} for T in top3],
                       "ranking": [{"ticker": T} for T in got], "missing": res["missing"]}
                sc = sa.score(rec, eo, xo)
                rr = rets.loc[pd.Timestamp(entry_day)]
                y["returns"]["n"] += 1
                if sc is None:
                    mism.append({"year": year, "kind": "score_none", "decision_date": d})
                    continue
                y["returns"]["max_abs_ew_diff"] = max(y["returns"]["max_abs_ew_diff"], abs(sc["ew"] - rr["EW"]))
                y["returns"]["max_abs_strategy_diff"] = max(y["returns"]["max_abs_strategy_diff"],
                                                            abs(sc["ret"] - rr[ref.NAME]))
        out["years"][str(year)] = y
        print(year, json.dumps({k: v for k, v in y.items() if k != "calendar"}, ensure_ascii=False, default=float),
              f"{time.time() - t0:.0f}s", flush=True)
    ys = out["years"].values()
    out["totals"] = {
        "decision_dates": sum(y["decision_dates"] for y in ys),
        "top3_mismatch": sum(y["top3_mismatch"] for y in ys),
        "signal_set_mismatch": sum(y["full"]["signal_set_mismatch"] for y in ys),
        "max_abs_s2_diff": max(max(y["max_abs_s2_diff_top3"], y["full"]["max_abs_s2_diff"]) for y in ys),
        "max_abs_s0_diff": max(max(y["max_abs_s0_diff_top3"], y["full"]["max_abs_s0_diff"]) for y in ys),
        "price_mismatch": sum(y["prices"]["mismatch"] for y in ys),
        "max_abs_ew_diff": max(y["returns"]["max_abs_ew_diff"] for y in ys),
        "max_abs_strategy_diff": max(y["returns"]["max_abs_strategy_diff"] for y in ys),
    }
    tot = out["totals"]
    out["pass"] = bool(not mism and tot["max_abs_s2_diff"] < S2_TOL and out.get("2026-12-17", {}).get("match"))
    out["note"] = "EW·전략 차이는 returns_*.parquet와 desk score()의 소수 8자리 반올림 차이(5e-9 이하)만 허용한다"
    out["elapsed_sec"] = round(time.time() - t0, 1)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps({"pass": out["pass"], "totals": tot, "2026-12-17": out.get("2026-12-17"),
                      "mismatches": mism[:10]}, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
