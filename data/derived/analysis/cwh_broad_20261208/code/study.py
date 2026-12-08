"""컵앤핸들 60분봉 지표 — 2026-07-01 이후 넓은 종목군 재검증 (2026-12-08, claude).

사전 선언(결과 보기 전):
- 질문: 지표 기본값(국지 고점·1R·35봉)이 7월 이후 여러 종목에서 돈을 벌었나. 사용자는 확장거래(ETH)·24시간 차트에서 쓴다
  (docs/desk_system.md §1, 2026-12-03). 그래서 본평가는 ETH 두 가지: ① 모든 봉 진입(지표 기본값) ② 한국시간 08~24시 진입만
  (사용자가 직접 넣을 수 있는 시간). 정규장(RTH)은 11월 연구와의 대조용이다.
- 종목: universe.py(S&P 500 503 + 11월 연구 AI 33 + ANT + ETF 7 = 520).
- 기간: 진입 2026-07-01 ~ 2026-12-07 16:00 ET(정규장 마감에서 상태를 얼림. 트레이딩뷰 대조와 같은 끝).
  분기: 3분기(7~9월), 최근 분기(10월~12/7). 월별도 함께.
- 체결: 원본 지표 그대로(신호 다음 봉 시가 진입, 손잡이 저점 손절, 같은 봉 손절·익절 동시 → 손절 우선, 35봉 시간 종료).
  수수료 0(§1). 호가·체결 민감도 왕복 0.1·0.2%p.
- 대조군: 같은 종목·같은 세션·같은 R폭·같은 청산 규칙으로 무작위 시각에 진입(거래당 200회). 패턴이 '무작위 진입 + 같은 손절·익절'
  보다 나은지 본다. 35봉을 다 관측할 수 있는 거래(성숙 거래)끼리만 비교한다.
- 신뢰구간: 신호 날짜(미국 동부) 묶음 부트스트랩 2,000회. 같은 날 여러 종목이 함께 움직이는 쏠림을 반영한다.
- 이동 전방 검증(ETH): 매월 초, 직전 2개월 동안 끝난 거래의 평균이 가장 높았던 설정(국지/30봉 × 1R/1.5R 4개)을 그 달에 쓴다.
- 탐색 범위: 설정 3세션 × 2구조 × 2목표 = 12개를 모두 보고한다. 본판정은 기본값 하나다(고르지 않는다).
사용: py code/study.py  → results/summary.json, results/trades_main.csv, results/local_per_symbol.csv(트레이딩뷰 대조 입력)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402
from universe import AI33_TICKERS, ETF, SP500, all_symbols, ticker  # noqa: E402

STUDY = HERE.parent
CACHE = STUDY / "cache" / "m30"
OUT = STUDY / "results"
CUT = pd.Timestamp("2026-12-07 16:00", tz=E.ET)
START = pd.Timestamp("2026-07-01", tz=E.ET)
CALC_FROM = pd.Timestamp("2026-05-01", tz=E.ET)
SESSIONS = {"rth": ("rth", False), "eth": ("eth", False), "ethm": ("eth", True)}
SHAPES = {"local": False, "strict": True}
TARGETS = {"1r": 1.0, "15r": 1.5}
MAIN = ["rth_local_1r", "eth_local_1r", "ethm_local_1r"]
N_RANDOM = 200
COSTS = (0.0, 0.001, 0.002)


def group_of(sym):
    t = sym
    if t == "ANT":
        return "ANT"
    if t in {ticker(s) for s in ETF}:
        return "ETF"
    if t in AI33_TICKERS:
        return "AI33"
    return "SP500_nonAI"


def random_control(bars, trades, manual, tp_r, rng):
    """거래마다 같은 R폭·같은 청산으로 무작위 진입 N_RANDOM회의 평균 수익."""
    o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n = len(bars)
    times = bars.index
    tday = bars["tday"].to_numpy()
    kst = bars["kst_open_hour"].to_numpy()
    lo = int(np.searchsorted(times, START))
    hi = n - E.HOLD_BARS  # 35봉을 다 관측할 수 있는 진입만
    pool = np.arange(max(lo, 1), max(hi, lo + 1))
    if manual:
        pool = pool[(tday[pool] == tday[pool - 1]) & (kst[pool] >= 8)]
    out = []
    for t in trades:
        if len(pool) == 0:
            out.append(math.nan)
            continue
        r = (t["entry"] - t["stop"]) / t["entry"]
        rets = []
        for j in rng.choice(pool, N_RANDOM):
            entry = o[j]
            stop, target = entry * (1 - r), entry * (1 + tp_r * r)
            px = math.nan
            for k in range(j, j + E.HOLD_BARS):
                if o[k] <= stop:
                    px = o[k]
                elif o[k] >= target:
                    px = o[k]
                elif l[k] <= stop:
                    px = stop
                elif h[k] >= target:
                    px = target
                elif k == j + E.HOLD_BARS - 1:
                    px = c[k]
                if not math.isnan(px):
                    break
            rets.append(px / entry - 1)
        out.append(float(np.mean(rets)))
    return out


def run_symbol(sym):
    path = CACHE / f"{sym}.parquet"
    if not path.exists():
        return sym, None
    m30 = pd.read_parquet(path)
    rng = np.random.default_rng(int(hashlib.md5(sym.encode()).hexdigest()[:8], 16))  # 실행마다 같은 무작위 표본
    rows, counts = [], {}
    # 사전 변동성(7월 전에 알 수 있는 값): 5~6월 정규장 일별 종가 수익률의 표준편차
    rth = E.build_bars(m30, "rth", START)
    daily = rth.groupby(rth.index.date)["close"].last()
    pre_vol = float(np.log(daily).diff().std()) if len(daily) >= 20 else math.nan
    for sname, (sess, manual) in SESSIONS.items():
        bars = E.build_bars(m30, sess, CUT)
        if len(bars) < 60:
            continue
        new_listing = bars.index[0] > CALC_FROM + pd.Timedelta(days=5)
        for shape, strict in SHAPES.items():
            sig = E.find_signals(bars, strict, new_listing=new_listing)
            for tname, tp in TARGETS.items():
                key = f"{sname}_{shape}_{tname}"
                trades, gaps, nsig = E.simulate(bars, sig[0], sig[1], manual=manual, tp_r=tp, start=CALC_FROM, sym=sym,
                                                  count_from=START)
                for t in trades:
                    t["variant"] = key
                    t["mature"] = t["entry_i"] + E.HOLD_BARS - 1 < t["n_bars"]
                    t["entry_hour"] = t["entry_time"].hour
                    t["handle_bars"] = int(sig[2][t["signal_i"]]) if "signal_i" in t else 0
                main_trades = [t for t in trades if t["entry_time"] >= START]
                counts[key] = dict(gaps=gaps, signals=nsig)
                if key in MAIN:
                    mature = [t for t in main_trades if t["closed"] and t["mature"]]
                    ctrl = random_control(bars, mature, manual, tp, rng)
                    for t, cr in zip(mature, ctrl):
                        t["ctrl_ret"] = cr
                rows.extend(trades)
    for t in rows:
        t["group"] = group_of(sym)
        t["pre_vol"] = pre_vol
    return sym, dict(trades=rows, counts=counts, pre_vol=pre_vol)


def boot_ci(df, col="ret", n=2000, seed=7):
    if df.empty:
        return [math.nan, math.nan]
    days = df["signal_day"].to_numpy()
    uniq, inv = np.unique(days, return_inverse=True)
    sums = np.bincount(inv, weights=df[col].to_numpy())
    cnts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(uniq), size=(n, len(uniq)))
    means = sums[pick].sum(1) / cnts[pick].sum(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def stats(df, ci=True):
    df = df[df["closed"]]
    if df.empty:
        return dict(n=0)
    r = df["ret"]
    wins, losses = r[r > 0], r[r <= 0]
    out = dict(n=int(len(df)), wins=int((r > 0).sum()), win_rate=float((r > 0).mean()), mean=float(r.mean()),
               median=float(r.median()), mean_r=float(df["r_mult"].mean()), sum=float(r.sum()),
               avg_win=float(wins.mean()) if len(wins) else math.nan,
               avg_loss=float(losses.mean()) if len(losses) else math.nan,
               stops=int(df["reason"].str.startswith("stop").sum()), targets=int(df["reason"].str.startswith("target").sum()),
               times=int((df["reason"] == "time").sum()), ambiguous=int(df["ambiguous"].sum()),
               symbols=int(df["sym"].nunique()), signal_days=int(df["signal_day"].nunique()),
               after_cost={f"{c:.3f}": float((r - c).mean()) for c in COSTS})
    if ci:
        out["mean_ci95_day_cluster"] = boot_ci(df)
    return out


def control_stats(df):
    df = df[df["closed"] & df["mature"] & df["ctrl_ret"].notna()]
    if df.empty:
        return dict(n=0)
    d = df.assign(excess=df["ret"] - df["ctrl_ret"])
    return dict(n=int(len(d)), pattern_mean=float(d["ret"].mean()), random_mean=float(d["ctrl_ret"].mean()),
                excess=float(d["excess"].mean()), excess_ci95_day_cluster=boot_ci(d, "excess"))


def rolling(trades, session):
    """매월 직전 2개월에 끝난 거래로 설정 4개 중 평균 1위를 골라 그 달에 쓴다."""
    keys = [f"{session}_{s}_{t}" for s in SHAPES for t in TARGETS]
    rows, picked = [], []
    for month in pd.date_range("2026-07-01", "2026-12-01", freq="MS", tz=E.ET):
        nxt = month + pd.offsets.MonthBegin(1)
        prior = month - pd.DateOffset(months=2)
        score = {}
        for k in keys:
            d = trades[(trades["variant"] == k) & trades["closed"] & (trades["entry_time"] >= prior)
                       & (trades["exit_time"] < month)]
            score[k] = (d["ret"].mean() if len(d) >= 5 else -math.inf, len(d))
        choice = max(keys, key=lambda k: score[k][0])
        if score[choice][0] == -math.inf:
            choice = f"{session}_local_1r"
        cur = trades[(trades["variant"] == choice) & (trades["entry_time"] >= month) & (trades["entry_time"] < min(nxt, CUT))]
        picked.append(cur)
        s = stats(cur, ci=False)
        rows.append(dict(month=str(month.date())[:7], choice=choice, prior={k: [v[0], v[1]] for k, v in score.items()},
                         n=s.get("n", 0), mean=s.get("mean"), win_rate=s.get("win_rate")))
    pooled = pd.concat(picked) if picked else pd.DataFrame()
    return dict(months=rows, pooled=stats(pooled) if len(pooled) else dict(n=0))


def main():
    syms = [ticker(s) for s in all_symbols()]
    results, counts, vols = [], {}, {}
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as ex:
        for sym, res in ex.map(run_symbol, syms, chunksize=4):
            if res is None:
                continue
            results.extend(res["trades"])
            counts[sym] = res["counts"]
            vols[sym] = res["pre_vol"]
    df = pd.DataFrame(results)
    df["signal_day"] = pd.to_datetime(df["signal"].map(lambda x: x.date().isoformat()))
    df["month"] = df["entry_time"].map(lambda x: x.strftime("%Y-%m"))
    live = df[df["entry_time"] >= START]
    q3 = (live["entry_time"] < pd.Timestamp("2026-10-01", tz=E.ET))
    v = pd.Series(vols).dropna()
    cuts = v.quantile([1 / 3, 2 / 3]).to_list()
    vol_bucket = {s: ("1_low" if x <= cuts[0] else "2_mid" if x <= cuts[1] else "3_high") for s, x in v.items()}
    summary = dict(pre_vol_cuts_daily_std=cuts, by_pre_vol={}, universe=dict(requested=len(syms), with_data=len(counts),
                                 missing=sorted(set(syms) - set(counts))),
                   window=dict(start=str(START), cut=str(CUT)), variants={}, by_group={}, by_month={},
                   eth_entry_hour={}, control={}, rolling={})
    for key in sorted(live["variant"].unique()):
        d = live[live["variant"] == key]
        summary["variants"][key] = dict(all=stats(d), q3=stats(d[q3.loc[d.index]]), q4_recent=stats(d[~q3.loc[d.index]]),
                                        open_at_cut=int((~d["closed"]).sum()),
                                        signals=int(sum(c.get(key, {}).get("signals", 0) for c in counts.values())),
                                        gap_cancels=int(sum(c.get(key, {}).get("gaps", 0) for c in counts.values())))
    for key in MAIN:
        d = live[live["variant"] == key]
        summary["by_group"][key] = {g: dict(all=stats(x, ci=False), q4_recent=stats(x[~q3.loc[x.index]], ci=False))
                                    for g, x in d.groupby("group")}
        summary["by_month"][key] = {m: stats(x, ci=False) for m, x in d.groupby("month")}
        tercile = d["sym"].map(vol_bucket)
        summary["by_pre_vol"][key] = {b: dict(all=stats(x, ci=False), q4_recent=stats(x[~q3.loc[x.index]], ci=False))
                                      for b, x in d.groupby(tercile)}
        summary["control"][key] = dict(all=control_stats(d), q3=control_stats(d[q3.loc[d.index]]),
                                       q4_recent=control_stats(d[~q3.loc[d.index]]))
        if key.startswith("eth"):
            bucket = pd.cut(d["entry_hour"], [-1, 8, 9, 15, 24], labels=["pre_04_09", "open_09", "rth_10_15", "post_16_19"])
            summary["eth_entry_hour"][key] = {str(b): stats(x, ci=False) for b, x in d.groupby(bucket, observed=True)}
    for session in ("eth", "ethm", "rth"):
        summary["rolling"][session] = rolling(df, session)
    OUT.mkdir(exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    cols = ["variant", "group", "sym", "signal", "entry_time", "exit_time", "entry", "stop", "target", "exit", "reason",
            "ret", "r_mult", "bars_held", "ambiguous", "closed", "mature", "ctrl_ret"]
    live[live["variant"].isin(MAIN)][cols].sort_values(["variant", "entry_time", "sym"]).to_csv(OUT / "trades_main.csv", index=False)
    # 트레이딩뷰 대조: 종목별 7월 이후 닫힌 거래 수·승·수익 합
    tv = []
    for sym, c in counts.items():
        row = dict(sym=sym)
        for key, tag in (("rth_local_1r", "r"), ("eth_local_1r", "e"), ("ethm_local_1r", "m")):
            d = live[(live["variant"] == key) & (live["sym"] == sym) & live["closed"]]
            row.update({f"{tag}N": len(d), f"{tag}W": int((d["ret"] > 0).sum()), f"{tag}S": float(d["ret"].sum()),
                        f"{tag}G": c.get(key, {}).get("signals", 0)})
        tv.append(row)
    pd.DataFrame(tv).to_csv(OUT / "local_per_symbol.csv", index=False)
    print(json.dumps({k: {p: summary["variants"][k][p].get("mean") for p in ("all", "q3", "q4_recent")} for k in summary["variants"]}, indent=1))


if __name__ == "__main__":
    main()
