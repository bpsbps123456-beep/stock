"""갈래 A2 trend_carry: 추세 등급 탭에서 7종목 주간 규칙으로 가져올 것이 있는가 (2026-12-08, Path-Q 연구).

변형(BRIEF.md·작업 지시, 결과 보기 전 고정)
  T1a/T1b 상승 배열 관문(종가>50일선>200일선) 실패 종목 제외: a=다음 순위로 채움(규칙 12위 유지 논리), b=현금
  T2a/T2b D 등급 제외, T3a/T3b B 이상만
  T4 TIME 비중 × (1+λ(추세 pct−0.5)) 뒤 상한(λ 0.5·1.0)
  T5 (1−w)·잔차 모멘텀 백분위 + w·추세 pct로 순위(w 0.25·0.5)
  T6 추세 모집단 D 비율 ≥30%(또는 40%)인 주는 전 비중 ×0.5
  T7 규칙 상위 4위(잔차 순위) 밖의 추세 S(·S+A) 미국 종목 같은 비중 주간 바구니(단독, 스윙 자리 후보)
대조: 제외 변형마다 같은 개수를 무작위로 빼는 200회, T6는 같은 주 수를 무작위로 고른 200회.
실행(저장소 루트): py -X utf8 data/derived/analysis/core_swing_20261208/code/trend_carry/run.py
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tc_lib as L  # noqa: E402
from tc_lib import C, S  # noqa: E402

COSTS = {"c0": 0.0, "c10": 0.0010}
N_PLACEBO = 200
SEED = 20261208
PERTURB_FROM = "2026-09-01"
KEY_WINDOWS = ["Y26", "SEL", "CONF", "Q", "JUL", "OCTNOV", "REB", "H1", "H2"]

RULE_CONFIGS = {
    "base": ("base", None),
    "T1a": ("T1a", None), "T1b": ("T1b", None),
    "T2a": ("T2a", None), "T2b": ("T2b", None),
    "T3a": ("T3a", None), "T3b": ("T3b", None),
    "T4_l0.5": ("T4", 0.5), "T4_l1.0": ("T4", 1.0),
    "T5_w0.25": ("T5", 0.25), "T5_w0.5": ("T5", 0.5),
    "T6_d30": ("T6", 0.30), "T6_d40": ("T6", 0.40),
}


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x) * 100, 2)


def stats_of(path: dict) -> dict:
    out = {}
    for ck, c in COSTS.items():
        p = L.with_cost(path, c)
        out[ck] = {w: {"ret_pct": r4(v["ret"]), "mdd_pct": r4(v["mdd"])} for w, v in L.all_windows(p["days"], p["close"]).items()}
    tg = path["targets"]
    inv = [sum(t.values()) for d, t in tg.items()]
    out["avg_invested"] = round(float(np.mean(inv)), 4) if inv else None
    out["turnover_sum"] = round(float(path["turnover"].sum()), 3)
    out["rebalances"] = len(tg)
    return out


def sleeve_members(book, sig):
    """T7 바구니 구성과 sleeve 표(주마다 추세 모집단 전 종목)."""
    rows = []
    for k, s in sig.items():
        if not s["ranked"]:
            continue
        rank_by_sym = {book.ticker[r["key"]]: r["rank"] for r in s["ranked"]}
        ts = s["trend"]
        for r in ts.itertuples():
            rr = rank_by_sym.get(r.symbol)
            rows.append({"decision_date": s["decision"], "rebalance_session": s["day"], "symbol": r.symbol,
                         "grade": r.grade, "trend_pct": r.trend_pct, "rule_rank": float(rr) if rr else np.nan,
                         "in_rule_top4": bool(rr is not None and rr <= 4), "in_time": rr is not None,
                         "up": r.up, "proxy_used": r.proxy_used, "d_share": s["d_share"]})
    df = pd.DataFrame(rows)
    mem = {}
    for name, grades, excl in (("T7_S", ("S",), True), ("T7_SA", ("S", "A"), True),
                               ("T7_S_incl_top4", ("S",), False), ("T7_SA_incl_top4", ("S", "A"), False),
                               ("POP_EW", None, False)):
        m = {}
        for day, g in df.groupby("rebalance_session"):
            sel = g if grades is None else g[g["grade"].isin(grades)]
            if excl:
                sel = sel[~sel["in_rule_top4"]]
            if grades is None:
                sel = sel[sel["grade"].notna()]
            m[day] = sorted(sel["symbol"])
        mem[name] = m
    return df, mem


def rest_members(book, base_path, sig):
    """비교용: 기본 규칙이 그 주 고른 종목 중 잔차 순위 5위 밖(티커), 같은 비중."""
    out = {}
    for k, s in sig.items():
        day = s["day"]
        if day not in base_path["targets"]:
            continue
        rank = {r["key"]: r["rank"] for r in s["ranked"]}
        out[day] = sorted(book.ticker[x] for x in base_path["targets"][day] if rank.get(x, 99) > 4)
    return out


def rolling(paths_c10: dict, days: list[str], lookback_months: int):
    """매달 첫 거래일에 직전 L개월(달력 달) 성적 1위 설정을 그달 내내(일별 수익 이어 붙임). 이력이 없으면 base."""
    d = pd.DatetimeIndex(days)
    month = d.to_period("M")
    firsts = [i for i in range(len(d)) if i == 0 or month[i] != month[i - 1]]
    names = list(paths_c10)
    daily = {n: paths_c10[n]["close"] / np.concatenate([[1.0], paths_c10[n]["close"][:-1]]) for n in names}
    chosen = np.empty(len(d), dtype=object)
    picks = {}
    for j, i in enumerate(firsts):
        end = j + 1 if j + 1 < len(firsts) else None
        i_end = firsts[j + 1] if end is not None else len(d)
        if j - lookback_months < 0:
            pick = "base"
        else:
            a = firsts[j - lookback_months]
            perf = {}
            for n in names:
                c = paths_c10[n]["close"]
                start = c[a - 1] if a > 0 else 1.0
                perf[n] = c[i - 1] / start - 1
            pick = max(names, key=lambda n: (perf[n], n == "base"))
        chosen[i:i_end] = pick
        picks[str(month[i])] = pick
    r = np.array([daily[chosen[t]][t] for t in range(len(d))])
    close = np.cumprod(r)
    return close, picks


def perturb(book, bars, rng):
    """PERTURB_FROM 뒤 가격만 무작위 경로로 바꾼다(결정 시점 확인)."""
    nb = {}
    for s, b in bars.items():
        b = b.copy()
        m = b.index > pd.Timestamp(PERTURB_FROM)
        f = np.exp(np.cumsum(rng.normal(0, 0.04, m.sum())))
        for col in ("Open", "High", "Low", "Close"):
            b.loc[m, col] = b.loc[m, col].to_numpy() * f
        nb[s] = b

    def pf(df):
        df = df.copy()
        m = np.asarray(df.index > PERTURB_FROM)
        f = np.exp(np.cumsum(rng.normal(0, 0.04, (m.sum(), df.shape[1])), axis=0))
        df.loc[m, :] = df.loc[m, :].to_numpy() * f
        return df

    rng_state = rng.bit_generator.state
    adj = pf(book.adj)
    rng.bit_generator.state = rng_state  # 같은 잡음을 시가·종가에도
    opn = pf(book.opn)
    rng.bit_generator.state = rng_state
    cls = pf(book.cls)
    return dataclasses.replace(book, adj=adj, opn=opn, cls=cls, _w={}), nb


def main():
    t0 = time.time()
    os.makedirs(L.OUT, exist_ok=True)
    book = S.load_book(through=L.END)
    ref = S.run_model(book)
    prices = L.Prices.from_book(book)
    reb = L.rebalance_days(book)
    syms = set().union(*[C.both_members(book.days[k]) for k in reb]) | {"QQQ"}
    syms |= {L.proxy_of(s) for s in syms if L.proxy_of(s)}
    bars = L.tab_bars(syms)
    missing = sorted(set(syms) - set(bars))
    sig = L.build_signals(book, bars)
    print(f"signals {time.time() - t0:.1f}s, missing bars {missing}", flush=True)

    # 1) 재현 확인
    paths = {}
    for name, (v, prm) in RULE_CONFIGS.items():
        paths[name] = L.run_path(book, prices, L.make_policy(book, sig, v, param=prm))
    parity = float(np.abs(paths["base"]["close"] - ref.close).max())
    assert parity < 1e-9, parity
    print(f"parity max |diff| {parity:.2e}, base Y26 {paths['base']['close'][-1] - 1:+.4%}", flush=True)
    days = paths["base"]["days"]

    # 2) T7 바구니
    sleeve_df, mem = sleeve_members(book, sig)
    mem["R_rest_EW"] = rest_members(book, paths["base"], sig)
    mem["QQQ"] = {d: ["QQQ"] for d in mem["T7_S"]}
    bprices = L.Prices.from_bars(bars, book.days)
    for name, m in mem.items():
        paths[name] = L.run_path(book, bprices, L.basket_policy(m, bprices, book))

    # 3) 결과표
    summary_cfg = {n: stats_of(p) for n, p in paths.items()}
    for n in RULE_CONFIGS:
        drops = [len(i.get("dropped", [])) for i in paths[n]["infos"].values()]
        halves = [i.get("half") for i in paths[n]["infos"].values() if "half" in i]
        summary_cfg[n]["weeks_with_drop"] = int(sum(1 for x in drops if x))
        summary_cfg[n]["names_dropped"] = int(sum(drops))
        if halves:
            summary_cfg[n]["half_weeks"] = [d for d, i in paths[n]["infos"].items() if i.get("half")]
    for n in mem:
        if n == "QQQ":
            continue
        cnt = [len(v) for v in mem[n].values()]
        summary_cfg[n]["avg_names"] = round(float(np.mean(cnt)), 2)
        summary_cfg[n]["empty_weeks"] = int(sum(1 for c in cnt if c == 0))

    # 4) 무작위 대조
    rng = np.random.default_rng(SEED)
    placebo = {}
    for n in ("T1a", "T1b", "T2a", "T2b", "T3a", "T3b"):
        counts = {d: len(i.get("dropped", [])) for d, i in paths[n]["infos"].items()}
        mode = "Pa" if n.endswith("a") else "Pb"
        dist = {ck: {w: [] for w in KEY_WINDOWS} for ck in COSTS}
        for _ in range(N_PLACEBO):
            p = L.run_path(book, prices, L.make_policy(book, sig, mode, rng=rng, drop_counts=counts))
            for ck, c in COSTS.items():
                pc = L.with_cost(p, c)
                for w in KEY_WINDOWS:
                    dist[ck][w].append(L.window_stats(days, pc["close"], w)["ret"])
        placebo[n] = _pctile(paths[n], dist)
        print(n, "placebo done", f"{time.time() - t0:.0f}s", placebo[n]["c10"]["Y26"], flush=True)
    eligible = [d for d in paths["base"]["targets"]]
    for n in ("T6_d30", "T6_d40"):
        nh = len(summary_cfg[n].get("half_weeks", []))
        dist = {ck: {w: [] for w in KEY_WINDOWS} for ck in COSTS}
        if nh == 0:
            placebo[n] = {"note": "문턱을 넘은 주가 없어 기본 규칙과 같다(대조 불필요)"}
            continue
        for _ in range(N_PLACEBO):
            hw = set(rng.choice(eligible, size=nh, replace=False).tolist())
            p = L.run_path(book, prices, L.make_policy(book, sig, "P6", half_weeks=hw))
            for ck, c in COSTS.items():
                pc = L.with_cost(p, c)
                for w in KEY_WINDOWS:
                    dist[ck][w].append(L.window_stats(days, pc["close"], w)["ret"])
        placebo[n] = _pctile(paths[n], dist)
        print(n, "placebo done", placebo[n]["c10"]["Y26"], flush=True)

    # 4b) T6 민감도(사전 계획 밖 추가 설정 — 이동 전방 후보군에는 넣지 않는다): 문턱 20·25·35%와 발동 주의 기본 규칙 주간 수익
    t6s = {}
    reb_days = sorted(paths["base"]["targets"])
    bv = paths["base"]["value"]
    di = {d: i for i, d in enumerate(days)}
    for thr in (0.20, 0.25, 0.30, 0.35, 0.40):
        p = L.run_path(book, prices, L.make_policy(book, sig, "T6", param=thr))
        hw = [d for d, i in p["infos"].items() if i.get("half")]
        wk_ret = {}
        for d in hw:
            j = reb_days.index(d)
            i1 = di[reb_days[j + 1]] if j + 1 < len(reb_days) else None
            wk_ret[d] = r4((bv[i1] if i1 is not None else paths["base"]["close"][-1]) / bv[di[d]] - 1)
        st = stats_of(p)
        t6s[f"d{int(thr * 100)}"] = {"half_weeks": len(hw), "base_week_ret_pct_on_half_weeks": wk_ret,
                                     **{w: st["c10"][w]["ret_pct"] for w in ("Y26", "SEL", "CONF", "Q", "JUL", "OCTNOV", "REB")}}
    print("T6 sensitivity", json.dumps(t6s, ensure_ascii=False), flush=True)

    # 5) SEL → CONF (편도 10bp, 규칙 변형 13개 중 SEL 1위)
    c10 = {n: L.with_cost(paths[n], COSTS["c10"]) for n in RULE_CONFIGS}
    sel_ret = {n: L.window_stats(days, p["close"], "SEL")["ret"] for n, p in c10.items()}
    best = max(sel_ret, key=sel_ret.get)
    fwd = {"family": list(RULE_CONFIGS), "cost": "c10", "sel_rank": sorted(sel_ret, key=sel_ret.get, reverse=True),
           "best_on_SEL": best, "best_SEL_pct": r4(sel_ret[best]),
           "best_CONF_pct": summary_cfg[best]["c10"]["CONF"]["ret_pct"], "best_Q_pct": summary_cfg[best]["c10"]["Q"]["ret_pct"],
           "base_CONF_pct": summary_cfg["base"]["c10"]["CONF"]["ret_pct"], "base_Q_pct": summary_cfg["base"]["c10"]["Q"]["ret_pct"]}
    # 6) 이동 전방(매달 첫 거래일, 직전 1·3개월 1위)
    roll = {}
    eq_roll = {}
    for lb in (1, 3):
        close, picks = rolling(c10, days, lb)
        eq_roll[f"roll{lb}m_c10"] = close
        roll[f"{lb}m"] = {"picks": picks,
                          "windows": {w: {"ret_pct": r4(v["ret"]), "mdd_pct": r4(v["mdd"])}
                                      for w, v in L.all_windows(days, close).items()}}

    # 7) 시점 확인: 9/1 뒤 가격을 바꿔도 그 전 결정은 같아야 한다
    prng = np.random.default_rng(SEED + 1)
    book2, bars2 = perturb(book, bars, prng)
    sig2 = L.build_signals(book2, bars2)
    prices2 = L.Prices.from_book(book2)
    look = {"perturb_after": PERTURB_FROM, "checked_rebalances_before": 0, "mismatch": [], "changed_after": 0}
    for k, s in sig.items():
        if not s["ranked"]:
            continue
        before = s["decision"] < PERTURB_FROM
        t1 = s["trend"].set_index("symbol")[["grade", "trend_pct", "up"]]
        t2 = sig2[k]["trend"].set_index("symbol")[["grade", "trend_pct", "up"]]
        same = t1.fillna(-1).equals(t2.fillna(-1)) and [r["key"] for r in s["ranked"]] == [r["key"] for r in sig2[k]["ranked"]]
        if before:
            look["checked_rebalances_before"] += 1
            if not same:
                look["mismatch"].append(("signals", s["day"]))
        elif not same:
            look["changed_after"] += 1
    for n, (v, prm) in RULE_CONFIGS.items():
        p2 = L.run_path(book2, prices2, L.make_policy(book2, sig2, v, param=prm))
        for d, t in paths[n]["targets"].items():
            if book.days[book.days.index(d) - 1] < PERTURB_FROM:
                t2 = p2["targets"].get(d, {})
                if set(t) != set(t2) or any(abs(t[x] - t2[x]) > 1e-12 for x in t):
                    look["mismatch"].append((n, d))
    _, mem2 = sleeve_members(book2, sig2)
    for n in ("T7_S", "T7_SA"):
        for d, m in mem[n].items():
            if book.days[book.days.index(d) - 1] < PERTURB_FROM and mem2[n].get(d) != m:
                look["mismatch"].append((n, d))
    look["pass"] = not look["mismatch"]
    print("lookahead", look["pass"], look["checked_rebalances_before"], "changed after", look["changed_after"], flush=True)

    # 8) 저장
    eq_c = pd.DataFrame({f"{n}_{ck}": L.with_cost(p, c)["close"] for n, p in paths.items() for ck, c in COSTS.items()}, index=days)
    for k_, v_ in eq_roll.items():
        eq_c[k_] = v_
    eq_o = pd.DataFrame({f"{n}_{ck}": L.with_cost(p, c)["value"] for n, p in paths.items() for ck, c in COSTS.items()}, index=days)
    eq_c.index.name = eq_o.index.name = "session"
    eq_c.round(6).to_csv(os.path.join(L.OUT, "equity_close.csv"), encoding="utf-8")
    eq_o.round(6).to_csv(os.path.join(L.OUT, "equity_open.csv"), encoding="utf-8")
    sa = sleeve_df[sleeve_df["grade"].isin(["S", "A"])][
        ["decision_date", "rebalance_session", "symbol", "grade", "trend_pct", "rule_rank", "in_rule_top4"]]
    sa.reset_index(drop=True).to_parquet(os.path.join(L.OUT, "sleeve_weekly.parquet"), index=False)
    sleeve_df.reset_index(drop=True).to_parquet(os.path.join(L.OUT, "trend_weekly_all.parquet"), index=False)
    wk = []
    for n in RULE_CONFIGS:
        for d, t in paths[n]["targets"].items():
            i = paths[n]["infos"][d]
            wk.append({"config": n, "rebalance_session": d, "invested": sum(t.values()),
                       "names": ",".join(sorted(book.ticker[x] for x in t)),
                       "dropped": ",".join(sorted(book.ticker[x] for x in i.get("dropped", []))),
                       "half": i.get("half")})
    pd.DataFrame(wk).to_parquet(os.path.join(L.OUT, "weekly_targets.parquet"), index=False)

    weekly_sig = [{"rebalance_session": s["day"], "decision_close": s["decision"], "pop": s["n_pop"],
                   "graded": s["n_graded"], "d_share": round(s["d_share"], 4),
                   "n_S": int((s["trend"]["grade"] == "S").sum()), "n_A": int((s["trend"]["grade"] == "A").sum())}
                  for s in sig.values() if s["ranked"]]
    summary = {
        "stream": "trend_carry (A2)", "data_end": L.END, "model_start": days[0],
        "parity_max_abs_diff_vs_run_model": parity, "base_Y26_no_cost_pct": r4(paths["base"]["close"][-1] - 1),
        "path": "USD, desk run_model 시가 경로(주 첫 거래일 시가 교체·종가 평가), 구간 수익은 종가 기준",
        "cost_model": "c0 = 0, c10 = 리밸런스 시가 매매 비중 합 × 편도 0.10%",
        "trend_population": "common.both_members(리밸런스일) 미국 종목, 결정 종가 = 리밸런스 직전 세션 종가, 순위는 미국끼리",
        "missing_bars": missing,
        "n_configs": {"rule_variants": len(RULE_CONFIGS) - 1, "baskets": len(mem),
                      "t6_sensitivity_extra": 3,
                      "placebo_runs": N_PLACEBO * (6 + sum(1 for n in ("T6_d30", "T6_d40") if "note" not in placebo[n]))},
        "configs": summary_cfg, "placebo": placebo, "t6_sensitivity_c10": t6s, "sel_to_conf": fwd, "rolling_forward": roll,
        "lookahead": look, "weekly_signals": weekly_sig, "runtime_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(L.OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=str)
    _print(summary)


def _pctile(path, dist):
    """변형 수익이 무작위 대조 분포에서 몇 백분위인가(대조보다 낮은 비율 + 같으면 절반)."""
    out = {}
    for ck, c in COSTS.items():
        p = L.with_cost(path, c)
        out[ck] = {}
        for w in KEY_WINDOWS:
            x = L.window_stats(p["days"], p["close"], w)["ret"]
            arr = np.array(dist[ck][w], float)
            pct = float(((arr < x).sum() + 0.5 * (arr == x).sum()) / len(arr))
            out[ck][w] = {"variant_pct": r4(x), "placebo_median_pct": r4(float(np.median(arr))),
                          "placebo_p05_pct": r4(float(np.percentile(arr, 5))),
                          "placebo_p95_pct": r4(float(np.percentile(arr, 95))), "percentile": round(pct, 3)}
    return out


def _print(sm):
    rows = []
    for n, s in sm["configs"].items():
        row = {"config": n}
        for w in ("Y26", "SEL", "CONF", "Q", "JUL", "OCTNOV", "REB"):
            row[w] = s["c10"][w]["ret_pct"]
        row["Y26_c0"] = s["c0"]["Y26"]["ret_pct"]
        row["mddY"] = s["c10"]["Y26"]["mdd_pct"]
        row["inv"] = s.get("avg_invested")
        rows.append(row)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).to_string(index=False))
    for n, p in sm["placebo"].items():
        if "c10" in p:
            print(n, {w: p["c10"][w]["percentile"] for w in ("Y26", "SEL", "CONF", "Q")})
    print(json.dumps(sm["sel_to_conf"], ensure_ascii=False))
    for k, v in sm["rolling_forward"].items():
        print(k, {w: v["windows"][w]["ret_pct"] for w in ("Y26", "SEL", "CONF", "Q")}, v["picks"])


if __name__ == "__main__":
    main()
