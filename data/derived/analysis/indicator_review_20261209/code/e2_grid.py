"""E2 경고·대피 고도화와 추세 5단계 통합 (BRIEF2.md 'E2', 2026-12-09 사전 등록 그대로).

격자(롱 3종목 SOXL·KORU·MU 같은 설정) 16개 = 띠 {0,1,2,3}% × 확인 일수 {1,2} × M {끔, 켬}
- 대피선 W = min(EMA10,EMA20)×(1−띠), 재매수선 R = max×(1+띠). EMA = eval_exitband.ema(ewm adjust=False, 2024-06부터 이어 옴).
- 확인 k일: 보유 중 종가 < W가 k거래일 연속이면 다음 정규장 시가 대피, 대피 중 종가 > R이 k거래일 연속이면 다음 정규장 시가 재매수.
  연속 횟수는 상태가 바뀌면 0부터 다시 센다. 첫 상태 = 보유(1단계와 같음).
- M: E 보유 중 그날 적용 단계(직전 종가의 추세 5단계, eval_trend5.zone_calc)가 0 이하이면 비중 0.5, 아니면 1. 대피 중 0.
  단계가 아직 없는 날(2024 앞부분, bar_index<129)은 1. 비중 변화도 다음 정규장 시가 체결(직전 종가에서 정해진다).
- 손익: 그날 시가 → 다음 날 시가(밤사이 갭 포함), 맨 끝 날 12/08은 12/08 19:59 ET 1분봉 종가(eval_exitband.daily_state 그대로).
  비중 w의 하루 로그수익 = log(1 + w·(e^r − 1)) (비중 0.5는 매일 시가에 반으로 맞춤). w∈{0,1}이면 w·r과 같아 1단계와 같다.
- 낙폭: 창 첫 시가 = 1에서 출발한 자산 곡선. 종가 기준 = 매일 종가 시점 값 [1, E_c…], 시가 기준 = 매일 시가 시점 값과 끝 값 [E_o…, 끝].
- 전환 수 = 창 안 보유/대피 체결 수. 비중 변경 수(M)는 따로. 헛대피 = 창 안 대피 체결 뒤 5거래일 안에 더 높은 시가로 재매수(1단계 정의).
- 비용 본값 0%. 편도 0.1%·0.25%는 민감도(|Δ비중|마다 차감, 0.5 비중 매일 맞춤 비용은 안 뺌).
선택 지표: SEL(01-02~10-30) 롱 3종목 규칙 로그수익 합. 같으면 격자 순서가 앞인 것(띠 작은 것 → 확인 1일 → M 끔).
확인: CONF(11-02~12-08). 이동 전방: 4~12월 달마다 직전 3개월(달 단위) 로그수익 합 1위를 그달에 쓴다(같으면 격자 순서).
SOXS: ① 자기 띠 = 롱 3종목 SEL 1위의 띠·확인 일수(M 없이; 1위가 M 켬이면 SOXS 자기 단계 M 판도 보조로) ② 거울 = SOXL 기본(띠0·1일) 상태가 대피인 날 SOXS 보유.
보조(사후 변경 표시): 시점 값 TV = Σw·r − f·Σr, f = 2026 연간(01-02~12-08) 평균 비중(1단계는 창 안 평균).
실행: PYTHONIOENCODING=utf-8 py data/derived/analysis/indicator_review_20261209/code/e2_grid.py
결과: results/e2_grid.csv, results/e2.json, results/e2_summary.txt
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D  # noqa: E402
import eval_exitband as EB  # noqa: E402
import eval_trend5 as T5  # noqa: E402

OUT = os.path.join(HERE, "..", "results")
LONG3 = ["SOXL", "KORU", "MU"]
SEL = ("2026-01-02", "2026-10-30")
CONF = (D.EVAL0, D.EVAL1)
RQ = (D.RECENT_Q, D.EVAL1)
Y26 = (D.Y2026, D.EVAL1)
BANDS = (0.0, 0.01, 0.02, 0.03)
CONFS = (1, 2)
MS = (False, True)
GRID = [dict(band=b, k=k, M=m) for b in BANDS for k in CONFS for m in MS]   # 0번 = 기본값(띠0·1일·M 끔)
COSTS = (0.0,) + D.COST_SENS


def cname(c: dict) -> str:
    return f"띠{c['band']*100:.0f}%·확인{c['k']}일·M{'켬' if c['M'] else '끔'}"


def months_2026():
    out = []
    for m in range(1, 13):
        a = f"2026-{m:02d}-01" if m > 1 else D.Y2026
        z = min((pd.Timestamp(f"2026-{m:02d}-01") + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d"), D.EVAL1)
        out.append((f"2026-{m:02d}", (a, z)))
    return out


MONTHS = months_2026()
WINDOWS = {"SEL": SEL, "CONF": CONF, "RQ": RQ, "Y2026": Y26} | {m: r for m, r in MONTHS}

_base: dict[str, pd.DataFrame] = {}


def base(sym: str) -> pd.DataFrame:
    """가격·수익률·EMA·추세 단계(1단계 코드에서)."""
    if sym not in _base:
        d = EB.daily_state(sym)
        zn, _, _ = T5.zone_calc(d["Close"].to_numpy(float))
        d["zone"] = zn
        _base[sym] = d
    return _base[sym]


def run(sym: str, band: float, k: int, M: bool, zone_sym: str | None = None) -> pd.DataFrame:
    d = base(sym)
    C = d["Close"].to_numpy(float)
    e10, e20 = d["ema10"].to_numpy(float), d["ema20"].to_numpy(float)
    W = np.minimum(e10, e20) * (1 - band)
    R = np.maximum(e10, e20) * (1 + band)
    st, cnt, after = True, 0, []
    for c, w, r in zip(C, W, R):
        cond = (c < w) if st else (c > r)
        cnt = cnt + 1 if cond else 0
        if cnt >= k:
            st, cnt = (not st), 0
        after.append(st)
    after = np.array(after)
    hold = np.r_[True, after[:-1]]                       # 그날 시가~다음 시가 보유(직전 종가 뒤 상태)
    w = hold.astype(float)
    if M:
        z = base(zone_sym or sym)["zone"].to_numpy(float)
        zprev = np.r_[np.nan, z[:-1]]                    # 그날 적용 단계 = 직전 종가 단계
        half = np.isfinite(zprev) & (zprev <= 0)
        w = np.where(hold & half, 0.5, w)
    out = pd.DataFrame({"hold": hold, "w": w, "W": W, "R": R}, index=d.index)
    for col in ("Open", "Close", "next_open", "r", "r_oc", "r_cn"):
        out[col] = d[col]
    out.attrs["end_px"] = d.attrs["end_px"]
    return out


def mirror_soxs() -> pd.DataFrame:
    """SOXS를 SOXL 기본 상태(띠0·1일·M 끔)가 대피인 날만 보유."""
    s = run("SOXL", 0.0, 1, False)
    d = base("SOXS")
    assert (d.index == s.index).all()
    hold = ~s["hold"].to_numpy(bool)
    out = pd.DataFrame({"hold": hold, "w": hold.astype(float)}, index=d.index)
    for col in ("Open", "Close", "next_open", "r", "r_oc", "r_cn"):
        out[col] = d[col]
    out.attrs["end_px"] = d.attrs["end_px"]
    return out


def sl(x: pd.DataFrame, rng) -> pd.DataFrame:
    return x.loc[(x.index >= rng[0]) & (x.index <= rng[1])]


def false_exits(x: pd.DataFrame, rng) -> tuple[int, int]:
    """창 안 대피 체결 수, 그중 헛대피(5거래일 안 더 높은 시가 재매수) 수."""
    h = x["hold"].to_numpy(bool)
    o = x["Open"].to_numpy(float)
    idx = x.index
    n_ex, n_false = 0, 0
    for i in range(1, len(h)):
        if h[i - 1] and not h[i] and rng[0] <= str(idx[i].date()) <= rng[1]:
            n_ex += 1
            j = next((j for j in range(i + 1, len(h)) if h[j]), None)
            if j is not None and j - i <= 5 and o[j] > o[i]:
                n_false += 1
    return n_ex, n_false


def score(x: pd.DataFrame, rng, cost: float = 0.0, f26: float | None = None) -> dict:
    full_w = x["w"].to_numpy(float)
    dw_full = np.abs(np.diff(np.r_[full_w[0], full_w]))                   # 그날 시가 비중 변화
    sw_full = np.r_[False, x["hold"].to_numpy(bool)[1:] != x["hold"].to_numpy(bool)[:-1]]
    mask = (x.index >= rng[0]) & (x.index <= rng[1])
    w, r = full_w[mask], x["r"].to_numpy(float)[mask]
    roc, o, c, nx = x["r_oc"].to_numpy(float)[mask], x["Open"].to_numpy(float)[mask], x["Close"].to_numpy(float)[mask], x["next_open"].to_numpy(float)[mask]
    dw, sw = dw_full[mask], sw_full[mask]
    g = np.log1p(w * np.expm1(r)) + np.log1p(-cost * dw)                  # 하루 로그수익(비용 차감)
    Eo = np.exp(np.r_[0.0, np.cumsum(g)])                                 # 각 시가 시점(+끝)
    Ec = Eo[:-1] * np.exp(np.log1p(-cost * dw)) * (1 + w * np.expm1(roc))  # 각 종가 시점
    dd = lambda e: float((e / np.maximum.accumulate(e) - 1).min())        # noqa: E731
    bo = np.r_[o / o[0], nx[-1] / o[0]]                                   # 보유: 시가 시점 o/o0, 끝 = 마지막 next_open
    bc = np.r_[1.0, c / o[0]]
    n_ex, n_false = false_exits(x, rng)
    out = {"days": int(mask.sum()), "log": float(g.sum()), "ret%": 100 * float(np.expm1(g.sum())), "bh_log": float(r.sum()),
           "bh%": 100 * float(np.expm1(r.sum())), "mdd_close%": 100 * dd(np.r_[1.0, Ec]), "mdd_open%": 100 * dd(Eo),
           "bh_mdd_close%": 100 * dd(bc), "bh_mdd_open%": 100 * dd(bo), "switches": int(sw.sum()), "w_changes": int((dw > 0).sum()),
           "exits": n_ex, "false_exits": n_false, "expo%": 100 * float(w.mean())}
    if f26 is not None:
        out["tv_f26_log"] = float((w * r).sum() - f26 * r.sum())
        out["tv_fwin_log"] = float(((w - w.mean()) * r).sum())
    return out


def f2026(x: pd.DataFrame) -> float:
    return float(sl(x, Y26)["w"].mean())


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    runs = {i: {s: run(s, c["band"], c["k"], c["M"]) for s in LONG3} for i, c in enumerate(GRID)}
    rows, S = [], {}
    for i, c in enumerate(GRID):
        S[i] = {}
        for wn, rng in WINDOWS.items():
            per = {s: score(runs[i][s], rng, 0.0, f2026(runs[i][s])) for s in LONG3}
            cs = {cost: sum(score(runs[i][s], rng, cost)["log"] for s in LONG3) for cost in D.COST_SENS} if wn in ("SEL", "CONF", "RQ", "Y2026") else {}
            agg = {"sum_log": sum(v["log"] for v in per.values()), "sum_bh_log": sum(v["bh_log"] for v in per.values()),
                   "worst_mdd_close%": min(v["mdd_close%"] for v in per.values()), "worst_mdd_open%": min(v["mdd_open%"] for v in per.values()),
                   "switches": sum(v["switches"] for v in per.values()), "false_exits": sum(v["false_exits"] for v in per.values()),
                   "exits": sum(v["exits"] for v in per.values()), "w_changes": sum(v["w_changes"] for v in per.values()),
                   "tv_f26_sum": sum(v["tv_f26_log"] for v in per.values()), "tv_fwin_sum": sum(v["tv_fwin_log"] for v in per.values()),
                   "cost": cs}
            S[i][wn] = {"per": per, "agg": agg}
            row = {"cand": i, "name": cname(c), "band%": c["band"] * 100, "confirm_days": c["k"], "M": int(c["M"]), "window": wn,
                   "from": rng[0], "to": rng[1], "sum_log%p": round(100 * agg["sum_log"], 3), "sum_bh_log%p": round(100 * agg["sum_bh_log"], 3),
                   "worst_mdd_close%": round(agg["worst_mdd_close%"], 2), "worst_mdd_open%": round(agg["worst_mdd_open%"], 2),
                   "switches": agg["switches"], "w_changes": agg["w_changes"], "exits": agg["exits"], "false_exits": agg["false_exits"],
                   "tv_f2026_sum%p(사후)": round(100 * agg["tv_f26_sum"], 3), "tv_fwin_sum%p": round(100 * agg["tv_fwin_sum"], 3)}
            for cost, v in cs.items():
                row[f"sum_log%p_cost{cost*100:.2f}"] = round(100 * v, 3)
            for s, v in per.items():
                for kk in ("ret%", "bh%", "mdd_close%", "mdd_open%", "bh_mdd_close%", "bh_mdd_open%", "switches", "false_exits", "expo%"):
                    row[f"{s}_{kk}"] = round(v[kk], 2) if isinstance(v[kk], float) else v[kk]
            rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "e2_grid.csv"), index=False, encoding="utf-8-sig")

    res: dict = {"definition": __doc__.split("실행:")[0].strip(), "grid": [cname(c) for c in GRID]}
    # 1) 1단계 재현
    b = S[0]
    res["baseline_repro"] = {
        "CONF_ret%": {s: round(b["CONF"]["per"][s]["ret%"], 2) for s in LONG3},
        "SEL_ret%": {s: round(b["SEL"]["per"][s]["ret%"], 2) for s in LONG3},
        "expected_CONF": {"SOXL": 0.0, "KORU": -4.69, "MU": -4.38}, "expected_SEL": {"SOXL": 291.38, "KORU": 67.29, "MU": 181.43},
    }
    exp_all = list(res["baseline_repro"]["expected_CONF"].values()) + list(res["baseline_repro"]["expected_SEL"].values())
    got_all = list(res["baseline_repro"]["CONF_ret%"].values()) + list(res["baseline_repro"]["SEL_ret%"].values())
    res["baseline_repro"]["match"] = bool(all(abs(a - g) < 0.006 for a, g in zip(exp_all, got_all)))

    # 2) SEL 1위
    sel_key = lambda i: (round(S[i]["SEL"]["agg"]["sum_log"], 12), -i)  # noqa: E731
    order_sel = sorted(range(len(GRID)), key=sel_key, reverse=True)
    best = order_sel[0]
    ties = [i for i in range(len(GRID)) if abs(S[i]["SEL"]["agg"]["sum_log"] - S[best]["SEL"]["agg"]["sum_log"]) < 1e-12 and i != best]
    order_conf = sorted(range(len(GRID)), key=lambda i: S[i]["CONF"]["agg"]["sum_log"], reverse=True)
    conf_vals = np.array([S[i]["CONF"]["agg"]["sum_log"] for i in range(len(GRID))])
    rank_best = int(1 + (conf_vals > S[best]["CONF"]["agg"]["sum_log"] + 1e-12).sum())
    rank_base = int(1 + (conf_vals > S[0]["CONF"]["agg"]["sum_log"] + 1e-12).sum())

    def brief(i, wn):
        a = S[i][wn]["agg"]
        return {"sum_log%p": round(100 * a["sum_log"], 2), "sum_bh_log%p": round(100 * a["sum_bh_log"], 2),
                "ret%": {s: round(S[i][wn]["per"][s]["ret%"], 2) for s in LONG3}, "bh%": {s: round(S[i][wn]["per"][s]["bh%"], 2) for s in LONG3},
                "mdd_close%": {s: round(S[i][wn]["per"][s]["mdd_close%"], 2) for s in LONG3},
                "mdd_open%": {s: round(S[i][wn]["per"][s]["mdd_open%"], 2) for s in LONG3},
                "bh_mdd_close%": {s: round(S[i][wn]["per"][s]["bh_mdd_close%"], 2) for s in LONG3},
                "worst_mdd_close%": round(a["worst_mdd_close%"], 2), "worst_mdd_open%": round(a["worst_mdd_open%"], 2),
                "switches": a["switches"], "w_changes": a["w_changes"], "exits": a["exits"], "false_exits": a["false_exits"],
                "cost_sens_sum_log%p": {f"{k*100:.2f}%": round(100 * v, 2) for k, v in a["cost"].items()},
                "tv_f2026_sum%p(사후)": round(100 * a["tv_f26_sum"], 2), "tv_fwin_sum%p": round(100 * a["tv_fwin_sum"], 2)}

    res["sel_order"] = [{"rank": r + 1, "cand": cname(GRID[i]), "SEL_sum_log%p": round(100 * S[i]["SEL"]["agg"]["sum_log"], 2),
                         "CONF_sum_log%p": round(100 * S[i]["CONF"]["agg"]["sum_log"], 2), "RQ_sum_log%p": round(100 * S[i]["RQ"]["agg"]["sum_log"], 2)}
                        for r, i in enumerate(order_sel)]
    res["sel_best"] = {"cand": cname(GRID[best]), "index": best, "ties_on_SEL": [cname(GRID[i]) for i in ties],
                       **{wn: brief(best, wn) for wn in ("SEL", "CONF", "RQ", "Y2026")}}
    res["baseline"] = {"cand": cname(GRID[0]), **{wn: brief(0, wn) for wn in ("SEL", "CONF", "RQ", "Y2026")}}
    res["conf_distribution"] = {"best_rank_of_16": rank_best, "baseline_rank_of_16": rank_base,
                                "min%p": round(100 * conf_vals.min(), 2), "median%p": round(100 * float(np.median(conf_vals)), 2),
                                "max%p": round(100 * conf_vals.max(), 2), "n_distinct": int(len(np.unique(np.round(conf_vals, 10)))),
                                "order": [{"cand": cname(GRID[i]), "CONF_sum_log%p": round(100 * conf_vals[i], 2)} for i in order_conf]}
    res["monthly_best_vs_base"] = {m: {"best_sum_log%p": round(100 * S[best][m]["agg"]["sum_log"], 2),
                                       "base_sum_log%p": round(100 * S[0][m]["agg"]["sum_log"], 2),
                                       "best_ret%": {s: round(S[best][m]["per"][s]["ret%"], 2) for s in LONG3},
                                       "base_ret%": {s: round(S[0][m]["per"][s]["ret%"], 2) for s in LONG3}} for m, _ in MONTHS}

    # 3) 이웃
    cb = GRID[best]
    nb = []
    bi = BANDS.index(cb["band"])
    for nbnd in (BANDS[bi - 1] if bi > 0 else None, BANDS[bi + 1] if bi + 1 < len(BANDS) else None):
        if nbnd is not None:
            nb.append(("띠", dict(cb, band=nbnd)))
    nb.append(("확인 일수", dict(cb, k=3 - cb["k"])))
    nb.append(("M", dict(cb, M=not cb["M"])))
    res["neighbors"] = []
    for axis, c in nb:
        j = GRID.index(c)
        res["neighbors"].append({"axis": axis, "cand": cname(c), "SEL_sum_log%p": round(100 * S[j]["SEL"]["agg"]["sum_log"], 2),
                                 "CONF_sum_log%p": round(100 * S[j]["CONF"]["agg"]["sum_log"], 2), "RQ_sum_log%p": round(100 * S[j]["RQ"]["agg"]["sum_log"], 2),
                                 "SEL_worst_mdd_close%": round(S[j]["SEL"]["agg"]["worst_mdd_close%"], 2),
                                 "CONF_worst_mdd_close%": round(S[j]["CONF"]["agg"]["worst_mdd_close%"], 2)})

    # 4) 이동 전방 검증: 4~12월, 직전 3개월(달 단위) 합 1위
    mnames = [m for m, _ in MONTHS]
    wf, wf_sum, base_sum = [], 0.0, 0.0
    for mi in range(3, 12):
        prev = mnames[mi - 3:mi]
        lb = {i: sum(S[i][p]["agg"]["sum_log"] for p in prev) for i in range(len(GRID))}
        top = max(range(len(GRID)), key=lambda i: (round(lb[i], 12), -i))
        m = mnames[mi]
        got, bb = S[top][m]["agg"]["sum_log"], S[0][m]["agg"]["sum_log"]
        wf_sum += got
        base_sum += bb
        wf.append({"month": m, "lookback": f"{prev[0]}~{prev[-1]}", "chosen": cname(GRID[top]),
                   "lookback_top_sum%p": round(100 * lb[top], 2), "lookback_base_sum%p": round(100 * lb[0], 2),
                   "month_chosen_sum_log%p": round(100 * got, 2), "month_base_sum_log%p": round(100 * bb, 2)})
    res["walk_forward"] = {"rows": wf, "wf_sum_log%p": round(100 * wf_sum, 2), "base_sum_log%p": round(100 * base_sum, 2),
                           "diff%p": round(100 * (wf_sum - base_sum), 2),
                           "months_better": int(sum(r["month_chosen_sum_log%p"] > r["month_base_sum_log%p"] + 1e-9 for r in wf)),
                           "months_worse": int(sum(r["month_chosen_sum_log%p"] < r["month_base_sum_log%p"] - 1e-9 for r in wf)),
                           "note": "달 경계에서 후보가 바뀌면 그달 첫 시가에 비중을 맞춘다(비용 0%). 12월은 12/1~12/8. 9~12월 룩백에 CONF(11월)가 들어가는 것은 전방 검증 정의대로다."}

    # 5) M 짝 비교
    pairs = []
    for bnd in BANDS:
        for k in CONFS:
            i0, i1 = GRID.index(dict(band=bnd, k=k, M=False)), GRID.index(dict(band=bnd, k=k, M=True))
            pr = {"pair": f"띠{bnd*100:.0f}%·확인{k}일"}
            for wn in ("SEL", "CONF", "RQ"):
                a0, a1 = S[i0][wn]["agg"], S[i1][wn]["agg"]
                pr[wn] = {"M_off%p": round(100 * a0["sum_log"], 2), "M_on%p": round(100 * a1["sum_log"], 2),
                          "diff%p": round(100 * (a1["sum_log"] - a0["sum_log"]), 2),
                          "worst_mdd_close_off%": round(a0["worst_mdd_close%"], 2), "worst_mdd_close_on%": round(a1["worst_mdd_close%"], 2)}
            pr["M_better_both"] = bool(pr["SEL"]["diff%p"] > 0 and pr["CONF"]["diff%p"] > 0)
            pairs.append(pr)
    res["M_pairs"] = {"rows": pairs, "M_wins_SEL": sum(p["SEL"]["diff%p"] > 0 for p in pairs),
                      "M_wins_CONF": sum(p["CONF"]["diff%p"] > 0 for p in pairs),
                      "M_wins_both": sum(p["M_better_both"] for p in pairs), "n_pairs": len(pairs)}

    # 6) SOXS 두 방식
    soxs = {"self_band(" + f"띠{cb['band']*100:.0f}%·확인{cb['k']}일)": run("SOXS", cb["band"], cb["k"], False),
            "mirror(SOXL 기본 대피일 보유)": mirror_soxs(),
            "참고_현재기본(띠0·1일)": run("SOXS", 0.0, 1, False)}
    if cb["M"]:
        soxs["보조_self_band+M(SOXS 자기 단계)"] = run("SOXS", cb["band"], cb["k"], True)
    res["soxs"] = {}
    for nm, x in soxs.items():
        res["soxs"][nm] = {}
        for wn in ("SEL", "CONF", "RQ", "Y2026"):
            v = score(x, WINDOWS[wn])
            res["soxs"][nm][wn] = {"log%p": round(100 * v["log"], 2), "ret%": round(v["ret%"], 2), "bh%": round(v["bh%"], 2),
                                   "mdd_close%": round(v["mdd_close%"], 2), "mdd_open%": round(v["mdd_open%"], 2),
                                   "bh_mdd_close%": round(v["bh_mdd_close%"], 2), "switches": v["switches"], "false_exits": v["false_exits"],
                                   "expo%": round(v["expo%"], 1),
                                   "cost_sens_log%p": {f"{c*100:.2f}%": round(100 * score(x, WINDOWS[wn], c)["log"], 2) for c in D.COST_SENS}}
    ks = list(soxs)
    a, m_ = res["soxs"][ks[0]], res["soxs"][ks[1]]
    res["soxs_verdict_inputs"] = {"mirror_better_SEL": m_["SEL"]["log%p"] > a["SEL"]["log%p"],
                                  "mirror_better_CONF": m_["CONF"]["log%p"] > a["CONF"]["log%p"]}

    # 7) 판정 재료
    bS, bC = S[best], S[0]
    res["verdict_inputs"] = {
        "best": cname(GRID[best]), "best_is_baseline": best == 0,
        "CONF_best_sum%p": round(100 * bS["CONF"]["agg"]["sum_log"], 2), "CONF_base_sum%p": round(100 * bC["CONF"]["agg"]["sum_log"], 2),
        "CONF_best_ge_base": bool(bS["CONF"]["agg"]["sum_log"] >= bC["CONF"]["agg"]["sum_log"] - 1e-12),
        "CONF_best_worst_mdd_close%": round(bS["CONF"]["agg"]["worst_mdd_close%"], 2), "CONF_base_worst_mdd_close%": round(bC["CONF"]["agg"]["worst_mdd_close%"], 2),
        "CONF_best_worst_mdd_open%": round(bS["CONF"]["agg"]["worst_mdd_open%"], 2), "CONF_base_worst_mdd_open%": round(bC["CONF"]["agg"]["worst_mdd_open%"], 2),
        "walk_forward_beats_base": res["walk_forward"]["wf_sum_log%p"] > res["walk_forward"]["base_sum_log%p"],
        "post_hoc_disclosure": "BRIEF2 격자는 1단계 11월 결과(E 손실은 SOXS, 롱 3종목은 창 전부터 대피)를 본 뒤 정했다.",
    }
    json.dump(res, open(os.path.join(OUT, "e2.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    write_summary(res)


def write_summary(res: dict) -> None:
    L = []
    P = L.append
    P("E2 경고·대피 고도화 + 추세 5단계 통합(M) — 롱 3종목 격자 16개 + SOXS (비용 0%, 2026-12-09, BRIEF2 사전 등록)")
    P("사후 정보 공개: 격자는 1단계 11월 결과(E 손실은 SOXS, 롱 3종목은 창 전부터 대피)를 본 뒤 정했다.")
    P("")
    br = res["baseline_repro"]
    P(f"[1단계 재현] 기본값(띠0·1일·M끔) CONF {br['CONF_ret%']} / SEL {br['SEL_ret%']}  기대 CONF {br['expected_CONF']} SEL {br['expected_SEL']}  일치 {br['match']}")
    P("")
    P("[SEL 순위] 롱 3종목 규칙 로그수익 합 %p (SEL 01-02~10-30 / CONF 11-02~12-08 / 최근 분기 09-01~12-08)")
    for r in res["sel_order"]:
        P(f"  {r['rank']:2d}. {r['cand']:<18} SEL {r['SEL_sum_log%p']:+8.2f}  CONF {r['CONF_sum_log%p']:+8.2f}  RQ {r['RQ_sum_log%p']:+8.2f}")
    sb, bs = res["sel_best"], res["baseline"]
    P("")
    P(f"[SEL 1위] {sb['cand']}  (SEL 동점: {sb['ties_on_SEL'] or '없음'})")
    for nm, x in (("1위", sb), ("기본", bs)):
        for wn in ("SEL", "CONF", "RQ", "Y2026"):
            v = x[wn]
            P(f"  {nm} {wn:5s} 합 {v['sum_log%p']:+8.2f}%p (보유 {v['sum_bh_log%p']:+8.2f})  규칙% {v['ret%']}  보유% {v['bh%']}")
            P(f"        낙폭 종가 {v['mdd_close%']} 시가 {v['mdd_open%']} (보유 종가 {v['bh_mdd_close%']})  전환 {v['switches']} 비중변경 {v['w_changes']} 대피 {v['exits']} 헛대피 {v['false_exits']}  "
              f"비용 {v['cost_sens_sum_log%p']}  TV(f=2026, 사후) {v['tv_f2026_sum%p(사후)']}  TV(f=창) {v['tv_fwin_sum%p']}")
    cd = res["conf_distribution"]
    P("")
    P(f"[CONF 분포] 1위 후보 순위 {cd['best_rank_of_16']}/16, 기본값 순위 {cd['baseline_rank_of_16']}/16, 최소 {cd['min%p']} 중앙 {cd['median%p']} 최대 {cd['max%p']} %p, 서로 다른 값 {cd['n_distinct']}개")
    P("  " + " | ".join(f"{o['cand']} {o['CONF_sum_log%p']:+.2f}" for o in cd["order"]))
    P("")
    P("[이웃] 축 하나씩 바꿈")
    for n in res["neighbors"]:
        P(f"  {n['axis']:<5} {n['cand']:<18} SEL {n['SEL_sum_log%p']:+8.2f}  CONF {n['CONF_sum_log%p']:+8.2f}  RQ {n['RQ_sum_log%p']:+8.2f}  낙폭(종가 최악) SEL {n['SEL_worst_mdd_close%']} CONF {n['CONF_worst_mdd_close%']}")
    P("")
    wf = res["walk_forward"]
    P(f"[이동 전방 검증 4~12월] 합 {wf['wf_sum_log%p']:+.2f}%p 대 기본 {wf['base_sum_log%p']:+.2f}%p (차 {wf['diff%p']:+.2f}), 나은 달 {wf['months_better']} 못한 달 {wf['months_worse']}")
    for r in wf["rows"]:
        P(f"  {r['month']} 룩백 {r['lookback']} → {r['chosen']:<18} (룩백 {r['lookback_top_sum%p']:+.2f} 대 기본 {r['lookback_base_sum%p']:+.2f})  그달 {r['month_chosen_sum_log%p']:+7.2f} 대 기본 {r['month_base_sum_log%p']:+7.2f}")
    P("")
    mp = res["M_pairs"]
    P(f"[M 짝 비교] M 켬이 나은 쌍: SEL {mp['M_wins_SEL']}/8, CONF {mp['M_wins_CONF']}/8, 둘 다 {mp['M_wins_both']}/8")
    for p in mp["rows"]:
        P(f"  {p['pair']:<11} SEL 끔 {p['SEL']['M_off%p']:+8.2f} 켬 {p['SEL']['M_on%p']:+8.2f} (차 {p['SEL']['diff%p']:+7.2f})  "
          f"CONF 끔 {p['CONF']['M_off%p']:+7.2f} 켬 {p['CONF']['M_on%p']:+7.2f} (차 {p['CONF']['diff%p']:+6.2f})  RQ 차 {p['RQ']['diff%p']:+6.2f}  "
          f"낙폭 CONF 끔 {p['CONF']['worst_mdd_close_off%']} 켬 {p['CONF']['worst_mdd_close_on%']}")
    P("")
    P("[SOXS 두 방식]")
    for nm, x in res["soxs"].items():
        P(f"  {nm}")
        for wn, v in x.items():
            P(f"    {wn:5s} 로그 {v['log%p']:+8.2f}%p 규칙 {v['ret%']:+8.2f}% 보유 {v['bh%']:+8.2f}%  낙폭 종가 {v['mdd_close%']:+7.2f} 시가 {v['mdd_open%']:+7.2f} (보유 {v['bh_mdd_close%']:+7.2f})  "
              f"전환 {v['switches']} 헛대피 {v['false_exits']} 노출 {v['expo%']}%  비용 {v['cost_sens_log%p']}")
    P(f"  판정 재료: {res['soxs_verdict_inputs']}")
    P("")
    P("[2026 달별 롱 3종목 합 %p] 1위 대 기본")
    for m, v in res["monthly_best_vs_base"].items():
        P(f"  {m}: 1위 {v['best_sum_log%p']:+8.2f}  기본 {v['base_sum_log%p']:+8.2f}")
    P("")
    P("[판정 재료] " + json.dumps(res["verdict_inputs"], ensure_ascii=False))
    open(os.path.join(OUT, "e2_summary.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
