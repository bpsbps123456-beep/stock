"""제로베이스 상대강도(zero/BRIEF.md §4) 통계: 본 시험·보조 5개·판정 기준 1~5·594개 전체·이동 선택·선택 편향(PBO·유효 시행·DSR).

입력: results/engine/의 config_returns_<변형>.parquet, invested_<변형>.parquet, n_held_<변형>.parquet, stock_paths.parquet.
출력: results/engine/summary.json, headline.csv, all_configs.csv, family_medians.csv, rolling_daily.csv.
정의: 누적 = Π(1+r)−1(진입일 기준 구간), 초과 = 누적(설정) − 누적(같은 시각 EW), 비용 반영 = r − 2·c·invested.
실행: py data/derived/analysis/semi_rs_20261218/zero/code/engine/stats.py  (주식 폴더에서)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
Z = os.path.dirname(os.path.dirname(HERE))
F = os.path.dirname(Z)
OUT = os.path.join(Z, "results", "engine")
ROOT = os.path.abspath(os.path.join(F, "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from engine import CONFIGS, KS, VARIANTS, WINDOWS  # noqa: E402

PERIODS = {"front": ("2026-07-01", "2026-10-30"), "back": ("2026-11-02", "2026-12-17"),
           "q4": ("2026-10-01", "2026-12-17"), "dec": ("2026-12-01", "2026-12-17")}
MAIN = "O15|M1|K3|F0|X2"
SECONDARY = ["O40|M1|K3|F0|X2", "O60|M1|K3|F0|X2", "P|M1|K3|F0|X2", "G15|M1|K3|F0|X2", "O15|M3|K3|F1|X2"]
COSTS = {"c10": 0.0010, "c25": 0.0025}
SEED = 20261218
NDRAW = 1000
WINTER_BLOCKED = {"O40", "G40", "O60", "G60"}
EVAL_START, EVAL_END = "2026-07-01", "2026-12-17"


def parse(cfg):
    sig, k, f, x = cfg.rsplit("|", 3)
    w, m = sig.split("|")
    return {"window": w, "measure": m, "K": int(k[1:]), "filter": f, "exit": x}


def ew_col(cfg):
    p = parse(cfg)
    return f"EW|{p['window']}|{p['exit']}"


def cum(r):
    r = np.asarray(r, float)
    return float(np.prod(1.0 + r) - 1.0) if len(r) else 0.0


def mdd(r):
    eq = np.concatenate([[1.0], np.cumprod(1.0 + np.asarray(r, float))])
    return float((eq / np.maximum.accumulate(eq) - 1.0).min())


def sl(df, period):
    a, b = PERIODS[period]
    return df.loc[a:b]


def load(variant):
    cr = pd.read_parquet(os.path.join(OUT, f"config_returns_{variant}.parquet"))
    inv = pd.read_parquet(os.path.join(OUT, f"invested_{variant}.parquet"))
    nh = pd.read_parquet(os.path.join(OUT, f"n_held_{variant}.parquet"))
    return cr, inv, nh


# ----------------------------------------------------------------------------- 무작위 K
def stock_timing_returns(sp, variant, window, exit_):
    """(진입일 × 종목) 같은 시각 보유 수익. 변형의 진입 규칙·유니버스를 따른다."""
    kind, core = VARIANTS[variant]
    sub = sp[sp["in_core40" if core else "in_universe"]]
    if kind == "close":
        ecol = "entry_close_P" if window == "P" else f"P_{window[1:]}"
    else:
        pre = "entry_vwap_" if kind == "vwap" else "entry_d5_"
        ecol = pre + ("P" if window == "P" else window[1:])
    xcol = "close" if exit_ == "X1" else "exit_x2"
    R = (sub[xcol] / sub[ecol] - 1.0).unstack("ticker")
    return R


def random_baseline(R, n_held, seed=SEED, ndraw=NDRAW):
    """매일 그 설정이 실제로 보유한 수(n_held)만큼 살 수 있는 종목에서 무작위로 골라 같은 비중. 반환 (ndraw × 일) 수익."""
    rng = np.random.default_rng(seed)
    days = n_held.index
    out = np.zeros((ndraw, len(days)))
    for t, dt in enumerate(days):
        n = int(n_held.loc[dt]) if np.isfinite(n_held.loc[dt]) else 0
        if n == 0:
            continue
        row = R.loc[dt].to_numpy(float)
        ok = np.flatnonzero(np.isfinite(row))
        vals = row[ok]
        n = min(n, len(ok))
        keys = rng.random((ndraw, len(ok)))
        pick = np.argsort(keys, axis=1)[:, :n]
        out[:, t] = vals[pick].mean(axis=1)
    return pd.DataFrame(out.T, index=days)


def pct_rank(x, dist):
    dist = np.asarray(dist)
    return float(100.0 * ((dist < x).mean() + 0.5 * (dist == x).mean()))


# ----------------------------------------------------------------------------- 설정 하나 요약
def config_block(cfg, cr, inv, sp, variant, nh, with_random=True):
    p = parse(cfg)
    ew = cr[ew_col(cfg)]
    sx = cr[f"SOXX|{p['window']}|{p['exit']}"]
    r = cr[cfg]
    out = {"config": cfg, "variant": variant}
    for per in PERIODS:
        rr, ee, ss, ii = sl(r, per), sl(ew, per), sl(sx, per), sl(inv[cfg], per)
        d = {"n_days": int(len(rr)), "invested_days": int(ii.sum()), "cum": cum(rr), "ew_cum": cum(ee), "soxx_cum": cum(ss),
             "excess": cum(rr) - cum(ee), "mdd": mdd(rr), "ew_mdd": mdd(ee), "hit_vs_ew": float((rr > ee).mean())}
        for cn, c in COSTS.items():
            rc = rr - 2.0 * c * ii
            d[f"cum_{cn}"] = cum(rc)
            d[f"excess_{cn}"] = cum(rc) - cum(ee)
        out[per] = d
    rb, eb = sl(r, "back"), sl(ew, "back")
    best = (rb - eb).idxmax()
    out["back_best_excess_day"] = str(best.date())
    out["back_best_day_excess"] = float((rb - eb).loc[best])
    out["back_excess_ex_best_day"] = cum(rb.drop(best)) - cum(eb.drop(best))
    x1 = cfg[:-2] + "X1"
    out["x1_counterpart"] = x1
    for per in PERIODS:
        out[f"x1_{per}_excess"] = cum(sl(cr[x1], per)) - cum(sl(cr[ew_col(x1)], per))
        out[f"x1_{per}_cum"] = cum(sl(cr[x1], per))
    if with_random:
        R = stock_timing_returns(sp, variant, p["window"], p["exit"])
        span = cr.loc[EVAL_START:EVAL_END].index
        rnd = random_baseline(R.loc[span], nh[cfg].loc[span])
        out["random"] = {"draws": NDRAW, "seed": SEED, "rule": "매일 설정의 실제 보유 수만큼 같은 시각 살 수 있는 종목에서 무작위 같은 비중"}
        for per in ("front", "back", "q4", "dec"):
            a, b = PERIODS[per]
            dist = (1 + rnd.loc[a:b]).prod().to_numpy() - 1
            out["random"][per] = {"pct": pct_rank(out[per]["cum"], dist), "p10": float(np.percentile(dist, 10)),
                                  "p50": float(np.percentile(dist, 50)), "p90": float(np.percentile(dist, 90))}
    return out


# ----------------------------------------------------------------------------- 이동 선택
def rolling_select(cr, cands, M, strict=False):
    cands = sorted(cands)
    R = cr[cands].to_numpy(float)
    idx = cr.index
    rows = []
    lag = 1 if strict else 0
    for i in range(len(idx)):
        a, b = i - M - lag, i - lag
        if a < 0:
            continue
        win = R[a:b]
        if np.isnan(win).any():
            ok = ~np.isnan(win).any(axis=0)
        else:
            ok = np.ones(len(cands), bool)
        score = np.where(ok, np.prod(1 + np.nan_to_num(win), axis=0) - 1, -np.inf)
        j = int(np.argmax(score))                      # 동점 → 사전순 첫째(cands 정렬)
        cfg = cands[j]
        rows.append({"entry_date": idx[i], "chosen": cfg, "ret": R[i, j], "ew": cr.loc[idx[i], ew_col(cfg)], "score": float(score[j])})
    return pd.DataFrame(rows).set_index("entry_date")


def rolling_summary(df):
    out = {}
    for per in PERIODS:
        s = sl(df, per)
        out[per] = {"n_days": int(len(s)), "cum": cum(s["ret"]), "ew_cum": cum(s["ew"]), "excess": cum(s["ret"]) - cum(s["ew"]),
                    "top_chosen": s["chosen"].value_counts().head(5).to_dict()}
    return out


# ----------------------------------------------------------------------------- main
def main():
    sp = pd.read_parquet(os.path.join(OUT, "stock_paths.parquet"))
    summary = {"definitions": {
        "periods_by_entry_date": PERIODS, "cum": "prod(1+r)-1", "excess": "cum(config) - cum(EW same entry bar & exit)",
        "cost": "r - 2*c*invested per entry day (one-way c; X1·X2 both full round trip daily); EW uncosted",
        "mdd": "max drawdown of the period equity curve starting at 1", "hit_vs_ew": "share of entry days with r > EW r",
        "random": f"default_rng({SEED}) fresh per (variant, config); {NDRAW} draws; per day draw n = config's actual held count among buyable stocks (entry & exit price) at the same timing",
        "last_entry": "2026-12-17 X2 exits at its 15:55 close (no next session yet)"},
        "main_test": MAIN, "secondary": SECONDARY, "variants": {}}
    head_rows = []
    data = {v: load(v) for v in VARIANTS}
    for v in VARIANTS:
        cr, inv, nh = data[v]
        blocks = {}
        for cfg in [MAIN] + SECONDARY:
            b = config_block(cfg, cr, inv, sp, v, nh)
            blocks[cfg] = b
            w = parse(cfg)["window"]
            row = {"config": cfg, "variant": v, "winter_executable": w not in WINTER_BLOCKED,
                   "winter_note": "11/2 이후 판단이 한국 24:00 뒤(참고)" if w in WINTER_BLOCKED else ("한국 24:00 경계" if w in ("O30", "G30") else "가능")}
            for per in PERIODS:
                for k in ("cum", "ew_cum", "soxx_cum", "excess", "mdd", "hit_vs_ew", "cum_c10", "cum_c25", "excess_c10", "excess_c25", "invested_days", "n_days"):
                    row[f"{per}_{k}"] = b[per][k]
                row[f"x1_{per}_excess"] = b[f"x1_{per}_excess"]
            row["back_excess_ex_best_day"] = b["back_excess_ex_best_day"]
            row["back_best_excess_day"] = b["back_best_excess_day"]
            for per in ("back", "q4", "front", "dec"):
                row[f"rand_pct_{per}"] = b["random"][per]["pct"]
                row[f"rand_p90_{per}"] = b["random"][per]["p90"]
            head_rows.append(row)
        summary["variants"][v] = {"headline": blocks}

    # 판정 기준(본 변형·비용 0) ----------------------------------------------
    m = summary["variants"]["main"]["headline"][MAIN]
    crit = {
        "1_back_and_q4_beat_ew": {"back_excess": m["back"]["excess"], "q4_excess": m["q4"]["excess"],
                                  "pass": bool(m["back"]["excess"] > 0 and m["q4"]["excess"] > 0)},
        "2_front_beats_ew": {"front_excess": m["front"]["excess"], "pass": bool(m["front"]["excess"] > 0)},
        "3_back_excess_ex_best_day_positive": {"value": m["back_excess_ex_best_day"], "best_day": m["back_best_excess_day"],
                                               "pass": bool(m["back_excess_ex_best_day"] > 0)},
        "4_back_cum_above_random_p90": {"back_cum": m["back"]["cum"], "random_p90": m["random"]["back"]["p90"],
                                        "random_pct": m["random"]["back"]["pct"],
                                        "pass": bool(m["back"]["cum"] > m["random"]["back"]["p90"])},
        "5_x1_back_excess_positive": {"x1_config": m["x1_counterpart"], "x1_back_excess": m["x1_back_excess"],
                                      "pass": bool(m["x1_back_excess"] > 0)},
    }
    allpass = all(c["pass"] for c in crit.values())
    summary["judgment"] = {"criteria": crit, "all_pass": allpass, "verdict": "관찰 후보" if allpass else "연구 기록"}

    # 무작위 K=1·5 참고(본 시험 시각, F0) -------------------------------------
    cr, inv, nh = data["main"]
    ref = {}
    R = stock_timing_returns(sp, "main", "O15", "X2")
    span = cr.loc[EVAL_START:EVAL_END].index
    for k in KS:
        cfg = f"O15|M1|K{k}|F0|X2"
        rnd = random_baseline(R.loc[span], nh[cfg].loc[span])
        ref[cfg] = {}
        for per in ("front", "back", "q4", "dec"):
            a, b = PERIODS[per]
            dist = (1 + rnd.loc[a:b]).prod().to_numpy() - 1
            c = cum(sl(cr[cfg], per))
            ref[cfg][per] = {"cum": c, "pct": pct_rank(c, dist), "p50": float(np.percentile(dist, 50)), "p90": float(np.percentile(dist, 90))}
    summary["random_K_reference_main_O15_F0_X2"] = ref

    # 594개 전체 --------------------------------------------------------------
    rows = []
    for v in VARIANTS:
        crv = data[v][0]
        for cfg in CONFIGS:
            p = parse(cfg)
            row = {"variant": v, "config": cfg, **p}
            for per in PERIODS:
                c, e = cum(sl(crv[cfg], per)), cum(sl(crv[ew_col(cfg)], per))
                row[f"{per}_cum"], row[f"{per}_ew_cum"], row[f"{per}_excess"] = c, e, c - e
            rows.append(row)
    allc = pd.DataFrame(rows)
    allc.to_csv(os.path.join(OUT, "all_configs.csv"), index=False, encoding="utf-8-sig")
    am = allc[allc["variant"] == "main"].set_index("config")
    fam = am.groupby(["window", "measure", "filter", "exit"])[[f"{p}_excess" for p in PERIODS]].median().reset_index()
    fam.to_csv(os.path.join(OUT, "family_medians.csv"), index=False, encoding="utf-8-sig")
    marg = {}
    for fac in ("window", "measure", "K", "filter", "exit"):
        marg[fac] = {str(k): {p: float(v) for p, v in g[[f"{q}_excess" for q in PERIODS]].median().items()}
                     for k, g in am.groupby(fac)}
    x2 = am[am["exit"] == "X2"]
    sp_rho = spearmanr(x2["front_excess"], x2["back_excess"])
    summary["all_configs_main"] = {
        "n": int(len(am)),
        "share_beat_ew_back": float((am["back_excess"] > 0).mean()),
        "share_beat_ew_back_X2": float((x2["back_excess"] > 0).mean()),
        "share_beat_ew_back_X1": float((am[am["exit"] == "X1"]["back_excess"] > 0).mean()),
        "share_beat_ew_q4_X2": float((x2["q4_excess"] > 0).mean()),
        "share_beat_ew_front_X2": float((x2["front_excess"] > 0).mean()),
        "median_excess": {p: float(am[f"{p}_excess"].median()) for p in PERIODS},
        "median_excess_X2": {p: float(x2[f"{p}_excess"].median()) for p in PERIODS},
        "best_back_X2": x2["back_excess"].idxmax(), "best_back_X2_excess": float(x2["back_excess"].max()),
        "best_front_X2": x2["front_excess"].idxmax(), "best_front_X2_back_excess": float(x2.loc[x2["front_excess"].idxmax(), "back_excess"]),
        "main_test_back_excess_rank_X2": int((x2["back_excess"] > x2.loc[MAIN, "back_excess"]).sum() + 1),
        "spearman_front_vs_back_excess_X2": {"rho": float(sp_rho.statistic), "p": float(sp_rho.pvalue), "n": int(len(x2))},
        "marginal_medians": marg,
    }
    for v in VARIANTS:
        av = allc[(allc["variant"] == v) & (allc["exit"] == "X2")]
        summary["all_configs_main"].setdefault("share_beat_ew_back_X2_by_variant", {})[v] = float((av["back_excess"] > 0).mean())

    # 이동 선택 ---------------------------------------------------------------
    roll = {}
    daily = []
    for v in VARIANTS:
        crv = data[v][0]
        cands = [c for c in CONFIGS if c.endswith("|X2")]
        for M in (10, 20):
            for strict in (False, True):
                df = rolling_select(crv, cands, M, strict)
                key = f"{v}|M{M}" + ("|strict" if strict else "")
                roll[key] = rolling_summary(df)
                if v == "main":
                    daily.append(df.assign(key=key))
    summary["rolling_selection"] = {
        "rule": "진입일 d에 X2 설정 297개 중 진입일 d−M…d−1 누적수익 1위(동점 사전순), 그 설정의 d 수익; EW = 고른 설정 시각의 EW. "
                "strict = d−M−1…d−2(P 창은 d 09:25 판단 때 d−1 보유가 09:30 시가에 아직 안 끝남 → 보조로 1일 더 늦춘 점수)",
        "results": roll}
    pd.concat(daily).to_csv(os.path.join(OUT, "rolling_daily.csv"), encoding="utf-8-sig")

    # 선택 편향 ---------------------------------------------------------------
    from gbrc import overfit
    ov = {}
    mat = cr.loc[EVAL_START:EVAL_END, CONFIGS]
    for name, cols in (("all594", CONFIGS), ("x2_297", [c for c in CONFIGS if c.endswith("|X2")])):
        X = mat[cols].to_numpy(float)
        ch = cols.index(MAIN)
        rec = {"rows": int(X.shape[0]), "cols": int(X.shape[1]), "chosen": MAIN, "generation": 2}
        try:
            rec["report_line"] = overfit.report_line(X, ch, 2)
        except Exception as e:  # noqa: BLE001
            rec["report_line_error"] = repr(e)
        try:
            rec["pbo"] = overfit.cscv_pbo(X, 8)
            eff = overfit.effective_trials(X, 0.8)
            rec["effective_trials"] = eff
            rec["dsr"] = overfit.deflated_sharpe(X[:, ch], overfit._metric(X, "sharpe"), eff)
        except Exception as e:  # noqa: BLE001
            rec["component_error"] = repr(e)
        ov[name] = rec
    summary["overfit"] = ov
    summary["search_note"] = "반도체 상대강도 계열 2세대, 같은 11~12월 창 종목 선택 탐색 33번째(BRIEF 머리줄)."

    head = pd.DataFrame(head_rows)
    head.to_csv(os.path.join(OUT, "headline.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=float)
    return summary


if __name__ == "__main__":
    s = main()
    print(json.dumps(s["judgment"], ensure_ascii=False, indent=1))
    print(json.dumps(s["overfit"], ensure_ascii=False, indent=1, default=str))
