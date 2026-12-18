"""제로베이스 상대강도(zero/BRIEF.md §5) 메커니즘 진단 + 사례.

입력(읽기만): results/engine/stock_paths.parquet, signals_main.parquet, config_returns_main.parquet, picks_main.parquet.
출력: results/diag/diag.json(+ findings 문장 목록), results/diag/main_daily.csv(본 시험 일별), results/diag/path_daily.csv(경로 일별).
가격은 모두 엔진이 만든 값(그날 봉·C₋₁만 쓰는 신호, 진입 = 창 다음 봉 VWAP)을 그대로 쓴다. 비용 0%.
BRIEF §5에 없는 항목은 post_hoc=True로 표시한다.
실행: py data/derived/analysis/semi_rs_20261218/zero/code/diag/diag.py  (주식 폴더에서)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
Z = os.path.dirname(os.path.dirname(HERE))
F = os.path.dirname(Z)
ENG = os.path.join(Z, "results", "engine")
OUT = os.path.join(Z, "results", "diag")
sys.path.insert(0, os.path.join(F, "code"))
from universe import universe  # noqa: E402

PERIODS = {"front": ("2026-07-01", "2026-10-30"), "back": ("2026-11-02", "2026-12-17"),
           "q4": ("2026-10-01", "2026-12-17")}
MAIN = "O15|M1|K3|F0|X2"
K = 3
BETA_WIN, BETA_MIN = 20, 15
CASE_DAYS = ["2026-12-16", "2026-12-17"]
CASE_TICKERS = ["ALAB", "CRDO", "GLW", "NVDA"]     # NVDA는 BRIEF 밖(과제 추가) → post-hoc
WEEKDAY = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# ----------------------------------------------------------------------------- helpers
def tstat(x):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    n = len(x)
    if n < 2:
        return {"n": n, "mean": float(x.mean()) if n else None, "t": None, "sum": float(x.sum()) if n else None}
    sd = x.std(ddof=1)
    return {"n": n, "mean": float(x.mean()), "t": float(x.mean() / (sd / np.sqrt(n))) if sd > 0 else None,
            "sum": float(x.sum()), "hit_pos": float((x > 0).mean())}


def per(s, p):
    a, b = PERIODS[p]
    return s.loc[a:b]


def cum(r):
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    return float(np.prod(1 + r) - 1) if len(r) else 0.0


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def pct(x, nd=2):
    return "NA" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


# ----------------------------------------------------------------------------- load
def load():
    sp = pd.read_parquet(os.path.join(ENG, "stock_paths.parquet"))
    sg = pd.read_parquet(os.path.join(ENG, "signals_main.parquet"))
    cr = pd.read_parquet(os.path.join(ENG, "config_returns_main.parquet"))
    pk = pd.read_parquet(os.path.join(ENG, "picks_main.parquet"))
    W = {c: sp[c].unstack("ticker") for c in sp.columns if c not in ("in_universe", "in_core40", "last_entry_flag")}
    S = {c: sg[c].unstack("ticker") for c in sg.columns}
    return W, S, cr, pk


def ranking(sig_row, m1_row):
    """엔진 규칙: 신호 내림차순 → M1 내림차순 → 티커 오름차순. 신호·M1이 모두 있는 종목만."""
    ok = np.isfinite(sig_row.values) & np.isfinite(m1_row.values)
    df = pd.DataFrame({"s": sig_row.values[ok], "m1": m1_row.values[ok], "t": sig_row.index[ok]})
    df = df.sort_values(["s", "m1", "t"], ascending=[False, False, True])
    return list(df["t"])


# ----------------------------------------------------------------------------- 1. paths
def path_study(W, S, U, sigcol, entry_col, segs_extra, label):
    """sigcol 순위 상위 3·중간(4..N−3)·하위 3의 구간별 EW 대비 초과수익 일별 계열과 구간 집계."""
    w = sigcol.split("|")[0]
    sig, m1 = S[sigcol][U], S[f"{w}|M1"][U]
    E = W[entry_col][U]
    segs = {
        "entry_to_1030": W["px_1030"][U] / E - 1,
        "entry_to_close": W["close"][U] / E - 1,
        "overnight_close_to_next_open": W["next_open"][U] / W["close"][U] - 1,
        "entry_to_next_open": W["next_open"][U] / E - 1,
    }
    segs.update(segs_extra)
    rows = []
    for d in sig.index:
        order = ranking(sig.loc[d], m1.loc[d])
        if len(order) < 2 * K + 1:
            continue
        grp = {"top3": order[:K], "mid": order[K:-K], "bot3": order[-K:]}
        for sname, R in segs.items():
            r = R.loc[d]
            ew = np.nanmean(r.values) if np.isfinite(r.values).any() else np.nan
            for g, tick in grp.items():
                v = r[tick].values
                gm = np.nanmean(v) if np.isfinite(v).any() else np.nan
                rows.append({"study": label, "date": d, "segment": sname, "group": g, "n_rank": len(order),
                             "group_ret": gm, "ew_ret": ew, "excess": gm - ew})
    daily = pd.DataFrame(rows)
    agg = {}
    for sname in segs:
        agg[sname] = {}
        for g in ("top3", "mid", "bot3"):
            s = daily[(daily.segment == sname) & (daily.group == g)].set_index("date")
            agg[sname][g] = {p: {"excess": tstat(per(s["excess"], p).values), "raw_mean": tstat(per(s["group_ret"], p).values)["mean"],
                                 "ew_mean": tstat(per(s["ew_ret"], p).values)["mean"]} for p in PERIODS}
        # 상위−하위 스프레드(post-hoc 요약)
        t3 = daily[(daily.segment == sname) & (daily.group == "top3")].set_index("date")["group_ret"]
        b3 = daily[(daily.segment == sname) & (daily.group == "bot3")].set_index("date")["group_ret"]
        agg[sname]["top_minus_bot"] = {p: tstat(per(t3 - b3, p).values) for p in PERIODS}
    return daily, agg


# ----------------------------------------------------------------------------- 2. beta
def betas(W, U):
    """직전 20세션 일별 종가 수익(세션 t−20..t−1, 그날 판단 전에 앎)으로 잰 베타. 대상: SOXX, EW(유니버스 같은 비중)."""
    close, cprev = W["close"], W["C_prev"]
    r = close / cprev - 1
    ru = r[U]
    mk = {"SOXX": r["SOXX"], "EW": ru.mean(axis=1, skipna=True)}
    out = {}
    for name, m in mk.items():
        B = pd.DataFrame(np.nan, index=r.index, columns=U)
        for t in range(len(r.index)):
            if t < BETA_WIN:
                continue
            win = slice(t - BETA_WIN, t)
            mm = m.iloc[win].values
            for tk in U:
                x = ru[tk].iloc[win].values
                ok = np.isfinite(x) & np.isfinite(mm)
                if ok.sum() < BETA_MIN:
                    continue
                mv = mm[ok]
                var = np.var(mv, ddof=1)
                if var <= 0:
                    continue
                B.iloc[t, U.index(tk)] = np.cov(x[ok], mv, ddof=1)[0, 1] / var
        out[name] = B
    return out


def beta_study(W, S, cr, pk, U, B):
    soxx15 = S["soxx_O15"].iloc[:, 0]
    m1 = S["O15|M1"][U]
    held = pk[MAIN].fillna("")
    rows = []
    for d in m1.index:
        hs = [t for t in held.loc[d].split(",") if t]
        row = {"date": d, "soxx15": soxx15.loc[d], "n_held": len(hs)}
        for bn, Bm in B.items():
            b = Bm.loc[d]
            row[f"beta_{bn}_top3"] = np.nanmean(b[hs].values) if hs and np.isfinite(b[hs].values).any() else np.nan
            row[f"beta_{bn}_univ"] = np.nanmean(b.values) if np.isfinite(b.values).any() else np.nan
            ok = np.isfinite(b.values) & np.isfinite(m1.loc[d].values)
            if ok.sum() >= 10:
                rk1 = pd.Series(m1.loc[d].values[ok]).rank().values
                rk2 = pd.Series(b.values[ok]).rank().values
                row[f"spearman_M1_beta_{bn}"] = float(np.corrcoef(rk1, rk2)[0, 1])
            else:
                row[f"spearman_M1_beta_{bn}"] = np.nan
        rows.append(row)
    bd = pd.DataFrame(rows).set_index("date")
    r_main, ew = cr[MAIN], cr["EW|O15|X2"]
    bd["main_ret"], bd["ew_ret"], bd["excess"] = r_main, ew, r_main - ew
    bd["ew_x1"] = cr["EW|O15|X1"]
    bd["main_x1"] = cr["O15|M1|K3|F0|X1"]
    # post-hoc: 베타 노출만으로 설명되는 초과 ≈ (β̄_top3 − β̄_univ)(EW 기준) × 보유 기간 EW 수익
    bd["beta_implied_excess"] = (bd["beta_EW_top3"] - bd["beta_EW_univ"]) * bd["ew_ret"]
    bd["residual_excess"] = bd["excess"] - bd["beta_implied_excess"]

    res = {"beta_definition": f"세션 t 진입분의 베타 = 세션 t−{BETA_WIN}..t−1 종가→종가 수익(15:55 봉 종가, 11/27은 12:55)의 OLS 기울기, "
                               f"유효 {BETA_MIN}개 이상. 대상 SOXX와 유니버스 같은 비중 EW. 설명용(신호에 안 씀).",
           "post_hoc": False}
    for p in PERIODS:
        s = per(bd, p)
        e = {}
        for bn in B:
            e[f"beta_{bn}_top3_mean"] = tstat(s[f"beta_{bn}_top3"].values)["mean"]
            e[f"beta_{bn}_univ_mean"] = tstat(s[f"beta_{bn}_univ"].values)["mean"]
            e[f"beta_{bn}_top3_minus_univ"] = tstat((s[f"beta_{bn}_top3"] - s[f"beta_{bn}_univ"]).values)
            for lab, msk in (("soxx15_up", s.soxx15 > 0), ("soxx15_down", s.soxx15 <= 0)):
                e[f"beta_{bn}_top3_minus_univ_{lab}"] = tstat((s[f"beta_{bn}_top3"] - s[f"beta_{bn}_univ"])[msk].values)
                e[f"spearman_M1_beta_{bn}_{lab}"] = tstat(s[f"spearman_M1_beta_{bn}"][msk].values)
            e[f"spearman_M1_beta_{bn}_all"] = tstat(s[f"spearman_M1_beta_{bn}"].values)
        # 본 시험 일별 초과 분리
        splits = {}
        for lab, msk in (("ew_hold_up", s.ew_ret > 0), ("ew_hold_down", s.ew_ret <= 0),
                         ("soxx15_up", s.soxx15 > 0), ("soxx15_down", s.soxx15 <= 0),
                         ("soxx15_up&ew_up", (s.soxx15 > 0) & (s.ew_ret > 0)), ("soxx15_up&ew_down", (s.soxx15 > 0) & (s.ew_ret <= 0)),
                         ("soxx15_down&ew_up", (s.soxx15 <= 0) & (s.ew_ret > 0)), ("soxx15_down&ew_down", (s.soxx15 <= 0) & (s.ew_ret <= 0))):
            splits[lab] = tstat(s.excess[msk].values)
        e["main_daily_excess_all"] = tstat(s.excess.values)
        e["main_daily_excess_splits"] = splits
        e["beta_implied_vs_actual_post_hoc"] = {"actual_excess_sum": float(s.excess.sum()),
                                                 "beta_implied_sum": float(s.beta_implied_excess.sum(skipna=True)),
                                                 "residual_sum": float(s.residual_excess.sum(skipna=True)),
                                                 "residual": tstat(s.residual_excess.values),
                                                 "n_days_with_beta": int(s.beta_implied_excess.notna().sum())}
        res[p] = e
    res["post_hoc_items"] = ["EW 대상 베타", "SOXX 15분 방향 조건부 상관", "SOXX 15분 상승·하락 분리와 2×2 교차",
                             "beta_implied_vs_actual(β 차이 × 보유 기간 EW 수익, 근사)"]
    return bd, res


# ----------------------------------------------------------------------------- 3. case
def case_study(W, S, cr, pk, U):
    out = {"post_hoc_note": "ALAB·CRDO·GLW는 BRIEF §5, NVDA와 G15·P 순위·당일 종가→종가 수익은 과제 추가(post-hoc)."}
    for ds in CASE_DAYS:
        d = pd.Timestamp(ds)
        day = {}
        for sigcol in ("O15|M1", "G15|M1", "P|M1"):
            w = sigcol.split("|")[0]
            order = ranking(S[sigcol][U].loc[d], S[f"{w}|M1"][U].loc[d])
            day[f"N_{w}"] = len(order)
            day[f"top5_{w}"] = [{"ticker": t, "rank": i + 1, "M1": float(S[sigcol].loc[d, t]), "window_ret": float(S[f"ret_{w}"].loc[d, t])}
                                for i, t in enumerate(order[:5])]
            day[f"_order_{w}"] = order
        day["soxx_O15"] = float(S["soxx_O15"].loc[d].iloc[0])
        day["soxx_G15"] = float(S["soxx_G15"].loc[d].iloc[0])
        day["soxx_P"] = float(S["soxx_P"].loc[d].iloc[0]) if np.isfinite(S["soxx_P"].loc[d].iloc[0]) else None
        last = d == W["close"].index[-1]
        st = {}
        for t in CASE_TICKERS:
            e = W["entry_vwap_15"].loc[d, t]
            c = W["close"].loc[d, t]
            no = W["next_open"].loc[d, t]
            st[t] = {"rank_O15": day["_order_O15"].index(t) + 1 if t in day["_order_O15"] else None,
                     "rank_G15": day["_order_G15"].index(t) + 1 if t in day["_order_G15"] else None,
                     "rank_P": day["_order_P"].index(t) + 1 if t in day["_order_P"] else None,
                     "O15_M1": float(S["O15|M1"].loc[d, t]), "O15_window_ret": float(S["ret_O15"].loc[d, t]),
                     "G15_window_ret": float(S["ret_G15"].loc[d, t]), "P_gap_ret": float(S["ret_P"].loc[d, t]) if np.isfinite(S["ret_P"].loc[d, t]) else None,
                     "entry_vwap_0945": float(e), "close_1555": float(c),
                     "entry_to_close": float(c / e - 1),
                     "entry_to_next_open": None if last else float(no / e - 1),
                     "prev_close_to_close_day_ret": float(c / W["C_prev"].loc[d, t] - 1)}
        for w in ("O15", "G15", "P"):
            day.pop(f"_order_{w}")
        day["case_tickers"] = st
        hs = [t for t in (pk.loc[d, MAIN] or "").split(",") if t]
        exit_px = W["exit_x2"].loc[d]
        day["main_picks"] = [{"ticker": t, "rank_O15": i + 1, "O15_M1": float(S["O15|M1"].loc[d, t]),
                              "O15_window_ret": float(S["ret_O15"].loc[d, t]),
                              "entry_to_close": float(W["close"].loc[d, t] / W["entry_vwap_15"].loc[d, t] - 1),
                              "entry_to_x2_exit": float(exit_px[t] / W["entry_vwap_15"].loc[d, t] - 1)} for i, t in enumerate(hs)]
        day["main_ret_x2"] = float(cr.loc[d, MAIN])
        day["ew_x2"] = float(cr.loc[d, "EW|O15|X2"])
        day["excess_x2"] = day["main_ret_x2"] - day["ew_x2"]
        day["main_ret_x1"] = float(cr.loc[d, "O15|M1|K3|F0|X1"])
        day["ew_x1"] = float(cr.loc[d, "EW|O15|X1"])
        day["x2_note"] = "12/17 진입분 X2는 다음 세션 자료가 없어 12/17 15:55 종가로 판다(엔진 flag)." if last else "X2 = 12/17 09:30 시가"
        out[ds] = day
    return out


# ----------------------------------------------------------------------------- 4. daily listing
def daily_listing(W, S, cr, pk, U):
    r, ew = cr[MAIN], cr["EW|O15|X2"]
    rows = []
    for d in cr.index:
        if not np.isfinite(r.loc[d]):
            continue
        hs = [t for t in (pk.loc[d, MAIN] or "").split(",") if t]
        e = W["entry_vwap_15"].loc[d]
        x = W["exit_x2"].loc[d]
        pr = {t: float(x[t] / e[t] - 1) for t in hs}
        rows.append({"date": d.date().isoformat(), "weekday": WEEKDAY[d.weekday()], "picks": ",".join(hs),
                     "pick_rets": ";".join(f"{t}:{v * 100:+.2f}" for t, v in pr.items()),
                     "main_ret": float(r.loc[d]), "ew_ret": float(ew.loc[d]), "excess": float(r.loc[d] - ew.loc[d]),
                     "soxx_O15": float(S["soxx_O15"].loc[d].iloc[0]), "main_x1": float(cr.loc[d, "O15|M1|K3|F0|X1"]),
                     "ew_x1": float(cr.loc[d, "EW|O15|X1"]),
                     "_contrib": {t: (v - float(ew.loc[d])) / len(hs) for t, v in pr.items()}})
    df = pd.DataFrame(rows)
    df["date_ts"] = pd.to_datetime(df["date"])
    df = df.set_index("date_ts")
    out = {}
    for p in ("front", "back", "q4"):
        s = per(df, p).copy()
        s["cum_main"] = (1 + s.main_ret).cumprod() - 1
        s["cum_ew"] = (1 + s.ew_ret).cumprod() - 1
        s["cum_excess"] = s.cum_main - s.cum_ew
        o = {"n": len(s), "cum_main": cum(s.main_ret), "cum_ew": cum(s.ew_ret), "excess": cum(s.main_ret) - cum(s.ew_ret),
             "daily_excess": tstat(s.excess.values)}
        srt = s.sort_values("excess", ascending=False)
        for k in (1, 3, 5):
            drop = srt.index[:k]
            o[f"excess_ex_top{k}_days"] = cum(s.main_ret.drop(drop)) - cum(s.ew_ret.drop(drop))
            dropw = srt.index[-k:]
            o[f"excess_ex_worst{k}_days"] = cum(s.main_ret.drop(dropw)) - cum(s.ew_ret.drop(dropw))
        o["top5_days"] = [{"date": i.date().isoformat(), "picks": s.loc[i, "picks"], "excess": float(s.loc[i, "excess"])} for i in srt.index[:5]]
        o["worst5_days"] = [{"date": i.date().isoformat(), "picks": s.loc[i, "picks"], "excess": float(s.loc[i, "excess"])} for i in srt.index[-5:][::-1]]
        o["weekday"] = {wd: tstat(s.excess[s.weekday == wd].values) for wd in WEEKDAY[:5]}
        # 첫 주·첫 5일·나머지
        o["first5_days_excess_sum"] = float(s.excess.iloc[:5].sum())
        o["after_first5_excess"] = cum(s.main_ret.iloc[5:]) - cum(s.ew_ret.iloc[5:])
        half = len(s) // 2
        o["first_half_excess"] = cum(s.main_ret.iloc[:half]) - cum(s.ew_ret.iloc[:half])
        o["second_half_excess"] = cum(s.main_ret.iloc[half:]) - cum(s.ew_ret.iloc[half:])
        o["half_split_date"] = s.index[half].date().isoformat()
        # 종목 기여(일별 초과 = Σ (r_i − EW)/n 을 종목별로 합침, 단순 합)
        contrib = {}
        cnt = {}
        for c in s["_contrib"]:
            for t, v in c.items():
                contrib[t] = contrib.get(t, 0.0) + v
                cnt[t] = cnt.get(t, 0) + 1
        tick = sorted(contrib, key=lambda t: -contrib[t])
        o["ticker_contrib_sum_top"] = [{"ticker": t, "n_picked": cnt[t], "excess_contrib_sum": contrib[t]} for t in tick[:8]]
        o["ticker_contrib_sum_bottom"] = [{"ticker": t, "n_picked": cnt[t], "excess_contrib_sum": contrib[t]} for t in tick[-5:][::-1]]
        o["n_distinct_tickers"] = len(tick)
        out[p] = o
        if p == "back":
            out["back_listing"] = [{"date": i.date().isoformat(), "weekday": s.loc[i, "weekday"], "picks": s.loc[i, "picks"],
                                    "pick_rets_pct": s.loc[i, "pick_rets"], "main_ret": float(s.loc[i, "main_ret"]),
                                    "ew_ret": float(s.loc[i, "ew_ret"]), "excess": float(s.loc[i, "excess"]),
                                    "cum_excess": float(s.loc[i, "cum_excess"]), "soxx_O15": float(s.loc[i, "soxx_O15"])}
                                   for i in s.index]
    df = df.drop(columns=["_contrib"])
    return df, out


# ----------------------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    U = sorted(universe())
    W, S, cr, pk = load()
    checks = {}

    # 1. 경로
    p_extra = {"open_to_close": W["close"][U] / W["O"][U] - 1}       # BRIEF §5 '갭 되돌림(P 상위의 시가→종가)'
    d15, a15 = path_study(W, S, U, "O15|M1", "entry_vwap_15", {}, "O15")
    dg, ag = path_study(W, S, U, "G15|M1", "entry_vwap_15", {}, "G15")
    dp, ap = path_study(W, S, U, "P|M1", "entry_vwap_P", p_extra, "P")
    paths = pd.concat([d15, dg, dp])
    paths.to_csv(os.path.join(OUT, "path_daily.csv"), index=False, encoding="utf-8-sig")

    # 정합 확인: O15 상위 3 진입→다음 시가 평균 = 본 시험 X2 수익(마지막 진입일 제외), EW도 같음
    t3 = d15[(d15.segment == "entry_to_next_open") & (d15.group == "top3")].set_index("date")
    m = cr[MAIN].reindex(t3.index)
    ok = t3.group_ret.notna()
    checks["top3_entry_to_next_open_equals_main_X2"] = float(np.nanmax(np.abs(t3.group_ret[ok] - m[ok])))
    checks["ew_entry_to_next_open_equals_EW_O15_X2"] = float(np.nanmax(np.abs(t3.ew_ret[ok] - cr["EW|O15|X2"].reindex(t3.index)[ok])))
    t3c = d15[(d15.segment == "entry_to_close") & (d15.group == "top3")].set_index("date")
    checks["top3_entry_to_close_equals_main_X1"] = float(np.nanmax(np.abs(t3c.group_ret - cr["O15|M1|K3|F0|X1"].reindex(t3c.index))))
    checks["note"] = "0에 가까우면 진단이 엔진과 같은 순위·가격을 쓴다. 마지막 진입일 12/17은 다음 시가가 없어 밤사이·다음 시가 구간에서 빠진다(그래서 back n=32)."

    # 2. 베타
    B = betas(W, U)
    bd, bres = beta_study(W, S, cr, pk, U, B)

    # 3. 사례
    case = case_study(W, S, cr, pk, U)

    # 4. 일별
    dl, dres = daily_listing(W, S, cr, pk, U)
    out_daily = dl.join(bd[["beta_SOXX_top3", "beta_SOXX_univ", "beta_EW_top3", "beta_EW_univ", "spearman_M1_beta_SOXX",
                            "beta_implied_excess", "residual_excess"]], how="left")
    out_daily.to_csv(os.path.join(OUT, "main_daily.csv"), index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------ findings
    f = []
    A = a15
    for p in ("back", "front"):
        g = A
        f.append(f"[1·{p}] O15 상위 3의 EW 대비 평균 초과(하루): 09:45 VWAP→10:30 {pct(g['entry_to_1030']['top3'][p]['excess']['mean'])}"
                 f"(t {g['entry_to_1030']['top3'][p]['excess']['t']:.2f}), →종가 {pct(g['entry_to_close']['top3'][p]['excess']['mean'])}"
                 f"(t {g['entry_to_close']['top3'][p]['excess']['t']:.2f}), 종가→다음 시가 {pct(g['overnight_close_to_next_open']['top3'][p]['excess']['mean'])}"
                 f"(t {g['overnight_close_to_next_open']['top3'][p]['excess']['t']:.2f}), 진입→다음 시가 {pct(g['entry_to_next_open']['top3'][p]['excess']['mean'])}"
                 f"(t {g['entry_to_next_open']['top3'][p]['excess']['t']:.2f}, n {g['entry_to_next_open']['top3'][p]['excess']['n']}).")
        f.append(f"[1·{p}] O15 하위 3: →종가 {pct(g['entry_to_close']['bot3'][p]['excess']['mean'])}(t {g['entry_to_close']['bot3'][p]['excess']['t']:.2f}), "
                 f"진입→다음 시가 {pct(g['entry_to_next_open']['bot3'][p]['excess']['mean'])}(t {g['entry_to_next_open']['bot3'][p]['excess']['t']:.2f}); "
                 f"상위−하위 진입→다음 시가 {pct(g['entry_to_next_open']['top_minus_bot'][p]['mean'])}(t {g['entry_to_next_open']['top_minus_bot'][p]['t']:.2f}).")
    eo = A["entry_to_next_open"]
    f.append(f"[1·back·post-hoc] 중간 그룹(4..N−3위) 진입→다음 시가 {pct(eo['mid']['back']['excess']['mean'])}(t {eo['mid']['back']['excess']['t']:.2f}). "
             f"상위 3({pct(eo['top3']['back']['excess']['mean'])})과 하위 3({pct(eo['bot3']['back']['excess']['mean'])})이 모두 EW 위라 "
             f"11~12월 초과는 '방향성 상대강도'보다 '개장 15분에 크게 움직인 양 끝 종목' 효과에 가깝다(상위−하위 t {eo['top_minus_bot']['back']['t']:.2f}). "
             f"7~10월은 양 끝 모두 EW 아래(상위 {pct(eo['top3']['front']['excess']['mean'])}, 하위 {pct(eo['bot3']['front']['excess']['mean'])}).")
    f.append(f"[1·back] 상위 3 초과의 대부분은 진입 직후 45분(09:45→10:30 {pct(A['entry_to_1030']['top3']['back']['excess']['mean'])})에 나오고 "
             f"밤사이는 {pct(A['overnight_close_to_next_open']['top3']['back']['excess']['mean'])}로 거의 0이다.")
    e1 = ap["entry_to_1030"]
    f.append(f"[1·P·post-hoc] 갭 상위 3의 09:30 VWAP→10:30: 7~10월 {pct(e1['top3']['front']['excess']['mean'])}(t {e1['top3']['front']['excess']['t']:.2f}), "
             f"하위 3 {pct(e1['bot3']['front']['excess']['mean'])}(t {e1['bot3']['front']['excess']['t']:.2f}) → 7~10월은 개장 초 갭 되돌림; "
             f"11~12월 상위 3 {pct(e1['top3']['back']['excess']['mean'])}(t {e1['top3']['back']['excess']['t']:.2f}) → 갭 지속으로 장세가 뒤집혔다.")
    for p in ("back", "front"):
        f.append(f"[1·P·{p}] 프리장 갭 상위 3: 시가→종가 {pct(ap['open_to_close']['top3'][p]['excess']['mean'])}(t {ap['open_to_close']['top3'][p]['excess']['t']:.2f}), "
                 f"09:30 VWAP→종가 {pct(ap['entry_to_close']['top3'][p]['excess']['mean'])}(t {ap['entry_to_close']['top3'][p]['excess']['t']:.2f}), "
                 f"→다음 시가 {pct(ap['entry_to_next_open']['top3'][p]['excess']['mean'])}(t {ap['entry_to_next_open']['top3'][p]['excess']['t']:.2f}); "
                 f"하위 3 09:30 VWAP→종가 {pct(ap['entry_to_close']['bot3'][p]['excess']['mean'])}(t {ap['entry_to_close']['bot3'][p]['excess']['t']:.2f}).")
        f.append(f"[1·G15·{p}] G15 상위 3: →종가 {pct(ag['entry_to_close']['top3'][p]['excess']['mean'])}(t {ag['entry_to_close']['top3'][p]['excess']['t']:.2f}), "
                 f"→다음 시가 {pct(ag['entry_to_next_open']['top3'][p]['excess']['mean'])}(t {ag['entry_to_next_open']['top3'][p]['excess']['t']:.2f}); "
                 f"하위 3 →다음 시가 {pct(ag['entry_to_next_open']['bot3'][p]['excess']['mean'])}(t {ag['entry_to_next_open']['bot3'][p]['excess']['t']:.2f}).")
    for p in ("back", "front"):
        e = bres[p]
        f.append(f"[2·{p}] 상위 3의 SOXX 베타 {e['beta_SOXX_top3_mean']:.2f} vs 유니버스 {e['beta_SOXX_univ_mean']:.2f}; "
                 f"SOXX 15분 상승일 차이 {e['beta_SOXX_top3_minus_univ_soxx15_up']['mean']:+.2f}(n {e['beta_SOXX_top3_minus_univ_soxx15_up']['n']}), "
                 f"하락일 {e['beta_SOXX_top3_minus_univ_soxx15_down']['mean']:+.2f}(n {e['beta_SOXX_top3_minus_univ_soxx15_down']['n']}). "
                 f"O15 M1과 베타의 순위상관: 상승일 {e['spearman_M1_beta_SOXX_soxx15_up']['mean']:+.2f}(t {e['spearman_M1_beta_SOXX_soxx15_up']['t']:.1f}), "
                 f"하락일 {e['spearman_M1_beta_SOXX_soxx15_down']['mean']:+.2f}(t {e['spearman_M1_beta_SOXX_soxx15_down']['t']:.1f}).")
        sp_ = e["main_daily_excess_splits"]
        f.append(f"[2·{p}] 본 시험 일별 초과: 보유 기간 EW 상승일 {pct(sp_['ew_hold_up']['mean'])}(n {sp_['ew_hold_up']['n']}, t {sp_['ew_hold_up']['t']:.2f}), "
                 f"하락일 {pct(sp_['ew_hold_down']['mean'])}(n {sp_['ew_hold_down']['n']}, t {sp_['ew_hold_down']['t']:.2f}); "
                 f"SOXX 15분 상승일 {pct(sp_['soxx15_up']['mean'])}(n {sp_['soxx15_up']['n']}), 하락일 {pct(sp_['soxx15_down']['mean'])}(n {sp_['soxx15_down']['n']}).")
        uu = sp_["soxx15_up&ew_up"]
        f.append(f"[2·{p}·post-hoc] SOXX 15분 상승 & 보유 EW 상승일 {uu['n']}일: 일평균 초과 {pct(uu['mean'])}(t {uu['t']:.2f}), 합 {pct(uu['sum'], 1)} "
                 f"(전체 합 {pct(e['main_daily_excess_all']['sum'], 1)}); 나머지 세 칸 합 "
                 f"{pct(sum(sp_[k]['sum'] for k in ('soxx15_up&ew_down', 'soxx15_down&ew_up', 'soxx15_down&ew_down')), 1)}.")
        bi = e["beta_implied_vs_actual_post_hoc"]
        f.append(f"[2·{p}·post-hoc] 일별 초과 합 {pct(bi['actual_excess_sum'], 1)} 중 베타 노출 근사(β_EW 차이 × 보유 EW 수익) {pct(bi['beta_implied_sum'], 1)}, "
                 f"나머지 {pct(bi['residual_sum'], 1)}(나머지 일평균 t {bi['residual']['t']:.2f}).")
    for ds in CASE_DAYS:
        c = case[ds]
        parts = []
        for t, v in c["case_tickers"].items():
            s_ = f"{t} {v['rank_O15']}/{c['N_O15']}위(15분 {pct(v['O15_window_ret'], 1)}, 진입→종가 {pct(v['entry_to_close'], 1)}"
            if v["entry_to_next_open"] is not None:
                s_ += f", →다음 시가 {pct(v['entry_to_next_open'], 1)}"
            s_ += f", 하루 {pct(v['prev_close_to_close_day_ret'], 1)})"
            parts.append(s_)
        picks = ", ".join(f"{q['ticker']} {pct(q['entry_to_x2_exit'], 1)}" for q in c["main_picks"])
        f.append(f"[3·{ds}] SOXX 15분 {pct(c['soxx_O15'], 2)}. " + "; ".join(parts) +
                 f". 본 시험 보유 {picks} → {pct(c['main_ret_x2'], 2)}, EW {pct(c['ew_x2'], 2)}, 초과 {pct(c['excess_x2'], 2)}.")
    b = dres["back"]
    f.append(f"[4·back] 본 시험 일별 초과 평균 {pct(b['daily_excess']['mean'])}(t {b['daily_excess']['t']:.2f}, 이긴 날 {b['daily_excess']['hit_pos'] * 100:.0f}%, n {b['daily_excess']['n']}). "
             f"누적 초과 {pct(b['excess'], 1)}; 상위 1·3·5일 빼면 {pct(b['excess_ex_top1_days'], 1)}·{pct(b['excess_ex_top3_days'], 1)}·{pct(b['excess_ex_top5_days'], 1)}.")
    f.append(f"[4·back] 앞 절반(~{b['half_split_date']} 전) {pct(b['first_half_excess'], 1)}, 뒤 절반 {pct(b['second_half_excess'], 1)}; 첫 5일 일별 초과 합 {pct(b['first5_days_excess_sum'], 1)}, "
             f"그 뒤 누적 초과 {pct(b['after_first5_excess'], 1)}.")
    wd = b["weekday"]
    f.append("[4·back·post-hoc] 요일별 평균 초과: " + ", ".join(f"{k} {pct(v['mean'])}(n {v['n']})" for k, v in wd.items()) + ".")
    tc = b["ticker_contrib_sum_top"][:5]
    f.append("[4·back·post-hoc] 초과 기여 상위 종목(일별 초과를 종목별로 나눠 단순 합): " +
             ", ".join(f"{q['ticker']} {pct(q['excess_contrib_sum'], 1)}({q['n_picked']}회)" for q in tc) +
             f"; 하위: " + ", ".join(f"{q['ticker']} {pct(q['excess_contrib_sum'], 1)}({q['n_picked']}회)" for q in b["ticker_contrib_sum_bottom"][:3]) + ".")
    fr = dres["front"]
    f.append(f"[4·front] 7~10월 일별 초과 평균 {pct(fr['daily_excess']['mean'])}(t {fr['daily_excess']['t']:.2f}, n {fr['daily_excess']['n']}); "
             f"최악 5일 빼도 누적 초과 {pct(fr['excess_ex_worst5_days'], 1)}.")

    res = {
        "brief": "zero/BRIEF.md §5", "main_test": MAIN, "cost": "0%",
        "periods_by_entry_date": PERIODS,
        "conventions": {
            "excess": "그룹 같은 비중 평균 수익 − 같은 구간 가격이 있는 유니버스 51종목 같은 비중 평균(EW), 하루 단위 산술 평균과 t = 평균/(표본 sd/√n)",
            "groups": "그날 신호 순위(엔진 규칙: 신호↓, M1↓, 티커↑) 상위 3 / 중간(4..N−3, post-hoc 정의) / 하위 3. 그룹 안 구간 가격이 없는 종목은 빼고 평균",
            "segments_O15_G15": "진입 = 09:45 시작 봉 VWAP(엔진 진입가, 없으면 +5·+10분). 10:30 = 10:25 시작 봉 종가(세션 안 채움). 종가 = 15:55 봉 종가(11/27 12:55). 다음 시가 = 다음 세션 09:30 봉 시가(없으면 09:30~09:55 첫 봉).",
            "segments_P": "진입 = 09:30 시작 봉 VWAP. open_to_close = 09:30 봉 시가→종가(BRIEF '시가→종가').",
            "last_entry": "12/17 진입분은 다음 시가가 없어 밤사이·진입→다음 시가 구간에서 빠진다(본 시험 수익표는 12/17 종가로 판다).",
        },
        "consistency_checks_max_abs_diff": checks,
        "1_paths": {"post_hoc": {"brief_items": "O15 상위·하위 09:45→10:30·→종가·→다음 시가, P 상위 시가→종가",
                                 "post_hoc_items": "중간 그룹, 진입→다음 시가 묶음, G15 전체, P 하위·P 다른 구간, 상위−하위 스프레드"},
                    "O15": a15, "G15": ag, "P": ap},
        "2_beta": bres,
        "3_case": case,
        "4_daily": {"post_hoc_items": "요일별, 상·하위 k일 제외, 앞·뒤 절반, 종목 기여", **dres},
        "findings": f,
    }
    with open(os.path.join(OUT, "diag.json"), "w", encoding="utf-8") as fh:
        json.dump(clean(res), fh, ensure_ascii=False, indent=1)
    for s in f:
        print(s)
    print("checks", checks)


if __name__ == "__main__":
    main()
