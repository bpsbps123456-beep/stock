"""지표 E '경고·대피·재매수'(soxl_escape_20261120/lines/soxl_lines.pine 기본값) 11월 이후 점검 (2026-12-09).

정의(BRIEF.md 2절 E, Pine 기본값 그대로 — 결과를 본 뒤 바꾸지 않는다)
- 대피·재매수: 종목 정규장 일봉(data.daily, 2024-06부터 상태를 이어 옴) 종가로 EMA10·EMA20(ta.ema = ewm adjust=False).
  대피선 W = min, 재매수선 R = max, 띠 0%, '종가 확인'. 보유 중 종가 < W → 다음 정규장 시가 대피. 대피 중 종가 > R → 다음 정규장 시가 재매수.
  한 봉에 한 번만 바뀐다. 첫 상태 = 보유(Pine var inPos = true).
- 손익: 보유 중 시가 → 다음 시가 로그수익(밤사이 갭 포함). 맨 끝 날(12/08)은 12/08 19:59 ET 1분봉 종가에서 끝낸다(BRIEF 1절).
  낙폭은 시가·종가 두 점으로 잰다(시가→종가, 종가→다음 시가).
- 시점 값 TV = Σ(보유 − f)·로그수익, f = 창 안 평균 보유 비율. 대조 = 보유/대피 경로를 창 안에서 원형 이동한 위약(가능한 이동 전부).
  p = 위약 수익 ≥ 실제 비율(이동 0 제외). 4종목 합은 같은 이동을 네 종목에 함께(주) + 종목마다 따로 이동한 모든 조합(보조).
- 경고: 보유 중인 날(어제 종가 뒤 상태 = 보유) 정규장 1분봉 저가가 '전날 마지막 정규장 40분봉의 EMA100'(data.bars(sym,40,'reg') 종가)에
  처음 닿은 순간(하루 한 번). 경고 가격 = min(그 1분봉 시가, 경고선). exit40_20261122/code/warn_check.py와 같은 정의.
- 시장 층(Pine soxxWatch·vvixAt): SOXX 정규장 60분봉·일봉 각각 '종가 < min(EMA10,20)이면 −1, > max면 +1, 사이는 유지'(EMA20 준비 뒤부터).
  1분마다 '직전 확정 60분봉 방향 == 직전 확정 일봉 방향'이면 업종 방향을 그 값으로 바꾸고(아니면 유지), 정규장 첫 봉의 업종 방향이 −1이면 대기.
  VVIX: 기준 = 그날까지 63거래일 종가 80백분위(선형 보간), 높음 = 종가 ≥ 전날 기준, 대기 = 높음이 오늘이나 어제. 개장 때는 전날 VVIX 봉 값.
비용 본값 0%. 편도 0.1%·0.25%는 민감도만(전환 1번마다 차감).
결과: results/exitband_state.csv, exitband_trades.csv, exitband.json, exitband_summary.txt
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

OUT = os.path.join(HERE, "..", "results")
WIN = (D.EVAL0, D.EVAL1)
CTX = (D.Y2026, "2026-10-30")
RQ = (D.RECENT_Q, D.EVAL1)
Y26 = (D.Y2026, D.EVAL1)
WINDOWS = {"window_1102_1208": WIN, "y2026_0102_1030": CTX, "recent_q_0901_1208": RQ, "y2026_all": Y26}


def ema(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(span=n, adjust=False).mean()


# ───────────────────────── 종목 상태 ─────────────────────────
def daily_state(sym: str) -> pd.DataFrame:
    d = D.daily(sym).copy()
    C = d["Close"]
    e10, e20 = ema(C, 10), ema(C, 20)
    W, R = np.minimum(e10, e20), np.maximum(e10, e20)
    st, after = True, []
    for c, w, r in zip(C.to_numpy(), W.to_numpy(), R.to_numpy()):
        if st:
            if c < w:
                st = False
        elif c > r:
            st = True
        after.append(st)
    d["ema10"], d["ema20"], d["W"], d["R"] = e10, e20, W, R
    d["state_after_close"] = after
    d["hold"] = d["state_after_close"].shift(1).fillna(True).astype(bool)      # 그날 시가부터 다음 시가까지 보유 여부
    prev_after = d["state_after_close"].shift(1).fillna(True).astype(bool)
    d["exit_sig"] = prev_after & ~d["state_after_close"]                       # 그날 종가로 대피 신호(다음 시가 체결)
    d["entry_sig"] = ~prev_after & d["state_after_close"]
    # 다음 가격: 다음 날 시가, 마지막 날은 그날 19:59 ET 1분봉 종가
    m = D.minutes(sym)
    last_day = d.index[-1]
    mm = m[m.index.tz_localize(None).normalize() == last_day]
    end_px = float(mm["Close"].iloc[-1])
    d["next_open"] = d["Open"].shift(-1)
    d.loc[last_day, "next_open"] = end_px
    d["r"] = np.log(d["next_open"] / d["Open"])
    d["r_oc"] = np.log(d["Close"] / d["Open"])
    d["r_cn"] = np.log(d["next_open"] / d["Close"])
    d.attrs["end_px"] = end_px
    d.attrs["end_t"] = str(mm.index[-1])
    return d


def sl(d: pd.DataFrame, rng) -> pd.DataFrame:
    return d.loc[(d.index >= rng[0]) & (d.index <= rng[1])]


def switch_days(d: pd.DataFrame) -> pd.Series:
    """체결일(그날 시가에 보유 상태가 바뀜)."""
    h = d["hold"].astype(int)
    return h.diff().fillna(0) != 0


def mdd(inc_pairs: np.ndarray) -> float:
    e = np.exp(np.r_[0.0, np.cumsum(inc_pairs)])
    return float((e / np.maximum.accumulate(e) - 1).min())


def score(d: pd.DataFrame, rng, cost: float = 0.0) -> dict:
    w = sl(d, rng)
    p = w["hold"].to_numpy(float)
    r = w["r"].to_numpy(float)
    sw = switch_days(d).reindex(w.index).to_numpy(bool)
    inc = p * r - cost * sw
    f = float(p.mean())
    tot, bh = float(inc.sum()), float(r.sum())
    pair = np.column_stack([w["r_oc"].to_numpy() * p, w["r_cn"].to_numpy() * p]).ravel()
    pair_bh = np.column_stack([w["r_oc"].to_numpy(), w["r_cn"].to_numpy()]).ravel()
    # 위약: 원형 이동 전부(0 제외)
    n = len(p)
    plac = np.array([float((np.roll(p, k) * r).sum()) for k in range(1, n)]) if n > 1 else np.array([])
    pv = float((plac >= tot - 1e-12).mean()) if len(plac) else float("nan")
    return {
        "days": n, "ret%": round(100 * np.expm1(tot), 2), "bh%": round(100 * np.expm1(bh), 2),
        "mdd%": round(100 * mdd(pair - np.repeat(cost * sw, 2) / 2), 2), "bh_mdd%": round(100 * mdd(pair_bh), 2),
        "expo%": round(100 * f, 1), "switches": int(sw.sum()),
        "tv%p": round(100 * (tot - f * bh), 2), "_tv": tot - f * bh, "_tot": tot,
        "placebo_mean%": round(100 * np.expm1(plac.mean()), 2) if len(plac) else None,
        "placebo_mean_log%p": round(100 * plac.mean(), 2) if len(plac) else None,
        "p_placebo>=real": round(pv, 3), "p_rev_placebo<=real": round(float((plac <= tot + 1e-12).mean()), 3) if len(plac) else float("nan"),
        "n_shifts": len(plac),
    }


def pooled(states: dict, rng) -> dict:
    """4종목 합: 같은 이동(주) + 종목별 따로 이동 전 조합(보조)."""
    ws = {s: sl(d, rng) for s, d in states.items()}
    n = min(len(w) for w in ws.values())
    assert all(len(w) == n for w in ws.values()), "종목별 거래일 수가 다르다"
    P = {s: w["hold"].to_numpy(float) for s, w in ws.items()}
    R = {s: w["r"].to_numpy(float) for s, w in ws.items()}
    real = sum(float((P[s] * R[s]).sum()) for s in P)
    tv = sum(float(((P[s] - P[s].mean()) * R[s]).sum()) for s in P)
    common = np.array([sum(float((np.roll(P[s], k) * R[s]).sum()) for s in P) for k in range(1, n)])
    per = [np.array([float((np.roll(P[s], k) * R[s]).sum()) for k in range(1, n)]) for s in P]
    if (n - 1) ** len(per) <= 2_000_000:          # 전 조합
        tot = np.zeros(1)
        for a in per:
            tot = (tot[:, None] + a[None, :]).ravel()
    else:                                          # 긴 구간: 무작위 20만 조합
        rs = np.random.default_rng(7)
        tot = sum(a[rs.integers(0, n - 1, 200_000)] for a in per)
    tvs = {s: float(((P[s] - P[s].mean()) * R[s]).sum()) for s in P}
    return {
        "days": n, "real_sum_log%p": round(100 * real, 2), "placebo_common_mean_log%p": round(100 * common.mean(), 2),
        "diff_vs_common%p": round(100 * (real - common.mean()), 2), "tv_sum%p": round(100 * tv, 2),
        "p_common": round(float((common >= real - 1e-12).mean()), 3), "n_common": len(common),
        "p_rev_common": round(float((common <= real + 1e-12).mean()), 3),
        "p_independent": round(float((tot >= real - 1e-12).mean()), 4), "n_independent": int(len(tot)),
        "placebo_common_min_max%p": [round(100 * common.min(), 2), round(100 * common.max(), 2)],
        "tickers_tv_pos": int(sum(v > 1e-9 for v in tvs.values())), "tickers_tv_neg": int(sum(v < -1e-9 for v in tvs.values())),
        "tickers_tv_zero": int(sum(abs(v) <= 1e-9 for v in tvs.values())),
        "bh_sum_log%p": round(100 * sum(float(R[s].sum()) for s in P), 2),
    }


# ───────────────────────── 회차(대피·재매수) ─────────────────────────
def events(sym: str, d: pd.DataFrame) -> pd.DataFrame:
    """모든 체결(대피·재매수). 가격 = 체결일 정규장 시가."""
    sw = switch_days(d)
    idx = list(d.index)
    rows, last_entry = [], None
    for t in d.index[sw.to_numpy()]:
        k = idx.index(t)
        typ = "재매수" if d["hold"].iloc[k] else "대피"
        px = float(d["Open"].iloc[k])
        row = {"sym": sym, "exec_date": str(t.date()), "signal_date": str(idx[k - 1].date()), "type": typ, "price": round(px, 4),
               "signal_close": round(float(d["Close"].iloc[k - 1]), 4),
               "line": round(float(d["W"].iloc[k - 1] if typ == "대피" else d["R"].iloc[k - 1]), 4)}
        if typ == "재매수":
            last_entry = (t, px)
        else:
            row["entry_date"] = str(last_entry[0].date()) if last_entry else ""
            row["entry_price"] = round(last_entry[1], 4) if last_entry else np.nan
            row["entry_ret%"] = round(100 * (px / last_entry[1] - 1), 2) if last_entry else np.nan
            last_entry = None
        rows.append(row)
    ev = pd.DataFrame(rows)
    # 대피 회차 → 다음 재매수(또는 끝)까지 가격 변화: 음수 = 피한 하락, 양수 = 놓친 상승
    ev["out_change%"] = np.nan
    ev["out_days"] = np.nan
    ev["rebuy_date"] = ""
    ev["false_exit"] = False
    for i, row in ev.iterrows():
        if row["type"] != "대피":
            continue
        k0 = idx.index(pd.Timestamp(row["exec_date"]))
        nxt = ev[(ev.index > i) & (ev["type"] == "재매수")]
        if len(nxt):
            j = nxt.index[0]
            k1 = idx.index(pd.Timestamp(ev.at[j, "exec_date"]))
            px1 = float(ev.at[j, "price"])
            ev.at[i, "rebuy_date"] = ev.at[j, "exec_date"]
        else:
            k1 = len(idx) - 1
            px1 = d.attrs["end_px"]
            ev.at[i, "rebuy_date"] = "(대피 중, 12/08 19:59 값)"
        ev.at[i, "out_change%"] = round(100 * (px1 / row["price"] - 1), 2)
        ev.at[i, "out_days"] = k1 - k0
        ev.at[i, "false_exit"] = bool(len(nxt) and (k1 - k0) <= 5 and px1 > row["price"])
    # 진입 회차 손익(재매수 → 다음 대피 또는 끝)
    ev["hold_ret%"] = np.nan
    for i, row in ev.iterrows():
        if row["type"] != "재매수":
            continue
        nxt = ev[(ev.index > i) & (ev["type"] == "대피")]
        px1 = float(ev.at[nxt.index[0], "price"]) if len(nxt) else d.attrs["end_px"]
        ev.at[i, "hold_ret%"] = round(100 * (px1 / row["price"] - 1), 2)
    pending = None
    last = d.index[-1]
    if bool(d["exit_sig"].iloc[-1]) or bool(d["entry_sig"].iloc[-1]):
        pending = {"sym": sym, "signal_date": str(last.date()), "type": "대피" if d["exit_sig"].iloc[-1] else "재매수",
                   "note": "12/09 시가 체결(창 밖)"}
    return ev, pending


# ───────────────────────── 경고 층 ─────────────────────────
def warn_table(sym: str, d: pd.DataFrame) -> pd.DataFrame:
    b40 = D.bars(sym, 40, "reg")
    e100 = ema(b40["Close"], 100)
    last = e100.groupby(b40["day"].values).last()
    lvl = last.shift(1)                                     # 전날 마지막 정규장 40분봉의 EMA100
    m = D.minutes(sym)
    mm = m.index.hour * 60 + m.index.minute
    reg = m[(mm >= 570) & (mm < 960)]
    rday = reg.index.tz_localize(None).normalize()
    groups = {k: g for k, g in reg.groupby(rday)}
    days = list(d.index)
    C = d["Close"]
    rows = []
    for k, t in enumerate(days):
        if t < pd.Timestamp("2026-01-02") or t not in groups or t not in lvl.index or np.isnan(lvl.get(t, np.nan)):
            continue
        if not bool(d["hold"].iloc[k]):
            continue
        g = groups[t]
        L = float(lvl[t])
        hit = g[g["Low"] <= L]
        c1 = float(C.iloc[k + 1]) if k + 1 < len(days) else np.nan
        c5 = float(C.iloc[k + 5]) if k + 5 < len(days) else np.nan
        later = d["exit_sig"].iloc[k:k + 5]
        row = {"sym": sym, "date": t, "warn_level": L, "exit_within5": bool(later.any()), "full5": len(later) == 5,
               "exit_lag": int(np.argmax(later.to_numpy())) if later.any() else np.nan}
        if len(hit):
            px = min(float(hit["Open"].iloc[0]), L)
            row.update(warn=True, warn_time=str(hit.index[0])[11:16], px=px)
        else:
            px = float(d["Open"].iloc[k])
            row.update(warn=False, warn_time="", px=px)
        row.update(r0=float(C.iloc[k]) / px - 1, r1=c1 / px - 1, r5=c5 / px - 1)
        rows.append(row)
    return pd.DataFrame(rows)


def warn_summary(t: pd.DataFrame, rng) -> dict:
    x = t[(t["date"] >= rng[0]) & (t["date"] <= rng[1])]
    w, n = x[x["warn"]], x[~x["warn"]]
    wf, nf = w[w["full5"]], n[n["full5"]]
    pc = lambda s: None if len(s) == 0 or s.isna().all() else round(100 * float(s.mean()), 2)  # noqa: E731
    return {
        "hold_days": int(len(x)), "warn_days": int(len(w)),
        "warn_exit_within5%": pc(w["exit_within5"].astype(float)), "nowarn_exit_within5%": pc(n["exit_within5"].astype(float)),
        "warn_exit_within5_full%": pc(wf["exit_within5"].astype(float)), "nowarn_exit_within5_full%": pc(nf["exit_within5"].astype(float)),
        "n_warn_full5": int(len(wf)), "n_nowarn_full5": int(len(nf)),
        "warn_r0%": pc(w["r0"]), "nowarn_r0%": pc(n["r0"]), "warn_r1%": pc(w["r1"].dropna()), "nowarn_r1%": pc(n["r1"].dropna()),
        "warn_r5%": pc(w["r5"].dropna()), "nowarn_r5%": pc(n["r5"].dropna()),
        "n_warn_r5": int(w["r5"].notna().sum()), "n_nowarn_r5": int(n["r5"].notna().sum()),
    }


# ───────────────────────── 시장 층 ─────────────────────────
def prior_dir(close: pd.Series) -> pd.Series:
    """Pine priorBand의 direction(그 봉 마감 뒤 값). 사이에서는 유지, EMA20 준비(bar_index>=19) 전에는 na."""
    f, s = ema(close, 10), ema(close, 20)
    lo, hi = np.minimum(f, s).to_numpy(), np.maximum(f, s).to_numpy()
    c = close.to_numpy()
    out, cur = [], np.nan
    for i in range(len(c)):
        if i >= 19:
            if c[i] < lo[i]:
                cur = -1
            elif c[i] > hi[i]:
                cur = 1
        out.append(cur)
    return pd.Series(out, index=close.index)


def market_layer() -> pd.DataFrame:
    sd = D.daily("SOXX")
    ddir = prior_dir(sd["Close"])                            # 일봉 마감 뒤 방향
    h = D.bars("SOXX", 60, "reg")
    hdir = prior_dir(h["Close"])                             # 60분봉 마감 뒤 방향
    hdays = pd.DatetimeIndex(h["day"])
    dprev = ddir.shift(1)                                    # 그날 장중에 보이는 일봉 방향 = 전날 마감 뒤
    sector = np.nan
    opening = {}
    prev_h = np.nan
    for i in range(len(h)):
        day = hdays[i]
        hd = prev_h                                          # 이 60분봉 안의 1분봉이 보는 값 = 직전 확정 60분봉 방향
        dd = dprev.get(day, np.nan)
        if not np.isnan(hd) and hd == dd:
            sector = hd
        if i == 0 or hdays[i] != hdays[i - 1]:
            opening[day] = (sector, hd, dd)
        prev_h = hdir.iloc[i]
    # VVIX
    v = D.daily("^VVIX")["Close"]
    thr = v.rolling(63).apply(lambda a: np.percentile(a, 80), raw=True)   # 선형 보간(ta.percentile_linear_interpolation 근사)
    elev = v >= thr.shift(1)
    wait = (elev | elev.shift(1, fill_value=False)).astype(float)
    wait[thr.shift(2).isna()] = np.nan
    rows = []
    for day, (sec, hd, dd) in opening.items():
        vv = wait[wait.index < day]
        vw = float(vv.iloc[-1]) if len(vv) else np.nan
        vdate = vv.index[-1] if len(vv) else None
        rows.append({"date": day, "soxx_open_dir": sec, "soxx_hour_dir": hd, "soxx_day_dir": dd, "vvix_wait": vw,
                     "vvix_date": str(vdate.date()) if vdate is not None else "",
                     "vvix_close": float(v[vdate]) if vdate is not None else np.nan,
                     "vvix_thr_prev": float(thr.shift(1)[vdate]) if vdate is not None else np.nan})
    mk = pd.DataFrame(rows).set_index("date")
    mk["wait_soxx"] = mk["soxx_open_dir"] == -1
    mk["wait_vvix"] = mk["vvix_wait"] == 1
    mk["wait_any"] = mk["wait_soxx"] | mk["wait_vvix"]
    return mk


# ───────────────────────── 실행 ─────────────────────────
def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    states = {s: daily_state(s) for s in D.SYMS}
    res = {"definition": __doc__.split("비용 본값")[0].strip(), "end_px": {s: [d.attrs["end_px"], d.attrs["end_t"]] for s, d in states.items()}}

    # 1) 성적
    res["score"] = {wn: {s: {k: v for k, v in score(d, rng).items() if not k.startswith("_")} for s, d in states.items()} for wn, rng in WINDOWS.items()}
    res["pooled"] = {wn: pooled(states, rng) for wn, rng in WINDOWS.items()}
    res["cost_sens"] = {}
    for c in D.COST_SENS:
        res["cost_sens"][f"{c*100:.2f}%"] = {wn: {s: {k: score(d, rng, c)[k] for k in ("ret%", "mdd%", "switches")} for s, d in states.items()}
                                           for wn, rng in (("window_1102_1208", WIN), ("y2026_0102_1030", CTX))}
    # 달별 시점 값
    monthly = {}
    for mth in range(1, 13):
        a = f"2026-{mth:02d}-01"
        z = (pd.Timestamp(a) + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
        if mth == 1:
            a = D.Y2026
        z = min(z, D.EVAL1)
        row = {}
        for s, d in states.items():
            sc = score(d, (a, z))
            row[s] = {"tv%p": sc["tv%p"], "ret%": sc["ret%"], "bh%": sc["bh%"], "expo%": sc["expo%"], "switches": sc["switches"]}
        row["sum_tv%p"] = round(sum(v["tv%p"] for v in row.values()), 2)
        monthly[f"2026-{mth:02d}"] = row
    res["monthly"] = monthly

    # 2) 회차
    evs, pend = [], []
    for s, d in states.items():
        e, p = events(s, d)
        evs.append(e)
        if p:
            pend.append(p)
    ev = pd.concat(evs, ignore_index=True)
    ev["in_window"] = (ev["exec_date"] >= WIN[0]) & (ev["exec_date"] <= WIN[1])
    ev["in_2026"] = ev["exec_date"] >= D.Y2026
    res["pending_after_window"] = pend

    # 4) 시장 층
    mk = market_layer()
    ev["mkt_wait_soxx"] = ev["exec_date"].map(lambda x: bool(mk["wait_soxx"].get(pd.Timestamp(x), False)) if pd.Timestamp(x) in mk.index else None)
    ev["mkt_wait_vvix"] = ev["exec_date"].map(lambda x: bool(mk["wait_vvix"].get(pd.Timestamp(x), False)) if pd.Timestamp(x) in mk.index else None)
    ev["mkt_wait_any"] = ev["exec_date"].map(lambda x: bool(mk["wait_any"].get(pd.Timestamp(x), False)) if pd.Timestamp(x) in mk.index else None)
    # 재매수 뒤 1·5거래일 수익(재매수 시가 → 종가)
    ev["rebuy_r1%"] = np.nan
    ev["rebuy_r5%"] = np.nan
    for i, row in ev.iterrows():
        if row["type"] != "재매수":
            continue
        d = states[row["sym"]]
        k = list(d.index).index(pd.Timestamp(row["exec_date"]))
        for h, col in ((1, "rebuy_r1%"), (5, "rebuy_r5%")):
            if k + h - 1 < len(d):
                ev.at[i, col] = round(100 * (float(d["Close"].iloc[k + h - 1]) / row["price"] - 1), 2)
    ev.to_csv(os.path.join(OUT, "exitband_trades.csv"), index=False, encoding="utf-8-sig")

    def ev_stats(x: pd.DataFrame) -> dict:
        o, i_ = x[x["type"] == "대피"], x[x["type"] == "재매수"]
        return {"exits": int(len(o)), "rebuys": int(len(i_)), "false_exits": int(o["false_exit"].sum()),
                "exit_out_change_mean%": None if o.empty else round(float(o["out_change%"].mean()), 2),
                "exits_avoided_decline": int((o["out_change%"] < 0).sum()), "exits_missed_rise": int((o["out_change%"] > 0).sum()),
                "exit_entry_ret_mean%": None if o["entry_ret%"].dropna().empty else round(float(o["entry_ret%"].mean()), 2),
                "worst_entry_ret%": None if o["entry_ret%"].dropna().empty else round(float(o["entry_ret%"].min()), 2)}
    res["events"] = {
        "window": {s: ev_stats(ev[ev["in_window"] & (ev["sym"] == s)]) for s in D.SYMS},
        "y2026_0102_1030": {s: ev_stats(ev[(ev["exec_date"] >= CTX[0]) & (ev["exec_date"] <= CTX[1]) & (ev["sym"] == s)]) for s in D.SYMS},
    }
    res["events"]["window_all"] = ev_stats(ev[ev["in_window"]])
    res["events"]["y2026_0102_1030_all"] = ev_stats(ev[(ev["exec_date"] >= CTX[0]) & (ev["exec_date"] <= CTX[1])])
    res["events_window_rows"] = ev[ev["in_window"]].drop(columns=["in_window", "in_2026"]).to_dict("records")

    # 시장 층 요약
    def mkt_stats(x: pd.DataFrame) -> dict:
        rb = x[x["type"] == "재매수"]
        out = {"rebuys": int(len(rb))}
        for k in ("mkt_wait_soxx", "mkt_wait_vvix", "mkt_wait_any"):
            a, b = rb[rb[k] == True], rb[rb[k] == False]  # noqa: E712
            out[k] = {"n_wait": int(len(a)), "n_free": int(len(b)),
                      "wait_hold_ret_mean%": None if a.empty else round(float(a["hold_ret%"].mean()), 2),
                      "free_hold_ret_mean%": None if b.empty else round(float(b["hold_ret%"].mean()), 2),
                      "wait_r5_mean%": None if a["rebuy_r5%"].dropna().empty else round(float(a["rebuy_r5%"].mean()), 2),
                      "free_r5_mean%": None if b["rebuy_r5%"].dropna().empty else round(float(b["rebuy_r5%"].mean()), 2)}
        return out
    lo = ev["sym"] != "SOXS"          # 시장 층은 반도체 롱 기준이라 SOXS(인버스)는 뜻이 반대 → 롱 3종목 따로
    res["market"] = {"window": mkt_stats(ev[ev["in_window"]]), "window_long3": mkt_stats(ev[ev["in_window"] & lo]),
                     "y2026_0102_1030_long3": mkt_stats(ev[(ev["exec_date"] >= CTX[0]) & (ev["exec_date"] <= CTX[1]) & lo]),
                     "y2026_0102_1030": mkt_stats(ev[(ev["exec_date"] >= CTX[0]) & (ev["exec_date"] <= CTX[1])])}
    mw = mk[(mk.index >= WIN[0]) & (mk.index <= WIN[1])]
    res["market"]["window_days"] = {"days": int(len(mw)), "wait_soxx_days": int(mw["wait_soxx"].sum()),
                                    "wait_vvix_days": int(mw["wait_vvix"].sum()), "wait_any_days": int(mw["wait_any"].sum())}

    # 3) 경고
    wt = pd.concat([warn_table(s, states[s]) for s in D.SYMS], ignore_index=True)
    res["warn"] = {wn: {s: warn_summary(wt[wt["sym"] == s], rng) for s in D.SYMS} | {"all": warn_summary(wt, rng)}
                   for wn, rng in (("window", WIN), ("y2026_0102_1030", CTX))}
    res["warn_window_rows"] = [{k: (str(v.date()) if isinstance(v, pd.Timestamp) else (round(v, 4) if isinstance(v, float) else v)) for k, v in r.items()}
                               for r in wt[(wt["date"] >= WIN[0]) & (wt["date"] <= WIN[1]) & wt["warn"]].to_dict("records")]

    # 6) 상태 CSV(2026-01-02~)
    rows = []
    wt_idx = wt.set_index(["sym", "date"])
    for s, d in states.items():
        x = d[d.index >= D.Y2026]
        for t, r in x.iterrows():
            w = wt_idx.loc[(s, t)] if (s, t) in wt_idx.index else None
            m = mk.loc[t] if t in mk.index else None
            rows.append({"date": str(t.date()), "sym": s, "hold": int(r["hold"]), "state_after_close": "보유" if r["state_after_close"] else "대피",
                         "exit_sig_close": int(r["exit_sig"]), "entry_sig_close": int(r["entry_sig"]),
                         "open": round(r["Open"], 4), "close": round(r["Close"], 4), "W_evac": round(r["W"], 4), "R_rebuy": round(r["R"], 4),
                         "warn": int(bool(w["warn"])) if w is not None else 0, "warn_time": (w["warn_time"] if w is not None else ""),
                         "warn_level": (round(float(w["warn_level"]), 4) if w is not None else np.nan),
                         "warn_px": (round(float(w["px"]), 4) if (w is not None and w["warn"]) else np.nan),
                         "mkt_soxx_open_dir": (m["soxx_open_dir"] if m is not None else np.nan),
                         "mkt_vvix_wait": (m["vvix_wait"] if m is not None else np.nan),
                         "mkt_wait_any": (int(m["wait_any"]) if m is not None else np.nan)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "exitband_state.csv"), index=False, encoding="utf-8-sig")

    # 이전 연구와 맞춰 보기(2026-01-02~11-20 SOXL·MU 경고일 수, warn_check.json: SOXL 27, MU 45)
    res["consistency_vs_warn_check"] = {s: int(((wt["sym"] == s) & wt["warn"] & (wt["date"] <= "2026-11-20")).sum()) for s in ("SOXL", "MU")}

    # 판정 재료
    pw = res["pooled"]["window_1102_1208"]
    pc = res["pooled"]["y2026_0102_1030"]
    res["verdict_inputs"] = {"window_tv_sum%p": pw["tv_sum%p"], "window_p_common": pw["p_common"], "window_p_independent": pw["p_independent"],
                             "tickers_tv_pos": pw["tickers_tv_pos"], "tickers_tv_neg": pw["tickers_tv_neg"], "tickers_tv_zero": pw["tickers_tv_zero"],
                             "window_p_rev_common": pw["p_rev_common"], "ctx_tv_sum%p": pc["tv_sum%p"], "ctx_p_common": pc["p_common"],
                             "mirror_check": "트레이딩뷰 서버(2026-12-09 MCP, 같은 core() 식) 일봉 상태·대피선: SOXL 10/23~12/08 32/32, SOXS 10/29~12/08 28/28, MU 28/28 일치, 대피선 상대 차이 ≤2.5e-8. KORU 미대조(호출 한도). 경고선은 옛 엔진(Alpaca 캐시) 대비 상대 차이 ≤6.5e-5, 경고일 차이는 일봉 종가 출처(공식 종가 대 15:59 체결) 때문에 SOXL 6/25·MU 8/27~31만"}
    json.dump(res, open(os.path.join(OUT, "exitband.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=lambda o: None if o is None or (isinstance(o, float) and np.isnan(o)) else (o.item() if hasattr(o, "item") else str(o)))
    write_summary(res, ev, mk)


def write_summary(res: dict, ev: pd.DataFrame, mk: pd.DataFrame) -> None:
    L = []
    P = L.append
    P("지표 E 경고·대피·재매수 — 11/2~12/8 점검 (비용 0%, 2026-12-09)")
    P("")
    P("[1순위] 시점 값 TV = Σ(보유−f)·로그수익, 위약 = 보유/대피 경로 원형 이동(이동 전부)")
    for wn in ("window_1102_1208", "y2026_0102_1030", "recent_q_0901_1208", "y2026_all"):
        P(f"-- {wn}")
        for s, v in res["score"][wn].items():
            P(f"  {s:5s} 규칙 {v['ret%']:+8.2f}%  보유 {v['bh%']:+8.2f}%  낙폭 {v['mdd%']:+7.2f}% (보유 {v['bh_mdd%']:+7.2f}%)  "
              f"노출 {v['expo%']:5.1f}%  전환 {v['switches']:2d}  TV {v['tv%p']:+7.2f}%p  위약평균 {v['placebo_mean%']}%  p {v['p_placebo>=real']} (반대쪽 {v['p_rev_placebo<=real']}, 이동 {v['n_shifts']})")
        p = res["pooled"][wn]
        P(f"  합   실제 {p['real_sum_log%p']:+.2f}%p  위약(같은 이동) 평균 {p['placebo_common_mean_log%p']:+.2f}%p  차이 {p['diff_vs_common%p']:+.2f}  "
          f"TV합 {p['tv_sum%p']:+.2f}  p_같은이동 {p['p_common']} (반대쪽 {p['p_rev_common']}, n={p['n_common']})  p_따로이동 {p['p_independent']} (n={p['n_independent']})  "
          f"TV + {p['tickers_tv_pos']} / − {p['tickers_tv_neg']} / 0 {p['tickers_tv_zero']}  보유합 {p['bh_sum_log%p']:+.2f}%p")
    P("")
    P("[비용 민감도] 편도 비용, 규칙 수익%")
    for c, v in res["cost_sens"].items():
        P(f"  {c}: " + " | ".join(f"{wn[:6]} " + ", ".join(f"{s} {x['ret%']:+.2f}" for s, x in vv.items()) for wn, vv in v.items()))
    P("")
    P("[2026 달별 TV %p] " + "  ".join(D.SYMS) + "  합")
    for m, row in res["monthly"].items():
        P(f"  {m}: " + "  ".join(f"{row[s]['tv%p']:+6.2f}" for s in D.SYMS) + f"  {row['sum_tv%p']:+7.2f}   (노출 " + "/".join(f"{row[s]['expo%']:.0f}" for s in D.SYMS) + ")")
    P("")
    P("[창 안 체결] 가격 = 체결일 정규장 시가. 대피: 진입 손익, 대피 뒤 재매수까지 가격 변화(−=피한 하락, +=놓친 상승)")
    w = ev[ev["in_window"]]
    for _, r in w.iterrows():
        if r["type"] == "대피":
            P(f"  {r['sym']:5s} {r['exec_date']} 대피 {r['price']:.2f} (신호 {r['signal_date']} 종가 {r['signal_close']:.2f} < 대피선 {r['line']:.2f})  "
              f"진입 {r['entry_date']} {r['entry_price']} → {r['entry_ret%']}%  대피 뒤 {r['out_change%']:+.2f}% ({int(r['out_days'])}일, 재매수 {r['rebuy_date']})"
              f"{'  헛대피' if r['false_exit'] else ''}")
        else:
            P(f"  {r['sym']:5s} {r['exec_date']} 재매수 {r['price']:.2f} (신호 {r['signal_date']} 종가 {r['signal_close']:.2f} > 재매수선 {r['line']:.2f})  "
              f"보유 손익 {r['hold_ret%']:+.2f}%  1일 {r['rebuy_r1%']}%  5일 {r['rebuy_r5%']}%  시장대기 SOXX {r['mkt_wait_soxx']} VVIX {r['mkt_wait_vvix']}")
    if res["pending_after_window"]:
        P(f"  창 밖 대기 신호: {res['pending_after_window']}")
    P(f"  창 합계: {res['events']['window_all']}")
    P(f"  1~10월 합계: {res['events']['y2026_0102_1030_all']}")
    P("")
    P("[경고 층] 보유일 중 경고일 / 5거래일 안 실제 대피 비율 경고 대 경고 없음 / 경고가→종가·1·5일 수익 (경고 없는 날은 시가 기준, 설명용)")
    for wn in ("window", "y2026_0102_1030"):
        P(f"-- {wn}")
        for s, v in res["warn"][wn].items():
            P(f"  {s:5s} 보유일 {v['hold_days']:3d} 경고 {v['warn_days']:2d}  5일내 대피 {v['warn_exit_within5%']}% 대 {v['nowarn_exit_within5%']}% "
              f"(완결5일만 {v['warn_exit_within5_full%']}% n={v['n_warn_full5']} 대 {v['nowarn_exit_within5_full%']}% n={v['n_nowarn_full5']})  "
              f"r0 {v['warn_r0%']} 대 {v['nowarn_r0%']}  r1 {v['warn_r1%']} 대 {v['nowarn_r1%']}  r5 {v['warn_r5%']} 대 {v['nowarn_r5%']} (n {v['n_warn_r5']}/{v['n_nowarn_r5']})")
    def fp(x):
        return "못 잼(자료 끝)" if x is None or x != x else f"{100 * x:+.1f}%"
    P("  창 안 경고:")
    for r in res["warn_window_rows"]:
        P(f"    {r['sym']:5s} {r['date']} {r['warn_time']} 선 {r['warn_level']:.2f} 경고가 {r['px']:.2f}  당일 {fp(r['r0'])} 1일 {fp(r['r1'])} 5일 {fp(r['r5'])}  "
          f"5일 안 대피 {r['exit_within5']}{'' if r['full5'] else ' (5일 미완결)'}")
    P(f"  이전 연구 대조(2026-01-02~11-20 경고일 수): 이번 {res['consistency_vs_warn_check']} / warn_check.json SOXL 27, MU 45")
    P("")
    P("[시장 층] 창 안 정규장 날: " + str(res["market"]["window_days"]))
    P(f"  창 안 재매수: {res['market']['window']}")
    P(f"  1~10월 재매수: {res['market']['y2026_0102_1030']}")
    P(f"  창 안 재매수(롱 3종목, SOXS 뺌): {res['market']['window_long3']}")
    P(f"  1~10월 재매수(롱 3종목): {res['market']['y2026_0102_1030_long3']}")
    mw = mk[(mk.index >= WIN[0]) & (mk.index <= WIN[1])]
    P("  창 안 개장 기준: " + " ".join(f"{t.strftime('%m/%d')}:{'S' if r['wait_soxx'] else '-'}{'V' if r['wait_vvix'] else '-'}" for t, r in mw.iterrows()))
    P("")
    P("[판정 재료] " + json.dumps(res["verdict_inputs"], ensure_ascii=False))
    open(os.path.join(OUT, "exitband_summary.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
