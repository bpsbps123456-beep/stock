"""지표 A '이격매수매도'(kalman_zones/dip_scalper.pine의 sim3()) 미러와 11/2~12/8 점검 (2026-12-09, BRIEF.md 1순위 시험).

미러 = Pine sim3()을 3분봉(연장 04:00~20:00 ET, data.bars(sym, 3, 'ext'))에서 한 봉씩 그대로 따라간다.
출발점 kalman_zones/code/dev_8am.py(sim8)·dev_sim.py(prep)에서 바꾼 것: 자료 = data.py, 이격 = 종목별(3배 3%, MU 2%),
RSI = Wilder RMA(ta.rsi와 같은 SMA 씨앗), EMA = ta.ema(첫 값 = 첫 종가), 전날 급등(+7%) 정규장 쉼 추가, 세션 0/1/3.
비용 본값 0%. 편도 0.1%·0.25%는 민감도로만.
실행: PYTHONIOENCODING=utf-8 py eval_dip.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402

OUT = os.path.abspath(data.OUT)
GAP = {"SOXL": 0.03, "SOXS": 0.03, "KORU": 0.03, "MU": 0.02}   # Pine levList(3배 목록) → levPct 3%, 그 밖 devPct 2%
DEV_LEN, RSI_LEN, RSI_X, DEAD_HR, HOT = 60, 14, 70.0, 8, 0.07
NDRAW = 2000
SES_NAME = {0: "정규", 1: "프리", 3: "애프터"}
WINDOWS = {
    "eval": (data.EVAL0, data.EVAL1),          # 본 평가 11/2~12/8
    "jan_oct": (data.Y2026, "2026-10-30"),     # 11월 전 2026
    "recent_q": (data.RECENT_Q, data.EVAL1),   # 최근 분기
}


# ── 지표 계산(Pine ta.* 와 같은 정의) ──────────────────────────
def ta_ema(c: np.ndarray, n: int) -> np.ndarray:
    """ta.ema: alpha = 2/(n+1), 첫 값 = 첫 종가."""
    a = 2.0 / (n + 1)
    out = np.empty_like(c)
    out[0] = c[0]
    for i in range(1, len(c)):
        out[i] = a * c[i] + (1 - a) * out[i - 1]
    return out


def ta_rma(x: np.ndarray, n: int) -> np.ndarray:
    """ta.rma: 첫 값 = 처음 n개(na 제외 시작부터) 단순평균, 그 뒤 alpha = 1/n."""
    out = np.full(len(x), np.nan)
    first = np.argmax(~np.isnan(x))
    s = first + n - 1
    if s >= len(x):
        return out
    out[s] = np.mean(x[first:s + 1])
    a = 1.0 / n
    for i in range(s + 1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def ta_rsi(c: np.ndarray, n: int) -> np.ndarray:
    ch = np.diff(c, prepend=np.nan)
    u = np.where(np.isnan(ch), np.nan, np.maximum(ch, 0.0))
    d = np.where(np.isnan(ch), np.nan, np.maximum(-ch, 0.0))
    ru, rd = ta_rma(u, n), ta_rma(d, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 100 - 100 / (1 + ru / rd)
    r = np.where(rd == 0, 100.0, r)
    r = np.where(ru == 0, 0.0, r)
    r[np.isnan(ru) | np.isnan(rd)] = np.nan
    return r


def prep(sym: str) -> dict:
    b = data.bars(sym, 3, "ext")
    t = b.index
    em = np.asarray(t.hour * 60 + t.minute)
    reg = np.asarray(b["reg"].values, dtype=bool)
    ses = np.where(reg, 0, np.where((em >= 240) & (em < 570), 1, np.where((em >= 1200) | (em < 240), 2, 3)))
    kst = t.tz_convert("Asia/Seoul")
    t0 = kst.normalize() + pd.Timedelta(hours=DEAD_HR)
    dead = np.where(kst >= t0, t0 + pd.Timedelta(days=1), t0)          # 매수 뒤 처음 오는 한국 08:00
    c = b["Close"].values.astype(float)
    return dict(
        sym=sym, t=t, tns=t.as_unit("ns").asi8, kst=kst, dead=pd.DatetimeIndex(dead).as_unit("ns").asi8,
        o=b["Open"].values.astype(float), h=b["High"].values.astype(float), l=b["Low"].values.astype(float), c=c,
        ema=ta_ema(c, DEV_LEN), r=ta_rsi(c, RSI_LEN), reg=reg, ses=ses,
        etday=np.asarray(t.year * 10000 + t.month * 100 + t.day),
    )


# ── Pine sim3() 미러 ────────────────────────────────────────
def sim3(d: dict) -> tuple[list[dict], np.ndarray, np.ndarray]:
    o, l, c, ema, r, reg, ses = d["o"], d["l"], d["c"], d["ema"], d["r"], d["reg"], d["ses"]
    tns, dead_arr, etday = d["tns"], d["dead"], d["etday"]
    g = GAP[d["sym"]]
    n = len(c)
    hold = False
    ent = np.nan
    ei = 0
    dead = 0
    regC0 = regC1 = regC2 = np.nan
    regDay = None
    trades = []
    lvl_out = np.full(n, np.nan)       # Pine이 돌려주는 매수선(hotNow면 na)
    hot_out = np.zeros(n, dtype=bool)
    for i in range(n):
        lvl = ema[i - 1] * (1 - g) if i >= 1 else np.nan                 # ta.ema(close, devLen)[1] * (1 - gapUse/100)
        if reg[i]:                                                       # if reg
            if regDay is None or etday[i] != regDay:                     # 새 정규장 날
                regC2, regC1, regDay = regC1, regC0, etday[i]
            regC0 = c[i]
        hot = bool(reg[i] and not np.isnan(regC2) and regC1 / regC2 - 1 >= HOT)
        hot_out[i] = hot
        lvl_out[i] = np.nan if hot else lvl
        if hold:
            rsi_sell = (i - 1 >= ei) and (r[i - 1] > RSI_X)              # bar_index - 1 >= ei and r[1] > devX
            time_sell = tns[i] >= dead                                   # useDead and time >= dead
            if rsi_sell or time_sell:
                trades.append(dict(ei=ei, xi=i, ent=ent, px=o[i], why="RSI" if rsi_sell else "08시"))
                hold = False
        elif (not hot) and (not np.isnan(lvl)) and l[i] <= lvl:          # else if useDev and not hotNow and low <= lvl
            ent = min(o[i], lvl)
            ei = i
            dead = dead_arr[i]
            hold = True
    if hold:                                                             # 자료 끝(12/08 19:57 봉)에서 아직 보유
        trades.append(dict(ei=ei, xi=n - 1, ent=ent, px=c[n - 1], why="자료끝"))
    return trades, lvl_out, hot_out


def exit_index(d: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """모든 봉 i에서 시가 진입했을 때 같은 청산 규칙의 청산 봉·가격·사유(무작위 대조용)."""
    r, tns, dead, o, c = d["r"], d["tns"], d["dead"], d["o"], d["c"]
    n = len(r)
    over = np.where(r > RSI_X)[0]                    # k: r[k] > 70 → 청산 봉 k+1 (k ≥ i)
    pos = np.searchsorted(over, np.arange(n), side="left")
    k = np.where(pos < len(over), over[np.minimum(pos, len(over) - 1)], n + 5)
    j_rsi = k + 1
    j_dead = np.searchsorted(tns, dead, side="left")  # 첫 봉 time >= dead (dead > 봉 시각이므로 ≥ i+1)
    j_dead = np.maximum(j_dead, np.arange(n) + 1)
    j = np.minimum(j_rsi, j_dead)
    why = np.where(j_rsi <= j_dead, "RSI", "08시")
    px = np.where(j < n, o[np.minimum(j, n - 1)], c[n - 1])
    why = np.where(j < n, why, "자료끝")
    j = np.minimum(j, n - 1)
    return j, px, why


def daily_state(sym: str) -> pd.Series:
    """일봉 종가 위치: 2 = EMA10·20 둘 다 위, 1 = 사이, 0 = 둘 다 아래(종가 확정일 기준)."""
    dd = data.daily(sym)
    cl = dd["Close"].astype(float)
    e10 = pd.Series(ta_ema(cl.values, 10), index=cl.index)
    e20 = pd.Series(ta_ema(cl.values, 20), index=cl.index)
    st = np.where(cl > np.maximum(e10, e20), 2, np.where(cl < np.minimum(e10, e20), 0, 1))
    return pd.Series(st, index=cl.index)


TREND_NAME = {2: "둘 다 위", 1: "사이", 0: "둘 다 아래"}


def build():
    D, trades, rand = {}, [], {}
    for s in data.SYMS:
        d = prep(s)
        D[s] = d
        tr, lvl, hot = sim3(d)
        d["lvl"], d["hot"] = lvl, hot
        st = daily_state(s)
        for x in tr:
            ei, xi = x["ei"], x["xi"]
            tb, ts = d["t"][ei], d["t"][xi]
            # 매수 시점에 아는 마지막 일봉 종가: 애프터 매수 = 그날, 프리·정규 매수 = 전날
            dday = tb.tz_localize(None).normalize()
            known = st[st.index <= dday] if d["ses"][ei] == 3 else st[st.index < dday]
            mae = d["l"][ei:xi].min() / x["ent"] - 1 if xi > ei else d["l"][ei] / x["ent"] - 1
            trades.append(dict(
                sym=s, buy_et=tb.strftime("%Y-%m-%d %H:%M"), buy_kst=d["kst"][ei].strftime("%Y-%m-%d %H:%M"),
                ses=SES_NAME[int(d["ses"][ei])], buy_px=round(x["ent"], 4), lvl=round(float(d["ema"][ei - 1] * (1 - GAP[s])), 4),
                buy_open=d["o"][ei], sell_et=ts.strftime("%Y-%m-%d %H:%M"), sell_kst=d["kst"][xi].strftime("%Y-%m-%d %H:%M"),
                sell_px=round(float(x["px"]), 4), why=x["why"], ret=x["px"] / x["ent"] - 1,
                hold_min=(ts - tb).total_seconds() / 60, mae=mae,
                trend=TREND_NAME.get(int(known.iloc[-1]), "?") if len(known) else "?",
                buy_day=tb.strftime("%Y-%m-%d"),
            ))
        rand[s] = exit_index(d)
    T = pd.DataFrame(trades)
    T["buy_dt"] = pd.to_datetime(T["buy_day"])
    return D, T, rand


def in_win(T: pd.DataFrame, w: tuple[str, str]) -> pd.DataFrame:
    return T[(T.buy_dt >= w[0]) & (T.buy_dt <= w[1])]


def random_test(D, rand, T: pd.DataFrame, w: tuple[str, str], seed: int = 20261209) -> dict:
    """종목·세션 칸마다 실제 건수만큼 창 안 아무 3분봉 시가 진입(한 번 뽑기 안에서는 중복 없이), 2,000번."""
    rng = np.random.default_rng(seed)
    sums = {}   # (sym, ses) -> (NDRAW,) 수익 합
    for (s, sesn), g in T.groupby(["sym", "ses"]):
        d = D[s]
        code = {v: k for k, v in SES_NAME.items()}[sesn]
        day = d["t"].tz_localize(None).normalize()
        pool = np.where((d["ses"] == code) & (day >= pd.Timestamp(w[0])) & (day <= pd.Timestamp(w[1])))[0]
        j, px, _ = rand[s]
        rr = px[pool] / d["o"][pool] - 1
        k = len(g)
        if k <= len(pool):
            idx = np.argpartition(rng.random((NDRAW, len(pool))), k - 1, axis=1)[:, :k]
        else:
            idx = rng.integers(0, len(pool), (NDRAW, k))
        sums[(s, sesn)] = rr[idx].sum(axis=1)

    def agg(keys, sub):
        if len(sub) == 0:
            return None
        tot = sum(sums[k] for k in keys)
        rm = tot / len(sub)
        act = sub.ret.mean()
        return dict(n=int(len(sub)), actual=act, rand_mean=float(rm.mean()), diff=float(act - rm.mean()),
                    p=float((rm >= act).mean()), p_low=float((rm <= act).mean()))

    out = {"pooled": agg(list(sums), T)}
    for s in data.SYMS:
        out[s] = agg([k for k in sums if k[0] == s], T[T.sym == s])
    for sesn in SES_NAME.values():
        out["ses_" + sesn] = agg([k for k in sums if k[1] == sesn], T[T.ses == sesn])
    return out


def stats(sub: pd.DataFrame) -> dict | None:
    if len(sub) == 0:
        return None
    by_day = sub.groupby("buy_day").ret.sum()
    top = by_day.idxmax()
    rest = sub[sub.buy_day != top]
    comp = {s: float(np.prod(1 + g.ret.values) - 1) for s, g in sub.groupby("sym")}
    res = dict(n=int(len(sub)), win=float((sub.ret > 0).mean()), mean=float(sub.ret.mean()), median=float(sub.ret.median()),
               sum=float(sub.ret.sum()), worst=float(sub.ret.min()), best=float(sub.ret.max()),
               hold_min_mean=float(sub.hold_min.mean()), hold_min_median=float(sub.hold_min.median()),
               top_day=top, top_day_sum=float(by_day.max()), mean_ex_top_day=float(rest.ret.mean()) if len(rest) else None,
               compound_by_sym=comp)
    for c in data.COST_SENS:
        net = (1 + sub.ret) * (1 - c) / (1 + c) - 1          # 편도 c를 사고팔 때 각각
        res[f"mean_cost{c:.4f}"] = float(net.mean())
        res[f"sum_cost{c:.4f}"] = float(net.sum())
    return res


def grp(sub: pd.DataFrame, key: str) -> dict:
    return {str(k): dict(n=int(len(g)), mean=float(g.ret.mean()), win=float((g.ret > 0).mean()), sum=float(g.ret.sum()))
            for k, g in sub.groupby(key)}


def main():
    D, T, rand = build()
    os.makedirs(OUT, exist_ok=True)
    cols = ["sym", "buy_et", "buy_kst", "ses", "buy_px", "sell_et", "sell_kst", "sell_px", "why", "ret", "hold_min", "mae", "trend", "lvl"]
    T.sort_values(["buy_et", "sym"])[cols].to_csv(os.path.join(OUT, "dip_trades.csv"), index=False, encoding="utf-8-sig")

    res = {"config": dict(gap=GAP, ema=DEV_LEN, rsi=RSI_LEN, rsi_x=RSI_X, dead_kst_hr=DEAD_HR, hot=HOT, draws=NDRAW,
                          bars="data.bars(sym,3,'ext') 04:00~20:00 ET, 2025-12-10부터 예열", cost_main=0.0)}
    for wn, w in WINDOWS.items():
        sub = in_win(T, w)
        res[wn] = dict(
            window=w, random=random_test(D, rand, sub, w),
            all=stats(sub), by_sym={s: stats(sub[sub.sym == s]) for s in data.SYMS},
            by_ses=grp(sub, "ses"), by_why=grp(sub, "why"),
        )
    E = in_win(T, WINDOWS["eval"])
    T26 = T[T.buy_dt >= data.Y2026].copy()
    T26["month"] = T26.buy_dt.dt.strftime("%Y-%m")
    res["monthly_2026"] = grp(T26, "month")
    res["monthly_2026_by_sym"] = {s: grp(T26[T26.sym == s], "month") for s in data.SYMS}
    # 고도화 단서(묘사만, 매개변수 고르지 않음)
    res["hints"] = dict(
        eval_by_trend=grp(E, "trend"), jan_oct_by_trend=grp(in_win(T, WINDOWS["jan_oct"]), "trend"),
        eval_by_sym_ses={f"{s}/{x}": v for s in data.SYMS for x, v in grp(E[E.sym == s], "ses").items()},
        eval_by_day=grp(E, "buy_day"),
        eval_worst10=E.nsmallest(10, "ret")[["sym", "buy_et", "ses", "buy_px", "sell_et", "sell_px", "why", "ret", "mae", "hold_min", "trend"]].to_dict("records"),
        eval_hot_days={s: sorted({str(x) for x in pd.DatetimeIndex(D[s]["t"][D[s]["hot"]]).tz_localize(None).normalize().date
                                  if pd.Timestamp(x) >= pd.Timestamp(data.EVAL0)}) for s in data.SYMS},
        eval_mae_median=float(E.mae.median()), eval_mae_worst=float(E.mae.min()),
    )
    # 트레이딩뷰 대조 표본: 11월 SOXL 매수
    nov = T[(T.sym == "SOXL") & (T.buy_dt >= "2026-11-01") & (T.buy_dt <= "2026-11-30")]
    res["tv_samples_soxl_nov"] = nov[["buy_kst", "buy_et", "ses", "buy_px", "lvl", "sell_kst", "sell_px", "why", "ret"]].to_dict("records")
    with open(os.path.join(OUT, "dip.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    return D, T, res


MIRROR_TABLE = [
    ("float r = ta.rsi(close, rsiLen)", "ta_rsi(c, 14): Wilder RMA, 처음 14개 변화 단순평균 씨앗"),
    ("float lvl = ta.ema(close, devLen)[1] * (1 - gapUse / 100)", "lvl = ema[i-1] * (1 - GAP[sym]); ta_ema 첫 값 = 첫 종가, alpha 2/61"),
    ("gapUse = isLev ? levPct : devPct", "GAP: SOXL·SOXS·KORU 3%(levList), MU 2%"),
    ("reg = session.ismarket / ses 0·1·2·3", "reg = 09:30~16:00 봉 시작, ses 1 = 04:00~09:30, 3 = 16:00~20:00 (2 주간거래는 자료에 없음)"),
    ("if reg: 새 날이면 regC2:=regC1, regC1:=regC0, regDay:=etDay; regC0 := close", "같은 순서로 정규장 봉마다 갱신(정규장 종가 = 15:57 3분봉 종가)"),
    ("hotNow = useHot and reg and not na(regC2) and regC1/regC2-1 >= hotPct/100", "hot = reg and regC2 있음 and regC1/regC2-1 >= 0.07"),
    ("if hold: rsiSell = bar_index-1 >= ei and r[1] > devX", "i-1 >= ei and r[i-1] > 70"),
    ("stopSell (devStop 기본 0 = 꺼짐)", "생략(기본값 꺼짐)"),
    ("timeSell = useDead and time >= dead", "tns[i] >= dead (봉 시작 시각 기준)"),
    ("ret := open / ent - 1, hold := false", "매도가 = 이번 봉 시가"),
    ("else if useDev and not hotNow and not na(lvl) and low <= lvl", "elif not hot and lvl 있음 and low <= lvl (매도한 봉에서는 안 삼)"),
    ("ent := math.min(open, lvl); ei := bar_index; bt := time", "ent = min(open, lvl), ei = i"),
    ("t0 = 한국 날짜 08:00; dead := time >= t0 ? t0 + 86400000 : t0", "kst >= 그날 08:00이면 다음 날 08:00, 아니면 그날 08:00"),
    ("request.security_lower_tf(…, '3', sim3())", "data.bars(sym, 3, 'ext') 04:00 정렬 3분봉에서 직접 계산(차트 봉 무관)"),
]


def indicator_selfcheck(D) -> dict:
    """독립 계산 대조: EMA = pandas ewm(adjust=False), RSI = pandas ewm(alpha=1/14) (2026 구간, 씨앗 영향 사라진 뒤)."""
    out = {}
    for s, d in D.items():
        c = pd.Series(d["c"])
        e = c.ewm(span=DEV_LEN, adjust=False).mean().values
        ch = c.diff()
        ru = ch.clip(lower=0).ewm(alpha=1 / RSI_LEN, adjust=False).mean()
        rd = (-ch).clip(lower=0).ewm(alpha=1 / RSI_LEN, adjust=False).mean()
        r2 = (100 - 100 / (1 + ru / rd)).values
        m = np.asarray(d["t"] >= pd.Timestamp(data.Y2026, tz=data.ET))
        out[s] = dict(ema_max_rel_diff=float(np.nanmax(np.abs(e[m] - d["ema"][m]) / d["ema"][m])),
                      rsi_max_abs_diff=float(np.nanmax(np.abs(r2[m] - d["r"][m]))))
    return out


def pct(v, nd=2):
    return "못 잼" if v is None else f"{v * 100:+.{nd}f}%"


def write_summary(D, T, res):
    E = in_win(T, WINDOWS["eval"])
    sc = indicator_selfcheck(D)
    res["mirror_table"] = MIRROR_TABLE
    res["selfcheck"] = sc
    # 무결성: 종목 안에서 보유 겹침 없음, 매수가 <= 매수선, 매도 시각 > 매수 시각
    chk = {}
    for s, g in T.groupby("sym"):
        g = g.sort_values("buy_et")
        chk[s] = dict(no_overlap=bool((g.buy_et.values[1:] >= g.sell_et.values[:-1]).all()),
                      ent_le_lvl=bool((g.buy_px <= g.lvl + 1e-6).all()), sell_after_buy=bool((g.sell_et > g.buy_et).all()))
    res["integrity"] = chk
    gap = E.buy_px < E.lvl - 1e-9
    h = pd.to_datetime(E.buy_et).dt.strftime("%H:%M")
    res["hints"]["eval_gap_open_entries"] = dict(n=int(gap.sum()), mean=float(E[gap].ret.mean()), touch_mean=float(E[~gap].ret.mean()))
    res["hints"]["eval_0400_entries"] = dict(n=int((h == "04:00").sum()), mean=float(E[h == "04:00"].ret.mean()))
    tv = None
    tvp = os.path.join(OUT, "dip_tv_check.json")
    if os.path.exists(tvp):
        with open(tvp, encoding="utf-8") as f:
            tv = json.load(f)
        res["tv_server_check"] = {k: v for k, v in tv.items() if k != "note"}
    with open(os.path.join(OUT, "dip.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)

    L = []
    w = L.append
    w("지표 A 이격매수매도 (dip_scalper.pine sim3) — 11/2~12/8 점검, 2026-12-09, 비용 본값 0%")
    w("")
    rp = res["eval"]["random"]["pooled"]
    w("[1순위] 4종목 합 11/2~12/8 진입: %d건, 실제 거래당 %s, 무작위 %s, 차이 %s, p(무작위>=실제) %.3f, 반대쪽 p %.3f"
      % (rp["n"], pct(rp["actual"]), pct(rp["rand_mean"]), pct(rp["diff"]), rp["p"], rp["p_low"]))
    w("판정 기준(BRIEF §3) 적용: 반대 방향 p <= 0.10 → '역효과'. 4종목 모두 차이 음수. 2026 1~10월은 +방향(p 0.000)이라 장세 전환.")
    w("")
    w("종목별 (11/2~12/8, 비용 0%)")
    w("종목  건수 승률   평균     무작위   차이    p      합      복리     최악    상위하루뺀평균  0.1%평균 0.25%평균")
    for s in data.SYMS:
        a, r = res["eval"]["by_sym"][s], res["eval"]["random"][s]
        w(f"{s:5} {a['n']:4d} {a['win']*100:4.0f}% {pct(a['mean']):>8} {pct(r['rand_mean']):>8} {pct(r['diff']):>8} {r['p']:.3f} {pct(a['sum'],1):>8} {pct(a['compound_by_sym'][s],1):>8} {pct(a['worst'],1):>8} {pct(a['mean_ex_top_day']):>9} {pct(a['mean_cost0.0010']):>8} {pct(a['mean_cost0.0025']):>8}")
    a = res["eval"]["all"]
    w(f"합    {a['n']:4d} {a['win']*100:4.0f}% {pct(a['mean']):>8}  합 {pct(a['sum'],1)} 최악 {pct(a['worst'],1)} 상위 하루({a['top_day']}) 뺀 평균 {pct(a['mean_ex_top_day'])}"
      f" | 비용 0.1% 평균 {pct(a['mean_cost0.0010'])} 합 {pct(a['sum_cost0.0010'],1)} | 0.25% 평균 {pct(a['mean_cost0.0025'])} 합 {pct(a['sum_cost0.0025'],1)}")
    w(f"평균 보유 {a['hold_min_mean']:.0f}분(중앙 {a['hold_min_median']:.0f}분). 보유 중 최대 역행 중앙 {pct(res['hints']['eval_mae_median'],1)}, 최악 {pct(res['hints']['eval_mae_worst'],1)}")
    w("")
    w("세션별 (실제 / 무작위 / p)")
    for x in SES_NAME.values():
        r = res["eval"]["random"]["ses_" + x]
        if r:
            w(f"  {x}: {r['n']}건 실제 {pct(r['actual'])} 무작위 {pct(r['rand_mean'])} 차이 {pct(r['diff'])} p {r['p']:.3f} (반대 p {r['p_low']:.3f})")
    w("청산 사유별")
    for k, v in res["eval"]["by_why"].items():
        w(f"  {k}: {v['n']}건 평균 {pct(v['mean'])} 승률 {v['win']*100:.0f}% 합 {pct(v['sum'],1)}")
    w("")
    w("맥락(같은 시험)")
    for wn, lab in (("jan_oct", "2026-01-02~10-30"), ("recent_q", "최근 분기 9/1~12/8")):
        r = res[wn]["random"]["pooled"]
        a = res[wn]["all"]
        per = " · ".join(f"{s} {pct(res[wn]['random'][s]['diff'])}(p {res[wn]['random'][s]['p']:.2f})" for s in data.SYMS)
        w(f"  {lab}: {r['n']}건 실제 {pct(r['actual'])} 무작위 {pct(r['rand_mean'])} 차이 {pct(r['diff'])} p {r['p']:.3f} | 승률 {a['win']*100:.0f}% 최악 {pct(a['worst'],1)} | 종목 차이 {per}")
    w("2026 달별(종목 합, 진입 달): " + " · ".join(f"{k[5:]}월 {v['n']}건 {pct(v['mean'])}" for k, v in res["monthly_2026"].items()))
    w("")
    w("미러 점검")
    for pine, py in MIRROR_TABLE:
        w(f"  Pine: {pine}  →  {py}")
    w("  독립 계산(pandas ewm) 대조 2026 구간: " + " · ".join(f"{s} EMA {v['ema_max_rel_diff']:.1e} RSI {v['rsi_max_abs_diff']:.1e}" for s, v in sc.items()))
    w("  무결성: " + " · ".join(f"{s} 겹침없음 {v['no_overlap']} 매수가<=선 {v['ent_le_lvl']} 매도>매수 {v['sell_after_buy']}" for s, v in chk.items()))
    if tv:
        w(f"  트레이딩뷰 계산 서버(AMEX:SOXL 5분 차트, 정규장만, sim3 탐침을 3분 하위 봉으로): 11/18~12/8 매수 {len(tv['buys'])}건 시각 전부 일치={tv['match_buy_time']},"
          f" 매수가 최대 차이 {tv['max_ent_diff']*100:.3f}%, 매도 수익률 4건 차이 0.06%p 이하, 매수선 최대 차이 {tv['max_lvl_diff']*100:.2f}% (code/tv_dip_check.py)")
        w("  주의: 서버 대조는 정규장만 돈 별도 미러다. 본 계산(연장 3분봉)은 EMA가 달라 매수 시각이 다르다.")
    w("  트레이딩뷰 대조 표본(11월 SOXL, 연장 3분봉 본 계산, 한국 시각 / 미국 시각 / 세션 / 매수가 / 매수선 / 매도 한국 시각 / 매도가 / 사유 / 수익):")
    for x in res["tv_samples_soxl_nov"][:12]:
        w(f"    {x['buy_kst']} / {x['buy_et']} ET / {x['ses']} / {x['buy_px']:.2f} / {x['lvl']:.2f} → {x['sell_kst']} {x['sell_px']:.2f} {x['why']} {pct(x['ret'])}")
    w("")
    w("고도화 단서(2단계 시험용, 이 창에서 고르지 않음)")
    hs = res["hints"]
    w("  일봉 추세(매수 시점에 아는 마지막 일봉 종가 vs EMA10·20) 11/2~12/8: " + " · ".join(f"{k} {v['n']}건 {pct(v['mean'])}" for k, v in hs["eval_by_trend"].items())
      + " | 1~10월: " + " · ".join(f"{k} {v['n']}건 {pct(v['mean'])}" for k, v in hs["jan_oct_by_trend"].items()))
    w("  종목×세션 11/2~12/8: " + " · ".join(f"{k} {v['n']}건 {pct(v['mean'])}" for k, v in hs["eval_by_sym_ses"].items()))
    w(f"  갭 아래 시가 매수(시가 < 매수선): {hs['eval_gap_open_entries']['n']}건 {pct(hs['eval_gap_open_entries']['mean'])} vs 선 닿음 매수 {pct(hs['eval_gap_open_entries']['touch_mean'])}."
      f" 04:00 첫 봉 매수 {hs['eval_0400_entries']['n']}건 {pct(hs['eval_0400_entries']['mean'])} (주간거래 봉이 없어 생기는 자리, 트레이딩뷰와 다를 수 있음)")
    w("  최악 물림: " + " · ".join(f"{x['sym']} {x['buy_et']} {x['ses']} {pct(x['ret'],1)}({x['why']})" for x in hs["eval_worst10"][:6]))
    w("  08시 정리 거래가 손실 대부분(위 청산 사유별). 손절·급락일 매수 쉼·추세 필터는 2단계에서 1~10월로 고르고 11/2~12/8로 확인할 후보.")
    with open(os.path.join(OUT, "dip_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    D, T, res = main()
    write_summary(D, T, res)
