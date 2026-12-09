"""지표 C '추세 5단계'(trend_zones/trend_5zone.pine) 11월 이후 점검 (2026-12-09, BRIEF.md 사전 등록 그대로).

미러: trend_zones/code/pine_port.py에서 출발해 현재 Pine 정의로 고쳤다.
  - z = (ln C − SMA20(ln C)) / (표본 표준편차20(일 로그수익) × k), k = √((N−1)(2N−1)/(6N))  (pine_port의 60일 전 한 점 기준은 옛 정의)
  - RSI14 = Pine ta.rsi(RMA, 첫 14개 평균으로 시작), 단계 = RSI≥70 +2, ≤30 −2, z≥0.5 +1, z≤−0.5 −1, 사이 0
  - bar_index < 129는 계산 안 함(bar_index = data.daily의 2024-06-03부터 센 순번; 2026에는 모두 계산됨)
  - SOXX 주간 경고: 새 주 첫 거래일의 직전 거래일 종가 SOXX < SMA20(SOXX)면 그 주 경고
시점: t일 종가 단계는 t+1일 화면에 보인다. fwd_h = O[t+1+h]/O[t+1] − 1 (h=1,5), 창 끝을 넘는 h는 뺀다.
비용 본값 0%(민감도 편도 0.1%·0.25%는 보조 '보유 규칙'에만).
실행: PYTHONIOENCODING=utf-8 py data/derived/analysis/indicator_review_20261209/code/eval_trend5.py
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

N, TH, RL, HI, LO, WARN_LEN, MIN_BAR = 20, 0.5, 14, 70.0, 30.0, 20, 129
HS = (1, 5)
MIN_SHIFT = 5
RNG = np.random.default_rng(20261209)
NAMES = {2: "극상방", 1: "상방", 0: "애매", -1: "하방", -2: "극하방"}


# ── 계산(Pine 이식) ───────────────────────────────────────
def pine_rma(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    start = None
    for i in range(len(x)):
        if not np.isfinite(x[i]):
            continue
        if start is None:
            start = i
        k = i - start
        if k == n - 1:
            out[i] = np.mean(x[start:i + 1])
        elif k >= n:
            out[i] = out[i - 1] + (x[i] - out[i - 1]) / n
    return out


def pine_rsi(c: np.ndarray, n: int = RL) -> np.ndarray:
    d = np.r_[np.nan, np.diff(c)]
    up = pine_rma(np.where(np.isfinite(d), np.maximum(d, 0), np.nan), n)
    dn = pine_rma(np.where(np.isfinite(d), np.maximum(-d, 0), np.nan), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(dn == 0, 100.0, np.where(up == 0, 0.0, 100 - 100 / (1 + up / dn)))
    return np.where(np.isfinite(up) & np.isfinite(dn), r, np.nan)


def zone_calc(c: np.ndarray):
    lc = np.log(c)
    lr = np.r_[np.nan, np.diff(lc)]
    sd = pd.Series(lr).rolling(N, min_periods=N).std(ddof=1).to_numpy()
    k = np.sqrt((N - 1.0) * (2.0 * N - 1.0) / (6.0 * N))
    z = (lc - pd.Series(lc).rolling(N, min_periods=N).mean().to_numpy()) / (sd * k)
    r = pine_rsi(c)
    zn = np.select([r >= HI, r <= LO, z >= TH, z <= -TH], [2, -2, 1, -1], 0).astype(float)
    ok = np.isfinite(z) & np.isfinite(r) & (np.arange(len(c)) >= MIN_BAR)
    return np.where(ok, zn, np.nan), r, z


def ema(x: np.ndarray, n: int) -> np.ndarray:
    """Pine ta.ema: 첫 값은 첫 n개 SMA, 그 뒤 alpha = 2/(n+1)."""
    out = np.full(len(x), np.nan)
    a = 2.0 / (n + 1)
    out[n - 1] = np.mean(x[:n])
    for i in range(n, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def e_state(c: np.ndarray) -> np.ndarray:
    """경고·대피 지표 일봉 상태(soxl_lines.pine core(), 띠 0%, 종가 확인): True = 보유, False = 대피. 첫 봉부터 보유로 시작."""
    ea, eb = ema(c, 10), ema(c, 20)
    w, rr = np.fmin(ea, eb), np.fmax(ea, eb)
    st = np.ones(len(c), bool)
    pos = True
    for i in range(len(c)):
        if pos:
            if np.isfinite(w[i]) and c[i] < w[i]:
                pos = False
        elif np.isfinite(rr[i]) and c[i] > rr[i]:
            pos = True
        st[i] = pos
    return st


def soxx_warn():
    """주별 경고: 새 주 첫 거래일의 직전 거래일 종가 < SMA20 → 그 주 내내 경고. 반환 = 날짜별 경고(그 날짜가 든 주)."""
    s = D.daily("SOXX")
    c = s["Close"].to_numpy(float)
    below = c < pd.Series(c).rolling(WARN_LEN, min_periods=WARN_LEN).mean().to_numpy()
    below = np.where(np.isfinite(pd.Series(c).rolling(WARN_LEN, min_periods=WARN_LEN).mean().to_numpy()), below, False)
    wk = (s.index - pd.to_timedelta(s.index.dayofweek, unit="D")).normalize()
    warn = np.zeros(len(s), bool)
    cur = False
    for i in range(len(s)):
        if i > 0 and wk[i] != wk[i - 1]:
            cur = bool(below[i - 1])
        warn[i] = cur
    return pd.DataFrame({"soxx_close": c, "soxx_below": below, "week": wk, "warn": warn}, index=s.index)


# ── 표 만들기 ─────────────────────────────────────────────
def build():
    W = soxx_warn()
    frames = []
    for s in D.SYMS:
        d = D.daily(s)
        c, o = d["Close"].to_numpy(float), d["Open"].to_numpy(float)
        zn, r, z = zone_calc(c)
        st = e_state(c)
        n = len(d)
        f = pd.DataFrame({"date": d.index, "sym": s, "close": c, "rsi": r, "z": z, "zone": zn, "e_hold": st,
                          "bar_index": np.arange(n)})
        idx = np.arange(n)
        f["t1"] = pd.Series(d.index).shift(-1).values  # t+1 날짜(화면에 보이는 날)
        f["o_t1"] = np.r_[o[1:], np.nan]
        for h in HS:
            j = idx + 1 + h
            f[f"fwd{h}"] = np.where(j < n, o[np.minimum(j, n - 1)] / f["o_t1"].to_numpy() - 1, np.nan)
            f[f"end{h}"] = pd.Series(d.index).shift(-(1 + h)).values  # fwd가 끝나는 날
        # 보유 규칙용 t+1 시가 → t+2 시가(마지막은 그날 종가)
        f["o_t2"] = np.r_[o[2:], np.nan, np.nan]
        f["c_t1"] = np.r_[c[1:], np.nan]
        frames.append(f)
    T = pd.concat(frames, ignore_index=True)
    T["warn_t1"] = T["t1"].map(W["warn"])  # t+1이 든 주의 SOXX 경고(그날 화면 위 띠)
    return T, W


def window(T, a, b, h=None):
    """t+1이 [a,b]에 드는 행. h를 주면 fwd_h가 창 끝 b를 넘지 않는 행만."""
    m = (T["t1"] >= pd.Timestamp(a)) & (T["t1"] <= pd.Timestamp(b)) & T["zone"].notna()
    if h is not None:
        m &= T[f"end{h}"].notna() & (T[f"end{h}"] <= pd.Timestamp(b))
    return T[m]


def diff_stats(z, f):
    up, dn = f[z >= 1], f[z <= -1]
    if len(up) == 0 or len(dn) == 0:
        return np.nan, len(up), len(dn), (up.mean() if len(up) else np.nan), (dn.mean() if len(dn) else np.nan)
    return up.mean() - dn.mean(), len(up), len(dn), up.mean(), dn.mean()


def shift_sums(z, f):
    """원형 이동 s = MIN_SHIFT..n−MIN_SHIFT 각각의 (상방 합, 상방 수, 하방 합, 하방 수)."""
    n = len(z)
    shifts = list(range(MIN_SHIFT, n - MIN_SHIFT + 1))
    out = []
    for s in shifts:
        zz = np.roll(z, s)
        out.append((f[zz >= 1].sum(), (zz >= 1).sum(), f[zz <= -1].sum(), (zz <= -1).sum()))
    return np.array(out, float), shifts


def placebo(T, a, b, h, syms=D.SYMS, max_enum=200_000, draws=2000):
    """실제 차이와 위약 분포. 종목마다 독립 원형 이동, 가능한 조합 전부(너무 많으면 2,000번 뽑기). 같은 이동 공통도 함께."""
    W_ = window(T, a, b, h)
    W_ = W_[W_["sym"].isin(syms)]
    act_u = act_un = act_d = act_dn = 0.0
    per = []
    for s in syms:
        g = W_[W_["sym"] == s].sort_values("date")
        z, f = g["zone"].to_numpy(), g[f"fwd{h}"].to_numpy()
        act_u += f[z >= 1].sum(); act_un += (z >= 1).sum(); act_d += f[z <= -1].sum(); act_dn += (z <= -1).sum()
        sums, shifts = shift_sums(z, f)
        per.append((s, z, f, sums, shifts))
    actual = act_u / act_un - act_d / act_dn if act_un and act_dn else np.nan
    sizes = [len(p[4]) for p in per]
    total = int(np.prod(sizes)) if all(sizes) else 0
    if total == 0:
        return dict(actual=actual, n_placebo=0, p=None, mode="없음")
    if total <= max_enum:
        grids = np.array(list(itertools.product(*[range(k) for k in sizes])))
        mode = f"전부 {total:,}조합"
    else:
        grids = np.stack([RNG.integers(0, k, draws) for k in sizes], axis=1)
        mode = f"무작위 {draws:,}번(전체 {total:,}조합)"
    acc = np.zeros((len(grids), 4))
    for j, p in enumerate(per):
        acc += p[3][grids[:, j]]
    with np.errstate(invalid="ignore", divide="ignore"):
        pl = acc[:, 0] / acc[:, 1] - acc[:, 2] / acc[:, 3]
    ok = np.isfinite(pl)
    if not np.isfinite(actual) or ok.sum() == 0:
        return dict(actual=None, n_up=int(act_un), n_dn=int(act_dn),
                    mean_up=float(act_u / act_un) if act_un else None, mean_dn=float(act_d / act_dn) if act_dn else None,
                    n_placebo=int(ok.sum()), p=None, p_low=None, placebo_mean=None, placebo_p05=None, placebo_p95=None,
                    mode=f"못 잼: 상방 {int(act_un)}건·하방 {int(act_dn)}건(한쪽이 0이면 차이 정의 안 됨)", same_shift=None, rows=int(len(W_)))
    # 같은 이동 공통(모든 종목 같은 s, 창 길이가 같을 때만)
    same = None
    if len(set(sizes)) == 1:
        a4 = sum(p[3] for p in per)
        with np.errstate(invalid="ignore", divide="ignore"):
            ps = a4[:, 0] / a4[:, 1] - a4[:, 2] / a4[:, 3]
        oks = np.isfinite(ps)
        same = dict(n=int(oks.sum()), mean=float(ps[oks].mean()), p=float((ps[oks] >= actual).mean()))
    return dict(actual=float(actual), n_up=int(act_un), n_dn=int(act_dn),
                mean_up=float(act_u / act_un) if act_un else None, mean_dn=float(act_d / act_dn) if act_dn else None,
                n_placebo=int(ok.sum()), n_placebo_undefined=int((~ok).sum()), placebo_mean=float(pl[ok].mean()),
                placebo_p05=float(np.percentile(pl[ok], 5)), placebo_p95=float(np.percentile(pl[ok], 95)),
                p=float((pl[ok] >= actual).mean()), p_low=float((pl[ok] <= actual).mean()), mode=mode,
                same_shift=same, rows=int(len(W_)))


def zone_table(T, a, b):
    rows = {}
    for zv in (2, 1, 0, -1, -2):
        r = {}
        for h in HS:
            W_ = window(T, a, b, h)
            g = W_[W_["zone"] == zv][f"fwd{h}"]
            r[f"n{h}"] = int(len(g)); r[f"mean{h}"] = float(g.mean()) if len(g) else None
            r[f"hit{h}"] = float((g > 0).mean()) if len(g) else None
            r[f"by_sym{h}"] = {s: (int(len(x)), float(x.mean()) if len(x) else None)
                               for s, x in ((s, W_[(W_["zone"] == zv) & (W_["sym"] == s)][f"fwd{h}"]) for s in D.SYMS)}
        rows[NAMES[zv]] = r
    return rows


# ── 보조: '+1 이상일 때만 보유' ───────────────────────────
def hold_rule(T, a, b, sym, cost=0.0):
    """t+1 시가 진입·청산(zone[t] ≥ 1이면 그 날 보유). 하루 수익 = O[t+2]/O[t+1] − 1, 창 마지막 날은 그날 종가까지."""
    g = T[(T["sym"] == sym) & (T["t1"] >= pd.Timestamp(a)) & (T["t1"] <= pd.Timestamp(b))].sort_values("date")
    last = g["t1"] == g["t1"].max()
    r = np.where(last, g["c_t1"] / g["o_t1"] - 1, g["o_t2"] / g["o_t1"] - 1)
    pos = (g["zone"].to_numpy() >= 1).astype(float)
    trades = np.abs(np.diff(np.r_[0.0, pos, 0.0]))  # 진입·청산 횟수(창 끝 청산 포함)
    cost_log = np.log(1 - cost) * trades.sum()
    lr_rule = np.log1p(pos * r).sum() + cost_log
    lr_bh = np.log1p(r).sum()
    w = pos.mean()
    lr_const = np.log1p(w * r).sum()

    def mdd(rets):
        eq = np.r_[1.0, np.cumprod(1 + rets)]
        return float((eq / np.maximum.accumulate(eq) - 1).min())
    # 위약: 같은 창에서 보유 경로를 원형 이동(5일 이상 전부)
    n = len(pos)
    pl = [np.log1p(np.roll(pos, s) * r).sum() - lr_const for s in range(MIN_SHIFT, n - MIN_SHIFT + 1)]
    tv = lr_rule - (cost_log if cost else 0) - lr_const
    return dict(days=int(n), hold_days=int(pos.sum()), avg_weight=float(w), n_switch=int(trades.sum()),
                rule_ret=float(np.expm1(lr_rule)), bh_ret=float(np.expm1(lr_bh)), const_ret=float(np.expm1(lr_const)),
                timing_value_log=float(lr_rule - lr_const), timing_value_gross_log=float(tv),
                rule_mdd=mdd(pos * r), bh_mdd=mdd(r),
                worst_day_rule=float((pos * r).min()), placebo_n=len(pl),
                placebo_p=float(np.mean(np.array(pl) >= tv)) if pl else None)


# ── 보조: SOXX 주간 경고 ─────────────────────────────────
def warn_weeks(W, a, b):
    """경고 켜진 주 대 꺼진 주: 4종목 주간 수익 = 그 주 첫 정규장 시가 → 다음 주 첫 시가(창 마지막 주는 b 종가)."""
    m = (W.index >= pd.Timestamp(a)) & (W.index <= pd.Timestamp(b))
    weeks = W[m].groupby("week").agg(first=("warn", lambda x: x.index[0]), warn=("warn", "first"))
    out = []
    for wk, row in weeks.iterrows():
        rec = {"week": str(wk.date()), "warn": bool(row["warn"])}
        for s in D.SYMS:
            d = D.daily(s)
            o0 = d["Open"].loc[row["first"]]
            nxt = d.index[(d.index > row["first"]) & ((d.index - pd.to_timedelta(d.index.dayofweek, unit="D")).normalize() > wk)]
            nxt = nxt[nxt <= pd.Timestamp(b)]
            if len(nxt):
                p1 = d["Open"].loc[nxt[0]]
            else:
                p1 = d["Close"].loc[d.index[d.index <= pd.Timestamp(b)][-1]]
            rec[s] = float(p1 / o0 - 1)
        rec["avg4"] = float(np.mean([rec[s] for s in D.SYMS]))
        out.append(rec)
    df = pd.DataFrame(out)
    summ = {}
    for flag in (True, False):
        g = df[df["warn"] == flag]
        summ["켜짐" if flag else "꺼짐"] = dict(weeks=int(len(g)), avg4=float(g["avg4"].mean()) if len(g) else None,
                                              **{s: float(g[s].mean()) if len(g) else None for s in D.SYMS})
    return df, summ


# ── 통합: 경고·대피 상태와의 교차 ────────────────────────
def cross_e(T, a, b):
    W1 = window(T, a, b)
    ct = pd.crosstab(W1["zone"].map(NAMES), W1["e_hold"].map({True: "보유", False: "대피"}))
    res = {"crosstab": ct.to_dict(), "agree_note": None}
    within = {}
    for h in HS:
        Wh = window(T, a, b, h)
        for stv, nm in ((True, "보유"), (False, "대피")):
            g = Wh[Wh["e_hold"] == stv]
            tab = {}
            for zv in (2, 1, 0, -1, -2):
                x = g[g["zone"] == zv][f"fwd{h}"]
                tab[NAMES[zv]] = (int(len(x)), float(x.mean()) if len(x) else None)
            dd = diff_stats(g["zone"].to_numpy(), g[f"fwd{h}"].to_numpy())
            within[f"{nm}_h{h}"] = dict(zones=tab, diff=None if np.isnan(dd[0]) else float(dd[0]), n_up=dd[1], n_dn=dd[2],
                                        mean_all=float(g[f"fwd{h}"].mean()) if len(g) else None, n=int(len(g)))
        # 층별 차이(같은 상태 안 상방−하방)의 위약: 상태는 고정, 단계만 종목별 원형 이동(같은 이동 공통, 전부)
        strat_act = strat(Wh, h)
        pl = []
        n = Wh.groupby("sym").size().min()
        for s in range(MIN_SHIFT, n - MIN_SHIFT + 1):
            sh = Wh.copy()
            sh["zone"] = sh.groupby("sym")["zone"].transform(lambda x: np.roll(x.to_numpy(), s))
            v = strat(sh, h)
            if np.isfinite(v):
                pl.append(v)
        within[f"층별차이_h{h}"] = dict(actual=None if not np.isfinite(strat_act) else float(strat_act), placebo_n=len(pl),
                                     placebo_mean=float(np.mean(pl)) if pl else None,
                                     p=float(np.mean(np.array(pl) >= strat_act)) if pl and np.isfinite(strat_act) else None)
    res["within"] = within
    # 상태만으로의 차이(보유 − 대피)
    for h in HS:
        Wh = window(T, a, b, h)
        res[f"state_diff_h{h}"] = float(Wh[Wh["e_hold"]][f"fwd{h}"].mean() - Wh[~Wh["e_hold"]][f"fwd{h}"].mean())
    return res


def strat(Wh, h):
    """상태(보유·대피)별 상방−하방 차이를 양쪽 건수(작은 쪽) 가중 평균. 한 층이라도 정의 안 되면 그 층은 뺀다."""
    vals, wts = [], []
    for stv in (True, False):
        g = Wh[Wh["e_hold"] == stv]
        d, nu, nd, _, _ = diff_stats(g["zone"].to_numpy(), g[f"fwd{h}"].to_numpy())
        if np.isfinite(d):
            vals.append(d); wts.append(min(nu, nd))
    return float(np.average(vals, weights=wts)) if vals else np.nan


def monthly(T):
    out = {}
    for mth in range(1, 13):
        a = pd.Timestamp(2026, mth, 1)
        b = (a + pd.offsets.MonthEnd(0))
        rec = {}
        for h in HS:
            # 달별은 fwd가 다음 달로 넘어가도 자료 끝(12/08)까지는 쓴다(달 끝에서 자르면 h=5 건수가 크게 준다)
            W_ = window(T, a, b, None)
            W_ = W_[W_[f"fwd{h}"].notna()]
            d, nu, nd, mu, md = diff_stats(W_["zone"].to_numpy(), W_[f"fwd{h}"].to_numpy())
            rec[f"h{h}"] = dict(diff=None if np.isnan(d) else float(d), n_up=nu, n_dn=nd, n=int(len(W_)))
        out[f"2026-{mth:02d}"] = rec
    return out


def pct(x, nd=2):
    return "못 잼" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x * 100:+.{nd}f}%"


def main():
    T, W = build()
    os.makedirs(D.OUT, exist_ok=True)
    res = {"정의": dict(N=N, th=TH, rsi=RL, hi=HI, lo=LO, warn_len=WARN_LEN, min_bar=MIN_BAR, min_shift=MIN_SHIFT, cost="0%"),
           "창": dict(main=(D.EVAL0, D.EVAL1), ctx_1_10=("2026-01-02", "2026-10-30"), recent_q=(D.RECENT_Q, D.EVAL1))}

    # 미러 점검: 2026 첫 날 bar_index, 단계 계산 누락
    chk = {}
    for s in D.SYMS + ["SOXX"]:
        d = D.daily(s)
        i26 = int((d.index < pd.Timestamp("2026-01-02")).sum())
        chk[s] = dict(first_daily=str(d.index[0].date()), bar_index_2026_01_02=i26)
    res["mirror"] = chk
    res["zone_na_2026"] = int(T[(T["date"] >= "2026-01-02")]["zone"].isna().sum())

    # 트레이딩뷰 대조 표본: 창 안 몇 날의 RSI·z·단계
    samp_days = ["2026-11-03", "2026-11-14", "2026-11-20", "2026-12-01", "2026-12-08"]
    samp = T[T["date"].isin(pd.to_datetime(samp_days))][["date", "sym", "close", "rsi", "z", "zone"]]
    res["tv_sample"] = [dict(date=str(r.date.date()), sym=r.sym, close=round(r.close, 2), rsi=round(r.rsi, 2), z=round(r.z, 3),
                             zone=int(r.zone)) for r in samp.itertuples()]
    ws = W[(W.index >= "2026-10-26")]
    res["soxx_warn_weeks_sample"] = {str(k.date()): bool(v) for k, v in ws.groupby("week")["warn"].first().items()}

    # 1순위
    a, b = D.EVAL0, D.EVAL1
    prim = {}
    for h in HS:
        prim[f"h{h}"] = {"pooled": placebo(T, a, b, h)}
        for s in D.SYMS:
            prim[f"h{h}"][s] = placebo(T, a, b, h, syms=[s])
    res["primary"] = prim
    res["zone_table_main"] = zone_table(T, a, b)

    # 맥락
    ctx = {}
    for nm, (ca, cb) in {"ctx_1_10": ("2026-01-02", "2026-10-30"), "recent_q": (D.RECENT_Q, D.EVAL1)}.items():
        ctx[nm] = {f"h{h}": {"pooled": placebo(T, ca, cb, h), **{s: placebo(T, ca, cb, h, syms=[s]) for s in D.SYMS}} for h in HS}
        ctx[nm]["zone_table"] = zone_table(T, ca, cb)
    res["context"] = ctx
    res["monthly_2026"] = monthly(T)

    # 보유 규칙
    hr = {}
    for nm, (ca, cb) in {"main": (a, b), "ctx_1_10": ("2026-01-02", "2026-10-30"), "recent_q": (D.RECENT_Q, D.EVAL1)}.items():
        hr[nm] = {s: {f"cost{c}": hold_rule(T, ca, cb, s, c) for c in (0.0,) + D.COST_SENS} for s in D.SYMS}
    res["hold_rule"] = hr

    # SOXX 경고 주
    wk_main, ws_main = warn_weeks(W, a, b)
    wk_ctx, ws_ctx = warn_weeks(W, "2026-01-02", "2026-10-30")
    res["warn_weeks"] = dict(main=dict(weeks=wk_main.to_dict("records"), summary=ws_main),
                             ctx_1_10=dict(summary=ws_ctx, n_weeks=int(len(wk_ctx))))

    # 통합
    res["cross_e"] = dict(main=cross_e(T, a, b), ctx_1_10=cross_e(T, "2026-01-02", "2026-10-30"))

    # CSV(2026 행)
    out = T[T["date"] >= "2026-01-02"][["date", "sym", "rsi", "z", "zone", "fwd1", "fwd5", "warn_t1", "e_hold", "t1"]].copy()
    out["zone_name"] = out["zone"].map(NAMES)
    out["in_main_window"] = (out["t1"] >= pd.Timestamp(a)) & (out["t1"] <= pd.Timestamp(b))
    out.to_csv(os.path.join(D.OUT, "trend5_zones.csv"), index=False, encoding="utf-8-sig", float_format="%.6g")
    with open(os.path.join(D.OUT, "trend5.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    # 요약
    L = ["추세 5단계(C) 11/2~12/8 점검 — 비용 0%, t일 종가 단계 → t+1 시가부터 fwd", ""]
    for h in HS:
        p = prim[f"h{h}"]["pooled"]
        L.append(f"[1순위 h={h}] 4종목 합: 상방쪽 {p['n_up']}건 {pct(p['mean_up'])} / 하방쪽 {p['n_dn']}건 {pct(p['mean_dn'])} → 차이 {pct(p['actual'])}"
                 f" | 위약 평균 {pct(p['placebo_mean'])} (5~95% {pct(p['placebo_p05'])}~{pct(p['placebo_p95'])}), p={p['p']:.3f}, 반대쪽 p={p['p_low']:.3f}, {p['mode']}")
        if p["same_shift"]:
            L.append(f"     같은 이동 공통 {p['same_shift']['n']}개: 평균 {pct(p['same_shift']['mean'])}, p={p['same_shift']['p']:.3f}")
        for s in D.SYMS:
            q = prim[f"h{h}"][s]
            ps = "못 잼" if q.get("p") is None else f"{q['p']:.3f}"
            L.append(f"     {s:<5} 상방 {q.get('n_up', 0)}건 {pct(q.get('mean_up'))} 하방 {q.get('n_dn', 0)}건 {pct(q.get('mean_dn'))} 차이 {pct(q.get('actual'))}"
                     f" p={ps} (위약 {q.get('n_placebo', 0)}개)")
    L.append("")
    L.append("[단계별 표, 4종목 합, 11/2~12/8]")
    for k, r in res["zone_table_main"].items():
        L.append(f"  {k:<4} h1 {r['n1']:>3}건 {pct(r['mean1'])} (양수 {pct(r['hit1'], 0) if r['hit1'] is not None else '못 잼'})"
                 f" | h5 {r['n5']:>3}건 {pct(r['mean5'])}")
    for nm in ("ctx_1_10", "recent_q"):
        L.append("")
        L.append(f"[맥락 {nm} {res['창'][nm]}]")
        for h in HS:
            p = ctx[nm][f"h{h}"]["pooled"]
            per = " ".join(f"{s} {pct(ctx[nm][f'h{h}'][s].get('actual'))}" for s in D.SYMS)
            L.append(f"  h{h}: 차이 {pct(p['actual'])} (상방 {p['n_up']} 하방 {p['n_dn']}) p={p['p']:.3f} {p['mode']} | {per}")
    L.append("")
    L.append("[2026 달별 상방−하방 차이, 4종목 합]  h1 / h5")
    for m, r in res["monthly_2026"].items():
        L.append(f"  {m}: {pct(r['h1']['diff'])} (상{r['h1']['n_up']}/하{r['h1']['n_dn']}) / {pct(r['h5']['diff'])}")
    L.append("")
    L.append("[보조: +1 이상일 때만 보유, 비용 0% — 규칙 / 그냥 보유 / 시점 값(로그) / MDD 규칙·보유 / 위약 p]")
    for nm in ("main", "recent_q", "ctx_1_10"):
        L.append(f"  {nm}")
        for s in D.SYMS:
            x = hr[nm][s]["cost0.0"]
            x1, x2 = hr[nm][s]["cost0.001"], hr[nm][s]["cost0.0025"]
            L.append(f"    {s:<5} 보유일 {x['hold_days']}/{x['days']} 규칙 {pct(x['rule_ret'], 1)} 보유 {pct(x['bh_ret'], 1)} 시점값 {x['timing_value_log']:+.3f}"
                     f" MDD {pct(x['rule_mdd'], 1)}/{pct(x['bh_mdd'], 1)} p={x['placebo_p']:.2f} | 비용0.1% {pct(x1['rule_ret'], 1)} 0.25% {pct(x2['rule_ret'], 1)} (매매 {x['n_switch']}번)")
    L.append("")
    L.append("[보조: SOXX 주간 경고 — 4종목 평균 주간 수익(첫 시가→다음 주 첫 시가)]")
    for nm, sm in (("11/2~12/8", ws_main), ("1~10월", ws_ctx)):
        L.append(f"  {nm}: " + " | ".join(f"{k} {v['weeks']}주 {pct(v['avg4'])}" for k, v in sm.items()))
    L.append("  11/2~12/8 주별: " + ", ".join(f"{r['week']}{'경고' if r['warn'] else ''} {pct(r['avg4'], 1)}" for r in wk_main.to_dict('records')))
    L.append("")
    L.append("[통합: 경고·대피 일봉 상태 × 5단계 (11/2~12/8 t행, 4종목)]")
    ce = res["cross_e"]["main"]
    ct = pd.DataFrame(ce["crosstab"]).fillna(0).astype(int)
    for line in ct.to_string().splitlines():
        L.append("  " + line)
    for h in HS:
        for nm in ("보유", "대피"):
            x = ce["within"][f"{nm}_h{h}"]
            z = " ".join(f"{k}:{v[0]}건 {pct(v[1], 1)}" for k, v in x["zones"].items() if v[0])
            L.append(f"  {nm} h{h}: 전체 {x['n']}건 {pct(x['mean_all'])}, 상방−하방 {pct(x['diff'])} | {z}")
        sd = ce["within"][f"층별차이_h{h}"]
        L.append(f"  층별(상태 고정) 상방−하방 h{h}: {pct(sd['actual'])}, 위약 {sd['placebo_n']}개 평균 {pct(sd['placebo_mean'])}, p={'못 잼' if sd['p'] is None else round(sd['p'], 3)}"
                 f" | 상태만 보유−대피 {pct(ce[f'state_diff_h{h}'])}")
    ce2 = res["cross_e"]["ctx_1_10"]
    L.append("  (1~10월 교차표)")
    for line in pd.DataFrame(ce2["crosstab"]).fillna(0).astype(int).to_string().splitlines():
        L.append("    " + line)
    for h in HS:
        for nm in ("보유", "대피"):
            x = ce2["within"][f"{nm}_h{h}"]
            z = " ".join(f"{k}:{v[0]}건 {pct(v[1], 2)}" for k, v in x["zones"].items() if v[0])
            L.append(f"  (1~10월) {nm} h{h}: 전체 {x['n']}건 {pct(x['mean_all'])} | {z}")
    for h in HS:
        sd = ce2["within"][f"층별차이_h{h}"]
        L.append(f"  (1~10월) 층별 h{h}: {pct(sd['actual'])} p={'못 잼' if sd['p'] is None else round(sd['p'], 3)} | 보유층 {pct(ce2['within'][f'보유_h{h}']['diff'])} 대피층 {pct(ce2['within'][f'대피_h{h}']['diff'])} | 상태만 {pct(ce2[f'state_diff_h{h}'])}")
    L.append("")
    L.append("[트레이딩뷰 대조 표본(정규장 일봉 종가 기준)]")
    for r in res["tv_sample"]:
        L.append(f"  {r['date']} {r['sym']:<5} 종가 {r['close']} RSI14 {r['rsi']} z {r['z']:+.3f} 단계 {NAMES[r['zone']]}")
    L.append("  SOXX 경고 주: " + ", ".join(f"{k}{'경고' if v else '-'}" for k, v in res["soxx_warn_weeks_sample"].items()))
    L.append(f"  미러: 2026-01-02 bar_index {chk['SOXL']['bar_index_2026_01_02']} ≥ 129, 2026 단계 결측 {res['zone_na_2026']}건")
    txt = "\n".join(L)
    with open(os.path.join(D.OUT, "trend5_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
