"""A2 이격매수매도 고도화 — 격자 36개 (BRIEF2.md 'A2', 2026-12-09 사전 등록 그대로).

출발 = eval_dip.py의 sim3() 미러(트레이딩뷰 서버 정규장 대조 5/5, 독립 재현 129/129). 그 매매 기계에 네 축을 옵션으로 얹는다.
- S 세션: 전체 / 정규장 매수 끔(프리·애프터만)
- T 추세 걸개: 없음 / 종목 자신의 E 상태 = 보유 / 시장 방향(롱 3종목 = SOXX E 보유, SOXS = SOXX E 대피)
  E 상태 = eval_exitband.daily_state()(일봉 EMA10·20, 띠 0, 종가 확인)의 state_after_close.
  판단 시점: 프리(04:00~09:30)·정규 = 직전 정규장 종가 뒤 상태(그날 시가에 적용되는 상태), 애프터 = 그날 종가 뒤 상태.
- X 손절: 없음 / 5% / 10% — Pine devStop과 같게 '직전 봉 종가 <= 매수가×(1−x)면 이번 봉 시가 매도', 매수 다음 봉부터.
- C 급락 쉼: 없음 / 전날 정규장 종가 수익(3분봉 정규장 마지막 종가끼리) <= −7%면 그 ET 날짜 프리·정규·애프터 매수 쉼.
걸개는 매수만 막는다(보유·매도 규칙은 그대로). 비용 본값 0%, 편도 0.1%·0.25%는 민감도만.
선택: SEL(2026-01-02~10-30) 4종목 거래 수익 합(0%). 같으면 무작위 대비 거래당 초과가 큰 쪽.
실행: PYTHONIOENCODING=utf-8 py a2_grid.py   (단위 시험만: py a2_grid.py --test)
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as DATA  # noqa: E402
import eval_dip as ED  # noqa: E402
import eval_exitband as EB  # noqa: E402

OUT = os.path.abspath(DATA.OUT)
SEL = ("2026-01-02", "2026-10-30")
CONF = ("2026-11-02", "2026-12-08")
RQ = ("2026-09-01", "2026-12-08")
SES_CODE = {"정규": 0, "프리": 1, "애프터": 3}
CRASH = -0.07
SEED = 20261209                       # 1단계 random_test 기본 seed

AX_S = ("all", "noreg")
AX_T = ("none", "own", "mkt")
AX_X = (0.0, 0.05, 0.10)
AX_C = ("none", "crash")
LAB = {"all": "S전체", "noreg": "S정규끔", "none_T": "T없음", "own": "T자기E", "mkt": "T시장E",
       0.0: "X없음", 0.05: "X5%", 0.10: "X10%", "none_C": "C없음", "crash": "C급락쉼"}


def cname(c) -> str:
    s, t, x, k = c
    return "·".join([LAB[s], LAB[t + "_T"] if t == "none" else LAB[t], LAB[x], LAB[k + "_C"] if k == "none" else LAB[k]])


CANDS = list(itertools.product(AX_S, AX_T, AX_X, AX_C))       # 2×3×3×2 = 36
BASE = ("all", "none", 0.0, "none")


# ── 걸개 재료 ────────────────────────────────────────────────
def known_index(bar_t: pd.DatetimeIndex, ses: np.ndarray, ddates: pd.DatetimeIndex) -> np.ndarray:
    """봉마다 '그 봉에서 아는 마지막 일봉 상태'의 일봉 위치. 프리·정규 = 그날보다 앞선 날, 애프터 = 그날까지."""
    bd = bar_t.tz_localize(None).normalize()
    left = np.searchsorted(ddates.values, bd.values, side="left") - 1
    right = np.searchsorted(ddates.values, bd.values, side="right") - 1
    return np.where(ses == 3, right, left)


def e_state(sym: str) -> pd.Series:
    """eval_exitband 일봉 상태 기계 그대로: True = 그날 종가 뒤 보유."""
    return EB.daily_state(sym)["state_after_close"].astype(bool)


def crash_flags(d: dict) -> np.ndarray:
    """ET 날짜 D의 봉마다: 전날 정규장 종가 / 그 전 정규장 종가 − 1 <= −7% (3분봉 정규장 마지막 종가)."""
    reg = d["reg"]
    rd = pd.Series(d["c"][reg], index=d["etday"][reg]).groupby(level=0).last()
    days = rd.index.values
    cl = rd.values
    pos = np.searchsorted(days, d["etday"], side="left")          # 첫 정규장 날 >= D → 앞 날 = pos−1, 그 전 = pos−2
    out = np.zeros(len(d["c"]), dtype=bool)
    ok = pos >= 2
    r = np.full(len(d["c"]), np.nan)
    r[ok] = cl[pos[ok] - 1] / cl[pos[ok] - 2] - 1
    out[ok] = r[ok] <= CRASH
    return out


def prep_all() -> dict:
    Dd = {}
    soxx = e_state("SOXX")
    for s in DATA.SYMS:
        d = ED.prep(s)
        own = e_state(s)
        ki = known_index(d["t"], d["ses"], own.index)
        d["T_own"] = np.where(ki >= 0, own.values[np.maximum(ki, 0)], False)
        ks = known_index(d["t"], d["ses"], soxx.index)
        sx = np.where(ks >= 0, soxx.values[np.maximum(ks, 0)], False)
        d["T_mkt"] = ~sx if s == "SOXS" else sx
        d["crash"] = crash_flags(d)
        d["known_own_date"] = own.index.values[np.maximum(ki, 0)]
        Dd[s] = d
    return Dd


def allowed(d: dict, cand) -> np.ndarray:
    s, t, x, k = cand
    a = np.ones(len(d["c"]), dtype=bool)
    if s == "noreg":
        a &= ~d["reg"]
    if t == "own":
        a &= d["T_own"]
    elif t == "mkt":
        a &= d["T_mkt"]
    if k == "crash":
        a &= ~d["crash"]
    return a


# ── 매매 기계(eval_dip.sim3 + 걸개·손절) ───────────────────────
def sim(d: dict, allow: np.ndarray, xstop: float) -> list[tuple]:
    o, l, c, ema, r, reg = d["o"], d["l"], d["c"], d["ema"], d["r"], d["reg"]
    tns, dead_arr, etday = d["tns"], d["dead"], d["etday"]
    g = ED.GAP[d["sym"]]
    n = len(c)
    hold = False
    ent = np.nan
    ei = 0
    dead = 0
    regC0 = regC1 = regC2 = np.nan
    regDay = None
    out = []
    for i in range(n):
        lvl = ema[i - 1] * (1 - g) if i >= 1 else np.nan
        if reg[i]:
            if regDay is None or etday[i] != regDay:
                regC2, regC1, regDay = regC1, regC0, etday[i]
            regC0 = c[i]
        hot = bool(reg[i] and not np.isnan(regC2) and regC1 / regC2 - 1 >= ED.HOT)
        if hold:
            rsi_sell = (i - 1 >= ei) and (r[i - 1] > ED.RSI_X)
            stop_sell = xstop > 0 and (i - 1 >= ei) and (c[i - 1] <= ent * (1 - xstop))
            time_sell = tns[i] >= dead
            if rsi_sell or stop_sell or time_sell:
                out.append((ei, i, ent, o[i], "RSI" if rsi_sell else ("손절" if stop_sell else "08시")))
                hold = False
        elif (not hot) and (not np.isnan(lvl)) and l[i] <= lvl and allow[i]:
            ent = min(o[i], lvl)
            ei = i
            dead = dead_arr[i]
            hold = True
    if hold:
        out.append((ei, n - 1, ent, c[n - 1], "자료끝"))
    return out


def exit_index_stop(d: dict, xstop: float):
    """무작위 대조용: 봉 i 시가 진입 → 같은 청산(RSI·08시·손절). 1단계 exit_index와 같은 식에 손절만 더함."""
    r, tns, dead, o, c = d["r"], d["tns"], d["dead"], d["o"], d["c"]
    n = len(r)
    over = np.where(r > ED.RSI_X)[0]
    pos = np.searchsorted(over, np.arange(n), side="left")
    k = np.where(pos < len(over), over[np.minimum(pos, len(over) - 1)], n + 5)
    j_rsi = k + 1
    j_dead = np.maximum(np.searchsorted(tns, dead, side="left"), np.arange(n) + 1)
    j = np.minimum(j_rsi, j_dead)
    why = np.where(j_rsi <= j_dead, "RSI", "08시").astype(object)
    if xstop > 0:
        for i in range(n):
            hi = min(int(j[i]), n)                     # 손절 확인 봉 k ∈ [i, j−1] → 매도 k+1
            if hi <= i:
                continue
            hit = np.nonzero(c[i:hi] <= o[i] * (1 - xstop))[0]
            if len(hit):
                kk = i + int(hit[0]) + 1
                if kk < j[i] or (kk == j[i] and why[i] != "RSI"):
                    j[i] = kk
                    why[i] = "손절"
    px = np.where(j < n, o[np.minimum(j, n - 1)], c[n - 1])
    why = np.where(j < n, why, "자료끝")
    return np.minimum(j, n - 1), px, why


def trades_df(Dd: dict, cand) -> pd.DataFrame:
    rows = []
    for s in DATA.SYMS:
        d = Dd[s]
        for ei, xi, ent, px, why in sim(d, allowed(d, cand), cand[2]):
            rows.append((s, ei, xi, ent, px, why, int(d["ses"][ei]), d["tns"][ei], d["tns"][xi]))
    T = pd.DataFrame(rows, columns=["sym", "ei", "xi", "ent", "px", "why", "sesc", "bt", "st"])
    T["ret"] = T.px / T.ent - 1
    T["ses"] = T.sesc.map(ED.SES_NAME)
    bt = pd.to_datetime(T.bt, utc=True).dt.tz_convert(DATA.ET)
    T["buy_dt"] = bt.dt.tz_localize(None).dt.normalize()
    T["buy_day"] = T.buy_dt.dt.strftime("%Y-%m-%d")
    T["month"] = T.buy_dt.dt.strftime("%Y-%m")
    return T


def win(T: pd.DataFrame, w) -> pd.DataFrame:
    return T[(T.buy_dt >= w[0]) & (T.buy_dt <= w[1])]


def stats(sub: pd.DataFrame) -> dict:
    if len(sub) == 0:
        return dict(n=0, sum=0.0, mean=None, win=None, worst=None, mdd_cum=None,
                    **{f"sum_cost{c}": 0.0 for c in DATA.COST_SENS}, **{f"mean_cost{c}": None for c in DATA.COST_SENS})
    s2 = sub.sort_values("st")
    cum = np.r_[0.0, np.cumsum(s2.ret.values)]
    res = dict(n=int(len(sub)), sum=float(sub.ret.sum()), mean=float(sub.ret.mean()), win=float((sub.ret > 0).mean()),
               worst=float(sub.ret.min()), mdd_cum=float((cum - np.maximum.accumulate(cum)).min()))
    for c in DATA.COST_SENS:
        net = (1 + sub.ret) * (1 - c) / (1 + c) - 1
        res[f"sum_cost{c}"] = float(net.sum())
        res[f"mean_cost{c}"] = float(net.mean())
    return res


def rand(Dd, RX, T, w, xstop) -> dict | None:
    if len(T) == 0:
        return None
    return ED.random_test(Dd, {s: RX[(s, xstop)] for s in DATA.SYMS}, T, w, seed=SEED)


# ── 단위 시험: 걸개가 미래 값을 쓰지 않는다 ─────────────────────
def test_no_lookahead() -> dict:
    """① 아는 날짜: 프리·정규 봉은 그날보다 앞선 일봉, 애프터 봉은 그날(종가 확정 뒤 16:00/조기폐장 13:00 이후 봉)까지.
    ② 교란: SOXL 일봉 종가를 기준일(2026-10-01) 이후 전부 0.5배로 바꿔도, 기준일 정규장 종가 전 봉의 T 걸개 값이 그대로.
    ③ 급락 쉼: 날짜 D 봉의 판단에 쓰인 두 정규장 날이 모두 D보다 앞선다."""
    s = "SOXL"
    d = ED.prep(s)
    st = e_state(s)
    ki = known_index(d["t"], d["ses"], st.index)
    bd = d["t"].tz_localize(None).normalize()
    kd = st.index.values[np.maximum(ki, 0)]
    pre_reg = d["ses"] != 3
    a1 = bool((kd[pre_reg] < bd.values[pre_reg]).all())
    a2 = bool((kd[~pre_reg] <= bd.values[~pre_reg]).all())
    hm = np.asarray(d["t"].hour * 60 + d["t"].minute)
    same = (~pre_reg) & (kd == bd.values)
    early = np.isin(np.asarray(d["t"].strftime("%Y-%m-%d")), list(DATA.EARLY_CLOSE))
    a3 = bool((hm[same] >= np.where(early[same], 780, 960)).all())
    g0 = np.where(ki >= 0, st.values[np.maximum(ki, 0)], False)
    cut = pd.Timestamp("2026-10-01")
    saved = DATA._daily_cache.get(s)
    dd = DATA.daily(s).copy()
    dd.loc[dd.index >= cut, ["Open", "High", "Low", "Close"]] *= 0.5
    DATA._daily_cache[s] = dd
    try:
        st2 = e_state(s)
    finally:
        if saved is not None:
            DATA._daily_cache[s] = saved
        else:
            DATA._daily_cache.pop(s, None)
    g1 = np.where(ki >= 0, st2.values[np.maximum(ki, 0)], False)
    before = (bd.values < cut.to_datetime64()) | ((bd.values == cut.to_datetime64()) & pre_reg)
    a4 = bool((g0[before] == g1[before]).all())
    changed_after = int((g0[~before] != g1[~before]).sum())
    reg = d["reg"]
    rd = pd.Series(d["c"][reg], index=d["etday"][reg]).groupby(level=0).last()
    pos = np.searchsorted(rd.index.values, d["etday"], side="left")
    okp = pos >= 2
    a5 = bool((rd.index.values[pos[okp] - 1] < d["etday"][okp]).all())
    res = dict(pre_reg_uses_prior_day=a1, after_uses_same_or_prior=a2, after_same_day_after_close=a3,
               perturb_future_no_effect=a4, perturb_changed_after_cut_bars=changed_after, crash_uses_prior_days=a5)
    assert a1 and a2 and a3 and a4 and a5, res
    assert changed_after > 0, "교란이 아무 영향도 없으면 시험이 무의미"
    return res


def pct(v, nd=2):
    return "못 잼" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v * 100:+.{nd}f}%"


def main():
    t0 = time.time()
    test = test_no_lookahead()
    print("단위 시험 통과:", test)
    Dd = prep_all()
    RX = {(s, x): exit_index_stop(Dd[s], x) for s in DATA.SYMS for x in AX_X}
    # 무작위 대조 청산 점검: 손절 없음은 1단계 exit_index와 같아야 한다
    for s in DATA.SYMS:
        j0, p0, _ = ED.exit_index(Dd[s])
        j1, p1, _ = RX[(s, 0.0)]
        assert (j0 == j1).all() and np.allclose(p0, p1)
    print(f"준비 {time.time() - t0:.0f}s")

    # ① 기본값 재현
    TB = trades_df(Dd, BASE)
    rep = {}
    for s in DATA.SYMS:
        a = [(x["ei"], x["xi"], round(x["ent"], 8), round(x["px"], 8)) for x in ED.sim3(Dd[s])[0]]
        b = [(x[0], x[1], round(x[2], 8), round(x[3], 8)) for x in sim(Dd[s], np.ones(len(Dd[s]["c"]), bool), 0.0)]
        rep[s] = a == b
    st1 = pd.read_csv(os.path.join(OUT, "dip_trades.csv"))
    st1["buy_dt"] = pd.to_datetime(st1.buy_et.str[:10])
    TB_key = TB.assign(buy_et=pd.to_datetime(TB.bt, utc=True).dt.tz_convert(DATA.ET).dt.strftime("%Y-%m-%d %H:%M"))
    m = st1.merge(TB_key[["sym", "buy_et", "ret"]], on=["sym", "buy_et"], how="outer", suffixes=("_s1", "_a2"), indicator=True)
    base_sel, base_conf = stats(win(TB, SEL)), stats(win(TB, CONF))
    repro = dict(sim3_identical=rep, stage1_file_rows=int(len(st1)), a2_rows=int(len(TB)),
                 both=int((m._merge == "both").sum()), only_stage1=int((m._merge == "left_only").sum()),
                 only_a2=int((m._merge == "right_only").sum()),
                 max_ret_diff=float((m.ret_s1 - m.ret_a2).abs().max()),
                 sel=dict(n=base_sel["n"], mean=base_sel["mean"]), conf=dict(n=base_conf["n"], mean=base_conf["mean"]),
                 target="1단계: SEL 754건 +0.45%, CONF 129건 −1.54%")
    repro["ok"] = bool(base_sel["n"] == 754 and round(base_sel["mean"] * 100, 2) == 0.45
                       and base_conf["n"] == 129 and round(base_conf["mean"] * 100, 2) == -1.54)
    print("재현:", repro)

    # ② 36개 실행
    TT, rows, res_c = {}, [], {}
    months = [f"2026-{k:02d}" for k in range(1, 13)]
    for c in CANDS:
        T = trades_df(Dd, c)
        TT[c] = T
        nm = cname(c)
        per = {"SEL": win(T, SEL), "CONF": win(T, CONF), "RQ": win(T, RQ)}
        T26 = win(T, ("2026-01-02", "2026-12-08"))
        for mo in months:
            per[mo] = T26[T26.month == mo]
        out = {}
        for pn, sub in per.items():
            sres = stats(sub)
            if pn in ("CONF", "RQ"):
                rr = rand(Dd, RX, sub, {"CONF": CONF, "RQ": RQ}[pn], c[2])
                if rr:
                    p = rr["pooled"]
                    sres.update(rand_mean=p["rand_mean"], rand_diff=p["diff"], p=p["p"], p_low=p["p_low"])
            out[pn] = sres
        res_c[nm] = out
        print(f"{nm}: SEL {out['SEL']['n']}건 합 {pct(out['SEL']['sum'],1)} / CONF {out['CONF']['n']}건 합 {pct(out['CONF']['sum'],1)}  ({time.time() - t0:.0f}s)")

    # ③ SEL 선택 (합 최대, 동점이면 무작위 대비 초과)
    sel_sum = {c: res_c[cname(c)]["SEL"]["sum"] for c in CANDS}
    top = max(sel_sum.values())
    tied = [c for c in CANDS if abs(sel_sum[c] - top) < 1e-12]
    sel_rand = {}
    for c in set(tied) | {BASE}:
        rr = rand(Dd, RX, win(TT[c], SEL), SEL, c[2])
        sel_rand[cname(c)] = rr
        res_c[cname(c)]["SEL"].update(rand_mean=rr["pooled"]["rand_mean"], rand_diff=rr["pooled"]["diff"], p=rr["pooled"]["p"])
    best = max(tied, key=lambda c: sel_rand[cname(c)]["pooled"]["diff"])
    bn = cname(best)
    print("SEL 1위:", bn, "동점 수", len(tied), f"({time.time() - t0:.0f}s)")
    TBst = TT[best]

    # ④ 확인: CONF 무작위·종목별·기본값 대비, 순위와 분포
    conf_rand_best = rand(Dd, RX, win(TBst, CONF), CONF, best[2])
    conf_rand_base = rand(Dd, RX, win(TB, CONF), CONF, 0.0)
    by_sym = {}
    for s in DATA.SYMS:
        b1, b0 = win(TBst, CONF), win(TB, CONF)
        by_sym[s] = dict(best=stats(b1[b1.sym == s]), best_rand=conf_rand_best.get(s),
                         base=stats(b0[b0.sym == s]), base_rand=conf_rand_base.get(s),
                         best_sel=stats(win(TBst, SEL)[win(TBst, SEL).sym == s]), base_sel=stats(win(TB, SEL)[win(TB, SEL).sym == s]))
    conf_sums = pd.Series({cname(c): res_c[cname(c)]["CONF"]["sum"] for c in CANDS})
    rank = int((conf_sums > conf_sums[bn]).sum()) + 1
    dist = dict(min=float(conf_sums.min()), q25=float(conf_sums.quantile(0.25)), median=float(conf_sums.median()),
                q75=float(conf_sums.quantile(0.75)), max=float(conf_sums.max()), best_name_conf=str(conf_sums.idxmax()),
                n_above_base=int((conf_sums > conf_sums[cname(BASE)]).sum()), n_positive=int((conf_sums > 0).sum()),
                base_rank=int((conf_sums > conf_sums[cname(BASE)]).sum()) + 1)
    sel_rank_series = pd.Series({cname(c): sel_sum[c] for c in CANDS}).sort_values(ascending=False)
    corr = float(pd.Series({cname(c): sel_sum[c] for c in CANDS}).rank().corr(conf_sums.rank()))

    # ⑤ 이웃(축 하나씩)
    neigh = []
    axes = [AX_S, AX_T, AX_X, AX_C]
    for ai, ax in enumerate(axes):
        for v in ax:
            if v == best[ai]:
                continue
            c2 = list(best)
            c2[ai] = v
            c2 = tuple(c2)
            nm2 = cname(c2)
            neigh.append(dict(axis="STXC"[ai], cand=nm2, sel_sum=res_c[nm2]["SEL"]["sum"], sel_mean=res_c[nm2]["SEL"]["mean"],
                              sel_n=res_c[nm2]["SEL"]["n"], conf_sum=res_c[nm2]["CONF"]["sum"], conf_mean=res_c[nm2]["CONF"]["mean"],
                              conf_n=res_c[nm2]["CONF"]["n"], conf_rand_diff=res_c[nm2]["CONF"].get("rand_diff")))

    # ⑥ 이동 전방 검증(4~12월, 직전 3개월 합 1위를 그달에; 동점이면 거래당 평균, 그다음 격자 순서)
    msum = {cname(c): {mo: res_c[cname(c)][mo]["sum"] for mo in months} for c in CANDS}
    mmean = {cname(c): {mo: res_c[cname(c)][mo]["mean"] for mo in months} for c in CANDS}
    wf = []
    for k in range(4, 13):
        prev = months[k - 4:k - 1]
        sc = {nm: sum(msum[nm][p] for p in prev) for nm in msum}
        topv = max(sc.values())
        cands_t = [nm for nm in msum if abs(sc[nm] - topv) < 1e-12]
        if len(cands_t) > 1:
            def mm(nm):
                tot_n = sum(res_c[nm][p]["n"] for p in prev)
                return sc[nm] / tot_n if tot_n else -9
            cands_t.sort(key=mm, reverse=True)
        pick = cands_t[0]
        mo = months[k - 1]
        wf.append(dict(month=mo, pick=pick, prev3_sum=topv, n_tied=len(cands_t), n=res_c[pick][mo]["n"], sum=res_c[pick][mo]["sum"],
                       mean=res_c[pick][mo]["mean"], base_n=res_c[cname(BASE)][mo]["n"], base_sum=res_c[cname(BASE)][mo]["sum"],
                       base_mean=res_c[cname(BASE)][mo]["mean"], sel_best_sum=res_c[bn][mo]["sum"], sel_best_n=res_c[bn][mo]["n"]))
    wf_tot = dict(sum=sum(x["sum"] for x in wf), n=sum(x["n"] for x in wf), base_sum=sum(x["base_sum"] for x in wf),
                  base_n=sum(x["base_n"] for x in wf), sel_best_sum=sum(x["sel_best_sum"] for x in wf),
                  sel_best_n=sum(x["sel_best_n"] for x in wf),
                  months_beat_base=sum(x["sum"] > x["base_sum"] + 1e-12 for x in wf),
                  months_tie_base=sum(abs(x["sum"] - x["base_sum"]) <= 1e-12 for x in wf))
    wf_tot["mean"] = wf_tot["sum"] / wf_tot["n"] if wf_tot["n"] else None
    wf_tot["base_mean"] = wf_tot["base_sum"] / wf_tot["base_n"] if wf_tot["base_n"] else None
    wf_conf = [x for x in wf if x["month"] in ("2026-11", "2026-12")]

    # ⑦ 비용 민감도: 비용을 넣었을 때 SEL 1위와 고른 후보·기본값 성적
    cost = {}
    for cc in DATA.COST_SENS:
        k = f"sum_cost{cc}"
        ss = pd.Series({cname(c): res_c[cname(c)]["SEL"][k] for c in CANDS})
        cost[f"{cc*100:.2f}%"] = dict(sel_top=str(ss.idxmax()), sel_top_sum=float(ss.max()),
                                      best_sel=res_c[bn]["SEL"][k], best_conf=res_c[bn]["CONF"][k], best_conf_mean=res_c[bn]["CONF"][f"mean_cost{cc}"],
                                      base_sel=res_c[cname(BASE)]["SEL"][k], base_conf=res_c[cname(BASE)]["CONF"][k],
                                      base_conf_mean=res_c[cname(BASE)]["CONF"][f"mean_cost{cc}"],
                                      best_rank_sel=int((ss > ss[bn]).sum()) + 1)

    # 청산 사유별(고른 후보, CONF·SEL)
    why = {w_: {k: dict(n=int(len(g)), mean=float(g.ret.mean()), sum=float(g.ret.sum())) for k, g in win(TBst, ww).groupby("why")}
           for w_, ww in (("SEL", SEL), ("CONF", CONF))}
    ses_tab = {w_: {k: dict(n=int(len(g)), mean=float(g.ret.mean()), sum=float(g.ret.sum())) for k, g in win(TBst, ww).groupby("ses")}
               for w_, ww in (("SEL", SEL), ("CONF", CONF))}

    bc, b0 = res_c[bn]["CONF"], res_c[cname(BASE)]["CONF"]
    pr = conf_rand_best["pooled"]
    verdict = dict(conf_sum_gt_base=bool(bc["sum"] > b0["sum"]), conf_rand_diff_ge0=bool(pr["diff"] >= 0),
                   wf_beats_base=bool(wf_tot["sum"] > wf_tot["base_sum"]))
    verdict["adopt"] = all(verdict.values())

    # ── 저장 ──
    os.makedirs(OUT, exist_ok=True)
    recs = []
    for c in CANDS:
        nm = cname(c)
        for pn, v in res_c[nm].items():
            recs.append(dict(cand=nm, S=c[0], T=c[1], X=c[2], C=c[3], period=pn, **v))
    pd.DataFrame(recs).to_csv(os.path.join(OUT, "a2_grid.csv"), index=False, encoding="utf-8-sig")

    bt = TBst.copy()
    tb = pd.to_datetime(bt.bt, utc=True).dt.tz_convert(DATA.ET)
    ts = pd.to_datetime(bt.st, utc=True).dt.tz_convert(DATA.ET)
    bt["buy_et"] = tb.dt.strftime("%Y-%m-%d %H:%M")
    bt["buy_kst"] = tb.dt.tz_convert("Asia/Seoul").dt.strftime("%Y-%m-%d %H:%M")
    bt["sell_et"] = ts.dt.strftime("%Y-%m-%d %H:%M")
    bt["sell_kst"] = ts.dt.tz_convert("Asia/Seoul").dt.strftime("%Y-%m-%d %H:%M")
    bt["window"] = np.where((bt.buy_dt >= SEL[0]) & (bt.buy_dt <= SEL[1]), "SEL",
                            np.where((bt.buy_dt >= CONF[0]) & (bt.buy_dt <= CONF[1]), "CONF", "예열/밖"))
    bt = bt.rename(columns={"ent": "buy_px", "px": "sell_px"})
    bt["cand"] = bn
    bt.sort_values(["buy_et", "sym"])[["cand", "window", "sym", "buy_et", "buy_kst", "ses", "buy_px", "sell_et", "sell_kst", "sell_px", "why", "ret"]] \
        .to_csv(os.path.join(OUT, "a2_best_trades.csv"), index=False, encoding="utf-8-sig")

    res = dict(brief="BRIEF2.md A2 (사전 등록, 1단계 11월 정보를 본 뒤 격자를 정함)", cost_main=0.0, windows=dict(SEL=SEL, CONF=CONF, RQ=RQ),
               unit_test=test, reproduce=repro, n_cands=len(CANDS), cands=[cname(c) for c in CANDS],
               sel_best=bn, sel_tied=[cname(c) for c in tied], sel_rank=[[k, v] for k, v in sel_rank_series.items()],
               sel_rand=sel_rand, conf_rand_best=conf_rand_best, conf_rand_base=conf_rand_base, by_sym=by_sym,
               conf_rank=rank, conf_dist=dist, sel_conf_rank_corr=corr, neighbors=neigh, walk_forward=wf, walk_forward_total=wf_tot,
               walk_forward_conf_months=wf_conf, cost=cost, why=why, ses=ses_tab, verdict=verdict, per_cand=res_c,
               notes=["무작위 대조 표본 칸은 1단계와 같게 '같은 종목·같은 세션 창 안 아무 3분봉'(걸개로 막힌 봉도 포함)",
                      "이동 전방 검증은 후보마다 처음부터 돌린 거래를 진입 달로 잘라 쓴다(달 경계에서 보유 상태 차이는 무시)",
                      "T 걸개 상태는 yfinance 공식 종가 일봉(eval_exitband와 같음). 애프터 판단은 그날 종가 확정 뒤 봉만"])
    with open(os.path.join(OUT, "a2.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)

    # ── 요약 ──
    L = []
    w = L.append
    w("A2 이격매수매도 고도화 — 격자 36개 (BRIEF2 사전 등록), 2026-12-09, 비용 본값 0%")
    w("사후 정보 공개: 격자는 1단계 11월 결과(정규장 매수 −2.11%, 08시 정리 −6.4%, EMA 위치별 성적)를 본 뒤 정했다.")
    w("")
    w(f"[재현] 축 모두 끈 후보 = sim3 동일 {rep}; 1단계 파일 대조 공통 {repro['both']} / 1단계만 {repro['only_stage1']} / A2만 {repro['only_a2']}, 수익 최대 차이 {repro['max_ret_diff']:.1e}")
    w(f"       SEL {base_sel['n']}건 {pct(base_sel['mean'])}, CONF {base_conf['n']}건 {pct(base_conf['mean'])} → 목표(754건 +0.45%, 129건 −1.54%) 일치 {repro['ok']}")
    w(f"[단위 시험] 미래 값 안 씀: {test}")
    w("")
    bs = res_c[bn]["SEL"]
    w(f"[SEL 1위] {bn}: {bs['n']}건 합 {pct(bs['sum'],1)} 거래당 {pct(bs['mean'])} 승률 {bs['win']*100:.0f}% 최악 {pct(bs['worst'],1)} "
      f"무작위 대비 {pct(bs.get('rand_diff'))} (p {bs.get('p')}) | 동점 {len(tied)}개")
    b0s = res_c[cname(BASE)]["SEL"]
    w(f"           기본값: {b0s['n']}건 합 {pct(b0s['sum'],1)} 거래당 {pct(b0s['mean'])} 무작위 대비 {pct(b0s.get('rand_diff'))} (p {b0s.get('p')})")
    w("  SEL 상위 5: " + " · ".join(f"{k} {pct(v,1)}" for k, v in sel_rank_series.head(5).items()))
    w("")
    w(f"[CONF 확인] 고른 후보 {bc['n']}건 합 {pct(bc['sum'],1)} 거래당 {pct(bc['mean'])} 승률 {pct(bc['win'],0) if bc['win'] is not None else '못 잼'} 최악 {pct(bc['worst'],1)} 누적합 낙폭 {pct(bc['mdd_cum'],1)}")
    w(f"            무작위 {pct(pr['rand_mean'])} 차이 {pct(pr['diff'])} p {pr['p']:.3f} (반대 p {pr['p_low']:.3f})")
    pb = conf_rand_base["pooled"]
    w(f"            기본값 {b0['n']}건 합 {pct(b0['sum'],1)} 거래당 {pct(b0['mean'])} 최악 {pct(b0['worst'],1)} 누적합 낙폭 {pct(b0['mdd_cum'],1)} 무작위 차이 {pct(pb['diff'])} p {pb['p']:.3f}")
    w(f"            CONF 순위 {rank}/36 (기본값 {dist['base_rank']}/36). 36개 합 분포: 최소 {pct(dist['min'],1)} · 25% {pct(dist['q25'],1)} · 중앙 {pct(dist['median'],1)} · 75% {pct(dist['q75'],1)} · 최대 {pct(dist['max'],1)}({dist['best_name_conf']}); 기본값보다 큰 후보 {dist['n_above_base']}개, 양수 {dist['n_positive']}개. SEL·CONF 순위 상관 {corr:+.2f}")
    w("  종목별 CONF (고른 후보 / 기본값): 건수·거래당·합·무작위 차이·p")
    for s in DATA.SYMS:
        v = by_sym[s]
        br, ba = v["best_rand"], v["base_rand"]
        w(f"    {s:5} {v['best']['n']:3d}건 {pct(v['best']['mean']):>8} 합 {pct(v['best']['sum'],1):>8} 차이 {pct(br['diff']) if br else '못 잼':>8} p {br['p'] if br else '못 잼'}"
          f"  |  {v['base']['n']:3d}건 {pct(v['base']['mean']):>8} 합 {pct(v['base']['sum'],1):>8} 차이 {pct(ba['diff']) if ba else '못 잼':>8} p {ba['p'] if ba else '못 잼'}")
    w("  청산 사유(CONF): " + " · ".join(f"{k} {v['n']}건 {pct(v['mean'])}" for k, v in why["CONF"].items())
      + " | 세션(CONF): " + " · ".join(f"{k} {v['n']}건 {pct(v['mean'])}" for k, v in ses_tab["CONF"].items()))
    w("")
    rq, rq0 = res_c[bn]["RQ"], res_c[cname(BASE)]["RQ"]
    w(f"[최근 분기 9/1~12/8] 고른 후보 {rq['n']}건 합 {pct(rq['sum'],1)} 거래당 {pct(rq['mean'])} 무작위 차이 {pct(rq.get('rand_diff'))} p {rq.get('p')} | "
      f"기본값 {rq0['n']}건 합 {pct(rq0['sum'],1)} 거래당 {pct(rq0['mean'])} 무작위 차이 {pct(rq0.get('rand_diff'))} p {rq0.get('p')}")
    w("[2026 달별] 고른 후보 / 기본값 (건수 합)")
    w("  " + " · ".join(f"{mo[5:]}월 {res_c[bn][mo]['n']}건 {pct(res_c[bn][mo]['sum'],1)} / {res_c[cname(BASE)][mo]['n']}건 {pct(res_c[cname(BASE)][mo]['sum'],1)}" for mo in months))
    w("")
    w("[이웃: 축 하나씩 바꿈] SEL 합(건수) / CONF 합(건수) / CONF 무작위 차이")
    for x in neigh:
        w(f"  {x['axis']} → {x['cand']}: {pct(x['sel_sum'],1)}({x['sel_n']}) / {pct(x['conf_sum'],1)}({x['conf_n']}) / {pct(x['conf_rand_diff'])}")
    w("")
    w("[이동 전방 검증] 달마다 직전 3개월 합 1위 → 그달 (고른 후보 성적 / 기본값 / SEL 1위 고정)")
    for x in wf:
        w(f"  {x['month']}: {x['pick']} (직전3월 {pct(x['prev3_sum'],1)}{', 동점 ' + str(x['n_tied']) if x['n_tied'] > 1 else ''}) → {x['n']}건 {pct(x['sum'],1)} | 기본값 {x['base_n']}건 {pct(x['base_sum'],1)} | SEL1위 {x['sel_best_n']}건 {pct(x['sel_best_sum'],1)}")
    w(f"  4~12월 합: 전방 {wf_tot['n']}건 {pct(wf_tot['sum'],1)} (거래당 {pct(wf_tot['mean'])}) | 기본값 {wf_tot['base_n']}건 {pct(wf_tot['base_sum'],1)} (거래당 {pct(wf_tot['base_mean'])}) | SEL1위 고정 {wf_tot['sel_best_n']}건 {pct(wf_tot['sel_best_sum'],1)}; 기본값 이긴 달 {wf_tot['months_beat_base']}/9 (같은 달 {wf_tot['months_tie_base']})")
    w("")
    w("[비용 민감도] 편도 비용: SEL 1위(비용 반영) / 고른 후보 SEL·CONF 합 / 기본값 SEL·CONF 합")
    for k, v in cost.items():
        w(f"  {k}: SEL 1위 {v['sel_top']} {pct(v['sel_top_sum'],1)} | 고른 후보 SEL {pct(v['best_sel'],1)}(비용 반영 순위 {v['best_rank_sel']}) CONF {pct(v['best_conf'],1)} 거래당 {pct(v['best_conf_mean'])} | 기본값 SEL {pct(v['base_sel'],1)} CONF {pct(v['base_conf'],1)} 거래당 {pct(v['base_conf_mean'])}")
    w("")
    w(f"[판정 BRIEF2] CONF 합 > 기본값 {verdict['conf_sum_gt_base']} · 무작위 차이 >= 0 {verdict['conf_rand_diff_ge0']} · 전방 검증 > 기본값 {verdict['wf_beats_base']} → 채택 권고 {verdict['adopt']}")
    w("주의: 무작위 칸은 걸개로 막힌 봉도 포함(1단계 정의). 전방 검증은 진입 달로 자름. 26거래일·4종목 표본.")
    with open(os.path.join(OUT, "a2_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"끝 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    if "--test" in sys.argv:
        print(test_no_lookahead())
    else:
        main()
