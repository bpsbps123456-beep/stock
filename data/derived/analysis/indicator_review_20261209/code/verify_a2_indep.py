"""A2 독립 검토 (2026-12-09). BRIEF2.md A2 정의와 dip_scalper.pine sim3()만 보고 따로 짠 재계산.

- 1단계(정의만 보고): SEL 1위 후보 'S정규끔·T없음·X5%·C없음'과 기본값, 그리고 T 축이 없는 12개(S×X×C)를 직접 구현.
  eval_dip.prep(3분봉·EMA·RSI·08시 시각)만 가져다 쓰고(1단계에서 독립 검증됨) 매매 기계·손절·세션·급락 쉼·무작위는 새로 짠다.
- 2단계(a2_grid.py를 읽은 뒤): a2_best_trades.csv와 거래 단위 대조, a2.json 숫자로 선택 편향·하루/종목 의존·전방 검증 재계산.
비용 본값 0%. 실행: PYTHONIOENCODING=utf-8 py verify_a2_indep.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data  # noqa: E402
import eval_dip as ED  # noqa: E402

OUT = os.path.abspath(data.OUT)
SEL = ("2026-01-02", "2026-10-30")
CONF = ("2026-11-02", "2026-12-08")
RQ = ("2026-09-01", "2026-12-08")
NDRAW = 2000
SESN = {0: "정규", 1: "프리", 3: "애프터"}


def crash_days(sym: str, src: str) -> set:
    """C 급락 쉼: ET 날짜 D의 직전 정규장 종가 수익(close[D-1]/close[D-2]-1) <= -7%인 D (모든 달력 날짜 대상)."""
    if src == "daily":
        cl = data.daily(sym)["Close"].astype(float)
    else:   # 3분봉 정규장 마지막 종가
        b = data.bars(sym, 3, "ext")
        b = b[b["reg"]]
        cl = b.groupby(b.index.tz_localize(None).normalize())["Close"].last()
    r = cl / cl.shift(1) - 1
    days = pd.date_range("2025-12-01", "2026-12-31", freq="D")
    out = set()
    idx = cl.index
    for D in days:
        k = idx.searchsorted(D, side="left") - 1     # D 이전 마지막 정규장 날
        if k >= 1 and r.iloc[k] <= -0.07:
            out.add(int(D.year * 10000 + D.month * 100 + D.day))
    return out


def sim(d: dict, reg_off: bool, stop: float, crash: set | None) -> list[dict]:
    """Pine sim3() 순서: 보유면 (RSI·손절·08시) 중 하나면 이번 봉 시가 매도 / 아니면 매수 조건."""
    o, l, c, ema, r, reg, ses = d["o"], d["l"], d["c"], d["ema"], d["r"], d["reg"], d["ses"]
    tns, dead_arr, etday = d["tns"], d["dead"], d["etday"]
    g = ED.GAP[d["sym"]]
    n = len(c)
    hold, ent, ei, dead = False, np.nan, 0, 0
    rc0 = rc1 = rc2 = np.nan
    rday = None
    out = []
    for i in range(n):
        lvl = ema[i - 1] * (1 - g) if i >= 1 else np.nan
        if reg[i]:
            if rday is None or etday[i] != rday:
                rc2, rc1, rday = rc1, rc0, etday[i]
            rc0 = c[i]
        hot = bool(reg[i] and not np.isnan(rc2) and rc1 / rc2 - 1 >= 0.07)
        if hold:
            rs = (i - 1 >= ei) and r[i - 1] > 70
            st = stop > 0 and (i - 1 >= ei) and c[i - 1] <= ent * (1 - stop)
            tm = tns[i] >= dead
            if rs or st or tm:
                why = "RSI" if rs else ("손절" if st else "08시")
                out.append(dict(ei=ei, xi=i, ent=ent, px=o[i], why=why))
                hold = False
            continue
        if reg_off and ses[i] == 0:
            continue
        if crash is not None and int(etday[i]) in crash:
            continue
        if (not hot) and (not np.isnan(lvl)) and l[i] <= lvl:
            ent, ei, dead, hold = min(o[i], lvl), i, dead_arr[i], True
    if hold:
        out.append(dict(ei=ei, xi=n - 1, ent=ent, px=c[n - 1], why="자료끝"))
    return out


def to_df(d, tr, name):
    rows = []
    for x in tr:
        tb = d["t"][x["ei"]]
        rows.append(dict(cand=name, sym=d["sym"], buy_et=tb.strftime("%Y-%m-%d %H:%M"), day=tb.strftime("%Y-%m-%d"),
                         ses=SESN[int(d["ses"][x["ei"]])], ei=x["ei"], xi=x["xi"], buy_px=x["ent"],
                         sell_et=d["t"][x["xi"]].strftime("%Y-%m-%d %H:%M"), sell_px=x["px"], why=x["why"],
                         ret=x["px"] / x["ent"] - 1))
    return pd.DataFrame(rows)


def win(T, w):
    return T[(T.day >= w[0]) & (T.day <= w[1])]


def rand_exit(d: dict, i: int, stop: float) -> float:
    """i봉 시가 진입 → 같은 청산(RSI 다음 봉 시가 / 손절 종가 다음 봉 시가 / 08시 이후 첫 봉 시가) 수익."""
    o, c, r, tns = d["o"], d["c"], d["r"], d["tns"]
    n = len(o)
    ent = o[i]
    dead = d["dead"][i]
    jd = int(np.searchsorted(tns, dead, side="left"))
    jd = max(jd, i + 1)
    hi = min(jd, n)             # 신호 봉 k 후보: i..jd-1 (k+1 <= jd)
    seg_r = r[i:hi]
    cond = seg_r > 70
    if stop > 0:
        cond = cond | (c[i:hi] <= ent * (1 - stop))
    k = np.argmax(cond) if cond.any() else -1
    j = i + k + 1 if k >= 0 else jd
    if j >= n:
        return c[n - 1] / ent - 1
    return o[j] / ent - 1


def rand_test(Ds, T, w, stop, seed):
    rng = np.random.default_rng(seed)
    cache = {}
    tot = np.zeros(NDRAW)
    per = {}
    for (s, sn), g in T.groupby(["sym", "ses"]):
        d = Ds[s]
        code = {v: k for k, v in SESN.items()}[sn]
        day = np.asarray(d["t"].strftime("%Y-%m-%d"))
        pool = np.where((d["ses"] == code) & (day >= w[0]) & (day <= w[1]))[0]
        key = (s, sn, w, stop)
        if key not in cache:
            cache[key] = np.array([rand_exit(d, int(i), stop) for i in pool])
        rr = cache[key]
        k = len(g)
        idx = np.argsort(rng.random((NDRAW, len(pool))), axis=1)[:, :k] if k <= len(pool) else rng.integers(0, len(pool), (NDRAW, k))
        sm = rr[idx].sum(axis=1)
        tot += sm
        per[s] = per.get(s, 0) + sm
    act = T.ret.mean()
    rm = tot / len(T)
    res = dict(n=len(T), actual=act, rand=float(rm.mean()), diff=float(act - rm.mean()), p=float((rm >= act).mean()))
    for s, sm in per.items():
        sub = T[T.sym == s]
        rs = sm / len(sub)
        res[s] = dict(n=len(sub), actual=float(sub.ret.mean()), rand=float(rs.mean()), diff=float(sub.ret.mean() - rs.mean()), p=float((rs >= sub.ret.mean()).mean()))
    return res


def st(T):
    if len(T) == 0:
        return dict(n=0)
    cs = T.sort_values(["buy_et", "sym"]).ret.cumsum().values
    mdd = float((cs - np.maximum.accumulate(np.r_[0, cs])[1:]).min())
    return dict(n=int(len(T)), sum=float(T.ret.sum()), mean=float(T.ret.mean()), win=float((T.ret > 0).mean()),
                worst=float(T.ret.min()), mdd_cum=mdd)


def main():
    Ds = {s: ED.prep(s) for s in data.SYMS}
    crashD = {s: crash_days(s, "daily") for s in data.SYMS}
    crash3 = {s: crash_days(s, "3m") for s in data.SYMS}
    cands = {}
    for so in (False, True):
        for x in (0.0, 0.05, 0.10):
            for cr in (False, True):
                nm = f"S{'정규끔' if so else '전체'}·T없음·X{'없음' if x == 0 else f'{int(x*100)}%'}·C{'급락쉼' if cr else '없음'}"
                cands[nm] = (so, x, cr)
    T = {}
    for nm, (so, x, cr) in cands.items():
        T[nm] = pd.concat([to_df(Ds[s], sim(Ds[s], so, x, crashD[s] if cr else None), nm) for s in data.SYMS], ignore_index=True)
    # C 급락쉼: 3분봉 종가 기준 변형(정의 모호성 점검)
    T3 = {}
    for nm, (so, x, cr) in cands.items():
        if cr:
            T3[nm] = pd.concat([to_df(Ds[s], sim(Ds[s], so, x, crash3[s]), nm) for s in data.SYMS], ignore_index=True)

    BEST, BASE = "S정규끔·T없음·X5%·C없음", "S전체·T없음·X없음·C없음"
    res = {"step1_definition_only": {}}
    tab = {nm: dict(SEL=st(win(t, SEL)), CONF=st(win(t, CONF)), RQ=st(win(t, RQ))) for nm, t in T.items()}
    res["step1_definition_only"]["cands12"] = tab
    res["step1_definition_only"]["crash_3m_variant"] = {nm: dict(SEL=st(win(t, SEL)), CONF=st(win(t, CONF))) for nm, t in T3.items()}
    rk = sorted(tab, key=lambda k: -tab[k]["SEL"]["sum"])
    res["step1_definition_only"]["sel_rank_12"] = [(k, tab[k]["SEL"]["sum"]) for k in rk]
    res["step1_definition_only"]["crash_days_daily"] = {s: sorted(v for v in crashD[s] if v >= 20260101) for s in data.SYMS}
    res["step1_definition_only"]["crash_days_3m_minus_daily"] = {s: sorted((crash3[s] ^ crashD[s])) for s in data.SYMS}

    rb_sel = rand_test(Ds, win(T[BEST], SEL), SEL, 0.05, 1)
    rb_conf = rand_test(Ds, win(T[BEST], CONF), CONF, 0.05, 2)
    rbase_conf = rand_test(Ds, win(T[BASE], CONF), CONF, 0.0, 3)
    rbase_sel = rand_test(Ds, win(T[BASE], SEL), SEL, 0.0, 4)
    res["step1_definition_only"]["random"] = dict(best_SEL=rb_sel, best_CONF=rb_conf, base_SEL=rbase_sel, base_CONF=rbase_conf)

    # 2단계: 거래 단위 대조 (a2_best_trades.csv)
    A = pd.read_csv(os.path.join(OUT, "a2_best_trades.csv"), encoding="utf-8-sig")
    A = A[A.cand == BEST]
    mine = T[BEST]
    ka = set(zip(A.sym, A.buy_et))
    km = set(zip(mine.sym, mine.buy_et))
    m = mine.merge(A[["sym", "buy_et", "sell_et", "ret", "why"]], on=["sym", "buy_et"], suffixes=("", "_a2"))
    res["step2_trade_match"] = dict(a2_rows=len(A), mine_rows=len(mine), both=len(ka & km), only_a2=sorted(ka - km)[:10], only_mine=sorted(km - ka)[:10],
                                    sell_same=int((m.sell_et == m.sell_et_a2).sum()), why_same=int((m.why == m.why_a2).sum()),
                                    max_ret_diff=float((m.ret - m.ret_a2).abs().max()))

    # 하루·종목 의존 (CONF)
    Cb, C0 = win(T[BEST], CONF), win(T[BASE], CONF)
    bd = Cb.groupby("day").ret.sum().sort_values()
    bd0 = C0.groupby("day").ret.sum()
    days = sorted(set(bd.index) | set(bd0.index))
    loo = {dd: dict(best=float(Cb.ret.sum() - bd.get(dd, 0)), base=float(C0.ret.sum() - bd0.get(dd, 0))) for dd in days}
    res["conf_day"] = dict(best_by_day=bd.round(4).to_dict(), base_by_day=bd0.round(4).to_dict(),
                           leave_one_day_out_best_gt_base_all=bool(all(v["best"] > v["base"] for v in loo.values())),
                           loo_min_gap=float(min(v["best"] - v["base"] for v in loo.values())),
                           key_days={dd: loo.get(dd) for dd in ("2026-11-04", "2026-11-05", "2026-11-24")},
                           best_ex_3days_sum=float(Cb[~Cb.day.isin(["2026-11-04", "2026-11-05", "2026-11-24"])].ret.sum()),
                           base_ex_3days_sum=float(C0[~C0.day.isin(["2026-11-04", "2026-11-05", "2026-11-24"])].ret.sum()))
    res["conf_sym_loo"] = {s: dict(best=float(Cb[Cb.sym != s].ret.sum()), base=float(C0[C0.sym != s].ret.sum())) for s in data.SYMS}
    res["conf_by_sym"] = {s: dict(best=st(Cb[Cb.sym == s]), base=st(C0[C0.sym == s])) for s in data.SYMS}
    res["conf_by_why"] = {k: dict(n=int(len(g)), mean=float(g.ret.mean()), sum=float(g.ret.sum())) for k, g in Cb.groupby("why")}
    # 손절 체결 순서 점검: 손절 거래의 신호 봉 종가 <= 매수가×0.95, 매도가 = 다음 봉 시가, 진입 봉 종가 손절 건수
    sl = mine[mine.why == "손절"]
    chk = []
    for _, x in sl.iterrows():
        d = Ds[x.sym]
        chk.append(dict(ok=bool(d["c"][x.xi - 1] <= x.buy_px * 0.95 + 1e-12 and abs(d["o"][x.xi] - x.sell_px) < 1e-12),
                        entry_bar=bool(x.xi - 1 == x.ei), gap=float(d["o"][x.xi] / (x.buy_px * 0.95) - 1)))
    chk = pd.DataFrame(chk)
    res["stop_check"] = dict(n=int(len(chk)), all_ok=bool(chk.ok.all()), signal_on_entry_bar=int(chk.entry_bar.sum()),
                             exit_vs_stop_level_median=float(chk.gap.median()), exit_vs_stop_level_worst=float(chk.gap.min()))

    # a2.json 36개로 선택 편향·전방 검증 재계산(a2 숫자 사용, 12개는 위 독립값과 대조)
    a2 = json.load(open(os.path.join(OUT, "a2.json"), encoding="utf-8"))
    pc = a2["per_cand"]
    conf36 = {k: v["CONF"]["sum"] for k, v in pc.items()}
    sel36 = {k: v["SEL"]["sum"] for k, v in pc.items()}
    vals = np.array(sorted(conf36.values()))
    res["selection_bias"] = dict(conf_best=conf36[BEST], conf_median36=float(np.median(vals)),
                                 conf_rank_best=int(sorted(conf36, key=lambda k: -conf36[k]).index(BEST) + 1),
                                 conf_rank_base=int(sorted(conf36, key=lambda k: -conf36[k]).index(BASE) + 1),
                                 sel_top6_conf={k: conf36[k] for k in sorted(sel36, key=lambda k: -sel36[k])[:6]},
                                 cross_check_12={k: dict(sel_mine=tab[k]["SEL"]["sum"], sel_a2=sel36[k], conf_mine=tab[k]["CONF"]["sum"], conf_a2=conf36[k],
                                                         n_mine=(tab[k]["SEL"]["n"], tab[k]["CONF"]["n"]), n_a2=(pc[k]["SEL"]["n"], pc[k]["CONF"]["n"])) for k in tab})
    # 전방 검증: 직전 3개월(진입 달) 합 1위를 그달에 — a2 per_cand 월 합으로 다시 계산
    months = [f"2026-{m:02d}" for m in range(1, 13)]
    msum = {k: {mm: pc[k].get(mm, {}).get("sum", 0.0) for mm in months} for k in pc}
    mn = {k: {mm: pc[k].get(mm, {}).get("n", 0) for mm in months} for k in pc}
    order = list(pc.keys())
    wf = []
    for i in range(3, 12):
        mm = months[i]
        prev = months[i - 3:i]
        score = {k: sum(msum[k][p] for p in prev) for k in order}
        top = max(score.values())
        pick = [k for k in order if score[k] == top][0]
        wf.append(dict(month=mm, pick=pick, sum=msum[pick][mm], n=mn[pick][mm], base=msum[BASE][mm]))
    res["walk_forward_recalc"] = dict(rows=wf, total=float(sum(x["sum"] for x in wf)), base_total=float(sum(x["base"] for x in wf)),
                                      matches_a2=[x["pick"] == y["pick"] and abs(x["sum"] - y["sum"]) < 1e-9 for x, y in zip(wf, a2["walk_forward"])])
    # 무작위 차이의 하루·종목 의존: 칸(종목·세션) 풀 평균 수익을 기대값으로 두고 하루씩/종목씩 뺀 차이
    cellm = {}
    for (s, sn) in set(zip(Cb.sym, Cb.ses)):
        d = Ds[s]
        day = np.asarray(d["t"].strftime("%Y-%m-%d"))
        pool = np.where((d["ses"] == {v: k for k, v in SESN.items()}[sn]) & (day >= CONF[0]) & (day <= CONF[1]))[0]
        cellm[(s, sn)] = float(np.mean([rand_exit(d, int(i), 0.05) for i in pool]))
    Cb2 = Cb.assign(exp=[cellm[(a, b)] for a, b in zip(Cb.sym, Cb.ses)])
    full = float((Cb2.ret - Cb2.exp).mean())
    dl = {dd: float((g.ret - g.exp).mean()) for dd, g in ((dd, Cb2[Cb2.day != dd]) for dd in sorted(Cb2.day.unique()))}
    sl_ = {s: float((Cb2[Cb2.sym != s].ret - Cb2[Cb2.sym != s].exp).mean()) for s in data.SYMS}
    res["conf_rand_diff_loo"] = dict(full_expected_diff=full, day_loo_min=min(dl.values()), day_loo_max=max(dl.values()),
                                     day_loo_n_ge0=int(sum(v >= 0 for v in dl.values())), n_days=len(dl),
                                     day_loo_top={k: dl[k] for k in sorted(dl, key=lambda k: -dl[k])[:3]}, sym_loo=sl_)
    b_c, b0_c = tab[BEST]["CONF"], tab[BASE]["CONF"]
    wfr = res["walk_forward_recalc"]
    res["verdict_independent"] = dict(
        conf_sum_gt_base=bool(b_c["sum"] > b0_c["sum"]), conf_sum=(b_c["sum"], b0_c["sum"]),
        conf_rand_diff_ge0=bool(rb_conf["diff"] >= 0), conf_rand_diff=rb_conf["diff"], conf_rand_p=rb_conf["p"],
        wf_beats_base=bool(wfr["total"] > wfr["base_total"]), wf=(wfr["total"], wfr["base_total"]),
        adopt=bool(b_c["sum"] > b0_c["sum"] and rb_conf["diff"] >= 0 and wfr["total"] > wfr["base_total"]),
        note="T 걸개 후보 24개는 독립 구현하지 않았다(a2_grid 코드 검토 + a2 단위 시험으로 대신). 전방 검증은 a2 per_cand 월 합으로 재계산.")
    with open(os.environ.get("A2RAW", os.path.join(OUT, "verify_a2.json")), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    return res


if __name__ == "__main__":
    r = main()
    s1 = r["step1_definition_only"]
    for k in ("S정규끔·T없음·X5%·C없음", "S전체·T없음·X없음·C없음"):
        print(k, s1["cands12"][k])
    print("rank12", [(a, round(b, 3)) for a, b in s1["sel_rank_12"]])
    print("rand", json.dumps(s1["random"], ensure_ascii=False, default=str)[:3000])
    for key in ("step2_trade_match", "conf_day", "conf_sym_loo", "conf_by_why", "stop_check", "selection_bias", "walk_forward_recalc"):
        print(key, json.dumps(r[key], ensure_ascii=False, default=str)[:3500])
    print("crash3", s1["crash_3m_variant"])
    print("crashdays", s1["crash_days_daily"], s1["crash_days_3m_minus_daily"])
