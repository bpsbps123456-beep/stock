"""지표 B '5일저가선' 11월 이후 점검 (BRIEF.md 사전 등록, 2026-12-09).

명세 = box_trade/box_low_line.pine 의 simL(). 아래 simulate()가 그 한 줄씩 미러다(대응표는 MIRROR_TABLE).
자료 = code/data.py 하나(3분봉 연장 04:00~20:00 ET, 주간거래 봉 없음).
1순위 = 11/2~12/8 진입 거래의 거래당 평균(비용 0%) - 무작위 진입 평균.
  무작위 = 같은 종목·같은 정규장 30분 칸(9:30~10:00, ...)의 같은 창 안 아무 3분봉 시가 진입, 같은 청산
  (봉 시작 11:00 ET 전이면 +2% 목표, 아니면/못 닿으면 매수 뒤 첫 한국 08:00 이후 첫 봉 시가). 건수 맞춰 2,000번.
  p = 무작위 평균 >= 실제 평균 비율(역효과 쪽 p = 무작위 평균 <= 실제 평균 비율).
사용: PYTHONIOENCODING=utf-8 py eval_line5.py → results/line5_trades.csv, line5.json, line5_summary.txt
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402

N_DAYS, DEPTH, TP_PCT, TP_CUT_H, DEAD_HR = 5, 3.0, 2.0, 11, 8     # Pine 기본값
REPS, SEED = 2000, 20261209
# 정규장 13:00 ET 조기 마감일(자료에서 13:00~16:00 거래량이 오전의 4~7%로 확인). data.bars는 분 기준(9:30~16:00)으로
# reg를 붙여 이 날 13:00 뒤 봉도 정규장으로 표시한다 → 트레이딩뷰 session.ismarket과 맞추려고 여기서 거른다.
HALF_DAYS = {pd.Timestamp("2025-12-24").date(), pd.Timestamp("2026-11-27").date()}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

MIRROR_TABLE = [
    ("var array lows / dLow / dDay / dFull", "lows(list), d_low, d_day, d_full — 봉 루프 바깥 상태"),
    ("etDay = 뉴욕 날짜, etMin = 뉴욕 시*60+분", "et_day = t.date(), et_min = hour*60+minute (인덱스가 ET)"),
    ("reg = session.ismarket", "reg = data.bars().reg 그리고 조기 마감일(2025-12-24, 2026-11-27) 13:00 뒤 제외"),
    ("reg & etDay != dDay: dFull이면 어제 dLow를 lows에 push, nDays 넘으면 shift", "같은 순서, lows 길이 5 유지"),
    ("dFull := bar_index > 0 or etMin <= 570", "d_full = (i > 0) or et_min <= 570 (첫 봉이 정규장 중간이면 그날 제외)"),
    ("dLow := low (새 날) / math.min(dLow, low)", "같음"),
    ("reg: L = nLow >= nDays ? array.min(lows) : na", "같음(정규장 밖 미리보기 L은 매매에 안 쓰여 생략)"),
    ("P = L * (1 - depth/100)", "P = L * 0.97"),
    ("if hold: time >= dead → open/ent-1 매도", "같음(먼저 정리 시각 확인)"),
    ("else if tp 있고 bar_index > ei 이고 high >= tp → max(open,tp)/ent-1", "같음(정규장·연장 봉 모두 목표 확인)"),
    ("else if reg and etDay != lastDay and P 있음 and low <= P → 매수", "같음(보유 중·매도 봉에는 매수 안 함)"),
    ("ent = min(open, P), tp = etMin < 660 ? ent*1.02 : na", "같음"),
    ("t0 = 서울 날짜 08:00, dead = time >= t0 ? t0+1일 : t0", "같음(서울은 일광절약 없음)"),
    ("lastDay := etDay", "같음(그 ET 날짜 첫 매수만)"),
]


TV_CHECK = ("2026-12-09 트레이딩뷰 계산 서버(정규장 봉만, AMEX:SOXL 15분 차트, simL() 그대로 + 매수 봉 ET분·체결가·P 출력): "
            "11월 매수 7건 모두 같은 날·같은 3분봉(15:30, 10:48, 09:30, 10:33, 09:30, 09:30, 09:30). 체결가 차이: 지정가 체결 4건 중 3건 일치, "
            "11/17 46.9286 대 46.9190(-0.02%, 직전 저가 0.01 차이), 시가 체결 3건 56.90 대 56.86, 27.01 대 27.00, 33.78 대 33.765(첫 체결 차이, 0.07% 이내). "
            "서버는 연장 봉이 없어 청산(한국 08:00)은 대조 못 함.")


def prep(sym: str) -> pd.DataFrame:
    b = data.bars(sym, 3, "ext").copy()
    t = b.index
    b["et_min"] = t.hour * 60 + t.minute
    b["et_day"] = [x.date() for x in t]
    half = np.array([d in HALF_DAYS for d in b["et_day"]])
    b["reg"] = b["reg"].to_numpy() & ~(half & (b["et_min"].to_numpy() >= 780))
    kst = t.tz_convert("Asia/Seoul")
    t0 = kst.normalize() + pd.Timedelta(hours=DEAD_HR)
    dead = np.where(kst >= t0, (t0 + pd.Timedelta(days=1)).as_unit("ns").asi8, t0.as_unit("ns").asi8)
    b["dead_ns"] = dead
    b["t_ns"] = t.as_unit("ns").asi8
    return b


def simulate(b: pd.DataFrame) -> tuple[list[dict], np.ndarray]:
    """Pine simL() 한 봉씩. 반환: 거래 목록, 봉마다 P(정규장만)."""
    o, h, lo = (b[k].to_numpy(float) for k in ("Open", "High", "Low"))
    reg = b["reg"].to_numpy(bool)
    et_min = b["et_min"].to_numpy()
    et_day = b["et_day"].to_numpy()
    tns, dead_of = b["t_ns"].to_numpy(), b["dead_ns"].to_numpy()
    lows: list[float] = []
    d_low, d_day, d_full = np.nan, None, False
    hold, ent, ei, bt, tp, dead, last_day = False, np.nan, 0, 0, np.nan, 0, None
    trades: list[dict] = []
    p_arr = np.full(len(o), np.nan)
    cur = None
    for i in range(len(o)):
        if reg[i]:
            if et_day[i] != d_day:
                if not np.isnan(d_low) and d_full:
                    lows.append(d_low)
                    if len(lows) > N_DAYS:
                        lows.pop(0)
                d_full = (i > 0) or et_min[i] <= 570
                d_low = lo[i]
                d_day = et_day[i]
            else:
                d_low = min(d_low, lo[i])
        L = (min(lows) if len(lows) >= N_DAYS else np.nan) if reg[i] else np.nan
        P = L * (1 - DEPTH / 100)
        if reg[i]:
            p_arr[i] = P
        if hold:
            sell, px, why = False, np.nan, ""
            if tns[i] >= dead:
                px, sell, why = o[i], True, "dead"
            elif not np.isnan(tp) and i > ei and h[i] >= tp:
                px, sell, why = max(o[i], tp), True, "tp"
            if sell:
                hold = False
                cur.update(exit_i=i, exit_px=px, exit_why=why, ret=px / ent - 1)
                trades.append(cur)
                cur = None
        elif reg[i] and et_day[i] != last_day and not np.isnan(P) and lo[i] <= P:
            ent = min(o[i], P)
            ei, bt = i, tns[i]
            tp = ent * (1 + TP_PCT / 100) if et_min[i] < TP_CUT_H * 60 else np.nan
            dead = dead_of[i]
            hold = True
            last_day = et_day[i]
            cur = dict(entry_i=i, fill=ent, L=L, P=P, gap=bool(o[i] < P), tp_on=not np.isnan(tp), tp_px=tp, dead_ns=dead)
    if hold:   # 자료 끝(12/08 19:59 ET)에서 마지막 종가로 끝낸다(BRIEF)
        c = b["Close"].to_numpy(float)
        cur.update(exit_i=len(o) - 1, exit_px=c[-1], exit_why="data_end", ret=c[-1] / cur["fill"] - 1)
        trades.append(cur)
    return trades, p_arr


def exit_ret(b, i, ent, tp_on, o, h, tns, dead_of, close):
    """무작위·검산용: i봉 시가류 진입 ent → Pine과 같은 청산. (수익률, 사유)"""
    d = int(np.searchsorted(tns, dead_of[i], side="left"))
    if tp_on:
        tg = ent * (1 + TP_PCT / 100)
        seg = h[i + 1:d] if d < len(h) else h[i + 1:]
        hit = np.nonzero(seg >= tg)[0]
        if len(hit):
            k = i + 1 + hit[0]
            return max(o[k], tg) / ent - 1, "tp"
    if d >= len(o):
        return close[-1] / ent - 1, "data_end"
    return o[d] / ent - 1, "dead"


def random_pool(b: pd.DataFrame) -> pd.DataFrame:
    """정규장 3분봉마다 시가 진입 수익(같은 청산). 30분 칸 slot, ET 날짜."""
    o, h, c = (b[k].to_numpy(float) for k in ("Open", "High", "Close"))
    tns, dead_of = b["t_ns"].to_numpy(), b["dead_ns"].to_numpy()
    reg = b["reg"].to_numpy(bool)
    et_min = b["et_min"].to_numpy()
    idx = np.nonzero(reg)[0]
    rets = np.empty(len(idx))
    for j, i in enumerate(idx):
        rets[j] = exit_ret(b, i, o[i], et_min[i] < TP_CUT_H * 60, o, h, tns, dead_of, c)[0]
    return pd.DataFrame({"day": b["et_day"].to_numpy()[idx], "slot": (et_min[idx] - 570) // 30, "ret": rets})


def cost_adj(r, c):
    return (1 + np.asarray(r, float)) * (1 - c) / (1 + c) - 1


def rand_test(tr: pd.DataFrame, pools: dict, d0, d1, rng, cost=0.0):
    """tr: 이 창의 실제 거래(sym, slot, ret). 반환 dict(n, actual, rand, diff, p_ge, p_le)."""
    n = len(tr)
    if n == 0:
        return dict(n=0, actual=None, rand=None, diff=None, p_ge=None, p_le=None, note="거래 0건")
    sims = np.zeros(REPS)
    for (s, sl), g in tr.groupby(["sym", "slot"]):
        pl = pools[s]
        pv = pl[(pl.day >= d0) & (pl.day <= d1) & (pl.slot == sl)].ret.to_numpy()
        if len(pv) == 0:
            return dict(n=n, actual=None, rand=None, diff=None, p_ge=None, p_le=None, note=f"{s} 칸 {sl} 무작위 후보 0")
        pv = cost_adj(pv, cost)
        draws = pv[rng.integers(0, len(pv), size=(REPS, len(g)))]
        sims += draws.sum(axis=1)
    sims /= n
    act = float(cost_adj(tr.ret.to_numpy(), cost).mean())
    return dict(n=n, actual=act, rand=float(sims.mean()), diff=act - float(sims.mean()),
                p_ge=float((sims >= act).mean()), p_le=float((sims <= act).mean()))


def stats(t: pd.DataFrame) -> dict:
    if len(t) == 0:
        return dict(n=0)
    r = t.ret.to_numpy()
    out = dict(n=len(t), win=float((r > 0).mean()), mean=float(r.mean()), sum=float(r.sum()),
               comp=float(np.prod(1 + r) - 1), worst=float(r.min()), best=float(r.max()),
               tp_on=int(t.tp_on.sum()), tp_hit=int((t.exit_why == "tp").sum()))
    out["tp_hit_rate"] = out["tp_hit"] / out["tp_on"] if out["tp_on"] else None
    bd = t.groupby("et_day").ret.sum()
    top = bd.idxmax()
    rest = t[t.et_day != top]
    out["top_day"] = str(top)
    out["mean_ex_top_day"] = float(rest.ret.mean()) if len(rest) else None
    for c in data.COST_SENS:
        rc = cost_adj(r, c)
        out[f"mean_cost{c}"] = float(rc.mean())
        out[f"comp_cost{c}"] = float(np.prod(1 + rc) - 1)
    return out


def indep_check(sym: str, b: pd.DataFrame, tr: pd.DataFrame) -> dict:
    """독립 검산: L을 yfinance 일봉 저가(직전 5거래일)로 따로 구해 매수일·체결가를 비교(보유 상태 무시, 하루 첫 닿음)."""
    dl = data.daily(sym)
    dl = dl[dl.index >= "2025-12-10"]
    days = [x.date() for x in dl.index]
    lowv = dl.Low.to_numpy(float)
    Lmap = {days[k]: lowv[k - 5:k].min() for k in range(5, len(days))}
    reg = b[b.reg]
    rows = []
    for d, g in reg.groupby("et_day"):
        if d not in Lmap or str(d) < data.Y2026:
            continue
        P = Lmap[d] * 0.97
        hit = g[g.Low <= P]
        if len(hit):
            rows.append((d, hit.index[0], min(hit.Open.iloc[0], P)))
    ind = pd.DataFrame(rows, columns=["et_day", "t", "fill"]).set_index("et_day")
    mine = tr[tr.et_day >= pd.Timestamp(data.Y2026).date()].set_index("et_day")
    both = mine.index.intersection(ind.index)
    same_t = sum(1 for d in both if mine.loc[d, "buy_et"] == ind.loc[d, "t"].strftime("%Y-%m-%d %H:%M"))
    maxdiff = max((abs(mine.loc[d, "fill"] / ind.loc[d, "fill"] - 1) for d in both), default=0.0)
    only_ind = sorted(set(ind.index) - set(mine.index))
    only_mine = sorted(set(mine.index) - set(ind.index))
    return dict(mirror_days=len(mine), indep_days=len(ind), both=len(both), same_bar=same_t,
                max_fill_diff=float(maxdiff), only_indep=[str(x) for x in only_ind][:20],
                only_mirror=[str(x) for x in only_mine][:20])


def main():
    rng = np.random.default_rng(SEED)
    allt, pools, checks = [], {}, {}
    for s in data.SYMS:
        b = prep(s)
        tr, _ = simulate(b)
        o, h, c = (b[k].to_numpy(float) for k in ("Open", "High", "Close"))
        tns, dead_of, et_min = b["t_ns"].to_numpy(), b["dead_ns"].to_numpy(), b["et_min"].to_numpy()
        idx = b.index
        rows = []
        for x in tr:
            i, k = x["entry_i"], x["exit_i"]
            # 검산: 시뮬레이터의 청산 = 같은 진입을 exit_ret()에 넣은 청산
            r2, w2 = exit_ret(b, i, x["fill"], x["tp_on"], o, h, tns, dead_of, c)
            assert abs(r2 - x["ret"]) < 1e-12 and w2 == x["exit_why"], (s, idx[i], r2, x["ret"])
            seg_lo = b["Low"].to_numpy(float)[i:k + 1]
            rows.append(dict(sym=s, et_day=b["et_day"].iloc[i], buy_et=idx[i].strftime("%Y-%m-%d %H:%M"),
                             buy_kst=idx[i].tz_convert("Asia/Seoul").strftime("%Y-%m-%d %H:%M"),
                             sell_et=idx[k].strftime("%Y-%m-%d %H:%M"),
                             sell_kst=idx[k].tz_convert("Asia/Seoul").strftime("%Y-%m-%d %H:%M"),
                             L=x["L"], P=x["P"], open=o[i], fill=x["fill"], gap=x["gap"], tp_on=x["tp_on"], tp_px=x["tp_px"],
                             exit_px=x["exit_px"], exit_why=x["exit_why"], ret=x["ret"],
                             mae=float(seg_lo.min() / x["fill"] - 1), slot=int((et_min[i] - 570) // 30),
                             hold_min=int((idx[k] - idx[i]).total_seconds() // 60)))
        t = pd.DataFrame(rows)
        # 매수 다음 거래일 정규장 저가·종가(설명용 사후 값)
        rg = b[b.reg]
        dd = rg.groupby("et_day").agg(lo=("Low", "min"), cl=("Close", "last"))
        dlist = list(dd.index)
        nlo, ncl = [], []
        for d, f in zip(t.et_day, t.fill):
            j = dlist.index(d)
            if j + 1 < len(dlist):
                nlo.append(dd.lo.iloc[j + 1] / f - 1)
                ncl.append(dd.cl.iloc[j + 1] / f - 1)
            else:
                nlo.append(np.nan)
                ncl.append(np.nan)
        t["next_day_low"] = nlo
        t["next_day_close"] = ncl
        allt.append(t)
        pools[s] = random_pool(b)
        checks[s] = indep_check(s, b, t)
    T = pd.concat(allt, ignore_index=True)
    T["month"] = [d.month for d in T.et_day]
    os.makedirs(OUT, exist_ok=True)
    T.drop(columns=["month"]).to_csv(os.path.join(OUT, "line5_trades.csv"), index=False, encoding="utf-8", float_format="%.6g")

    D = lambda x: pd.Timestamp(x).date()  # noqa: E731
    windows = {"본평가 11/02~12/08": (D(data.EVAL0), D(data.EVAL1)),
               "2026 1~10월 01/02~10/30": (D(data.Y2026), D("2026-10-30")),
               "최근 분기 09/01~12/08": (D(data.RECENT_Q), D(data.EVAL1))}
    for m in range(1, 13):
        a = D(f"2026-{m:02d}-01") if m > 1 else D(data.Y2026)
        e = (pd.Timestamp(f"2026-{m:02d}-01") + pd.offsets.MonthEnd(0)).date() if m < 12 else D(data.EVAL1)
        windows[f"2026-{m:02d}"] = (a, e)

    res = {"windows": {}}
    for name, (a, e) in windows.items():
        w = T[(T.et_day >= a) & (T.et_day <= e)]
        ent = {"pooled": {"stats": stats(w), "rand": rand_test(w, pools, a, e, rng)}}
        if name.startswith("본평가") or name.startswith("2026 1~10") or name.startswith("최근"):
            ent["per_sym"] = {s: {"stats": stats(w[w.sym == s]), "rand": rand_test(w[w.sym == s], pools, a, e, rng)} for s in data.SYMS}
            # 상위 하루 뺀 평균(4종목 합친 거래 기준)
        if name.startswith("본평가"):
            ent["cost"] = {str(c): rand_test(w, pools, a, e, rng, cost=c) for c in data.COST_SENS}
            ent["per_sym_cost"] = {s: {str(c): rand_test(w[w.sym == s], pools, a, e, rng, cost=c) for c in data.COST_SENS} for s in data.SYMS}
            bd = w.groupby("et_day").ret.sum().sort_values(ascending=False)
            ent["daily_sum_top3"] = [(str(k), float(v), int((w.et_day == k).sum())) for k, v in bd.head(3).items()]
            ent["daily_sum_bottom3"] = [(str(k), float(v), int((w.et_day == k).sum())) for k, v in bd.tail(3).items()]
            ent["equal_acct_comp"] = float(np.mean([np.prod(1 + w[w.sym == s].ret.to_numpy()) - 1 for s in data.SYMS]))
            nd = w.dropna(subset=["next_day_low"])
            ent["next_day"] = dict(n=len(nd), low_below_fill=int((nd.next_day_low < 0).sum()),
                                   low_below_fill_3pct=int((nd.next_day_low < -0.03).sum()),
                                   close_below_fill=int((nd.next_day_close < 0).sum()),
                                   median_next_low=float(nd.next_day_low.median()) if len(nd) else None,
                                   worst_next_low=float(nd.next_day_low.min()) if len(nd) else None)
            ent["gap_fills"] = int(w.gap.sum())
            # 설명용(판정에 안 씀): 일별 합 최악 하루를 뺀 1순위
            worst = bd.index[-1]
            ww = w[w.et_day != worst]
            ent["ex_worst_day"] = dict(day=str(worst), rand=rand_test(ww, pools, a, e, rng),
                                       per_sym={s_: rand_test(ww[ww.sym == s_], pools, a, e, rng) for s_ in data.SYMS})
            ent["by_exit"] = {k: dict(n=len(g), mean=float(g.ret.mean())) for k, g in w.groupby("exit_why")}
            ent["by_tp_on"] = {str(k): dict(n=len(g), mean=float(g.ret.mean())) for k, g in w.groupby("tp_on")}
        res["windows"][name] = ent

    # 판정(BRIEF §3 기계 적용, 최종 문구는 사람이 확인)
    ev = res["windows"]["본평가 11/02~12/08"]
    pr = ev["pooled"]["rand"]
    pre = res["windows"]["2026 1~10월 01/02~10/30"]["pooled"]["rand"]
    dirs = {s: (v["rand"]["diff"] if v["rand"]["diff"] is not None else None) for s, v in ev["per_sym"].items()}
    pos = sum(1 for v in dirs.values() if v is not None and v > 0)
    neg = sum(1 for v in dirs.values() if v is not None and v < 0)
    if pr["diff"] is None:
        verdict = "판정 불가"
    elif pr["diff"] < 0 and pr["p_le"] <= 0.10:
        verdict = "역효과"
    elif pr["diff"] > 0 and pr["p_ge"] <= 0.10 and pos >= 3 and not (pre["diff"] is not None and pre["diff"] < 0):
        verdict = "의미 있음"
    elif pr["diff"] > 0 and (pos >= 2):
        verdict = "약함"
    else:
        verdict = "의미 없음"
    res["verdict_auto"] = dict(verdict=verdict, pooled_diff=pr["diff"], p_ge=pr["p_ge"], p_le=pr["p_le"],
                               syms_pos=pos, syms_neg=neg, pre_diff=pre["diff"])
    res["indep_check"] = checks
    res["tv_server_check"] = TV_CHECK
    res["mirror_table"] = MIRROR_TABLE
    nov = T[(T.et_day >= D(data.EVAL0)) & (T.et_day <= D(data.EVAL1))]
    res["nov_samples"] = nov[["sym", "buy_et", "buy_kst", "L", "P", "fill", "sell_et", "sell_kst", "exit_px", "exit_why", "ret"]] \
        .head(40).to_dict(orient="records")
    res["params"] = dict(n_days=N_DAYS, depth=DEPTH, tp=TP_PCT, tp_cut_h=TP_CUT_H, dead_hr_kst=DEAD_HR, reps=REPS, seed=SEED,
                         half_days=[str(x) for x in sorted(HALF_DAYS)])
    # 옛 5분봉 전방 검증(box_trade forward_line5d, MU만 겹침)과 매수일 비교
    old_p = os.path.join(data.ROOT, "data/derived/analysis/box_trade/results/forward_line5d_trades.csv")
    if os.path.exists(old_p):
        old = pd.read_csv(old_p)
        old = old[old.sym.isin(data.SYMS)]
        cmp_rows = []
        for _, r in old.iterrows():
            m = T[(T.sym == r.sym) & (T.et_day == D(r.day))]
            cmp_rows.append(dict(sym=r.sym, day=r.day, old_time=r.time, old_fill=float(r.fill), old_ret=float(r.ret),
                                 new_time=m.buy_et.iloc[0][11:] if len(m) else None,
                                 new_fill=float(m.fill.iloc[0]) if len(m) else None,
                                 new_ret=float(m.ret.iloc[0]) if len(m) else None))
        res["old_forward_cmp"] = cmp_rows
    with open(os.path.join(OUT, "line5.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    write_summary(res, T)


def pct(x, d=2):
    return "못 잼" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:+.{d}f}%"


def write_summary(res, T):
    L = ["5일저가선(지표 B) 11월 이후 점검 — BRIEF.md 사전 등록, 비용 0% 본값, 3분봉 연장(data.py)", ""]
    ev = res["windows"]["본평가 11/02~12/08"]
    for name in ["본평가 11/02~12/08", "2026 1~10월 01/02~10/30", "최근 분기 09/01~12/08"]:
        w = res["windows"][name]
        r, s = w["pooled"]["rand"], w["pooled"]["stats"]
        L.append(f"[{name}] 4종목 합: {r['n']}건 실제 {pct(r['actual'])} 무작위 {pct(r['rand'])} 차이 {pct(r['diff'])} "
                 f"p(무작위>=실제) {r['p_ge'] if r['p_ge'] is None else round(r['p_ge'], 3)} p(<=) {r['p_le'] if r['p_le'] is None else round(r['p_le'], 3)}"
                 f" | 승률 {pct(s.get('win'), 0) if s['n'] else '-'} 합 {pct(s.get('sum'), 1) if s['n'] else '-'} 최악 {pct(s.get('worst'), 1) if s['n'] else '-'}")
        for sym, v in w["per_sym"].items():
            st, rr = v["stats"], v["rand"]
            if st["n"] == 0:
                L.append(f"   {sym}: 0건")
                continue
            L.append(f"   {sym}: {st['n']}건 실제 {pct(st['mean'])} 무작위 {pct(rr['rand'])} 차이 {pct(rr['diff'])} p {rr['p_ge']:.3f}"
                     f" | 승률 {st['win']:.0%} 합 {pct(st['sum'], 1)} 복리 {pct(st['comp'], 1)} 최악 {pct(st['worst'], 1)}"
                     f" 목표 {st['tp_hit']}/{st['tp_on']} 상위하루뺌 {pct(st['mean_ex_top_day'])}")
        L.append("")
    s = ev["pooled"]["stats"]
    L.append(f"본평가 보조: 상위 하루({s['top_day']}) 뺀 평균 {pct(s['mean_ex_top_day'])}, 목표 도달 {s['tp_hit']}/{s['tp_on']}, "
             f"종목별 독립 계좌 복리 평균 {pct(ev['equal_acct_comp'], 1)}, 갭(시가<P) 체결 {ev['gap_fills']}건")
    L.append(f"  청산별: " + ", ".join(f"{k} {v['n']}건 {pct(v['mean'])}" for k, v in ev["by_exit"].items()))
    L.append(f"  일별 합 상위 3: " + ", ".join(f"{d} {pct(v, 1)}({n}건)" for d, v, n in ev["daily_sum_top3"]))
    L.append(f"  일별 합 하위 3: " + ", ".join(f"{d} {pct(v, 1)}({n}건)" for d, v, n in ev["daily_sum_bottom3"]))
    nd = ev["next_day"]
    L.append(f"  매수 다음 거래일(사후 설명값): 저가가 매수가 아래 {nd['low_below_fill']}/{nd['n']}, 3% 넘게 아래 {nd['low_below_fill_3pct']}, "
             f"종가가 매수가 아래 {nd['close_below_fill']}, 중앙 {pct(nd['median_next_low'])}, 최악 {pct(nd['worst_next_low'])}")
    xw = ev["ex_worst_day"]
    L.append(f"  설명용(판정 안 씀) 최악 하루 {xw['day']} 뺌: {xw['rand']['n']}건 실제 {pct(xw['rand']['actual'])} 차이 {pct(xw['rand']['diff'])} p {xw['rand']['p_ge']:.3f}; "
             + ", ".join(f"{k} {pct(v['diff'])}" for k, v in xw["per_sym"].items()))
    L.append("  비용 민감도(편도): " + ", ".join(f"{float(c) * 100:.2f}% 실제 {pct(v['actual'])} 차이 {pct(v['diff'])} p {v['p_ge']:.3f}"
                                              for c, v in ev["cost"].items()))
    L.append("")
    L.append("2026 달별(4종목 합): 달 건수 실제 무작위 차이 p")
    for m in range(1, 13):
        w = res["windows"][f"2026-{m:02d}"]["pooled"]["rand"]
        if w["n"] == 0:
            L.append(f"  {m:>2}월 0건")
            continue
        L.append(f"  {m:>2}월 {w['n']:>3} {pct(w['actual'])} {pct(w['rand'])} {pct(w['diff'])} {w['p_ge']:.3f}")
    L.append("")
    va = res["verdict_auto"]
    L.append(f"BRIEF §3 기계 판정: {va['verdict']} (차이 {pct(va['pooled_diff'])}, p {va['p_ge']}, 양(+) 종목 {va['syms_pos']}/4, 1~10월 차이 {pct(va['pre_diff'])})")
    L.append("")
    L.append("독립 검산(yfinance 일봉 저가로 L, 보유 무시, 2026): " + "; ".join(
        f"{k} 미러 {v['mirror_days']}일·검산 {v['indep_days']}일·같은 날 {v['both']}·같은 봉 {v['same_bar']}·체결가 최대차 {v['max_fill_diff'] * 100:.3f}%"
        f" 검산만 {v['only_indep']} 미러만 {v['only_mirror']}" for k, v in res["indep_check"].items()))
    L.append("")
    L.append("트레이딩뷰 서버 대조: " + res["tv_server_check"])
    L.append("")
    L.append("11월 매수 표본(트레이딩뷰 대조용, ET/KST):")
    for r in res["nov_samples"]:
        L.append(f"  {r['sym']} 매수 {r['buy_et']} ET({r['buy_kst']} KST) P {r['P']:.4f} 체결 {r['fill']:.4f} → {r['sell_et']} ET {r['exit_why']} {r['exit_px']:.4f} {pct(r['ret'])}")
    text = "\n".join(L) + "\n"
    with open(os.path.join(OUT, "line5_summary.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
