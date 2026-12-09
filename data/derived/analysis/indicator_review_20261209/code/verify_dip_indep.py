"""독립 검토: A 이격매수매도(dip_scalper.pine) · B 5일저가선(box_low_line.pine) — 2026-12-09.

BRIEF.md와 두 Pine만 보고 다시 만든 매매(평가 코드 eval_dip.py·eval_line5.py를 보기 전에 1부를 씀).
1부: 두 지표 매매 재현, 11/2~12/8 종목별 거래 수·평균·합, 무작위 대조(2,000번).
2부(compare): 평가 결과 CSV와 거래 단위 대조. 3부(refute): 반박 시도.
비용 본값 0%. 편도 0.1%·0.25%는 민감도.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402

ET = data.ET
KST = "Asia/Seoul"
E0 = pd.Timestamp(data.EVAL0).tz_localize(ET)
E1 = pd.Timestamp(data.EVAL1).tz_localize(ET) + pd.Timedelta(days=1)  # 12/08 끝까지
GAP = {"SOXL": 3.0, "SOXS": 3.0, "KORU": 3.0, "MU": 2.0}               # Pine levList 기본값: SOXL·SOXS·KORU는 3%, MU는 2%
N_DRAW = 2000
SEED = 7319


# ── 공용 ───────────────────────────────────────────────
def pine_ema(x: np.ndarray, n: int) -> np.ndarray:
    a = 2.0 / (n + 1)
    out = np.empty_like(x)
    s = np.nan
    for i, v in enumerate(x):
        s = v if np.isnan(s) else a * v + (1 - a) * s
        out[i] = s
    return out


def pine_rsi(c: np.ndarray, n: int = 14) -> np.ndarray:
    ch = np.diff(c, prepend=np.nan)
    up = np.where(ch > 0, ch, 0.0)
    dn = np.where(ch < 0, -ch, 0.0)
    out = np.full_like(c, np.nan)
    au = ad = np.nan
    for i in range(1, len(c)):
        if i < n:
            continue
        if i == n:
            au, ad = up[1:n + 1].mean(), dn[1:n + 1].mean()
        else:
            au = (au * (n - 1) + up[i]) / n
            ad = (ad * (n - 1) + dn[i]) / n
        out[i] = 100.0 if ad == 0 else (0.0 if au == 0 else 100 - 100 / (1 + au / ad))
    return out


def dead_time(t: pd.Timestamp) -> pd.Timestamp:
    """매수 뒤 처음 오는 한국 08:00 (Pine: time >= t0 ? t0 + 1일 : t0)."""
    k = t.tz_convert(KST)
    t0 = k.normalize() + pd.Timedelta(hours=8)
    return t0 + pd.Timedelta(days=1) if t >= t0 else t0


def ses_of(m: int, reg: bool) -> int:
    return 0 if reg else (1 if 240 <= m < 570 else (2 if (m >= 1200 or m < 240) else 3))


def prep(sym: str) -> pd.DataFrame:
    b = data.bars(sym, 3, "ext").copy()
    b["m"] = b.index.hour * 60 + b.index.minute
    return b


# ── A 이격매수매도 ─────────────────────────────────────────
def sim_dip(sym: str, b: pd.DataFrame):
    o, h, l, c = (b[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    reg = b["reg"].to_numpy()
    t = b.index
    m = b["m"].to_numpy()
    ema = pine_ema(c, 60)
    r = pine_rsi(c, 14)
    gap = GAP[sym]
    n = len(b)
    hold = False
    ent = np.nan
    ei = 0
    dead = None
    regC0 = regC1 = regC2 = np.nan
    regDay = None
    trades = []
    cur = None
    days = b["day"].to_numpy()
    for i in range(n):
        if reg[i]:
            if regDay is None or days[i] != regDay:
                regC2, regC1, regDay = regC1, regC0, days[i]
            regC0 = c[i]
        hot = reg[i] and not np.isnan(regC2) and regC1 / regC2 - 1 >= 0.07
        lvl = ema[i - 1] * (1 - gap / 100) if i > 0 else np.nan
        if hold:
            rsi_sell = i - 1 >= ei and r[i - 1] > 70
            time_sell = t[i] >= dead
            if rsi_sell or time_sell:
                cur.update(xt=t[i], xp=o[i], why="rsi" if rsi_sell else "8am", ret=o[i] / ent - 1)
                trades.append(cur)
                hold = False
        elif not hot and not np.isnan(lvl) and l[i] <= lvl:
            ent = min(o[i], lvl)
            ei = i
            dead = dead_time(t[i])
            hold = True
            cur = dict(sym=sym, et=t[i], ep=ent, lvl=lvl, open=o[i], ses=ses_of(int(m[i]), bool(reg[i])), ebar=i,
                       vol=float(b["Volume"].iloc[i]), low=l[i])
    if hold:
        cur.update(xt=t[n - 1], xp=c[n - 1], why="end", ret=c[n - 1] / ent - 1)
        trades.append(cur)
    tr = pd.DataFrame(trades)
    return tr, ema, r


def dip_exit_table(b: pd.DataFrame, r: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """bar idx 시가에 들어갔을 때 Pine 청산 규칙(RSI 직전 봉 > 70 또는 한국 08:00)으로 난 수익."""
    o, c = b["Open"].to_numpy(float), b["Close"].to_numpy(float)
    t = b.index
    n = len(b)
    out = np.empty(len(idx))
    for k, e in enumerate(idx):
        dead = dead_time(t[e])
        x = None
        for j in range(e + 1, n):
            if r[j - 1] > 70 or t[j] >= dead:
                x = o[j]
                break
        out[k] = (x if x is not None else c[n - 1]) / o[e] - 1
    return out


# ── B 5일저가선 ──────────────────────────────────────────
def sim_line5(sym: str, b: pd.DataFrame):
    o, h, l, c = (b[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    reg = b["reg"].to_numpy()
    t = b.index
    m = b["m"].to_numpy()
    days = b["day"].to_numpy()
    n = len(b)
    lows: list[float] = []
    dLow = np.nan
    dDay = None
    dFull = False
    hold = False
    ent = tp = np.nan
    ei = 0
    dead = None
    lastDay = None
    trades = []
    cur = None
    for i in range(n):
        if reg[i]:
            if days[i] != dDay:
                if not np.isnan(dLow) and dFull:
                    lows.append(dLow)
                    if len(lows) > 5:
                        lows.pop(0)
                dFull = i > 0 or m[i] <= 570
                dLow = l[i]
                dDay = days[i]
            else:
                dLow = min(dLow, l[i])
        L = min(lows) if (reg[i] and len(lows) >= 5) else np.nan
        P = L * 0.97
        sell = False
        if hold:
            if t[i] >= dead:
                cur.update(xt=t[i], xp=o[i], why="8am", ret=o[i] / ent - 1)
                sell = True
            elif not np.isnan(tp) and i > ei and h[i] >= tp:
                xp = max(o[i], tp)
                cur.update(xt=t[i], xp=xp, why="tp", ret=xp / ent - 1)
                sell = True
            if sell:
                trades.append(cur)
                hold = False
        elif reg[i] and days[i] != lastDay and not np.isnan(P) and l[i] <= P:
            ent = min(o[i], P)
            ei = i
            tp = ent * 1.02 if m[i] < 660 else np.nan
            dead = dead_time(t[i])
            hold = True
            lastDay = days[i]
            cur = dict(sym=sym, et=t[i], ep=ent, lvl=P, open=o[i], ebar=i, vol=float(b["Volume"].iloc[i]), low=l[i],
                       tp=tp)
    if hold:
        cur.update(xt=t[n - 1], xp=c[n - 1], why="end", ret=c[n - 1] / ent - 1)
        trades.append(cur)
    return pd.DataFrame(trades)


def line5_exit_table(b: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
    o, h, c = b["Open"].to_numpy(float), b["High"].to_numpy(float), b["Close"].to_numpy(float)
    t = b.index
    m = b["m"].to_numpy()
    n = len(b)
    out = np.empty(len(idx))
    for k, e in enumerate(idx):
        ent = o[e]
        tp = ent * 1.02 if m[e] < 660 else np.nan
        dead = dead_time(t[e])
        x = None
        for j in range(e + 1, n):
            if t[j] >= dead:
                x = o[j]
                break
            if not np.isnan(tp) and h[j] >= tp:
                x = max(o[j], tp)
                break
        out[k] = (x if x is not None else c[n - 1]) / ent - 1
    return out


# ── 무작위 대조 ─────────────────────────────────────────
def random_control(pools: list[np.ndarray], rng: np.random.Generator, n_draw: int = N_DRAW) -> np.ndarray:
    """pools[k] = k번째 실제 거래와 같은 칸(종목·세션/시간대)의 후보 수익 배열. 매 뽑기마다 거래마다 하나씩 뽑아 평균."""
    means = np.zeros(n_draw)
    for p in pools:
        means += p[rng.integers(0, len(p), n_draw)]
    return means / len(pools)


def summarize(tr: pd.DataFrame) -> dict:
    out = {}
    for s in data.SYMS + ["ALL"]:
        x = tr if s == "ALL" else tr[tr["sym"] == s]
        if len(x) == 0:
            out[s] = dict(n=0)
            continue
        rr = x["ret"].to_numpy()
        out[s] = dict(n=int(len(x)), mean=float(rr.mean()), sum=float(rr.sum()), win=float((rr > 0).mean()),
                      worst=float(rr.min()), comp=float(np.prod(1 + rr) - 1))
    return out


def run_part1():
    rng = np.random.default_rng(SEED)
    res = {"A": {}, "B": {}}
    allA, allB = [], []
    poolsA, poolsB = [], []
    cache = {}
    for s in data.SYMS:
        b = prep(s)
        cache[s] = b
        win = (b.index >= E0) & (b.index < E1)
        widx = np.flatnonzero(win)
        # A
        trA, ema, r = sim_dip(s, b)
        trA = trA[(trA["et"] >= E0) & (trA["et"] < E1)].copy()
        retAll = dip_exit_table(b, r, widx)
        sesw = np.array([ses_of(int(mm), bool(rg)) for mm, rg in zip(b["m"].to_numpy()[widx], b["reg"].to_numpy()[widx])])
        for _, row in trA.iterrows():
            poolsA.append(retAll[sesw == row["ses"]])
        trA["rand_mean_same_ses"] = [float(retAll[sesw == x].mean()) for x in trA["ses"]]
        allA.append(trA)
        # B
        trB = sim_line5(s, b)
        trB = trB[(trB["et"] >= E0) & (trB["et"] < E1)].copy()
        regw = widx[b["reg"].to_numpy()[widx]]
        retB = line5_exit_table(b, regw)
        slot = (b["m"].to_numpy()[regw] - 570) // 30
        for _, row in trB.iterrows():
            sl = (row["et"].hour * 60 + row["et"].minute - 570) // 30
            poolsB.append(retB[slot == sl])
        allB.append(trB)
    A = pd.concat(allA, ignore_index=True)
    B = pd.concat(allB, ignore_index=True)
    for key, tr, pools in (("A", A, poolsA), ("B", B, poolsB)):
        rm = random_control(pools, rng)
        act = float(tr["ret"].mean())
        res[key] = dict(summary=summarize(tr), actual_mean=act, rand_mean=float(rm.mean()), diff=act - float(rm.mean()),
                        p_rand_ge_actual=float((rm >= act).mean()), p_rand_le_actual=float((rm <= act).mean()),
                        n_draw=N_DRAW, seed=SEED,
                        cost_sens={f"{c:.4f}": act - 2 * c for c in data.COST_SENS})
    tmp = os.environ.get("VDIP_TMP")
    if tmp:
        A.to_csv(os.path.join(tmp, "vdip_A_trades.csv"), index=False)
        B.to_csv(os.path.join(tmp, "vdip_B_trades.csv"), index=False)
    return res, A, B, cache


if __name__ == "__main__":
    res, A, B, _ = run_part1()
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


# ══ 2부·3부 (평가 코드·결과를 읽은 뒤 덧붙임) ══════════════════════
RES = os.path.abspath(data.OUT)
HALF_DAY = pd.Timestamp("2026-11-27").date()   # 13:00 ET 조기 마감(트레이딩뷰 session.ismarket은 13:00 뒤를 정규장으로 안 봄)


def vec_dead(t: pd.DatetimeIndex) -> np.ndarray:
    k = t.tz_convert(KST)
    t0 = k.normalize() + pd.Timedelta(hours=8)
    d = np.where(k >= t0, (t0 + pd.Timedelta(days=1)).as_unit("ns").asi8, t0.as_unit("ns").asi8)
    return d


def dip_exit_vec(b: pd.DataFrame, r: np.ndarray) -> np.ndarray:
    """모든 봉 시가 진입 → Pine 청산(직전 봉 RSI>70 이면 이번 봉 시가, 또는 한국 08:00 이후 첫 봉 시가)."""
    n = len(b)
    o, c = b["Open"].to_numpy(float), b["Close"].to_numpy(float)
    tns = b.index.as_unit("ns").asi8
    over = np.flatnonzero(r > 70)
    pos = np.searchsorted(over, np.arange(n))
    jr = np.where(pos < len(over), over[np.minimum(pos, max(len(over) - 1, 0))] + 1, n + 5)
    jd = np.maximum(np.searchsorted(tns, vec_dead(b.index)), np.arange(n) + 1)
    j = np.minimum(jr, jd)
    px = np.where(j < n, o[np.minimum(j, n - 1)], c[-1])
    return px / o - 1


def compare_eval(A: pd.DataFrame, B: pd.DataFrame) -> dict:
    out = {}
    for key, mine, f, buycol, pcol in (("A", A, "dip_trades.csv", "buy_et", "buy_px"), ("B", B, "line5_trades.csv", "buy_et", "fill")):
        ev = pd.read_csv(os.path.join(RES, f))
        ev = ev[(ev[buycol] >= data.EVAL0) & (ev[buycol] < "2026-12-09")]
        mm = mine.copy()
        mm["k"] = [x.strftime("%Y-%m-%d %H:%M") for x in mm["et"]]
        mm["xk"] = [x.strftime("%Y-%m-%d %H:%M") for x in mm["xt"]]
        j = mm.merge(ev, left_on=["sym", "k"], right_on=["sym", buycol], how="outer", indicator=True)
        both = j[j["_merge"] == "both"]
        out[key] = dict(mine=int(len(mm)), eval=int(len(ev)), matched=int(len(both)),
                        only_mine=j[j["_merge"] == "left_only"]["k"].tolist(), only_eval=j[j["_merge"] == "right_only"][buycol].tolist(),
                        same_exit_bar=int((both["xk"] == both["sell_et"]).sum()),
                        max_entry_px_rel_diff=float((both["ep"] / both[pcol] - 1).abs().max()),
                        max_ret_abs_diff=float((both["ret_x"] - both["ret_y"]).abs().max()))
    with open(os.path.join(RES, "dip.json"), encoding="utf-8") as fh:
        dj = json.load(fh)
    with open(os.path.join(RES, "line5.json"), encoding="utf-8") as fh:
        lj = json.load(fh)
    rp = dj["eval"]["random"]["pooled"]
    out["A_eval_reported"] = dict(n=rp["n"], actual=rp["actual"], rand=rp["rand_mean"], diff=rp["diff"], p=rp["p"], p_low=rp["p_low"])
    lp = lj["windows"]["본평가 11/02~12/08"]["pooled"]["rand"]
    out["B_eval_reported"] = dict(n=lp["n"], actual=lp["actual"], rand=lp["rand"], diff=lp["diff"], p=lp["p_ge"], p_low=lp["p_le"])
    return out


def ptest(tr: pd.DataFrame, pools: list[np.ndarray], rng, cost: float = 0.0) -> dict:
    if len(tr) == 0:
        return dict(n=0)
    rm = random_control([(1 + p) * (1 - cost) / (1 + cost) - 1 for p in pools], rng)
    act = float(((1 + tr["ret"]) * (1 - cost) / (1 + cost) - 1).mean())
    return dict(n=int(len(tr)), actual=act, rand=float(rm.mean()), diff=act - float(rm.mean()),
                p_ge=float((rm >= act).mean()), p_le=float((rm <= act).mean()))


def refute(A: pd.DataFrame, B: pd.DataFrame, cache: dict) -> dict:
    rng = np.random.default_rng(SEED + 1)
    R = {"A": {}, "B": {}}
    # 후보 표(창 안 모든 봉 시가 진입 수익)
    candA, candB, minute = {}, {}, {}
    for s in data.SYMS:
        b = cache[s]
        r = pine_rsi(b["Close"].to_numpy(float), 14)
        cache[s + "_r"] = r
        win = (b.index >= E0) & (b.index < E1)
        retA = dip_exit_vec(b, r)
        d = pd.DataFrame(dict(ret=retA, ses=[ses_of(int(mm), bool(rg)) for mm, rg in zip(b["m"], b["reg"])],
                              slot=((b["m"].to_numpy() - 240) // 30), day=b["day"].to_numpy(), i=np.arange(len(b))), index=b.index)
        candA[s] = d[win]
        regw = np.flatnonzero(win & b["reg"].to_numpy())
        rb = line5_exit_table(b, regw)
        candB[s] = pd.DataFrame(dict(ret=rb, slot=(b["m"].to_numpy()[regw] - 570) // 30, day=b["day"].to_numpy()[regw], i=regw),
                                index=b.index[regw])
        minute[s] = data.minutes(s)
    # 자체 검산: 벡터 청산표 = 루프 청산표(A)
    chk = []
    for s in data.SYMS:
        b = cache[s]
        idx = candA[s]["i"].to_numpy()[::97]
        chk.append(float(np.abs(dip_exit_table(b, cache[s + "_r"], idx) - candA[s]["ret"].to_numpy()[::97]).max()))
    R["A"]["vec_vs_loop_exit_maxdiff"] = max(chk)

    def poolsA(tr, how):
        out = []
        for _, x in tr.iterrows():
            c = candA[x["sym"]]
            m = c["ses"] == x["ses"]
            if how in ("slot", "slot_day"):
                m &= c["slot"] == (x["et"].hour * 60 + x["et"].minute - 240) // 30
            if how in ("day", "slot_day"):
                m &= c["day"] == x["et"].tz_localize(None).normalize()
            out.append(c.loc[m, "ret"].to_numpy())
        return out

    def poolsB(tr, how):
        out = []
        for _, x in tr.iterrows():
            c = candB[x["sym"]]
            m = np.ones(len(c), bool)
            if how in ("slot", "slot_day"):
                m &= c["slot"].to_numpy() == (x["et"].hour * 60 + x["et"].minute - 570) // 30
            if how in ("day", "slot_day"):
                m &= c["day"].to_numpy() == x["et"].tz_localize(None).normalize()
            out.append(c.loc[m, "ret"].to_numpy())
        return out

    for key, tr, pf, base in (("A", A, poolsA, "ses"), ("B", B, poolsB, "slot")):
        tr = tr.copy()
        tr["d"] = [x.strftime("%Y-%m-%d") for x in tr["et"]]
        RR = R[key]
        # 0) BRIEF 대조군 재확인 + 비용 민감도
        RR["brief_control"] = ptest(tr, pf(tr, base), rng)
        RR["cost_0.10%"] = ptest(tr, pf(tr, base), rng, 0.001)
        RR["cost_0.25%"] = ptest(tr, pf(tr, base), rng, 0.0025)
        # 1) 무작위 공정성: 더 좁은 칸
        if key == "A":
            RR["control_same_ses_30min_slot"] = ptest(tr, pf(tr, "slot"), rng)
            RR["control_same_day_same_ses"] = ptest(tr, pf(tr, "day"), rng)
        else:
            RR["control_same_day_any_slot"] = ptest(tr, pf(tr, "day"), rng)
        RR["control_same_day_same_slot"] = ptest(tr, pf(tr, "slot_day"), rng)
        # 2) 종목별
        RR["by_sym"] = {s: ptest(tr[tr["sym"] == s], pf(tr[tr["sym"] == s], base), rng) for s in data.SYMS}
        # 3) 하루·한 종목 쏠림
        ds = tr.groupby("d")["ret"].sum().sort_values()
        RR["worst_days"] = [(k, float(v), int((tr["d"] == k).sum())) for k, v in ds.head(3).items()]
        RR["best_days"] = [(k, float(v), int((tr["d"] == k).sum())) for k, v in ds.tail(3).items()]
        for lab, drop in (("ex_worst_day", [ds.index[0]]), ("ex_best_day", [ds.index[-1]]), ("ex_worst2_days", list(ds.index[:2]))):
            t2 = tr[~tr["d"].isin(drop)]
            RR[lab] = dict(days=drop, **ptest(t2, pf(t2, base), rng))
        RR["ex_sym"] = {s: ptest(tr[tr["sym"] != s], pf(tr[tr["sym"] != s], base), rng) for s in data.SYMS}
        # 4) 주 단위
        tr["wk"] = [x.tz_localize(None).to_period("W-SUN").start_time.strftime("%m-%d") for x in tr["et"]]
        RR["by_week"] = {w: ptest(g, pf(g, base), rng) for w, g in tr.groupby("wk")}
        RR["weeks_neg_diff"] = int(sum(1 for v in RR["by_week"].values() if v.get("diff", 0) < 0))
        # 5) 지정가 체결 낙관: 지정가 체결(시가 > 선) 거래의 관통 깊이·닿은 1분봉 거래량
        rows = []
        for _, x in tr.iterrows():
            s = x["sym"]
            mn = minute[s]
            seg = mn[(mn.index >= x["et"]) & (mn.index < x["et"] + pd.Timedelta(minutes=3))]
            lim = x["open"] > x["lvl"] + 1e-12
            touch = seg[seg["Low"] <= x["lvl"] + 1e-12]
            # 같은 종목·세션(정규/연장) 창 안 1분봉 거래량 분위
            mm = mn.index.hour * 60 + mn.index.minute
            regm = (mm >= 570) & (mm < 960)
            same = (regm == (570 <= x["et"].hour * 60 + x["et"].minute < 960)) & (mn.index >= E0) & (mn.index < E1)
            q20 = float(np.quantile(mn["Volume"].to_numpy()[same], 0.2))
            tv = float(touch["Volume"].sum()) if len(touch) else 0.0
            pen = float(x["lvl"] / x["low"] - 1) if lim else np.nan
            rows.append(dict(limit=bool(lim), pen=pen, touch_vol=tv, q20=q20, thin=bool(lim and tv < q20),
                             shallow=bool(lim and pen < 0.001), ret=x["ret"], sym=s, ses=x.get("ses", 0)))
        F = pd.DataFrame(rows, index=tr.index)
        lim = F[F["limit"]]
        RR["fill"] = dict(n_limit=int(len(lim)), n_open_fill=int((~F["limit"]).sum()),
                          limit_mean=float(lim["ret"].mean()) if len(lim) else None,
                          open_fill_mean=float(F.loc[~F["limit"], "ret"].mean()) if (~F["limit"]).any() else None,
                          shallow_lt_0p1pct=int(lim["shallow"].sum()), shallow_mean=float(lim.loc[lim["shallow"], "ret"].mean()) if lim["shallow"].any() else None,
                          thin_touch_vol_lt_q20=int(lim["thin"].sum()), thin_mean=float(lim.loc[lim["thin"], "ret"].mean()) if lim["thin"].any() else None,
                          touch_vol_median=float(lim["touch_vol"].median()) if len(lim) else None)
        keep = ~(F["shallow"] | F["thin"])
        t2 = tr[keep]
        RR["fill"]["drop_shallow_or_thin"] = ptest(t2, pf(t2, base), rng)
        if key == "A":
            # 얕게 닿은 지정가를 '체결 안 됨'이 아니라 다음 봉 시가 체결로 바꿔 봄(보수 체결)
            alt = []
            for ix, x in tr.iterrows():
                if F.loc[ix, "shallow"] or F.loc[ix, "thin"]:
                    b = cache[x["sym"]]
                    j = int(x["ebar"]) + 1
                    rr = dip_exit_table(b, cache[x["sym"] + "_r"], np.array([j]))[0] if j < len(b) else np.nan
                    alt.append(rr)
                else:
                    alt.append(x["ret"])
            RR["fill"]["shallow_thin_at_next_open_mean"] = float(np.nanmean(alt))
        # 6) 주간거래 봉 부재
        if key == "A":
            et_m = np.array([x.hour * 60 + x.minute for x in tr["et"]])
            span_ovn = np.array([(xt - et) > pd.Timedelta(0) and (xt.normalize() > et.normalize() or xt.hour * 60 + xt.minute >= 1200)
                                 for et, xt in zip(tr["et"], tr["xt"])])
            first_bar = et_m == 240
            dl = []
            for _, x in tr.iterrows():
                dd = dead_time(x["et"])
                dl.append((x["why"] == "8am") and (x["xt"] - dd) > pd.Timedelta(minutes=3))
            dl = np.array(dl)
            affected = span_ovn | first_bar
            t2 = tr[~affected]
            RR["overnight"] = dict(
                deadline_ET="18:00 ET(11/2 뒤 EST) = 한국 08:00, 연장 자료 안(20:00 전)이라 정리 시각 자체는 영향 없음",
                exit_8am_n=int((tr["why"] == "8am").sum()), exit_8am_delayed_gt3min=int(dl.sum()),
                held_across_20_04=int(span_ovn.sum()), held_across_mean=float(tr.loc[span_ovn, "ret"].mean()) if span_ovn.any() else None,
                entry_0400_first_bar=int(first_bar.sum()), entry_0400_mean=float(tr.loc[first_bar, "ret"].mean()) if first_bar.any() else None,
                excl_affected=ptest(t2, pf(t2, base), rng))
            RR["exit_why"] = {k: dict(n=int(len(g)), mean=float(g["ret"].mean())) for k, g in tr.groupby("why")}
            RR["ses"] = {str(k): ptest(g, pf(g, base), rng) for k, g in tr.groupby("ses")}
        else:
            RR["overnight"] = "B는 정규장 매수·같은 날 18:00 ET 정리라 주간거래 봉과 무관(보유가 20:00 ET를 넘지 않음): " + \
                str(int(sum((xt.normalize() > et.normalize()) or (xt.hour * 60 + xt.minute >= 1200) for et, xt in zip(tr["et"], tr["xt"]))))
            RR["exit_why"] = {k: dict(n=int(len(g)), mean=float(g["ret"].mean())) for k, g in tr.groupby("why")}
    # 7) 미리 보기: 현재 봉 EMA·RSI를 쓰면 얼마나 달라지나(Pine은 [1]을 씀 — 두 구현 모두 i-1)
    R["lookahead_note"] = ("Pine dip_scalper.pine 75줄 ta.ema(close, devLen)[1], 98줄 r[1] > devX — 평가 eval_dip.py sim3() lvl = ema[i-1], "
                           "rsi_sell = r[i-1] > 70, 무작위 exit_index 도 r[k]>70 → k+1 봉 시가. 본 재현도 같음. 현재 봉 값 사용 없음. "
                           "B는 직전 5거래일 저가만 씀(오늘 저가는 다음 날부터, box_low_line.pine 43~60줄).")
    # 8) 조기 마감일(11/27) 13:00 뒤를 연장으로 볼 때 A 매매가 바뀌는가
    alt = []
    for s in data.SYMS:
        b = cache[s].copy()
        hd = np.array([d.date() == HALF_DAY for d in b["day"]]) & (b["m"].to_numpy() >= 780)
        b["reg"] = b["reg"].to_numpy() & ~hd
        tr2, _, _ = sim_dip(s, b)
        alt.append(tr2[(tr2["et"] >= E0) & (tr2["et"] < E1)])
    A2 = pd.concat(alt, ignore_index=True)
    k1 = set(zip(A["sym"], A["et"], A["xt"]))
    k2 = set(zip(A2["sym"], A2["et"], A2["xt"]))
    R["A_halfday_1127"] = dict(n=int(len(A2)), mean=float(A2["ret"].mean()), changed_trades=len(k1 ^ k2) // 2 if k1 != k2 else 0,
                               note="eval_line5는 11/27 13:00 뒤를 정규장에서 뺌, eval_dip는 안 뺌 — A에 미치는 영향")
    # 9) 맥락: 2026-01-02~10-30 같은 시험(A만, 판정 '의미 있음' 조건 확인용)
    ctx = []
    pools = []
    for s in data.SYMS:
        b = cache[s]
        tr, _, r = sim_dip(s, b)
        lo, hi = pd.Timestamp(data.Y2026).tz_localize(ET), pd.Timestamp("2026-10-31").tz_localize(ET)
        tr = tr[(tr["et"] >= lo) & (tr["et"] < hi)]
        w = (b.index >= lo) & (b.index < hi)
        ret = dip_exit_vec(b, r)[w]
        ses = np.array([ses_of(int(mm), bool(rg)) for mm, rg in zip(b["m"].to_numpy()[w], b["reg"].to_numpy()[w])])
        for x in tr["ses"]:
            pools.append(ret[ses == x])
        ctx.append(tr)
    C = pd.concat(ctx, ignore_index=True)
    R["A"]["context_jan_oct"] = ptest(C, pools, rng)
    return R

REVIEWER_VERDICT = {
    "A_이격매수매도": "역효과 유지(BRIEF 대조군 기계 판정). 단 근거 약함: 최악 2일(11/24·11/04) 빼면 반대 p 0.17, 주간거래 영향 거래 57건 빼면 반대 p 0.12, "
                    "같은 날·같은 세션 무작위로 바꾸면 차이 -0.32%(p 0.16), 같은 날·같은 30분 칸이면 +0.52%. 손실은 급락일에 들어간 날 선택 탓이고 장중 진입 시각 자체는 무작위보다 나쁘지 않다. 1~10월은 +0.42%(p 0.0005)로 반대 방향.",
    "B_5일저가선": "역효과는 11/05 하루(3건 합 -67.7%)가 만든 결과. 그날 빼면 20건 +0.63% 대 무작위 +0.04%, 차이 +0.58%(p 0.34) = 의미 없음. "
                 "기계 판정은 역효과이나 '한 날 의존·23건'으로 표시해야 하고, 판정은 '의미 없음~역효과 경계(표본 부족)'로 낮춰 적기를 권고(사후 변경 후보, BRIEF 기준 자체는 안 바꿈).",
}


def main_all():
    res, A, B, cache = run_part1()
    cmpres = compare_eval(A, B)
    ref = refute(A, B, cache)
    out = dict(part1_independent=res, part2_compare=cmpres, part3_refute=ref, reviewer_verdict=REVIEWER_VERDICT,
               note="1부는 eval_dip.py·eval_line5.py를 읽기 전에 작성. 무작위 대조는 거래마다 같은 칸에서 복원 추출(평가 A는 칸 안 비복원) — seed 7319/7320.")
    with open(os.path.join(RES, "verify_dip.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    return out


if __name__ == "__main__" and os.environ.get("VDIP_ALL"):
    o = main_all()
    print(json.dumps({k: o[k] for k in ("part2_compare",)}, ensure_ascii=False, indent=1, default=str))
