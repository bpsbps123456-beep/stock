"""반박 검증 3 — 체결 현실성과 꼬리 위험 (2026-12-07, 7월 이후 연구 h2/protocol.md).
J1(SOXX>SOXS 30분 24h co break kst k=2 ma.slope_flip_ema60_j6 SL0TP8|C2)과 사용자 본안 U4(SOXL>SOXS 40분 24h co close kst k=4 ALL C0)를
엔진과 같은 사건·진입으로 받아 청산만 아래 조건으로 다시 시뮬레이션한다(엔진 파일은 고치지 않는다).
 (a) 야간(20:00~04:00 ET) 봉과 04:00 첫 봉에서는 목표·손절 미체결 → 다음 프리장 봉(04:05)부터 판정
 (b) 목표 체결 문턱 = 목표가 × (1 + 3 × max(2bp, 반 호가))  (엔진은 1배)
 (c) 신호 +5·+10분 뒤 진입
 (d) 비용(반 호가) 3배
 (e) LOC 불가: e1 = 2세션 뒤 16:00 이후 첫 애프터 봉 시가(애프터 반 호가), e2 = 다음 한국 08:00(UTC 23:00) 이후 첫 봉 시가
 (f) a+b+c(+10분)+d+e2
꼬리 위험: 2026 전체·2025-09~12 거래당 최악·하위 5%·최대 연속 손실, 보유 중 최대 역행(MAE), −5·−8·−12% 손절.
결과: ../h2/verify3_fill.json, ../h2/verify3_fill_trades.csv
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json

import numpy as np
import pandas as pd

import atoms_ma as AM
import engine as E
import h2_gates as H
import scan as S

OUT = E.ROOT / "h2"
J1 = dict(pair="SOXX>SOXS", size=30, mode="24h", red="co", entry="break", exec="kst", k=2,
          filt="ma.slope_flip_ema60_j6", exit="SL0TP8|C2")
U4 = dict(pair="SOXL>SOXS", size=40, mode="24h", red="co", entry="close", exec="kst", k=4, filt="ALL", exit="C0")
EXIT_SPEC = {"SL0TP8|C2": (0.0, 0.08, 2), "C0": (0.0, 0.0, 0)}

EX = E.exec_arrays("SOXS")
T, O, HH, L, C, V, HS, PH, WALL, SD = (EX[k] for k in ("t", "o", "h", "l", "c", "v", "hs", "ph", "wall", "sd"))
NEX = len(T)
DAYS, OPENS, CLOSES, ENDS = E.calendar()


def raw_events(c):
    """체결 전 사건(k·필터 적용). 필터는 atoms_ma 하나로 계산(h2_gates.mask_of 와 같은지 아래에서 확인)."""
    src = E.PAIRS[c["pair"]][0]
    ev = E.events(src, c["size"], c["mode"], c["red"], c["entry"])
    ev = ev[ev.k == c["k"]].reset_index(drop=True)
    if c["filt"] != "ALL":
        A = AM.atoms(E.Ctx(c["pair"], c["size"], c["mode"], c["red"], c["entry"], ev))
        v = np.asarray(A[c["filt"]])
        ev = ev[np.where(np.isnan(v.astype(float)), False, v.astype(bool))].reset_index(drop=True)
    return ev


def attach(ev, delay_min=0):
    ev2 = ev.copy()
    ev2["t_sig"] = ev2["t_sig"] + delay_min * E.NS_MIN
    ev2 = ev2[ev2["t_sig"] < E.CUTOFF_NS].reset_index(drop=True)
    return E.attach_entry(ev2, "SOXS", "kst")


def fin_index(Tc, ej, loc):
    """기한 청산 봉 번호, 가격, 반 호가, 청산 시각, 손절·목표 확인 끝 번호. 없으면 None."""
    if Tc > E.CUTOFF_NS:
        return None
    if loc == "loc":   # engine.deadlines.at_close 와 같다
        jc = np.searchsorted(T, Tc, side="left") - 1
        if jc < ej or T[jc] < Tc - 30 * E.NS_MIN:
            return None
        at_t = jc + 1 < NEX and T[jc + 1] == Tc
        return (jc + 1 if at_t else jc), (O[jc + 1] if at_t else C[jc]), HS[jc], Tc, jc
    if loc == "after":
        jf = np.searchsorted(T, Tc, side="left")
    else:  # 'kst' 다음 한국 08:00 이후 첫 봉(주말이면 다시 미룸) — engine.deadlines.market 와 같은 규칙
        T2 = int(E.next_kst_open(np.array([Tc]))[0])
        jf = np.searchsorted(T, T2, side="left")
        if jf < NEX and not E.kst_open(T[jf]):
            jf = np.searchsorted(T, int(E.next_kst_open(np.array([T[jf]]))[0]), side="left")
    if jf >= NEX or jf <= ej or T[jf] > E.CUTOFF_NS:
        return None
    if WALL[jf] == 240 and jf + 1 < NEX:
        jf += 1
    return jf, O[jf], HS[jf], T[jf], jf - 1


def simulate(att, sl, tp, cap, tp_mult=1.0, cost_mult=1.0, block_night=False, loc="loc", stop_reg_only=False):
    n = len(att)
    ret = np.full(n, np.nan)
    xt = np.full(n, -1, np.int64)
    mae = np.full(n, np.nan)
    how = np.array([""] * n, dtype=object)
    ej_a = att["ej"].to_numpy()
    for e in range(n):
        ej = ej_a[e]
        paid = O[ej] * (1 + cost_mult * HS[ej])
        sdi = SD[ej]
        base_sd = sdi + int(T[ej] >= CLOSES[min(sdi, len(CLOSES) - 1)] - 5 * E.NS_MIN)
        f = fin_index(int(CLOSES[min(base_sd + cap, len(CLOSES) - 1)]), ej, loc)
        if f is None:
            continue
        jf, fpx, fhs, tex, se = f
        stop = paid * (1 - sl) if sl > 0 else -1.0
        tgt = paid * (1 + tp) if tp > 0 else np.inf
        low = paid
        done = False
        for j in range(ej + 1, se + 1):
            if block_night and (PH[j] == E.OVERNIGHT or WALL[j] == 240):
                low = min(low, L[j])
                continue
            if stop > 0 and L[j] <= stop and (not stop_reg_only or PH[j] == E.REGULAR):
                ret[e] = min(O[j], stop) * (1 - cost_mult * HS[j]) / paid - 1
                xt[e], how[e], done = T[j] + 5 * E.NS_MIN, "SL", True
                low = min(low, L[j])
                break
            if tgt < np.inf and HH[j] >= tgt * (1 + tp_mult * max(0.0002, HS[j])):
                ret[e] = max(O[j], tgt) / paid - 1
                xt[e], how[e], done = T[j] + 5 * E.NS_MIN, "TP", True
                break
            low = min(low, L[j])
        if not done:
            ret[e] = fpx * (1 - cost_mult * fhs) / paid - 1
            xt[e], how[e] = tex, "CAP"
        mae[e] = low / paid - 1
    return ret, xt, mae, how


def max_consec_loss(r):
    best = cur = 0
    best_c = cur_c = 1.0
    worst_c = 1.0
    for x in r:
        if x < 0:
            cur += 1
            cur_c *= 1 + x
            best = max(best, cur)
            worst_c = min(worst_c, cur_c)
        else:
            cur, cur_c = 0, 1.0
    return best, worst_c - 1


def max_dd(r):
    eq = np.cumprod(1 + np.asarray(r))
    if len(eq) == 0:
        return np.nan
    pk = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    return float((eq / pk - 1).min())


def run(c, att, **kw):
    sl, tp, cap = kw.pop("spec", EXIT_SPEC[c["exit"]])
    r, xt, mae, how = simulate(att, sl, tp, cap, **kw)
    take = E.sequential(att["t_entry"].to_numpy(), xt, r)
    sd = att["sd_entry"].to_numpy()
    out = {}
    for w in ("s1", "s2", "h2", "y2026", "h1", "aux2025"):
        m = take & E.window_mask(sd, w)
        st = E.stats(r[m])
        rr = r[m]
        out[w] = {"n": st["n"], "compound": st["compound"], "mean": st["mean"],
                  "worst": float(rr.min()) if len(rr) else np.nan,
                  "p5": float(np.percentile(rr, 5)) if len(rr) else np.nan,
                  "max_consec_loss": max_consec_loss(rr)[0] if len(rr) else 0,
                  "max_consec_loss_cum": max_consec_loss(rr)[1] if len(rr) else np.nan,
                  "max_dd": max_dd(rr),
                  "mae_worst": float(np.nanmin(mae[m])) if len(rr) else np.nan,
                  "mae_p5": float(np.nanpercentile(mae[m], 5)) if len(rr) else np.nan,
                  "n_tp": int((how[m] == "TP").sum()), "n_sl": int((how[m] == "SL").sum())}
    mon = E.month_of(sd)
    h2m = take & E.window_mask(sd, "h2")
    out["monthly_h2"] = pd.Series(r[h2m]).groupby(mon[h2m]).apply(lambda x: float(np.prod(1 + x) - 1)).to_dict()
    tr = att[take].assign(ret=r[take], t_exit=xt[take], mae=mae[take], how=how[take])
    return out, tr


def main():
    res = {"note": "엔진 사건·진입 그대로, 청산만 재시뮬레이션. 순차(겹치지 않는) 거래. 비율은 소수."}
    trades_all = []
    for name, c in (("J1", J1), ("U4", U4)):
        raw = raw_events(c)
        att0 = attach(raw)
        # --- 재현 확인: 엔진 R 과 사건별 비교, h2_gates.seq 와 순차 성과 비교
        ev, R, XT = S.load(H.base_of(c))
        m = (ev.k.to_numpy() == c["k"]) & H.mask_of(c, ev)
        s = E.EXIT_NAMES.index(c["exit"])
        r_eng = R[m, s]
        r_me, _, _, _ = simulate(att0, *EXIT_SPEC[c["exit"]])
        q = H.seq(c)
        repro = {"n_engine": int(m.sum()), "n_mine": len(att0),
                 "same_t_entry": bool(len(att0) == m.sum() and np.array_equal(att0.t_entry.to_numpy(), ev[m].t_entry.to_numpy())),
                 "max_abs_diff": float(np.nanmax(np.abs(r_me - r_eng))) if len(att0) == m.sum() else None,
                 "engine_seq": {w: (q[w]["n"], q[w]["compound"]) for w in ("s1", "s2", "h2")}}
        if name == "J1":
            for ex_name, spec in (("SL5TP8|C2", (0.05, 0.08, 2)), ("SL8TP8|C2", (0.08, 0.08, 2))):
                r2, _, _, _ = simulate(att0, *spec)
                repro[f"max_abs_diff_{ex_name}"] = float(np.nanmax(np.abs(r2 - R[m, E.EXIT_NAMES.index(ex_name)])))
        d = {"repro": repro}
        scen = {"base": dict(), "a_night_nofill": dict(block_night=True), "b_tp_3x_halfspread": dict(tp_mult=3.0),
                "d_cost3x": dict(cost_mult=3.0), "e1_after_open": dict(loc="after"), "e2_next_kst0800": dict(loc="kst")}
        for sn, kw in scen.items():
            o, tr = run(c, att0, **kw)
            d[sn] = o
            if sn == "base":
                trades_all.append(tr.assign(cand=name, scen=sn))
        for dl in (5, 10):
            o, _ = run(c, attach(raw, dl))
            d[f"c_entry+{dl}m"] = o
        att10 = attach(raw, 10)
        o, tr = run(c, att10, block_night=True, tp_mult=3.0, cost_mult=3.0, loc="kst")
        d["f_all(a+b+c10+d+e2)"] = o
        o, _ = run(c, attach(raw, 5), block_night=True, tp_mult=3.0, cost_mult=3.0, loc="kst")
        d["f_all_c5"] = o
        trades_all.append(tr.assign(cand=name, scen="f_all"))
        if name == "J1":
            for slp in (0.05, 0.08, 0.12):
                o, tr = run(c, att0, spec=(slp, 0.08, 2))
                d[f"stop{int(slp * 100)}"] = o
                o, _ = run(c, att0, spec=(slp, 0.08, 2), block_night=True)
                d[f"stop{int(slp * 100)}_night_nofill"] = o
                o, _ = run(c, att10, spec=(slp, 0.08, 2), block_night=True, tp_mult=3.0, cost_mult=3.0, loc="kst")
                d[f"stop{int(slp * 100)}_f_all"] = o
                # 미국 손절 주문은 보통 정규장에서만 발동 → 정규장 봉에서만 확인(장외 급락은 정규장 첫 봉 시가로 체결)
                o, _ = run(c, att0, spec=(slp, 0.08, 2), stop_reg_only=True)
                d[f"stop{int(slp * 100)}_regonly"] = o
                o, _ = run(c, att10, spec=(slp, 0.08, 2), block_night=True, tp_mult=3.0, cost_mult=3.0, loc="kst",
                           stop_reg_only=True)
                d[f"stop{int(slp * 100)}_regonly_f_all"] = o
        # 진입 시간대·거래량
        o, trb = run(c, att0)
        h2t = trb[E.window_mask(trb.sd_entry.to_numpy(), "h2")]
        ph_names = np.array(E.PHASES)[h2t.ph_entry.to_numpy()]
        y26 = E.window_mask(SD, "y2026")
        q10_all = float(np.quantile(V[y26], 0.10))
        vol = V[h2t.ej.to_numpy()]
        low_same = []
        for j in h2t.ej.to_numpy():
            mm = y26 & (PH == PH[j])
            low_same.append(V[j] <= np.quantile(V[mm], 0.10))
        d["entry_phase_h2"] = pd.Series(ph_names).value_counts().to_dict()
        d["entry_vol_h2"] = {"q10_all_2026": q10_all, "share_below_q10_all": float((vol <= q10_all).mean()),
                             "share_below_q10_samephase": float(np.mean(low_same)),
                             "median_entry_vol": float(np.median(vol)), "min_entry_vol": float(vol.min()),
                             "median_entry_dollar": float(np.median(vol * O[h2t.ej.to_numpy()]))}
        res[name] = d
    json.dump(res, open(OUT / "verify3_fill.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    tr = pd.concat(trades_all, ignore_index=True)
    for col in ("t_sig", "t_entry", "t_exit"):
        tr[col] = pd.to_datetime(tr[col].where(tr[col] > 0), utc=True).dt.tz_convert(E.ET)
    tr.to_csv(OUT / "verify3_fill_trades.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(res, ensure_ascii=False, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))[:200])


if __name__ == "__main__":
    main()
