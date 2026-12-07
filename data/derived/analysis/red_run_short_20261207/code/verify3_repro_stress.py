"""verify3_repro 의 독립 구현으로 J1 체결 민감도(engine 미사용, 2026-12-07).
① 필터 없음(같은 k=2 break kst) ② 진입 5·10분 늦춤 ③ 목표 체결 조건 강화(고가가 목표×(1+3×반호가+10bp) 이상) ④ 정규장 밖 목표 체결 금지
⑤ 목표 지정가를 정규장에서만 유효로 두고 나머지는 C2 ⑥ 사건별 TP 도달률(겹침 무시) 필터 통과 vs 전체.
결과: ../h2/verify3_repro_stress.json
"""
import json

import numpy as np
import pandas as pd

import verify3_repro as V

MIN = V.MIN


def trades2(ev, xb, hs, tp=0.08, cap=2, delay=0, tp_mult=1.0, tp_add=0.0, tp_regular_only=False):
    t, n = xb["t"], len(xb["t"])
    rows = []
    for e in ev.itertuples():
        j = int(np.searchsorted(t, e.t_sig + delay * MIN, side="left"))
        if j >= n:
            continue
        if xb["wall"][j] == 240 and j + 1 < n:
            j += 1
        if t[j] - e.t_sig > (15 + delay) * MIN or not (V.kst(e.t_sig) and V.kst(t[j])):
            continue
        paid = xb["o"][j] * (1 + hs[j])
        sde = int(xb["sd"][j])
        base = sde + int(t[j] >= V.CLOSES[sde] - 5 * MIN)
        T = V.CLOSES[base + cap]
        jc = int(np.searchsorted(t, T, side="left")) - 1
        if not (jc >= j and T <= V.CUT and t[jc] >= T - 30 * MIN):
            rows.append(dict(t_entry=int(t[j]), sd_entry=sde, ret=np.nan, t_exit=-1, how="na"))
            continue
        tgt = paid * (1 + tp)
        how = "cap"
        for q in range(j + 1, jc + 1):
            if tp_regular_only and xb["ph"][q] != "regular":
                continue
            if xb["h"][q] >= tgt * (1 + tp_mult * max(0.0002, hs[q]) + tp_add):
                ret, tx, how = max(xb["o"][q], tgt) / paid - 1, int(t[q] + 5 * MIN), "tp"
                break
        if how == "cap":
            atT = jc + 1 < n and t[jc + 1] == T
            px = xb["o"][jc + 1] if atT else xb["c"][jc]
            ret, tx = px * (1 - hs[jc]) / paid - 1, int(T)
        rows.append(dict(t_entry=int(t[j]), sd_entry=sde, ret=ret, t_exit=tx, how=how))
    df = pd.DataFrame(rows)
    take, free = np.zeros(len(df), bool), -1
    for k in np.argsort(df.t_entry.to_numpy(), kind="stable"):
        if np.isnan(df.ret.iat[k]):
            continue
        if df.t_entry.iat[k] >= free:
            take[k], free = True, df.t_exit.iat[k]
    df["take"] = take
    return df


def summ(df):
    s = V.summarize(df)
    allm = (df.sd_entry >= V.sidx("2026-10-01")) & df.ret.notna()
    s["s2_event_tp_rate"] = float((df.how[allm] == "tp").mean()) if allm.any() else None
    s["s2_event_mean"] = float(df.ret[allm].mean()) if allm.any() else None
    s["s2_events"] = int(allm.sum())
    return s


def main():
    sx, sxs = V.five("SOXX"), V.five("SOXS")
    hs = V.half_spread("SOXS", sxs)
    ev = V.j1_events(sx)
    evf = ev[ev.filt].reset_index(drop=True)
    res = {}
    res["J1_base"] = summ(trades2(evf, sxs, hs))
    res["nofilter_k2_break_kst"] = summ(trades2(ev, sxs, hs))
    res["J1_delay5"] = summ(trades2(evf, sxs, hs, delay=5))
    res["J1_delay10"] = summ(trades2(evf, sxs, hs, delay=10))
    res["J1_tp_strict_3hs_10bp"] = summ(trades2(evf, sxs, hs, tp_mult=3.0, tp_add=0.001))
    res["J1_tp_regular_only"] = summ(trades2(evf, sxs, hs, tp_regular_only=True))
    res["nofilter_tp_regular_only"] = summ(trades2(ev, sxs, hs, tp_regular_only=True))
    # 필터 반대(통과 못 한 사건)
    res["J1_filter_false"] = summ(trades2(ev[~ev.filt].reset_index(drop=True), sxs, hs))
    json.dump(res, open(V.ROOT / "h2" / "verify3_repro_stress.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k, v in res.items():
        print(k, json.dumps(v, ensure_ascii=False))


if __name__ == "__main__":
    main()
