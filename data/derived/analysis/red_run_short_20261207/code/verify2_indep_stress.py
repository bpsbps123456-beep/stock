"""반박 검증(관점: 독립 재현·미래정보) 3단계 — 독립 코드로 R1 의 작은 흔들기:
진입 지연(신호 뒤 5·10분 늦게), 손절·목표 폭 ±0.5%p, 목표 체결 문턱 강화(고가 ≥ 목표×(1+2×반 호가)), 야간(BOATS) 목표 체결 불인정.
결과: ../regime/verify2_indep_stress.json
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json

import numpy as np
import pandas as pd

import verify2_indep as V


def sim(sig, ex, sl, tp, delay=0, tp_mult=1.0, no_night_tp=False, cap=1):
    s2 = sig.copy()
    s2["t_sig"] = s2.t_sig + delay * V.MIN
    t_ex = ex["t"].to_numpy()
    o, h, l, c, hs, wall, sess, ph = (ex[k].to_numpy() for k in ("o", "h", "l", "c", "hs", "wall", "sess", "ph"))
    rows = []
    for ts0, ts in zip(sig.t_sig.to_numpy(), s2.t_sig.to_numpy()):
        j = int(np.searchsorted(t_ex, ts, side="left"))
        if j >= len(t_ex):
            continue
        if wall[j] == 240 and j + 1 < len(t_ex):
            j += 1
        if t_ex[j] - ts > 15 * V.MIN or not (V.kst(ts0) and V.kst(t_ex[j])):
            continue
        epx = o[j] * (1 + hs[j])
        se = sess[j]
        base = se + (1 if t_ex[j] >= V.CLOSES[se] - 5 * V.MIN else 0)
        T = V.CLOSES[base + cap]
        jc = int(np.searchsorted(t_ex, T, side="left")) - 1
        if not (jc >= j and T <= V.CUTOFF and t_ex[jc] >= T - 30 * V.MIN):
            continue
        fpx = o[jc + 1] if jc + 1 < len(t_ex) and t_ex[jc + 1] == T else c[jc]
        stop, tgt = epx * (1 - sl), epx * (1 + tp)
        ret = None
        for q in range(j + 1, jc + 1):
            if l[q] <= stop:
                ret, tx = min(o[q], stop) * (1 - hs[q]) / epx - 1, t_ex[q] + 5 * V.MIN
                break
            if no_night_tp and ph[q] == 0:
                continue
            if h[q] >= tgt * (1 + tp_mult * max(0.0002, hs[q])):
                ret, tx = max(o[q], tgt) / epx - 1, t_ex[q] + 5 * V.MIN
                break
        if ret is None:
            ret, tx = fpx * (1 - hs[jc]) / epx - 1, T
        rows.append(dict(t_sig=ts0, t_entry=t_ex[j], ret=ret, t_exit=tx, how="", sess_entry=se))
    tr = pd.DataFrame(rows)
    return V.report(V.sequential(tr))


if __name__ == "__main__":
    c = V.CANDS["R1"]
    src, ex = V.five(c["src"]), V.five("SOXS")
    sig = V.signals(src, c["k"])
    sig = sig[V.regime_on(sig.t_sig.to_numpy(), c["kind"], c["n"])].reset_index(drop=True)
    cases = {"base": dict(sl=0.05, tp=0.05), "delay5": dict(sl=0.05, tp=0.05, delay=5),
             "delay10": dict(sl=0.05, tp=0.05, delay=10),
             "SL4.5TP5": dict(sl=0.045, tp=0.05), "SL5.5TP5": dict(sl=0.055, tp=0.05),
             "SL5TP4.5": dict(sl=0.05, tp=0.045), "SL5TP5.5": dict(sl=0.05, tp=0.055),
             "SL4.5TP4.5": dict(sl=0.045, tp=0.045), "SL5.5TP5.5": dict(sl=0.055, tp=0.055),
             "SL4TP4": dict(sl=0.04, tp=0.04), "SL6TP6": dict(sl=0.06, tp=0.06),
             "tp_fill_2x_spread": dict(sl=0.05, tp=0.05, tp_mult=2.0),
             "no_overnight_tp": dict(sl=0.05, tp=0.05, no_night_tp=True)}
    res = {}
    for nm, kw in cases.items():
        r = sim(sig, ex, **kw)
        res[nm] = {w: (v["n"], None if v["compound"] is None else round(v["compound"] * 100, 1)) for w, v in r.items()}
        print(nm, res[nm], flush=True)
    json.dump(res, open(V.ROOT / "regime" / "verify2_indep_stress.json", "w", encoding="utf-8"), indent=1)
