"""(c)(d) 대조 N 감사: 같은 달(다른 날 10일 미만이면 직전 달 더함) 다른 날 같은 ET 분 시가 매수 → 같은 청산 평균을
D['NS'] 묶음 합을 쓰지 않고 날마다 다시 계산해 outcomes()의 N과 맞춘다. 닿음 체결가·2분 지연·W 60/120 포함.

py data/derived/analysis/soxs_early_low_hold_20261211/verify/audit_null.py  → verify/audit_null.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import hold as Hd  # noqa: E402

NB = Hd.NB


def my_pool(D, k):
    ym = D["dates"].year * 100 + D["dates"].month
    y = int(ym[k])
    same = np.flatnonzero(ym == y)
    if len(same) - 1 < 10:
        prev = (y - 1) if y % 100 != 1 else (y - 100 + 11)
        same = np.concatenate([np.flatnonzero(ym == prev), same])
    return same[same != k]


def my_null(D, e, k, j):
    mem = my_pool(D, k)
    ex = D["EX"][e][mem]
    o = D["O"][mem, j]
    ok = np.isfinite(ex) & np.isfinite(o)
    return float(np.mean(ex[ok] / o[ok] - 1)) if ok.any() else np.nan


def main():
    D = Hd.load()
    days = Hd.eval_days(D)
    dates = D["dates"]
    # 12월 묶음 구성
    dec_k = int(days[-1])
    pool_dec = sorted(set(str(dates[x].date())[:7] for x in my_pool(D, dec_k)))
    code_pool_dec = sorted(set(str(dates[x].date())[:7] for x in D["pools"][int(D["month"][dec_k])]))
    pool_sizes = {}
    for k in days:
        ym = str(dates[k].date())[:7]
        pool_sizes.setdefault(ym, len(my_pool(D, k)))
    variants = {"main": {}, "delay2": dict(delay=2), "touch": dict(trig="touch"), "W60": dict(W=60), "W120": dict(W=120)}
    res, worst = [], 0.0
    nan_info = []
    touch_gap = []
    for vn, kw in variants.items():
        for X in ((0.01,) + Hd.X_GRID if vn == "main" else Hd.X_GRID):
            ev = Hd.detect(D, X, **kw)
            df = Hd.outcomes(D, ev)
            for e in Hd.EXITS:
                mine = np.array([my_null(D, e, int(k), int(j)) for k, j in zip(ev["day"], ev["j"])])
                code = df[f"N_{e}"].to_numpy()
                both = np.isfinite(mine) & np.isfinite(code)
                d = float(np.max(np.abs(mine[both] - code[both]))) if both.any() else 0.0
                nan_mis = int((np.isfinite(mine) != np.isfinite(code)).sum())
                worst = max(worst, d)
                R_mine = D["EX"][e][ev["day"]] / ev["p0"] - 1
                dR = float(np.nanmax(np.abs(R_mine - df[f"R_{e}"].to_numpy()))) if len(R_mine) else 0.0
                res.append(dict(var=vn, X=X, exit=e, n=int(len(code)), maxdiff_N=d, nan_mismatch=nan_mis, maxdiff_R=dR,
                                n_nan_R=int(np.isnan(df[f"R_{e}"]).sum()), n_nan_N=int(np.isnan(code).sum())))
            if vn == "touch":
                o_at = D["O"][ev["day"], ev["j"]]
                lvl = ev["low"] * (1 + X)
                touch_gap.append(dict(X=X, n=int(len(o_at)), at_open=int((ev["p0"] == o_at).sum()),
                                      at_level=int((ev["p0"] == lvl).sum()),
                                      mean_fill_vs_open=float(np.mean(ev["p0"] / o_at - 1)),
                                      fill_le_high=bool((ev["p0"] <= D["H"][ev["day"], ev["j"]] + 1e-12).all())))
            if vn == "delay2":
                ev1 = Hd.detect(D, X)
                same_sig = np.array_equal(ev1["sig"], ev["sig"]) if len(ev1["sig"]) == len(ev["sig"]) else False
                nan_info.append(dict(X=X, n1=int(len(ev1["day"])), n2=int(len(ev["day"])), same_sig=bool(same_sig),
                                     j_minus_sig=sorted(set((ev["j"] - ev["sig"]).tolist()))))
    # 결측 봉 개수(평가일 정규장)
    miss = int(np.isnan(D["O"][days, :NB]).sum())
    miss_days = int((np.isnan(D["O"][days, :NB]).any(1)).sum())
    out = dict(worst_N_diff=worst, cells=res, dec_pool_months_mine=pool_dec, dec_pool_months_code=code_pool_dec,
               pool_sizes_excl_own=pool_sizes, touch=touch_gap, delay2=nan_info,
               missing_bars_eval=miss, days_with_missing=miss_days)
    json.dump(out, open(HERE / "audit_null.json", "w", encoding="utf-8"), indent=1, default=float)
    print(json.dumps(dict(worst_N_diff=worst, dec_mine=pool_dec, dec_code=code_pool_dec, pool_sizes=pool_sizes,
                          missing=miss, miss_days=miss_days), default=float))
    print(pd.DataFrame(res).groupby("var")[["maxdiff_N", "nan_mismatch", "maxdiff_R", "n_nan_R", "n_nan_N"]].max())
    print(pd.DataFrame(touch_gap).to_string())
    print(pd.DataFrame(nan_info).to_string())


if __name__ == "__main__":
    main()
