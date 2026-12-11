"""봉 크기를 바꾸면? (2026-12-11 사용자 "이건 몇 분 봉을 봐야 하는 거야? 딱 특정 봉이 정해져 있는 건가?") — 설명용 점검.

정규장 1분봉을 k분봉(09:30부터 k분 단위)으로 묶는다. 같은 규칙(첫 W분 안 저점, k분봉 종가 ≥ 저점×(1+X), 다음 k분봉 시가 진입)과
같은 청산(종가 경매·애프터 끝·다음 날 시가·다음 날 종가), 한 자리 복리, 7/1~12/9, 비용 0%.
py data/derived/analysis/soxs_early_low_hold_20261211/code/timeframe.py   → results/timeframe.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hold as Hd  # noqa: E402
import raw as RW  # noqa: E402

NB = Hd.NB
KS = (1, 2, 3, 5, 10, 15)
CFG = [(120, 0.04, "C1"), (60, 0.06, "C1"), (120, 0.06, "C1"), (60, 0.06, "A0"), (120, 0.015, "C0")]


def bars(D, k, day):
    O, H, L, C = (D[x][day, :NB] for x in "OHLC")
    nb = -(-NB // k)
    o, h, l, c = (np.full(nb, np.nan) for _ in range(4))
    for b in range(nb):
        s = slice(b * k, min((b + 1) * k, NB))
        ok = ~np.isnan(O[s])
        if not ok.any():
            continue
        o[b] = O[s][ok][0]; c[b] = C[s][ok][-1]
        h[b] = np.nanmax(H[s]); l[b] = np.nanmin(L[s])
    return o, h, l, c


def detect_k(D, k, X, W):
    out = []
    for day in Hd.eval_days(D):
        o, h, l, c = bars(D, k, day)
        lo = np.where(np.isnan(l), np.inf, l)
        RL = np.minimum.accumulate(lo)
        new = np.r_[True, lo[1:] < RL[:-1]]
        LB = np.maximum.accumulate(np.where(new, np.arange(len(lo)), 0)) * k     # 저점 봉 시작 분
        with np.errstate(invalid="ignore"):
            cond = (LB <= W - 1) & np.isfinite(RL) & ~np.isnan(c) & (c >= RL * (1 + X))
        cond[-1] = False                                                          # 다음 봉이 정규장 안이어야
        if not cond.any():
            continue
        i = int(cond.argmax())
        nxt = np.flatnonzero(~np.isnan(o[i + 1:]))
        if not len(nxt):
            continue
        out.append((day, i * k, o[i + 1 + nxt[0]]))
    return out


def main():
    h = Hd.check_manifest()
    D = Hd.load()
    res = []
    for W, X, e in CFG:
        for k in KS:
            ev = detect_k(D, k, X, W)
            day = np.array([x[0] for x in ev]); p0 = np.array([x[2] for x in ev])
            R = D["EX"][e][day] / p0 - 1
            kk = Hd.kept(Hd.dstr(D["dates"][day]), D["next_date"][day], e)
            cum, mdd = RW.equity(R[kk])
            q = D["dates"][day] >= "2026-10-01"
            res.append(dict(cfg=f"W{W}_X{Hd.xs(X)}|{e}", k=k, signals=int(len(R)), n=int(kk.sum()), cum=cum, mdd=mdd,
                            win=float((R[kk] > 0).mean()), mean=float(R[kk].mean()), Q4_cum=RW.equity(R[kk & q])[0],
                            sig_median_min=float(np.median([x[1] for x in ev]))))
            r = res[-1]
            print(f"{r['cfg']:>14} {k:>2}분: 거래 {r['n']:>3} 누적 {r['cum']*100:+7.1f}% 낙폭 {r['mdd']*100:6.1f}% "
                  f"이김 {r['win']*100:4.0f}% 10~12월 {r['Q4_cum']*100:+6.1f}% 신호 중앙 {r['sig_median_min']:.0f}분")
    json.dump(dict(manifest=h, rows=res), open(Hd.RESULTS / "timeframe.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
