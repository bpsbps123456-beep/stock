"""실행 판(BRIEF 판정 7)의 메뉴 하루 수익. P0: 10:00 매도를 09:55 가격으로. P1: 거기에 저녁 고르기 매수를 09:31 가격으로(전날 방법이 '다음 날 시가 매도'였을 때).
출력 ../results/methods_p0.csv, methods_p1.csv. 실행: py -W ignore practical.py"""
import os

import numpy as np
import pandas as pd

import methods as Q


def main():
    P = Q.load()
    out = [{}, {}]
    for e, t, x in sorted((x["entry"], t, x) for t, x in P["mem"].items() if Q.FIRST <= x["entry"] <= Q.LAST):
        d = P["di"][e]
        _, ch = Q.choose(P, t, e, x)
        O, nx, s55, b31, b34 = P["O"][:, d], P["O"][:, d + 1], P["C1"][:, d, 24], P["C1"][:, d, 0], P["C1"][:, d, 3]
        nx, b31 = np.where(np.isfinite(nx), nx, P["C"][:, d]), np.where(np.isfinite(b31), b31, O)
        for v in (0, 1):
            out[v][e] = {f"{k}|{ex}": float(np.nansum(px[ix] / ((b31 if v else O) if k[0] == "E" else b34)[ix] - 1) / 3)
                         for k, ix in ch.items() for ex, px in (("1000", s55), ("NEXT", nx))}
    for v in (0, 1):
        pd.DataFrame(out[v]).T.to_csv(os.path.join(Q.RES, f"methods_p{v}.csv"), float_format="%.8f", index_label="entry")


if __name__ == "__main__":
    main()
