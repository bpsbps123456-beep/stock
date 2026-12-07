"""대전제 사용자 초점 표(2026-12-07): SOXL·SOXX 40분 24시간 빨간 봉 k=2~6 → SOXS, 전제 없음 + SOXX 이평선 전제 60,
청산 C0·C1·C2·K_NEXT·SL0TP5|C2·SL5TP5|C1. 겹치지 않는 순차 거래의 2026·반기·최근 분기·2025 가을과 월별, 같은 전제 '보유'와 비교.
결과: ../regime/user_table.csv, user_table_monthly.csv
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

import atoms_regime as AR
import engine as E
import scan as S

OUT = E.ROOT / "regime"
PAIRS = ("SOXL>SOXS", "SOXX>SOXS")
EXITS = ("C0", "C1", "C2", "K_NEXT", "SL0TP5|C2", "SL5TP5|C1")


def main():
    hold = pd.read_csv(OUT / "hold_baseline.csv").set_index("regime")
    rows, mrows = [], []
    for p in PAIRS:
        for e in ("close", "break"):
            for x in ("free", "kst"):
                ev, R, XT = S.load((p, 40, "24h", "co", e, x))
                rm = AR.regime_masks(ev["t_sig"].to_numpy())
                for filt in ["ALL"] + AR.NAMES:
                    mask = np.ones(len(ev), bool) if filt == "ALL" else rm[filt]
                    for k in S.KS:
                        m = mask & (ev.k.to_numpy() == k)
                        sub = ev[m].reset_index(drop=True)
                        for exn in EXITS:
                            s = E.EXIT_NAMES.index(exn)
                            rep, _ = E.strategy_report(sub, R[m, s], XT[m, s])
                            row = dict(pair=p, entry=e, exec=x, k=k, filt=filt, exit=exn)
                            for w in ("y2026", "h1", "h2", "q4", "aux2025"):
                                row[f"{w}_n"] = rep[w]["n"]
                                row[f"{w}_cum"] = rep[w]["compound"]
                                row[f"{w}_mean"] = rep[w]["mean"]
                            mon = rep["monthly"]
                            row["months_traded"] = len(mon)
                            row["months_pos"] = int(sum(v > 0 for v in mon.values()))
                            hk = filt.replace("reg.", "").replace(".live", ".close")
                            row["hold_y2026"] = hold.loc[hk, "y2026"] / 100 if hk in hold.index else np.nan
                            rows.append(row)
                            for mm, v in mon.items():
                                mrows.append(dict(pair=p, entry=e, exec=x, k=k, filt=filt, exit=exn, month=mm, ret=v,
                                                  n=rep["monthly_n"][mm]))
        print(p, "done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "user_table.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(mrows).to_csv(OUT / "user_table_monthly.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
