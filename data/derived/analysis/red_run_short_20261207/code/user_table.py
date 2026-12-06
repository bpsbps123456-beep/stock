"""사용자 본안 표(2026-12-07): SOXL·SOXX 40분 24시간 빨간 봉 k=3·4 → SOXS, 그날 종가(C0)·다음 날 종가(C1)·다음 한국 08:00(K_NEXT),
필터 = 없음 + 유망 원자 + 사용자 지정 원자 각각 하나. 겹치지 않는 순차 거래로 2026 월별·누적·반기·최근 분기.
결과: ../results/user_table.csv(행 = 조합), user_table_monthly.csv(행 = 조합 × 월)
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

import combine as C
import engine as E
import scan as S

PAIRS = ("SOXL>SOXS", "SOXX>SOXS")
KS = (3, 4)
EXITS = ("C0", "C1", "K_NEXT")
EXECS = ("free", "kst")
ENTRIES = ("close", "break")


def main():
    short, _ = C.shortlist(max_promising=200)          # 유망 63개 + 사용자 지정
    mods = C.atom_modules()
    rows, mrows = [], []
    for p in PAIRS:
        for e in ENTRIES:
            raw = E.events(E.PAIRS[p][0], 40, "24h", "co", e)
            A = C.union_atoms(E.Ctx(p, 40, "24h", "co", e, raw), mods)
            pos = pd.Series(np.arange(len(raw)), index=pd.MultiIndex.from_arrays([raw.t_sig.values, raw.k.values]))
            for x in EXECS:
                ev, R, XT = S.load((p, 40, "24h", "co", e, x))
                ridx = pos.reindex(pd.MultiIndex.from_arrays([ev.t_sig.values, ev.k.values])).to_numpy().astype(int)
                for filt in ["ALL"] + short:
                    mask = np.ones(len(ev), bool) if filt == "ALL" else np.nan_to_num(
                        np.asarray(A[filt], float)[ridx], nan=0).astype(bool)
                    for k in KS:
                        m = mask & (ev.k.to_numpy() == k)
                        sub = ev[m].reset_index(drop=True)
                        for exn in EXITS:
                            s = E.EXIT_NAMES.index(exn)
                            rep, take = E.strategy_report(sub, R[m, s], XT[m, s])
                            row = dict(pair=p, entry=e, exec=x, k=k, filt=filt, exit=exn)
                            for w in ("y2026", "h1", "h2", "q4", "aux2025"):
                                row[f"{w}_n"] = rep[w]["n"]
                                row[f"{w}_cum"] = rep[w]["compound"]
                                row[f"{w}_mean"] = rep[w]["mean"]
                            mon = rep["monthly"]
                            row["months_pos"] = int(sum(v > 0 for v in mon.values()))
                            row["months"] = len(mon)
                            rows.append(row)
                            for mm, v in mon.items():
                                mrows.append(dict(pair=p, entry=e, exec=x, k=k, filt=filt, exit=exn, month=mm, ret=v,
                                                  n=rep["monthly_n"][mm]))
        print(p, "done", flush=True)
    pd.DataFrame(rows).to_csv(E.RESULTS / "user_table.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(mrows).to_csv(E.RESULTS / "user_table_monthly.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
