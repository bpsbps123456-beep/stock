"""발견 사항의 숫자 영향 재기.

py data/derived/analysis/soxs_early_low_hold_20261211/verify/audit_effects.py  → verify/audit_effects.json
1) 종가 경매 대용(16:00 봉 시가)이 Yahoo 공식 종가와 0.2% 넘게 다른 4일을 Yahoo 값으로 바꾸면 32칸 E가 얼마나 바뀌나.
2) C1(다음 날 종가) 설정의 겹치는 보유를 순차 복리로 묶은 숫자(이동 전방 10·11월, 전 구간 1위)를 겹침 없이 다시 재면.
3) score()가 수익 0인 거래를 빼는 영향(1위 설정이 바뀌나).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE))
import hold as Hd  # noqa: E402
import audit_trading as AT  # noqa: E402


def cell_table(D):
    rows = []
    for X in Hd.X_GRID:
        df = Hd.outcomes(D, Hd.detect(D, X))
        for e in Hd.EXITS:
            E = df[f"E_{e}"]
            a = Hd.pmask(df["date"], "A").to_numpy(); q = Hd.pmask(df["date"], "Q4").to_numpy()
            rows.append(dict(cell=f"X{Hd.xs(X)}|{e}", H2=float(E.mean()), A=float(E[a].mean()), Q4=float(E[q].mean())))
    return pd.DataFrame(rows).set_index("cell")


def main():
    D = Hd.load()
    base = cell_table(D)
    y = pd.read_csv(Hd.REPO / "data/derived/analysis/indicator_review_20261209/results/daily_SOXS.csv")
    ymap = dict(zip(y["Date"].astype(str), y["Close"]))
    dstr = np.array([str(x.date()) for x in D["dates"]])
    patched = []
    for k, ds in enumerate(dstr):
        if ds in ymap and ds >= "2026-06-01":
            v = float(ymap[ds])
            if abs(D["EX"]["C0"][k] / v - 1) > 0.002:
                patched.append((ds, float(D["EX"]["C0"][k]), v))
                D["EX"]["C0"][k] = v
                D["close"][k] = v
                # 앞 세션의 C1
                prev = np.flatnonzero(D["next_date"] == ds)
                for p in prev:
                    D["EX"]["C1"][p] = v
    Hd.null_tables(D)
    pat = cell_table(D)
    diff = (pat - base)
    g2_base = ((base["A"] > 0) & (base["Q4"] > 0))
    g2_pat = ((pat["A"] > 0) & (pat["Q4"] > 0))
    out = dict(patched_days=patched,
               close_proxy=dict(max_abs_dE_H2=float(diff["H2"].abs().max()), max_abs_dE_A=float(diff["A"].abs().max()),
                                max_abs_dE_Q4=float(diff["Q4"].abs().max()),
                                G2_cells_base=g2_base[g2_base].index.tolist(), G2_cells_patched=g2_pat[g2_pat].index.tolist(),
                                H2_E_sign_flips=diff.index[(np.sign(base["H2"]) != np.sign(pat["H2"]))].tolist()))
    # 2) 겹침
    D = Hd.load()
    days, R, names, TM, ED, zero = AT.build(D)
    dates = D["dates"][days]
    ym = dates.year * 100 + dates.month
    tr = json.load(open(Hd.RESULTS / "main.json", encoding="utf-8"))["trading"]
    nmz = [AT.nm(t) for t in names]
    wf = []
    for x in tr["wf"]["months"]:
        c = nmz.index(x["pick"]); e = names[c][2]
        te = ym == x["month"]
        r = R[te, c]; tm = TM[te, c]
        no = AT.nonoverlap(D, days[te], r, tm, e)
        wf.append(dict(month=x["month"], pick=x["pick"], code_ret=x["ret"], nonoverlap_ret=float(np.prod(1 + no) - 1),
                       trades=int(tm.sum()), nonoverlap_trades=int(len(no)),
                       mean_trade=float(r[tm].mean()) if tm.any() else None))
    out["wf_overlap"] = dict(months=wf, total_code=tr["wf"]["total"],
                             total_nonoverlap=float(np.prod([1 + w["nonoverlap_ret"] for w in wf]) - 1),
                             q4_code=tr["wf"]["q4"],
                             q4_nonoverlap=float(np.prod([1 + w["nonoverlap_ret"] for w in wf if w["month"] >= 202610]) - 1))
    # 3) 수익 0 거래
    zr = []
    for c in range(R.shape[1]):
        z = int(((R[:, c] == 0) & TM[:, c]).sum())
        if z:
            zr.append((nmz[c], z, [str(d.date()) for d in dates[(R[:, c] == 0) & TM[:, c]]]))
    a = ym <= 202609
    sc_keep = np.array([AT.score(R[a & TM[:, c], c], 3, drop_zero=False) for c in range(R.shape[1])])
    out["zero_trades"] = dict(cells=zr, fwd_pick_keep_zero=nmz[int(np.argmax(sc_keep))], fwd_pick_code=tr["fwd"]["pick"])
    # 4) 본 32칸 C1 'cum'(summary.csv H2_cum·Q4_cum)의 겹침
    c1 = []
    for X in Hd.X_GRID:
        c = nmz.index(f"W90_X{Hd.xs(X)}|C1")
        for per, msk in (("H2", np.ones(len(days), bool)), ("Q4", dates >= "2026-10-01")):
            r, tm = R[msk, c], TM[msk, c]
            no = AT.nonoverlap(D, days[msk], r, tm, "C1")
            c1.append(dict(cell=f"X{Hd.xs(X)}|C1", per=per, trades=int(tm.sum()),
                           consecutive=int((tm[1:] & tm[:-1]).sum()),
                           cum_code=float(np.prod(1 + r[tm]) - 1), cum_nonoverlap=float(np.prod(1 + no) - 1),
                           cum_half=float(np.prod(1 + r[tm] / 2) - 1)))
    out["c1_cum_overlap"] = c1
    json.dump(out, open(HERE / "audit_effects.json", "w", encoding="utf-8"), indent=1, default=float, ensure_ascii=False)
    print(json.dumps(out, default=float, ensure_ascii=False, indent=1))
    print(pd.concat([base.add_suffix("_base"), pat.add_suffix("_pat")], axis=1).round(5).to_string())


if __name__ == "__main__":
    main()
