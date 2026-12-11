"""사후(설명용) — 급락 뒤 날만(저점 ≤ 시가×(1−dip)) 견고성. BRIEF §4 '급락 뒤 날만(설명용)'을 넓혀 본다. 판정에 쓰지 않는다.
py data/derived/analysis/soxs_early_low_hold_20261211/code/dip_posthoc.py  → results/dip_posthoc.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hold as Hd  # noqa: E402

S = Hd.S


def main():
    Hd.check_manifest()
    D = Hd.load()
    o0 = D["O"][:, 0]
    var = {"main": {}, "delay2": dict(delay=2), "touch": dict(trig="touch"), "W60": dict(W=60), "W120": dict(W=120)}
    out, pv = [], []
    for dip in (0.03, 0.05, 0.07):
        for X in Hd.X_GRID:
            dfs = {vn: Hd.outcomes(D, Hd.detect(D, X, **kw)) for vn, kw in var.items()}
            for e in Hd.EXITS:
                row = dict(dip=dip, X=X, exit=e)
                for vn, df in dfs.items():
                    m = df["low"].to_numpy() <= o0[df["day"].to_numpy()] * (1 - dip)
                    E = df[f"E_{e}"].to_numpy()[m]
                    dates = df["date"].to_numpy()[m]
                    q4 = dates >= np.datetime64("2026-10-01")
                    row[vn] = dict(n=int(m.sum()), E=float(np.nanmean(E)) if m.any() else None,
                                   EA=float(np.nanmean(E[~q4])) if (~q4).any() else None,
                                   EQ=float(np.nanmean(E[q4])) if q4.any() else None,
                                   med=float(np.nanmedian(E)) if m.any() else None)
                    if vn == "main":
                        wk = df["week"].to_numpy()[m]
                        row["p_sf"] = Hd.signflip(E, wk, S.seed_of("dipph", dip, X, e))
                        b = S.boot(E, wk, S.seed_of("dipboot", dip, X, e))
                        row["lo"], row["hi"] = b["lo"], b["hi"]
                        # 가장 큰 하루를 빼면
                        if m.sum() >= 3:
                            Es = np.sort(E[~np.isnan(E)])
                            row["E_drop_top1"] = float(Es[:-1].mean())
                pv.append(row["p_sf"])
                out.append(row)
    holm = S.holm(np.array(pv, float))
    for r, h in zip(out, holm):
        r["p_holm_96"] = float(h)
    extra = bands(D, o0)
    json.dump(dict(nested=out, **extra), open(Hd.RESULTS / "dip_posthoc.json", "w", encoding="utf-8"), indent=1,
              default=float)
    print(json.dumps(extra, ensure_ascii=False, default=float)[:4000])
    for r in out:
        if r["dip"] == 0.03 or r["exit"] in ("C0", "A0"):
            m = r["main"]
            print(f"dip{r['dip']*100:g} X{r['X']*100:g} {r['exit']}: n {m['n']} E {m['E']*100 if m['E'] is not None else float('nan'):+.2f} "
                  f"A {(m['EA'] or 0)*100:+.2f} Q4 {(m['EQ'] or 0)*100:+.2f} med {(m['med'] or 0)*100:+.2f} "
                  f"drop1 {r.get('E_drop_top1', float('nan'))*100:+.2f} lo {r['lo']*100:+.2f} p {r['p_sf']:.2f} holm {r['p_holm_96']:.2f} | "
                  + " ".join(f"{vn} {(r[vn]['E'] or 0)*100:+.2f}" for vn in ("delay2", "touch", "W60", "W120")))


def bands(D, o0):
    """검증 지적(2026-12-11): 3·5·7%는 서로 포함하는 묶음이다. 겹치지 않는 깊이 구간과 고유 날 수, 12/10 비교, 주문 시간 안 비율."""
    edges = [(0.0, 0.03), (0.03, 0.05), (0.05, 0.07), (0.07, 1.0)]
    rows, uniq = [], {}
    dfs = {X: Hd.outcomes(D, Hd.detect(D, X)) for X in Hd.X_GRID}
    for X, df in dfs.items():
        dv = 1 - df["low"].to_numpy() / o0[df["day"].to_numpy()]
        for lo, hi in edges:
            m = (dv >= lo) & (dv < hi)
            for e in Hd.EXITS:
                E = df[f"E_{e}"].to_numpy()[m]
                rows.append(dict(X=X, band=f"{lo*100:g}-{hi*100:g}", exit=e, n=int(m.sum()),
                                 E=float(np.nanmean(E)) if m.any() else None))
        for th in (0.03, 0.05, 0.07):
            uniq.setdefault(th, set()).update(df["date"][(dv >= th) & (Hd.X_GRID.index(X) >= 4)].astype(str))
    x5 = dfs[0.05]
    dv5 = 1 - x5["low"].to_numpy() / o0[x5["day"].to_numpy()]
    deep = x5[dv5 >= 0.07]
    ex = dict(n=int(len(deep)), E_mean=float(deep["E_C0"].mean()), E_median=float(deep["E_C0"].median()),
              beat=int((deep["E_C0"] > 0).sum()), best_R=float(deep["R_C0"].max()),
              dates=[str(d.date()) for d in deep["date"]],
              all_x5_ge_1210=int((x5["R_C0"] >= 0.12755).sum()), all_x5=int(len(x5)))
    win = {}
    for X, df in dfs.items():
        mm = D["m_mid"][df["day"].to_numpy()]
        e = df["j"].to_numpy() < mm
        w = mm == 30
        win[Hd.xs(X)] = dict(all=float(e.mean()), winter=float(e[w].mean()) if w.any() else None, n_winter=int(w.sum()))
    return dict(bands=rows, unique_days_X6to10={f"{k*100:g}": len(v) for k, v in uniq.items()}, x5_deep7=ex,
                in_window=win)


if __name__ == "__main__":
    main()
