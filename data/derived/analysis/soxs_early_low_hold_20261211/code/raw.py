"""원래 수익(기술적) 기준 판정 (BRIEF_raw.md, 사전 등록 8500f57e). 같은 분 대조를 빼지 않는다.

py data/derived/analysis/soxs_early_low_hold_20261211/code/raw.py   → results/raw.json·raw_summary.csv·raw_monthly.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hold as Hd  # noqa: E402

S = Hd.S
MONTHS = (202607, 202608, 202609, 202610, 202611, 202612)
VAR = {"delay2": dict(delay=2), "touch": dict(trig="touch"), "W60": dict(W=60), "W120": dict(W=120)}


def equity(r):
    eq = np.cumprod(np.r_[1.0, 1 + np.asarray(r, float)])
    return float(eq[-1] - 1), float((eq / np.maximum.accumulate(eq) - 1).min())


def cell(df, e, tag):
    R = df[f"R_{e}"].to_numpy()
    wk = df["week"].to_numpy()
    ym = (df["date"].dt.year * 100 + df["date"].dt.month).to_numpy()
    kk = Hd.kept(Hd.dstr(df["date"]), df["next_date"].to_numpy(), e)
    b = S.boot(R, wk, S.seed_of("rawboot", tag))
    cum, mdd = equity(R[kk])
    gain, loss = R[R > 0].sum(), -R[R < 0].sum()
    out = dict(n=int(len(R)), mean=float(R.mean()), lo=b["lo"], hi=b["hi"], median=float(np.median(R)),
               win=float((R > 0).mean()), pf=float(gain / loss) if loss > 0 else None, worst=float(R.min()),
               best=float(R.max()), cum=cum, mdd=mdd, n_kept=int(kk.sum()),
               p_sf=Hd.signflip(R, wk, S.seed_of("rawsf", tag)))
    a, q = ym <= 202609, ym >= 202610
    out["A"] = float(R[a].mean()) if a.any() else None
    out["Q4"] = float(R[q].mean()) if q.any() else None
    out["Q4_cum"], out["Q4_mdd"] = equity(R[q & kk])
    out["Q4_n"] = int(q.sum())
    mon = {}
    for mth in MONTHS:
        m = ym == mth
        mon[str(mth)] = dict(n=int(m.sum()), mean=float(R[m].mean()) if m.any() else None,
                             cum=equity(R[m & kk])[0] if (m & kk).any() else 0.0)
    out["months"] = mon
    out["pos_months"] = int(sum((v["mean"] or 0) > 0 for v in mon.values()))
    return out


def main():
    h = Hd.check_manifest()
    D = Hd.load()
    dfs = {X: Hd.outcomes(D, Hd.detect(D, X)) for X in (0.01,) + Hd.X_GRID}
    rob = {vn: {X: Hd.outcomes(D, Hd.detect(D, X, **kw)) for X in Hd.X_GRID} for vn, kw in VAR.items()}
    cells, pv = [], []
    for X in Hd.X_GRID:
        for e in Hd.EXITS:
            tag = f"X{Hd.xs(X)}|{e}"
            c = cell(dfs[X], e, tag)
            c["robust"] = {vn: float(rob[vn][X][f"R_{e}"].mean()) for vn in VAR}
            pr = dfs[Hd.X_PREV[X]]
            c["step"] = Hd.joint_diff((dfs[X][f"R_{e}"].to_numpy(), dfs[X]["week"].to_numpy()),
                                      (pr[f"R_{e}"].to_numpy(), pr["week"].to_numpy()), S.seed_of("rawstep", tag))
            c.update(cell=tag, X=X, exit=e)
            cells.append(c); pv.append(c["p_sf"])
    for c, ph in zip(cells, S.holm(np.array(pv, float))):
        c["p_holm"] = float(ph)
        c["R1"] = bool(c["mean"] > 0 and c["lo"] > 0 and ph < 0.05)
        c["R2"] = bool((c["A"] or -1) > 0 and (c["Q4"] or -1) > 0)
        c["R3"] = bool(c["pos_months"] >= 5)
        c["R4"] = bool(all(v > 0 for v in c["robust"].values()))
        c["R5"] = bool(c["step"]["diff"] is not None and c["step"]["diff"] > 0 and c["step"]["lo"] > 0)
        c["rule"] = c["R1"] and c["R2"] and c["R3"] and c["R4"]
        c["accel"] = c["rule"] and c["R5"]
    curve = []
    for X in Hd.CURVE:
        df = dfs[X] if X in dfs else Hd.outcomes(D, Hd.detect(D, X))
        for e in Hd.EXITS:
            R = df[f"R_{e}"]
            q = (df["date"] >= "2026-10-01").to_numpy()
            curve.append(dict(X=X, exit=e, n=int(len(R)), mean=float(R.mean()), win=float((R > 0).mean()),
                              Q4=float(R[q].mean()) if q.any() else None))
    # 참고: 매일 정규장 시가 매수 → 같은 청산(한 자리)
    days = Hd.eval_days(D)
    every = {}
    for e in Hd.EXITS:
        kk = Hd.kept(Hd.dstr(D["dates"][days]), D["next_date"][days], e)
        r = D["EX"][e][days] / D["O"][days, 0] - 1
        q = D["dates"][days] >= "2026-10-01"
        every[e] = dict(mean=float(np.nanmean(r)), cum=equity(r[kk])[0], mdd=equity(r[kk])[1],
                        Q4_cum=equity(r[kk & q])[0])
    tr = Hd.trading(D)
    judge = dict(rule=[c["cell"] for c in cells if c["rule"]], accel=[c["cell"] for c in cells if c["accel"]],
                 **{g: int(sum(c[g] for c in cells)) for g in ("R1", "R2", "R3", "R4", "R5")})
    json.dump(dict(manifest=h, judge=judge, cells=cells, curve=curve, every_day=every, trading=tr),
              open(Hd.RESULTS / "raw.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    flat = [{k: v for k, v in c.items() if k not in ("months", "robust", "step")} |
            {f"rob_{k}": v for k, v in c["robust"].items()} | {"step": c["step"]["diff"], "step_lo": c["step"]["lo"]}
            for c in cells]
    pd.DataFrame(flat).to_csv(Hd.RESULTS / "raw_summary.csv", index=False, float_format="%.6g")
    pd.DataFrame([dict(cell=c["cell"], month=m, **v) for c in cells for m, v in c["months"].items()]).to_csv(
        Hd.RESULTS / "raw_monthly.csv", index=False, float_format="%.6g")
    print(json.dumps(judge, ensure_ascii=False))


if __name__ == "__main__":
    main()
