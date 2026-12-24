"""덧붙임 계산(BRIEF_add.md): 돈 한 묶음 실행 방법 P0~P5, 첫 1분 몫, 흩어짐 거르기. 출력 ../results/add.json. 실행: py run_add.py"""
import json
import os

import numpy as np
import pandas as pd

import run as M

ALP = os.path.join(M.F, "cache", "alp1d_wide.parquet")


def main():
    p = M.Px()
    mem = json.load(open(os.path.join(M.RES, "members_h2.json"), encoding="utf-8"))
    R = pd.read_csv(os.path.join(M.RES, "daily.csv"), index_col=0)
    W = pd.read_csv(os.path.join(M.RES, "daily_ew.csv"), index_col=0)
    ent = {v["entry"]: (t, v) for t, v in mem.items() if v["entry"] <= "2026-12-22"}
    days = sorted(ent)
    pick = {e: [p.si[s] for s in ent[e][1]["ranking"][:3]] for e in days}
    allm = {e: np.array([p.si[s] for s in ent[e][1]["members"] if s in p.si]) for e in days}
    out = {"plans": {}, "first_minute": {}, "dispersion": {}}
    pl = pd.DataFrame({"P0 탭 계산": R[M.BASE], "P1 시가 매도 뒤 09:31 매수": R[f"{M.BASE}|ent0931"],
                       "P2 프리장 매도 뒤 시가 매수": R[["PM_06", "PM_08", "PM_09"]].mean(axis=1), "P3 산 날 10:00 매도": R["D1_1000"]}).loc[days]
    for w, (a, b) in M.WINS.items():
        q = pl.loc[a:b]
        o = {k: {"cum": M.cum(q[k]), "mdd": M.mdd(q[k]), "sd": float(q[k].std()), "mean_over_sd": float(q[k].mean() / q[k].std())} for k in q}
        for nm, c in (("P4 다음 날 10:00, 반씩 번갈아", "D2_1000"), ("P5 다음 날 09:35, 반씩 번갈아", "D2_0935")):
            x = R.loc[a:b, c].to_numpy()
            o[nm] = {"cum": (np.prod(1 + x[0::2]) + np.prod(1 + x[1::2])) / 2 - 1}
        for k in ("P2 프리장 매도 뒤 시가 매수", "P3 산 날 10:00 매도"):
            d = (q[k] - q["P1 시가 매도 뒤 09:31 매수"]).to_numpy()
            o[k]["vs_P1_nw_t"] = M.nw_t(d)
        o["100종목 평균"] = {"cum": M.cum(W.loc[a:b, M.BASE])}
        out["plans"][w] = o
    # 첫 1분
    r1 = p.C1[:, :, 0] / p.O - 1
    fm = pd.DataFrame({"pick": [np.nanmean(r1[pick[e], p.di[e]]) for e in days], "ew": [np.nanmean(r1[allm[e], p.di[e]]) for e in days]}, index=days)
    for w, (a, b) in M.WINS.items():
        q = fm.loc[a:b]
        d = (q.pick - q.ew).to_numpy()
        out["first_minute"][w] = {"pick_pp": q.pick.mean() * 100, "ew_pp": q.ew.mean() * 100, "excess_pp": d.mean() * 100, "nw_t": M.nw_t(d),
                                  "excess_wo3_pp": np.sort(d)[:-3].mean() * 100 if len(d) > 5 else None, "pos": float((d > 0).mean()),
                                  "median_excess_pp": float(np.median(d) * 100)}
    # 공식 시가 대조
    dd = pd.read_parquet(ALP, columns=["symbol", "date", "Open", "Close"])
    dd = dd[(dd.date >= "2026-03-01")]
    op = dd.pivot(index="date", columns="symbol", values="Open")
    cl = dd.pivot(index="date", columns="symbol", values="Close")
    z = []
    for e in days:
        for si in pick[e]:
            s = p.sym[si]
            if e in op.index and s in op.columns and np.isfinite(op.at[e, s]):
                z.append((e, s, p.O[si, p.di[e]] / op.at[e, s] - 1))
    z = pd.DataFrame(z, columns=["e", "s", "diff"])
    out["official_open"] = {"n": len(z), "same_within_1bp": float((z["diff"].abs() < 1e-4).mean()), "abs_median": float(z["diff"].abs().median()),
                            "abs_max": float(z["diff"].abs().max()), "mean": float(z["diff"].mean()), "over_50bp": z[z["diff"].abs() > .005].values.tolist()}
    # 공식 시가로 사고판 기준 성적
    alt = {}
    for e in days:
        i = p.days.index(e)
        nx = p.days[i + 1]
        if nx in op.index:
            v = [op.at[nx, p.sym[si]] / op.at[e, p.sym[si]] - 1 for si in pick[e]]
            alt[e] = np.nanmean(v)
    alt = pd.Series(alt)
    out["official_open"]["base_cum"] = {w: [M.cum(alt.loc[a:b]), M.cum(R.loc[alt.loc[a:b].index, M.BASE])] for w, (a, b) in M.WINS.items() if len(alt.loc[a:b])}
    # 흩어짐: 일봉 종가(분할 반영) + 뒤 며칠은 5분봉 종가
    c5 = pd.DataFrame(p.reg(960).T, index=p.days, columns=p.sym)
    lr = np.log(cl / cl.shift(1))
    lr5 = np.log(c5 / c5.shift(1))
    for d in p.days:
        if d not in lr.index:
            lr.loc[d] = lr5.loc[d].reindex(lr.columns)
    lr = lr.sort_index()
    ix = list(lr.index)
    f = []
    for e in days:
        t, v = ent[e]
        j = ix.index(t)
        sd = lr.iloc[j - 60:j + 1][[s for s in v["members"] if s in lr.columns]].std(axis=1, ddof=1)
        f.append((e, sd.iloc[-1], sd.iloc[:-1].median()))
    f = pd.DataFrame(f, columns=["entry", "disp", "thr"]).set_index("entry")
    on = (f.disp > f.thr)
    base, ew = R.loc[days, M.BASE], W.loc[days, M.BASE]
    fr = base.where(on, 0.0)
    rng = np.random.default_rng(M.SEED)
    D = {}
    for w, (a, b) in M.WINS.items():
        x = M.compare(fr.loc[a:b].to_numpy(), base.loc[a:b].to_numpy(), rng)
        ex = (base - ew).loc[a:b]
        o = on.loc[a:b]
        x.update({"on_days": int(o.sum()), "excess_on_pp": ex[o].mean() * 100, "excess_off_pp": ex[~o].mean() * 100})
        D[w] = x
    D["judge"] = {"1": D["H2"]["delta_pp"] > 0 and D["N2"]["delta_pp"] > 0, "2": D["Q3"]["delta_pp"] > 0 and D["Q4"]["delta_pp"] > 0,
                  "3": D["H2"]["delta_wo3_pp"] > 0, "4": D["N2"]["delta_wo1_pp"] > 0,
                  "on>off": all(D[q]["excess_on_pp"] > D[q]["excess_off_pp"] for q in ("Q3", "Q4"))}
    D["judge"] = {k: bool(v) for k, v in D["judge"].items()}
    out["dispersion"] = D
    f.assign(on=on, base=base, ew=ew).to_csv(os.path.join(M.RES, "dispersion.csv"), float_format="%.8f")
    json.dump(out, open(os.path.join(M.RES, "add.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    for w in ("H2", "N2", "Q3", "Q4"):
        print(w)
        for k, v in out["plans"][w].items():
            print("  ", k, {a: round(b * (100 if a in ("cum", "mdd", "sd") else 1), 2) for a, b in v.items() if b is not None})
        print("   첫 1분", {k: None if v is None else round(v, 3) for k, v in out["first_minute"][w].items()})
        print("   흩어짐", {k: None if v is None else round(v, 3) for k, v in D[w].items()})
    print(D["judge"])
    print(out["official_open"])


if __name__ == "__main__":
    main()
