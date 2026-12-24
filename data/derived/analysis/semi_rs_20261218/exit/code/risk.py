"""장세 위험 참고(판정에 안 씀): 2025-03-10~2026-06-30 상위 3을 같은 매도 시각으로. 입력 bars5m_risk.parquet, wide picks. 출력 ../results/risk.json"""
import json
import os

import numpy as np
import pandas as pd

import run as M

NY = "America/New_York"


def main():
    d = pd.read_parquet(os.path.join(M.CACHE, "bars5m_risk.parquet"))
    d = d[d.v > 0]
    t = d.t.dt.tz_convert(NY)
    d["d"], d["m"] = t.dt.strftime("%Y-%m-%d"), t.dt.hour * 60 + t.dt.minute
    pk = pd.read_csv(os.path.join(M.F, "wide", "results", "main", "picks_N100.csv"))
    pk = pk[(pk["rank"] <= 3) & (pk.entry_date < "2026-07-01")]
    reg = d[(d.m >= 570) & (d.m < 960)]
    g = {k: (x.m.to_numpy(), x.o.to_numpy(), x.c.to_numpy()) for k, x in reg.groupby(["symbol", "d"])}
    pre = d[(d.m >= 480) & (d.m < 510)]
    vw = pre.assign(z=pre.vw * pre.v).groupby(["symbol", "d"])[["z", "v"]].sum()
    vw = (vw.z / vw.v).to_dict()
    nxt = {e: M.CAL.next_session(e).date().isoformat() for e in pk.entry_date.unique()}
    cm = {}
    for x in set(nxt) | set(nxt.values()):
        c = M.CAL.session_close(x).tz_convert(NY)
        cm[x] = c.hour * 60 + c.minute

    def op(s, x):
        a = g.get((s, x))
        return a[1][0] if a is not None and a[0][0] < 600 else np.nan

    def at(s, x, h):
        a = g.get((s, x))
        if a is None:
            return np.nan
        k = a[0] + 5 <= min(h, cm[x])
        return a[2][k][-1] if k.any() else np.nan
    rows = []
    for e, q in pk.groupby("entry_date"):
        r = {"entry": e}
        z = []
        for s in q.ticker:
            o, n = op(s, e), nxt[e]
            z.append([at(s, e, 575) / o, at(s, e, 600) / o, at(s, e, 960) / o, vw.get((s, n), op(s, n)) / o, op(s, n) / o, at(s, n, 575) / o, at(s, n, 600) / o])
        with np.errstate(invalid="ignore"):
            m = np.nanmean(np.array(z, float), axis=0) - 1
        r.update(dict(zip(["D1_0935", "D1_1000", "D1_CLOSE", "PM_08", "D2_OPEN", "D2_0935", "D2_1000"], m)))
        rows.append(r)
    R = pd.DataFrame(rows).set_index("entry")
    out = {"nan_rows": int(R.isna().any(axis=1).sum())}
    for w, (a, b) in {"Y25": ("2025-03-10", "2025-12-31"), "H1": ("2026-01-02", "2026-06-30")}.items():
        out[w] = {k: round(M.cum(R.loc[a:b, k].dropna()) * 100, 1) for k in R} | {"n": len(R.loc[a:b])}
    json.dump(out, open(os.path.join(M.RES, "risk.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(out)


if __name__ == "__main__":
    main()
