"""Critic checks (read-only): dip bands, unique days, 12/10 rank, order-window share, events recompute."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import hold as Hd

out = {}
ev = pd.read_csv(HERE.parent / "results/events.csv")
# 1. recompute cell means from events.csv
rec = {}
for X, g in ev.groupby("X"):
    for e in Hd.EXITS:
        E = g[f"E_{e}"].dropna(); R = g[f"R_{e}"][E.index]; N = g[f"N_{e}"][E.index]
        q4 = g.loc[E.index, "date"] >= "2026-10-01"
        rec[f"X{X*100:g}|{e}"] = dict(n=len(E), R=R.mean(), win=(R > 0).mean(), N=N.mean(), E=E.mean(),
                                      EA=E[~q4].mean(), EQ=E[q4].mean(), nQ=int(q4.sum()),
                                      cumR=float(np.prod(1 + R) - 1))
out["recompute"] = rec
m = json.load(open(HERE.parent / "results/main.json", encoding="utf-8"))
mism = []
for c in m["cells"]:
    r = rec[c["cell"]]; h = c["stats"]["H2"]
    for k in ("n", "R", "win", "N", "E"):
        if abs(r[k] - h[k]) > 1e-4:
            mism.append((c["cell"], k, r[k], h[k]))
out["recompute_mismatch"] = mism

# 2. dip bands
Hd.check_manifest()
D = Hd.load()
o0 = D["O"][:, 0]
dates = D["dates"]
dmap = {str(pd.Timestamp(d).date()): i for i, d in enumerate(dates)}
ev["day"] = ev["date"].map(dmap)
ev["dd"] = ev["low"] / o0[ev["day"].to_numpy()] - 1
bands = {}
for X, g in ev.groupby("X"):
    row = {}
    for name, lo_, hi_ in (("<3", -0.03, 9), ("3-5", -0.05, -0.03), ("5-7", -0.07, -0.05), (">=7", -9, -0.07)):
        s = g[(g.dd > lo_ - 1e-12) & (g.dd <= hi_)] if name != "<3" else g[g.dd > -0.03]
        if name == "3-5": s = g[(g.dd <= -0.03) & (g.dd > -0.05)]
        if name == "5-7": s = g[(g.dd <= -0.05) & (g.dd > -0.07)]
        if name == ">=7": s = g[g.dd <= -0.07]
        row[name] = dict(n=len(s), E_C0=float(s.E_C0.mean()) if len(s) else None,
                         E_A0=float(s.E_A0.mean()) if len(s) else None,
                         pos_C0=int((s.E_C0 > 0).sum()), dates=list(s.date))
    bands[f"{X*100:g}"] = row
out["bands"] = bands
# unique days across X6-10 in dip>=3 and >=7
for thr, nm in ((-0.03, "ge3"), (-0.05, "ge5"), (-0.07, "ge7")):
    s = ev[(ev.X >= 0.06) & (ev.dd <= thr)]
    out[f"unique_days_X6_10_{nm}"] = sorted(set(s.date))
    s2 = ev[(ev.dd <= thr)]
    out[f"unique_days_allX_{nm}"] = len(set(s2.date))
# 3. 12/10 context: X5 C0 R distribution
g5 = ev[ev.X == 0.05]
out["x5_R_C0_max"] = float(g5.R_C0.max()); out["x5_R_C0_top5"] = sorted(g5.R_C0.round(4).tolist())[-5:]
out["x5_E_C0_top5"] = sorted(g5.E_C0.round(4).tolist())[-5:]
out["x5_n_R_ge_0.1275"] = int((g5.R_C0 >= 0.1275).sum())
s7 = g5[g5.dd <= -0.07]
out["x5_ge7_days"] = s7[["date", "dd", "R_C0", "E_C0", "E_A0", "entry_et"]].round(4).values.tolist()
# 4. order window: entry before KST 24:00
ev["mmid"] = D["m_mid"][ev["day"].to_numpy()]
ev["inwin"] = ev["j"] < ev["mmid"]
ow = {}
for X, g in ev.groupby("X"):
    w = g[g.date >= "2026-11-03"]
    ow[f"{X*100:g}"] = dict(all=float(g.inwin.mean()), winter_n=len(w), winter_share=float(w.inwin.mean()) if len(w) else None,
                            E_C0_inwin=float(g[g.inwin].E_C0.mean()), n_inwin=int(g.inwin.sum()),
                            E_C0_outwin=float(g[~g.inwin].E_C0.mean()) if (~g.inwin).any() else None,
                            n_outwin=int((~g.inwin).sum()))
out["order_window"] = ow
# 5. 12/9 events (C1/O1 exit on 12/10)
out["events_1209"] = ev[ev.date == "2026-12-09"][["X", "R_O1", "R_C1", "E_C1", "next_date"]].round(4).values.tolist()
# 6. E sign counts
Es = [c["stats"]["H2"]["E"] for c in m["cells"]]
out["E_pos_cells"] = [c["cell"] for c in m["cells"] if c["stats"]["H2"]["E"] > 0]
out["E_range"] = [min(Es), max(Es)]
out["R_neg_cells"] = [c["cell"] for c in m["cells"] if c["stats"]["H2"]["R"] < 0]
out["cum_neg_cells"] = [c["cell"] for c in m["cells"] if c["stats"]["H2"]["cum"] < 0]
# 7. RW bias t
rw = json.load(open(HERE.parent / "results/rw_null.json"))["cells"]
out["rw_t"] = {k: v["rw_mean"] / (v["rw_sd"] / 10) for k, v in rw.items()}
# 8. WF null for Q4 months
wf = m["trading"]["wf"]["months"]
out["wf_null_q4"] = float(np.prod([1 + x["null_cum"] for x in wf if x["month"] >= 202610]) - 1)
out["wf_sep"] = [x for x in wf if x["month"] == 202609]
json.dump(out, open(HERE / "critic_check.json", "w", encoding="utf-8"), indent=1, default=str, ensure_ascii=False)
print(json.dumps({k: v for k, v in out.items() if k not in ("recompute", "bands")}, indent=1, default=str, ensure_ascii=False))
for X, row in bands.items():
    print(X, {k: (v["n"], None if v["E_C0"] is None else round(v["E_C0"] * 100, 2), v["pos_C0"]) for k, v in row.items()})
