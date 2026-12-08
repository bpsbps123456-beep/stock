"""(g) How much the SNDK split stitch moves A3's U_T grid statistics (subset: no stop, no maxhold = 3,200 of the
12,800 U_T configs; stop/maxhold configs are NOT corrected because my engine does not implement them).
For each config: SNDK trades with raw minutes vs split-fixed minutes (my engine), then A3's per-window n/mean are
corrected by swapping SNDK's contribution. Window = entry-FILL ET date (A3 grid convention; checked against A3 n per window)."""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vlib as V  # noqa: E402

C = V.C
WINS = ("SEL", "CONF", "Q", "Y26", "OCTNOV")
T0 = time.time()


def per_window(rows):
    if not rows:
        return {w: (0, 0.0) for w in WINS}
    df = V.trades_frame(rows)
    d = V.ns_to_et(df["entry_fill"].to_numpy()).dt.strftime("%Y-%m-%d").to_numpy()
    out = {}
    for w in WINS:
        a, b = C.WINDOWS[w]
        k = (d >= a) & (d <= b)
        out[w] = (int(k.sum()), float(df["net"][k].sum()))
    return out


def main():
    g = pd.read_parquet(os.path.join(C.RESULTS, "ema40", "grid.parquet"))
    g = g[(g["universe"] == "U_T") & (g["stop"] == 0) & (g["maxhold"] == 0)]
    cfgs = g[["config_id", "sess", "L", "F", "S", "cond", "d", "exe"]].drop_duplicates("config_id")
    print("configs", len(cfgs), flush=True)
    Ms = {fx: V.load_minutes("SNDK", fx) for fx in (False, True)}
    Bs = {(fx, s): V.build_bars(Ms[fx], s) for fx in (False, True) for s in ("reg", "ext")}
    caches = {(fx, s): {} for fx in (False, True) for s in ("reg", "ext")}
    delta = {}
    check = {}
    for i, r in enumerate(cfgs.itertuples()):
        res = {}
        for fx in (False, True):
            rows = V.run_rule("SNDK", Ms[fx], Bs[(fx, r.sess)], L=int(r.L), F=int(r.F), S=int(r.S), d=float(r.d),
                              exe=r.exe, sess=r.sess, cond=r.cond, member=V.time_member, cache=caches[(fx, r.sess)])
            res[fx] = per_window(rows)
            if not fx:
                check[r.config_id] = rows
        delta[r.config_id] = res
        if i % 400 == 0:
            print(f"[{time.time() - T0:6.1f}s] {i}", flush=True)
    # cross-check unfixed SNDK trades vs A3 shortlist for the shortlist configs in this subset
    t = pd.read_parquet(os.path.join(C.RESULTS, "ema40", "trades_shortlist.parquet"))
    t = t[t["symbol"] == "SNDK"]
    xc = {}
    for cid, rows in check.items():
        ref = t[t["config_id"] == cid]
        if not len(ref):
            continue
        mine = V.trades_frame(rows)
        k1 = set(mine["entry_fill"].astype(np.int64))
        k2 = set(pd.DatetimeIndex(ref["entry_fill"]).tz_convert("UTC").as_unit("ns").asi8)
        xc[cid] = {"mine": len(k1), "a3": len(k2), "same_entries": k1 == k2,
                   "max_abs_net_diff": float(np.abs(np.sort(mine["net"].to_numpy()) - np.sort(ref["net"].to_numpy())).max())
                   if len(k1) == len(k2) else None}
    # corrected stats
    piv = g.pivot_table(index="config_id", columns="window", values=["n", "mean"], aggfunc="first")
    out_rows = []
    for cid in piv.index:
        row = {"config_id": cid}
        for w in WINS:
            n, m = piv.loc[cid, ("n", w)], piv.loc[cid, ("mean", w)]
            n = 0 if pd.isna(n) else int(n)
            s = 0.0 if (pd.isna(m) or n == 0) else float(m) * n
            (n0, s0), (n1, s1) = delta[cid][False][w], delta[cid][True][w]
            nn = n - n0 + n1
            row[f"n_{w}"], row[f"mean_{w}"] = n, (s / n if n else np.nan)
            row[f"n_{w}_fix"], row[f"mean_{w}_fix"] = nn, ((s - s0 + s1) / nn if nn else np.nan)
        out_rows.append(row)
    df = pd.DataFrame(out_rows)
    df.to_parquet(os.path.join(V.OUT, "grid_sndkfix_nostop.parquet"))
    elig = df[df["n_SEL"] >= 60]
    summ = {"subset_configs": int(len(df)), "eligible_n_SEL_ge_60": int(len(elig)),
            "share_CONF_pos_raw": round(float((elig["mean_CONF"] > 0).mean()), 4),
            "share_CONF_pos_fixed": round(float((elig["mean_CONF_fix"] > 0).mean()), 4),
            "share_Q_pos_raw": round(float((elig["mean_Q"] > 0).mean()), 4),
            "share_Q_pos_fixed": round(float((elig["mean_Q_fix"] > 0).mean()), 4),
            "share_SEL_pos": round(float((elig["mean_SEL"] > 0).mean()), 4),
            "median_CONF_raw_pct": round(float(elig["mean_CONF"].median() * 100), 3),
            "median_CONF_fixed_pct": round(float(elig["mean_CONF_fix"].median() * 100), 3),
            "median_Q_raw_pct": round(float(elig["mean_Q"].median() * 100), 3),
            "median_Q_fixed_pct": round(float(elig["mean_Q_fix"].median() * 100), 3),
            "configs_with_sndk_change": int(sum(delta[c][False] != delta[c][True] for c in delta)),
            "shortlist_crosscheck": xc}
    # SEL top-20 by mean (simple ranking; A3 ranked by t with fingerprint dedup, not reproduced here)
    sg = g[g["window"] == "SEL"].set_index("config_id")["t"]
    elig = elig.assign(t_SEL=elig["config_id"].map(sg)).sort_values("t_SEL", ascending=False)
    top = elig.head(20)
    summ["top20_by_SEL_t_nostop"] = {"CONF_pos_raw": int((top["mean_CONF"] > 0).sum()),
                                     "CONF_pos_fixed": int((top["mean_CONF_fix"] > 0).sum()),
                                     "Q_pos_raw": int((top["mean_Q"] > 0).sum()),
                                     "Q_pos_fixed": int((top["mean_Q_fix"] > 0).sum()),
                                     "mean_CONF_raw_pct": round(float(top["mean_CONF"].mean() * 100), 3),
                                     "mean_CONF_fixed_pct": round(float(top["mean_CONF_fix"].mean() * 100), 3),
                                     "mean_Q_raw_pct": round(float(top["mean_Q"].mean() * 100), 3),
                                     "mean_Q_fixed_pct": round(float(top["mean_Q_fix"].mean() * 100), 3)}
    rho = elig[["t_SEL", "mean_CONF_fix"]].corr(method="spearman").iloc[0, 1]
    summ["spearman_SELt_vs_CONF_fixed"] = round(float(rho), 3)
    summ["spearman_SELt_vs_CONF_raw"] = round(float(elig[["t_SEL", "mean_CONF"]].corr(method="spearman").iloc[0, 1]), 3)
    ur = df[df["config_id"].isin([f"{s}_L60_F10S25_B_d0.005_sNone_mhNone_{x}" for s in ("reg", "ext") for x in ("X0", "X1")])]
    summ["user_rule"] = ur.set_index("config_id")[[c for c in ur.columns if c.startswith("mean_")]].mul(100).round(3).to_dict("index")
    with open(os.path.join(V.OUT, "task_g.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: v for k, v in summ.items() if k != "shortlist_crosscheck"}, indent=1, default=str))
    print("crosscheck", {k: (v["same_entries"], v["max_abs_net_diff"]) for k, v in xc.items()})


if __name__ == "__main__":
    main()
