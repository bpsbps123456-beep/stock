"""Sensitivity after v2 (disclosed deviation from PREREG_v2): the H1 top-1 had no H2 events, so pick only
among filters with n_H1 >= 8 AND n_H2 >= 4 (counts, not outcomes), and run the placebo with the same rule.
Run after v2.py: py code/v2_sensitivity.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import v2

RES = v2.RES


def select_both(df, fl, h=v2.MAIN_H):
    col = f"excess_h{h}"
    h1, h2 = df[df["half"] == "H1"], df[df["half"] == "H2"]
    best = None
    for f in fl[1:]:
        m1, m2 = v2.mask(h1, f), v2.mask(h2, f)
        if m1.sum() >= v2.MIN_H1 and m2.sum() >= v2.MIN_H2:
            s1 = float(h1.loc[m1, col].mean())
            if best is None or s1 > best[0]:
                best = (s1, f, float(h2.loc[m2, col].mean()), int(m1.sum()), int(m2.sum()))
    return best


def main():
    df = pd.read_csv(RES / "v2_events.csv")
    for b in v2.BASE:
        df[b] = df[b].astype(bool)
    main_ = df[(df["direction"] == "negative") & df["kept"] & df[f"short_h{v2.MAIN_H}"].notna()].copy()
    fl = v2.filters()
    best = select_both(main_, fl)
    f = best[1]
    h2 = main_[(main_["half"] == "H2") & v2.mask(main_, f)]
    out = {"filter": v2.fname(f), "H1_n": best[3], "H1_excess": best[0], "H2_n": best[4], "H2_excess": best[2],
           "H2_perm_p": v2.perm_p(h2, v2.MAIN_H, 17)}
    rng = np.random.default_rng(9)
    pools = {}
    for p, hf in set(zip(main_["proxy"], main_["half"])):
        t = v2.baseline_table(p)
        pool = t[(t["half"] == hf) & t[f"short_h{v2.MAIN_H}"].notna()].copy()
        pool[f"excess_h{v2.MAIN_H}"] = pool[f"short_h{v2.MAIN_H}"] - v2.base_mean(p, hf, v2.MAIN_H)
        pools[(p, hf)] = pool[v2.BASE + ["half", f"excess_h{v2.MAIN_H}"]].reset_index(drop=True)
    keys = list(zip(main_["proxy"], main_["half"]))
    vals = []
    for _ in range(v2.N_PLACEBO):
        rows = pd.DataFrame([pools[k].iloc[int(rng.integers(0, len(pools[k])))] for k in keys]).reset_index(drop=True)
        b = select_both(rows, fl)
        if b:
            vals.append(b[2])
    a = np.array(vals)
    out["placebo"] = {"n_sets": len(a), "p50": float(np.median(a)), "p90": float(np.percentile(a, 90)),
                      "real_rank_pct": float(np.mean(a < best[2]))}
    # the two recurring candidates, whole year / halves / recent / holds
    cands = {}
    for name, ff in {"below50 & not spy_below50": (("below50", True), ("spy_below50", False)),
                     "below50 & not vix20": (("below50", True), ("vix20", False)),
                     "below50": (("below50", True),)}.items():
        sub = main_[v2.mask(main_, ff)]
        rec = sub[pd.to_datetime(sub["entry_day"]) >= v2.RECENT]
        cands[name] = {"all": v2.summarize_rows(sub), "H1": v2.summarize_rows(sub[sub["half"] == "H1"]),
                       "H2": v2.summarize_rows(sub[sub["half"] == "H2"]), "recent": v2.summarize_rows(rec),
                       "holds": {h: v2.summarize_rows(sub, h) for h in v2.HOLDS},
                       "events": sub[["id", "entry_day", "theme", f"short_h{v2.MAIN_H}"]].values.tolist()}
    out["candidates"] = cands
    (RES / "v2_sensitivity.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "candidates"}, ensure_ascii=False, indent=1, default=float))
    f_ = lambda v: f"{v*100:+.2f}%"
    for n, c in cands.items():
        print(n, {k: (c[k]["n"], f_(c[k].get("mean_net", float("nan"))), f_(c[k].get("excess", float("nan")))) for k in ("all", "H1", "H2", "recent") if c[k]["n"]})
        print("   holds", {h: f_(c["holds"][h]["mean_net"]) for h in v2.HOLDS})
        print("   ", [(e[0], e[1][5:], e[2], f_(e[3] - 0.001)) for e in c["events"]])


if __name__ == "__main__":
    main()
