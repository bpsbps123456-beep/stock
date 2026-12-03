"""User follow-up (2026-12-04): "1-2일 숏도 백테스팅해봐요".

Same events, premarket entry, filters and gates as PREREG_v2.md, run for holds 1, 2 and 3 side by side:
unfiltered verdict, the pre-registered H1 top-1 -> H2 check, the restricted pick (n_H1>=8 and n_H2>=4,
disclosed deviation), rolling quarters, and a placebo of random event sets for both picking rules.
Reads results/v2_events.csv written by v2.py. Run: py code/v2_holds.py
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

import v2

HOLDS = (1, 2, 3)


def masks(df: pd.DataFrame, fl) -> np.ndarray:
    """(events x filters) boolean matrix, filters fl[1:] (fast path for the placebo)."""
    X = {b: df[b].to_numpy(bool) for b in v2.BASE}
    cols = []
    for f in fl[1:]:
        m = np.ones(len(df), bool)
        for b, v in f:
            m &= (X[b] == v)
        cols.append(m)
    return np.column_stack(cols)


def pick(df: pd.DataFrame, fl, h: int, restricted: bool):
    """Best H1 mean excess among filters with n_H1 >= MIN_H1 (and n_H2 >= MIN_H2 if restricted);
    ties go to the earlier filter in fl, as in v2.select."""
    e = df[f"excess_h{h}"].to_numpy(float)
    M = masks(df, fl)
    is1 = (df["half"] == "H1").to_numpy()
    M1, M2 = M & is1[:, None], M & ~is1[:, None]
    n1, n2 = M1.sum(0), M2.sum(0)
    e0 = np.nan_to_num(e)
    s1 = (M1 * e0[:, None]).sum(0) / np.maximum(n1, 1)
    s2 = (M2 * e0[:, None]).sum(0) / np.maximum(n2, 1)
    ok = (n1 >= v2.MIN_H1) & ((n2 >= v2.MIN_H2) if restricted else True)
    if not ok.any():
        return None
    j = int(np.argmax(np.where(ok, s1, -np.inf)))
    return {"f": fl[1:][j], "H1_n": int(n1[j]), "H1_excess": float(s1[j]), "H2_n": int(n2[j]),
            "H2_excess": float(s2[j]) if n2[j] else math.nan}


def pools_for(main: pd.DataFrame, h: int) -> dict:
    pools = {}
    for p, hf in set(zip(main["proxy"], main["half"])):
        t = v2.baseline_table(p)
        pool = t[(t["half"] == hf) & t[f"short_h{h}"].notna()].copy()
        pool[f"excess_h{h}"] = pool[f"short_h{h}"] - v2.base_mean(p, hf, h)
        pools[(p, hf)] = pool[v2.BASE + ["half", f"excess_h{h}"]].reset_index(drop=True)
    return pools


def run(df: pd.DataFrame, h: int) -> dict:
    main = df[(df["direction"] == "negative") & df["kept"] & df[f"short_h{h}"].notna()].copy()
    rec = main[pd.to_datetime(main["entry_day"]) >= v2.RECENT]
    st = lambda x: v2.summarize_rows(x, h)
    out = {"unfiltered": {"all": st(main), "all_c30": v2.summarize_rows(main, h, 0.003), "H1": st(main[main["half"] == "H1"]),
                          "H2": st(main[main["half"] == "H2"]), "recent": st(rec), "perm_p": v2.perm_p(main, h, 31 + h)}}
    u = out["unfiltered"]
    u["pass"] = {"1": u["all"]["mean_net"] > 0, "2": u["H1"]["excess"] > 0 and u["H2"]["excess"] > 0,
                 "3": u["recent"]["excess"] > 0, "4": u["perm_p"] < 0.10}
    fl = v2.filters()
    pools = pools_for(main, h)
    keys = list(zip(main["proxy"], main["half"]))
    for rule, restricted in (("prereg_top1", False), ("restricted_top1", True)):
        b = pick(main, fl, h, restricted)
        r = {k: v for k, v in b.items() if k != "f"} | {"filter": v2.fname(b["f"])}
        h2 = main[(main["half"] == "H2") & v2.mask(main, b["f"])]
        r["H2_perm_p"] = v2.perm_p(h2, h, 41 + h) if len(h2) else math.nan
        rng = np.random.default_rng(100 + h + (7 if restricted else 0))
        vals = []
        for _ in range(v2.N_PLACEBO):
            rows = pd.DataFrame([pools[k].iloc[int(rng.integers(0, len(pools[k])))] for k in keys]).reset_index(drop=True)
            pb = pick(rows, fl, h, restricted)
            if pb and np.isfinite(pb["H2_excess"]):
                vals.append(pb["H2_excess"])
        a = np.array(vals)
        r["placebo_p90"] = float(np.percentile(a, 90))
        r["placebo_rank_pct"] = float(np.mean(a < r["H2_excess"])) if np.isfinite(r["H2_excess"]) else math.nan
        r["pass"] = bool(r["H2_n"] >= v2.MIN_H2 and r["H2_excess"] > 0 and r["H2_perm_p"] < 0.10 and r["H2_excess"] > r["placebo_p90"])
        out[rule] = r
    out["rolling"] = v2.rolling(main, fl, h)
    cands = {}
    for name, ff in {"below50 & not spy_below50": (("below50", True), ("spy_below50", False)),
                     "below50 & not vix20": (("below50", True), ("vix20", False))}.items():
        sub = main[v2.mask(main, ff)]
        cands[name] = {"all": st(sub), "H1": st(sub[sub["half"] == "H1"]), "H2": st(sub[sub["half"] == "H2"]),
                       "recent": st(sub[pd.to_datetime(sub["entry_day"]) >= v2.RECENT])}
    out["candidates"] = cands
    return out


def main() -> None:
    df = pd.read_csv(v2.RES / "v2_events.csv")
    for b in v2.BASE:
        df[b] = df[b].astype(bool)
    res = {h: run(df, h) for h in HOLDS}
    (v2.RES / "v2_holds.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    f = lambda v: f"{v*100:+.2f}%" if isinstance(v, float) and np.isfinite(v) else str(v)
    for h, r in res.items():
        u = r["unfiltered"]
        print(f"\n=== {h}일 숏 ===")
        print(" 무필터", u["all"]["n"], f(u["all"]["mean_net"]), "중앙", f(u["all"]["median_net"]), "승률", round(u["all"]["win"], 2),
              "| 비용0.3%", f(u["all_c30"]["mean_net"]), "| 초과 H1", f(u["H1"]["excess"]), "H2", f(u["H2"]["excess"]),
              "최근", u["recent"]["n"], f(u["recent"]["excess"]), "| p", u["perm_p"], u["pass"])
        for rule in ("prereg_top1", "restricted_top1"):
            x = r[rule]
            print(f" {rule}: {x['filter']} H1 {x['H1_n']} {f(x['H1_excess'])} -> H2 {x['H2_n']} {f(x['H2_excess'])} p {x['H2_perm_p']:.3f} "
                  f"placebo p90 {f(x['placebo_p90'])} rank {x['placebo_rank_pct']:.2f} pass {x['pass']}")
        print(" rolling", r["rolling"]["chained_n"], f(r["rolling"]["chained_excess"]), [s["filter"] for s in r["rolling"]["steps"]])
        for n, c in r["candidates"].items():
            print(" ", n, {k: (c[k]["n"], f(c[k].get("mean_net", math.nan))) for k in ("all", "H1", "H2", "recent") if c[k]["n"]})


if __name__ == "__main__":
    main()
