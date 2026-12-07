"""2025 하락장 확인(2026-12-07, bear25/protocol.md): 2026에서 고른 규칙을 그대로 2025-01~06 에 적용한다.

결과(../bear25/): rules.csv(규칙별 구간 성과·무작위 p·보유), sets.json(고정 묶음 통과 비율), grid.csv(격자 전체 타이밍 초과)
사용: py bear25.py [rules|grid|all]
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor
import json
import sys

import numpy as np
import pandas as pd

import engine as E
import gates as G
import h2_gates as H
import scan as S

OUT = E.ROOT / "bear25"
WINS = ("bear25", "below25")
RNG = np.random.default_rng(20261207)


def era():
    E.set_era("2025a")
    G.set_offset(0)          # 시간봉·원자 캐시와 scan.load 도 비운다


def hold(sym, w):
    c = pd.read_parquet(E.CACHE / "daily_yf.parquet")
    if sym not in c:
        import yfinance as yf
        x = yf.download(sym, start="2024-12-01", end="2025-06-10", auto_adjust=False, progress=False)["Close"]
        p = (x[sym] if isinstance(x, pd.DataFrame) else x).dropna()
    else:
        p = c[sym].dropna()
    p.index = pd.to_datetime(pd.Index(p.index).astype(str))
    a, b = E.WINDOWS[w]
    before = p[p.index < a]
    return float(p[p.index <= b].iloc[-1] / before.iloc[-1] - 1)


def run_rule(c, cost_mult=1.0):
    ev, R, XT = S.load(H.base_of(c))
    s = E.EXIT_NAMES.index(c["exit"])
    m = (ev.k.to_numpy() == int(c["k"])) & H.mask_of(c, ev)
    sub = ev[m].reset_index(drop=True)
    r = R[m, s].copy()
    if cost_mult != 1.0:
        hs = E.exec_arrays(E.PAIRS[c["pair"]][1])["hs"][sub.ej.to_numpy()]
        r = (1 + r) * (1 - (cost_mult - 1) * hs) ** 2 - 1
    sd = sub.sd_entry.to_numpy()
    out = {}
    for w in WINS:
        wm = E.window_mask(sd, w)
        take = E.sequential(sub.t_entry.to_numpy()[wm], XT[m, s][wm], r[wm])     # 구간 안에서 새로 순차
        rr = r[wm][take]
        out[w] = {"n": int(len(rr)), "compound": float(np.prod(1 + rr) - 1) if len(rr) else np.nan,
                  "mean": float(rr.mean()) if len(rr) else np.nan, "win": float((rr > 0).mean()) if len(rr) else np.nan,
                  "worst": float(rr.min()) if len(rr) else np.nan,
                  "months": {mm: int((E.month_of(sd[wm][take]) == mm).sum()) for mm in sorted(set(E.month_of(sd[wm][take])))}}
        out[w]["_trades"] = sub[wm][take].assign(ret=rr)
    return out


def null_p(c, w, trades, n_draw=2000):
    p, s, mo, r, e, x = H.base_of(c)
    evA, RA, XTA = S.load((p, s, mo, r, "all", x))
    si = E.EXIT_NAMES.index(c["exit"])
    ok = E.window_mask(evA.sd_entry.to_numpy(), w) & ~np.isnan(RA[:, si])
    pool = pd.DataFrame({"i": np.flatnonzero(ok), "m": E.month_of(evA.sd_entry.to_numpy()[ok])})
    groups = {mm: g.i.to_numpy() for mm, g in pool.groupby("m")}
    need = pd.Series(E.month_of(trades.sd_entry.to_numpy())).value_counts()
    vals = []
    for _ in range(n_draw):
        parts = [RNG.choice(groups[mm], size=min(cnt, len(groups[mm])), replace=False) for mm, cnt in need.items() if mm in groups]
        idx = np.sort(np.concatenate(parts)) if parts else np.array([], int)
        rr = RA[idx, si]
        take = E.sequential(evA.t_entry.to_numpy()[idx], XTA[idx, si], rr)
        vals.append(np.prod(1 + rr[take]) - 1)
    vals = np.array(vals)
    obs = float(np.prod(1 + trades.ret.to_numpy()) - 1)
    return float(np.median(vals)), float((vals >= obs).mean())


def frozen_rules():
    B = dict(red="co", mode="24h")
    rules = []
    for k in (3, 4):
        for ex in ("C0", "C1"):
            rules.append(dict(name=f"U{k}_{ex}", pair="SOXL>SOXS", size=40, entry="close", exec="free", k=k, filt="ALL", exit=ex, **B))
        rules.append(dict(name=f"U{k}_C0_kst", pair="SOXL>SOXS", size=40, entry="close", exec="kst", k=k, filt="ALL", exit="C0", **B))
    rules += [
        dict(name="J1", pair="SOXX>SOXS", size=30, entry="break", exec="kst", k=2, filt="ma.slope_flip_ema60_j6", exit="SL0TP8|C2", **B),
        dict(name="R1", pair="SOXL>SOXS", size=40, entry="close", exec="kst", k=2, filt="reg.ema20.close", exit="SL5TP5|C1", **B),
        dict(name="P1", pair="QQQ>SQQQ", size=20, entry="break", exec="kst", k=2, filt="mkt.vix_lt18 & htf.w_below_ema10", exit="SL8TP8|C2", **B),
        dict(name="W1", pair="SOXX>SOXS", size=20, entry="close", exec="free", k=2, filt="htf.d_ret5_pos & htf.w_below_ema10", exit="SL0TP3|C2", **B),
        dict(name="E60flip4_C0", pair="SOXL>SOXS", size=40, entry="close", exec="free", k=4, filt="ma.slope_flip_ema60_j6", exit="C0", **B),
        dict(name="Dead4b_C0", pair="SOXL>SOXS", size=40, entry="break", exec="free", k=4, filt="ma.dead_20_60_j20", exit="C0", **B),
        dict(name="DGreen4b_KN", pair="SOXL>SOXS", size=40, entry="break", exec="free", k=4, filt="htf.d_last_green", exit="K_NEXT", **B),
    ]
    return rules


def frozen_sets():
    h2 = json.load(open(E.ROOT / "h2" / "gates.json", encoding="utf-8"))
    wide = json.load(open(E.RESULTS / "report_tables.json", encoding="utf-8"))["wide_gates"]
    keys = ("pair", "size", "mode", "red", "entry", "exec", "k", "filt", "exit")
    sets = {"h2_top30": [{k: x[k] for k in keys} for x in h2 if str(x.get("why", "")).startswith("s1")],
            "wide_h1_top30": [{k: x[k] for k in keys} for x in wide]}
    return sets


def evaluate(c):
    q = run_rule(c)
    row = {k: c[k] for k in ("pair", "size", "mode", "entry", "exec", "k", "filt", "exit")}
    exe = E.PAIRS[c["pair"]][1]
    for w in WINS:
        o = q[w]
        row.update({f"{w}_n": o["n"], f"{w}_cum": o["compound"], f"{w}_win": o["win"], f"{w}_worst": o["worst"],
                    f"{w}_hold": hold(exe, w)})
        if o["n"]:
            med, p = null_p(c, w, o["_trades"])
        else:
            med, p = np.nan, np.nan
        row[f"{w}_null_med"], row[f"{w}_null_p"] = med, p
    for cm in (2.0, 3.0):
        row[f"bear25_cost{int(cm)}x"] = run_rule(c, cm)["bear25"]["compound"]
    row["confirm"] = bool(row["bear25_n"] and row["bear25_cum"] > 0 and (row["bear25_null_p"] <= 0.10)
                          and row["below25_n"] and row["below25_cum"] > 0)
    return row, q


def rules_main():
    era()
    rows = []
    trades = []
    for c in frozen_rules():
        row, q = evaluate(c)
        rows.append({"name": c["name"], **row})
        for w in WINS:
            trades.append(q[w]["_trades"].assign(rule=c["name"], window=w)[["rule", "window", "t_entry", "sd_entry", "ph_entry", "k", "ret"]])
        print(c["name"], {k: (round(v * 100, 1) if isinstance(v, float) and "cum" in k else v) for k, v in row.items()
                          if k.endswith(("_n", "_cum", "_null_p", "_hold")) or k == "confirm"}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "rules.csv", index=False, encoding="utf-8-sig")
    pd.concat(trades).to_csv(OUT / "rules_trades.csv", index=False, encoding="utf-8-sig")
    res = {}
    for name, lst in frozen_sets().items():
        srows = [evaluate(c)[0] for c in lst]
        df = pd.DataFrame(srows)
        df.to_csv(OUT / f"set_{name}.csv", index=False, encoding="utf-8-sig")
        res[name] = dict(n=len(df), confirm=int(df.confirm.sum()), bear25_pos=int((df.bear25_cum > 0).sum()),
                         bear25_with_trades=int((df.bear25_n > 0).sum()), below25_pos=int((df.below25_cum > 0).sum()),
                         bear25_median=float(df.bear25_cum.median()), p_le_010=int((df.bear25_null_p <= 0.10).sum()))
        print(name, res[name], flush=True)
    json.dump(res, open(OUT / "sets.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


GRID_EXITS = ("C0", "C1", "C2", "K_NEXT", "H3", "SL0TP5|C2", "SL0TP8|C2", "SL5TP5|C1", "SL3TP3|C0")


def grid_one(base):
    era()
    rows = []
    p, s, mo, r, e, x = base
    ev, R, _ = S.load(base)
    evA, RA, _ = S.load((p, s, mo, r, "all", x))
    for w in ("bear25", "below25"):
        wm, wa = E.window_mask(ev.sd_entry.to_numpy(), w), E.window_mask(evA.sd_entry.to_numpy(), w)
        for k in S.KS:
            km = wm & (ev.k.to_numpy() == k)
            for exn in GRID_EXITS:
                si = E.EXIT_NAMES.index(exn)
                a, b = R[km, si], RA[wa, si]
                a, b = a[~np.isnan(a)], b[~np.isnan(b)]
                if len(a) >= 5 and len(b) >= 20:
                    rows.append(dict(pair=p, size=s, mode=mo, red=r, entry=e, exec=x, k=k, exit=exn, window=w,
                                     n=len(a), mean=a.mean(), any_mean=b.mean(), excess=a.mean() - b.mean()))
    return rows


def grid_main(workers=6):
    bases = [b for b in S.base_list(pairs=("SOXL>SOXS", "SOXX>SOXS", "QQQ>SQQQ")) if b[4] in ("close", "break")]
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for part in ex.map(grid_one, bases) for r in part]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "grid.csv", index=False, encoding="utf-8-sig")
    print(df.groupby(["window", "k"]).agg(cells=("excess", "size"), mean_med=("mean", "median"),
                                          excess_med=("excess", "median"), excess_pos=("excess", lambda v: (v > 0).mean())).round(4))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("rules", "all"):
        rules_main()
    if what in ("grid", "all"):
        grid_main()
