"""Self-check of indep_subset.py: recompute the 8 signals with pandas resample-style code and compare."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
F = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(F, "code"))
from universe import universe  # noqa: E402

CACHE = os.path.join(F, "cache", "sip5m")
OUT = os.path.join(F, "results", "indep")
BPD = {"15m": 26, "40m": 10, "60m": 7, "1d": 1}


def main():
    tick = sorted(universe())
    spy = pd.read_parquet(os.path.join(CACHE, "SPY.parquet"))
    sp = spy.between_time("09:30", "15:55")
    sessions = sorted(set(sp.index.date))
    # slot grid
    grid = []
    for d in sessions:
        end = pd.Timestamp(d.isoformat() + (" 12:55" if d.isoformat() == "2026-11-27" else " 15:55"), tz="America/New_York")
        grid.append(pd.date_range(pd.Timestamp(d.isoformat() + " 09:30", tz="America/New_York"), end, freq="5min"))
    grid = grid[0].append(grid[1:])
    close = {}
    for t in tick:
        df = pd.read_parquet(os.path.join(CACHE, f"{t}.parquet"))
        s = df["Close"].reindex(grid)
        has = s.notna().groupby(s.index.date).transform("any")
        s = s.ffill().where(has)
        close[t] = s
    C5 = pd.DataFrame(close)
    sess_of = pd.Series(C5.index.date, index=C5.index)

    def grouped(L):
        if L is None:
            key = [str(d) for d in sess_of]
        else:
            mins = (C5.index.hour * 60 + C5.index.minute - 570) // L
            key = [f"{d}_{m:03d}" for d, m in zip(sess_of, mins)]
        g = C5.groupby(key, sort=True).last()
        g.index = pd.Index(g.index)
        sess = pd.Series([pd.Timestamp(k[:10]) for k in g.index], index=g.index)
        return g, sess

    sig = pd.read_parquet(os.path.join(OUT, "subset_signals.parquet"))
    res = {}
    for bar, L in [("15m", 15), ("40m", 40), ("60m", 60), ("1d", None)]:
        g, sess = grouped(L)
        r = g / g.shift(1) - 1
        B = r.mean(axis=1, skipna=True)
        x = np.log1p(r).sub(np.log1p(B), axis=0)
        sd = sorted(sess.unique())
        pos = {d: i for i, d in enumerate(sd)}
        sidx = sess.map(pos).to_numpy()
        res[bar] = (g, r, B, x, sidx, sd)

    def window(bar, i, w):
        g, r, B, x, sidx, sd = res[bar]
        m = (sidx >= i - w + 1) & (sidx <= i)
        first = np.argmax(m)
        return g.iloc[first - 1:first + m.sum()], r[m], B[m], x[m]

    out = []
    for i in range(len(sessions)):
        dd = pd.Timestamp(sessions[i])
        row = {}
        for nm in sig.columns:
            code, bar, W = nm.split("|")
            w = int(W[1:])
            barx = "1d" if bar == "na" else bar
            if i - w < 0:
                continue
            P, r, B, x = window(barx, i, w)
            ok = P.notna().all() & r.notna().all()
            if code == "S0":
                v = x.sum()
            elif code == "S3":
                up = B > 0
                v = r[up].sum() / B[up].sum()
                v = v.where(ok)
                v[:] = np.where(up.sum() >= 3, v, np.nan)
            elif code == "S6":
                v = np.log(P.iloc[-1] / P.min())
            elif code == "S7":
                vals = {}
                for t in tick:
                    p = P[t].to_numpy()
                    if np.isnan(p).any():
                        vals[t] = np.nan
                        continue
                    lp = int(np.argmin(p))
                    lo, hi = p[lp], p[:lp + 1].max()
                    vals[t] = 1.5 if hi - lo < 0.005 * lo else min(max((p[-1] - lo) / (hi - lo), 0), 1.5)
                v = pd.Series(vals)
            elif code == "S2":
                if i - 2 * w < 0:
                    continue
                P0, r0, B0, x0 = window(barx, i - w, w)
                ok = ok & P0.notna().all() & r0.notna().all()

                def slope(xx):
                    Lc = xx.cumsum()
                    k = np.arange(1, len(xx) + 1, dtype=float)
                    kc = k - k.mean()
                    return (Lc.sub(Lc.mean())).mul(kc, axis=0).sum() / (kc ** 2).sum() * BPD[barx]
                v = slope(x) - slope(x0)
            v = pd.Series(v).where(ok)
            for t in tick:
                row.setdefault(t, {})[nm] = v.get(t, np.nan)
        for t in tick:
            out.append({"decision_date": dd, "ticker": t, **row.get(t, {})})
    chk = pd.DataFrame(out).set_index(["decision_date", "ticker"]).reindex(sig.index)[sig.columns]
    for c in sig.columns:
        a, b = sig[c], chk[c]
        nan_mismatch = int((a.isna() != b.isna()).sum())
        diff = float((a - b).abs().max())
        print(f"{c:12s} nonNaN={int(a.notna().sum()):5d} nan_mismatch={nan_mismatch} maxabsdiff={diff:.3e}")


if __name__ == "__main__":
    main()
