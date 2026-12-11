"""Impact of line-A reading on per-cell statistics (all 8 A cells).
Readings: proj = project (reset peak after failure + new-low bar's own high counts),
strict_fixed = my primary (peak = max high strictly after low bar, line fixed after first failure),
strict_update = peak = running max since low (excl. low bar), line raised on later failures,
reset_nolowbar = project minus the low-bar-high inclusion.
Stats: effect mean (F30 - N_F30), weekly sign-flip p (20,000, two-sided), Jul-Sep / Oct-Dec effects,
G3 = F30 - PL_F30 mean with weekly sign-flip p. Also counts events whose line is the high of the
bar that set the low (intrabar order unknown)."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, '.')
import reimpl as R
from diag_lineA2 import line_a_proj, days, ev_days, nullf, CELLS

def strict(dd, D, a, f, update):
    return R.line_a_events(dd, D, a, f, line_update=update)

READ = {
    'proj': lambda dd, D, a, f: line_a_proj(dd, D, a, f, lowbar_high=True, reset=True),
    'reset_nolowbar': lambda dd, D, a, f: line_a_proj(dd, D, a, f, lowbar_high=False, reset=True),
    'strict_fixed': lambda dd, D, a, f: strict(dd, D, a, f, False),
    'strict_update': lambda dd, D, a, f: strict(dd, D, a, f, True),
}

def signflip(x, wk, B=20000, seed=7):
    x = np.asarray(x, float); wk = np.asarray(wk)
    ok = ~np.isnan(x); x, wk = x[ok], wk[ok]
    u, inv = np.unique(wk, return_inverse=True)
    s = np.bincount(inv, weights=x)
    obs = s.sum() / len(x)
    rng = np.random.default_rng(seed)
    sg = rng.choice([-1.0, 1.0], size=(B, len(u)))
    st = (sg * s).sum(1) / len(x)
    return float((np.abs(st) >= abs(obs) - 1e-15).mean())

res = {}
for rd, fn in READ.items():
    for cell, (D, a, f) in CELLS.items():
        rows = []
        lowbar_line = 0
        for d in ev_days:
            dd = days[d]
            r = fn(dd, D, a, f)
            if r is None or r[0] + 1 >= len(dd['o']):
                continue
            b, line, fb, k0 = r
            j = b + 1
            # was the line the high of a bar that itself set the running low (k0 or a new-low bar)?
            runlow = np.minimum.accumulate(dd['l'][k0:fb + 1])
            if rd == 'proj':
                # find bar whose high == line within [k0, fb]
                cand = [i for i in range(k0, fb + 1) if dd['h'][i] == line]
                setlow = [i for i in cand if i == k0 or dd['l'][i] < runlow[i - k0 - 1]]
                if cand and len(setlow) == len(cand):
                    lowbar_line += 1
            pls = []
            for de in R.DELTAS:
                x = R.first_cross(dd, fb, line * (1 + de))
                if x is not None and x + 1 < len(dd['o']):
                    pls.append(R.fwd(dd, x + 1))
            rows.append(dict(date=d, wk=d.isocalendar()[0] * 100 + d.isocalendar()[1], F30=R.fwd(dd, j), N=nullf(d, j),
                             PL=np.mean(pls) if pls else np.nan))
        df = pd.DataFrame(rows)
        e = df.F30 - df.N
        g3 = df.F30 - df.PL
        A = df.date < pd.Timestamp('2026-10-01')
        res[f'{rd}|{cell}'] = dict(n=len(df), eff=float(e.mean()), p_sf=signflip(e, df.wk),
                                   eff_JulSep=float(e[A].mean()), eff_OctDec=float(e[~A].mean()),
                                   G3=float(g3.mean()), p_G3=signflip(g3, df.wk),
                                   lowbar_high_lines=lowbar_line if rd == 'proj' else None)
for k, v in res.items():
    print(k, json.dumps(v))
json.dump(res, open('diag_impact.json', 'w', encoding='utf-8'), indent=1)
