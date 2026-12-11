"""Diagnose line A, step 2: reset-after-failure + new-low bar's own high counted in peak.
Then recompute F30 / N_F30 / fake lines under that reading and compare with events.csv.
Still written without reading project code."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, '.')
import reimpl as R

def line_a_proj(dd, D, a, f, lowbar_high=True, reset=True):
    k0 = R.crash_bar(dd, D)
    if k0 is None:
        return None
    h, l, c = dd['h'], dd['l'], dd['c']
    L = l[k0]; peak = h[k0] if lowbar_high else None; line = None; fb = None
    # k0 bar itself may fail (same-bar high/close)
    i = k0
    if lowbar_high and peak >= L * (1 + a) and c[i] <= peak * (1 - f):
        line = peak; fb = i; peak = None if reset else peak
    for i in range(k0 + 1, len(c)):
        if l[i] < L:
            L = l[i]; line = None; fb = None
            peak = h[i] if lowbar_high else None
            if lowbar_high and peak >= L * (1 + a) and c[i] <= peak * (1 - f):
                line = peak; fb = i; peak = None if reset else peak
            continue
        if line is not None and c[i] > line:
            return i, line, fb, k0
        if line is not None and not reset:
            continue
        peak = h[i] if peak is None else max(peak, h[i])
        if peak >= L * (1 + a) and c[i] <= peak * (1 - f):
            line = peak; fb = i; peak = None if reset else peak
    return None

days = R.load_days()
keys = sorted(days)
ev_days = [d for d in keys if R.START <= d <= R.END and not days[d]['half']]
E = pd.read_csv('../results/events.csv')

def pool(d):
    same = [x for x in ev_days if x.month == d.month and x != d]
    if len(same) < 10:
        pm = d.replace(day=1) - pd.Timedelta(days=1)
        same += [x for x in keys if x.month == pm.month and x.year == pm.year and not days[x]['half']]
    return same

def nullf(d, j):
    return float(np.mean([R.fwd(days[x], j) for x in pool(d)]))

CELLS = {'A_D5_a2_f1': (.05, .02, .01), 'A_D5_a3_f2': (.05, .03, .02), 'A_D7_a2_f1': (.07, .02, .01),
         'A_D5_a3_f1': (.05, .03, .01), 'A_D5_a2_f2': (.05, .02, .02), 'A_D7_a3_f2': (.07, .03, .02),
         'A_D7_a3_f1': (.07, .03, .01), 'A_D7_a2_f2': (.07, .02, .02)}
out = {}
for cell, (D, a, f) in CELLS.items():
    rows = {}
    for d in ev_days:
        dd = days[d]
        r = line_a_proj(dd, D, a, f)
        if r is None or r[0] + 1 >= len(dd['o']):
            continue
        b, line, fb, k0 = r
        j = b + 1
        pls = {}
        for dk, de in zip(R.DKEYS, R.DELTAS):
            x = R.first_cross(dd, fb, line * (1 + de))
            pls[dk] = np.nan if (x is None or x + 1 >= len(dd['o'])) else R.fwd(dd, x + 1)
        pv = [v for v in pls.values() if not np.isnan(v)]
        rows[str(d.date())] = dict(j=j, line=float(line), fb=fb, F30=R.fwd(dd, j), N_F30=nullf(d, j),
                                   PL_F30=float(np.mean(pv)) if pv else np.nan, **pls)
    M = pd.DataFrame(rows).T
    T = E[E.cell == cell].set_index('date')
    both = sorted(set(M.index) & set(T.index))
    m, t = M.loc[both], T.loc[both]
    same = (m.j.astype(int).values == t.j.values) & (np.abs(m.line.astype(float).values - t.line.values) < 1e-9)
    rec = dict(n_mine=len(M), n_theirs=len(T), only_mine=sorted(set(M.index) - set(T.index)),
               only_theirs=sorted(set(T.index) - set(M.index)), same_entry_and_line=int(same.sum()),
               diffs=[(x, int(m.loc[x, 'j']), int(t.loc[x, 'j']), float(m.loc[x, 'line']), float(t.loc[x, 'line'])) for x, s in zip(both, same) if not s],
               F30_maxabs=float(np.nanmax(np.abs(m.F30.astype(float).values - t.F30.values)[same])),
               N_F30_maxabs=float(np.nanmax(np.abs(m.N_F30.astype(float).values - t.N_F30.values)[same])),
               mean_eff_mine=float((M.F30.astype(float) - M.N_F30.astype(float)).mean()),
               mean_eff_theirs=float((T.F30 - T.N_F30).mean()))
    pd_ = {}
    for dk in R.DKEYS + ['PL_F30']:
        av = m[dk].astype(float).values[same]; bv = t[dk].values[same]
        nm = np.isnan(av) != np.isnan(bv)
        dif = np.abs(av - bv)
        bad = [both[k] for k in np.nonzero(same)[0][(dif > 1e-6) | nm]]
        pd_[dk] = dict(nan_mismatch=int(nm.sum()), n_gt_1e6=int(np.nansum(dif > 1e-6)), maxabs=float(np.nanmax(dif)), bad_dates=bad[:10])
    rec['fake'] = pd_
    rec['G3_mine'] = float((M.F30.astype(float) - M.PL_F30.astype(float)).mean())
    rec['G3_theirs'] = float((T.F30 - T.PL_F30).mean())
    out[cell] = rec
print(json.dumps(out, indent=1, default=str))
json.dump(out, open('diag_lineA2.json', 'w', encoding='utf-8'), indent=1, default=str)
