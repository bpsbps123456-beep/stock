"""Diagnose line A mismatches: test the hypothesis that the project resets `peak`
after every failure so the line becomes the LATEST failed peak (may move down).
Written after reimpl.json numbers were final; still does not read project code."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, '.')
import reimpl as R

def line_a_reset(dd, D, a, f, include_failbar_high=False):
    k0 = R.crash_bar(dd, D)
    if k0 is None:
        return None
    h, l, c = dd['h'], dd['l'], dd['c']
    L = l[k0]; peak = None; line = None; fb = None
    for i in range(k0 + 1, len(c)):
        if l[i] < L:
            L = l[i]; peak = None; line = None; fb = None
            continue
        if line is not None and c[i] > line:
            return i, line, fb, k0
        peak = h[i] if peak is None else max(peak, h[i])
        if peak >= L * (1 + a) and c[i] <= peak * (1 - f):
            line = peak; fb = i
            peak = h[i] if include_failbar_high else None
    return None

days = R.load_days()
keys = sorted(days)
ev_days = [d for d in keys if R.START <= d <= R.END and not days[d]['half']]
E = pd.read_csv('../results/events.csv')
out = {}
for cell, (D, a, f) in {'A_D5_a2_f1': (.05, .02, .01), 'A_D5_a3_f2': (.05, .03, .02), 'A_D7_a2_f1': (.07, .02, .01),
                        'A_D5_a3_f1': (.05, .03, .01), 'A_D5_a2_f2': (.05, .02, .02), 'A_D7_a3_f2': (.07, .03, .02)}.items():
    for inc in (False, True):
        rows = {}
        for d in ev_days:
            dd = days[d]
            r = line_a_reset(dd, D, a, f, inc)
            if r is None or r[0] + 1 >= len(dd['o']):
                continue
            rows[str(d.date())] = dict(j=r[0] + 1, line=float(r[1]), fb=r[2])
        T = E[E.cell == cell].set_index('date')
        both = sorted(set(rows) & set(T.index))
        same = [x for x in both if rows[x]['j'] == T.loc[x, 'j'] and abs(rows[x]['line'] - T.loc[x, 'line']) < 1e-9]
        out[f'{cell}|incl_failbar_high={inc}'] = dict(n_mine=len(rows), n_theirs=len(T), only_mine=sorted(set(rows) - set(T.index)),
                                                    only_theirs=sorted(set(T.index) - set(rows)), same_entry_and_line=len(same),
                                                    diff=[(x, rows[x]['j'], int(T.loc[x, 'j']), rows[x]['line'], float(T.loc[x, 'line'])) for x in both if x not in same][:8])
print(json.dumps(out, indent=1, default=str))
json.dump(out, open('diag_lineA.json', 'w', encoding='utf-8'), indent=1, default=str)
