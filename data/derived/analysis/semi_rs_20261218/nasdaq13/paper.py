"""Read existing early exits only. No API, writes, or trading instructions."""
import json
from pathlib import Path
from math import prod
from statistics import mean

D = Path(__file__).resolve().parent
ROOT = D.parents[4]/'data/derived/desk'
LEDGER = ROOT/'experiments/accel_early/ledger.jsonl'
START = '2026-12-28'

def calc(row,order):
    pos = {x['ticker']:x for x in row['picks']}
    if len(pos)!=3 or set(pos)!=set(order) or len(order)!=3:
        raise ValueError('incomplete or different picks')
    def result(x):
        r = x['ret_official']
        if r is None or x['early_share'] is None:
            raise ValueError('missing return or surge fraction')
        if x['ret_early'] is None:
            return r
        return r+x['early_share']*(x['ret_early']-r)
    returns = [result(pos[t]) for t in order]
    base = mean(pos[t]['ret_official'] for t in order)
    early = mean(returns)
    if abs(early-row['ret'])>1e-6 or abs(base-row['base'])>1e-6:
        raise ValueError('ledger disagreement')
    return base,early,.75*early+.25*returns[0]

def check(path=LEDGER):
    seen = set()
    live = []
    for line in path.read_text(encoding='utf8').splitlines():
        row = json.loads(line)
        day = row['decision_date']
        if day in seen:
            raise ValueError(day)
        seen.add(day)
        rec = json.loads((ROOT/f'semi_accel/n100/picks/{day}.json').read_text(encoding='utf8'))
        order = [p['ticker'] for p in rec['ranking'][:3]]
        if rec['entry_date']!=row['entry_date'] or rec['exit_date']!=row['exit_date']:
            raise ValueError('date mismatch')
        vals = calc(row,order)
        if row['entry_date']>=START and row['reconstructed'] is False:
            live.append(vals)
    print('checked',len(seen),'forward only',len(live))
    if live:
        print('official / early / half (%)',*[round((prod(1+r for r in rs)-1)*100,3) for rs in zip(*live)])
        gaps = sorted(z-y for x,y,z in live)
        if len(live)>=40:
            print('half vs early, sum without three best (pp)',round(sum(gaps[:-3])*100,3))
if __name__=='__main__':
    check()
