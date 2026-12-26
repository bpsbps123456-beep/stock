"""Read existing early exits only. No API, writes, or trading instructions."""
import json
from pathlib import Path
from math import prod
import sys

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parents[4]))
from desk.accel_early import START, half_trade

ROOT = D.parents[4]/'data/derived/desk'
LEDGER = ROOT/'experiments/accel_early/ledger.jsonl'

def calc(row,order):
    trade = half_trade(row, order)
    return trade['base'], trade['equal'], trade['ret']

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
