"""Rebuild the compact research input from 10th generation caches."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parents[4]))
from gbrc import manifest

cache = D.parent / "cache"
panel = cache / "combo/panel.parquet"
bars = cache / "exit/bars1m_open.parquet"
methods = D.parent / "adapt/results/methods.csv"
raw = D / "source_manifest.json"
if raw.exists():
    manifest.verify(raw)
else:
    manifest.write(raw, [panel, bars, methods], provider="combo/code/features.py, Alpaca SIP, adapt")
q = pd.read_parquet(panel)
q = q[(q.e >= '2026-07-01') & (q.e <= '2026-12-23') & (q["rank"] <= 10)].sort_values(["e","rank"]).copy()
assert q.groupby('e').size().eq(10).all() and (q.t < q.e).all()
assert not q.duplicated(['e','ticker']).any()
dates = list(q.e.unique())
q["exit"] = q.e.map(dict(zip(dates, dates[1:]+["2026-12-24"])))
b = pd.read_parquet(bars, columns=['symbol','t','o','c','v'])
b = b[b.v > 0].copy()
t = b.t.dt.tz_convert("America/New_York")
b['e'] = t.dt.year*10000+t.dt.month*100+t.dt.day
b["m"] = t.dt.hour*60+t.dt.minute-570
def wide(col):
    return b.pivot(index=['e','symbol'], columns='m', values=col).reindex(columns=range(35))
def ix(col):
    return pd.MultiIndex.from_arrays([q[col].str.replace('-','').astype(int),q.ticker])
o = wide('o')
op = o.bfill(axis=1)[0]
c = wide('c').reindex(ix('e')).ffill(axis=1)
q["open"] = op.reindex(ix('e')).values
q["next"] = op.reindex(ix('exit')).values
print('late open',q.loc[o.reindex(ix('e'))[0].isna().values,['e','ticker','rank']])
for m in (5,15,23,25,30):
    q[f'c{m}'] = c[m-1].values
for m in (5,15,23):
    for lag in (1,2):
        q[f'o{m+lag}'] = o.reindex(ix('e'))[m+lag].values
assert np.allclose(q['next']/q.open-1,q.r_next)
assert np.allclose(q.c5/q.open-1,q.r_0935)
assert np.allclose(q.c30/q.open-1,q.r_1000)
base = q[q['rank']<=3].groupby('e').r_next.mean()
ref = pd.read_csv(methods,index_col=0)
assert ref.index[-1]=='2026-12-22' and np.allclose(base.iloc[:-1],ref.loc[base.index[:-1],'E1|NEXT'],atol=1e-7)
ledger = D.parents[2]/'desk/semi_accel/n100/paper_ledger.jsonl'
if ledger.exists():
    rows = [json.loads(s) for s in ledger.read_text(encoding='utf8').splitlines()]
    for r in rows:
        if r['entry_date'] in dates:
            a = q[q.e==r['entry_date']].head(3)
            assert a.ticker.tolist()==r['tickers'] and abs(a.r_next.mean()-r['ret'])<1e-7
            print("paper match",r['entry_date'])
print(q.filter(regex='^[oc][0-9]').isna().sum())
q.drop(columns=['r_3','r_5','r_0935','r_1000','gap_open','r_next']).to_csv(D/'input.csv',index=False,lineterminator='\n')
