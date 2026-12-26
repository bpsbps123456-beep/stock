"""로컬 원본이 있을 때만 실행. 분석의 작은 입력 두 개를 재구축한다."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

R = Path(__file__).resolve().parent
A, ROOT = R.parent, R.parents[3]
F = A / 'soxs_flow_20261225'
B = A / 'semi_rs_20261218/cache'
sys.path[:0] = [str(ROOT), str(F / 'code')]
from gbrc import manifest
from desk.accel_early import early_cut

raw = B / 'combo/panel.parquet', B / 'exit/bars1m_open.parquet'
old = manifest.verify(F / 'inputs_manifest.json')
lock = R / 'source_manifest.json'
if not lock.exists():
    manifest.write(lock, [*raw, F / 'inputs_manifest.json', F / 'results/closes.csv'],
                   provider='Alpaca SIP, 24세대 원본 목록 및 가속 10세대 패널')
manifest.verify(lock)
import engine as E
from winrate import DAYS, START

def save(df, name):
    path = R / name
    data = df.to_csv(index=False, lineterminator='\n').encode()
    if path.exists():
        assert path.read_bytes() == data, name
    else:
        path.write_bytes(data)

tape = E.TAPES['SOXL']
edges = np.array([START[d] for d in DAYS] + [E.NEW])
marks = pd.DataFrame({'t': edges, 'S': E.TAPES['SOXS'].mark(edges), 'L': tape.mark(edges)})
i = tape.t.searchsorted(edges[:-1])
marks['first'] = np.r_[tape.o[i], np.nan]
marks['first_t'] = np.r_[tape.t[i], 0]
save(marks, 'marks.csv')
x = pd.read_parquet(raw[0]).query("e >= '2026-07-01' and rank <= 3").sort_values(['e','rank'])
x = x[['t','e','rank','ticker','ret1','gap_open','r_next','r_0935','r_1000']].copy()
m = pd.read_parquet(raw[1], columns=['symbol','t','o','c','v'])
tm = m.t.dt.tz_convert('America/New_York')
m['e'], m['k'] = tm.dt.strftime('%Y-%m-%d'), tm.dt.hour*60+tm.dt.minute-570
m = m[(m.v>0) & m.k.between(0,31)].rename(columns={'symbol':'ticker'})
bars = x[['e','ticker']].merge(m,on=['e','ticker']).sort_values(['e','ticker','k'])
ix = pd.MultiIndex.from_frame(x[['e','ticker']])
p = bars.pivot(index=['e','ticker'],columns='k',values='c').reindex(index=ix,columns=range(32)).ffill(axis=1)
o = bars.groupby(['e','ticker']).o.first().reindex(ix).to_numpy()
for k in [5,10,11,15,16,20,21,25,26,30,31]:
    x[f'm{k}'] = p[k-1].to_numpy()/o-1
x['cut'] = [early_cut(e).minute if early_cut(e).hour==9 else 60 for e in x.e]
x['cut'] -= 30
assert not x.isna().any().any()
np.testing.assert_allclose(x[['m5','m30']], x[['r_0935','r_1000']])
save(x,'picks.csv')
print(len(x), len(marks))
