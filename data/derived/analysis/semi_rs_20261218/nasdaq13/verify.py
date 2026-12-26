"""Independent scalar checks for main comparisons and time boundaries."""
from study import D, read, matrix, pd, np, manifest
from audit import learn
from math import prod, exp
from statistics import mean,median
import json
from paper import LEDGER, calc

a = read()
manifest.verify(D/'audit_manifest.json')
f = pd.read_csv(D/'daily.csv',index_col=0)
tab = pd.read_csv(D/'summary.csv',index_col=0)
assert f.shape==(123,320)
assert np.allclose(f.values,matrix(a)[0].values,atol=1e-10)
for day,g in a.groupby('e'):
    z = list(g.itertuples(index=False))
    b = [x.next/x.open-1 for x in z]
    t = []
    s = []
    med = median(x.c15/x.open for x in z)
    for x,r in zip(z,b):
        price = x.c30 if day<'2026-11-01' else x.c25
        t.append(mean(price/x.open-1 if exp(x.ret1)-1>=k/100 else r for k in (5,6,7,8)))
        s.append(x.o16/x.open-1 if x.c15/x.open>med and np.isfinite(x.o16) else r)
    for name,ret in dict(K3_Next=mean(b[:3]),K3_T1=mean(t[:3]),K1_T1=t[0],
                         Half_T1=(2*t[0]+t[1]+t[2])/4,K3_Strong15=mean(s[:3]),K1_Strong15=s[0]).items():
        assert abs(f.loc[day,name]-ret)<1e-9,(day,name)
for col in f:
    for start,key in [('2026-07','Jul'),('2026-10','Q4'),('2026-11','Both'),('2026-12','Dec')]:
        nav = high = 1.
        draw = 0.
        for r in f.loc[start:,col]:
            nav *= 1+r
            high = max(high,nav)
            draw = min(draw,nav/high-1)
        assert abs(tab.loc[col,key]-(nav-1)*100)<1e-5
        assert abs(tab.loc[col,key+'_DD']-draw*100)<1e-5
choices = pd.read_csv(D/'choices.csv')
for row in choices.itertuples():
    assert f.index.get_loc(row.start)-f.index.get_loc(row.last_entry)==2
    z = f.loc[row.train_start:row.last_entry]
    if row.family=='Exit':
        z = z.iloc[:,:20]
    if row.family=='Select':
        z = z.iloc[:,::20]
    gross = (1+z).prod()
    assert gross.max()-gross[row.pick]<1e-8
# Perturb data not yet visible at the decision and compare chosen positions.
x = a.copy()
x.loc[x.e>='2026-12-01','next'] *= 1.2
assert np.array_equal(matrix(x)[1],matrix(a)[1])
u = learn(a,1)
v = learn(x,1)
assert np.allclose(u.loc[:'2026-11-30'],v.loc[:'2026-11-30'])
# At the month boundary a prior entry's label is unavailable until today's
# open. Enforce the stricter previous-close cut even for intraday forecasts.
for lag in (1,2):
    ref = {}
    history = learn(a,lag,forecasts=ref)
    for day in ('2026-11-02','2026-12-01','2026-12-10','2026-12-23'):
        prior = a.loc[a.e==day,'t'].iloc[0]
        probe = a.copy()
        probe.loc[probe.e>=prior,'next'] *= 1.7
        modified = {}
        learn(probe,lag,forecasts=modified)
        stop = history.index.get_loc(day)+1
        assert len(ref)==len(modified)==12
        for key,pred in ref.items():
            np.testing.assert_allclose(pred[:stop],modified[key][:stop],rtol=0,atol=1e-12)
print('previous entry label perturbation: 4 cutoffs x 12 fits x 2 execution delays passed')
if LEDGER.exists():
    for line in LEDGER.read_text(encoding='utf8').splitlines():
        row=json.loads(line)
        day=row['entry_date']
        if day in f.index:
            values=calc(row,a.loc[a.e==day,'ticker'].head(3).tolist())
            assert np.allclose(values,f.loc[day,['K3_Next','K3_T1','Half_T1']],atol=1e-7)
print('verified',len(choices),'selection windows,',123*6,'daily values,',320*8,'return/drawdown cells')
