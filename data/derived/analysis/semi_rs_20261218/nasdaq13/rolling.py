"""Follow-up stability checks on the 24 models. No forward fills."""
from audit import learn,read, D, pd, np, total, dd

a = read()
h = learn(a,1)
out = {}
for k in (20,40):
    paths = []
    for shift in range(5):
        y = pd.Series(index=h.index,dtype=float)
        for j in range(k+1+shift,len(h),5):
            col = (1+h.iloc[j-k-1:j-1]).prod().idxmax()
            y.iloc[j:j+5] = h[col].iloc[j:j+5]
        assert y.loc['2026-11':].notna().all()
        out[f'{k}_{shift}'] = y.loc['2026-11':]
        paths.append([total(z.values) for z in [y.loc['2026-11':],y.loc['2026-11':'2026-11-30'],y.loc['2026-12':],y.tail(5)]])
    print(k,'mean',np.mean(paths,axis=0),'worst',np.min(paths,axis=0))
pd.DataFrame(out).to_csv(D/'learn_forward.csv',float_format='%.10f')
# Independent decision reconstruction for the leading expanding model.
q = a[a['rank']<=3].copy()
q['m'] = q.e.map(h['0_0_1_0'])
q['keep'] = q['next']/q.open-1
q['sell'] = q.o24/q.open-1
z = np.column_stack([q['rank'],q.s2,q.ret1,q.ret2-q.ret1,q.sd20,np.log1p(q.relvol),q.clv,q.pm_gap.fillna(0),
                     q.ret1>=np.log1p(.05),q.c5/q.open-1,q.c15/q.c5-1,q.c23/q.c15-1])
delta = (q.sell-q.keep).to_numpy()
v = []
for j in range(41,q.e.nunique()):
    end = (j-1)*3
    valid = np.isfinite(delta[:end])
    x = z[:end][valid]
    target = delta[:end][valid]
    sd = x.std(axis=0)
    x0 = (x-x.mean(axis=0))/np.where(sd<1e-9,1,sd)
    X = np.vstack([x0,np.eye(x.shape[1])*np.sqrt(len(x))])
    b = np.r_[target-target.mean(),np.zeros(x.shape[1])]
    coef = np.linalg.lstsq(X,b,rcond=None)[0]
    v.extend(target.mean()+((z[j*3:j*3+3]-x.mean(axis=0))/np.where(sd<1e-9,1,sd))@coef)
q = q.iloc[123:].copy()
q['forecast'] = v
q['early'] = (q.forecast>0)&q.sell.notna()
q['realized'] = np.where(q.early,q.sell,q.keep)
assert np.allclose(q.groupby('e').realized.mean(),h['0_0_1_0'],atol=1e-10)
q[['e','ticker','rank','forecast','early','keep','sell','realized']].to_csv(D/'model_trades.csv',index=False,float_format='%.10f',lineterminator='\n')
print(q[q.e>='2026-11'].groupby(q.e.str[:7]).early.agg(['sum','size']))
print(q[q.e=='2026-12-10'][['ticker','forecast','early','keep','sell']])
