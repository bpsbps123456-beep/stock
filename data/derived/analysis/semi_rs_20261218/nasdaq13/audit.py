from itertools import product, permutations
from study import D, read, matrix, manifest, np, pd, total, dd, overfit

def learn(a,lag,*,forecasts=None):
    a = a.loc[a['rank']<=3].copy()
    dates = a.e.unique()
    r = a['next']/a.open-1
    early = a[f'o{23+lag}']/a.open-1
    adv = (early-r).to_numpy()
    X = pd.DataFrame(dict(rank=a['rank'],acc=a.s2,day=a.ret1,prev=a.ret2-a.ret1,
                          vol=a.sd20,volume=np.log1p(a.relvol),clv=a.clv,pm=a.pm_gap.fillna(0),
                          jump=(a.ret1>=np.log1p(.05))*1.,gap=a.c5/a.open-1,
                          middle=a.c15/a.c5-1,last=a.c23/a.c15-1))
    group = X[['acc','day','jump','gap','middle','last']].groupby(a.e).transform('mean')
    out = {}
    for w,peers in product([20,40,0],[0,1]):
        x = np.hstack([X,group]) if peers else X.to_numpy()
        assert np.isfinite(x).all()
        for alpha in (.1,1):
            pred = np.zeros(len(x))
            for j in range(41,len(dates)):
                # Last label available before entry session j is j-2.
                sl = slice(3*(j-1-w if w else 0),3*(j-1))
                ok = np.isfinite(adv[sl])
                u,v = x[sl][ok],adv[sl][ok]
                mu,sd = u.mean(0),u.std(0)
                sd = np.where(sd<1e-9,1,sd)
                z = (u-mu)/sd
                beta = np.linalg.solve(z.T@z+len(v)*alpha*np.eye(z.shape[1]),z.T@(v-v.mean()))
                pred[j*3:j*3+3] = v.mean()+(x[j*3:j*3+3]-mu)/sd@beta
            if forecasts is not None:
                forecasts[(w,peers,alpha)] = pred.reshape(-1,3)[41:].copy()
            for hurdle in [0,.005]:
                gain = np.where((pred>hurdle)&np.isfinite(adv),adv,0.)
                out[f'{w}_{peers}_{alpha}_{hurdle}'] = (r.to_numpy()+gain).reshape(-1,3).mean(1)
    return pd.DataFrame(out,index=dates).iloc[41:]

def shuffle(a,frame,P):
    rng = np.random.default_rng(20261226)
    perm = np.array(list(permutations(range(3))))
    for start in ['2026-11','2026-12']:
        n = len(frame.loc[start:])
        full,cut = P[:2,-n:,:3]
        rows = a.loc[(a.e>=start)&(a['rank']<=3)]
        shares = (np.expm1(rows.ret1.values[:,None])>=[.05,.06,.07,.08]).mean(1).reshape(n,3)
        alt = (rows.c25/rows.open-1).to_numpy().reshape(n,3)
        assert np.allclose(full+(alt-full)*shares,cut)
        ix = rng.integers(3,size=(50000,n))
        # Randomly assign the larger weight to one of three positions.
        rank = cut.mean(1)*.75+.25*cut[np.arange(n),ix]
        # Randomly permute the early fraction across the three names, preserving the date.
        p = perm[rng.integers(6,size=(50000,n))]
        shuffled = (full+(alt-full)*shares[np.arange(n)[:,None],p]).mean(2)
        for label,x in [('Half_T1',rank),('K3_T1',shuffled)]:
            actual = total(frame[label].values[-n:])
            null = total(x.T)
            print(start,label,'shuffle',round(actual,3),np.percentile(null,[5,50,95]).round(3),round((1+(null>=actual-1e-10).sum())/50001,4))

def audit():
    a = read()
    target = D/'audit_manifest.json'
    meta = manifest.verify(target) if target.exists() else manifest.write(target,[D/'input.csv',D/'bench.csv'],provider='see source_manifest.json')
    print(manifest.sha12(meta))
    f,W,P = matrix(a)
    shuffle(a,f,P)
    h = learn(a,1)
    h2 = learn(a,2)
    h.to_csv(D/'learn.csv',float_format='%.10f')
    split = h.loc['2026-11':'2026-11-27']
    choice = ((1+split).prod()).idxmax()
    print('learn',choice,total(h.loc['2026-12':,choice].values),overfit.effective_trials(h.loc['2026-11':].values))
    w = pd.read_csv(D/'forward.csv',index_col=0)
    y = f[['K3_Next','K3_T1','Half_T1','K1_T1','K3_Strong15','K1_Strong15','News_T1']].join(pd.read_csv(D/'bench.csv',index_col=0))
    y = y.join(w[['All_split','All_20_mix','All_40_mix']])
    before_nov = (1+h.loc[:'2026-10-29']).prod().idxmax()
    print('sequential picks',before_nov,choice)
    # Freeze each choice separately. Earlier performance is descriptive.
    for name,table in [('Model',h),('ModelLag',h2)]:
        y[name] = table[before_nov]
        dec = y.index >= '2026-12-01'
        y.loc[dec,name] = table.loc[y.index[dec],choice]
    y['Learn'] = h.mean(axis=1)
    y['Lag2'] = h2.mean(axis=1)
    y.to_csv(D/'comparison.csv',float_format='%.10f')
    out = {}
    for key,z in [('Q4',y.loc['2026-10':]),('Both',y.loc['2026-11':]),('Nov',y.loc['2026-11':'2026-11-30']),
                  ('Dec',y.loc['2026-12':]),('Last5',y.tail(5)),('NoNov24',y.loc['2026-11':].drop('2026-11-24')),
                  ('NoDec10',y.loc['2026-12':].drop('2026-12-10'))]:
        out[key] = total(z.values)
        out[key+'_dd'] = dd(z.values)
    tab = pd.DataFrame(out,index=y.columns)
    tab.to_csv(D/'audit.csv',float_format='%.8f')
    print(tab[['Q4','Both','Nov','Dec','Last5','NoNov24','NoDec10','Both_dd','Dec_dd']].round(2).to_string())
    # Omit a ticker on all dates, leaving its weight in cash for both sides.
    items = []
    for start in ['2026-11','2026-12']:
        s = a.loc[(a.e>=start)&(a['rank']<=3),'ticker'].to_numpy().reshape(-1,3)
        for name in np.unique(s):
            z = P[:2,-len(s):,:3]*(s!=name)
            b,t = total(z[0].mean(1)),total(z[1].mean(1))
            hh = total(z[1]@np.array([.5,.25,.25]))
            items.append([start,name,b,t,hh,t-b,hh-b,hh-t])
    leave = pd.DataFrame(items,columns=['start','ticker','base','early','half','T-B','H-B','H-T'])
    leave.to_csv(D/'omit.csv',index=False,float_format='%.8f')
    for k,v in leave.groupby('start'):
        for col in ['T-B','H-B','H-T']:
            print(k,col,v.loc[v[col].idxmin(),'ticker'],round(v[col].min(),3),sum(v[col]>0),len(v))
    more = np.column_stack([f.loc['2026-11':],h.loc['2026-11':]])
    print('expanded',overfit.report_line(more,total(more).argmax(),13))
if __name__=='__main__':
    audit()
