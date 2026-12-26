"""Run with py -B .../study.py. All dates refer to entry sessions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parents[4]))
from gbrc import manifest, overfit
from desk.accel_early import early_share, early_cut

def read():
    path = D/'inputs_manifest.json'
    meta = manifest.verify(path) if path.exists() else manifest.write(path,[D/'input.csv'],provider='SIP + combo panel, see source_manifest.json')
    print(manifest.sha12(meta))
    a = pd.read_csv(D/'input.csv',float_precision='round_trip')
    assert (a.t<a.e).all() and (a.e<a.exit).all()
    assert np.array_equal(a['rank'].values.reshape(-1,10),np.tile(np.arange(1,11),(123,1)))
    return a

def matrix(a, lag=1):
    def f(k):
        return a[k].to_numpy().reshape(-1,10)
    dates = a.e.unique()
    r = f('rank')
    def norm(x):
        return x/x.sum(1,keepdims=True)
    k = r<=3
    weights = dict(K3=k/3, Half=np.where(r==1,.5,k*.25), Score=norm(k*np.maximum(0,f('s2'))),
                   Safe=norm(k/f('sd20')), K1=(r==1)*1., K5=(r<=5)/5)
    pm = f('pm_gap')
    factors = dict(Adj=f('s2')/f('sd20'), Recent=f('ret2'), Day=f('ret2')-f('on2'), Night=f('on2'),
                   Volume=f('relvol'), Close=f('clv'), Trend=f('ret5')-f('ret2'), Pre=pm, Cool=-abs(pm),
                   News=f('n_pos')-f('n_neg')+f('on_pos')-f('on_neg'))
    for name,x in factors.items():
        z = pd.DataFrame(x[:,:6]).rank(axis=1,ascending=False).fillna(3.5).values
        order = np.argsort(r[:,:6]+z,axis=1,kind='stable')
        weights[name] = np.pad(np.argsort(order,axis=1)<3,((0,0),(0,4)))/3
    op = f('open')
    full = f('next')/op-1
    cut = np.array([early_cut(d).minute==55 for d in dates])
    t1 = np.where(cut[:,None],f('c25'),f('c30'))/op-1
    share = np.array([early_share(x) for x in np.expm1(a.ret1)]).reshape(-1,10)
    paths = dict(Next=full,T1=full+share*(t1-full))
    for m in [5,15,23]:
        signal = f(f'c{m}')/op-1
        price = f(f'o{m+lag}')
        sale = np.where(np.isfinite(price),price/op-1,full)
        diff = signal-np.median(signal,axis=1,keepdims=True)
        for rule,mask in [('Loss',signal<0),('Win',signal>0),('Weak',diff<0),('Strong',diff>0)]:
            paths[rule+str(m)] = np.where(mask,sale,full)
        paths['All'+str(m)] = sale
        paths['Wait'+str(m)] = np.where(np.isfinite(price),f('next')/price-1,0.)
    W = np.array(list(weights.values()))
    P = np.array(list(paths.values()))
    assert np.allclose(W.sum(2),1) and W.min()>=0 and np.isfinite(P).all()
    names = [s+'_'+t for s in weights for t in paths]
    R = np.einsum('sij,tij->ist',W,P).reshape(len(dates),-1)
    return pd.DataFrame(R,index=dates,columns=names),W,P

def total(x):
    return (np.prod(1+x,axis=0)-1)*100

def dd(x):
    nav = np.cumprod(1+x,axis=0)
    return (nav/np.maximum(1,np.maximum.accumulate(nav,axis=0))-1).min(axis=0)*100

def corrected(delta,block):
    # Centered moving-block bootstrap of maximum standardized advantage.
    n = len(delta)
    rng = np.random.default_rng(20261226)
    sd = delta.std(0,ddof=1)
    z = delta/np.where(sd>0,sd,1)
    obs = z.mean(0)
    z -= obs
    maxima = []
    for _ in range(40):
        start = rng.integers(n,size=(500,(n+block-1)//block,1))
        ix = ((start+np.arange(block))%n).reshape(500,-1)[:,:n]
        counts = np.zeros((500,n))
        np.add.at(counts,(np.arange(500)[:,None],ix),1)
        maxima.extend((counts@z).max(1)/n)
    return (1+(np.array(maxima)[:,None]>=obs).sum(0))/20001

def results(frame,delay):
    dates = frame.index.to_numpy()
    x = frame.values
    m = pd.DataFrame(index=frame.columns)
    for key,mask in dict(Jul=dates>='2026-07',Q3=dates<'2026-10',Q4=dates>='2026-10',
                         Both=dates>='2026-11',Nov=np.char.startswith(dates.astype(str),'2026-11'),Dec=dates>='2026-12').items():
        y = x[mask]
        m[key] = total(y)
        m[key+'_DD'] = dd(y)
        m[key+'_wins'] = (y>0).sum(0)
        m[key+'_beat'] = (y>y[:,[0]]+1e-10).sum(0)
        delta = np.log1p(y)-np.log1p(y[:,[0]])
        for n in [1,3]:
            m[key+'_drop'+str(n)] = np.expm1(np.sort(delta,axis=0)[:-n].sum(0))*100
        if key=='Both':
            for b in (1,3,5):
                m['p'+str(b)] = corrected(delta,b)
            for cost in (.001,.0025):
                m['cost'+str(cost)] = total((1+y)*(1-cost)/(1+cost)-1)
            m['lag2'] = total(delay.values[mask])
            for data in [y,delta[:,1:]]:
                j = data.sum(0).argmax() if data is not y else total(data).argmax()
                print('recent',frame.columns[j+int(data is not y)],overfit.report_line(data,j,13))
        if key=='Jul':
            print('July',frame.columns[total(y).argmax()],overfit.report_line(y,total(y).argmax(),13))
    cols = ['Jul','Q4','Nov','Dec']
    ok = (m[cols]>m[cols].iloc[:2].max()).all(axis=1)
    robust = ok & (m.Both_drop3>0) & (m.Both_DD>=m.Both_DD.iloc[0])
    print('passes',ok.sum(),robust.sum(),(robust & (m[['p1','p3','p5']].max(axis=1)<.05)).sum())
    m.to_csv(D/'summary.csv',float_format='%.8f')
    print(m.loc[list(m.index[:2])+list(m.nlargest(4,'Both').index)+list(m[robust].nlargest(4,'Both').index),
                cols+['Both','Both_DD','Both_drop3','lag2','p3']].round(3))
    return m

def forward(frame):
    dates = frame.index.to_numpy()
    x = frame.values
    nov,dec = [np.searchsorted(dates,d) for d in ['2026-11','2026-12']]
    assert nov==86 and dec==106
    out = {}
    picks = []
    families = dict(All=np.arange(x.shape[1]),Exit=np.arange(20),Select=np.arange(0,x.shape[1],20))
    for label,cols in families.items():
        def choose(i,j):
            # Entry j-1 exits at j open. Last known close permits j-2.
            return cols[total(x[i:j-1,cols]).argmax()]
        y = x[:,0].copy()
        for i,j,end in [(0,nov,dec),(nov,dec,len(x))]:
            c = choose(i,j)
            y[j:end] = x[j:end,c]
            print(label,dates[j],frame.columns[c],round(total(y[j:end]),2))
            picks.append([label,'split',0,dates[i],dates[j-2],dates[j],dates[end-1],frame.columns[c]])
        out[label+'_split'] = y
        for w in (20,40):
            paths = []
            for shift in range(5):
                y = x[:,0].copy()
                for j in range(w+1+shift,len(x),5):
                    i = j-1-w
                    c = choose(i,j)
                    y[j:j+5] = x[j:j+5,c]
                    picks.append([label,w,shift,dates[i],dates[j-2],dates[j],dates[min(j+4,len(x)-1)],frame.columns[c]])
                paths.append(y)
                out[f'{label}_{w}_{shift}'] = y
            z = np.stack(paths,axis=1)
            out[f'{label}_{w}_mix'] = z.mean(1)
            print(label,w,[(round(v.mean(),2),round(v.min(),2)) for v in
                           [total(z[nov:dec]),total(z[dec:]),total(z[nov:]),total(z[dates>='2026-10'])]])
    pd.DataFrame(picks,columns=['family','window','phase','train_start','last_entry','start','end','pick']).to_csv(D/'choices.csv',index=False)
    pd.DataFrame(out,index=dates).loc['2026-10':].to_csv(D/'forward.csv',float_format='%.10f')

if __name__=='__main__':
    a = read()
    frame,W,P = matrix(a)
    delay = matrix(a,2)[0]
    frame.to_csv(D/'daily.csv',float_format='%.10f')
    results(frame,delay)
    forward(frame)
