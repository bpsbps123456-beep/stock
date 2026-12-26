"""py -B data/derived/analysis/exp_recent_20261226/study.py"""
from pathlib import Path
import sys
from itertools import product
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent
A = R.parent
F, G = A / 'soxs_flow_20261225/results', A / 'soxs_soxl_rebalance_20261225/results'
sys.path.insert(0, str(R.parents[3]))
from gbrc import manifest, overfit
from desk import experiments as D
from desk.accel_early import early_share, early_cut

def verify():
    paths = [R/'marks.csv', R/'picks.csv', F/'trades.csv', F/'closes.csv',
             F/'switch.csv', F/'threshold.csv', G/'grid.csv']
    lock = R/'inputs_manifest.json'
    if not lock.exists():
        manifest.write(lock, paths, provider='24·25세대 거래·종가·대조표 및 extract.py로 축약한 SIP 평가가와 가속 상위 3')
    m = manifest.verify(lock)
    assert len(m['files']) == len(paths)
    print(manifest.sha12(m))

def save(x, name):
    x.to_csv(R/(name+'.csv'), float_format='%.11g', lineterminator='\n')

def cum(x):
    return (np.prod(1+np.asarray(x), axis=0)-1)*100

def dd(x):
    y = np.cumprod(np.concatenate([np.ones_like(x[:1]), 1+x],axis=0),axis=0)
    return (y/np.maximum.accumulate(y,axis=0)-1).min(axis=0)*100

def read(f):
    return pd.read_csv(f, float_precision='round_trip')

class Switch:
    def __init__(self, case):
        px = read(F/'closes.csv').set_index('Unnamed: 0')
        self.d = d = px.loc['2026-07-01':].index
        self.m = m = read(R/'marks.csv')
        self.ends = m.t.tolist()[1:]
        assert len(m)==len(d)+1 and D.session_start(d[0])==m.t[0]
        self.book = b = D.book_of(read(F/'trades.csv').to_dict('records'), case)
        self.parts = {}
        for q in b:
            assert q['exit'] > q['entry'] >= q['plan']
            q['di'] = np.searchsorted(self.ends, q['entry'], side='right')
            assert d[q['di']]==D.rules.session_of(q['entry'])
            q['ri'] = D.RULES.index(q['rule'])
            q['wi'] = int(q['world']=='L')
            a = q['di']
            j = np.searchsorted(self.ends,q['exit'])
            p = np.r_[q['paid'],m[q['world']].to_numpy()[a+1:j+1],q['sold']]
            self.parts[id(q)] = list(enumerate(p[1:]/p[:-1]-1,a))
        S,L = (D.Past(b,w) for w in 'SL')
        t = px.close_ns.shift().loc[d].astype('int64')
        assert all(D._asof(k)==v for k,v in t.items())
        self.S, self.t = S, t
        self.above = lambda n: (px.SOXX>=px.SOXX.rolling(n).mean()).shift().loc[d].to_numpy(bool)
        wt = [D.weights(S,L,u,z) for u,z in zip(t,self.above(20))]
        self.w = {k:np.array([x[k] for x in wt]) for k in D.KEYS}
        self.live = lambda q:D.weights(S,L,q['plan'],None)['live']
        self.h = m.L.to_numpy()[1:]/m.L.to_numpy()[:-1]-1
        self.gap = m['first'].to_numpy()[:-1]/m.L.to_numpy()[:-1]-1

    def simulate(self, w, hold=False, live=False, start=0, check=False, exposure=False):
        n = len(self.d)
        val, carry = np.ones((6,n)), np.zeros((6,n))
        until, used = np.zeros((6,2),np.int64), np.zeros((6,2))
        turn = np.zeros(n)
        for q in self.book:
            i,r,b = q['di'],q['ri'],q['wi']
            if i<start or (hold and b) or q['plan']<until[r,b]:
                continue
            z = (self.live(q) if live else w[i])[b]
            if q['plan']<until[r,1-b]:
                z = min(z,1-used[r,1-b])
            if z<=1e-9:
                continue
            used[r,b],until[r,b] = z,q['exit']
            turn[i] += z/6
            for j,g in self.parts[id(q)]:
                val[r,j] *= 1+z*g
                if j>i:
                    carry[r,j] = max(carry[r,j],z)
            turn[j] += z/6
        off = np.minimum(1-w[:,0],1-carry) if hold else np.zeros_like(val)
        off[:,:start] = 0
        sleeve = val-1+off*self.h
        out = sleeve.mean(0)
        if check:
            ref = D.run(self.book,self.parts,start,list(self.d),dict(zip(self.d,w)),
                        self.live if live else None,self.h if hold else None)[0]
            np.testing.assert_allclose(out,ref,atol=1e-12)
        a = off.mean(0)
        if exposure:
            return a
        change = np.diff(a,prepend=0.)
        turn += abs(change)
        # 전일 평가가 대신 다음 첫 시가에 증감분만 교체. 매도분은 갭까지, 새 매수분은 이후만.
        late = out + np.maximum(-change,0)*self.gap + np.maximum(change,0)*(
            (1+self.h)/(1+self.gap)-1-self.h)
        return np.array([out,turn,late,*sleeve])

    def original(self,start=0,check=True):
        return {k:self.simulate(w,k=='hold',k=='live',start,check) for k,w in self.w.items()}

    def signals(self):
        for n,c,g in product((10,15,20,30),range(35,56,5),('any','ma','loss')):
            cond = np.array([D._low(self.S.win(u,n),c/100) for u in self.t])
            if g=='ma':
                cond &= self.above(10)
            if g=='loss':
                cond &= np.array([(self.S.avg(u,10) or 0)<=0 for u in self.t])
            yield f'{n}_{c}_{g}', cond

    def grid(self):
        out = {}
        for key,cond in self.signals():
            w = np.column_stack([~cond,cond]).astype(float)
            f,h = self.simulate(w),self.simulate(w,True)
            for k,v in [('rest',self.simulate(w*[1,0])),('flip',f),('hold',h),('mix',(f+h)/2)]:
                out[f'{key}_{k}'] = v
        return out

def accel():
    x = read(R/'picks.csv')
    d = pd.Index(x.e.unique())
    assert (x['rank'].to_numpy().reshape(-1,3)==[1,2,3]).all()
    assert all((early_cut(e).minute+60)%60==((30+k)%60) for e,k in zip(x.e,x.cut))
    mat = lambda k:x[k].to_numpy().reshape(-1,3)
    jump,gap,m5,r = np.expm1(mat('ret1')),mat('gap_open'),mat('m5'),mat('r_next')
    gates = {'any':1.,'gapUp':gap>0,'gapDn':gap<0,'up':m5>0,'down':m5<0,'weak':m5<m5.mean(1)[:,None]}
    out = {}
    for t,g,k in product((1,3,5,7,0),gates,(10,15,20,0)):
        share = np.mean([jump>=i/100 for i in range(t,t+4)],0) if t else np.ones_like(r)
        if t==5:
            np.testing.assert_array_equal(share,np.vectorize(early_share)(jump))
        s = share*gates[g]
        def path(lag):
            y = mat(f'm{k+lag}') if k else np.where(mat('cut')==25,mat(f'm{25+lag}'),mat(f'm{30+lag}'))
            return (r+s*(y-r)).mean(1)
        out[f'{t}_{g}_{k}'] = np.array([path(0),np.full(len(d),2.),path(1)])
    return d,{'official':np.array([r.mean(1),np.full(len(d),2.),r.mean(1)]),'tab':out['5_any_0']},out

def parity(lab, orig):
    rows = []
    for period in ['7월 이후','11월 이후','12월']:
        i = lab.d.searchsorted('2026-'+period.split('월')[0].zfill(2))
        data = orig if not i else lab.original(i,False)
        for arm in D.ARMS:
            file,key = arm.source
            prev = read(A/file).set_index(read(A/file).columns[0]).loc[key,period]*100
            val = cum(data[arm.key][0])
            rows.append([period,arm.key,val,prev,val-prev])
    x = pd.DataFrame(rows,columns=['period','arm','now','previous','gap_pp'])
    save(x,'parity')
    print(x.loc[x.gap_pp.abs()>0.001])

if __name__=='__main__':
    verify()
    lab = Switch('lag1')
    orig = lab.original()
    parity(lab,orig)
    d,ref,grid = accel()
    print({k:cum(v[0,d>='2026-11']) for k,v in ref.items()})
