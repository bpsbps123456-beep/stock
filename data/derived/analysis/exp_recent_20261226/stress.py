"""후보를 새로 고르지 않고 신호 지연·이웃·미청산·다중 비교를 점검한다."""
from followup import *

def sig(s,n,c,loss,lag=0):
    flags = []
    for t in s.t:
        past = s.S.last(t,n+lag)
        if past is None:
            flags.append(False)
            continue
        x = np.array(past[:n])
        flags.append((x>0).mean()<=c/100+1e-10 and x.mean()<=loss/100)
    return np.array(flags)

def calendar(s,grid,signals=None):
    """가상 계좌를 새로 사지 않고 다음 진입만 바꾼다. 동점이면 각 방법을 같은 몫으로 둔다."""
    prices = read(R/'sessions.csv')
    x = frame(s.d,grid)
    ix = s.d.searchsorted('2026-11')
    dec = s.d.searchsorted('2026-12')
    decision,signal,asset,late = [],[],[],[]
    for key in grid:
        n,a,b,pct = key.rsplit('_',3)
        if signals is None:
            n = int(n)
            flip = sig(s,10,50,0) if n==10 else np.array([D._low(s.S.win(u,n),.45) for u in s.t])
        else:
            flip = signals[n]
        decision.append(flip)
        signal.append(flip*int(pct)/100)
        asset.append((prices[b]/prices[a]-1).to_numpy())
        late.append((prices[b+'_1']/prices[a+'_1']-1).to_numpy())
    def apply(sel):
        off = (sel*np.array(decision).T).sum(1)
        w = np.column_stack([1-off,off])
        base = s.simulate(w*[1,0],start=ix)
        free = s.simulate(w,True,start=ix,exposure=True)
        ratio = np.divide(free,off,out=np.zeros_like(off),where=off>0)
        sleeves = sel*np.array(signal).T*ratio[:,None]
        r = base[0]+(sleeves*np.array(asset).T).sum(1)
        lag = base[0]+(sleeves*np.array(late).T).sum(1)
        turn = base[1]+2*sleeves.sum(1)
        return r,lag,turn
    rows = []
    for w,offset in product((10,20,40),range(5)):
        sel = np.zeros_like(x.to_numpy())
        for end in range(ix-offset,len(s.d),5):
            k = choose(x.to_numpy()[end-w-1:end-1])
            sel[end:end+5,k] = 1/len(k)
        r,l,t = apply(sel)
        rows.append([w,offset,cum(r[ix:]),cum(r[ix:dec]),cum(r[dec:]),dd(r[ix:]),cum(l[ix:]),cum((r-.001*t)[ix:])])
    return pd.DataFrame(rows,columns=['window','phase','recent','nov','dec','dd','late','cost10'])

def local(s):
    p = read(R/'sessions.csv')
    orig = s.original(check=False)
    out = {}
    for n,c,threshold in product(range(8,13),(45,50,55),(-.25,0,.25)):
        flag = sig(s,n,c,threshold)
        w = np.column_stack([~flag,flag]).astype(float)
        rest = s.simulate(w*[1,0])
        cap = s.simulate(w,True,exposure=True)
        for start in ['first','open']:
            y = rest[0]+cap*(p.ten/p[start]-1).to_numpy()
            lag = rest[0]+cap*(p.ten_1/p[start+'_1']-1).to_numpy()
            out[f'{start}_{n}_{c}_{threshold}'] = np.array([y,rest[1]+2*cap,lag])
    for delay in ['day','trade']:
        flag = sig(s,10,50,0,lag=int(delay=='trade'))
        if delay=='day':
            flag = np.r_[False,flag[:-1]]
        w = np.column_stack([~flag,flag]).astype(float)
        rest = s.simulate(w*[1,0])
        cap = s.simulate(w,True,exposure=True)
        for start in ['first','open']:
            y = rest[0]+cap*(p.ten/p[start]-1).to_numpy()
            out[start+'_'+delay] = np.array([y,rest[1]+2*cap,y])
    res = review(s.d,{**orig,**out},'hold')
    save(res,'neighborhood')
    for k in ['first','open']:
        a = res.loc[[x for x in out if x.startswith(k) and x.count('_')==3]]
        print(k, len(a),a['pass'].sum(),(a.recent>res.at['hold','recent']).sum(),
              (a.dec>res.at['hold','dec']).sum(),a.recent.median(),a.dec.median(),a.dd_recent.median())
        print(res.loc[[k+'_day',k+'_trade'],['recent','dec','dd_recent']])

def reality(d,cells,bench,keys,tag):
    # 중심화된 로그 초과수익의 순환 블록 재표집. 통계량은 후보 전체의 최대 누적 로그 격차.
    r = frame(d,cells).loc['2026-11':]
    rng = np.random.default_rng(20261226)
    rows = []
    for name,b in bench.items():
        y = np.log1p(r.to_numpy())-np.log1p(b[0,-len(r):])[:,None]
        n = len(y)
        for size in (3,5,10):
            idx = (rng.integers(n,size=(10000,(n+size-1)//size,1))+np.arange(size))%n
            idx = idx.reshape(10000,-1)[:,:n]
            freq = np.zeros((len(idx),n))
            np.add.at(freq,(np.arange(len(idx))[:,None],idx),1)
            sims = freq@(y-y.mean(0))
            maxima = sims.max(1)
            for k in keys:
                j = r.columns.get_loc(k)
                actual = y[:,j].sum()
                p = lambda sample: (1+(sample>=actual-1e-12).sum())/(1+len(sample))
                rows.append([tag,k,name,size,actual,p(sims[:,j]),p(maxima)])
    return rows

def main():
    check_extra()
    s = Switch('lag1')
    a = timed(s)
    local(s)
    for case,lab,grid in [('lag1',s,a),('shown',Switch('shown'),None)]:
        paths = calendar(lab,grid or timed(lab))
        save(paths,'position_'+case)
        print(case,paths.groupby('window').agg(['mean','min']).round(2).to_string())
    d,base,g = accel()
    soxs = {**s.grid(),**a}
    nasdaq = {**g,**weighting()}
    org = s.original(check=False)
    rows = reality(s.d,soxs,{k:org[k] for k in ['hold','live','keep']},['10_first_ten_100','10_open_ten_100'],'switch')
    rows += reality(d,nasdaq,base,['5_any_0','7_any_0','3_shift_0'],'early')
    r = pd.DataFrame(rows,columns=['group','key','base','block','log_gap','raw_p','family_p'])
    save(r,'reality')
    print(r[r.block==5].round(4))
    lines = []
    for days,cells,gen,keys in [(s.d,soxs,27,['10_first_ten_100','10_open_ten_100']),(d,nasdaq,12,['5_any_0'])]:
        for start in ['2026-07','2026-11']:
            x = frame(days,cells).loc[start:]
            for key in keys:
                lines.append(f'{start} {key} '+overfit.report_line(x.to_numpy(),x.columns.get_loc(key),gen))
    print(*lines,sep='\n')
    (R/'combined.txt').write_bytes(('\n'.join(lines)+'\n').encode())

if __name__=='__main__':
    main()
