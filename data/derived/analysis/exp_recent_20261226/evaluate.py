"""고정 분할과 이동 전방 검증. study.py의 입력을 먼저 검증한다."""
from study import *

def frame(d, data, row=0):
    return pd.DataFrame({k:v[row] for k,v in data.items()},index=d)

def trimmed(a,b):
    weeks = pd.to_datetime(a.index).to_period('W-FRI')
    gap = np.log1p(a).sub(np.log1p(b),axis=0)
    codes = gap.groupby(weeks).sum()
    worst = np.min([cum(a[weeks!=w])-cum(b[weeks!=w]) for w in codes.index],axis=0)
    # 일별 단순 차이 상위 3일 제거 후 같은 날짜끼리 복리 비교
    idx = np.argsort(a.sub(b,axis=0).to_numpy(),axis=0,kind='stable')[-3:]
    keep = np.ones(a.shape,bool)
    np.put_along_axis(keep,idx,False,axis=0)
    return worst,cum(a.to_numpy()*keep)-cum(b.to_numpy()[:,None]*keep)

def review(d, data, base):
    a = frame(d,data)
    f = a.loc['2026-11':]
    b = f[base]
    rows = pd.DataFrame(index=a.columns)
    for tag,seg in [('jul',a),('q4',a.loc['2026-10':]),('recent',f),('nov',f.loc[:'2026-11-30']),
                    ('dec',f.loc['2026-12':]),('dec1',f.loc['2026-12':'2026-12-15']),('dec2',f.loc['2026-12-16':])]:
        rows[tag],rows['dd_'+tag]=cum(seg),dd(seg.to_numpy())
    rows['min_week_gap'],rows['ex3_gap']=trimmed(f,b)
    rows['sum_gap']=f.sub(b,axis=0).sum()*100
    rows['sum_ex3'] = np.sort(f.sub(b,axis=0).to_numpy(),axis=0)[:-3].sum(0)*100
    rows['win_days']=(f>0).sum()
    rows['worst']=f.min()*100
    rows['active']=(f.abs()>1e-10).sum()
    for j,bp in [(0,10),(0,25),(2,0),(2,10)]:
        z = (frame(d,data,j)-frame(d,data,1)*bp/10000).loc['2026-11':]
        rows[f'lag{j>0}_{bp}']=cum(z)
        if j and not bp:
            rows['late_dec']=cum(z.loc['2026-12':])
    rows['pass'] = (rows[['jul','nov','dec']]>rows.loc[base,['jul','nov','dec']]+1e-8).all(axis=1) & (
        rows.dd_recent>=rows.at[base,'dd_recent']-1e-8) & (rows.min_week_gap>1e-8) & (rows.ex3_gap>1e-8)
    return rows

def choose(x):
    score = np.log1p(x).sum(axis=0)+dd(x)/100
    return np.flatnonzero(score>=score.max()-1e-10)

def walk(d,grid,base,tag):
    a = frame(d,grid)
    r = a.to_numpy()
    ix = d.searchsorted('2026-11')
    dec = d.searchsorted('2026-12')
    rows = []
    for start,end,last in [(0,ix,dec),(ix,dec,len(d)),(0,dec,len(d))]:
        sel = choose(r[start:end-1])
        test = r[end:last,sel].mean(1)
        rows.append([tag,d[start],d[end-2],d[end],d[last-1],','.join(a.columns[sel]),cum(test),cum(base[end:last]),dd(test)])
    results = []
    for w in [10,20,40]:
        for offset in range(5):
            path = np.zeros(len(d))
            for end in range(ix-offset,len(d),5):
                sel = choose(r[end-1-w:end-1])
                path[end:end+5]=r[end:end+5,sel].mean(1)
            results.append([tag,w,offset,cum(path[ix:]),cum(path[ix:dec]),cum(path[dec:]),dd(path[ix:])])
    return rows,results

def paired(d,a,b):
    # 순환 블록 부트스트랩. 선택 전 지정한 비교에만 적용한다.
    k = d>='2026-11'
    a,b = a[k],b[k]
    rng = np.random.default_rng(20261226)
    n = len(a)
    rows = []
    for size in (3,5,10):
        idx = (rng.integers(n,size=(10000,(n+size-1)//size,1))+np.arange(size))%n
        idx = idx.reshape(10000,-1)[:,:n]
        spread = (np.prod(1+a[idx],1)-np.prod(1+b[idx],1))*100
        rows.append([size,cum(a)-cum(b),*np.quantile(spread,[.025,.5,.975]),(spread>0).mean()])
    return rows

def evaluate():
    verify()
    s = Switch('lag1')
    orig = s.original()
    parity(s,orig)
    assert read(R/'parity.csv').gap_pp.abs().max()<.001
    grid = s.grid()
    for k in ('rest','flip','hold'):
        np.testing.assert_allclose(orig[k],grid['20_45_any_'+k])
    alt = Switch('shown')
    shown = {**alt.original(),**alt.grid()}
    save(review(alt.d,shown,'hold'),'shown')
    columns = []
    for k in ['keep','flip','live','hold']:
        a = orig[k]
        for i,name in enumerate(D.RULES):
            for period,mask in [('jul',s.d>='2026-07'),('nov',(s.d>='2026-11')&(s.d<'2026-12')),
                                ('dec',s.d>='2026-12'),('recent',s.d>='2026-11')]:
                v = a[i+3,mask]/6
                columns.append([k,name,period,v.sum()*100,cum(a[0,mask]-v),cum(a[0,mask]-v)-cum(a[0,mask])])
    save(pd.DataFrame(columns,columns=['arm','rule','period','sum_pp','cash','gap_pp']),'attribution')
    d,ref,ag = accel()
    assert len(grid)==240 and len(ag)==120
    fixed,rolling,intervals,lines = [],[],[],[]
    for tag,days,original,cells,base,hyp,gen,comparisons in [
        ('switch',s.d,orig,grid,'hold','20_45_any_mix',26,[('hold','keep'),('hold','flip'),('20_45_any_mix','flip'),('20_45_any_mix','hold'),('live','keep')]),
        ('early',d,ref,ag,'tab','5_down_0',11,[('tab','official'),('5_down_0','tab')])]:
        data = {**original,**cells}
        summary = review(days,data,base)
        save(summary,tag)
        daily = frame(days,data)
        save(daily,tag+'_daily')
        assert np.isfinite(daily.to_numpy()).all()
        print(tag,len(days),sum(days>='2026-11'),sum(days>='2026-12'))
        keys = ['jul','q4','recent','nov','dec','dd_recent','min_week_gap','ex3_gap','lagTrue_0']
        print(summary.loc[[*original,hyp],keys].round(2).to_string())
        print('passed',summary[summary['pass']][keys].round(2).head())
        print('highest',summary.nlargest(3,'recent')[keys].round(2))
        for subset,group in [(cells,tag),(original,tag+'_existing')]:
            x,y = walk(days,subset,original[base][0],group)
            fixed.extend(x)
            rolling.extend(y)
        for name,bench in comparisons:
            for row in paired(days,data[name][0],data[bench][0]):
                intervals.append([tag,name,bench,*row])
        for start in ('2026-07','2026-11'):
            x = frame(days,cells).loc[start:]
            line = overfit.report_line(x.to_numpy(),list(cells).index(hyp),gen)
            lines.append(f'{tag} {start} {hyp} {line}')
    save(pd.DataFrame(fixed,columns=['group','from','through','test','until','chosen','ret','base','dd']),'fixed')
    save(pd.DataFrame(rolling,columns=['group','window','offset','recent','nov','dec','dd']),'rolling')
    save(pd.DataFrame(intervals,columns=['group','name','bench','block','gap','low','median','high','positive']),'bootstrap')
    print(*lines,sep='\n')
    (R/'overfit.txt').write_bytes(('\n'.join(lines)+'\n').encode())

if __name__=='__main__':
    evaluate()
