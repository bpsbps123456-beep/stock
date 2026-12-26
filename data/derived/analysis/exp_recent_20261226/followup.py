"""시간대와 비중 검증. 1차와 같은 입력을 먼저 대조한다."""
from evaluate import *

def check_extra():
    verify()
    path = R/'extra_manifest.json'
    if not path.exists():
        manifest.write(path,[R/'inputs_manifest.json',R/'sessions.csv',R/'risk.csv'],
                       provider='extra_prices.py에서 추출한 시각별 가격과 진입 전 변동성')
    print(manifest.sha12(manifest.verify(path)))

def timed(s,signals=None):
    prices = read(R/'sessions.csv')
    np.testing.assert_array_equal(prices.day,s.d)
    out = {}
    if signals is None:
        flags = dict(s.signals())
        signals = {n:flags[key] for n,key in [(20,'20_45_any'),(30,'30_45_any'),(10,'10_50_loss')]}
    for n,use in signals.items():
        w = np.column_stack([~use,use]).astype(float)
        a = s.simulate(w,True,exposure=True)
        rest = s.simulate(w*[1,0])
        np.testing.assert_allclose(rest[0]+a*s.h,s.simulate(w,True)[0],atol=1e-12)
        for start,end,pct in product(['first','pm','open','five'],['ten','twenty','tab'],[50,100]):
            exposure = a*pct/100
            def ret(lag):
                return rest[0]+exposure*(prices[end+lag].to_numpy()/prices[start+lag].to_numpy()-1)
            out[f'{n}_{start}_{end}_{pct}'] = np.array([ret(''),rest[1]+2*exposure,ret('_1')])
    return out

def weighting():
    x = read(R/'picks.csv')
    y = read(R/'risk.csv')
    np.testing.assert_array_equal(x[['e','ticker']],y[['e','ticker']])
    risk = 1/y.sd20.to_numpy().reshape(-1,3)
    assert np.isfinite(risk).all() and (risk>0).all()
    mat = lambda k:x[k].to_numpy().reshape(-1,3)
    jump = np.expm1(mat('ret1'))
    # 10/30 HLT 첫 1분 무체결은 최초 거래 시가 그대로 둔다.
    open_lag = y.m1.fillna(0).to_numpy().reshape(-1,3)
    out = {}
    for t,k in product([3,5,7],[10,15,20,0]):
        h = np.mean([jump>=i/100 for i in range(t,t+4)],0)
        cash = (1-h/2)/3
        spare = (1-h).sum(1)[:,None]
        fill = np.divide(1-h,spare,out=np.full_like(h,1/3),where=spare!=0)
        for name,w in [('equal',np.full_like(h,1/3)),('inv',risk/risk.sum(1)[:,None]),
                       ('cash',cash),('shift',cash+fill*(1-cash.sum(1)[:,None]))]:
            assert w.min()>=0 and w.sum(1).max()<=1.0000001
            def path(lag):
                v = mat(f'm{k+lag}') if k else np.where(mat('cut')==25,mat(f'm{25+lag}'),mat(f'm{30+lag}'))
                z = mat('r_next')*(1-h)+v*h
                return (w*((1+z)/(1+lag*open_lag)-1)).sum(1)
            out[f'{t}_{name}_{k}'] = np.array([path(0),w.sum(1)*2,path(1)])
    return out

def main():
    check_extra()
    s = Switch('lag1')
    ref = s.original(check=False)
    alt = Switch('shown')
    save(review(alt.d,{**alt.original(check=False),**timed(alt)},'hold'),'time_shown')
    d,old,prior = accel()
    a = weighting()
    for k,v in a.items():
        if '_equal_' in k:
            np.testing.assert_allclose(v[0],prior[k.replace('equal','any')][0],atol=1e-12)
    split,roll,lines = [],[],[]
    for tag,days,grid,orig,base,hyp,gen in [
            ('time',s.d,timed(s),ref,'hold','20_first_tab_100',27),
            ('weight',d,a,old,'tab','5_inv_0',12)]:
        x = review(days,{**orig,**grid},base)
        save(x,tag)
        save(frame(days,grid),tag+'_daily')
        p,q = walk(days,grid,orig[base][0],tag)
        split.extend(p)
        roll.extend(q)
        z = x.loc[list(grid)]
        print(tag,len(z),z['pass'].sum())
        keys = ['jul','q4','recent','nov','dec','dd_recent','min_week_gap','ex3_gap','lagTrue_0']
        print(z.loc[[hyp,*z.nlargest(4,'recent').index],keys].round(2).to_string())
        for start in ['2026-07','2026-11']:
            v = frame(days,grid).loc[start:].to_numpy()
            if overfit.effective_trials(v)==1:
                line = '상관 0.8 유효 1로 DSR 미정, 0.95 민감도 ' + overfit.report_line(v,list(grid).index(hyp),gen,threshold=.95)
            else:
                line = overfit.report_line(v,list(grid).index(hyp),gen)
            lines.append(f'{tag} {start} {hyp} {line}')
    save(pd.DataFrame(split,columns=['group','from','through','test','until','chosen','ret','base','dd']),'extra_fixed')
    save(pd.DataFrame(roll,columns=['group','window','offset','recent','nov','dec','dd']),'extra_rolling')
    print(*lines,sep='\n')
    (R/'extra_overfit.txt').write_bytes(('\n'.join(lines)+'\n').encode())

if __name__=='__main__':
    main()
