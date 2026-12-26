"""직전에 유리했던 시간대를 다음 전환일에 고르는 시험. 기존 입력 목록 재사용."""
from followup import check_extra, Switch, timed, read, R, np, pd, cum, dd, save


def decide(active, legs, width):
    # 09:40 ET 수익은 같은 날 마감 이전에 확정된다. 현재 행은 절대 읽지 않는다.
    log = np.log1p(legs) * active[:, None]
    choice = np.zeros_like(log)
    for i in range(len(active)):
        s = log[max(0, i-width):i].sum(0)
        if s.max() > 1e-12:
            tied = abs(s-s.max()) < 1e-12
            choice[i] = tied/tied.sum()
    return choice


def run():
    check_extra()
    lab = Switch('lag1')
    dates = lab.d
    p = read(R/'sessions.csv')
    assert np.array_equal(p.day, dates)
    assert (p.ten_t.to_numpy()[:-1] < lab.t.to_numpy()[1:]).all()
    active = dict(lab.signals())['10_50_loss']
    weights = np.column_stack([~active, active]).astype(float)
    cap = lab.simulate(weights, True, exposure=True)
    rest = lab.simulate(weights*[1,0])[0]
    legs = p.ten.to_numpy()[:,None]/p[['first','open']].to_numpy()-1
    til_open = (p.open/p['first']-1).to_numpy()
    np.testing.assert_allclose((1+til_open)*(1+legs[:,1])-1, legs[:,0],atol=1e-12)
    assert np.all(cap[~active]==0)
    choices = {k:np.tile(v,(len(dates),1)) for k,v in
               [('rest',[0.,0.]),('first',[1.,0.]),('open',[0.,1.]),('half',[.5,.5])]}
    windows = [5,10,20,40]
    for w in windows:
        z = decide(active,legs,w)
        for i in range(len(dates)):
            # 당일을 포함한 이후의 수익이 정반대여도 그날 선택은 같아야 한다.
            alt = legs.copy()
            alt[i:] = np.where(alt[i:] > 0, -.95, 2.)
            np.testing.assert_array_equal(z[i], decide(active,alt,w)[i])
            past = legs[max(0,i-w):i][active[max(0,i-w):i]]
            wealth = np.prod(1+past,axis=0)
            chosen = (wealth == wealth.max()) & (wealth > 1+1e-12)
            np.testing.assert_allclose(z[i], chosen/max(1,chosen.sum()), atol=1e-12)
        choices[str(w)] = z
    choices['adaptive'] = np.mean([choices[str(w)] for w in windows],0)
    returns = {name:rest+cap*(c*legs).sum(1) for name,c in choices.items()}
    ref = timed(lab)
    for name in ('first','open'):
        np.testing.assert_allclose(returns[name],ref[f'10_{name}_ten_100'][0],atol=1e-12)
    np.testing.assert_allclose(returns['adaptive'],np.mean([returns[str(w)] for w in windows],0),atol=1e-12)
    details = pd.DataFrame(dict(day=dates,on=active,available=cap,pre=til_open,open10=legs[:,1],
                            first10=legs[:,0],**returns)).set_index('day')
    for name in ['5','10','20','40','adaptive']:
        details[name+'_first'],details[name+'_open']=choices[name].T
    save(details,'trend_daily')
    table,signal=[],[]
    periods = {'jul':'07','q4':'10','recent':'11','dec':'12','late':'12-21'}
    spans = {k:dates>='2026-'+v for k,v in periods.items()}
    spans.update({f'm{m}':dates.str.startswith(f'2026-{m:02d}') for m in range(7,13)})
    spans['jul_oct']=~spans['recent']
    spans['dec10_24']=dates>='2026-12-10'
    spans['dec10_18']=(dates>='2026-12-10') & (dates<='2026-12-18')
    for label,mask in spans.items():
        for key,r in returns.items():
            # 사후 동일 빈도 비교. 각 기간의 전환일 평균 노출을 고정해 선택 시점의 효과만 분해한다.
            v=choices[key][mask & active]
            fixed=v.mean(0) if len(v) else np.zeros(2)
            counter=rest+cap*(fixed*legs).sum(1)
            table.append([label,key,mask.sum(),len(v),cum(r[mask]),dd(r[mask]),*fixed,
                          cum(counter[mask]),cum(r[mask])-cum(counter[mask])])
        for state in (True,False):
            m=mask & (active==state)
            row=[label,state,m.sum()]
            for y in (til_open,legs[:,1],legs[:,0]):
                row.extend([y[m].mean()*100,np.median(y[m])*100,int((y[m]>0).sum())] if m.any() else [np.nan]*3)
            signal.append(row)
    t=pd.DataFrame(table,columns=['period','method','days','signals','return','dd','w_first','w_open','same_freq','timing_pp'])
    z=pd.DataFrame(signal,columns=['period','on','days',*[a+'_'+b for a in ('pre','open10','first10') for b in ('mean','median','wins')]])
    save(t,'trend_summary')
    save(z,'trend_signal')
    print(t.pivot(index='period',columns='method',values='return').round(2).to_string())
    print(t[t.method=='adaptive'].round(2).to_string(index=False))
    print(z[z.period.isin(['jul_oct','recent','m11','dec','dec10_18','late'])].round(2).to_string(index=False))
    print(details.loc[active & spans['recent'],['pre','open10','adaptive_first','adaptive_open','adaptive']].round(4))

if __name__=='__main__':
    run()
