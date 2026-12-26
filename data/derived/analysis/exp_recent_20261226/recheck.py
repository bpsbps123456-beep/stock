"""Opus 5.6 지적 재검산. 새 후보 선택 없이 정한 두 후보와 기존 비교군만 채점."""
from stress import calendar
from followup import *


def gates(d, grid, base):
    x = review(d, {**grid, 'base':base}, 'base').drop(index='base')
    k = d < '2026-11'
    pre = cum(frame(d,grid).to_numpy()[k])
    return x['pass'], x['pass'] & (pre > cum(base[0,k])+1e-8)


def bias(d, grid, base, name, keys, gen):
    lines = []
    x = frame(d, grid)
    for start in ('2026-07','2026-11'):
        for relative in (False,True):
            y = x.sub(base[0],axis=0) if relative else x
            y = y.loc[start:]
            # 기준과 수익이 동일하거나 매일 같은 초과 수익인 경로에는 샤프가 정의되지 않는다.
            y = y.loc[:,y.std()>1e-12]
            for k in keys:
                if k not in y:
                    continue
                label = 'excess' if relative else 'raw'
                line = overfit.report_line(y.to_numpy(),y.columns.get_loc(k),gen)
                lines.append(f'{name} {start} {label} {k} {line}')
    return lines


def main():
    check_extra()
    s=Switch('lag1')
    orig=s.original()
    grid=s.grid()
    old=timed(s)
    combined={**grid,**old}
    d,base,early=accel()
    nas={**early,**weighting()}
    for dates,cells,b in [(s.d,combined,orig['hold']),(d,nas,base['tab'])]:
        before,after=gates(dates,cells,b)
        print(len(cells),list(before[before].index),list(after[after].index))
        assert not after.any()
    names=['10_first_ten_100','10_open_ten_100']
    recent=s.d>='2026-11'
    f=old[names[0]][0,recent]
    h=orig['hold'][0,recent]
    remove=np.argsort(f-h)[-4:]
    print('ex4',s.d[recent][remove].tolist(),cum(np.delete(f,remove))-cum(np.delete(h,remove)))
    flags=dict(s.signals())
    active=flags['10_50_loss']
    print('days',sum(active & ~recent),sum(active & recent))
    print('relative to rest',[[100*((1+cum(old[k][0,mask])/100)/(1+cum(grid['10_50_loss_rest'][0,mask])/100)-1)
                                for mask in [~recent,recent]] for k in names])
    assert np.array_equal(active,flags['10_55_loss'])
    lines=bias(s.d,combined,orig['hold'],'combined',names,27)
    lines+=bias(d,nas,base['tab'],'accel',['7_any_0'],12)
    full=timed(s,flags)
    assert len(full)==1440
    for k,v in old.items():
        n,tail=k.split('_',1)
        signal={'10':'10_50_loss','20':'20_45_any','30':'30_45_any'}[n]
        np.testing.assert_allclose(full[signal+'_'+tail],v,atol=1e-12)
    lines+=bias(s.d,full,orig['hold'],'full',['10_50_loss_first_ten_100','10_50_loss_open_ten_100'],28)
    (R/'recheck_overfit.txt').write_bytes(('\n'.join(lines)+'\n').encode())
    print(*lines,sep='\n')
    fixed,rolling=[],[]
    for case,lab in [('lag1',s),('shown',Switch('shown'))]:
        signals=dict(lab.signals())
        paths=full if case=='lag1' else timed(lab,signals)
        target=lab.original(check=False)['hold'][0]
        fixed.extend(walk(lab.d,paths,target,case)[0])
        z=calendar(lab,paths,signals)
        z['case']=case
        rolling.append(z)
        print(case,z.groupby('window')[['recent','nov','dec','dd']].agg(['mean','min']).round(2).to_string())
    save(pd.DataFrame(fixed,columns=['case','from','through','test','until','chosen','ret','base','dd']),'recheck_fixed')
    save(pd.concat(rolling,ignore_index=True),'recheck_rolling')

if __name__=='__main__':
    main()
