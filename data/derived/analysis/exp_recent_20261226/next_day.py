"""사후에 본 오후 연속성의 기여를 전 거래일 확정 정보로 재생한다."""
from itertools import combinations
from followup import check_extra, manifest, Switch, R, read, np, pd, save, cum, dd
from common_clock import LOCK, SOURCE
from evaluate import overfit, walk

TARGET = '10_50_loss'
WIDTHS = (1,5,10,20,40)


def gate(active, outcome, width):
    # 현재 날짜에는 이전 거래일까지의 배열만 남아 있다. 비전환일마다 기록을 비운다.
    history = []
    use = np.ones(len(active))
    for i, signal in enumerate(active):
        if not signal:
            history = []
            continue
        if history:
            use[i] = float(np.prod(history[-width:]) > 1+1e-12)
        history.append(1+outcome[i])
    return use


def parts(s, active):
    w = np.column_stack([~active,active]).astype(float)
    cap = s.simulate(w, True, exposure=True)
    rest, turn = s.simulate(w*[1,0])[:2]
    return rest, cap, turn


def run():
    check_extra()
    print(manifest.sha12(manifest.verify(LOCK)))
    p, clock = read(R/'sessions.csv'), read(SOURCE)
    s = Switch('lag1')
    d = s.d
    np.testing.assert_array_equal(d, p.day)
    np.testing.assert_array_equal(d, clock.day)
    assert (p.ten_t.to_numpy()[:-1] < s.t.to_numpy()[1:]).all()
    assert (s.t.to_numpy() < p.first_t.to_numpy()).all()
    f = dict(s.signals())
    on = f[TARGET]
    rest,cap,turn = parts(s,on)
    tail = (p.ten/p.pm_1-1).to_numpy()
    full = (p.ten/p['first']-1).to_numpy()
    late = (p.ten_1/p.first_1-1).to_numpy()
    eleven = (p.ten/clock.eleven-1).to_numpy()
    choices = {'always':np.ones(len(d))}
    for w in WIDTHS:
        z = choices[str(w)] = gate(on,tail,w)
        for i in np.flatnonzero(on):
            alt = tail.copy()
            alt[i:] = np.where(alt[i:]>0, -.5, 1.)
            assert gate(on,alt,w)[i] == z[i]
    choices['long_mix'] = np.mean([choices[str(w)] for w in WIDTHS[1:]],axis=0)
    choices['all_mix'] = np.mean([choices[str(w)] for w in WIDTHS],axis=0)
    choices['full_prev'] = gate(on,full,1)
    choices['any_prev'] = gate(np.ones_like(on),tail,1)
    np.testing.assert_array_equal(choices['1']==0,
        on & np.r_[False, on[:-1] & (tail[:-1]<=0)])
    daily = pd.DataFrame(dict(on=on,cap=cap,rest=rest,tail=tail,full=full,
                              skip=(choices['1']==0)),index=d)
    daily.index.name='day'
    masks={'jul':d>='2026-07','jul_oct':d<'2026-11','q4':d>='2026-10','recent':d>='2026-11',
           'nov':d.str.startswith('2026-11'),'dec':d>='2026-12','run':d>='2026-12-10','late':d>='2026-12-21'}
    table = []
    for name,z in choices.items():
        r = rest+cap*full*z
        daily[name] = r
        daily['use_'+name] = z
        # 전체 수익으로 전날을 판단하는 대조군만 정의에 맞춰 신호도 바꾼다.
        alt_clock = gate(on,eleven,1) if name=='full_prev' else z
        rt = rest+cap*eleven*alt_clock
        lag = rest+cap*late*z
        volume = turn+2*cap*z
        for span,m in masks.items():
            trim = m&(d!='2026-12-22')
            table.append([span,name,m.sum(),on[m].sum(),(1-z[on&m]).sum(),cum(r[m]),dd(r[m]),cum(r[trim]),
                          cum(rt[m]),cum(lag[m]),cum((r-.001*volume)[m]),cum((r-.0025*volume)[m])])
    out = pd.DataFrame(table,columns=['span','method','days','signals','skips','ret','dd','ex22','eleven',
                                       'lag','cost10','cost25'])
    print(out.pivot(index='method',columns='span',values='ret').round(3).to_string())
    print(out[(out.method.isin(['always','1'])) & (out.span.isin(['dec','recent','jul_oct','late']))].round(3).to_string(index=False))
    print(daily.loc[daily.skip,['cap','full','always','1']].round(4))
    # 사용자 연구 원칙에 따른 전방 비교. 값이 알려지기 전 마지막 하루는 고르는 데 쓰지 않는다.
    paths = {name:np.array([daily[name].to_numpy()]) for name in choices}
    fixed_test,roll_test = walk(d,paths,paths['always'][0],'next_day')
    a = pd.DataFrame(fixed_test,columns=['test','from','to','start','end','chosen','ret','base','dd'])
    b = pd.DataFrame(roll_test,columns=['test','width','offset','recent','nov','dec','dd'])
    print(a.round(3).to_string(index=False))
    print(b.groupby('width')[['recent','dec']].agg(['mean','min']).round(3).to_string())
    save(a,'next_day_fixed')
    save(b,'next_day_rolling')
    raw, excess = {}, {}
    variants = []
    for key, active in f.items():
        base, available, _ = parts(s,active)
        fixed = base+available*full
        skip = gate(active,tail,1)==0
        test = np.where(skip,base,fixed)
        raw[key+'_fixed'], raw[key] = fixed, test
        excess[key] = test-fixed
        for span,m in masks.items():
            sig = '|'.join(d[m&skip])
            variants.append([span,key,sig,skip[m].sum(),cum(fixed[m]),cum(test[m]),cum(test[m])-cum(fixed[m])])
    for name in choices:
        if name not in ('always','1'):
            raw[name] = daily[name].to_numpy()
            excess[name] = raw[name]-daily['always'].to_numpy()
    assert len(raw)==128 and len(excess)==68
    lines = []
    for label,grid in [('raw',raw), ('paired',excess)]:
        for date in ('2026-07','2026-11'):
            part = pd.DataFrame(grid,index=d).loc[date:]
            v = part.loc[:,part.std()>1e-12]
            k = v.columns.get_loc(TARGET)
            x = v.to_numpy()
            if overfit.effective_trials(x)>1:
                note = overfit.report_line(x,k,31)
            else:
                note = 'PBO {:.0%} · 유효 시행 1/{} · DSR 미정 · 31세대'.format(overfit.cscv_pbo(x)['pbo'],x.shape[1])
                if overfit.effective_trials(x,.95)>1:
                    note += ' · 상관 0.95 민감도 ' + overfit.report_line(x,k,31,threshold=.95)
            lines.append(f'{label} {date} {note}')
    print(*lines,sep='\n')
    (R/'next_day_overfit.txt').write_bytes(('\n'.join(lines)+'\n').encode())
    wide = pd.DataFrame(variants,columns=['span','signal','dates','n','fixed','test','gap'])
    # 쉬는 날짜가 같아도 보유 몫이 다를 수 있어 동일 날짜 묶음의 격차 중앙값을 함께 낸다.
    for span,group in wide.groupby('span'):
        distinct = group.groupby('dates').gap.median()
        def sign_count(a):
            return int((a>1e-8).sum()), int((a< -1e-8).sum()), int((abs(a)<=1e-8).sum())
        print(span,'60 and groups (win,loss,tie)',sign_count(group.gap),sign_count(distinct))
    np.testing.assert_allclose(wide[wide.signal==TARGET].test, out[out.method=='1'].ret)
    # 첫날을 쉬지 않는 주 비교와 조건을 같게 한다. 한 구간에 떨어져 있는 날짜도 모두 포함한다.
    counters, blocks = [], []
    for span in ('recent','dec','run','late'):
        m = masks[span]
        eligible = np.flatnonzero(m & on & np.r_[False,on[:-1]])
        k = int(daily.skip[m].sum())
        actual = cum(daily['1'][m])
        a = []
        for omit in combinations(eligible,k):
            path = daily.always.to_numpy().copy()
            path[list(omit)] = rest[list(omit)]
            a.append(cum(path[m]))
        assert np.isclose(a,actual,atol=1e-10,rtol=0).any()
        # 12월에는 쉰 세 날이 붙어 있다. 서로 붙은 사흘만 옮기는 비교도 추가한다.
        for j in range(len(eligible)-k+1):
            ids = eligible[j:j+k]
            if not k or not (np.diff(ids)==1).all():
                continue
            b = daily.always.to_numpy().copy()
            b[ids] = rest[ids]
            score = cum(b[m])
            blocks.append([span,d[ids[0]],d[ids[-1]],score,score>=actual-1e-9])
        counters.append([span,len(eligible),k,actual,float(np.median(a)),
                         int((np.array(a)>=actual-1e-10).sum()),len(a)])
    comp = pd.DataFrame(counters,columns=['span','eligible','omitted','actual','median','ge','total'])
    print(comp.round(4).to_string(index=False))
    blocks = pd.DataFrame(blocks,columns=['span','first','last','ret','ge'])
    print(blocks.groupby('span')['ge'].agg(['sum','count']))
    save(blocks,'next_day_blocks')
    # Opus 검토 후 추가한 진단. 최초 오후 비상승의 다음 날을 연속 구간당 한 번만 센다.
    # 구간 종료일은 설명용으로만 쓴다. 원래 계좌에는 모든 날의 손익이 남는다.
    episodes = []
    starts = (daily.on & ~daily.on.shift(1,fill_value=False)).cumsum()
    for _, g in daily[daily.on].groupby(starts):
        weak = np.flatnonzero(g['tail'].to_numpy()<=0)
        first = int(weak[0]) if len(weak) else None
        test = first+1 if first is not None and first+1<len(g) else None
        hits = g.index[g.skip].tolist()
        assert (g.index[test] if test is not None else None) == (hits[0] if hits else None)
        episodes.append([g.index[0],g.index[-1],g.index[-1]==d[-1],len(g),
                         g.index[first] if first is not None else '',
                         g.index[test] if test is not None else '',
                         g.full.iloc[test]*100 if test is not None else np.nan,
                         len(hits),cum(g.always),cum(g['1'])])
    ep = pd.DataFrame(episodes,columns=['start','through','open_at_end','days','first_nonpositive',
                                        'test_day','next_full_pct','skips','fixed_pct','test_pct'])
    assert ep.days.sum()==on.sum() and ep.skips.sum()==daily.skip.sum()
    save(ep,'next_day_episodes')
    save(out,'next_day_summary')
    save(daily,'next_day_daily')
    save(comp,'next_day_matched')
    save(wide,'next_day_signals')


if __name__ == '__main__':
    run()
