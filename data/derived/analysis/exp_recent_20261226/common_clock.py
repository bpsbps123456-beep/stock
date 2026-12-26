"""Opus 5.6 검토 후 첫 거래 가능 시가와 한국 오전 11시 가격을 구분한다."""
from followup import check_extra, manifest, R, F, read, Switch, np, pd, save, cum, dd
from trend import decide
import sys

LOCK = R/'common_manifest.json'
SOURCE = R/'eleven.csv'


def snapshot():
    check_extra()
    print(manifest.sha12(manifest.verify(F.parent/'inputs_manifest.json')))
    print(manifest.sha12(manifest.verify(R/'source_manifest.json')))
    sys.path.insert(0, str(F.parent/'code'))
    import engine
    tape = engine.TAPES['SOXL']
    p = read(R/'sessions.csv')
    at = pd.to_datetime(p.day+' 11:00').dt.tz_localize('Asia/Seoul').astype('datetime64[ns, Asia/Seoul]').astype('int64').to_numpy()
    valid = tape.available
    i = valid[np.searchsorted(tape.t[valid], at)]
    assert (tape.t[i] >= at).all() and (tape.t[i] <= p.pm_t).all()
    assert (tape.t[i] >= p.first_t).all()
    x = pd.DataFrame({'day':p.day, 'eleven_t':tape.t[i], 'eleven':tape.o[i], 'late_min':(tape.t[i]-at)//60_000_000_000})
    raw = x.to_csv(index=False, lineterminator='\n').encode()
    if SOURCE.exists():
        assert SOURCE.read_bytes() == raw
    else:
        assert not LOCK.exists()
        SOURCE.write_bytes(raw)
    if not LOCK.exists():
        manifest.write(LOCK, [R/'extra_manifest.json',R/'source_manifest.json',SOURCE],
                       provider='24세대 SOXL SIP 분봉에서 한국 11시 이후 첫 가용 봉 시가')
    print(x.groupby('late_min').size())


def run():
    check_extra()
    print(manifest.sha12(manifest.verify(LOCK)))
    p, h = read(R/'sessions.csv'), read(SOURCE)
    s = Switch('lag1')
    d = s.d
    np.testing.assert_array_equal(p.day, d)
    np.testing.assert_array_equal(h.day, d)
    assert (h.eleven_t.to_numpy() > s.t.to_numpy()).all()
    assert (h.eleven_t <= p.pm_t).all()
    same = (h.eleven_t == p.first_t)
    np.testing.assert_allclose(p.loc[same,'first'], h.loc[same,'eleven'], rtol=1e-12)
    on = dict(s.signals())['10_50_loss']
    w = np.column_stack([~on,on]).astype(float)
    cap = s.simulate(w, True, exposure=True)
    rest = s.simulate(w*[1,0])[0]
    mid = (d >= '2026-12-10') & (d <= '2026-12-18')
    masks = {'jul':d>='2026-07','jul_oct':d<'2026-11','q4':d>='2026-10','recent':d>='2026-11',
             'nov':d.str.startswith('2026-11'), 'dec':d>='2026-12', 'run':d>='2026-12-10',
             'mid':mid,'late':d>='2026-12-21'}
    out = []
    day = pd.DataFrame(dict(signal=on, delay=h.late_min.to_numpy()),index=d)
    day.index.name = 'day'
    for name, first in [('available',p['first'].to_numpy()),('eleven',h.eleven.to_numpy())]:
        legs = p.ten.to_numpy()[:,None]/np.column_stack([first,p.open.to_numpy()])-1
        z = np.mean([decide(on,legs,k) for k in (5,10,20,40)],axis=0)
        up = p.pm.to_numpy()>first
        returns = {'start':rest+cap*legs[:,0], 'half':rest+cap*legs.mean(1),
                   'adaptive':rest+cap*(z*legs).sum(1),
                   'up':rest+cap*(np.where(up,p.ten,p.pm_1)/first-1)}
        day[name+'_up_at_pm'] = up
        for key, r in returns.items():
            day[name+'_'+key] = r
            for span, mask in masks.items():
                out.append([name,key,span,mask.sum(),(on&mask).sum(),cum(r[mask]),dd(r[mask])])
    assert same[d>='2026-12-10'].all()
    for key in ('start','up','half'):
        np.testing.assert_allclose(day.loc[d>='2026-12-10','available_'+key],
                                   day.loc[d>='2026-12-10','eleven_'+key], atol=1e-11)
    rows = pd.DataFrame(out,columns=['start','rule','window','days','n','ret','dd'])
    print(rows.pivot(index=['start','rule'],columns='window',values='ret').round(3).to_string())
    print(day.loc[on&(d>='2026-11')].round(4).to_string())
    save(rows,'common_summary')
    save(day,'common_daily')


if __name__ == '__main__':
    if '--snapshot' in sys.argv:
        snapshot()
    run()
