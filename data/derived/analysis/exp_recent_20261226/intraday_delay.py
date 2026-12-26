"""실험 탭의 원본 분봉에서 17시 판정의 지연 및 보유 중 저가를 점검한다."""
from followup import check_extra, Switch, R, read, save, cum, dd, np, pd, manifest

MINUTE = 60_000_000_000


def run():
    check_extra()
    print(manifest.sha12(manifest.verify(R/'replay_manifest.json')))
    base = pd.read_parquet(R.parents[1]/'desk/experiments/soxs_flow/base.parquet')
    tape = base[(base.symbol == 'SOXL') & base.ok].sort_values('t')
    t, price, low = (tape[k].to_numpy() for k in ('t', 'o', 'l'))
    assert (np.diff(t)>0).all()
    lab = Switch('lag1')
    on = dict(lab.signals())['10_50_loss']
    w = np.column_stack([~on, on]).astype(float)
    cap = lab.simulate(w, True, exposure=True)
    rest = lab.simulate(w * [1, 0])[0]
    p = read(R/'sessions.csv')
    np.testing.assert_array_equal(lab.d, p.day)
    details = []
    for i in np.flatnonzero(lab.d >= '2026-10'):
        day = p.iloc[i]
        a, b, c, e, z = t.searchsorted([day.first_t, day.pm_t, day.pm_t+MINUTE,
                                        day.pm_t+17*MINUTE, day.ten_t])
        assert a < b < c < e < z
        assert (t[[a,b,z]] == np.array([day.first_t,day.pm_t,day.ten_t])).all()
        np.testing.assert_allclose(price[[a,b,c,z]], [day['first'],day.pm,day.pm_1,day.ten], rtol=1e-11)
        row = dict(day=day.day, on=on[i], cap=cap[i], by_pm=price[b]/price[a]-1,
                   fast_min=(t[c]-t[b])/MINUTE, delay_min=(t[e]-t[b])/MINUTE)
        for key, at in [('all', z), ('fast', c), ('delay', e)]:
            stop = z if price[b] > price[a] else at
            row[key] = rest[i] + cap[i] * (price[stop]/price[a]-1)
            row[key+'_low'] = min(low[a:stop].min(),price[stop])/price[a]-1 if cap[i] == 1 else np.nan
        details.append(row)
    detail = pd.DataFrame(details).set_index('day')
    rows = []
    for label, a, b in [('q4','10','12-24'), ('recent','11','12-24'), ('dec','12','12-24'),
                        ('mid','12-10','12-18'), ('late','12-21','12-24')]:
        x = detail.loc['2026-'+a:'2026-'+b]
        for key in ('all','fast','delay'):
            r = x[key].to_numpy()
            prior = np.r_[1., np.cumprod(1+r)[:-1]]
            # 일별 종가 고점만 사용하며 종일 노출이 다른 날은 포함하지 않는다.
            fall = (1+x[key+'_low'])*prior/np.maximum.accumulate(prior)-1
            rows.append([label,key,cum(r),dd(r),fall.count(),fall.min()*100,fall.idxmin()])
    report = pd.DataFrame(rows,columns=['period','rule','ret','dd','full','low_pct','date'])
    save(detail, 'intraday_delay_daily')
    save(report, 'intraday_delay_results')
    print(report.round(3).to_string(index=False))
    print(detail.loc[detail.on & (detail.index>='2026-11')].round(4).to_string())


if __name__ == '__main__':
    run()
