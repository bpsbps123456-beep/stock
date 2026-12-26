"""첫 가용 가격, 한국 17시의 방향과 이후 수익의 관계. 설계는 INTRADAY.md."""
from itertools import combinations, groupby
from followup import check_extra, Switch, R, read, save, cum, dd, np, pd

TARGET = '10_50_loss'
WIDTHS = (5, 10, 20, 40)


def streak(bits):
    return max((len(list(g)) for k, g in groupby(bits) if k), default=0)


def placement(dates, flags, first_ten):
    # 연승 검사는 연속 전환 구간 안에서 수익 부호만 뒤섞는다.
    idx = dates >= '2026-12-10'
    assert flags[TARGET][idx].all()
    bits = first_ten[idx] > 0
    paths = []
    for wins in combinations(range(len(bits)), int(bits.sum())):
        v = np.zeros(len(bits), bool)
        v[list(wins)] = True
        paths.append([''.join('+' if k else '-' for k in v), streak(v), np.array_equal(v, bits)])
    out = pd.DataFrame(paths, columns=['signs', 'max_streak', 'actual'])
    assert out.actual.sum() == 1
    print('streak', streak(bits), (out.max_streak >= streak(bits)).sum(), '/', len(out))
    save(out, 'intraday_streak')

    # 신호 수와 월별 장세를 유지한다. 점수는 월평균을 넘는 전환일 로그수익의 합이다.
    keys = list(flags)
    x = np.column_stack(list(flags.values())).astype(float)
    target = keys.index(TARGET)
    by_month = {}
    for month in ['11', '12']:
        m = dates.str.startswith('2026-' + month)
        r = np.log1p(first_ten[m])
        by_month[month] = np.array([np.roll(x[m], i, axis=0).T @ (r - r.mean()) * 100
                                    for i in range(len(r))])
        np.testing.assert_allclose(by_month[month].mean(axis=0), 0, atol=1e-11)
    nov, dec = by_month.values()
    rows = []
    for label, table in [('nov', nov[:, None, :]), ('dec', dec[None, :, :]),
                         ('recent', nov[:, None, :] + dec[None, :, :])]:
        actual = table[0, 0, target]
        maxima = table.max(axis=2)
        for i, j in np.ndindex(table.shape[:2]):
            a = table[i, j]
            rows.append([label, i, j, a[target], a.max(), keys[int(np.argmax(a))]])
        print(label, 'target, maximum', actual, maxima[0, 0], 'at least target (same / any), at least max, all',
              (table[:, :, target] >= actual-1e-10).sum(), (maxima >= actual-1e-10).sum(),
              (maxima >= maxima[0, 0]-1e-10).sum(), maxima.size)
    save(pd.DataFrame(rows, columns=['span', 'nov_shift', 'dec_shift', 'target', 'best', 'key']),
         'intraday_rotation')


def adapt(on, up, tail, width):
    y = np.zeros(len(on))
    for i in range(len(y)):
        past = slice(max(0, i-width), i)
        mask = on[past] & (up[past] == up[i])
        y[i] = np.log1p(tail[past][mask]).sum() > 1e-12
    return y


def run():
    check_extra()
    lab = Switch('lag1')
    d = lab.d
    p = read(R/'sessions.csv').set_index('day')
    np.testing.assert_array_equal(p.index, d)
    assert (lab.t.to_numpy() < p.first_t.to_numpy()).all()
    # 9월 초 7일에는 첫 가격 자체가 17시 이후다. 두 가격이 같아야 하며 비상승에 포함한다.
    coincident = p.first_t == p.pm_t
    np.testing.assert_array_equal(p.loc[coincident, 'first'], p.loc[coincident, 'pm'])
    assert (p.first_t <= p.pm_t).all() and (p.pm_t < p.open_t).all()
    assert (p.open_t < p.ten_t).all() and (p.ten_t.to_numpy()[:-1] < lab.t.to_numpy()[1:]).all()
    flags = dict(lab.signals())
    assert len(flags) == 60
    on = flags[TARGET]
    w = np.column_stack([~on, on]).astype(float)
    cap = lab.simulate(w, True, exposure=True)
    rest, turnover = lab.simulate(w * [1, 0])[:2]
    first, first1, pm, trade, end, end1 = p[['first', 'first_1', 'pm', 'pm_1', 'ten', 'ten_1']].to_numpy().T
    assert np.isfinite(p).all().all() and p.min().min() > 0
    up = pm > first
    tail, tail1 = end / trade - 1, end1 / trade - 1
    placement(d, flags, end / first - 1)
    picks = {'all': np.ones(len(d)), 'none': np.zeros(len(d)),
             'up': up.astype(float), 'down': (~up).astype(float)}
    for width in WIDTHS:
        q = picks[str(width)] = adapt(on, up, tail, width)
        # 판정 시점 이후 수익을 바꿔도 그날 판단까지 바뀌지 않아야 한다.
        for i in np.flatnonzero(on):
            alt = tail.copy()
            alt[i:] = np.where(alt[i:] > 0, -.95, 2.)
            assert adapt(on, up, alt, width)[i] == q[i]
    picks['adaptive'] = np.mean([picks[str(k)] for k in WIDTHS], axis=0)
    # 결과를 본 뒤 추가한 고정 대조. 상승일 수가 몇 개인지 사전에 모를 때 비교한다.
    picks['half'] = np.full(len(d), .5)
    spans = {'jul': d >= '2026-07', 'jul_oct': d < '2026-11', 'q4': d >= '2026-10',
             'recent': d >= '2026-11', 'nov': d.str.startswith('2026-11'), 'dec': d >= '2026-12',
             'mid': (d >= '2026-12-10') & (d <= '2026-12-18'), 'late': d >= '2026-12-21'}
    daily = pd.DataFrame(dict(on=on, coincident=coincident.to_numpy(), cap=cap, base=rest, by_pm=pm/first-1, up=up, to_trade=trade/first-1,
                             tail=tail, **{'share_'+k: v for k, v in picks.items()}), index=d)
    daily.index.name = 'day'
    stats, splits, placebo = [], [], []
    for label, mask in spans.items():
        for state in (True, False):
            m = mask & on & (up == state)
            splits.append([label, state, m.sum(), int((tail[m] > 0).sum()),
                           tail[m].mean()*100 if m.any() else np.nan, cum(tail[m])])
    for start in ('first', 'wait'):
        early = start == 'first'
        leg = trade/first if early else np.ones(len(d))
        leg1 = trade/first1 if early else np.ones(len(d))
        for name, q in picks.items():
            r = rest + cap * (leg * (1 + q*tail) - 1)
            delayed = rest + cap * (leg1 * (1 + q*tail1) - 1)
            turns = turnover + 2*cap*(1 if early else q)
            daily[start+'_'+name] = r
            for label, mask in spans.items():
                m = mask & on
                fixed = q[m].mean() if m.any() else 0
                same = rest + cap * (leg * (1 + fixed*tail) - 1)
                stats.append([label, start, name, m.sum(), fixed, cum(r[mask]), dd(r[mask]),
                              cum(same[mask]), cum(r[mask])-cum(same[mask]), cum(delayed[mask]),
                              cum((r - turns*.001)[mask]), cum((r - turns*.0025)[mask])])
        # 같은 개수의 날을 고를 수 있는 모든 조합을 비교한다. 재선정 확률 검정으로 쓰지 않는다.
        for label in ('recent', 'dec', 'mid', 'late'):
            mask = spans[label]
            ids = np.flatnonzero(on & mask)
            n = int(up[ids].sum())
            actual = cum(daily.loc[mask, start+'_up'])
            alts = []
            for chosen in combinations(ids, n):
                v = daily[start+'_none'].to_numpy().copy()
                v[list(chosen)] = daily[start+'_all'].to_numpy()[list(chosen)]
                alts.append(cum(v[mask]))
            center = float(np.median(alts))
            assert np.isclose(actual, alts, atol=1e-9, rtol=0).any()
            placebo.append([label, start, len(ids), n, actual, center,
                            int((np.asarray(alts) >= actual-1e-9).sum()), len(alts)])
    np.testing.assert_allclose(daily.first_all, rest + cap*(end/first-1), atol=1e-12)
    np.testing.assert_allclose(daily.wait_none, rest, atol=1e-12)
    for start in ('first', 'wait'):
        np.testing.assert_allclose(daily[start+'_up'] + daily[start+'_down'],
                                   daily[start+'_all'] + daily[start+'_none'], atol=1e-12)
    table = pd.DataFrame(stats, columns=['span', 'start', 'rule', 'n', 'fraction', 'ret', 'dd',
                                         'same', 'timing', 'lag', 'cost10', 'cost25'])
    cond = pd.DataFrame(splits, columns=['span', 'up', 'days', 'wins', 'tail_mean', 'tail_compound'])
    control = pd.DataFrame(placebo, columns=['span','start','days','count','actual','median','ge','total'])
    save(control, 'intraday_matched')
    print(control.round(3).to_string(index=False))
    save(daily, 'intraday_daily')
    save(table, 'intraday_results')
    save(cond, 'intraday_groups')
    print(table.pivot(index=['start','rule'], columns='span', values='ret').round(2).to_string())
    print(table[table.span.isin(['dec','recent']) & table.rule.isin(['up','all','adaptive'])].round(3).to_string(index=False))
    print(cond.round(3).to_string(index=False))
    print(daily.loc[on & spans['recent'], ['by_pm','to_trade','tail','first_all','first_up','wait_up']].round(4).to_string())


if __name__ == '__main__':
    run()
