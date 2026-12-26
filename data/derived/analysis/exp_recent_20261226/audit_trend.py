"""29·30세대 검산. 원자료에서 신호 60개를 다시 만들어 순환 위치 전부를 대조한다."""
from csv import DictReader
from itertools import combinations, product
from math import fsum, log, prod, isclose
from bisect import bisect_right

from followup import check_extra, R, F


def rows(path):
    with path.open(encoding='utf-8-sig') as handle:
        return list(DictReader(handle))


def run():
    check_extra()
    trades = sorted((q for q in rows(F/'trades.csv') if q['case']=='lag1' and q['world']=='S'),
                    key=lambda q: (int(q['exit']), int(q['entry']), q['rule']))
    closes = rows(F/'closes.csv')
    ix = {q['']: i for i,q in enumerate(closes)}
    p = rows(R/'sessions.csv')
    dates = [q['day'] for q in p]
    sets = list(product([10,15,20,30],[35,40,45,50,55],['any','ma','loss']))
    ind = sets.index((10,50,'loss'))
    flags = []
    for day in dates:
        i = ix[day]
        t = int(closes[i-1]['close_ns'])
        rs = [float(q['sold'])/float(q['paid'])-1 for q in trades if int(q['exit'])<=t]
        ma = float(closes[i-1]['SOXX'])*10 >= fsum(float(q['SOXX']) for q in closes[i-10:i])
        keep = [len(rs)>=n and 100*sum(v>0 for v in rs[-n:])<=n*pct and
                (g=='any' or (g=='ma' and ma) or (g=='loss' and fsum(rs[-10:])<=0))
                for n,pct,g in sets]
        flags.append(keep)
    x = rows(R/'trend_daily.csv')
    y = rows(R/'intraday_daily.csv')
    assert [q['day'] for q in x] == dates == [q['day'] for q in y]
    active = [f[ind] for f in flags]
    assert active == [q['on']=='True' for q in x] == [q['on']=='True' for q in y]
    # 실제 들어간 과거 S 거래 중 경계를 넘긴 지표 수를 직접 센다.
    edges = [int(z['t']) for z in rows(R/'marks.csv')]
    taken = []
    for q in sorted(trades,key=lambda u:int(u['plan'])):
        j = bisect_right(edges,int(q['entry']))-1
        if active[j] or any(z['rule']==q['rule'] and int(z['exit'])>int(q['plan']) for z in taken):
            continue
        taken.append(q)
    for i, q in enumerate(x):
        busy = {z['rule'] for z in taken if int(z['entry'])<edges[i]<int(z['exit'])}
        expected = (6-len(busy))/6 if active[i] else 0
        assert isclose(float(q['available']),expected,abs_tol=1e-10)
        assert isclose(float(y[i]['cap']),expected,abs_tol=1e-10)
    # 11월 및 12월 목표 날짜 대신 수익률을 반대로 회전한다.
    rotated = {}
    for month in ('11','12'):
        a = [i for i,d in enumerate(dates) if d.startswith('2026-'+month)]
        logs = [100*log(float(p[i]['ten'])/float(p[i]['first'])) for i in a]
        avg = fsum(logs)/len(a)
        rotated[month] = [[fsum(logs[(k+j)%len(a)]-avg for k,i in enumerate(a) if flags[i][col])
                          for col in range(len(sets))] for j in range(len(a))]
    positions = rows(R/'intraday_rotation.csv')
    for q in positions:
        z = [0.]*len(sets)
        if q['span']!='dec':
            z = rotated['11'][int(q['nov_shift'])]
        if q['span']!='nov':
            z = [v+w for v,w in zip(z,rotated['12'][int(q['dec_shift'])])]
        assert isclose(z[ind],float(q['target']),abs_tol=1e-7)
        assert isclose(max(z),float(q['best']),abs_tol=1e-7)
    for label in ['nov','dec','recent']:
        t = [q for q in positions if q['span']==label]
        target = float(t[0]['target'])
        print(label, 'total / same / any / unique dec positions',len(t),
              sum(float(q['target'])>=target-1e-8 for q in t),
              sum(float(q['best'])>=target-1e-8 for q in t),
              len({q['dec_shift'] for q in t if float(q['target'])>=target-1e-8}))
    # 12월 12일 중 7일의 단순합과 실제 계좌 복리 순위를 따로 구한다.
    dec = [i for i,d in enumerate(dates) if d>='2026-12' and active[i]]
    kept = [i for i in dec if float(p[i]['pm'])>float(p[i]['first'])]
    def sums(chosen):
        return fsum(float(p[i]['ten'])/float(p[i]['pm_1'])-1 for i in chosen)
    def nav(chosen):
        return prod(1+float(y[i]['first_all' if i in chosen else 'first_none']) for i in dec)
    choices = list(combinations(dec,len(kept)))
    print('sum / account / total',sum(sums(a)>=sums(kept)-1e-10 for a in choices),
          sum(nav(a)>=nav(kept)-1e-10 for a in choices),len(choices))
    for start in ('2026-12-10','2026-12-21','2026-12-01'):
        for exclude in ('', '2026-12-03', '2026-12-22'):
            if exclude and exclude<start:
                continue
            a = [q for q in x if q['day']>=start and q['day']!=exclude]
            print(start,exclude,'adaptive / half / first',
                  *[round(100*(prod(1+float(q[k]) for q in a)-1),4) for k in ['adaptive','half','first']])
    # 앞 거래일 오후 손실이 첫 단서였다는 해석을 인접한 전환일 쌍으로 점검한다.
    for label, start, end in [('earlier','2026-07','2026-11'),('recent','2026-11','2027'),('dec','2026-12','2027')]:
        for sign in (True,False):
            ids = [i for i in range(1,len(p)) if start<=dates[i-1] and dates[i]<end and active[i-1]
                   and active[i] and (float(y[i-1]['tail'])>0)==sign]
            a = [float(x[i]['first10']) for i in ids]
            if a:
                print(label,'prev tail positive',sign,'next full n / wins / mean',len(a),sum(v>0 for v in a),
                      round(100*fsum(a)/len(a),3),[dates[i] for i in ids] if label=='dec' else '')


if __name__ == '__main__':
    run()
