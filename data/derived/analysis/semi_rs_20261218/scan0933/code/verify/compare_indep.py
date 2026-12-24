import json, pathlib, numpy as np, pandas as pd
B = pathlib.Path(__file__).resolve().parents[2]; J = json.load(open(B/'results/verify/recalc_indep.json', encoding='utf-8'))
D = pd.DataFrame(J['daily']); E = pd.DataFrame(J['ew'])
d0 = pd.read_csv(B/'results/daily.csv', index_col=0); e0 = pd.read_csv(B/'results/daily_ew.csv', index_col=0); p0 = pd.read_csv(B/'results/picks.csv')
d0 = d0[[c for c in d0 if not c.startswith('S3x|')]]; p0 = p0[p0['shape'] != 'S3x']   # S3x는 설명용(1차 계산 정의)
print('열 비교', d0.shape, D.shape, list(d0.columns)[:7], list(e0.columns)[:7]); print(p0.head(3)); print(p0.columns.tolist(), len(p0))
print('날짜차', set(d0.index) ^ set(D.index)); print('열차', sorted(set(d0.columns) ^ set(D.columns))[:20], len(set(d0.columns) ^ set(D.columns)))
mp = lambda c: c.replace('|1000', '|2400').replace('|close', '|CLOSE').replace('|next', '|NEXT')
D.columns = [mp(c) for c in D]; E.columns = [mp(c) for c in E]; D = D[d0.columns]; E = E[e0.columns]
for nm, a, b in (('daily', D, d0), ('ew', E, e0)):
    x = (a-b).abs(); bad = x > 1e-6
    print(nm, '칸', x.size, '다름', int(bad.sum().sum()), '최대', x.max().max(), 'NaN', int(b.isna().sum().sum()))
    print(bad.T.groupby(lambda c: c.split('|')[-1]).sum().T.sum().to_dict())
    if nm == 'daily': print(bad.T.groupby(lambda c: c.split('|')[0]).sum().T.sum().to_dict())
    print('날짜별', bad.sum(axis=1)[lambda s: s > 0].sort_values(ascending=False).head(15).to_dict(), '다른 날', int(bad.any(axis=1).sum()))
P = J['picks']; n = 0
for (d, s), g in p0.sort_values('rank').groupby(['entry', 'shape']):
    if set(g.ticker) != set(P[d][s]): n += 1; print('선택차', d, s, 'orig', list(g.ticker), 'mine', P[d][s])
got = set(zip(p0.entry, p0['shape'])); print('원본 없음', [(d, s, P[d][s]) for d in P for s in P[d] if (d, s) not in got and P[d][s]][:10]); print('선택차', n)
