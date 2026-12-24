"""S3 차이의 원인 가설 시험: 저장된 선택과 어느 조건식이 맞나 + 단계별 비교."""
import json, pandas as pd, numpy as np, pathlib
import recalc_indep as r
B = r.B; m1, jn, m5 = r.load(); F = pd.read_json(B/'results/verify/recalc_features.json', dtype={'d': str}, convert_dates=False)
w = m1[m1.m < 3].pivot(index=['d', 'symbol'], columns='m', values=['o', 'h', 'l', 'c']); F = F.join(w.set_axis([f'{a}{b}' for a, b in w.columns], axis=1), on=['d', 's'])
p0 = pd.read_csv(B/'results/picks.csv'); O = {(d, s): set(g.ticker) for (d, s), g in p0.groupby(['entry', 'shape'])}
hi = F[['h0', 'h1', 'h2']].max(axis=1); lo = F[['l0', 'l1', 'l2']].min(axis=1); q = (F.c2-lo)/(hi-lo)
inc = (F.c0 < F.c1) & (F.c1 < F.c2)
H = {'BRIEF': inc & (q >= .8), '+첫봉 양봉 c0>o0': inc & (q >= .8) & (F.c0 > F.o0), '+c0>=o0': inc & (q >= .8) & (F.c0 >= F.o0),
     '+시가위 so>0': inc & (q >= .8) & (F.so > 0), '+봉 셋 양봉': inc & (q >= .8) & (F.c0 > F.o0) & (F.c1 > F.o1) & (F.c2 > F.o2)}
for k, c in H.items():
    n = 0
    for d in F.d.unique():
        g = F[c & (F.d == d)].sort_values(['so', 's'], ascending=[False, True]).s[:3]
        n += set(g) != O.get((d, 'S3'), set())
    print(k, '선택 다른 날', n)
for t in (('2026-08-05', 'GILD'), ('2026-11-25', 'META'), ('2026-08-21', 'LITE')):
    print(F[(F.d == t[0]) & (F.s == t[1])][['d', 's', 'o0', 'c0', 'c1', 'c2', 'so']].to_string(header=False), 'q', q[(F.d == t[0]) & (F.s == t[1])].round(3).tolist())
