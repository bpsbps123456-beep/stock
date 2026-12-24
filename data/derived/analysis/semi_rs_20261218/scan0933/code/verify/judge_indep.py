"""S3·S4 누적·판정·미래 정보 시험(독립 구현 기준)."""
import json, numpy as np, pandas as pd
import recalc_indep as r
B = r.B; J = json.load(open(B/'results/verify/recalc_indep.json', encoding='utf-8')); D = pd.DataFrame(J['daily']); E = pd.DataFrame(J['ew']); P = J['picks']
d0 = pd.read_csv(B/'results/daily.csv', index_col=0); e0 = pd.read_csv(B/'results/daily_ew.csv', index_col=0)
mp = lambda c: c.replace('|1000', '|2400').replace('|close', '|CLOSE').replace('|next', '|NEXT'); D.columns = map(mp, D); E.columns = map(mp, E)
W = dict(H2=('2026-07-01', '2026-12-22'), N2=('2026-11-02', '2026-12-22'), Q3=('2026-07-01', '2026-09-30'), Q4=('2026-10-01', '2026-12-22'))
cum = lambda x: ((1+x).prod()-1)*100
b = lambda X, sh, ex: X[[f'{sh}TP{t}|SL0|{ex}' for t in (1, 2, 3, 5)]].mean(axis=1)
out = {}
for ex in ('2400', 'CLOSE', 'NEXT'):
    for sh in ('S3', 'S4'):
        for nm, X, Y in (('독립', D, E), ('원본', d0, e0)):
            s, e = b(X, sh+'|', ex), b(Y, '', ex)
            q = {k: (round(cum(s[a:z]), 2), round(cum(s[a:z])-cum(e[a:z]), 2)) for k, (a, z) in W.items()}
            x = s-e; h = x.sort_values(ascending=False); n = x['2026-11-02':]
            sd = s.drop(h.index[:3]); ed = e.drop(h.index[:3]); i = n.idxmax(); sn = s['2026-11-02':].drop(i); en = e['2026-11-02':].drop(i)
            out[f'{sh} {ex} {nm}'] = q; print(sh, ex, nm, '(누적, EW대비)', q, '3일빼기', round(cum(sd)-cum(ed), 2), '합', round(x.drop(h.index[:3]).sum()*100, 2), 'N2 1일빼기', round(cum(sn)-cum(en), 2), round(n.drop(i).sum()*100, 2))
json.dump(out, open(B/'results/verify/s3s4_cum.json', 'w', encoding='utf-8'), ensure_ascii=False)
for sh in ('S3', 'S4'):
    print(sh, '30설정 부호 바뀐 칸', {k: int(sum(np.sign(cum(D[c][a:z])) != np.sign(cum(d0[c][a:z])) for c in d0 if c.startswith(sh+'|'))) for k, (a, z) in W.items()}, '최대 누적차', {k: round(max(abs(cum(D[c][a:z])-cum(d0[c][a:z])) for c in d0 if c.startswith(sh+'|')), 2) for k, (a, z) in W.items()})
# 미래 정보
m = json.load(open(r.B.parent/'exit/results/members_h2.json', encoding='utf-8')); ks = list(m); print('결정일<진입일', all(k < v['entry'] for k, v in m.items()), '직전 거래일', sum(m[a]['entry'] != z for a, z in zip(ks, ks[1:])))
m1, jn, m5 = r.load(); F = pd.read_json(B/'results/verify/recalc_features.json', convert_dates=False)
c3 = m1[m1.m <= 3].sort_values('m').groupby(['d', 'symbol']).c.last(); c2 = m1[m1.m <= 2].sort_values('m').groupby(['d', 'symbol']).c.last()
i = pd.MultiIndex.from_frame(F[['d', 's']]); F['so3'] = ((1+F.so.values)*c3.reindex(i).values/c2.reindex(i).values)-1
a3 = pd.concat([jn, m1])[lambda x: x.m < 3].groupby(['symbol', 'd']).v.sum(); F['v3'] = a3.reindex(pd.MultiIndex.from_arrays([F.s, F.d])).values
F['rv_in'] = F.v3/((F.v3/F.rv*F.nh+F.v3)/(F.nh+1)); ds = sorted(set(jn.d) | set(m1.d)); u = a3.unstack().reindex(columns=ds)
F['rv13'] = [v/np.nanmean(u.loc[s].to_numpy()[ds.index(d)-13:ds.index(d)+1]) for v, s, d in zip(F.v3, F.s, F.d)]
G = F[F.bad == 0]; top = lambda c, k: {d: set(g.nlargest(3, k).s) for d, g in G[c].groupby('d')}
df = lambda A, sh: sum(A.get(d, set()) != set(P[d][sh]) for d in P)
print('S1을 09:34 종가로 고르면 다른 날', df(top(G.so > -9, 'so3'), 'S1'), '| S4 당일 포함 14세션', df(top(G.so > 0, 'rv13'), 'S4'), '| S4 이력14 요구', df(top((G.so > 0) & (G.nh == 14), 'rv'), 'S4'))
print('빈 몫 있는 날', {s: sum(len(P[d][s]) < 3 for d in P) for s in r.SH}, 'S2 7/1', P['2026-07-01']['S2'], d0.loc['2026-07-01', 'S2|TP1|SL0|NEXT'])
# EW 두 날: 09:30봉 없는 종목을 넣으면 맞는가
for d, s in (('2026-10-30', 'HLT'), ('2026-11-10', 'GM')):
    a = m1[(m1.d == d) & (m1.symbol == s)]; e = a[a.m <= 3].c.iloc[-1]; c = a[a.m < 30].c.iloc[-1]
    print(d, s, '첫 봉 분', a.m.min(), '넣은 EW', (E.loc[d, 'TP0|SL0|2400']*99+c/e-1)/100, '원본', e0.loc[d, 'TP0|SL0|2400'])
S = json.load(open(B/'results/summary.json', encoding='utf-8')); print(list(S)); print(json.dumps(S, ensure_ascii=False)[:3500])
