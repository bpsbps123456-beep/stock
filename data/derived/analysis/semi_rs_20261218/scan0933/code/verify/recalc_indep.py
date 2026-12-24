"""BRIEF.md만 보고 만든 독립 재계산. scan.py를 읽지 않고 작성."""
import json, sys, pathlib
import numpy as np, pandas as pd
B = pathlib.Path(__file__).resolve().parents[2]; C = B.parent/'cache'/'exit'
OUT = B/'results'/'verify'
TP = [1, 2, 3, 5, 0]; SL = [0, 2]; EX = ['1000', 'close', 'next']; SH = ['S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6']

def load():
    r = []
    for f in ['bars1m_open', 'bars1m_open_june', 'bars5m_ext']:
        x = pd.read_parquet(C/f'{f}.parquet')
        k, u = pd.factorize(x.t.dt.normalize()); x['d'] = np.array([z.strftime('%Y-%m-%d') for z in u])[k]; x['m'] = x.t.dt.hour*60+x.t.dt.minute-570
        r.append(x)
    return r

def run(buy=3, x10='c959'):
    m1, jn, m5 = load()
    mem = json.load(open(B.parent/'exit/results/members_h2.json', encoding='utf-8'))
    days = sorted(set(jn.d) | set(m1.d)); nxt = dict(zip(days, days[1:])); pos = {d: i for i, d in enumerate(days)}
    half = lambda d: 210 if d in ('2026-11-27', '2026-12-24') else 390
    g1 = {k: v[['m', 'o', 'h', 'l', 'c', 'v']].to_numpy(float) for k, v in m1.groupby(['d', 'symbol'])}
    vol3 = pd.concat([jn, m1])[lambda x: x.m < 3].groupby(['symbol', 'd']).v.sum().unstack().reindex(columns=days)
    pm = m5[m5.m < 0].groupby(['d', 'symbol']).h.max().to_dict()
    r5 = m5[(m5.m >= 0) & (m5.m < m5.d.map(half))]
    g5 = {k: v[['m', 'o', 'h', 'l', 'c', 'v']].to_numpy(float) for k, v in r5.groupby(['d', 'symbol'])}
    lastc = {k: v[-1, 4] for k, v in g5.items()}
    feat = []; R = {}
    for v in mem.values():
        d = v['entry']
        if d > '2026-12-22': continue
        prev = days[pos[d]-1]
        for s in v['members']:
            a = g1.get((d, s))
            if a is None or a[0, 0] != 0: feat.append(dict(d=d, s=s, bad=1)); continue
            w = a[a[:, 0] < 3]; o0 = w[0, 1]; p = w[-1, 4]; hi, lo = w[:, 2].max(), w[:, 3].min()
            hist = vol3.loc[s].to_numpy()[pos[d]-14:pos[d]]
            nh = int(np.isfinite(hist).sum())
            f = dict(d=d, s=s, bad=0, n3=len(w), so=p/o0-1, pc=p/lastc[(prev, s)]-1 if (prev, s) in lastc else np.nan,
                     clean=bool(len(w) == 3 and w[0, 4] < w[1, 4] < w[2, 4] and hi > lo and (p-lo)/(hi-lo) >= .8),
                     rv=w[:, 5].sum()/np.nanmean(hist) if nh else np.nan, nh=nh, brk=bool(p > pm.get((d, s), np.inf)),
                     rank=v['ranking'].index(s) if s in v['ranking'] else -1)
            feat.append(f)
            e = a[a[:, 0] <= buy][-1, 4]                        # 09:34 가격 = 09:33 봉 종가(없으면 직전 체결)
            nd = nxt.get(d); na = g1.get((nd, s)); no = na[0, 1] if na is not None else np.nan
            b1 = a[(a[:, 0] > buy) & (a[:, 0] < 35)]; b5 = g5[(d, s)]; b5 = b5[b5[:, 0] >= 35]
            path = np.vstack([b1, b5]); f['buy'] = e
            c959 = a[a[:, 0] < 30][-1, 4]; o10 = a[a[:, 0] >= 30]; o10 = o10[0, 1] if len(o10) else np.nan
            for ex in EX:
                q = path[path[:, 0] < 30] if ex == '1000' else path
                last = (c959 if x10 == 'c959' else o10) if ex == '1000' else (q[-1, 4] if ex == 'close' else no)
                for t in TP:
                    for sl in SL:
                        tp = e*(1+t/100) if t else np.inf; st = e*(1-sl/100) if sl else -np.inf
                        hs = q[:, 3] <= st; ht = q[:, 2] >= tp; h = hs | ht; r = last
                        if h.any():
                            i = h.argmax(); r = min(q[i, 1], st) if hs[i] else tp
                        R[(d, s, t, sl, ex)] = r/e-1
    F = pd.DataFrame(feat); R = pd.Series(R); R.index.names = ['d', 's', 't', 'sl', 'ex']
    return F, R.unstack(['t', 'sl', 'ex'])

def picks(F):
    P = {}
    for d, g in F[F.bad == 0].groupby('d'):
        T = lambda x, k, asc=False: list(x.dropna(subset=[k]).sort_values([k, 's'], ascending=[asc, True]).s[:3])
        P[d] = dict(S0=T(g, 'so', True), S1=T(g, 'so'), S2=T(g, 'pc'), S3=T(g[g.clean == True], 'so'),
                    S4=T(g[g.so > 0], 'rv'), S5=T(g[g.brk == True], 'so'), S6=T(g[g['rank'] >= 0], 'so'))
    return P

def daily(P, R):
    out = {}
    for sh in SH:
        for col in R.columns:
            out[f'{sh}|TP{col[0]}|SL{col[1]}|{col[2]}'] = pd.Series({d: np.nansum([R.at[(d, s), col] for s in P[d][sh]])/3 for d in P})
    ew = R.groupby(level='d').mean(); ew.columns = [f'TP{a}|SL{b}|{c}' for a, b, c in ew.columns]
    return pd.DataFrame(out), ew

if __name__ == '__main__':
    F, R = run(); P = picks(F); D, E = daily(P, R)
    json.dump(dict(picks=P, daily=D.to_dict(), ew=E.to_dict()), open(OUT/'recalc_indep.json', 'w', encoding='utf-8'))
    F.to_json(OUT/'recalc_features.json', orient='records')
    print(D.shape, E.shape, 'bad', F.bad.sum(), 'n3<3', (F.n3 < 3).sum(), 'pc nan', F.pc.isna().groupby(F.d).sum()[lambda x: x > 0].to_dict(), 'NaN R', R.isna().sum().sum())
    print('nh<14', F[F.nh < 14].groupby('s').size().to_dict())
    W = dict(H2=('2026-07-01', '2026-12-22'), N2=('2026-11-02', '2026-12-22'), Q3=('2026-07-01', '2026-09-30'), Q4=('2026-10-01', '2026-12-22'))
    for sh in SH+['EW']:
        for ex in ('1000', 'next'):
            X = pd.concat([(E if sh == 'EW' else D)[('' if sh == 'EW' else sh+'|')+f'TP{t}|SL0|{ex}'] for t in (1, 2, 3, 5)], axis=1).mean(axis=1)
            print(sh, ex, {k: round(((1+X[a:b]).prod()-1)*100, 2) for k, (a, b) in W.items()})
