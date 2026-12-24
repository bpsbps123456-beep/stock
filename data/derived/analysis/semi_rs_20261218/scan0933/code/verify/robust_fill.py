"""반박 검증: 정의 흔들기·체결 현실성·스캔 실행 가능성. 설명용이며 새 후보를 고르지 않는다. 출력 ../../results/verify/robust_fill.json"""
import json, os, sys
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); S0 = os.path.abspath(os.path.join(H, "..", ".."))
sys.path.insert(0, os.path.join(S0, "..", "exit", "code"))
import run as M
W = {k: v for k, v in M.WINS.items() if k != "live3"}
p = M.Px()
mem = json.load(open(os.path.join(M.RES, "members_h2.json"), encoding="utf-8"))
ent = sorted((x["entry"], x) for x in mem.values() if x["entry"] <= "2026-12-22")
E = np.array([e for e, _ in ent]); SEL = {k: (E >= a) & (E <= b) for k, (a, b) in W.items()}
# 거래량: 3분(6월 준비 포함), 2분도 6월 있음, 4·5분은 분모를 3분 평균으로(6월 자료가 3분뿐)
v = pd.concat([pd.read_parquet(os.path.join(M.CACHE, f"{n}.parquet"), columns=["symbol", "t", "v"]) for n in ("bars1m_open_june", "bars1m_open")], ignore_index=True)
tt = v.t.dt.tz_convert("America/New_York"); v["m"] = tt.dt.hour * 60 + tt.dt.minute - 570; v["d"] = tt.dt.strftime("%Y-%m-%d")
pv = {n: v[v.m < n].pivot_table(index="d", columns="symbol", values="v", aggfunc="sum").sort_index().reindex(columns=p.sym) for n in (2, 3, 4, 5)}
base = {n: pv[min(n, 3)].shift(1).rolling(14, min_periods=5).mean() for n in pv}
REL = {n: pv[n] / base[n] for n in pv}
v1 = v[~v.d.str.startswith("2026-06")].pivot_table(index=["d", "m"], columns="symbol", values="v", aggfunc="sum")
MEM = []
for e, x in ent:
    d = p.di[e]; m = np.array([p.si[s] for s in x["members"] if s in p.si])
    MEM.append((d, m[np.isfinite(p.O[m, d]) & np.isfinite(p.C1[m, d, 3])]))
def cand(i, sh, n=3, w=.2):
    """조건을 맞춘 종목 전부를 순위 순으로."""
    d, m = MEM[i]; c = p.C1[m, d, :n]; o = p.O[m, d]; r0 = c[:, -1] / o - 1
    hi, lo = np.nanmax(p.h1[m, d, :n], 1), np.nanmin(p.l1[m, d, :n], 1)
    if sh == "S3":
        ok = (np.diff(c, axis=1) > 0).all(1) & ((c[:, -1] - lo) >= (1 - w) * (hi - lo)); sc = r0
    elif sh == "S3x":   # 위치 조건 없이 계속 상승만
        ok = (np.diff(c, axis=1) > 0).all(1); sc = r0
    else:
        sc = REL[n].loc[E[i]].to_numpy()[m]; ok = r0 > 0
    ok &= np.isfinite(sc); ix = np.where(ok)[0]
    return m[ix[np.lexsort((m[ix], -sc[ix]))]]
def sellpx(d, m, t):
    return p.C1[m, d, t - 571] if t <= 605 else p.reg(t)[m, d]
REG = {t: p.reg(t) for t in range(610, 961, 5)}
def px(d, m, spec):
    """spec: int=ET 분(그 시각 가격) 또는 ('vw'|'h'|'l'|'o', 1분칸)"""
    if isinstance(spec, tuple):
        a = {"vw": p.w1, "h": p.h1, "l": p.l1, "o": p.o1}[spec[0]][m, d, spec[1]]
        return np.where(np.isfinite(a), a, p.C1[m, d, spec[1]])
    return p.C1[m, d, spec - 571] if spec <= 605 else REG[spec][m, d]
def runit(sh, n=3, w=.2, k=3, buy=None, sell=600, detail=False):
    buy = 570 + n + 1 if buy is None else buy
    q, u, tr = [], [], []
    for i, (d, m) in enumerate(MEM):
        c = cand(i, sh, n, w)[:k]; r = px(d, c, sell) / px(d, c, buy) - 1
        q.append(r.sum() / k); u.append((px(d, m, sell) / px(d, m, buy) - 1).mean()); tr.append(r)
    q, u = np.array(q), np.array(u)
    o = {a: {"cum": round(M.cum(q[s]) * 100, 1), "ew": round(M.cum(u[s]) * 100, 1)} for a, s in SEL.items()}
    return (o, q, u, tr) if detail else o
def line(tag, o): return f"{tag:<34}" + " ".join(f"{a} {o[a]['cum']:+6.1f}/{o[a]['ew']:+5.1f}" for a in o)
R = {}
def rec(tag, **kw): R[tag] = runit(**kw); print(line(tag, R[tag]))
for sh in ("S3", "S4"):
    rec(f"{sh} 기준", sh=sh)
    if sh == "S3":
        for w in (.1, .3, .4): rec(f"{sh} 위쪽 {int(w*100)}%", sh=sh, w=w)
        rec("S3 위치 조건 없음", sh="S3x")
    for n in (2, 4, 5):
        rec(f"{sh} 스캔 09:{30+n} 매수 1분뒤", sh=sh, n=n)
        if n < 4: rec(f"{sh} 스캔 09:{30+n} 매수 09:34", sh=sh, n=n, buy=574)
    for k in (1, 2, 5): rec(f"{sh} {k}종목", sh=sh, k=k)
    for b in (573, 575, 576): rec(f"{sh} 매수 09:{b-540}", sh=sh, buy=b)
    for t in (580, 585, 590, 595, 597, 598, 599, 601, 602, 603, 605, 610, 615, 620, 630, 645, 660, 720, 840, 960): rec(f"{sh} 매도 {t//60:02d}:{t%60:02d}", sh=sh, sell=t)
# 매도 시각별 09:34 이후 평균 경로(%): 고른 3종목, 100종목, 차이
path = {}
for sh in ("S3", "S4"):
    path[sh] = {}
    for t in [575, 577, 580, 585, 590, 595, 600, 605, 610, 615, 620, 625, 630, 645, 660, 690, 720, 780, 840, 900, 960]:
        _, q, u, _ = runit(sh, sell=t, detail=True)
        path[sh][f"{t//60:02d}:{t%60:02d}"] = {a: [round(q[s].mean() * 100, 3), round((q - u)[s].mean() * 100, 3), M.nw_t((q-u)[s])] for a, s in SEL.items()}
R["path"] = path
for sh in path: print(sh, "평균수익·초과·t"); [print(" ", t, z) for t, z in path[sh].items()]
# 격자 전체
print("== 격자(위쪽4×스캔4×보유4×매수지연4×매도4)")
g = []
for n in (2, 3, 4, 5):
    for w in (.1, .2, .3, .4):
        C = [cand(i, "S3", n, w) for i in range(len(MEM))]
        for dl in (0, 1, 2, 3):
            for t in (590, 595, 600, 605):
                b = 570 + n + dl
                u = np.array([(px(d, m, t) / px(d, m, b) - 1).mean() for d, m in MEM])
                rr = [px(d, c, t) / px(d, c, b) - 1 for (d, _), c in zip(MEM, C)]
                for k in (1, 2, 3, 5):
                    q = np.array([r[:k].sum() / k for r in rr])
                    g.append([n, w, dl, t, k] + [x for s in SEL.values() for x in (M.cum(q[s]) * 100, M.cum(u[s]) * 100)])
G = pd.DataFrame(g, columns=["scan", "w", "delay", "sell", "k"] + [f"{a}{z}" for a in SEL for z in ("", "_ew")])
def gs(x): return {a: {"중앙": round(x[a].median(), 1), "최소": round(x[a].min(), 1), "최대": round(x[a].max(), 1), "양수%": round((x[a] > 0).mean() * 100), "EW이김%": round((x[a] > x[a + "_ew"]).mean() * 100)} for a in SEL}
R["grid"] = {"n": len(G), "all": gs(G), "base_rank": {a: int((G[a] > R["S3 기준"][a]["cum"]).sum() + 1) for a in SEL}, "4구간모두_양수_EW이김%": round(np.logical_and.reduce([(G[a] > 0) & (G[a] > G[a + "_ew"]) for a in SEL]).mean() * 100)}
for c in ("scan", "w", "delay", "sell", "k"): R["grid"][c] = {str(z): gs(x) for z, x in G.groupby(c)}
print(json.dumps(R["grid"], ensure_ascii=False, indent=None).replace('}, "', '},\n "'))
# 체결
print("== 체결")
B = {"기준 09:34:00": 574, "09:33봉 vw": ("vw", 3), "09:34봉 시가": ("o", 4), "09:34봉 vw": ("vw", 4), "09:34봉 고가": ("h", 4)}
Sx = {"기준 10:00:00": 600, "09:59봉 vw": ("vw", 29), "09:59봉 저가": ("l", 29), "10:00봉 vw": ("vw", 30)}
R["fill"] = {}
for sh in ("S3", "S4"):
    for bn, b in B.items():
        for sn, s_ in Sx.items():
            o, q, u, tr = runit(sh, buy=b, sell=s_, detail=True); z = {"cum": o}
            for a, s in SEL.items():
                x = np.concatenate([tr[i] for i in np.where(s)[0]]); z[a] = {"n": len(x), "mean%": round(x.mean() * 100, 3), "med%": round(np.median(x) * 100, 3), "win%": round((x > 0).mean() * 100, 1), "be_oneway%": round(x.mean() * 50, 3)}
                for c in (.0005, .001, .0025): z[a][f"cum_{c*100:g}"] = round(M.cum([(tr[i] - 2 * c).sum() / 3 for i in np.where(s)[0]]) * 100, 1)
            R["fill"][f"{sh}|{bn}|{sn}"] = z
            print(line(f"{sh} {bn} -> {sn}", o)); print("    ", z["H2"], "\n     N2", z["N2"])
# 통계·집중도
o, q, u, tr = runit("S3", detail=True); R["stat"] = {}
rng = np.random.default_rng(1)
for sh in ("S3", "S4"):
    o, q, u, tr = runit(sh, detail=True)
    for a, s in SEL.items():
        x, y = q[s], u[s]; ex = np.argsort(-(x - y)); ix = rng.integers(0, len(x), (5000, len(x)))
        sr = np.sort(x)[::-1]
        allr = [px(d, m, 600) / px(d, m, 574) - 1 for (d, m), z in zip(MEM, s) if z]
        rnd = np.array([[r[rng.choice(len(r), 3, False)].mean() for _ in range(1000)] for r in allr]); rc = np.prod(1 + rnd, 0) - 1
        R["stat"][f"{sh}|{a}"] = {"days": len(x), "t_ex": M.nw_t(x - y), "t_abs": M.nw_t(x), "cum_drop3": round(M.cum(sr[3:]) * 100, 1), "cum_drop5": round(M.cum(sr[5:]) * 100, 1), "boot90": [round(z * 100, 1) for z in np.percentile(np.prod(1 + x[ix], 1) - 1, [5, 95])], "rnd_pct": round((rc < M.cum(x)).mean() * 100, 1)}
        print(sh, a, R["stat"][f"{sh}|{a}"])
# 조건 맞춘 종목 전부, 순위별
C3 = [cand(i, "S3") for i in range(len(MEM))]; C2 = [cand(i, "S3", 2) for i in range(len(MEM))]; C4 = [cand(i, "S3", 4) for i in range(len(MEM))]
RT = [px(d, c, 600) / px(d, c, 574) - 1 for (d, _), c in zip(MEM, C3)]
R["rank"] = {}
for a, s in SEL.items():
    ii = np.where(s)[0]
    z = {"조건 맞춘 전부 평균 누적": round(M.cum([RT[i].mean() if len(RT[i]) else 0 for i in ii]) * 100, 1)}
    for r0, r1 in ((0, 1), (1, 2), (2, 3), (3, 6), (6, 10), (10, 99)):
        x = np.concatenate([RT[i][r0:r1] for i in ii]); z[f"{r0+1}~{r1}위 거래평균%"] = [round(x.mean() * 100, 3), len(x)]
    R["rank"][a] = z; print(a, z)
# 실행 가능성
nc = np.array([len(c) for c in C3]); R["feas"] = {}
r3 = [p.C1[c, d, 2] / p.O[c, d] - 1 for (d, _), c in zip(MEM, C3)]
for a, s in SEL.items():
    ii = np.where(s)[0]; f = lambda A, B: round(np.mean([len(set(A[i][:3]) & set(B[i][:3])) for i in ii]), 2)
    pool = np.mean([np.isin(C3[i][:3], C2[i]).sum() for i in ii])
    dv = np.concatenate([(p.w1[C3[i][:3], MEM[i][0], 4] * v1.loc[(E[i], 4)].reindex(p.sym).to_numpy()[C3[i][:3]]) for i in ii])
    rgap = [r3[i][2] - r3[i][3] for i in ii if len(r3[i]) > 3]
    hl = np.concatenate([(p.h1[C3[i][:3], MEM[i][0], 4] / p.l1[C3[i][:3], MEM[i][0], 4] - 1) for i in ii])
    R["feas"][a] = {"days": len(ii), "후보수 min/10/25/50/75/90/max": np.percentile(nc[ii], [0, 10, 25, 50, 75, 90, 100]).tolist(), "3미만": int((nc[ii] < 3).sum()), "0": int((nc[ii] == 0).sum()),
        "겹침 09:32상위3∩09:33상위3(평균 개수)": f(C2, C3), "겹침0인날": int(sum(not set(C2[i][:3]) & set(C3[i][:3]) for i in ii)), "3개모두": int(sum(set(C2[i][:3]) == set(C3[i][:3]) for i in ii)),
        "09:33상위3이 09:32조건후보 안(평균 개수)": round(pool, 2), "09:32 후보수 중앙": float(np.median([len(C2[i]) for i in ii])), "겹침 09:33∩09:34": f(C3, C4),
        "3위-4위 시가대비 차이 중앙%p": round(np.median(rgap) * 100, 3), "09:34봉 거래대금 $ 중앙/하위10%/최소": [round(float(z)) for z in np.nanpercentile(dv, [50, 10, 0])], "09:34봉 고저폭 중앙%": round(np.nanmedian(hl) * 100, 3)}
    print(a, json.dumps(R["feas"][a], ensure_ascii=False))
R["feas"]["dist_H2"] = {int(k): int(z) for k, z in zip(*np.unique(nc, return_counts=True))}
R["feas"]["lt3_days"] = {E[i]: int(nc[i]) for i in np.where(nc < 3)[0]}; print(R["feas"]["dist_H2"], R["feas"]["lt3_days"])
miss = {k: int(sum(np.isnan(p.c1[C3[i][:3], MEM[i][0], k]).sum() for i in range(len(MEM)))) for k in (0, 1, 2, 3, 4, 29, 30)}; R["missing_bars"] = miss; print("빈 봉", miss)
json.dump(R, open(os.path.join(S0, "results", "verify", "robust_fill.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
