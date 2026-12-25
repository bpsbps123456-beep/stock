"""독립 재계산(1단계): BRIEF 문구와 원본 봉만으로 탭·S1c·S1f·T1·T3·K1·R1c 하루 수익. combo.py·add.py·panel.parquet의 수익·급등 열은 쓰지 않는다.
실행: py -W ignore recalc.py → results/verify/_mine.json"""
import json, os
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); CB = os.path.dirname(os.path.dirname(H)); F = os.path.dirname(CB)
J = lambda *a: os.path.join(F, *a)
TH = (5, 6, 7, 8); WS = (10, 20, 40); LS = (2, 3, 4, 5, 6, 8, 10); ELL = (0, 1, 3, 5)
EARLY = {"2025-11-28", "2025-12-24", "2026-11-27", "2026-12-24"}


def load():
    mem = {}
    for f in ("adapt/results/members_h1.json", "exit/results/members_h2.json"):
        mem.update(json.load(open(J(f), encoding="utf-8")))
    mem = {t: x for t, x in mem.items() if x["entry"] <= "2026-12-23"}
    d = pd.read_parquet(J("cache/adapt/bars1d.parquet")); d["d"] = d.t.dt.strftime("%Y-%m-%d")
    C = d.pivot(index="d", columns="symbol", values="c").sort_index()
    b = pd.concat([pd.read_parquet(J(p), columns=["symbol", "t", "o", "c"]) for p in ("cache/adapt/bars1m_open_h1.parquet", "cache/exit/bars1m_open.parquet")])
    b["d"] = b.t.dt.strftime("%Y-%m-%d"); b["m"] = b.t.dt.hour * 60 + b.t.dt.minute - 570
    b = b[(b.m >= 0) & (b.m < 30)].sort_values(["symbol", "t"])          # 09:30~09:59 봉만
    g = b.groupby(["d", "symbol"])
    O = g.o.first().unstack(); M0 = g.m.first().unstack(); X10 = g.c.last().unstack(); M1 = g.m.last().unstack()
    return mem, C, O, X10, M0, M1


def build(mem, C, O, X10, rank=None):
    """행: 진입일 × 종목. rank 없으면 저장된 상위 10."""
    days = list(C.index); pos = {x: i for i, x in enumerate(days)}
    rows = []
    for t, x in sorted(mem.items()):
        e = x["entry"]; n = days[pos[e] + 1]; p = days[pos[t] - 1]
        m = x["members"]; rk = {s: k + 1 for k, s in enumerate((rank or {}).get(t) or x["ranking"])}
        r = pd.DataFrame({"t": t, "e": e, "ticker": m})
        r["ret1"] = (C.loc[t, m] / C.loc[p, m] - 1).to_numpy()
        ex = O.loc[n].reindex(m) if n in O.index else pd.Series(np.nan, m)
        r["fallback"] = ex.isna().to_numpy()
        ex = ex.fillna(C.loc[e].reindex(m))
        en = O.loc[e].reindex(m)
        r["r_next"] = (ex / en - 1).to_numpy(); r["r_1000"] = (X10.loc[e].reindex(m) / en - 1).to_numpy()
        r["rank"] = [rk.get(s, 999) for s in m]
        rows.append(r)
    return pd.concat(rows, ignore_index=True)


def thermo_diff(P):
    """진입일마다 전날 +5% 이상 종목 평균 − 100종목 평균. 급등 종목이 없으면 NaN."""
    g = P.groupby("e")
    return P[P.ret1 >= .05].groupby("e").r_next.mean().reindex(sorted(P.e.unique())) - g.r_next.mean()


def rules(P, ff=None, simple=True, lag=2, cum="prod", empty="zero", shock="chg5"):
    es = sorted(P.e.unique()); ix = {e: i for i, e in enumerate(es)}
    P = P.sort_values(["e", "rank"]); out = {}
    hot = {th: (P.ret1 >= th / 100) for th in TH}
    top = P["rank"] <= 3; day = lambda s: (s.groupby(P.e[s.index]).sum() / 3).reindex(es).fillna(0.)
    tab = day(P.r_next[top]); out["탭"] = tab
    s1 = {th: day(P.r_next[top & ~hot[th]]) for th in TH}
    t1 = {th: day(P.r_next.where(~hot[th], P.r_1000)[top]) for th in TH}
    f = {}
    for th in TH:
        q = P[(P["rank"] <= 20) & ~hot[th]]; q = q[q.groupby("e").cumcount() < 3]; f[th] = (q.groupby("e").r_next.sum() / 3).reindex(es).fillna(0.)
    out["S1c"], out["S1f"], out["T1"] = (pd.concat(z.values(), axis=1).mean(axis=1) for z in (s1, f, t1))
    D = thermo_diff(P)
    D0 = D.fillna(0.) if empty == "zero" else D
    T = {}
    for W in WS:
        m = [np.nan] * len(es)
        for i in range(len(es)):
            w = D0.iloc[max(0, i - lag - W + 1):max(0, i - lag + 1)]       # 진입 i−2까지 W개
            if len(w) == W: m[i] = w.mean()
        T[W] = pd.Series(m, es)
    out["T3"] = pd.concat([t1[th].where(T[W] < 0, tab) for th in TH for W in WS], axis=1).mean(axis=1)
    out["S3c"] = pd.concat([s1[th].where(T[W] < 0, tab) for th in TH for W in WS], axis=1).mean(axis=1)
    k = []
    for L in LS:
        off = np.zeros(len(es), bool)
        for i in range(len(es)):
            w = tab.iloc[max(0, i - lag - L + 1):max(0, i - lag + 1)]
            if len(w) == L: off[i] = (((1 + w).prod() - 1) if cum == "prod" else w.sum()) <= 0
        k.append(tab.where(~off, 0.))
    out["K1"] = pd.concat(k, axis=1).mean(axis=1)
    if ff is not None:
        v = ff.dropna()
        c5 = v.diff(5)
        sd = {"chg5": c5.shift(1).rolling(60).std(), "daily": v.diff().shift(1).rolling(60).std(), "daily5": v.diff().shift(5).rolling(60).std() * 5 ** .5, "chg5_incl": c5.rolling(60).std()}[shock]
        z = c5 / sd; on = z >= 1
        t_of = P.groupby("e").t.first(); R = []
        cal = list(v.index)
        for l in ELL:
            off = np.zeros(len(es), bool)
            for i, e in enumerate(es):
                # 결정일 t에 충격 여부를 앎 → t의 다음 진입일이 0일째. ℓ일 뒤부터 5진입일
                for b in range(l, l + 5):
                    if i - b >= 0 and bool(on.get(t_of[es[i - b]], False)): off[i] = True
            R.append(tab.where(~off, 0.))
        out["R1c"] = pd.concat(R, axis=1).mean(axis=1)
        out["_shock"] = on.reindex(t_of.values).set_axis(es).fillna(False).astype(float)
    out["_therm20"] = T[20]; out["_diff"] = D
    return pd.DataFrame(out)


def windows(s):
    c = lambda a, b="2027": round(float(((1 + s[(s.index >= a) & (s.index < b)]).prod() - 1) * 100), 2)
    return {"7월 이후": c("2026-07-01"), "11월 이후": c("2026-11-01"), "11월": c("2026-11-01", "2026-12-01"), "12월": c("2026-12-01")}


def own_rank(mem):
    """5분봉 정규장으로 2일 가속을 다시 계산(7월 이후, 네 세션이 있는 날부터)."""
    b = pd.read_parquet(J("cache/exit/bars5m_ext.parquet"), columns=["symbol", "t", "c"])
    b["d"] = b.t.dt.strftime("%Y-%m-%d"); m = b.t.dt.hour * 60 + b.t.dt.minute - 570
    end = np.where(b.d.isin(EARLY), 210, 390); b = b[(m >= 0) & (m < end)].copy(); b["k"] = (m[b.index] // 60).astype(int)
    c = b.groupby(["symbol", "d", "k"]).c.last().unstack(0)
    days = sorted({d for d, _ in c.index}); full = [(d, k) for d in days for k in range(4 if d in EARLY else 7)]
    has = b.groupby(["d", "symbol"]).size().unstack().reindex(days).notna()
    lr = np.log(c.reindex(pd.MultiIndex.from_tuples(full)).ffill()).diff()
    dd = np.array([d for d, _ in full])
    def sl(A):
        y = A.cumsum(0); x = np.arange(1, len(y) + 1.); x -= x.mean(); return (x[:, None] * y).sum(0) / (x ** 2).sum()
    out = {}
    for i in range(4, len(days)):
        t = days[i]
        if t not in mem: continue
        ms = [s for s in mem[t]["members"] if s in lr.columns and has[s].iloc[i - 3:i + 1].all()]
        A = lr[ms].to_numpy(); r, o = np.isin(dd, days[i - 1:i + 1]), np.isin(dd, days[i - 3:i - 1])
        s2 = sl(A[r]) - sl(A[o]); s0 = A[r].sum(0)
        z = [(-(a if np.isfinite(a) else -9), -q, s) for a, q, s in zip(s2, s0, ms)]
        out[t] = [s for *_, s in sorted(z)]
    return out


if __name__ == "__main__":
    mem, C, O, X10, M0, M1 = load(); rk = own_rank(mem)
    d3 = [t for t in rk if rk[t][:3] != mem[t]["ranking"][:3]]; s3 = [t for t in rk if set(rk[t][:3]) != set(mem[t]["ranking"][:3])]
    print("내 가속 순위: 결정일", len(rk), "상위3 순서 다름", len(d3), "집합 다름", s3)
    for t in s3: print(t, mem[t]["src"], rk[t][:5], mem[t]["ranking"][:5])
    P = build(mem, C, O, X10)
    P["rank"] = P["rank"].where(P["rank"] < 999)
    pn = pd.read_parquet(J("cache/combo/panel.parquet"))
    # 11위 아래 순위(채움용)만 panel 순위를 빌린다. 5분봉 재계산과 상위 20을 견준다
    P = P.merge(pn[["t", "ticker", "rank"]].rename(columns={"rank": "rk2"}), on=["t", "ticker"], how="left")
    a = P[P["rank"].notna()]; print("상위10 저장 순위 != panel", int((a["rank"] != a.rk2).sum()))
    P["rank"] = P["rank"].fillna(P.rk2).fillna(999)
    d20 = {t: len(set(rk[t][:20]) ^ set(pn[(pn.t == t) & (pn["rank"] <= 20)].ticker)) // 2 for t in rk}
    print("상위20 집합 다른 날", sum(v > 0 for v in d20.values()), "/", len(d20))
    print("시가 대체(NaN→당일 종가)", P[P.fallback & (P["rank"] <= 3)][["e", "ticker"]].values.tolist(), int(P.fallback.sum()), "진입시가 없음", int(P.r_next.isna().sum()), P[P.r_next.isna()][["e","ticker"]].head().values.tolist())
    ff = pd.read_csv(os.path.join(CB, "results/rates.csv"), index_col=0).ff_dec27
    print("ff 결측", ff[ff.isna()].index.tolist())
    base = rules(P, ff); print(pd.DataFrame({k: windows(base[k]) for k in ("탭", "S1c", "S1f", "S3c", "T1", "T3", "K1", "R1c")}).T.to_string())
    for sh in ("daily", "daily5", "chg5_incl"): print("R1c", sh, windows(rules(P, ff, shock=sh)["R1c"]))
    v = rules(P, ff, empty="skip"); print("빈날 건너뜀 T3", windows(v["T3"])); print("K1 합산", windows(rules(P, ff, cum="sum")["K1"]))
    base.to_json(os.path.join(CB, "results/verify/_mine.json"))
    # 내 순위로 전부
    Q = P.copy(); m = {(t, s): k + 1 for t, r in rk.items() for k, s in enumerate(r)}
    q = [m.get((t, s), 999 if t in rk else r) for t, s, r in zip(Q.t, Q.ticker, Q["rank"])]; Q["rank"] = q
    w = rules(Q, ff); print("내 순위로:"); print(pd.DataFrame({k: windows(w[k]) for k in ("탭", "S1c", "S1f", "T1", "T3", "K1", "R1c")}).T.to_string())
