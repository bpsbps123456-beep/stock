"""'우연·선택 편향' 반박: 원자료에서 가격 판을 따로 만들어 재현한 뒤 (1)~(5)를 잰다. 출력 results/verify/chance_bias.json"""
import json, os, sys
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); S0 = os.path.dirname(os.path.dirname(H)); F = os.path.dirname(S0)
CA = os.path.join(F, "cache", "exit"); rng = np.random.default_rng(777)
WINS = {"H2": ("2026-07-01", "2026-12-22"), "N2": ("2026-11-02", "2026-12-22"), "Q3": ("2026-07-01", "2026-09-30"), "Q4": ("2026-10-01", "2026-12-22")}
cum = lambda x: float(np.prod(1 + np.asarray(x, float)) - 1) * 100
OUT = {}
def say(k, v):
    OUT[k] = v; print(k, json.dumps(v, ensure_ascii=False, default=float))

# ── 가격 판(독립 작성) ──
b = pd.read_parquet(os.path.join(CA, "bars1m_open.parquet")); b = b[b.v > 0]
t = b.t.dt.tz_convert("America/New_York"); b = b.assign(d=t.dt.strftime("%Y-%m-%d"), m=t.dt.hour * 60 + t.dt.minute - 570)
days, syms = sorted(b.d.unique()), sorted(b.symbol.unique()); di, si = {x: i for i, x in enumerate(days)}, {x: i for i, x in enumerate(syms)}
ix = (b.d.map(di).to_numpy(), b.symbol.map(si).to_numpy(), b.m.to_numpy())
P = {}
for c in ("o", "h", "l", "c", "vw", "v"):
    z = np.full((len(days), len(syms), 36), np.nan); z[ix] = b[c].to_numpy(float); P[c] = z
C = pd.DataFrame(P["c"].reshape(-1, 36)).ffill(axis=1).to_numpy().reshape(P["c"].shape)
ok = np.isfinite(P["o"][:, :, :30]); fi = ok.argmax(2)
O = np.where(ok.any(2), np.take_along_axis(P["o"], fi[:, :, None], 2)[:, :, 0], np.nan)
mem = json.load(open(os.path.join(F, "exit", "results", "members_h2.json"), encoding="utf-8"))
ent = sorted((x["entry"], x) for x in mem.values() if x["entry"] <= "2026-12-22"); E = [e for e, _ in ent]
D = pd.read_csv(os.path.join(S0, "results", "daily.csv"), index_col=0); W = pd.read_csv(os.path.join(S0, "results", "daily_ew.csv"), index_col=0)
PK = pd.read_csv(os.path.join(S0, "results", "picks.csv")); assert list(D.index) == E
sel = {k: (np.array(E) >= a) & (np.array(E) <= z) for k, (a, z) in WINS.items()}
rows = []
for e, x in ent:
    d = di[e]; ii = np.array([si[s] for s in x["members"] if s in si]); ii = ii[np.isfinite(O[d, ii]) & np.isfinite(C[d, ii, 3])]
    o, c = O[d, ii], C[d, ii]; hi, lo = np.nanmax(P["h"][d, ii, :3], 1), np.nanmin(P["l"][d, ii, :3], 1); rg = hi - lo
    c3 = (c[:, 1] > c[:, 0]) & (c[:, 2] > c[:, 1]); pos = np.where(rg > 0, (c[:, 2] - lo) / np.where(rg > 0, rg, 1), 0)
    rows.append(pd.DataFrame({"e": e, "s": [syms[i] for i in ii], "r0": c[:, 2] / o - 1, "rng": rg / o, "mono": c3, "pos": pos, "clean": c3 & (c[:, 2] - lo >= .8 * rg),
        "y": c[:, 29] / c[:, 3] - 1, "y33": c[:, 29] / c[:, 2] - 1, "y35": c[:, 29] / c[:, 4] - 1, "y4_45": c[:, 14] / c[:, 3] - 1, "y4_50": c[:, 19] / c[:, 3] - 1, "y4_55": c[:, 24] / c[:, 3] - 1, "y4_05": c[:, 34] / c[:, 3] - 1,
        "yv": np.where(np.isfinite(P["vw"][d, ii, 4]), P["vw"][d, ii, 4], c[:, 3]), "xv": np.where(np.isfinite(P["vw"][d, ii, 30]), P["vw"][d, ii, 30], c[:, 29]), "absrest": np.nanmax(P["h"][d, ii, 4:30], 1) / np.nanmin(P["l"][d, ii, 4:30], 1) - 1}))
A = pd.concat(rows, ignore_index=True); A["yv"] = A.xv / A.yv - 1
# 직전 변동성: 앞 날들(최대 10일)의 09:34~10:00 고저폭 평균, 당일 제외
A = A.sort_values(["s", "e"]); A["pvol"] = A.groupby("s").absrest.transform(lambda z: z.shift(1).rolling(10, min_periods=3).mean()); A = A.sort_values(["e", "s"]).reset_index(drop=True)
def pick(df, mask, K=3, key="r0"):
    q = df[mask].sort_values(["e", key, "s"], ascending=[True, False, True]); return q.groupby("e").head(K)
def daily(p, y="y", K=3): return (p.groupby("e")[y].sum() / K).reindex(E).fillna(0).to_numpy()
p3 = pick(A, A.clean); s3 = daily(p3); ew = A.groupby("e").y.mean().reindex(E).to_numpy()
say("재현", {"max|S3차이|": float(np.abs(s3 - D["S3|TP0|SL0|2400"]).max()), "max|EW차이|": float(np.abs(ew - W["TP0|SL0|2400"]).max()), "S3": {k: cum(s3[m]) for k, m in sel.items()}, "EW": {k: cum(ew[m]) for k, m in sel.items()},
    "빈 날": int((~pd.Series(E).isin(p3.e)).sum()), "3개 미만 날": int((p3.groupby("e").size().reindex(E).fillna(0) < 3).sum()), "하루 후보 수 중앙": float(A.groupby("e").clean.sum().median())})

# ── (1) 선택 보정 ──
SH = ["S1", "S2", "S3", "S4", "S5", "S6"]; TP = ["TP1", "TP2", "TP3", "TP5"]
blk = lambda s, st: D[[f"{s}|{q}|SL0|{st}" for q in TP]].mean(axis=1).to_numpy(); bew = lambda st: W[[f"{q}|SL0|{st}" for q in TP]].mean(axis=1).to_numpy()
f12 = {f"{s}|{st}": blk(s, st) - bew(st) for s in SH for st in ("2400", "NEXT")}
f180 = {c: (D[c] - W[c.split("|", 1)[1]]).to_numpy() for c in D.columns if c.split("|")[0] in SH}
def signflip(fam, focus, m, N=20000):
    X = np.stack(list(fam.values()), 1)[m]; nm = list(fam); n = len(X); tt = lambda z: z.mean(0) / (z.std(0, ddof=1) / np.sqrt(n)); T = tt(X); j = nm.index(focus)
    sq = (X ** 2).sum(0); mx = np.empty(N); own = np.empty(N)
    for a in range(0, N, 2000):
        g = rng.choice([-1., 1.], (2000, n)); mu = g @ X / n; tn = mu / np.sqrt((sq / n - mu ** 2) / (n - 1)); mx[a:a + 2000] = tn.max(1); own[a:a + 2000] = tn[:, j]
    return {"t": T[j], "최댓값인 묶음": nm[int(T.argmax())], "최대 t": T.max(), "p단독": (own >= T[j]).mean(), "p보정": (mx >= T[j]).mean(), "하루초과%p": X[:, j].mean() * 100}
say("1a 부호뒤집기 12묶음(S3 익절평균)", {k: signflip(f12, "S3|2400", m) for k, m in sel.items()})
say("1a 부호뒤집기 12묶음(S4 익절평균)", {k: signflip(f12, "S4|2400", m) for k, m in sel.items()})
say("1b 부호뒤집기 180설정(S3 익절없음)", {k: signflip(f180, "S3|TP0|SL0|2400", m) for k, m in sel.items()})
say("1b 부호뒤집기 180설정(S4 익절없음)", {k: signflip(f180, "S4|TP0|SL0|2400", m) for k, m in sel.items()})

# 라벨 섞기: 뽑힌 자리는 그대로 두고 종목 수익을 날 안에서(전체 / 3분 고저폭 5분위 안에서) 섞는다. 매도 10:00 익절없음+익절평균은 원자료로 다시 잰다.
Hh = {}
tpv = np.zeros(len(A))
for e, g in A.groupby("e"):
    d = di[e]; ii = [si[s] for s in g.s]; mxh = np.nanmax(P["h"][d, ii, 4:30], 1); en = C[d, ii, 3]
    tpv[g.index] = np.mean([np.where(mxh >= en * (1 + q), q, g.y) for q in (.01, .02, .03, .05)], 0)
A["ytp"] = tpv
mism = float(np.abs(daily(pick(A, A.clean), "ytp") - blk("S3", "2400")).max())
picks = {s: [None] * len(E) for s in SH}
for (e, s), g in PK.groupby(["entry", "shape"]):
    if s in SH: picks[s][E.index(e)] = list(g.ticker)
def perm(col, strat, N=3000):
    R = {s: np.zeros((N, len(E))) for s in SH}; act = {s: np.zeros(len(E)) for s in SH}; ewd = np.zeros(len(E))
    for q, (e, g) in enumerate(A.groupby("e")):
        y = g[col].to_numpy(); n = len(y); ps = {v: i for i, v in enumerate(g.s)}; ewd[q] = y.mean()
        st = np.minimum((g.rng.rank(method="first").to_numpy() - 1) * strat // n, strat - 1) if strat > 1 else np.zeros(n)
        base = np.argsort(st, kind="stable"); od = np.argsort(st[None, :] + rng.random((N, n)), 1)   # 같은 분위 안에서만 섞임
        Y = np.empty((N, n)); Y[:, base] = y[od]
        for s in SH:
            if picks[s][q]:
                jj = [ps[v] for v in picks[s][q]]; R[s][:, q] = Y[:, jj].sum(1) / 3; act[s][q] = y[jj].sum() / 3
    out = {"mism": mism}
    for k, m in sel.items():
        M = np.stack([np.log1p(R[s][:, m]).sum(1) for s in SH], 1); a = np.array([np.log1p(act[s][m]).sum() for s in SH])
        Z = (M - M.mean(0)) / M.std(0); az = (a - M.mean(0)) / M.std(0)
        out[k] = {s: {"누적": (np.exp(a[j]) - 1) * 100, "귀무 평균 누적": (np.exp(M[:, j].mean()) - 1) * 100, "z": az[j], "p단독": (Z[:, j] >= az[j]).mean(), "p보정6모양": (Z.max(1) >= az[j]).mean()} for j, s in enumerate(SH) if s in ("S1", "S3", "S4")}
    return out
for col in ("y", "ytp"):
    for q in (1, 5): say(f"1c 라벨섞기 {col} 층{q}", perm(col, q))

# ── (2) 의존도 ──
s4 = D["S4|TP0|SL0|2400"].to_numpy(); dep = {}
for nm, z, sh in (("S3", s3, "S3"), ("S4", s4, "S4")):
    g = PK[PK["shape"] == sh]
    for k, m in sel.items():
        q, u = z[m], ew[m]; od = np.argsort(-(q - u)); r = {f"큰 날 {n}일 빼기": [cum(np.delete(q, od[:n])), cum(np.delete(q, od[:n])) - cum(np.delete(u, od[:n]))] for n in (0, 1, 3, 5)}
        gg = g[(g.entry >= WINS[k][0]) & (g.entry <= WINS[k][1])]; con = gg.groupby("ticker")["TP0|SL0|2400"].sum().sort_values(ascending=False)
        for n in (1, 3, 5):
            h = gg[~gg.ticker.isin(con.index[:n])]; w = (h.groupby("entry")["TP0|SL0|2400"].sum() / 3).reindex(np.array(E)[m]).fillna(0).to_numpy(); r[f"상위 {n}종목 빼기(현금)"] = [cum(w), cum(w) - cum(u)]
        r["상위5"] = [(a, round(v / 3 * 100, 2), int((gg.ticker == a).sum())) for a, v in con.head(5).items()]; r["종목수"] = int(gg.ticker.nunique()); r["이긴 날"] = float((q > u).mean())
        dep[f"{nm} {k}"] = r
say("2 의존도 [누적, 초과%p]", dep)

# ── (3) 달력 ──
ts = pd.to_datetime(pd.Series(E)); cal = {}
for nm, key in (("월", ts.dt.month), ("요일", ts.dt.dayofweek), ("서머타임", (ts < "2026-11-01").map({True: "서머타임", False: "겨울"}))):
    for v in sorted(key.unique(), key=str):
        m = (key == v).to_numpy(); xs = (s3 - ew)[m]; cal[f"{nm} {v}"] = {"n": int(m.sum()), "S3": cum(s3[m]), "S4": cum(s4[m]), "EW": cum(ew[m]), "S3초과 하루%p": xs.mean() * 100, "t": xs.mean() / xs.std(ddof=1) * np.sqrt(len(xs))}
say("3 달력", cal)

# ── (4) QQQ ──
qi = si["QQQ"]; dd = [di[e] for e in E]; qq = C[dd, qi, 29] / C[dd, qi, 3] - 1; q0 = C[dd, qi, 2] / O[dd, qi] - 1; r = {}
for k, m in sel.items():
    r[k] = {"QQQ": cum(qq[m])}
    for nm, z in (("S3", s3), ("S4", s4), ("EW", ew)):
        XX = np.c_[np.ones(m.sum()), qq[m]]; be, *_ = np.linalg.lstsq(XX, z[m], rcond=None); u = z[m] - XX @ be; se = np.sqrt(np.linalg.inv(XX.T @ XX)[0, 0] * u @ u / (m.sum() - 2)); r[k][nm] = {"알파 하루%": be[0] * 100, "t": be[0] / se, "베타": be[1]}
    for nm, mm in (("QQQ 오른 날", qq > 0), ("QQQ 내린 날", qq <= 0), ("QQQ 첫3분 오른 날", q0 > 0), ("QQQ 첫3분 내린 날", q0 <= 0)):
        a = m & mm; r[k][nm] = {"n": int(a.sum()), "S3 평균%": s3[a].mean() * 100, "S4 평균%": s4[a].mean() * 100, "EW 평균%": ew[a].mean() * 100, "S3초과%p": (s3 - ew)[a].mean() * 100}
say("4 QQQ", r)

# ── (5) 짝짓기 ──
def tst(x): x = np.asarray(x); return {"n": len(x), "평균%p": x.mean() * 100, "t": x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))}
def match(src, pool, cols, K=3):
    o = []
    for e, g in src.groupby("e"):
        c = pool[pool.e == e].dropna(subset=cols)
        if not len(c): continue
        sd = A[A.e == e][cols].std().to_numpy()
        for _, z in g.dropna(subset=cols).iterrows():
            c2 = c[c.s != z.s]
            if not len(c2): continue
            dist = (((c2[cols].to_numpy() - z[cols].to_numpy(float)) / sd) ** 2).sum(1); n = np.argsort(dist)[:K]
            o.append({"e": e, "d": z.y - c2.y.to_numpy()[n].mean(), "gap": z.r0 - c2.r0.to_numpy()[n].mean(), "grng": z.rng - c2.rng.to_numpy()[n].mean(), "dist": np.sqrt(dist[n]).mean()})
    return pd.DataFrame(o)
mt = {}
for nm, src, pool in (("깨끗 상위3 vs 안깨끗(오른 종목)", p3, A[~A.clean & (A.r0 > 0)]), ("깨끗 전부 vs 안깨끗(오른 종목)", A[A.clean], A[~A.clean & (A.r0 > 0)])):
    for cols in (["r0", "rng"], ["r0", "rng", "pvol"]):
        for K in (1, 3):
            q = match(src, pool, cols, K); z = q.groupby("e").d.mean(); zz = z[z.index.isin(q.e)]; o = {"평균 r0 차%p": q.gap.mean() * 100, "평균 폭 차%p": q.grng.mean() * 100}
            for k, (a, b_) in WINS.items(): o[k] = tst(z[(z.index >= a) & (z.index <= b_)])
            g = q[q.dist < .5].groupby("e").d.mean(); o["H2 가까운 짝만"] = tst(g); mt[f"{nm} {'+'.join(cols)} K{K}"] = o
say("5a 짝", mt)
s1p = pick(A, A.r0 > -9); s1 = daily(s1p); s1c = s1p.clean
alt = {"S1": s1, "안깨끗 오른 순 3": daily(pick(A, ~A.clean)), "깨끗 전부 동일가중": A[A.clean].groupby("e").y.mean().reindex(E).fillna(0).to_numpy(), "오른 종목 전부": A[A.r0 > 0].groupby("e").y.mean().reindex(E).fillna(0).to_numpy(),
       "3연속만(위치 무시)": daily(pick(A, A.mono)), "위치만(3연속 무시)": daily(pick(A, A.pos >= .8)), "깨끗+폭 큰 순": daily(pick(A, A.clean, 3, "rng")), "폭 큰 순 3": daily(pick(A, A.r0 > -9, 3, "rng"))}
for th in (.5, .6, .7, .9, .95): alt[f"깨끗 위치 {th}"] = daily(pick(A, A.mono & (A.pos >= th)))
for K in (1, 2, 4, 5, 7, 10): alt[f"깨끗 상위{K}"] = daily(pick(A, A.clean, K), K=K)
say("5b 변형(익절없음 10:00)", {n: {**{k: cum(z[m]) for k, m in sel.items()}, "H2초과t": tst(z - ew)["t"]} for n, z in alt.items()})
say("5b S1 뽑힘 분해", {n: {k: [int(((s1p.e >= a) & (s1p.e <= b_) & g).sum()), float(s1p[(s1p.e >= a) & (s1p.e <= b_) & g].y.mean() * 100)] for k, (a, b_) in WINS.items()} for n, g in (("깨끗", s1c), ("안깨끗", ~s1c))})
say("5b S3−S1", {k: tst((s3 - s1)[m]) for k, m in sel.items()}); say("5b S3−안깨끗3", {k: tst((s3 - alt["안깨끗 오른 순 3"])[m]) for k, m in sel.items()})
# 날 고정효과 회귀(날 군집)
rg = {}
for k, (a, b_) in WINS.items():
    g = A[(A.e >= a) & (A.e <= b_)].dropna(subset=["pvol"]).copy(); g["r0rng"] = g.r0 * g.rng; g["cr"] = g.clean * g.r0; g["cl"] = g.clean.astype(float); g["r0p"] = g.r0.clip(lower=0)
    for nm, cs in (("깨끗만", ["cl"]), ("깨끗+통제", ["cl", "r0", "r0p", "rng", "pvol"])):
        X = g[cs] - g.groupby("e")[cs].transform("mean"); y = g.y - g.groupby("e").y.transform("mean"); X = X.to_numpy(); be = np.linalg.solve(X.T @ X, X.T @ y.to_numpy()); u = y.to_numpy() - X @ be
        sc = pd.DataFrame(X * u[:, None]).groupby(g.e.to_numpy()).sum().to_numpy(); I = np.linalg.inv(X.T @ X); V = I @ sc.T @ sc @ I; rg[f"{k} {nm}"] = {"깨끗 계수%p": be[0] * 100, "t": be[0] / np.sqrt(V[0, 0])}
say("5c 회귀", rg)
# 매도·매수 시각 이웃
nb = {}
for c in ("y33", "y35", "yv", "y4_45", "y4_50", "y4_55", "y", "y4_05"):
    w = A.groupby("e")[c].mean().reindex(E).to_numpy(); z = daily(p3, c); nb[c] = {k: [cum(z[m]), cum(w[m])] for k, m in sel.items()}; nb[c]["H2초과t"] = tst(z - w)["t"]
say("6 시각 이웃 S3 [누적, EW]", nb)
say("7 스프레드 민감도 S3", {k: {"편도0.1%": cum(s3[m] - .002), "편도0.25%": cum(s3[m] - .005), "하루평균%": s3[m].mean() * 100} for k, m in sel.items()})
json.dump(OUT, open(os.path.join(S0, "results", "verify", "chance_bias.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
