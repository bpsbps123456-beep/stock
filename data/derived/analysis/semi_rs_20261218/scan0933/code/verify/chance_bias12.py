"""12묶음(6모양 × 10:00·다음 시가, 익절 4개 평균) 전체의 날 안 라벨 섞기 최댓값 p, 익절 유무·보유 비교. 출력 results/verify/chance_bias12.json"""
import json, os, sys
import numpy as np, pandas as pd
sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); S0 = os.path.dirname(os.path.dirname(H)); sys.path.insert(0, os.path.join(S0, "code"))
import scan as Q
M = Q.M; p = M.Px(); rng = np.random.default_rng(778); N = 4000
mem = json.load(open(os.path.join(M.RES, "members_h2.json"), encoding="utf-8")); ent = sorted((x["entry"], x) for x in mem.values() if x["entry"] <= "2026-12-22"); E = np.array([e for e, _ in ent])
PK = pd.read_csv(os.path.join(S0, "results", "picks.csv")); PG = {k: list(g.ticker) for k, g in PK.groupby(["entry", "shape"])}
RL = Q.rules(); col = {st: [i for i, r in enumerate(RL) if r[0] and not r[1] and r[2] == st] for st in ("2400", "NEXT")}
n0 = {st: RL.index((None, None, st)) for st in ("2400", "NEXT")}
FAM = [(s, st) for s in Q.SHAPES for st in ("2400", "NEXT")]; OUT = {}
W = {k: (E >= a) & (E <= b) for k, (a, b) in Q.WINS.items()}; D = pd.read_csv(os.path.join(S0, "results", "daily.csv"), index_col=0); EW = pd.read_csv(os.path.join(S0, "results", "daily_ew.csv"), index_col=0)
data = []
for e, x in ent:
    d = p.di[e]; m = np.array([p.si[s] for s in x["members"] if s in p.si]); m = m[np.isfinite(p.O[m, d]) & np.isfinite(p.C1[m, d, 3])]; X, _ = Q.outcomes(p, d, m, 3)
    rg = (np.nanmax(p.h1[m, d, :3], 1) - np.nanmin(p.l1[m, d, :3], 1)) / p.O[m, d]
    pos = {p.sym[i]: j for j, i in enumerate(m)}; data.append((X, rg, {s: [pos[t] for t in PG.get((e, s), [])] for s in Q.SHAPES}))
for nm, vals in (("익절4개 평균", lambda X: np.stack([X[:, col[st]].mean(1) for st in ("2400", "NEXT")], 1)), ("익절 없음", lambda X: X[:, [n0["2400"], n0["NEXT"]]])):
    for ns in (1, 5):
        R = np.zeros((N, len(E), 12)); A = np.zeros((len(E), 12))
        for q, (X, rg, pk) in enumerate(data):
            Y = vals(X); n = len(Y); st = np.argsort(np.argsort(rg, kind="stable")) * ns // n; base = np.argsort(st, kind="stable")
            od = np.argsort(st[None] + rng.random((N, n)), 1); mp = np.empty((N, n), int); mp[:, base] = od
            for j, (s, t) in enumerate(FAM):
                if pk[s]: c = 0 if t == "2400" else 1; A[q, j] = Y[pk[s], c].sum() / 3; R[:, q, j] = Y[mp[:, pk[s]], c].sum(1) / 3
        for k, m in W.items():
            L = np.log1p(R[:, m]).sum(1); a = np.log1p(A[m]).sum(0); Z = (L - L.mean(0)) / L.std(0); z = (a - L.mean(0)) / L.std(0)
            OUT[f"{nm} 층{ns} {k}"] = {f"{s}|{t}": {"누적": (np.exp(a[j]) - 1) * 100, "z": z[j], "p단독": (Z[:, j] >= z[j]).mean(), "p보정12": (Z.max(1) >= z[j]).mean()} for j, (s, t) in enumerate(FAM) if s in ("S3", "S4") and t == "2400"}
            OUT[f"{nm} 층{ns} {k}"]["관측 최대"] = "|".join(FAM[int(z.argmax())])
cum = lambda x: float(np.prod(1 + np.asarray(x)) - 1) * 100; tt = lambda x: float(x.mean() / x.std(ddof=1) * np.sqrt(len(x)))
for s in ("S3", "S4"):
    b = D[f"{s}|TP0|SL0|2400"]
    for tp in (1, 2, 3, 5): v = D[f"{s}|TP{tp}|SL0|2400"]; OUT[f"{s} 익절{tp}%"] = {**{k: cum(v[m]) for k, m in W.items()}, "없음−익절 H2 t": tt(b - v), "N2 t": tt((b - v)[W["N2"]])}
    for st in ("CLOSE", "NEXT"): v, w = D[f"{s}|TP0|SL0|{st}"], EW[f"TP0|SL0|{st}"]; OUT[f"{s} {st} 익절없음 [누적,EW]"] = {**{k: [cum(v[m]), cum(w[m])] for k, m in W.items()}, "10:00 대비 H2 t": tt(b - v), "EW초과 t": tt(v - w)}
json.dump(OUT, open(os.path.join(S0, "results", "verify", "chance_bias12.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
for k, v in OUT.items(): print(k, json.dumps(v, ensure_ascii=False, default=lambda z: round(float(z), 4)))
