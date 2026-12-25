"""(7) 본 설정 전부의 최고값 보정. robust.py가 만든 하루 수익 행렬을 읽어 robust.json에 더한다."""
import json, sys
import numpy as np, pandas as pd
from robust_base import OUT, B, W, TMP, cum, c
z = np.load(TMP)
nm0 = {"T1@10:00": "T1", "T3@10:00": "T3"}
nm, V, Bs, days, base = [nm0.get(str(q), "x" + str(q) if q in ("T1", "T3") else str(q)) for q in z["names"]], z["V"], z["B"], z["days"], z["base"]
g = pd.read_csv(B + "/results/grid_daily.csv", index_col=0); assert list(g.index) == list(days) or set(days) <= set(g.index)
g = g.loc[list(days)]
def run(D, names, s, seed, b=5, n=5000):
    D = D[:, s].T; ok = D.std(0) > 1e-9; D = D[:, ok]; names = [m for m, o in zip(names, ok) if o]
    _, first = np.unique(np.round(D, 9), axis=1, return_index=True); first = np.sort(first); D = D[:, first]; names = [names[i] for i in first]
    p, mx = c.white(D, np.random.default_rng(seed), n=n, b=b); t = D.mean(0) / D.std(0, ddof=1) * np.sqrt(len(D)); i = int(t.argmax())
    o = {"서로 다른 설정 수": len(names), "최고 설정": names[i], "최고 t": round(float(t[i]), 2), "최고 보정 p": round(mx[i], 3), "보정 p<0.05인 설정 수": int(sum(v < .05 for v in mx.values()))}
    ev = np.linalg.eigvalsh(np.corrcoef(D.T)); o["유효 시행 수(고유값 비)"] = round(float(ev.sum() ** 2 / (ev ** 2).sum()), 1)
    for q in ("T1", "T3", "S1c"):
        if q in names: j = names.index(q); o[q] = {"t": round(float(t[j]), 2), "보정 전 p": round(float(p[j]), 4), "보정 p": round(mx[j], 3)}
    return o
R = {}
L = np.log1p
for w in ("H2", "N2w", "11월", "12월", "7~10월"):
    s = (days >= W[w][0]) & (days <= W[w][1]); o = {}
    o["내 설정 전부(각자 종목 수의 탭과 비교)"] = run(V - Bs, nm, s, 1)
    o["내 설정 전부(상위 3 탭과 비교)"] = run(V - base, nm, s, 2)
    Gd = g.to_numpy().T; o["내 설정 + 앞의 336 격자"] = run(np.vstack([V - Bs, Gd - base]), nm + ["격자|" + x for x in g.columns], s, 3)
    if w in ("H2", "N2w"):
        o["로그 차이로"] = run(L(V) - L(Bs), nm, s, 4); o["10일 묶음"] = run(V - Bs, nm, s, 5, b=10)
        keep = [i for i, x in enumerate(nm) if not x.startswith("S1c") and "모두" not in x]; o["먼저 팔기 계열만"] = run((V - Bs)[keep], [nm[i] for i in keep], s, 6)
        # 누적 우위의 부트스트랩 구간(5일 묶음)
        i = np.where(s)[0]; T = len(i); rg = np.random.default_rng(9); ix = ((rg.integers(0, T, (10000, -(-T // 5)))[:, :, None] + np.arange(5)) % T).reshape(10000, -1)[:, :T]
        for q in ("T1", "T3", "S1c"):
            d = (L(V[nm.index(q)]) - L(base))[i]; b = d[ix].sum(1); o[f"{q}/탭 자산 비"] = {"실제": round(float(np.exp(d.sum())), 3), "5~95%": [round(float(np.exp(v)), 3) for v in np.percentile(b, [5, 95])], "탭보다 못할 확률": round(float((b <= 0).mean()), 3)}
    R[w] = o
f = OUT + "/robust.json"; J = json.load(open(f, encoding="utf-8")); J["7_보정"] = R; J["설정 수"] = len(nm)
json.dump(J, open(f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, v in R.items():
    for a, b in v.items(): print(k, a, json.dumps(b, ensure_ascii=False))
