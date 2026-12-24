"""무작위 3종목 2,000회(시드 20261225) 대비 S3·S4 H2·N2 백분위, 독립 구현."""
import json, numpy as np, pandas as pd
import recalc_indep as r
F, R = r.run(); D = pd.DataFrame(json.load(open(r.OUT/'recalc_indep.json', encoding='utf-8'))['daily']); out = {}
for ex in ('1000', 'next'):
    b = R[[(t, 0, ex) for t in (1, 2, 3, 5)]].mean(axis=1); g = np.random.default_rng(20261225); ds = list(D.index); cols = []
    for d in ds:
        v = b.loc[d].to_numpy(); cols.append(v[g.random((2000, len(v))).argpartition(3, axis=1)[:, :3]].mean(axis=1))
    X = np.array(cols).T; n2 = np.array([d >= '2026-11-02' for d in ds])
    for s in ('S3', 'S4'):
        y = D[[f'{s}|TP{t}|SL0|{ex}' for t in (1, 2, 3, 5)]].mean(axis=1).to_numpy()
        for w, m in (('H2', n2 | True), ('N2', n2)): out[f'{s} {ex} {w}'] = round(float((np.prod(1+X[:, m], axis=1) < np.prod(1+y[m])).mean()*100), 1)
print(out); json.dump(out, open(r.OUT/'random_indep.json', 'w'))
