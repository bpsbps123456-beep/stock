"""구간별 합성 수익과 SOXL·SOXS 보유, SOXL 우세 구간의 성적, 지표별 12월 거래."""
import numpy as np
import pandas as pd

import engine as E
import switch as S
from engine import NAME, NEW, OUT, RULES
from winrate import DAYS, START, closes, load

d, px = load(), closes()
b = S.Book(d)
N = len(DAYS)
rng = {"7~9월": ("2026-07-01", "2026-09-30"), "10월": ("2026-10-01", "2026-10-31"), "11월": ("2026-11-01", "2026-11-30"),
       "12/1~15": ("2026-12-01", "2026-12-15"), "12/16~24": ("2026-12-16", "2026-12-24"),
       "우세 7/30~8/18": ("2026-07-30", "2026-08-18"), "우세 9/14~10/5": ("2026-09-14", "2026-10-05"),
       "SMA20 위 9/17~10/9": ("2026-09-17", "2026-10-09"), "SMA20 위 8/6~18": ("2026-08-06", "2026-08-18")}
side = S.rules(b, px)[0]["쉬기 건당 10건"]
c = px.copy()
rows = []
for k, (lo, hi) in rng.items():
    ix = [i for i, x in enumerate(DAYS) if lo <= x <= hi]
    a, z = ix[0], ix[-1] + 1
    out = dict(window=k, days=z - a)
    for n, s in (("SOXS판", np.zeros(N)), ("SOXL판", np.ones(N)), ("쉬기", side)):
        out[n] = np.prod(1 + b.path(s, a)[0][a:z]) - 1
    p = c.index.get_loc(DAYS[a])
    q = c.index.get_loc(DAYS[z - 1])
    for s in ("SOXX", "SOXL", "SOXS"):
        out[s] = c[s].iloc[q] / c[s].iloc[p - 1] - 1
    rows.append(out)
t = pd.DataFrame(rows)
t.to_csv(OUT / "results/spells.csv", index=False, float_format="%.6g", lineterminator="\n")
print(t.round(3).to_string())
g = d[d.world == "S"].groupby(["rule", "win"]).agg(n=("ok", "size"), k=("ok", "sum"), ret=("ret", "sum")).unstack("win")
g.index = [NAME[r] for r in g.index]
print(g.round(3).to_string())
q = d[(d.world == "S") & (d.day >= "2026-12-16")].groupby("rule").ret.agg(["size", "sum"])
print(q)
