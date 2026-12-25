"""advocate.py 결과의 점검(새 설정 없음): 5분봉 10:00 값 대조, 급등 종목 시간대별 손익, 앞 구간에서 고른 금리 규칙 하나의 무작위 백분위. 출력 ../../results/verify/advocate_check.json"""
import json
import os
import runpy
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
import io, contextlib  # noqa: E401,E402
with contextlib.redirect_stdout(io.StringIO()):
    m = runpy.run_path(os.path.join(HERE, "advocate.py"))
c, dy, S, g, op, r10, rn, xx, base, T1, R, EXP, v11, rng = (m[k] for k in ("c", "dy", "S", "g", "op", "r10", "rn", "xx", "base", "T1", "R", "EXP", "r11", "rng"))
o = {}
b5 = pd.read_parquet(os.path.join(c.F, "cache", "exit", "bars5m_ext.parquet"), columns=["symbol", "t", "c"])
b5 = b5[b5.symbol.isin(set(g[S["H2"]][:, :3].ravel()))]
mm = b5.t.dt.hour * 60 + b5.t.dt.minute
b5 = b5[(mm >= 570) & (mm < 600)].assign(d=lambda z: z.t.dt.strftime("%Y-%m-%d")).sort_values("t").groupby(["d", "symbol"]).c.last()
df = [abs(b5[(dy[s], g[s, j])] / op[(dy[s], g[s, j])] - 1 - r10[s, j]) for s in np.where(S["H2"])[0] for j in range(3) if (dy[s], g[s, j]) in b5.index]
o["5분봉 10:00과 1분봉 10:00 차이%p"] = {"최대": max(df) * 100, "평균": float(np.mean(df)) * 100, "n": len(df)}
z = S["7~10월"]
f = xx[z, :3] >= .05
t = lambda a: float(a.mean() * 100)
A, B, N = r10[z, :3][f], v11[z][f], rn[z, :3][f]
o["7~10월 상위 3 급등(+5%↑) 평균%"] = {"n": int(f.sum()), "09:30→10:00": t(A), "10:00→11:00": t((1 + B) / (1 + A) - 1), "11:00→다음 시가": t((1 + N) / (1 + B) - 1), "10:00→다음 시가": t((1 + N) / (1 + A) - 1)}
o["달별 T1"] = {}
su = R["f|T1을 실제 한국 24:00에(여름 11:00 ET)"]
for mo in ("2026-07", "2026-08", "2026-09", "2026-10"):
    q = np.array([d[:7] == mo for d in dy])
    o["달별 T1"][mo] = {"탭": c.cum(base[q]), "10:00 ET": c.cum(T1[q]), "실제 24:00": c.cum(su[q])}
o["여름 24:00판 기준 대비 7월 이후"] = {"차이합%p": float((su - base)[S["H2"]].sum() * 100), "좋은3일빼면": float(np.sort((su - base)[S["H2"]])[:-3].sum() * 100)}
k = "a|5년물|반전 뒤 5일 쉬기|5"
for w in ("7~10월", "N2w"):
    ix = np.where(S[w])[0]
    e = EXP[k][ix]
    v = np.array([c.cum(e[c.block_perm(len(ix), rng)] * base[ix]) for _ in range(5000)])
    o[f"5년물 반전·5일 시차|{w}"] = {"실제": c.cum(e * base[ix]), "비중": float(e.mean()), "백분위": float((v < c.cum(e * base[ix])).mean() * 100), "섞은 중앙": float(np.median(v))}
d = (T1 - base)[S["N2w"]]
i = np.argsort(-d)[:4]
o["T1 이득 큰 날(11월 이후)"] = [[str(dy[S["N2w"]][j]), round(float(d[j]) * 100, 2)] for j in i]
o["T1 이득 합(11월 이후)%p"] = float(d.sum() * 100)
json.dump(o, open(os.path.join(c.RES, "verify", "advocate_check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(o, ensure_ascii=False, indent=1))
