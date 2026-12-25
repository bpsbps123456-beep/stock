"""쉬는 동안 가려진 신호, 21시 첫 봉의 품질, 추세 길이의 조건부 확률, 표본 밖 여부."""
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import refute as F
import json
import sys
from unittest.mock import patch
import numpy as np, pandas as pd
E, s, raw, DAYS, IX, N, ET, MIN = F.E, F.s, F.raw, F.DAYS, F.IX, F.N, F.ET, F.MIN
R = {}
# 1) 겹쳐서 원장에 빠진 후보까지 살려 '쉬기 건당 10건'을 다시 계산
got = []; real = E.base.book
def spy(xs, *a, **k):
    xs = list(xs); out = real(xs, *a, **k); got.append((xs, out)); return out
import winrate as W
# R1 원본도 이름이 engine인 다른 모듈을 부르므로 이 폴더 것을 잠시 비킨다
sys.modules.pop('engine'); sys.path[:] = [x for x in sys.path if x != str(F.HERE.parent)]
with patch.object(E.base, "book", spy), contextlib.redirect_stdout(io.StringIO()):
    m, out, L = E.play("S")
rows = []
for r in ("r1", "low", "gap", "day", "v3"):
    fin = out["lag1", r]
    xs = next(x for x, o in got if o is fin)
    for q in xs:
        if q.entry < E.JUL or q.entry >= E.NEW: continue
        done = q.exit <= E.NEW
        rows.append(dict(world="S", rule=r, plan=q.plan, entry=q.entry, exit=q.exit if done else 0, paid=q.paid, sold=q.sold if done else float(m.mark(E.NEW)), ret=q.ret(m, E.NEW)))
c = pd.concat([pd.DataFrame(rows), s[s.rule == "astra"]], ignore_index=True)
e = (pd.to_datetime(c.entry, utc=True).dt.tz_convert(ET) + pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
c["day"] = [next(d for d in DAYS if d >= x) for x in e]
R["candidates"] = dict(all=len(c), ledger=len(s))
F.LEG = {i: F.legs(x) for i, x in zip(c.index, c.itertuples())}; F.ORD = c.sort_values("plan", kind="stable")
R["full_now"] = F.four(F.NOW); R["full_rest10"] = F.four(F.rest); R["full_rest10_lag"] = F.four(F.late)
# 2) 20~21시 경계 첫 봉
M = E.TAPES["SOXS"]; ok = np.flatnonzero(M.ok); t = M.t[ok]
tail = pd.read_csv(F.OUT / "tail.csv"); rows = []
for d in [x for x in DAYS if x >= "2026-12-02"]:
    k = t.searchsorted(F.START[IX[d]]); i = ok[k:k + 6]; p = ok[k - 1]
    f = [str(pd.Timestamp(int(M.t[j]), tz="UTC").tz_convert(ET))[5:16] for j in (p, i[0])]
    rows.append([d, *f, round(float(M.c[p]), 3), [[round(float(getattr(M, z)[j]), 3) for z in "ohlc"] for j in i]])
R["first_bars_SOXS"] = rows
v = tail[tail.symbol == "SOXS"].assign(e=lambda x: pd.to_datetime(x.t, utc=True).dt.tz_convert(ET))
v["hh"] = v.e.dt.hour; R["median_volume_by_hour"] = v.groupby("hh").v.median().to_dict()
b = pd.to_datetime(s.exit.where(s.exit > 0), utc=True).dt.tz_convert(ET); en = pd.to_datetime(s.entry, utc=True).dt.tz_convert(ET)
near = lambda x: (x.dt.hour == 21) & (x.dt.minute < 5) | (x.dt.hour == 20) & (x.dt.minute < 5)
z = s[(near(b) | near(en)) & (s.day >= "2026-11-01")]
R["edge_trades"] = z[["rule", "entry_kst", "exit_kst", "paid", "sold", "why", "ret"]].values.tolist()
# 그 거래들의 청산 30·60분 뒤 가격
R["after_edge_exit"] = [[x.rule, x.exit_kst, round(x.sold, 3), *(round(float(M.mark(x.exit + h * MIN)), 3) for h in (5, 30, 60))] for x in z.itertuples() if x.exit]
# 3) SOXX SMA20 위 구간 길이
px = W.closes(); a = px.SOXX >= px.SOXX.rolling(20).mean(); a = a[a.index >= "2026-07-01"]
g = (a != a.shift()).cumsum(); r = [(x.index[0], x.index[-1], len(x)) for _, x in a.groupby(g) if x.iloc[0]]
R["above20"] = r; pr = [x[2] for x in r[:-1]]
R["above20_cond"] = dict(prior=len(pr), ge7=sum(x >= 7 for x in pr), gt10=sum(x > 10 for x in pr))
R["win_moves"] = {f"{p}->{q}": {k: float(px[k][q] / px[k][p] - 1) for k in ("SOXX", "SOXL", "SOXS")} for p, q in (("2026-11-30", "2026-12-15"), ("2026-12-15", "2026-12-24"), ("2026-10-30", "2026-11-30"), ("2026-12-15", "2026-12-17"))}
R["sma_last"] = {n: float(px.SOXX.tail(n).mean()) for n in (5, 10, 20)}
p = F.OUT / "results/verify/refute.json"; J = json.loads(p.read_text(encoding="utf-8")); 
J["part3"] = R; p.write_bytes((json.dumps(J, ensure_ascii=False, indent=1, default=float) + "\n").encode())
for k, v in R.items(): print(k, json.dumps(v, ensure_ascii=False, default=float))
