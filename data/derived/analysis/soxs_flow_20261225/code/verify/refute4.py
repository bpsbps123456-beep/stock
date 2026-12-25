"""12/6 뒤 21시대 1분봉의 튀는 꼬리(바로 되돌아오는 고가·저가)를 세고, 잘라 낸 테이프로 두 판을 다시 돌린다."""
import io, contextlib, json, sys
with contextlib.redirect_stdout(io.StringIO()):
    import refute as F
import numpy as np, pandas as pd
import winrate as W
E, raw, DAYS, IX, N, ET, MIN = F.E, F.raw, F.DAYS, F.IX, F.N, F.ET, F.MIN
R = {}; LIM = dict(SOXS=.02, SOXL=.02, SOXX=.0067); CH = pd.Timestamp("2026-12-06 20:00", tz=ET).value; spikes = {}
for y, m in E.TAPES.items():
    k = np.flatnonzero(m.ok & (m.t >= E.JUL)); o, h, l, c = (getattr(m, z)[k] for z in "ohlc")
    pc, nc = np.r_[c[0], c[:-1]], np.r_[c[1:], c[-1]]
    top, bot = np.maximum.reduce([o, c, pc, nc]), np.minimum.reduce([o, c, pc, nc])
    up, dn = h > top * (1 + LIM[y]), l < bot * (1 - LIM[y])
    e = pd.DatetimeIndex(m.t[k], tz="UTC").tz_convert(ET); new = m.t[k] >= CH; bad = up | dn
    spikes[y] = (k, up, dn, top, bot, new)
    R[y] = dict(before=int((bad & ~new).sum()), before_minutes=int((~new).sum()), after=int((bad & new).sum()), after_minutes=int(new.sum()),
                after_clock=pd.Series(e[bad & new].strftime("%H:%M")).value_counts().head(8).to_dict(), before_clock=pd.Series(e[bad & ~new].strftime("%H:%M")).value_counts().head(6).to_dict())
m = E.TAPES["SOXS"]; k, up, dn, top, bot, new = spikes["SOXS"]; tm = m.t[k]
hit = []
for x in raw[(raw.exit > 0) & (raw.entry >= F.START[IX["2026-12-01"]])].itertuples():
    M = E.TAPES["SOXS" if x.world == "S" else "SOXL"]; K, U, D, T, B, _ = spikes["SOXS" if x.world == "S" else "SOXL"]
    j = M.t[K].searchsorted(x.exit - MIN)
    if (U | D)[j] and x.why not in ("close",) and (x.sold > T[j] or x.sold < B[j]): hit.append([x.world, x.rule, x.entry_kst, x.exit_kst, x.why, round(x.ret, 4), round(float(M.o[K][j]), 2), round(float(M.c[K][j]), 2), round(x.sold, 2)])
R["december_exits_on_spikes"] = hit
# 잘라 내고 다시
for y, m in E.TAPES.items():
    k, up, dn, top, bot, new = spikes[y]; m.h, m.l = m.h.copy(), m.l.copy(); a, b = up & new, dn & new
    m.h[k[a]] = top[a]; m.l[k[b]] = bot[b]
E.WORLD["L"]["SOXX"] = E.flip(E.TAPES["SOXX"])
sys.modules.pop("engine"); sys.path[:] = [x for x in sys.path if x != str(F.HERE.parent)]
rows = []
with contextlib.redirect_stdout(io.StringIO()):
    for w in "SL":
        m, out, _ = E.play(w); rows += E.frame(w, m, out)
d = pd.DataFrame(rows); d = d[d.case == "lag1"].reset_index(drop=True)
e = (pd.to_datetime(d.entry, utc=True).dt.tz_convert(ET) + pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
d["day"] = [next(q for q in DAYS if q >= x) for x in e]
for w in "SL":
    a, b = raw[raw.world == w], d[d.world == w]
    R["win_" + w] = {n: dict(old=F.desc(a[(a.day >= lo) & (a.day <= hi)]), clean=F.desc(b[(b.day >= lo) & (b.day <= hi)])) for n, lo, hi in F.SP if n in ("nov", "dec1", "dec2", "dec")}
    z = a.merge(b, on=["rule", "plan"], how="outer", suffixes=("_o", "_n"), indicator=True)
    z = z[(z._merge != "both") | (np.abs(z.ret_o - z.ret_n) > 1e-9)]
    R["changed_" + w] = z[["rule", "entry_kst_o", "exit_kst_o", "ret_o", "entry_kst_n", "exit_kst_n", "ret_n"]].round(4).astype(object).where(lambda x: x.notna(), None).values.tolist()
F.LEG = {i: F.legs(x) for i, x in zip(d.index, d.itertuples())}; F.ORD = d.sort_values(["plan", "world"], kind="stable")
q = d[(d.world == "S") & (d.exit > 0)].sort_values("exit", kind="stable"); x, v = q.exit.to_numpy(), q.ret.to_numpy()
cnt = np.searchsorted(x, F.asof, "right"); rest = np.array(["-" if k >= 10 and v[k - 10:k].mean() <= 0 else "S" for k in cnt])
R["clean"] = dict(now=F.four(F.NOW), soxl=F.four(np.array(["L"] * N)), rest10=F.four(rest), rest10_lag=F.four(np.r_[rest[:1], rest[:-1]]), flip10=F.four(np.where(rest == "-", "L", "S")))
R["clean_rest_days_dec"] = [a for a, b in zip(DAYS, rest) if b == "-" and a >= "2026-12-01"]
p = F.OUT / "results/verify/refute.json"; J = json.loads(p.read_text(encoding="utf-8")); J["part4"] = R
p.write_bytes((json.dumps(J, ensure_ascii=False, indent=1, default=float) + "\n").encode())
for k, v in R.items(): print(k, json.dumps(v, ensure_ascii=False, default=float))
