"""C1~C4 반박: 집중도, 물살 분해, 표본 밖, 자료 원천, 배당락. (refute.py의 표를 다시 쓴다)"""
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import refute as F
import json, time
import numpy as np, pandas as pd
from scipy.stats import fisher_exact
import winrate as W
E, S, s, raw, DAYS, IX, N, ET, MIN = F.E, F.S, F.s, F.raw, F.DAYS, F.IX, F.N, F.ET, F.MIN
R = {}; rng = np.random.default_rng(11); t0 = time.time()
s["ok"] = s.ret > 0
CUT = {n: (a, b) for n, a, b in F.SP}
sub = lambda q, n: q[(q.day >= CUT[n][0]) & (q.day <= CUT[n][1])]
R["c1"] = {n: F.desc(sub(s, n)) for n in CUT}
# 구간 차이: 단순 검정과 날짜 묶음
def fis(a, b): return float(fisher_exact([[a.ok.sum(), (~a.ok).sum()], [b.ok.sum(), (~b.ok).sum()]])[1])
R["fisher_dec_vs"] = {n: [float(sub(s, "dec").ok.mean() - sub(s, n).ok.mean()), fis(sub(s, "dec"), sub(s, n))] for n in ("jul_sep", "oct", "nov", "jul_nov")}
q = s[s.exit > 0].sort_values("exit"); roll = q.ok.rolling(20).mean()
R["roll20"] = dict(last=float(roll.iloc[-1]), min=float(roll.min()), min_at=q.exit_kst.iloc[int(np.nanargmin(roll))], low_before_dec=float(roll[q.exit < E.CLOSES[E.CLOSES.searchsorted(F.START[IX["2026-12-01"]])]].min()))
# 집중도
for n, a, b in (("nov", "2026-11-02", "2026-11-30"), ("dec", "2026-12-01", "2026-12-24")):
    ia, ib = IX[a], IX[b] + 1
    r = F.sim(F.NOW, ia)[0][ia:ib]; o = np.argsort(-r); g = s[(s.day >= a) & (s.day <= b)].sort_values("ret", ascending=False)
    ex = lambda k: float(np.prod(1 + np.delete(r, o[:k])) - 1)
    R["conc_" + n] = dict(total=F.cum(r), days=len(r), best=[[DAYS[ia + i], round(float(r[i]), 4)] for i in o[:5]], ex_best={k: ex(k) for k in (1, 3, 5)},
        n=len(g), sum_ret=float(g.ret.sum()), top5_sum=float(g.ret.head(5).sum()), top10_sum=float(g.ret.head(10).sum()),
        by_rule=g.groupby("rule").ret.agg(["size", "sum"]).round(4).to_dict("index"),
        drop_top5=float(np.prod(1 + F.sim(F.NOW, ia, set(g.index[:5]))[0][ia:ib]) - 1), drop_top10=float(np.prod(1 + F.sim(F.NOW, ia, set(g.index[:10]))[0][ia:ib]) - 1))
# 물살
A = {}
def pool(w):
    a = W.Any(w); z = raw[raw.world == w]; M = {}
    off = ((z.entry - np.array([F.START[IX[d]] for d in z.day])) // MIN).to_numpy()
    for i, r, o, d in zip(z.index, z.rule, off, z.day):
        n = next(n for n in ("jul_sep", "oct", "nov", "dec1", "dec2") if CUT[n][0] <= d <= CUT[n][1])
        days = [x for x in DAYS if CUT[n][0] <= x <= CUT[n][1]]
        v = np.array([a.ret(r, int(o), x) for x in days]); own = np.array([x == d for x in days])
        M[i] = (n, v[np.isfinite(v)], v[np.isfinite(v) & ~own])
    return z, M
R["tide"] = {}
for w in "SL":
    z, M = pool(w)
    f = pd.DataFrame({i: dict(win=m[0], day=z.day[i], rule=z.rule[i], ok=float(z.ret[i] > 0), ret=z.ret[i], anyw=(m[1] > 0).mean(), anyr=m[1].mean(), loow=(m[2] > 0).mean(), loor=m[2].mean()) for i, m in M.items()}).T
    for c in ("ok", "ret", "anyw", "anyr", "loow", "loor"): f[c] = f[c].astype(float)
    A[w] = f; out = {}
    for n, g in f.groupby("win"):
        e, el, er, erl = g.ok - g.anyw, g.ok - g.loow, g.ret - g.anyr, g.ret - g.loor
        by = pd.DataFrame(dict(el=el, erl=erl, day=g.day)).groupby("day").agg(a=("el", "sum"), b=("erl", "sum"), n=("el", "size"))
        k = rng.integers(0, len(by), (4000, len(by))); m = by.n.to_numpy()[k].sum(1)
        out[n] = dict(n=len(g), win=g.ok.mean(), any=g.anyw.mean(), edge=e.mean(), edge_loo=el.mean(), edge_loo_ci=np.quantile(by.a.to_numpy()[k].sum(1) / m, [.05, .95]).tolist(),
                      ret_edge=er.mean(), ret_edge_loo=erl.mean(), ret_edge_loo_ci=np.quantile(by.b.to_numpy()[k].sum(1) / m, [.05, .95]).tolist())
    R["tide"][w] = out
    R["tide"][w + "_rule"] = f.assign(e=f.ret - f.loor, ew=f.ok - f.loow, late=f.win.eq("dec2")).groupby("rule")[["ew", "e"]].mean().round(4).to_dict("index")
t = R["tide"]["S"]
R["decomp"] = {f"{a}->{b}": dict(drop=t[b]["win"] - t[a]["win"], tide=t[b]["any"] - t[a]["any"], edge=t[b]["edge"] - t[a]["edge"]) for a, b in (("oct", "dec1"), ("nov", "dec1"), ("oct", "dec2"), ("nov", "dec2"), ("jul_sep", "dec1"), ("jul_sep", "dec2"))}
px = W.closes()
# 주별 아무 날 승률의 지속성은 실제 거래 승률로 대신: 이번 주와 다음 주
wk = s.assign(w=pd.to_datetime(s.day).dt.to_period("W-FRI")).groupby("w").agg(ok=("ok", "mean"), ret=("ret", "mean"), n=("ok", "size"))
R["weekly_autocorr"] = dict(win=float(wk.ok.corr(wk.ok.shift(1))), ret=float(wk.ret.corr(wk.ret.shift(1))), weeks=len(wk))
# C6에서 12/16~24를 뺀 비교
bk = S.Book(W.load()); side = S.rules(bk, px)[0]; ia = F.WIN["nov"]; ib = F.WIN["late"]; c = {}
for n, y in side.items():
    if n in ("쉬기 SMA10", "쉬기 SMA20"): continue
    f = (np.asarray(y) != 0).astype(int)
    p = [float(np.prod(1 + bk.path(k, a)[0][a:b]) - 1) for k in (f, -f) for a, b in ((ia, N), (ia, ib))]
    c[n] = [round(x, 4) for x in p]
v = np.array(list(c.values()))
R["c6_unique"] = dict(n=len(v), order="flip nov~24, flip nov~12/15, rest nov~24, rest nov~12/15", rows=c, flip_wins=int((v[:, 0] > v[:, 2] + 1e-9).sum()), rest_wins=int((v[:, 2] > v[:, 0] + 1e-9).sum()),
    flip_wins_to1215=int((v[:, 1] > v[:, 3] + 1e-9).sum()), rest_wins_to1215=int((v[:, 3] > v[:, 1] + 1e-9).sum()))
# 원천: 시간대별 봉 채움과 진입
et = lambda t: pd.DatetimeIndex(np.asarray(t), tz="UTC").tz_convert(ET)
m = E.TAPES["SOXS"]; keep = (m.t >= F.START[IX["2026-11-16"]]) & m.ok & (m.t < E.NEW)
h = et(m.t[keep]); d = (h + pd.Timedelta(hours=4)).strftime("%Y-%m-%d"); nt = (h.hour >= 20) | (h.hour < 4)
b = pd.DataFrame(dict(d=d, nt=nt)).groupby(["d", "nt"]).size().unstack(fill_value=0); R["bars_night_day"] = {k: [int(x) for x in r] for k, r in zip(b.index, b.to_numpy())}
nite = lambda q: (q.hour >= 20) | (q.hour < 4)
R["night_entries"] = {n: dict(night=F.desc(g[nite(g)]), day=F.desc(g[~nite(g)])) for n, g in (("nov", sub(s, "nov")), ("dec 1-4", s[(s.day >= "2026-12-01") & (s.day <= "2026-12-04")]), ("dec 7-15", s[(s.day >= "2026-12-07") & (s.day <= "2026-12-15")]), ("dec 16-24", sub(s, "dec2")), ("jul_nov", sub(s, "jul_nov")))}
# 배당락: 세션 경계에서 SOXS·SOXL이 SOXX의 3배와 어긋난 폭
def px_at(sym, t, right=False):
    m = E.TAPES[sym]; ok = np.flatnonzero(m.ok); k = m.t[ok].searchsorted(t)
    return float(m.o[ok[k]]) if right else float(m.c[ok[k - 1]])
rows = []
for i in range(IX["2026-11-23"], N):
    t = F.START[i]
    for nm, a0, b0 in (("20h", t, t), ("16h~익일 09:30", None, None)):
        if nm == "20h": r = {y: px_at(y, b0, True) / px_at(y, a0) - 1 for y in ("SOXS", "SOXL", "SOXX")}
        else:
            k = E.OPENS.searchsorted(t); r = {y: px_at(y, E.OPENS[k], True) / px_at(y, E.CLOSES[k - 1]) - 1 for y in ("SOXS", "SOXL", "SOXX")}
        rows.append([DAYS[i], nm, *(round(1e4 * r[y], 1) for y in r), round(1e4 * (r["SOXS"] + r["SOXL"]), 1), round(1e4 * (r["SOXL"] - 3 * r["SOXX"]), 1), round(1e4 * (r["SOXS"] + 3 * r["SOXX"]), 1)])
R["exdiv_bp[S,L,X,S+L,L-3X,S+3X]"] = rows
cc = px.pct_change().loc["2026-11-23":]; R["close_resid_bp"] = {k: [round(1e4 * (x.SOXL - 3 * x.SOXX), 1), round(1e4 * (x.SOXS + 3 * x.SOXX), 1)] for k, x in cc.iterrows()}
R["dec2_trades"] = {w: raw[(raw.world == w) & (raw.day >= "2026-12-10")].sort_values("entry")[["rule", "entry_kst", "exit_kst", "ret"]].round(4).values.tolist() for w in "SL"}
R["soxx"] = px.SOXX.loc["2026-12-10":].to_dict(); R["sec"] = time.time() - t0
p = F.OUT / "results/verify/refute.json"; J = json.loads(p.read_text(encoding="utf-8")); J["part2"] = R
p.write_bytes((json.dumps(J, ensure_ascii=False, indent=1, default=float) + "\n").encode())
for k, v in R.items(): print(k, json.dumps(v, ensure_ascii=False, default=float))
