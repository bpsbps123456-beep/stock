"""12월을 12/9에서 끊어 보기, 주 단위 섞기 재계산."""
import io, contextlib, json
with contextlib.redirect_stdout(io.StringIO()):
    import refute as F
import numpy as np, pandas as pd
import winrate as W
s, DAYS, IX = F.s, F.DAYS, F.IX; R = {}; rng = np.random.default_rng(3); a = W.Any("S"); s["ok"] = (s.ret > 0).astype(float)
px = W.closes(); al = list(px.index)
for n, lo, hi in (("12/1~9", "2026-12-01", "2026-12-09"), ("12/10~15", "2026-12-10", "2026-12-15"), ("12/16~24", "2026-12-16", "2026-12-24"), ("12/10~24", "2026-12-10", "2026-12-24")):
    g = s[(s.day >= lo) & (s.day <= hi)]; ds = [d for d in DAYS if lo <= d <= hi]; P = []
    for x in g.itertuples():
        v = np.array([a.ret(x.rule, int((x.entry - F.START[IX[x.day]]) // F.MIN), d) for d in ds]); P.append(v[np.isfinite(v)])
    p0 = al[al.index(lo) - 1]
    draw = np.stack([rng.choice(p, 4000) for p in P])
    R[n] = dict(n=len(g), win=g.ok.mean(), ret=g.ret.mean(), any_win=np.mean([(p > 0).mean() for p in P]), any_ret=np.mean([p.mean() for p in P]),
                p_low_win=float(((draw > 0).mean(0) <= g.ok.mean()).mean()), p_low_ret=float((draw.mean(0) <= g.ret.mean()).mean()),
                **{y: float(px[y][hi] / px[y][p0] - 1) for y in ("SOXX", "SOXL", "SOXS")}, book=float(np.prod(1 + F.sim(F.NOW, 0)[0][IX[lo]:IX[hi] + 1]) - 1), by_rule=g.groupby("rule").ret.agg(["size", "sum"]).round(4).to_dict("index"))
ref = s[s.day < "2026-12-01"].groupby("rule").ok.mean(); s["gap"] = s.ok - s.rule.map(ref)
for tag, per in (("week", pd.to_datetime(s.day).dt.to_period("W-FRI").astype(str)),):
    g = s.groupby(per).agg(x=("gap", "sum"), n=("gap", "size")); last = s.groupby(per).day.max(); f = lambda k: g.x[k].sum() / g.n[k].sum() - g.x[~k].sum() / g.n[~k].sum()
    k = (last >= "2026-12-01").to_numpy(); r = f(k); sim = np.array([f(rng.permutation(k)) for _ in range(5000)])
    j = k | False; q = (last >= "2026-10-01").to_numpy()
    R["week_perm"] = dict(diff=r, p=float((sim <= r).mean()), weeks=int(k.sum()), total=len(k))
    # 가장 나쁜 연속 4주를 고른 것과 같은 잣대: 어느 4주든
    roll = [f(np.isin(np.arange(len(k)), range(i, i + 4))) for i in range(len(k) - 3)]
    R["any_4weeks"] = dict(rank_of_dec=int((np.array(roll) <= r).sum()), n=len(roll), worst=float(min(roll)))
p = F.OUT / "results/verify/refute.json"; J = json.loads(p.read_text(encoding="utf-8")); J["part5"] = R
p.write_bytes((json.dumps(J, ensure_ascii=False, indent=1, default=float) + "\n").encode())
for k, v in R.items(): print(k, json.dumps(v, ensure_ascii=False, default=float))
print([k for k in J if k.startswith("part")])
