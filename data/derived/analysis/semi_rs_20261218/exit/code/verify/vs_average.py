"""'평균보다 못 나온다' 판정: 연속 n건, 월별, 집중 비용(무작위 3종목), 40건 점검의 가려내는 힘. run.py 를 부르지 않고 따로 계산한다."""
import json, os
import numpy as np, pandas as pd
X = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(X, "..", "cache", "exit"); RES = os.path.join(X, "results")
W = {"H2": ("2026-07-01", "2026-12-22"), "N2": ("2026-11-02", "2026-12-22"), "Q3": ("2026-07-01", "2026-09-30"),
     "Q4": ("2026-10-01", "2026-12-22"), "PRE": ("2026-07-01", "2026-10-30")}
B, SEED = 5000, 20261224
cum = lambda r, ax=-1: np.prod(1 + np.asarray(r, float), axis=ax) - 1
def nw(x, lag=5):
    e = x - x.mean(); n = len(x)
    s = e @ e / n + sum(2 * (1 - j / (lag + 1)) * (e[j:] @ e[:-j]) / n for j in range(1, lag + 1))
    return x.mean() / np.sqrt(s / n)
out = {}
# ---- 시가 판을 직접 만든다
b = pd.read_parquet(os.path.join(CACHE, "bars1m_open.parquet"), columns=["symbol", "t", "o", "v"])
t = b.t.dt.tz_convert("America/New_York"); b["d"] = t.dt.strftime("%Y-%m-%d"); b["m"] = t.dt.hour * 60 + t.dt.minute
b = b[(b.m >= 570) & (b.m < 600) & (b.v > 0)].sort_values(["symbol", "d", "m"])
f = b.groupby(["symbol", "d"]).first()
O = f.o.unstack("d"); M0 = f.m.unstack("d"); days = list(O.columns)
mem = json.load(open(os.path.join(RES, "members_h2.json"), encoding="utf-8"))
ent = sorted((v["entry"], v) for v in mem.values() if v["entry"] <= "2026-12-23") if False else sorted([(v["entry"], v) for v in mem.values() if v["entry"] <= "2026-12-23"], key=lambda z: z[0])
E, X3, EW, RM, P3, SYM, late = [], [], [], [], [], [], 0
for e, v in ent:
    i = days.index(e); r = (O[days[i + 1]] / O[e] - 1)
    m = r.reindex(v["members"]); E.append(e); RM.append(m.to_numpy()); SYM.append(v["members"])
    P3.append([v["members"].index(s) for s in v["ranking"][:3]])
    X3.append(r.reindex(v["ranking"][:3]).mean()); EW.append(m.mean())
    late += int((M0[e].reindex(v["members"]) > 570).sum())
E = np.array(E); x, y = np.array(X3), np.array(EW); RM = np.array(RM); d = x - y
c1 = pd.read_csv(os.path.join(RES, "daily.csv"), index_col=0).D2_OPEN; c2 = pd.read_csv(os.path.join(RES, "daily_ew.csv"), index_col=0).D2_OPEN
led = [json.loads(l) for l in open(os.path.join(X, "../../../desk/semi_accel/n100/paper_ledger.jsonl"), encoding="utf-8") if l.strip()]
out["check"] = {"n": len(E), "sessions_consecutive": all(days.index(E[i + 1]) == days.index(E[i]) + 1 for i in range(len(E) - 1)),
  "max_diff_top3_vs_csv": float(np.abs(x - c1.loc[E].to_numpy()).max()), "max_diff_ew_vs_csv": float(np.abs(y - c2.loc[E].to_numpy()).max()),
  "missing_member_returns": int(np.isnan(RM).sum()), "entry_open_after_0930": late, "max_abs_member_ret": float(np.nanmax(np.abs(RM))),
  "ledger_vs_mine": [[l["entry_date"], l["ret"], float(x[E == l["entry_date"]][0]), l["ew"], float(y[E == l["entry_date"]][0])] for l in led]}
lt, le = cum([l["ret"] for l in led]), cum([l["ew"] for l in led]); live = lt - le
out["live"] = {"top3": lt, "ew": le, "diff_pp": live * 100}
ix = {w: np.where((E >= a) & (E <= z))[0] for w, (a, z) in W.items()}
# ---- 1) 연속 n건
q = {}
for w in ("H2", "N2", "PRE"):
    a, z = x[ix[w]], y[ix[w]]; q[w] = {"n_days": len(a)}
    for n in (2, 3, 5, 10, 20, 40):
        if len(a) >= n:
            dd = np.array([cum(a[i:i + n]) - cum(z[i:i + n]) for i in range(len(a) - n + 1)])
            q[w][n] = {"windows": len(dd), "nonoverlap": len(a) // n, "behind": float((dd <= 0).mean()), "live_pctile": float((dd <= live + 1e-12).mean() * 100),
                       "median_pp": float(np.median(dd) * 100)}
            if w != "PRE":
                k = np.array([not any(E[ix[w]][i + j] >= "2026-12-21" for j in range(n)) for i in range(len(dd))])
                if k.any(): q[w][n]["live_pctile_excl_live"] = float((dd[k] <= live).mean() * 100)
out["q1"] = q
# ---- 2) 월별·구간별
def desc(i):
    a, z = x[i], y[i]; g = a - z; lg = np.log1p(a) - np.log1p(z); o = np.argsort(-lg)
    r = {"n": len(i), "top3": cum(a) * 100, "ew": cum(z) * 100, "diff_pp": (cum(a) - cum(z)) * 100, "mean_excess_pp": g.mean() * 100, "sd_pp": g.std(ddof=1) * 100,
         "t": g.mean() / g.std(ddof=1) * np.sqrt(len(g)), "t_log": lg.mean() / lg.std(ddof=1) * np.sqrt(len(g)), "win_days": float((g > 0).mean())}
    if len(i) > 10: r["nw_t"] = nw(g); r["nw_t_log"] = nw(lg)
    for k in (1, 3):
        s = np.delete(np.arange(len(i)), o[:k]); s2 = np.delete(np.arange(len(i)), o[-k:])
        r[f"diff_wo_best{k}"] = (cum(a[s]) - cum(z[s])) * 100; r[f"diff_wo_worst{k}"] = (cum(a[s2]) - cum(z[s2])) * 100
        if k == 3: r["t_wo_best3"] = g[s].mean() / g[s].std(ddof=1) * np.sqrt(len(s))
    r["best3"] = [[E[i][j], round(g[j] * 100, 2)] for j in o[:3]]
    return r
out["q2"] = {"month": {f"2026-{m:02d}": desc(np.where((np.char.startswith(E, f"2026-{m:02d}")) & (E <= "2026-12-22"))[0]) for m in range(7, 13)},
             "win": {w: desc(ix[w]) for w in W}}
# 11월 이후를 뒤에서 골랐다는 점: 7월 이후 하루 초과를 순서만 섞었을 때 가장 좋은 연속 36일의 t 분포
rng = np.random.default_rng(SEED); g = d[ix["H2"]]; n2 = len(ix["N2"])
def roll_t(G):
    c = np.cumsum(np.pad(G, ((0, 0), (1, 0))), 1); c2 = np.cumsum(np.pad(G ** 2, ((0, 0), (1, 0))), 1)
    m = (c[:, n2:] - c[:, :-n2]) / n2; s2 = ((c2[:, n2:] - c2[:, :-n2]) / n2 - m ** 2) * n2 / (n2 - 1); return m / np.sqrt(s2 / n2)
perm = np.array([rng.permutation(g) for _ in range(B)]); rt = roll_t(perm)
out["q2"]["regime_perm"] = {"obs_last36_t": float(roll_t(g[None])[0, -1]), "p_last36": float((rt[:, -1] >= roll_t(g[None])[0, -1]).mean()), "p_any36": float((rt.max(1) >= roll_t(g[None])[0, -1]).mean())}
# ---- 3) 무작위 3종목
rng = np.random.default_rng(SEED); N = len(E); u = rng.random((B, N, 100)); u[:, np.isnan(RM)] = 9
pk = np.argpartition(u, 3, axis=2)[:, :, :3]; del u
RR = RM[np.arange(N)[None, :, None], pk].mean(2)             # [B, N]
# 변동성 맞춘 무작위: 고른 종목마다 기간 전체 시가→시가 표준편차가 가장 가까운 15종목 중 하나(설명용, 사후 값)
o2 = O.pct_change(axis=1, fill_method=None).loc[:, "2026-07-02":"2026-12-22"]; sdv = o2.std(axis=1)
RV = np.zeros((B, N)); sdp, sdu = [], []
for j in range(N):
    s = sdv.reindex(SYM[j]).to_numpy(); used = np.full((B, 3), -1); sdp.append(s[P3[j]].mean()); sdu.append(np.nanmean(s))
    for h, p in enumerate(P3[j]):
        near = np.argsort(np.where(np.isnan(RM[j]), 9, np.abs(s - s[p])))[:15]; near = near[near != p][:14] if False else near
        c = near[rng.random((B, len(near))).argsort(1)]
        for col in range(h):                                   # 같은 날 중복이면 다음 후보
            pass
        bad = (c[:, :, None] == used[:, None, :]).any(2); used[:, h] = c[np.arange(B), bad.argmin(1)]
    RV[:, j] = RM[j][used].mean(1)
q3 = {}
for w in ("H2", "N2", "Q3", "Q4", "PRE"):
    i = ix[w]; a, z = x[i], y[i]; r = cum(RR[:, i]); rv = cum(RV[:, i])
    q3[w] = {"sum_arith_excess_pp": (a - z).sum() * 100, "sum_log_excess_pp": (np.log1p(a) - np.log1p(z)).sum() * 100,
      "vol_drag_top3_pp": (a - np.log1p(a)).sum() * 100, "vol_drag_ew_pp": (z - np.log1p(z)).sum() * 100, "cum_diff_pp": (cum(a) - cum(z)) * 100,
      "sd_top3": a.std(ddof=1) * 100, "sd_ew": z.std(ddof=1) * 100, "sd_rand_median": float(np.median(RR[:, i].std(1, ddof=1)) * 100), "sd_randvol_median": float(np.median(RV[:, i].std(1, ddof=1)) * 100),
      "rand_vol_drag_median_pp": float(np.median((RR[:, i] - np.log1p(RR[:, i])).sum(1)) * 100),
      "top3": cum(a) * 100, "ew": cum(z) * 100, "rand_mean": r.mean() * 100, "rand_median": float(np.median(r)) * 100, "rand_p5": float(np.percentile(r, 5)) * 100, "rand_p95": float(np.percentile(r, 95)) * 100,
      "pctile": float((r < cum(a)).mean() * 100), "rand_behind_ew": float((r <= cum(z)).mean() * 100),
      "vol_matched": {"mean": rv.mean() * 100, "median": float(np.median(rv)) * 100, "pctile": float((rv < cum(a)).mean() * 100), "behind_ew": float((rv <= cum(z)).mean() * 100)}}
q3["sd_of_picked_vs_universe_pct"] = [float(np.mean(sdp) * 100), float(np.mean(sdu) * 100)]
out["q3"] = q3
# 무작위 3종목의 연속 n건 뒤짐 비율
out["rand_behind_n"] = {w: {n: float(np.mean([(cum(RR[:, ix[w]][:, i:i + n]) <= cum(y[ix[w]][i:i + n])).mean() for i in range(len(ix[w]) - n + 1)])) for n in (2, 5, 10, 20, 40) if len(ix[w]) >= n} for w in ("H2", "N2", "PRE")}
# ---- 4) 40건 점검
def blocks(n, L, rng, bl=5):
    st = rng.integers(0, n, (B, int(np.ceil(L / bl)))); return ((st[:, :, None] + np.arange(bl)) % n).reshape(B, -1)[:, :L]
q4 = {}
for w in ("H2", "N2", "PRE"):
    i = ix[w]; rng = np.random.default_rng(SEED + 1); J = i[blocks(len(i), 40, rng)]; J8 = J[:, :38]
    row = np.arange(B)[:, None]; xy = cum(y[J]); o = {}
    for nm, T in (("rule", x[J]), ("random3", RR[row, J]), ("random3_volmatched", RV[row, J])):
        o[nm] = {"p_review": float((cum(T) <= xy).mean()), "p_review_given_live2": float(((1 + cum(T[:, :38])) * (1 + lt) <= (1 + cum(y[J8])) * (1 + le)).mean()), "median_diff_pp": float(np.median(cum(T) - xy) * 100)}
    o["LR_review"] = o["random3"]["p_review"] / max(o["rule"]["p_review"], 1e-9); o["LR_keep"] = (1 - o["rule"]["p_review"]) / (1 - o["random3"]["p_review"])
    o["post_real_if_keep_50prior"] = o["LR_keep"] / (1 + o["LR_keep"])
    # 초과가 원래 크기의 절반일 때
    half = x[J] - d[i].mean() / 2; o["rule_half_edge_p_review"] = float((cum(half) <= xy).mean())
    q4[w] = o
# 하루 초과가 얼마여야 40건 점검에서 80% 유지? (H2 흩어짐 유지, 평균만 옮김)
i = ix["H2"]; J = i[blocks(len(i), 40, np.random.default_rng(SEED + 1))]; m = d[i].mean()
q4["p_review_by_true_daily_excess_pp"] = {str(k): float((cum(x[J] - m + k / 100) <= cum(y[J])).mean()) for k in (0, .13, .25, .5, .75, 1.0, 1.15)}
q4["p_review_by_records_H2shape"] = {}
for L in (40, 80, 120, 250):
    JL = i[blocks(len(i), L, np.random.default_rng(SEED + 2))]
    q4["p_review_by_records_H2shape"][L] = {str(k): float((cum(x[JL] - m + k / 100) <= cum(y[JL])).mean()) for k in (0, .25, .5, 1.0)}
out["q4"] = q4
s = d[ix["H2"]].std(ddof=1); out["q4"]["n_for_t2_at"] = {str(k): float((2 * s / (k / 100)) ** 2) for k in (.13, .25, .5, 1.0)}
json.dump(out, open(os.path.join(RES, "verify", "vs_average.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
rd = lambda o: {k: rd(v) for k, v in o.items()} if isinstance(o, dict) else [rd(v) for v in o] if isinstance(o, list) else round(float(o), 4) if isinstance(o, (float, np.floating)) else o
for k, v in rd(out).items():
    print("##", k)
    if isinstance(v, dict):
        for a, c in v.items(): print(a, c)
    else: print(v)
