"""'개장 첫 1분' 주장 반박 점검 1: 첫 체결 가격·대조군·구간·집중도. 출력 ../../results/verify/first_minute_check.json"""
import json, os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); X = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(X, "code"))
import run as M
T0 = time.time(); RNG = np.random.default_rng(20261224)
W = {"H2": M.WINS["H2"], "N2": M.WINS["N2"], "Q3": M.WINS["Q3"], "Q4": M.WINS["Q4"], "10월": ("2026-10-01", "2026-10-31"),
     "11월": ("2026-11-01", "2026-11-30"), "12월": ("2026-12-01", "2026-12-22"), "7~10월(N2 앞)": ("2026-07-01", "2026-10-31")}
p = M.Px()
mem = json.load(open(os.path.join(M.RES, "members_h2.json"), encoding="utf-8"))
ent = {v["entry"]: v for v in mem.values() if v["entry"] <= "2026-12-22"}
days = sorted(ent); D = [p.di[e] for e in days]
P = np.array([[p.si[s] for s in ent[e]["ranking"][:3]] for e in days])
R10 = [[p.si[s] for s in ent[e]["ranking"][3:10] if s in p.si] for e in days]
ALL = [np.array([p.si[s] for s in ent[e]["members"] if s in p.si]) for e in days]
O = p.O; C1 = p.C1; out = {}

def stat(x):
    x = pd.Series(np.asarray(x, float), index=days); r = {}
    for w, (a, b) in W.items():
        q = x.loc[a:b].dropna()
        r[w] = {"n": len(q), "mean_pp": q.mean() * 100, "nw_t": M.nw_t(q.to_numpy()), "median_pp": q.median() * 100, "pos": float((q > 0).mean()),
                "wo3_pp": np.sort(q)[:-3].mean() * 100, "wo_both3_pp": np.sort(q)[3:-3].mean() * 100}
    return r
def pick(a): return np.array([np.nanmean(a[P[j], d]) for j, d in enumerate(D)])
def ew(a): return np.array([np.nanmean(a[ALL[j], d]) for j, d in enumerate(D)])
def ex(a): return pick(a) - ew(a)
def cumw(x):
    s = pd.Series(x, index=days); return {w: M.cum(s.loc[a:b].dropna()) for w, (a, b) in W.items()}

r1 = C1[:, :, 0] / O - 1
out["excess_first_min"] = stat(ex(r1))
# 1. 첫 체결 대 다른 시가 자료
dd = pd.read_parquet(os.path.join(M.F, "cache", "alp1d_wide.parquet"), columns=["symbol", "date", "Open", "Close"])
dd = dd[(dd.date >= "2026-04-01") & dd.symbol.isin(p.sym)]
def grid(d, c): return d.pivot(index="date", columns="symbol", values=c).reindex(index=p.days, columns=p.sym).to_numpy().T
OA = grid(dd, "Open")
yr = []
for s in p.sym:
    f = os.path.join(M.F, "cache", "yf60m_wide", s + ".parquet")
    if os.path.exists(f):
        y = pd.read_parquet(f); y.columns = [str(c).lower() for c in y.columns]
        tcol = y.index if isinstance(y.index, pd.DatetimeIndex) else pd.DatetimeIndex(pd.to_datetime(y[[c for c in y.columns if c in ("t", "datetime", "ts", "date", "time")][0]], utc=True))
        t = tcol.tz_convert("America/New_York") if tcol.tz is not None else tcol
        k = (t.hour == 9) & (t.minute == 30)
        o = y["o" if "o" in y.columns else "open"].to_numpy()[k]
        yr.append(pd.DataFrame({"symbol": s, "date": t[k].strftime("%Y-%m-%d"), "Open": o}))
yd = pd.concat(yr).drop_duplicates(["symbol", "date"]); OY = grid(yd, "Open")
OY = np.where(np.abs(OY / O - 1) < .1, OY, np.nan)   # 분할 조정 차이 제거
out["open_sources"] = {}
for nm, A in (("Alpaca 일봉 시가", OA), ("Yahoo 60분봉 09:30 시가", OY)):
    df = O / A - 1; x = np.array([df[P[j], d] for j, d in enumerate(D)]).ravel(); x = x[np.isfinite(x)]
    # 같은 종목·날만 쓰는 비교
    ok = np.isfinite(A) & np.isfinite(O)
    a1 = np.where(ok, C1[:, :, 0] / np.where(ok, A, 1) - 1, np.nan); b1 = np.where(ok, r1, np.nan)
    same = np.where(ok & (np.abs(df) < 1e-4), r1, np.nan); diff = np.where(ok & (np.abs(df) >= 1e-4), r1, np.nan)
    out["open_sources"][nm] = {"n_pick": len(x), "within1bp": float((np.abs(x) < 1e-4).mean()), "mean_bp": x.mean() * 1e4, "median_abs_bp": np.median(np.abs(x)) * 1e4,
        "p95_abs_bp": np.quantile(np.abs(x), .95) * 1e4, "first_min_from_this_open": stat(ex(a1)), "same_sample_from_1m_open": stat(ex(b1)),
        "pick_mean_when_same_pp": np.nanmean([same[P[j], d] for j, d in enumerate(D)]) * 100, "pick_mean_when_diff_pp": np.nanmean([diff[P[j], d] for j, d in enumerate(D)]) * 100}
# 2. 09:30 봉 안 위치
h, l, w1 = p.h1[:, :, 0], p.l1[:, :, 0], p.w1[:, :, 0]
loc = (O - l) / np.where(h > l, h - l, np.nan)
out["bar0930"] = {"open_loc_pick": np.nanmean(pick(loc)), "open_loc_ew": np.nanmean(ew(loc)), "open_eq_low_pick": float(np.mean([(O[P[j], d] <= l[P[j], d] * 1.0001).mean() for j, d in enumerate(D)])),
                  "open_eq_low_ew": float(np.mean([(O[ALL[j], d] <= l[ALL[j], d] * 1.0001).mean() for j, d in enumerate(D)])),
                  "open_to_vwap": stat(ex(w1 / O - 1)), "vwap_to_0931": stat(ex(C1[:, :, 0] / w1 - 1)),
                  "range_pick_pp": np.nanmean(pick(h / l - 1)) * 100, "range_ew_pp": np.nanmean(ew(h / l - 1)) * 100}
# 3. 직전 프리장
pc, pw, pv = p.c5[:, :, 65], p.w5[:, :, 65], p.v5[:, :, 65]     # 09:25~09:30
out["premarket"] = {"trade_share_pick": float(np.mean([np.isfinite(pc[P[j], d]).mean() for j, d in enumerate(D)])),
    "median_dollar_pick": float(np.nanmedian([pv[P[j], d] * pw[P[j], d] for j, d in enumerate(D)])),
    "open_vs_0925_0930_last_pick": stat(pick(O / pc - 1)), "open_vs_last_excess": stat(ex(O / pc - 1)), "open_vs_pmvwap_excess": stat(ex(O / pw - 1)),
    "last_pre_to_0931_excess": stat(ex(C1[:, :, 0] / pc - 1)), "pmvwap_to_0931_excess": stat(ex(C1[:, :, 0] / pw - 1))}
# 개장가가 직전 프리장보다 낮은 거래와 높은 거래
g = np.array([(O / pc - 1)[P[j], d] for j, d in enumerate(D)]).ravel(); f = np.array([(r1 - 0)[P[j], d] for j, d in enumerate(D)]).ravel(); k = np.isfinite(g)
out["premarket"]["r1_when_open_below_pp"] = [f[k & (g < 0)].mean() * 100, int((k & (g < 0)).sum())]; out["premarket"]["r1_when_open_above_pp"] = [f[k & (g >= 0)].mean() * 100, int((k & (g >= 0)).sum())]
out["premarket"]["corr_open_dev_r1"] = float(np.corrcoef(g[k], f[k])[0, 1])
# 4. 매수 시각별
out["entry_time"] = {}
for m in range(0, 11):
    px = O if m == 0 else C1[:, :, m - 1]
    nxt = M.shift(O); t = "09:30 시가" if m == 0 else f"09:{30+m}"
    o = {"base_cum": cumw(pick(nxt / px - 1)), "excess_open_to_here": {w: v["mean_pp"] for w, v in stat(ex(px / O - 1)).items()} if m else None}
    if m < 5: o["exit0935_cum"] = cumw(pick(C1[:, :, 4] / px - 1))
    out["entry_time"][t] = o
out["entry_time"]["09:30봉 VWAP"] = {"base_cum": cumw(pick(M.shift(O) / w1 - 1)), "exit0935_cum": cumw(pick(C1[:, :, 4] / w1 - 1))}
out["excess_0931_0935"] = stat(ex(C1[:, :, 4] / C1[:, :, 0] - 1)); out["excess_open_0935"] = stat(ex(C1[:, :, 4] / O - 1))
out["pick_open_0931"] = stat(pick(r1)); out["pick_0931_0935"] = stat(pick(C1[:, :, 4] / C1[:, :, 0] - 1))
lg = {w: [np.log1p(pd.Series(pick(r1), index=days).loc[a:b]).sum(), np.log1p(pd.Series(pick(C1[:, :, 4] / O - 1), index=days).loc[a:b]).sum()] for w, (a, b) in W.items()}
out["log_share_first_min_of_0935"] = {w: {"first": v[0], "total": v[1], "share": v[0] / v[1]} for w, v in lg.items()}
# 5. 비슷한 종목 대조: 20일 변동성·결정일 수익·개장 첫 1분 변동폭
cl = dd.pivot(index="date", columns="symbol", values="Close").reindex(columns=p.sym)
c5 = pd.DataFrame(p.reg(960).T, index=p.days, columns=p.sym)
lr = np.log(cl / cl.shift(1)); l5 = np.log(c5 / c5.shift(1))
for d in p.days:
    if d not in lr.index: lr.loc[d] = l5.loc[d]
lr = lr.sort_index(); sd = lr.rolling(20, min_periods=15).std().shift(1).reindex(p.days).to_numpy().T; pr = lr.shift(1).reindex(p.days).to_numpy().T; p5 = lr.rolling(5).sum().shift(1).reindex(p.days).to_numpy().T
a1 = pd.DataFrame(np.abs(r1).T).rolling(20, min_periods=5).mean().shift(1).to_numpy().T
prc = c5.shift(1).to_numpy().T; gap = O / prc - 1
def ctrl(cols, K=10, draws=2000):
    exc, dr = [], []
    for j, d in enumerate(D):
        a = ALL[j]; Z = []
        for c in cols:
            v = c[a, d].astype(float); s = np.nanstd(v); Z.append((v - np.nanmean(v)) / s if np.isfinite(s) and s > 0 else np.full(len(a), 0.0))
        Z = np.array(Z).T; ip = np.isin(a, P[j]); ok = np.isfinite(Z).all(1) & np.isfinite(r1[a, d]) & ~ip; m = []; q = []
        for s in P[j]:
            z = Z[a == s][0]
            if not np.isfinite(z).all(): z = np.nan_to_num(z)
            dist = np.where(ok, ((Z - z) ** 2).sum(1), np.inf); nn = a[np.argsort(dist)[:K]]
            m.append(r1[nn, d].mean()); q.append(RNG.choice(r1[nn, d], draws))
        exc.append(np.nanmean(r1[P[j], d]) - np.mean(m)); dr.append(np.mean(q, 0))
    dr = np.array(dr); r = stat(exc); pk = pd.Series(pick(r1), index=days)
    for w, (a, b) in W.items():
        i = np.array([(a <= e <= b) for e in days]); r[w]["p_random"] = float((dr[i].mean(0) >= pk[i].mean()).mean())
    return r
out["control"] = {"20일 변동성": ctrl([sd]), "직전 첫1분 변동폭": ctrl([a1]), "변동성+결정일 수익": ctrl([sd, pr]), "변동성+결정일 수익+5일 수익+갭": ctrl([sd, pr, p5, gap])}
r4 = np.array([np.nanmean(r1[R10[j], d]) for j, d in enumerate(D)])
out["rank4_10_minus_ew"] = stat(r4 - ew(r1)); out["pick_minus_rank4_10"] = stat(pick(r1) - r4)
out["by_rank_excess"] = {f"{k+1}위": stat(r1[P[:, k], D] - ew(r1)) for k in range(3)}
# 하루 안 회귀(파마-맥베스): 더미 + 변동성·결정일 수익·5일·갭
co = []
for j, d in enumerate(D):
    a = ALL[j]; XX = [np.isin(a, P[j]).astype(float)]
    for c in (sd, pr, p5, gap):
        v = c[a, d]; s = np.nanstd(v); XX.append(np.nan_to_num((v - np.nanmean(v)) / s) if np.isfinite(s) and s > 0 else np.zeros(len(a)))
    XX = np.column_stack([np.ones(len(a))] + XX); y = r1[a, d]; ok = np.isfinite(y)
    co.append(np.linalg.lstsq(XX[ok], y[ok], rcond=None)[0])
co = np.array(co); out["famamacbeth"] = {n: {w: [v["mean_pp"], v["nw_t"]] for w, v in stat(co[:, i + 1]).items()} for i, n in enumerate(["상위3 더미", "변동성", "결정일 수익", "5일 수익", "갭"])}
out["vol_pick_vs_ew"] = [np.nanmean(pick(sd)) * 100, np.nanmean(ew(sd)) * 100]
# 6. 집중도
t = pd.DataFrame([(days[j], p.sym[s], r1[s, d] - ew_, sd[s, d]) for (j, d), ew_ in zip(enumerate(D), ew(r1)) for s in P[j]], columns=["e", "s", "x", "sd"])
out["conc"] = {}
for w in ("H2", "N2", "Q3", "Q4"):
    q = t[(t.e >= W[w][0]) & (t.e <= W[w][1])].copy(); gs = q.groupby("s").x.agg(["sum", "count"]).sort_values("sum", ascending=False); tot = q.x.sum()
    top5 = gs.index[:5]; z = q[~q.s.isin(top5)]; hi = q.sd >= q.sd.median()
    out["conc"][w] = {"n": len(q), "n_sym": len(gs), "top5": [[s, float(gs.at[s, "sum"] * 100), int(gs.at[s, "count"])] for s in top5], "bottom3": [[s, float(gs.at[s, "sum"] * 100)] for s in gs.index[-3:]], "sum_pp": tot * 100,
        "wo_top5_sym_pp": z.x.mean() * 100, "sym_equal_pp": q.groupby("s").x.mean().mean() * 100, "sym_t": float(q.groupby("s").x.mean().mean() / q.groupby("s").x.mean().sem()), "high_vol_half_pp": q[hi].x.mean() * 100, "low_vol_half_pp": q[~hi].x.mean() * 100,
        "trade_median_pp": q.x.median() * 100, "trade_pos": float((q.x > 0).mean()), "winsor5_pp": q.x.clip(q.x.quantile(.05), q.x.quantile(.95)).mean() * 100}
def bt(x, w, B=5000, bl=5):
    q = pd.Series(x, index=days).loc[W[w][0]:W[w][1]].to_numpy(); n = len(q); ix = (RNG.integers(0, n, (B, -(-n // bl)))[:, :, None] + np.arange(bl)) % n
    z = q[ix.reshape(B, -1)[:, :n]].mean(1); return [float(v) for v in np.quantile(z, [.025, .975]) * 100] + [float((z <= 0).mean())]
out["boot_excess"] = {w: bt(ex(r1), w) for w in ("H2", "N2", "Q3", "Q4")}
out["check_trades_entry_px"] = float((pd.read_csv(os.path.join(M.RES, "trades.csv")).query("entry<='2026-12-22'").sort_values(["entry", "rank"]).entry_px.to_numpy() / np.array([O[P[j], d] for j, d in enumerate(D)]).ravel() - 1).__abs__().max())
json.dump(out, open(os.path.join(X, "results", "verify", "first_minute_check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
def sh(k, v, ind=0):
    if isinstance(v, dict) and v and all(isinstance(z, dict) and "mean_pp" in z for z in v.values()):
        print(" " * ind + k); [print(" " * ind + "   ", w, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in z.items()}) for w, z in v.items()]
    elif isinstance(v, dict) and any(isinstance(z, dict) for z in v.values()): print(" " * ind + k); [sh(str(a), b, ind + 2) for a, b in v.items()]
    else: print(" " * ind + k, json.loads(json.dumps(v, default=float), parse_float=lambda s: round(float(s), 4)))
for k, v in out.items(): sh(k, v)
print(round(time.time() - T0), "s")
