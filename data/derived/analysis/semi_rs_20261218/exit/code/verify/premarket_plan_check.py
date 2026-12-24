"""주장 3 반박 점검: P2(프리장 매도 뒤 시가 매수) 대 P1·P0. 대체 비율·얇은 거래·불리한 체결·시각별·분해. 출력 ../../results/verify/premarket_plan_check.json"""
import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); X = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(X, "code"))
import run as M
W = {"H2": M.WINS["H2"], "N2": M.WINS["N2"], "Q3": M.WINS["Q3"], "Q4": M.WINS["Q4"], "10월": ("2026-10-01", "2026-10-31"), "11월": ("2026-11-01", "2026-11-30"), "12월": ("2026-12-01", "2026-12-22")}
p = M.Px(); mem = json.load(open(os.path.join(M.RES, "members_h2.json"), encoding="utf-8"))
ent = {v["entry"]: v for v in mem.values() if v["entry"] <= "2026-12-22"}; days = sorted(ent)
R = pd.read_csv(os.path.join(M.RES, "daily.csv"), index_col=0).loc[days]
RNG = np.random.default_rng(20261224)
S = {"PM_06": 24, "PM_08": 48, "PM_09": 60}                 # 5분봉 칸(04:00=0)
rows = []
for e in days:
    d = p.di[e]
    for rk, s in enumerate(ent[e]["ranking"][:3], 1):
        i = p.si[s]; o = p.O[i, d]; n = p.O[i, d + 1]
        r = {"e": e, "rk": rk, "s": s, "o": o, "c31": p.C1[i, d, 0], "vw30": p.w1[i, d, 0], "n": n, "n31": p.C1[i, d + 1, 0]}
        for k, a in S.items():
            v, w, l, c, h = (z[i, d + 1, a:a + 6] for z in (p.v5, p.w5, p.l5, p.c5, p.h5))
            q = np.nansum(v)
            r[k] = np.nansum(np.where(np.isfinite(w), w, c) * v) / q if q > 0 else np.nan
            r[k + "_low"] = np.nanmin(l) if q > 0 else np.nan
            r[k + "_usd"] = q * r[k] if q > 0 else 0.0
            r[k + "_bars"] = int(np.isfinite(c).sum())
            fc = c[np.isfinite(c)]; r[k + "_last"] = fc[-1] if len(fc) else np.nan
        rows.append(r)
T = pd.DataFrame(rows); out = {}
def fill(T, suf=""):
    a9 = T["PM_09" + suf].fillna(T.n); a8 = T["PM_08" + suf].fillna(a9); a6 = T["PM_06" + suf].fillna(a8); return {"PM_06": a6, "PM_08": a8, "PM_09": a9}
def day(x): return x.groupby(T.e).mean()
F = fill(T); L = fill(T, "_low")
P0 = day(T.n / T.o - 1); P1 = day(T.n / T.c31 - 1)
pl = {"P0": P0, "P1": P1, "P1v 시가 매도·09:30봉 VWAP 매수": day(T.n / T.vw30 - 1), "P2": sum(day(F[k] / T.o - 1) for k in S) / 3}
for k in S: pl["P2 " + k] = day(F[k] / T.o - 1)
pl["P2 창 최저가 매도"] = sum(day(L[k] / T.o - 1) for k in S) / 3
for k in S: pl[f"P2 {k} 창 최저가"] = day(L[k] / T.o - 1)
# 대체·얇은 거래(창 거래대금 5만 달러 미만)는 09:31 매도로 치는 불리한 가정: 그 종목 몫은 다음 매수를 시가에 못 한다 → 매도=다음날 시가, 매수가=09:31로 벌점
thin = {k: (T[k + "_usd"] < 50000) for k in S}
pl["P2 얇으면 다음 시가 매도"] = sum(day(F[k].where(~thin[k], T.n) / T.o - 1) for k in S) / 3
pen = T.n31 / T.n          # 못 판 몫은 다음 매수를 1분 늦춘 비용으로 근사(그 종목이 아니라 다음 상위 3 평균 첫 1분)
fm = day(T.c31 / T.o - 1).shift(-1).fillna(0)
sh = sum(day(thin[k].astype(float)) for k in S) / 3
pl["P2 얇으면 시가 매도+다음 매수 09:31"] = pl["P2 얇으면 다음 시가 매도"] - sh * fm
P = pd.DataFrame(pl)
out["repro_max_diff"] = {"P0": float((P.P0 - R[M.BASE]).abs().max()), "P1": float((P.P1 - R[M.BASE + "|ent0931"]).abs().max()), "P2": float((P.P2 - R[["PM_06", "PM_08", "PM_09"]].mean(axis=1)).abs().max())}
def bp(a, b, B=5000, bl=5):
    n = len(a); ix = ((RNG.integers(0, n, (B, -(-n // bl)))[:, :, None] + np.arange(bl)) % n).reshape(B, -1)[:, :n]
    return float((np.log1p(a)[ix].sum(1) > np.log1p(b)[ix].sum(1)).mean())
def cmpr(a, b):
    d = a - b; o = np.argsort(d)[::-1]; k = np.delete(np.arange(len(d)), o[:3]); k1 = np.delete(np.arange(len(d)), o[:1])
    return {"mean_pp": d.mean() * 100, "t": M.nw_t(d), "win": float((d > 0).mean()), "wo1_pp": d[k1].mean() * 100, "wo3_pp": d[k].mean() * 100, "cumdiff_pp": (M.cum(a) - M.cum(b)) * 100, "cumdiff_wo3_pp": (M.cum(a[k]) - M.cum(b[k])) * 100, "boot_p": bp(a, b)}
out["cum"] = {w: {k: M.cum(P.loc[a:b, k]) for k in P} for w, (a, b) in W.items()}
out["P2-P1"] = {w: cmpr(P.loc[a:b, "P2"].to_numpy(), P.loc[a:b, "P1"].to_numpy()) for w, (a, b) in W.items()}
out["P2-P0"] = {w: cmpr(P.loc[a:b, "P2"].to_numpy(), P.loc[a:b, "P0"].to_numpy()) for w, (a, b) in W.items()}
out["P0-P1"] = {w: cmpr(P.loc[a:b, "P0"].to_numpy(), P.loc[a:b, "P1"].to_numpy()) for w, (a, b) in W.items()}
out["P2low-P1"] = {w: cmpr(P.loc[a:b, "P2 창 최저가 매도"].to_numpy(), P.loc[a:b, "P1"].to_numpy()) for w, (a, b) in W.items()}
liq = {}
for k in S:
    u = T[k + "_usd"]; liq[k] = {"no_trade": float((T[k + "_bars"] == 0).mean()), "usd_p10": float(u.quantile(.1)), "usd_p25": float(u.quantile(.25)), "usd_median": float(u.median()), "under_10k": float((u < 1e4).mean()), "under_50k": float((u < 5e4).mean()), "one_bar_or_none": float((T[k + "_bars"] <= 1).mean()),
        "vwap_to_low_pp": float((T[k + "_low"] / T[k] - 1).mean() * 100), "no_trade_by": {w: float((T[(T.e >= a) & (T.e <= b)][k + "_bars"] == 0).mean()) for w, (a, b) in W.items()},
        "drift_to_next_open_pp": {w: float((T[(T.e >= a) & (T.e <= b)].n / T[(T.e >= a) & (T.e <= b)][k] - 1).mean() * 100) for w, (a, b) in W.items()}}
out["liquidity"] = liq
dst = [e for e in days if p.dst[p.di[e] + 1]]; out["dst_sell_days"] = [len(dst), len(days), dst[-1]]
json.dump(out, open(os.path.join(X, "results", "verify", "premarket_plan_check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
