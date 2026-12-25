"""2단계: 종목 단위 대조, 시점 시험(원본 combo.py 함수 + 내 구현), 뉴스 창·조기 폐장·서머타임, 가격원 민감도. 실행: py -W ignore recalc2.py → results/verify/recalc_checks.json"""
import hashlib, json, os, sys
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.dirname(H)]
sys.dont_write_bytecode = True
import recalc as R, combo as c, add as A
J, CB = R.J, R.CB
out = {}
mem, C, O, X10, M0, M1 = R.load()
pn = pd.read_parquet(J("cache/combo/panel.parquet")); rk = {t: g.sort_values("rank").ticker.tolist() for t, g in pn.groupby("t")}
P = R.build(mem, C, O, X10, rk); q = P.merge(pn, on=["t", "e", "ticker"], suffixes=("", "_p"))
out["종목행"] = {"내 행": len(P), "panel 행": len(pn), "겹침": len(q), "r_next 최대차": float((q.r_next - q.r_next_p).abs().max()), "r_1000 최대차": float((q.r_1000 - q.r_1000_p).abs().max()), "ret1(단순) 최대차": float((q.ret1 - np.expm1(q.ret1_p)).abs().max())}
top = P[(P["rank"] <= 3) & (P.e >= "2026-07-01")]
hot = top[top.ret1 >= .05]
out["체결"] = {"상위3 7월이후": len(top), "+5% 급등": len(hot), "진입 첫 봉이 09:30 아님": int(sum(M0.loc[e, s] > 0 for e, s in zip(top.e, top.ticker))), "급등 종목 마지막 봉이 09:59 아님": [(e, s, int(M1.loc[e, s])) for e, s in zip(hot.e, hot.ticker) if M1.loc[e, s] < 29],
              "하루 시가→시가 절대 30% 넘음": [(a, b, round(z, 3)) for a, b, z in zip(top.e, top.ticker, top.r_next) if abs(z) > .3]}
ff = pd.read_csv(os.path.join(CB, "results/rates.csv"), index_col=0).ff_dec27
W = lambda P, **k: {n: R.windows(v) for n, v in R.rules(P, ff, **k).items() if n in ("탭", "S1c", "T1", "T3", "K1", "R1c")}
out["기준"] = W(P)

# ---- 시점 시험 ----
days = sorted(P.e.unique()); E0 = P.groupby("e").t.first()
real_csv = pd.read_csv; rates0 = real_csv(os.path.join(c.RES, "rates.csv"), index_col=0)
def decisions(p, rates):
    c.pd.read_csv = lambda *a, **k: rates.copy() if "rates.csv" in str(a[0]) else real_csv(*a, **k)
    try: D = c.build(p)
    finally: c.pd.read_csv = real_csv
    x, on = A.split_w(D["x"][:, :3], D["surge"])
    return {"온도계": D["a"][:, None], "K1": D["pau"]["K1"][:, None], "K2": D["pau"]["K2"][:, None], "충격 R1c": D["inf"]["R1c"][0][:, None], "R1x": D["inf"]["R1x"][1][:, None], "QQQ변곡": D["turn"][:, None], "급등 표시(상위3)": x, "S1f 비중": D["W"]["S1f"], "S3f 비중": D["W"]["S3f"], "S4c 비중": D["W"]["S4c"]}
b0 = decisions(pn, rates0); rng = np.random.default_rng(1)
test = [i for i in range(70, len(days), 7)] + [len(days) - 1]
bad = {k: 0 for k in b0}; ctl = {k: 0 for k in b0}
for s in test:
    e, t = days[s], E0[days[s]]
    p = pn.copy(); f = lambda m, col: p.__setitem__(col, p[col].where(~m, rng.normal(0, .2, len(p))))
    f(p.e >= days[s - 1], "r_next"); f(p.e >= e, "r_1000"); f(p.t > t, "ret1")                     # t 종가 뒤에만 알 수 있는 값
    for z in ("n_pos", "n_news"): p[z] = p[z].where(p.t <= t, rng.integers(0, 5, len(p)))
    r = rates0.copy(); r.loc[r.index > t] *= rng.uniform(.5, 1.5, r.loc[r.index > t].shape)
    z = decisions(p, r)
    for k in b0: bad[k] += int(np.abs(z[k][:s + 1] - b0[k][:s + 1]).max() > 1e-12)
    # 대조: t 종가까지 아는 값을 바꾸면 반응해야 한다
    p = pn.copy(); f(p.e == days[s - 2], "r_next"); f(p.t == t, "ret1"); r = rates0.copy(); r.loc[t] *= 1.3
    p["n_pos"] = p.n_pos.where(p.t != t, rng.integers(0, 3, len(p)))
    z = decisions(p, r)
    for k in b0: ctl[k] += int(np.abs(z[k][s] - b0[k][s]).max() > 1e-12)
out["시점 시험(원본 함수)"] = {"시험 진입일": len(test), "미래값 바꿔 결정 바뀐 날": bad, "대조: 아는 값 바꿔 결정 바뀐 날": ctl}
# 원본 봉에서 시작하는 시험: t 뒤의 일봉·분봉을 모두 바꾸고 내 구현으로 결정 다시
bad2 = {"급등": 0, "온도계": 0, "K1": 0, "충격": 0}
def dec(P):
    r = R.rules(P, ff); return r
r0 = R.rules(P, ff); k0 = None
for s in test[::4]:
    t = E0[days[s]]; C2, O2, X2 = C.copy(), O.copy(), X10.copy()
    for Z in (C2, O2, X2): Z.loc[Z.index > t] = Z.loc[Z.index > t] * rng.uniform(.7, 1.4, Z.loc[Z.index > t].shape)
    P2 = R.build(mem, C2, O2, X2, rk); f2 = ff.copy(); f2[f2.index > t] *= 1.4; r2 = R.rules(P2, f2); e = days[s]
    a, b = P[P.e == e], P2[P2.e == e]
    bad2["급등"] += int(((a.ret1.to_numpy() >= .05) != (b.ret1.to_numpy() >= .05)).any()); bad2["온도계"] += int(abs(r0._therm20[e] - r2._therm20[e]) > 1e-12); bad2["충격"] += int(r0._shock[e] != r2._shock[e])
    h = lambda r: [(1 + r["탭"].iloc[s - 1 - L:s - 1]).prod() > 1 for L in R.LS]
    bad2["K1"] += int(h(r0) != h(r2))
out["시점 시험(원본 봉, 내 구현)"] = {"진입일": len(test[::4]), "결정 바뀐 날": bad2}
sv = [r0._diff.iloc[-w:].mean() * 100 for w in R.WS]; out["12/28 진입 온도계(내 계산, 12/23 진입까지)"] = dict(zip(map(str, R.WS), np.round(sv, 3).tolist()))
out["온도계 한 칸 더 늦춤(D−3까지)"] = R.windows(R.rules(P, ff, lag=3)["T3"])
out["온도계 D−1까지(미래 섞임)"] = R.windows(R.rules(P, ff, lag=1)["T3"])

# ---- 가격원·시각 ----
b = pd.read_parquet(J("cache/exit/bars5m_ext.parquet"), columns=["symbol", "t", "c"]); b["d"] = b.t.dt.strftime("%Y-%m-%d"); b["m"] = b.t.dt.hour * 60 + b.t.dt.minute
def mix(a, new, sel): return a.where(~np.repeat(np.asarray(sel)[:, None], a.shape[1], 1), new.reindex(index=a.index, columns=a.columns))
def px(m): return b[(b.m >= 570) & (b.m < m)].groupby(["d", "symbol"]).c.last().unstack()
S = {}
for nm, m in (("09:45", 585), ("10:00(5분봉)", 600), ("10:05", 605), ("10:15", 615), ("10:30", 630), ("11:00", 660), ("12:00", 720), ("16:00", 960)):
    Q = R.build(mem, C, O, mix(X10, px(m), X10.index >= "2026-07-01"), rk); w = R.rules(Q); S[nm] = {k: R.windows(w[k]) for k in ("T1", "T3")}
x11, x10 = px(660).reindex(index=X10.index, columns=X10.columns), X10
Q = R.build(mem, C, O, mix(X10, x11, (X10.index >= "2026-07-01") & (X10.index < "2026-11-01")), rk); w = R.rules(Q)
S["한국 24:00 문자 그대로(서머타임 11:00 ET, 11/2부터 10:00 ET)"] = {k: R.windows(w[k]) for k in ("T1", "T3")}
out["매도 시각별"] = S
kst = {x: pd.Timestamp(f"{x} 10:00", tz="America/New_York").tz_convert("Asia/Seoul").strftime("%H:%M") for x in days if x >= "2026-07-01"}
out["10:00 ET의 한국 시각별 진입일 수"] = pd.Series(kst).value_counts().to_dict()
d = pd.read_parquet(J("cache/adapt/bars1d.parquet")); d["d"] = d.t.dt.strftime("%Y-%m-%d"); Od = d.pivot(index="d", columns="symbol", values="o")
x = pd.DataFrame({"e": top.e, "s": top.ticker, "bp": [(Od.loc[e, s] / O.loc[e, s] - 1) * 1e4 for e, s in zip(top.e, top.ticker)]})
out["1분봉 시가 대 일봉 시가"] = {"중앙 절대 bp": float(x.bp.abs().median()), "최대 절대 bp": float(x.bp.abs().max()), "50bp 넘음": int((x.bp.abs() > 50).sum()), "일봉 시가로 다시": W(R.build(mem, C, Od.reindex(index=O.index, columns=O.columns), X10, rk))}
# 정규장 마지막 5분봉 종가로 급등 판정
b["end"] = b.d.map(lambda z: 780 if z in R.EARLY else 960).astype("int64"); b = b.reset_index(drop=True); cl = b.loc[((b.m >= 570) & (b.m < b.end)).to_numpy(bool)]; cl = cl.groupby(["d", "symbol"]).c.last().unstack()
C5 = C.copy(); ix = [z for z in C.index if z in cl.index]; C5.loc[ix, cl.columns] = cl.loc[ix].where(cl.loc[ix].notna(), C.loc[ix, cl.columns])
P5 = R.build(mem, C5, O, X10, rk); fl = {h: int(((P5.ret1 >= h / 100) != (P.ret1 >= h / 100))[(P["rank"] <= 3) & (P.e >= "2026-07-01")].sum()) for h in R.TH}
eq = {z: round(float((cl.loc[z] / C.loc[z, cl.columns] - 1).abs().max() * 1e4), 1) for z in ("2026-11-27", "2026-11-25", "2026-12-23") if z in cl.index}
out["종가원(5분봉 정규장 끝)"] = {"상위3 급등 표시 바뀜": fl, "조기폐장일 등 일봉 대비 최대 bp": eq, "성적": W(P5)}

# ---- 뉴스 창 ----
import features as FT
from desk import accel_context as AC
KEEP = {s for x in mem.values() for s in x["members"]}; FT.KEEP = KEEP; nw = FT.news_table(list(C.index)); nw["t"] = nw.t.dt.tz_convert("UTC")
nw["pos"] = (nw.tone == "pos") & (nw.tag != "주가 상승"); cal = list(C.index)
cu = lambda x: pd.Timestamp(f"{x} {'13:00' if x in R.EARLY else '16:00'}", tz="America/New_York").tz_convert("UTC")
g = {k: v for k, v in nw.groupby("ticker")}; rows = []
for t, e, s in pn.loc[pn.t >= "2026-05-01", ["t", "e", "ticker"]].itertuples(index=False):
    v = g.get(s); i = cal.index(t)
    if v is None: rows.append((0, 0, 0)); continue
    z = v[(v.t > cu(cal[i - 2])) & (v.t <= cu(t))]; zz = v[(v.t > cu(cal[i - 2])) & (v.t <= pd.Timestamp(f"{t} 16:00", tz="America/New_York"))]; rows.append((len(z), int(z.pos.sum()), len(zz)))
z = np.array(rows); m = pn[pn.t >= "2026-05-01"]
out["뉴스 창"] = {"행": len(m), "n_news 다름": int((m.n_news.to_numpy() != z[:, 0]).sum()), "n_pos 다름": int((m.n_pos.to_numpy() != z[:, 1]).sum()), "조기폐장 무시했다면 다른 행": int((z[:, 0] != z[:, 2]).sum()), "4월 이전 NaN": bool(pn[pn.t < "2026-05-01"].n_news.isna().all())}
# ---- 달력·동결 ----
import importlib
ex = {}
s0, s1 = pd.Timestamp("2026-01-02"), pd.Timestamp("2026-12-24"); hol = {"2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26"}
ex["거래일 불일치"] = sorted({x.strftime("%Y-%m-%d") for x in pd.bdate_range(s0, s1)} - hol ^ {x for x in cal if x >= "2026-01-02"})
sh = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); fz = json.load(open(os.path.join(CB, "freeze.json"), encoding="utf-8"))
ex["동결 해시 일치"] = {k: sh(os.path.join(CB, k)) == v for k, v in {**{k: v for k, v in fz.items() if "/" in k or k.endswith(".md")}, **{k: v for k, v in fz["add"].items() if "/" in k or k.endswith(".md")}}.items()}
b3 = b[(b.d == "2026-11-27") & (b.m >= 780) & (b.m < 960)]; ex["11/27 13:00~16:00 5분봉 수"] = len(b3)
out["달력·동결"] = ex
# ---- T1 이득 분해(θ=5%): 급등 종목의 10:00→다음 시가 ----
h = top[top.ret1 >= .05].copy(); h["leg"] = (1 + h.r_next) / (1 + h.r_1000) - 1; pp = P.assign(leg=(1 + P.r_next) / (1 + P.r_1000) - 1); h["leg_x"] = h.leg - h.e.map(pp.groupby("e").leg.mean())
out["급등 상위3 10:00 뒤"] = {w: {"건": len(g), "날": g.e.nunique(), "그대로 평균%": round(float(g.leg.mean() * 100), 2), "100종목 대비%": round(float(g.leg_x.mean() * 100), 2), "진 비율": round(float((g.leg < 0).mean()), 2)} for w, g in (("7~10월", h[h.e < "2026-11"]), ("11월", h[h.e.str[:7] == "2026-11"]), ("12월", h[h.e.str[:7] == "2026-12"]), ("11월 이후", h[h.e >= "2026-11"]))}
tb = R.rules(P); dd = tb["T1"] - tb["탭"]; n2 = dd[dd.index >= "2026-11"].sort_values(ascending=False)
out["T1−탭 11월 이후 가장 좋은 날%p"] = {k: round(v * 100, 2) for k, v in n2.head(4).items()}; out["T1−탭 11월 이후 합%p·좋은 3일 뺌"] = [round(n2.sum() * 100, 2), round(n2.iloc[3:].sum() * 100, 2)]
# ---- 멤버: 거래대금 DV20 ----
aw = pd.read_parquet(J("cache/alp1d_wide_raw.parquet")); sy = pd.read_csv(J("wide/inputs/symbols.csv")); nas = set(sy.loc[sy.src.isin(["nasdaq_active", "nasdaq_inactive"]), "symbol"])
ses = sorted(aw.loc[aw.symbol == "SPY", "date"]); aw = aw[aw.symbol.isin(nas) & (aw.date >= "2025-11-01")]; aw["dv"] = (aw.Volume * aw.VWAP.fillna(aw.Close)).where(aw.Volume > 0, 0.)
ses = [x for x in ses if x >= "2025-11-01"]; v = aw.pivot(index="date", columns="symbol", values="dv").reindex(ses); cc = aw.pivot(index="date", columns="symbol", values="Close").reindex(ses); fv = v.notna().cummax(); vv = v.fillna(0.).where(fv)
med = vv.rolling(20, min_periods=1).median(); ok = (v > 0).rolling(5).sum() == 5; df = {}
for t, x in mem.items():
    if t not in med.index or x["src"] != "engine": continue
    z = med.loc[t][ok.loc[t] & (cc.loc[t] >= 5)].dropna(); z = sorted(z.items(), key=lambda a: (-a[1], a[0]))[:100]; k = {a for a, _ in z} ^ set(x["members"])
    if k: df[t] = sorted(k)
out["멤버 100 재계산"] = {"결정일": sum(t in med.index and x["src"] == "engine" for t, x in mem.items()), "다른 날": len(df), "예": dict(list(df.items())[:5])}
json.dump(out, open(os.path.join(CB, "results/verify/recalc_checks.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
