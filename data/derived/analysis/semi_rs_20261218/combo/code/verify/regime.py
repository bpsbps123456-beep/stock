"""장세·온도계 검증. 입력: regime_build.py가 임시 폴더에 만든 regime_base.parquet, cache/combo/panel.parquet. 출력 results/verify/regime.json.
2025년과 2026년 1~6월은 판정이 아니라 장세 위험 참고. 실행: py -W ignore regime.py <임시 폴더>"""
import json
import os
import sys

import numpy as np
import pandas as pd

C_ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
F = os.path.dirname(C_)
TH, WS = (.05, .06, .07, .08), (10, 20, 40)
WIN = {"2025(참고)": ("2025-03-20", "2025-12-31"), "2026 1~6월(참고)": ("2026-01-02", "2026-06-30"), "7월 이후": ("2026-07-01", "2026-12-31"), "11월 이후": ("2026-11-02", "2026-12-31"),
       "7~10월": ("2026-07-01", "2026-10-31"), "11월": ("2026-11-01", "2026-11-30"), "12월": ("2026-12-01", "2026-12-31"), "전체": ("2025-03-20", "2026-12-31")}
rng = np.random.default_rng(7)
cum = lambda x: float(np.prod(1 + x) - 1) * 100
rd = lambda v, n=2: None if v is None or not np.isfinite(v) else round(float(v), n)


def tt(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {"mean": rd(x.mean() * 100, 3), "t": rd(x.mean() / x.std(ddof=1) * np.sqrt(len(x))), "n": len(x)} if len(x) > 2 else {"mean": None, "t": None, "n": len(x)}


def mdd(x):
    c = np.r_[1, np.cumprod(1 + x)]
    return float((c / np.maximum.accumulate(c) - 1).min() * 100)


def meter(s, W, lag=2):
    """진입일 k에 쓰는 값: k-lag까지 끝난 W진입일 평균. lag=2가 초안."""
    m = np.full(len(s), np.nan)
    for k in range(lag + 1, len(s)):
        v = s[max(0, k - lag - W + 1):k - lag + 1]
        m[k] = np.nanmean(v) if np.isfinite(v).any() else np.nan
    return m


share = lambda s, Ws=WS, lag=2: np.mean([meter(s, W, lag) < 0 for W in Ws], 0)


def surge(p, col):
    g = p[p[col].notna()]
    d = sorted(p.e.unique())
    return (g[g.x >= .05].groupby("e")[col].mean() - g.groupby("e")[col].mean()).reindex(d).to_numpy()


def top(p, col, k=3):
    return p[p["rank"] <= k].pivot(index="e", columns="rank", values=col).reindex(sorted(p.e.unique())).to_numpy(float)


def rules(x3, rn, r1, a, th=TH):
    rn, r1 = np.nan_to_num(rn), np.nan_to_num(r1)
    fl = np.mean([np.nan_to_num(x3) >= h for h in th], 0)
    tab = rn.mean(1)
    T1 = (fl * r1 + (1 - fl) * rn).mean(1)
    return {"탭": tab, "T1": T1, "T3": a * T1 + (1 - a) * tab, "S1c": ((1 - fl) * rn).mean(1), "모두 먼저 팔기": r1.mean(1)}, fl


def masks(days):
    d = np.array(days)
    return {k: (d >= a) & (d <= b) for k, (a, b) in WIN.items()}


def table(R, days):
    o = {}
    mo = np.array([d[:7] for d in days])
    for w, z in masks(days).items():
        if z.sum() < 5:
            continue
        o[w] = {"일수": int(z.sum())}
        for r, v in R.items():
            m = [cum(v[z & (mo == q)]) for q in sorted(set(mo[z]))]
            o[w][r] = {"누적": rd(cum(v[z]), 1), "최대낙폭": rd(mdd(v[z]), 1), "최악달": rd(min(m), 1)}
            if r != "탭":
                d = np.sort((v - R["탭"])[z])[::-1]
                o[w][r].update(탭대비t=tt(d)["t"], 합차=rd(d.sum() * 100, 1), 좋은3일뺀합차=rd(d[3:].sum() * 100, 1))
    return o


def shuf(fl, rn, r1, z, n=4000):
    """같은 날 상위 3 안에서 먼저 팔 자리를 섞은 T1."""
    ix = np.where(z)[0]
    o = np.argsort(rng.random((n, len(ix), 3)), 2)
    w = fl[ix][np.arange(len(ix))[None, :, None], o]
    v = (np.prod(1 + (w * np.nan_to_num(r1[ix]) + (1 - w) * np.nan_to_num(rn[ix])).mean(2), 1) - 1) * 100
    return v


out = {"주의": "2025년과 2026년 1~6월은 판정이 아니라 장세 위험 참고. 판정 구간은 7월 이후와 11월 이후."}
B = pd.read_parquet(os.path.join(sys.argv[1], "regime_base.parquet")).rename(columns={"ret1": "x"})
P = pd.read_parquet(os.path.join(F, "cache/combo/panel.parquet"))
P["x"] = np.expm1(P.ret1)
N = B[B.u == "N100"]

# ── 두 가격판: A 10:30(야후, 2025-03~12/17), B 10:00(2025 = 5분봉, 2026 = panel 1분봉, ~12/23)
dA = sorted(N.e.unique())
sA = surge(N, "r_next")
aA = share(sA)
RA, flA = rules(top(N, "x"), top(N, "r_next"), top(N, "r_h1"), aA)
RAf, _ = rules(top(N, "x"), top(N, "r_next_fix"), top(N, "r_h1_fix"), share(surge(N, "r_next_fix")))
n25 = N[N.e < "2026"]
dB = sorted(n25.e.unique()) + sorted(P.e.unique())
sB = np.r_[surge(n25, "r_next"), surge(P, "r_next")]
aB = share(sB)
xB, rnB, r1B = (np.vstack([top(n25, a), top(P, b)]) for a, b in (("x", "x"), ("r_next", "r_next"), ("r10", "r_1000")))
RB, flB = rules(xB, rnB, r1B, aB)
dB, dA = np.array(dB), np.array(dA)
out["점검"] = {"10:00판 상위3 결측": int(np.isnan(r1B).sum()), "2026 급등초과 두 판 상관": rd(pd.Series(sA[dA >= "2026"]).corr(pd.Series(sB[(dB >= "2026") & (dB <= dA[-1])])), 3)}
out["구간표_10:30"], out["구간표_10:00"], out["구간표_10:30_시가보정"] = table(RA, dA), table(RB, dB), table(RAf, dA)
mB = {W: meter(sB, W) for W in (5, 10, 15, 20, 30, 40, 60)}
mo = np.array([d[:7] for d in dB])
moA = np.array([d[:7] for d in dA])
out["달별"] = {q: {**{r + "_10:00": rd(cum(v[mo == q]), 1) for r, v in RB.items()}, **{r + "_10:30": rd(cum(RA[r][moA == q]), 1) for r in ("T1", "T3")},
                 "온도계켜짐": rd(aB[mo == q].mean()), **{f"온도계{W}": rd(np.nanmean(mB[W][mo == q]) * 100) for W in WS}, "급등초과": rd(np.nanmean(sB[mo == q]) * 100), "일수": int((mo == q).sum())} for q in sorted(set(mo))}
MB = masks(dB)
out["무작위_먼저팔자리"] = {}
for w, z in MB.items():
    v = shuf(flB, rnB, r1B, z)
    r = cum(RB["T1"][z])
    out["무작위_먼저팔자리"][w] = {"T1": rd(r, 1), "무작위중앙": rd(np.median(v), 1), "백분위": rd((v < r).mean() * 100, 1), "먼저판비중": rd(flB[z].mean()), "탭": rd(cum(RB["탭"][z]), 1)}

# ── 온도계의 정보
def night(p, a, b):
    q = p.assign(nt=(1 + p[a]) / (1 + p[b]) - 1)
    return surge(q, "nt")
nA = night(N, "r_next", "r_h1")                                   # 10:30→다음 시가
nB = np.r_[np.full((dB < "2026").sum(), np.nan), night(P, "r_next", "r_1000")]   # 10:00→다음 시가(2026만 100종목 전체)
f3 = np.nan_to_num(xB) >= .05
nt3 = (1 + rnB) / (1 + r1B) - 1
t3n = np.array([np.nanmean(r[f]) if f.any() else np.nan for r, f in zip(nt3, f3)])   # 상위 3 급등 종목이 10:00 뒤 번 돈(그대로)
IW = {"전체": WIN["전체"], "2025(참고)": WIN["2025(참고)"], "2026 1~6월(참고)": WIN["2026 1~6월(참고)"], "7월 이후": WIN["7월 이후"], "7~10월": WIN["7~10월"], "11월 이후": WIN["11월 이후"]}


def split(y, a, z, n=3000):
    """켜짐(a>=.5)·꺼짐 평균과 차이(꺼짐−켜짐, 양수면 온도계가 맞음). 대조는 20일 묶음 섞기와 원형 밀기."""
    ix = np.where(z)[0]
    y, on = y[ix], a[ix] >= .5
    ok = np.isfinite(y)
    if (on & ok).sum() < 3 or (~on & ok).sum() < 3:
        return {"켜짐(음수)": tt(y[on]), "꺼짐(양수)": tt(y[~on])}
    df = lambda o: np.nanmean(y[~o]) - np.nanmean(y[o]) if (o & ok).any() and (~o & ok).any() else np.nan
    d = df(on)
    bl = [np.arange(i, min(i + 20, len(ix))) for i in range(0, len(ix), 20)]
    v = np.array([df(on[np.concatenate([bl[j] for j in rng.permutation(len(bl))])]) for _ in range(n)])
    c = np.array([df(np.roll(on, k)) for k in range(5, len(ix) - 5)])
    p, q = y[on & ok], y[~on & ok]
    return {"켜짐(음수)": tt(p), "꺼짐(양수)": tt(q), "차이": rd(d * 100, 3), "차이t": rd(d / np.sqrt(p.var(ddof=1) / len(p) + q.var(ddof=1) / len(q))),
            "백분위_20일묶음": rd(np.nanmean(v < d) * 100, 1) if len(ix) >= 80 else None, "백분위_원형밀기": rd(np.nanmean(c < d) * 100, 1)}


MA = masks(dA)
info = {}
for nm, y, a, M in (("급등100 다음날 초과", sB, aB, MB), ("급등100 10:30→다음시가 초과", nA, aA, MA), ("급등100 10:00→다음시가 초과(2026만)", nB, aB, MB), ("상위3 급등 10:00→다음시가(그대로)", t3n, aB, MB)):
    for w in IW:
        if "2026만" in nm and w in ("전체", "2025(참고)"):
            continue
        info[f"{nm}|{w}"] = split(y, a, M[w])
out["온도계정보_평균"] = info
out["온도계정보_창별"] = {f"W{W}|{w}": {k: v for k, v in split(sB, (mB[W] < 0).astype(float), MB[w]).items()} for W in mB for w in IW}


def corr_null(s, W, z, n=2000):
    """급등초과를 5일 묶음으로 섞어 온도계를 다시 만들었을 때의 상관(이동평균의 기계적 음의 치우침 포함)."""
    s = s[z]
    f = lambda q: pd.Series(meter(q, W)).corr(pd.Series(q), method="spearman")
    d = f(s)
    bl = [np.arange(i, min(i + 5, len(s))) for i in range(0, len(s), 5)]
    v = np.array([f(s[np.concatenate([bl[j] for j in rng.permutation(len(bl))])]) for _ in range(n // 4)])
    return {"순위상관": rd(d, 3), "섞은중앙": rd(np.median(v), 3), "백분위": rd((v < d).mean() * 100, 1)}


out["온도계_다음날_상관"] = {f"W{W}|{w}": corr_null(sB, W, MB[w]) for W in (5, 10, 20, 40, 60) for w in ("전체", "7월 이후")}

# 온도계 일정(켠 날)을 밀거나 섞었을 때 T3 성적
def sched(R, a, z, n=3000):
    ix = np.where(z)[0]
    f = lambda q: cum(q * R["T1"][ix] + (1 - q) * R["탭"][ix])
    r, b = f(a[ix]), a[ix]
    bl = [np.arange(i, min(i + 20, len(ix))) for i in range(0, len(ix), 20)]
    v = np.array([f(b[np.concatenate([bl[j] for j in rng.permutation(len(bl))])]) for _ in range(n)])
    c = np.array([f(np.roll(b, k)) for k in range(5, len(ix) - 5)])
    return {"T3": rd(r, 1), "섞은중앙": rd(np.median(v), 1), "백분위_20일묶음": rd((v < r).mean() * 100, 1) if len(ix) >= 80 else None, "백분위_원형밀기": rd((c < r).mean() * 100, 1), "켜짐비율": rd(b.mean()),
            "늘 반만": rd(f(np.full(len(ix), b.mean())), 1), "거꾸로": rd(f(1 - b), 1), "T1": rd(cum(R["T1"][ix]), 1), "탭": rd(cum(R["탭"][ix]), 1)}


out["T3_일정대조"] = {w: sched(RB, aB, MB[w]) for w in IW}

# 101~500위 온도계로 상위 100 조절
w5 = pd.read_parquet(os.path.join(F, "cache/combo/wide.parquet")).rename(columns={"ret1": "x"})
w5 = w5[(w5.dvr > 100) & w5.r_next.notna()]
s5 = surge(w5, "r_next")
d5 = np.array(sorted(w5.e.unique()))
a5 = pd.Series(share(s5), index=d5).reindex(dB).to_numpy()
u5 = np.isfinite(a5)
T35 = np.where(u5, np.nan_to_num(a5) * RB["T1"] + (1 - np.nan_to_num(a5)) * RB["탭"], np.nan)
sm = pd.Series(s5, index=d5).reindex(dB)
out["온도계_101_500위"] = {"하루급등초과 상관": rd(pd.Series(sB, index=dB).corr(sm), 3), "켜짐 일치율": rd(np.mean((a5[u5] >= .5) == (aB[u5] >= .5))), "마지막날": str(d5[-1]), "구간": {}}
for w in IW:
    z = MB[w] & u5
    out["온도계_101_500위"]["구간"][w] = {"탭": rd(cum(RB["탭"][z]), 1), "T1": rd(cum(RB["T1"][z]), 1), "T3 상위100 온도계": rd(cum(RB["T3"][z]), 1), "T3 101~500 온도계": rd(cum(T35[z]), 1),
                                         "켜짐 상위100": rd(aB[z].mean()), "켜짐 101~500": rd(a5[z].mean()), "정보": split(sB, np.nan_to_num(a5), z)}

# ── 창 바꾸기
out["창별_T3"] = {}
for nm, Ws in [(f"W{W}", (W,)) for W in (5, 10, 15, 20, 30, 40, 60)] + [("10·20·40(초안)", WS), ("5·15·30·60", (5, 15, 30, 60)), ("7개 모두", (5, 10, 15, 20, 30, 40, 60))]:
    for lag in (2, 1):
        a = share(sB, Ws, lag)
        v = a * RB["T1"] + (1 - a) * RB["탭"]
        out["창별_T3"][f"{nm}|시차{lag}"] = {w: rd(cum(v[z]), 1) for w, z in MB.items()} | {"켜짐 7월~": rd(a[MB["7월 이후"]].mean()), "켜짐 11월~": rd(a[MB["11월 이후"]].mean())}

# ── 11월 뒤집힘의 시차
z = np.where(dB >= "2026-09-01")[0]
cs = np.nancumsum(np.nan_to_num(sB[z]))
tr = z[int(cs.argmin())]                                         # 급등초과 누적의 바닥(사후 정의)
lagd = {"바닥날(그날까지 짐)": str(dB[tr]), "바닥 뒤 급등초과 평균": tt(sB[tr + 1:]), "창별": {}}
for W in (5, 10, 15, 20, 30, 40, 60):
    on = mB[W] < 0
    k = [i for i in range(tr + 1, len(dB)) if not on[i]]
    if not k:
        lagd["창별"][f"W{W}"] = {"꺼진 날": None}
        continue
    k = k[0]
    sg = slice(tr + 1, k)
    lagd["창별"][f"W{W}"] = {"꺼진 날": str(dB[k]), "시차(진입일)": int(k - tr - 1), "그동안 T1−탭 합": rd((RB["T1"] - RB["탭"])[sg].sum() * 100, 1), "꺼진 뒤 다시 켜진 날 수": int(on[k:].sum()), "꺼진 날 수": int((~on[k:]).sum()),
                             "꺼진 날들의 T1−탭 합(놓친 몫)": rd((RB["T1"] - RB["탭"])[k:][~on[k:]].sum() * 100, 1)}
d = RB["T1"] - RB["탭"]
za = MB["11월 이후"]
lagd["11월 이후 T1−탭 합"] = rd(d[za].sum() * 100, 1)
lagd["T3가 받은 몫"], lagd["T3가 놓친 몫"] = rd((aB * d)[za].sum() * 100, 1), rd(((1 - aB) * d)[za].sum() * 100, 1)
orc = np.where(np.arange(len(dB)) <= tr, RB["T1"], RB["탭"])
lagd["바닥날에 바로 바꿨을 때(사후)"] = {w: rd(cum(orc[MB[w]]), 1) for w in ("7월 이후", "11월 이후", "11월", "12월")}
lagd["일별"] = [[str(dB[i]), rd(sB[i] * 100), rd(aB[i]), rd(mB[10][i] * 100), rd(mB[20][i] * 100), rd(mB[40][i] * 100), rd(d[i] * 100)] for i in range(len(dB)) if dB[i] >= "2026-10-12"]
out["11월시차"] = lagd

# ── 반도체 51·AI 115
out["다른유니버스"] = {}
for u in ("U51", "U115"):
    p = B[B.u == u]
    dy = np.array(sorted(p.e.unique()))
    s = surge(p, "r_next")
    a = share(s)
    aN = pd.Series(aA, index=dA).reindex(dy).to_numpy()
    for nm, col in (("10:30", "r_h1"),) + ((("10:00", "r10"),) if u == "U51" else ()):
        x3, rn, r1 = top(p, "x"), top(p, "r_next"), top(p, col)
        miss = ~np.isfinite(r1)
        r1u = np.where(miss, rn, r1)                             # 10:00 가격이 없으면 다음 시가로 팔았다고 둔다(T1 효과 0)
        R, fl = rules(x3, rn, r1u, a)
        R["T3(상위100 온도계)"] = aN * R["T1"] + (1 - aN) * R["탭"]
        t = table(R, dy)
        for w, q in masks(dy).items():
            if w in t:
                v = shuf(fl, rn, r1u, q, 2000)
                t[w].update(급등초과=tt(s[q]), 무작위중앙=rd(np.median(v), 1), T1백분위=rd((v < cum(R["T1"][q])).mean() * 100, 1), 결측=rd(miss[q].mean()), 켜짐=rd(a[q].mean()))
        out["다른유니버스"][f"{u}|{nm}"] = t
    x10 = {}
    for h in TH:
        R, _ = rules(top(p, "x"), top(p, "r_next"), top(p, "r_h1"), a, (h,))
        x10[f"{h:.0%}"] = {w: [rd(cum(R["T1"][q]), 1), rd(cum(R["탭"][q]), 1)] for w, q in masks(dy).items()}
    out["다른유니버스"][f"{u}|문턱별 [T1,탭] 10:30"] = x10
out["문턱별_상위100_10:00"] = {f"{h:.0%}": {w: rd(cum(rules(xB, rnB, r1B, aB, (h,))[0]["T1"][z]), 1) for w, z in MB.items()} for h in TH}

# ── 가장 덜 무너지는 것
blk = ["2025(참고)", "2026 1~6월(참고)", "7~10월", "11월 이후"]
rob = {}
for r, v in RB.items():
    z = MB["전체"]
    full = v[z]
    roll = np.array([cum(full[i:i + 63]) for i in range(len(full) - 62)])
    ms = np.array([cum(v[z & (mo == q)]) for q in sorted(set(mo[z]))])
    tb = np.array([cum(RB["탭"][z & (mo == q)]) for q in sorted(set(mo[z]))])
    rob[r] = {"네 구간": [rd(cum(v[MB[w]]), 1) for w in blk], "최악 구간": rd(min(cum(v[MB[w]]) for w in blk), 1), "전체 누적": rd(cum(full), 1), "전체 최대낙폭": rd(mdd(full), 1), "최악 63일": rd(roll.min(), 1),
              "최악 달": rd(ms.min(), 1), "잃은 달": int((ms < 0).sum()), "탭보다 나은 달": int((ms > tb).sum()), "달 수": len(ms), "하루 변동": rd(full.std(ddof=1) * 100),
              "구간별 1위와의 최대 차(로그)": rd(max(max(np.log1p(q[MB[w]]).sum() for q in (RB["탭"], RB["T1"], RB["T3"])) - np.log1p(v[MB[w]]).sum() for w in blk), 3)}
out["덜무너짐"] = rob
# T1−탭 차이가 2025와 7월 이후에서 다른가(부호 일치)
dT = RB["T1"] - RB["탭"]
dE = RB["모두 먼저 팔기"] - RB["탭"]
fb = flB.mean(1)
fbi = pd.Series(sB)
ext = {}
for w, z in MB.items():
    q = np.sort(dT[z])
    cst = fb[z].mean()
    ok = z & np.isfinite(sB)
    ext[w] = {"T1−탭 합": rd(dT[z].sum() * 100, 1), "가장 나쁜 3일을 뺀 합": rd(q[3:].sum() * 100, 1), "가장 좋은 3일을 뺀 합": rd(q[:-3].sum() * 100, 1),
              "분해: 늘 같은 비중으로 먼저 팔기": rd((cst * dE[z]).sum() * 100, 1), "분해: 급등이 많은 날을 고른 몫": rd(((fb - cst) * dE)[z].sum() * 100, 1), "분해: 그날 급등 종목을 고른 몫": rd((dT - fb * dE)[z].sum() * 100, 1),
              "T1−탭과 급등100 초과의 상관": rd(np.corrcoef(dT[ok], sB[ok])[0, 1]), "비중 같은 날만 먼저 팔기 누적": rd(cum(((1 - cst) * RB["탭"] + cst * RB["모두 먼저 팔기"])[z]), 1),
              "T1−탭과 온도계 켜짐의 상관": rd(np.corrcoef(dT[z], aB[z])[0, 1]) if aB[z].std() > 0 else None}
out["T1몫_나누기"] = ext
k0, k1 = list(dB).index("2026-10-30"), list(dB).index("2026-11-09")
out["11월시차"]["10/30~11/09"] = {"일수": k1 - k0 + 1, "T3−탭": rd((aB * dT)[k0:k1 + 1].sum() * 100, 1), "T1−탭": rd(dT[k0:k1 + 1].sum() * 100, 1), "T3−T1": rd(((aB - 1) * dT)[k0:k1 + 1].sum() * 100, 1)}
big = np.argsort(-(1 - aB) * dT * MB["11월 이후"])[:3]
out["11월시차"]["놓친 몫이 큰 3일"] = [[str(dB[i]), rd(((1 - aB) * dT)[i] * 100, 1)] for i in big]
json.dump(out, open(os.path.join(C_, "results/verify/regime.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def show(k):
    v = out[k]
    print("\n##", k)
    if isinstance(v, dict) and all(isinstance(q, dict) for q in v.values()):
        for a, b in v.items():
            print(a, "|", json.dumps(b, ensure_ascii=False))
    else:
        print(json.dumps(v, ensure_ascii=False))


for k in out:
    show(k)
