# -*- coding: utf-8 -*-
"""독립 검산 2 (Opus 5.6). 320개 조합을 input.csv에서 다시 만들고 PBO·DSR·다중비교·전진선택·우위 분해를 검산한다.
원 프로젝트 모듈은 import하지 않는다. 파일을 쓰지 않는다. 24개 학습 모형은 check.py가 5e-11까지 재현한 learn.csv를 읽는다."""
import sys
sys.path.pop(0)
import os, csv, math
from itertools import combinations
from statistics import NormalDist, median
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
np.set_printoptions(legacy="1.25", suppress=True)
# Codex integration: inputs are one level above this review directory.
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda f: os.path.join(D, f)

# Fail closed on modified study data before any comparisons.
import json, hashlib
for _entry in json.load(open(P("audit_manifest.json"), encoding="utf-8"))["files"]:
    with open(P(os.path.basename(_entry["path"])), "rb") as _source:
        if hashlib.sha256(_source.read()).hexdigest() != _entry["sha256"]:
            raise ValueError(_entry["path"])
nan = float("nan")
num = lambda s: float(s) if s not in ("", "nan", "NaN") else nan
N01 = NormalDist()
r2 = lambda x: round(float(x), 2)


def head(s):
    print("\n" + "=" * 6, s, "=" * 6)


rows = list(csv.DictReader(open(P("input.csv"), encoding="utf-8")))
days, book = [], {}
for r in rows:
    for k in r:
        if k not in ("t", "e", "ticker", "exit"):
            r[k] = num(r[k])
    if r["e"] not in book:
        days.append(r["e"]); book[r["e"]] = []
    book[r["e"]].append(r)
E = np.array(days)


def avg_rank_desc(v):
    ok = [x for x in v if x == x]
    return [3.5 if x != x else sum(y > x for y in ok) + (sum(y == x for y in ok) + 1) / 2 for x in v]


AUX = {"Adj": lambda r: r["s2"] / r["sd20"], "Recent": lambda r: r["ret2"], "Day": lambda r: r["ret2"] - r["on2"], "Night": lambda r: r["on2"],
       "Volume": lambda r: r["relvol"], "Close": lambda r: r["clv"], "Trend": lambda r: r["ret5"] - r["ret2"], "Pre": lambda r: r["pm_gap"],
       "Cool": lambda r: -abs(r["pm_gap"]), "News": lambda r: r["n_pos"] - r["n_neg"] + r["on_pos"] - r["on_neg"]}
SEL = ["K3", "Half", "Score", "Safe", "K1", "K5"] + list(AUX)
EXI = ["Next", "T1"] + [a + str(m) for m in (5, 15, 23) for a in ("Loss", "Win", "Weak", "Strong", "All", "Wait")]
NAMES = [s + "_" + x for s in SEL for x in EXI]


def weights(g):
    out = {"K3": [1 / 3] * 3 + [0] * 7, "Half": [.5, .25, .25] + [0] * 7, "K1": [1] + [0] * 9, "K5": [.2] * 5 + [0] * 5}
    s = [max(0, r["s2"]) for r in g[:3]]; out["Score"] = [x / sum(s) for x in s] + [0] * 7
    s = [1 / r["sd20"] for r in g[:3]]; out["Safe"] = [x / sum(s) for x in s] + [0] * 7
    for n, f in AUX.items():
        a = avg_rank_desc([f(r) for r in g[:6]])
        pick = sorted(range(6), key=lambda i: (i + 1 + a[i], i))[:3]
        out[n] = [1 / 3 if i in pick else 0 for i in range(10)]
    return out


def paths(g, d, lag=1):
    full = [r["next"] / r["open"] - 1 for r in g]
    k = "c30" if d < "2026-11-01" else "c25"
    sh = [sum(math.expm1(r["ret1"]) >= h for h in (.05, .06, .07, .08)) / 4 for r in g]
    out = {"Next": full, "T1": [f + s * (r[k] / r["open"] - 1 - f) for f, s, r in zip(full, sh, g)]}
    for m in (5, 15, 23):
        sig = [r[f"c{m}"] / r["open"] - 1 for r in g]
        med = median(sig)
        px = [r[f"o{m + lag}"] for r in g]
        sale = [p / r["open"] - 1 if p == p else f for p, r, f in zip(px, g, full)]
        for a, t in (("Loss", lambda x: x < 0), ("Win", lambda x: x > 0), ("Weak", lambda x: x < med), ("Strong", lambda x: x > med)):
            out[a + str(m)] = [q if t(x) else f for q, x, f in zip(sale, sig, full)]
        out["All" + str(m)] = sale
        out["Wait" + str(m)] = [r["next"] / p - 1 if p == p else 0. for p, r in zip(px, g)]
    return out


X = np.zeros((len(days), len(NAMES)))
for i, d in enumerate(days):
    w, p = weights(book[d]), paths(book[d], d)
    X[i] = [sum(a * b for a, b in zip(w[s], p[x])) for s in SEL for x in EXI]
col = {n: i for i, n in enumerate(NAMES)}
tot = lambda x: (np.prod(1 + x, axis=0) - 1) * 100
lg = np.log1p


def mdd(x):
    nav = np.cumprod(1 + x, axis=0)
    return ((nav / np.maximum(1, np.maximum.accumulate(nav, axis=0))) - 1).min(axis=0) * 100


head("A. 320개 독립 재구성")
dl = list(csv.reader(open(P("daily.csv"), encoding="utf-8")))
assert dl[0][1:] == NAMES and [r[0] for r in dl[1:]] == days
print("daily.csv 123×320 최대 차이:", f"{np.abs(np.array([[float(v) for v in r[1:]] for r in dl[1:]]) - X).max():.1e}", end=" | ")
sm = {r[""]: r for r in csv.DictReader(open(P("summary.csv"), encoding="utf-8"))}
W = {"Jul": E >= "2026-07", "Q4": E >= "2026-10", "Both": E >= "2026-11", "Nov": (E >= "2026-11") & (E < "2026-12"), "Dec": E >= "2026-12"}
print("summary.csv 수익·낙폭 최대 차이(%p):", f"{max(max(abs(tot(X[m])[i] - float(sm[n][k])), abs(mdd(X[m])[i] - float(sm[n][k + '_DD']))) for k, m in W.items() for n, i in list(col.items())[::7]):.1e}")
ld = list(csv.DictReader(open(P("learn.csv"), encoding="utf-8")))
LN = [k for k in ld[0] if k]
L = np.full((len(days), 24), nan)
for r in ld:
    L[days.index(r[""])] = [float(r[k]) for k in LN]
i0 = LN.index("0_0_1_0")
M, AV = L[:, i0], L.mean(1)
O, T1, HF = X[:, col["K3_Next"]], X[:, col["K3_T1"]], X[:, col["Half_T1"]]
b, dcm = W["Both"], W["Dec"]

head("B. 사전 조건(BRIEF.md:7)과 보고서 문장 대조")
R = {k: tot(X[m]) for k, m in W.items()}; D2 = {k: mdd(X[m]) for k, m in W.items()}
bench = {k: max(R[k][0], R[k][1]) for k in R}
ok = np.where(np.all([R[k] > bench[k] for k in ("Jul", "Q4", "Nov", "Dec")], axis=0))[0]
diff = lg(X[b]) - lg(O[b])[:, None]
d3 = np.expm1(np.sort(diff, axis=0)[:-3].sum(0)) * 100
for i in ok:
    print("4개 기간 모두 공식·T1 초과:", NAMES[i], "| 최고 3일 제외", r2(d3[i]), "| 낙폭 11월~", r2(D2["Both"][i]), "(공식", r2(D2["Both"][0]), ") 12월", r2(D2["Dec"][i]), "(공식", r2(D2["Dec"][0]), ")")
print("23분 모형에 같은 조건:", {k: (r2(tot(M[W[k]])), "기준", r2(bench[k]), "통과" if tot(M[W[k]]) > bench[k] else "탈락") for k in ("Q4", "Nov", "Dec")},
      "| 11월~ 공식 대비 최고 3일 제외", r2(100 * math.expm1(np.sort(lg(M[b]) - lg(O[b]))[:-3].sum())))
print("report.md:32 대조(11월~):", {n: (r2(R["Both"][col[n]]), "낙폭", r2(D2["Both"][col[n]])) for n in ("K5_Next", "Safe_Next", "Pre_Next", "Volume_Next")}, "| 보조순위 중 공식 초과:", [n for n in AUX if R["Both"][col[n + "_Next"]] > R["Both"][0]], r2(R["Both"][col["Trend_Next"]]))
print("12월에 공식보다 높은 비율: 320개", f"{(R['Dec'] > R['Dec'][0]).mean():.0%}", "24개", f"{(tot(L[dcm]) > R['Dec'][0]).mean():.0%}", "| 344개 중 모형의 12월 순위", int((np.r_[R["Dec"], tot(L[dcm])] > tot(M[dcm])).sum()) + 1)
sp = lambda a, c: r2(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(c)))[0, 1])
pre = (E >= "2026-08-28") & (E <= "2026-10-29"); n19 = (E >= "2026-11") & (E <= "2026-11-27")
print("순위 지속성: 320개 11월→12월", sp(R["Nov"], R["Dec"]), "| 24개 11/2~27→12월", sp(tot(L[n19]), tot(L[dcm])), "| 24개 8/28~10/29→11월", sp(tot(L[pre]), tot(L[W["Nov"]])))
for lab, m in (("11월용(8/28~10/29)", pre), ("12월용(11/2~11/27)", n19)):
    ch = []
    for i in np.where(m)[0]:
        q = m.copy(); q[i] = False; k = int(tot(L[q]).argmax())
        if k != i0:
            ch.append((days[i][5:], LN[k], "다음 달", r2(tot(L[W["Nov"] if m is pre else dcm])[k])))
    print(f"하루씩 빼고 다시 고르기 {lab}: {int(m.sum())}가지 중 {len(ch)}가지에서 선택이 바뀜", ch)

head("C. 공식·T1 대비 차이의 불확실성")


def rc(delta, block, B=20000, seed=7):
    n = len(delta); rg = np.random.default_rng(seed)
    sd = delta.std(0, ddof=1); z = delta / np.where(sd > 0, sd, 1)
    ob = z.mean(0); z = z - ob; mxs = []
    for _ in range(B // 500):
        ix = ((rg.integers(n, size=(500, -(-n // block), 1)) + np.arange(block)) % n).reshape(500, -1)[:, :n]
        mxs.append(z[ix].mean(1).max(1))
    return (1 + (np.concatenate(mxs)[:, None] >= ob - 1e-12).sum(0)) / (B + 1)


pv = {k: rc(diff, k) for k in (1, 3, 5)}
for n in ("K3_T1", "Half_T1", "K1_T1"):
    print("공식 대비 320개 보정 p", n, {k: round(float(v[col[n]]), 3) for k, v in pv.items()}, "보고서", [round(float(sm[n]["p" + str(k)]), 3) for k in (1, 3, 5)])
all344 = np.column_stack([X, L]); tq = {17: 1.746, 37: 1.688}; z2 = N01.inv_cdf(.95) + N01.inv_cdf(.80)
for lab, m in (("11월~", b), ("12월", dcm)):
    for a, y, ref in ((M, O, "모형-공식"), (M, T1, "모형-T1"), (AV, T1, "24평균-T1"), (T1, O, "T1-공식"), (HF, T1, "Half-T1")):
        q = lg(a[m]) - lg(y[m]); n = len(q); se = q.std(ddof=1) / math.sqrt(n); c = tq[n] * se * n * 100
        extra = ""
        if ref.startswith("모형"):
            extra = f" | 단독 p {rc(q[:, None], 3)[0]:.2f}, 24개 보정 {rc(lg(L[m]) - lg(y[m])[:, None], 3)[i0]:.2f}, 344개 보정 {rc(lg(all344[m]) - lg(y[m])[:, None], 3)[320 + i0]:.2f}"
        need = "-" if q.mean() <= 0 else str(math.ceil((z2 * q.std(ddof=1) / q.mean()) ** 2)) + "회" if q.mean() > 2e-4 else ">1만회"
        print(f"{lab:<5}{ref:<10} 로그차 합 {100 * q.sum():+6.2f} (90% 구간 {100 * q.sum() - c:+.1f}~{100 * q.sum() + c:+.1f}) t={q.mean() / se:+.2f} | 관측 효과가 참일 때 검정력 80%에 필요한 진입 {need}{extra}")

head("D. CSCV-PBO (선택 기준은 복리인데 overfit.py 기본값은 샤프)")


def pbo(r, S=8, kind="sharpe", refs=()):
    parts = np.array_split(np.arange(len(r)), S)
    f = (lambda y: np.prod(1 + y, 0) - 1) if kind == "return" else (lambda y: y.mean(0) / np.where(y.std(0, ddof=1) > 0, y.std(0, ddof=1), 1))
    pc, lose = [], [[] for _ in refs]
    for c in combinations(range(S), S // 2):
        i = np.concatenate([parts[k] for k in c]); o = np.concatenate([parts[k] for k in range(S) if k not in c])
        k = int(np.argmax(f(r[i]))); q = f(r[o]); pc.append((q < q[k]).sum() / (len(q) - 1))
        for u, ref in enumerate(refs):
            lose[u].append(np.prod(1 + r[o, k]) < np.prod(1 + ref[o]))
    return np.mean(np.array(pc) <= .5), np.median(pc), [float(np.mean(x)) for x in lose]


for lab, r, refs in (("320개 11월~", X[b], (O[b], T1[b])), ("344개 11월~", all344[b], (O[b], T1[b])), ("320개 7월~", X, (O, T1)), ("24개 11월~", L[b], (O[b], T1[b])), ("24개 8/28~", L[41:], (O[41:], T1[41:]))):
    for kind in ("sharpe", "return"):
        p, md, lo = pbo(r, 8, kind, refs); rng_ = [pbo(r, S, kind)[0] for S in (6, 8, 10)]
        print(f"{lab:<11}{'샤프' if kind == 'sharpe' else '복리'} 8블록 PBO {p:.0%}, 표본밖 백분위 중앙 {md:.0%} (6·8·10블록 {min(rng_):.0%}~{max(rng_):.0%}) | 뽑힌 1위의 표본밖 수익이 공식보다 낮음 {lo[0]:.0%}, T1보다 낮음 {lo[1]:.0%}")
p, md, _ = pbo(diff[:, 1:]); print(f"공식 대비 로그초과 319개: PBO {p:.0%} 중앙 {md:.0%}")
EL, ELT = lg(L) - lg(O)[:, None], lg(L) - lg(T1)[:, None]
p, md, _ = pbo(EL[b]); print(f"24개 공식 대비 로그초과 11월~: PBO {p:.0%} 중앙 {md:.0%}")

head("E. 유효 시행·DSR")


def eff(r, th=.8, order=None):
    z = r - r.mean(0); s = np.linalg.norm(z, axis=0); z = z / np.where(s > 0, s, 1); C = np.abs(z.T @ z); reps = []
    for j in (range(r.shape[1]) if order is None else order):
        if not reps or not (C[j, reps] >= th).any():
            reps.append(j)
    return len(reps)


def dsr(x, r, n):
    sh = r.mean(0) / np.where(r.std(0, ddof=1) > 0, r.std(0, ddof=1), 1)
    sr = x.mean() / x.std(ddof=1); z = (x - x.mean()) / x.std(); g3, g4 = (z ** 3).mean(), (z ** 4).mean(); g = 0.5772156649015329
    s0 = 0 if n < 2 else math.sqrt(sh.var(ddof=1)) * ((1 - g) * N01.inv_cdf(1 - 1 / n) + g * N01.inv_cdf(1 - 1 / (n * math.e)))
    return N01.cdf((sr - s0) * math.sqrt(len(x) - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr * sr))


rg = np.random.default_rng(3)
for lab, r in (("320개 11월~", X[b]), ("344개 11월~", all344[b]), ("320개 7월~", X), ("공식초과 319개", diff[:, 1:]), ("24개 11월~", L[b]), ("24개 공식초과 11월~", EL[b])):
    od = [eff(r, .8, rg.permutation(r.shape[1])) for _ in range(200)]
    print(f"{lab:<16} 유효시행: 0.8 기준 {eff(r)} (열 순서만 바꿔도 {min(od)}~{max(od)}), 0.7 기준 {eff(r, .7)}, 0.9 기준 {eff(r, .9)}, 0.95 기준 {eff(r, .95)}")
for lab, r in (("320개 11월~", X[b]), ("344개 11월~", all344[b]), ("320개 7월~", X)):
    k = int(tot(r).argmax()); e = eff(r); n = r.shape[1]
    print(f"{lab} 누적 1위 {(NAMES + LN)[k]}: DSR n={e} {dsr(r[:, k], r, e):.2f}, n={n} {dsr(r[:, k], r, n):.2f}, n=5000 {dsr(r[:, k], r, 5000):.2f} | 같은 식(n={e})을 공식에 쓰면 {dsr(r[:, 0], r, e):.2f}, T1에 쓰면 {dsr(r[:, 1], r, e):.2f}")
r = diff[:, 1:]; k = int(r.sum(0).argmax()); print("공식초과 319개 누적 1위", NAMES[k + 1], {f"n={n}": r2(dsr(r[:, k], r, n)) for n in (eff(r), 319)})
for lab, r in (("공식초과", EL[b]), ("T1초과", ELT[b])):
    print(f"23분 모형 {lab} 11월~: 시행 1회로 보면 {dsr(r[:, i0], r, 1):.2f}, n={eff(r)} {dsr(r[:, i0], r, eff(r)):.2f}, n=24 {dsr(r[:, i0], r, 24):.2f}")

head("F. 전진 선택 표(report.md:49-58) 재계산")
fam = {"320개": (X, np.arange(320), 0), "매도 20개": (X, np.arange(20), 0), "종목·비중 16개": (X, np.arange(0, 320, 20), 0), "학습 24개": (L, np.arange(24), 41)}
nov0, dec0 = days.index("2026-11-02"), days.index("2026-12-01")
for lab, (Z, c, s0) in fam.items():
    for w in (20, 40):
        out = []
        for s in range(5):
            y = O.copy()
            for j in range(s0 + w + 1 + s, len(days), 5):
                tr = [i for i in range(s0, len(days)) if book[days[i]][0]["exit"] <= book[days[j]][0]["t"]][-w:]
                y[j:j + 5] = Z[j:j + 5, c[int(tot(Z[np.ix_(tr, c)]).argmax())]]
            out.append([tot(y[nov0:dec0]), tot(y[dec0:]), tot(y[nov0:]), tot(y[-5:])])
        out = np.array(out); print(f"{lab} {w}일  평균/최악  " + "  ".join(f"{k} {a:+.2f}/{q:+.2f}" for k, a, q in zip(("11월", "12월", "11월~", "최근5"), out.mean(0), out.min(0))))
for lab in ("320개", "매도 20개"):
    c = fam[lab][1]; a, z = E <= "2026-10-29", n19
    k1, k2 = c[int(tot(X[a][:, c]).argmax())], c[int(tot(X[z][:, c]).argmax())]; y = np.r_[X[nov0:dec0, k1], X[dec0:, k2]]
    print("월 분할", lab, NAMES[k1], r2(tot(X[nov0:dec0, k1])), "→", NAMES[k2], r2(tot(X[dec0:, k2])), "연결", r2(tot(y)), "최근5", r2(tot(y[-5:])))

head("G. 23분 모형 우위의 출처")
tr = {(r["e"], r["ticker"]): (float(r["forecast"]), r["early"] == "True", float(r["keep"]), float(r["sell"])) for r in csv.DictReader(open(P("model_trades.csv"), encoding="utf-8"))}


def replay(flip=(), skip=None):
    out = np.full(len(days), nan)
    for i, d in enumerate(days[41:], 41):
        v = []
        for r in book[d][:3]:
            f, e, k, s = tr[(d, r["ticker"])]
            e = (not e) if (d, r["ticker"]) in flip else e
            v.append(0. if r["ticker"] == skip else (s if e else k))
        out[i] = sum(v) / 3
    return out


assert np.allclose(replay()[41:], M[41:], atol=1e-9)
sh = lambda y: f"11월 {tot(y[W['Nov']]):+.2f} 12월 {tot(y[dcm]):+.2f} 11월~ {tot(y[b]):+.2f}"
s1, s2, s3 = ("2026-12-10", "SNDK"), ("2026-11-24", "NBIS"), ("2026-11-24", "CRWV")
print("원 모형", sh(M), "| T1", sh(T1), "| 공식", sh(O))
print(f"12/10 SNDK 한 건(예측 {100 * tr[s1][0]:+.2f}%p)을 보유로 바꾸면:", sh(replay([s1])))
print(f"11/24 NBIS·CRWV 두 건(예측 {100 * tr[s2][0]:+.2f}, {100 * tr[s3][0]:+.2f}%p)을 보유로 바꾸면:", sh(replay([s2, s3])))
print("세 건 모두 보유로 바꾸면:", sh(replay([s1, s2, s3])))
fc = np.array([v[0] for (d, _), v in tr.items() if d >= "2026-11"]); ac = np.array([v[3] - v[2] for (d, _), v in tr.items() if d >= "2026-11"])
print("11월~ 111건: |예측|<0.2%p", int((abs(fc) < .002).sum()), "건, <0.5%p", int((abs(fc) < .005).sum()), f"건 | 표준편차 예측 {100 * fc.std():.2f}%p, 실제 {100 * ac.std():.2f}%p")
for ref, y in (("공식", O), ("T1", T1)):
    for lab, m in (("11월~", b), ("12월", dcm)):
        q = lg(M[m]) - lg(y[m]); o = np.argsort(-q); dd = E[m]
        print(f"{lab} 모형-{ref}: 이긴 날 {(q > 1e-9).sum()}, 진 날 {(q < -1e-9).sum()}, 같은 날 {(abs(q) <= 1e-9).sum()} | 로그차 합 {100 * q.sum():+.2f}, 상위 1일 제외 {100 * np.sort(q)[:-1].sum():+.2f}, 3일 제외 {100 * np.sort(q)[:-3].sum():+.2f} | 상위 {[(dd[i][5:], r2(100 * q[i])) for i in o[:3]]}")
for lab, m in (("11월~", b), ("12월", dcm)):
    tk = sorted({r["ticker"] for d in E[m] for r in book[d][:3]}); res = []
    for s in tk:
        zo = np.array([sum(0 if r["ticker"] == s else r["next"] / r["open"] - 1 for r in book[d][:3]) / 3 for d in days])
        zt = np.array([sum(0 if r["ticker"] == s else p for r, p in zip(book[d][:3], paths(book[d], d)["T1"][:3])) / 3 for d in days]); zm = replay(skip=s)
        res.append((s, tot(zm[m]) - tot(zo[m]), tot(zm[m]) - tot(zt[m])))
    c = min(res, key=lambda t: t[2]); print(f"{lab} 티커 하나씩 제외({len(tk)}개): 모형>공식 {sum(r[1] > 0 for r in res)}개, 모형>T1 {sum(r[2] > 0 for r in res)}개, T1 대비 최악 {c[0]} {c[2]:+.2f}%p")
for c in (.001, .0025):
    g = lambda y, m: r2(tot((1 + y[m]) * (1 - c) / (1 + c) - 1))
    print(f"편도 비용 {c:.2%}: 11월~ 공식 {g(O, b)}, T1 {g(T1, b)}, Half {g(HF, b)}, 모형 {g(M, b)}, 24평균 {g(AV, b)} | 12월 공식 {g(O, dcm)}, T1 {g(T1, dcm)}, 모형 {g(M, dcm)}")
bn = {r["e"]: (float(r["EW"]), float(r["QQQ"])) for r in csv.DictReader(open(P("bench.csv"), encoding="utf-8"))}
B2 = np.array([bn[d] for d in days]); print("벤치마크 파일값의 누적만 검산(EW, QQQ):", {k: tot(B2[m]).round(2).tolist() for k, m in {**W, "Last5": E >= days[-5]}.items()}, "낙폭 11월~", mdd(B2[b]).round(2).tolist())
