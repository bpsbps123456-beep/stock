# -*- coding: utf-8 -*-
"""독립 검산 1 (Opus 5.6). input.csv만으로 공식·T1·Half_T1과 23분 모형을 처음부터 다시 계산한다.
원 프로젝트 모듈은 import하지 않는다. 파일을 쓰지 않는다(표준 출력만)."""
import sys
sys.path.pop(0)                      # 스크립트 폴더 제거: study.py 등이 우연히 import되지 않게
import os, csv, json, math, hashlib, datetime as dt
from itertools import product, permutations
from collections import Counter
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


def head(s):
    print("\n" + "=" * 6, s, "=" * 6)


# ---------------------------------------------------------------- 0. 무결성
head("0. 입력 무결성·특징값 날짜 정렬")
for name, man in (("input.csv", "inputs_manifest.json"), ("bench.csv", "audit_manifest.json")):
    raw = open(P(name), "rb").read()
    want = [f for f in json.load(open(P(man), encoding="utf-8"))["files"] if f["path"].endswith("/" + name)][0]
    print(name, "bytes", len(raw), "/", want["bytes"], "sha256 일치", hashlib.sha256(raw).hexdigest() == want["sha256"])
rows = list(csv.DictReader(open(P("input.csv"), encoding="utf-8")))
TXT = {"t", "e", "ticker", "exit"}
days, book = [], {}
for r in rows:
    for k in r:
        if k not in TXT:
            r[k] = num(r[k])
    if r["e"] not in book:
        days.append(r["e"]); book[r["e"]] = []
    book[r["e"]].append(r)
hol = {"2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25"}
cal, d0 = [], dt.date(2026, 7, 1)
while d0 <= dt.date(2026, 12, 24):
    if d0.weekday() < 5 and d0.isoformat() not in hol:
        cal.append(d0.isoformat())
    d0 += dt.timedelta(1)
print("세션", len(days), "| 거래일 달력과 일치", cal == days + ["2026-12-24"], "| t_j==e_(j-1)", all(book[days[i]][0]["t"] == days[i - 1] for i in range(1, 123)),
      "| exit_j==e_(j+1)", all(book[days[i]][0]["exit"] == days[i + 1] for i in range(122)), "| 순위=s2 내림차순", all(book[d][i]["s2"] >= book[d][i + 1]["s2"] for d in days for i in range(9)))
ix = {(r["e"], r["ticker"]): r for r in rows}
pair = [(r, ix[(r["exit"], r["ticker"])]) for r in rows if (r["exit"], r["ticker"]) in ix]
print("이틀 연속 등장", len(pair), "쌍: next==다음날 open", sum(a["next"] == b["open"] for a, b in pair),
      "| 다음날의 '전전일 수익'==오늘의 '전일 수익'", sum(abs(b["ret2"] - b["ret1"] - a["ret1"]) < 1e-9 for a, b in pair))
q = [(b["ret1"], a["ret1"], math.log(1 + a["pm_gap"]) + math.log(a["next"] / a["open"]) - math.log(1 + b["pm_gap"])) for a, b in pair if a["pm_gap"] == a["pm_gap"] and b["pm_gap"] == b["pm_gap"]]
q = np.array(q)
print("  가격으로 역산한 당일 종가수익 vs 다음날 ret1 상관 %.3f, 중앙 절대오차 %.2f%%p | 하루 어긋난 정렬이면 상관 %.3f" % (np.corrcoef(q[:, 0], q[:, 2])[0, 1], 100 * np.median(abs(q[:, 0] - q[:, 2])), np.corrcoef(q[:, 1], q[:, 2])[0, 1]))
for k in ("pm_gap", "o24", "o25", "c23", "c25", "c30"):
    miss = [(r["e"], r["ticker"]) for r in rows if r["rank"] <= 3 and r[k] != r[k]]
    if miss:
        print("상위3 결측", k, miss)

# ---------------------------------------------------------------- 1. 공식·T1·Half_T1
head("1. 공식·T1·Half_T1 (수익%/최대낙폭%)")


def stat(x):
    nav = hi = 1.0
    dd = 0.0
    for r in x:
        nav *= 1 + r
        hi = max(hi, nav)
        dd = min(dd, nav / hi - 1)
    return (nav - 1) * 100, dd * 100


def share(r):
    return sum(math.expm1(r["ret1"]) >= h for h in (.05, .06, .07, .08)) / 4


def trio(price=None, sharemap=None):
    o, t, h = [], [], []
    for d in days:
        g = book[d][:3]
        k = price or ("c30" if d < "2026-11-01" else "c25")           # 미국 서머타임 종료 2026-11-01
        b = [r["next"] / r["open"] - 1 for r in g]
        z = []
        for r, v in zip(g, b):
            s = (sharemap or {}).get((d, r["ticker"]), share(r))
            e = r[k] / r["open"] - 1 if r[k] == r[k] else v
            z.append(s * e + (1 - s) * v)
        o.append(sum(b) / 3); t.append(sum(z) / 3); h.append(z[0] / 2 + z[1] / 4 + z[2] / 4)
    return np.array(o), np.array(t), np.array(h)


off, t1, half = trio()
S = {"공식": off, "T1": t1, "Half_T1": half}
E = np.array(days)
W = {"7월~": E >= "2026-07", "4분기": E >= "2026-10", "11월~": E >= "2026-11", "11월": (E >= "2026-11") & (E < "2026-12"),
     "12월": E >= "2026-12", "최근5": E >= days[-5], "11월~ -11/24": (E >= "2026-11") & (E != "2026-11-24"),
     "12월 -12/10": (E >= "2026-12") & (E != "2026-12-10"),
     "11월~ -둘다": (E >= "2026-11") & (E != "2026-11-24") & (E != "2026-12-10")}
print("표본수:", {k: int(v.sum()) for k, v in W.items()})


def table(S, W=W):
    for n, x in S.items():
        print(f"{n:<12}", " ".join(f"{k}:{stat(x[m])[0]:+.2f}/{stat(x[m])[1]:.2f}" for k, m in W.items()))


table(S)
aud = {r[""]: r for r in csv.DictReader(open(P("audit.csv"), encoding="utf-8"))}
CC = (("4분기", "Q4"), ("11월~", "Both"), ("11월", "Nov"), ("12월", "Dec"), ("최근5", "Last5"), ("11월~ -11/24", "NoNov24"), ("12월 -12/10", "NoDec10"))


def against(S, names):
    return max(max(abs(stat(S[n][W[k]])[0] - float(aud[a][c])), abs(stat(S[n][W[k]])[1] - float(aud[a][c + "_dd"]))) for n, a in names for k, c in CC)


print("audit.csv와 최대 차이(%p):", f"{against(S, (('공식', 'K3_Next'), ('T1', 'K3_T1'), ('Half_T1', 'Half_T1'))):.1e}", "| 12/21~23 공식 누적", round(stat(off[-3:])[0], 2))
for d in ("2026-11-24", "2026-12-10"):
    i = days.index(d); print(" ", d, [r["ticker"] for r in book[d][:3]], "공식 %.2f T1 %.2f Half %.2f" % (100 * off[i], 100 * t1[i], 100 * half[i]), "T1 조기비율", [share(r) for r in book[d][:3]])
for p in ("o25", "c30"):
    o, t, h = trio(p); print(f"  T1 조기 매도가를 {p}로 바꾸면(11월 이후만 유효): T1 11월 {stat(t[W['11월']])[0]:+.2f} 12월 {stat(t[W['12월']])[0]:+.2f} 11월~ {stat(t[W['11월~']])[0]:+.2f} | Half 11월~ {stat(h[W['11월~']])[0]:+.2f} 12월 {stat(h[W['12월']])[0]:+.2f}")
near = [((d, r["ticker"]), math.expm1(r["ret1"])) for d in days if d >= "2026-11" for r in book[d][:3] if min(abs(math.expm1(r["ret1"]) - h) for h in (.05, .06, .07, .08)) < .0015]
alt = []
for m in product((0, 1), repeat=len(near)):
    mp = {}
    for on, (k, v) in zip(m, near):
        h = min((.05, .06, .07, .08), key=lambda h: abs(v - h)); s = sum(v >= x for x in (.05, .06, .07, .08)) / 4
        mp[k] = s + (.25 if v < h else -.25) * on
    alt.append([stat(trio(None, mp)[1][W[k]])[0] for k in ("12월", "11월~")])
alt = np.array(alt); print("  T1 문턱 ±0.15%p 이내 거래", len(near), "/111 →공급원 차이로 모두 뒤집힐 수 있다고 봐도 T1 12월", alt[:, 0].min().round(2), "~", alt[:, 0].max().round(2), " 11월~", alt[:, 1].min().round(2), "~", alt[:, 1].max().round(2))
om = list(csv.DictReader(open(P("omit.csv"), encoding="utf-8"))); worst = 0; cnt = Counter()
for r in om:
    m = E >= r["start"]
    z = lambda w, early: np.array([sum(u * (0 if x["ticker"] == r["ticker"] else (lambda f, e, s: f + s * (e - f))(x["next"] / x["open"] - 1, x["c25"] / x["open"] - 1, share(x) if early else 0)) for u, x in zip(w, book[d][:3])) for d in days])
    v = [stat(z([1 / 3] * 3, 0)[m])[0], stat(z([1 / 3] * 3, 1)[m])[0], stat(z([.5, .25, .25], 1)[m])[0]]
    worst = max(worst, max(abs(v[i] - float(r[c])) for i, c in enumerate(("base", "early", "half"))))
    cnt[(r["start"], "T1>공식")] += v[1] > v[0]; cnt[(r["start"], "Half>공식")] += v[2] > v[0]; cnt[(r["start"], "Half>T1")] += v[2] > v[1]; cnt[(r["start"], "n")] += 1
print("  omit.csv 최대 차이(%p):", f"{worst:.1e}", dict(cnt))

# ---------------------------------------------------------------- 2. 23분 모형
head("2. 23분 모형 재구현 (엄격한 시간 순서: 라벨 청산일 <= 결정일 t)")
top = [r for d in days for r in book[d][:3]]
J = np.repeat(np.arange(len(days)), 3)
base = np.array([[r["rank"], r["s2"], r["ret1"], r["ret2"] - r["ret1"], r["sd20"], math.log(1 + r["relvol"]), r["clv"],
                  0.0 if r["pm_gap"] != r["pm_gap"] else r["pm_gap"], float(math.expm1(r["ret1"]) >= .05),
                  r["c5"] / r["open"] - 1, r["c15"] / r["c5"] - 1, r["c23"] / r["c15"] - 1] for r in top])
F = ["rank", "acc", "day", "prev", "vol", "volume", "clv", "pm", "jump", "gap0-5", "mid5-15", "last15-23"]
peer = np.vstack([np.repeat(base[J == j][:, [1, 2, 8, 9, 10, 11]].mean(0)[None], 3, 0) for j in range(len(days))])
keep = np.array([r["next"] / r["open"] - 1 for r in top])
EX = np.array([r["exit"] for r in top])
TT = np.array([book[d][0]["t"] for d in days])


def fit(X, y, alpha):
    """절편에 벌점 없는 릿지, SVD 해. 벌점 = n*alpha."""
    mu = X.mean(0)
    sd = np.sqrt(((X - mu) ** 2).mean(0))
    sd = np.where(sd < 1e-9, 1, sd)
    U, s, V = np.linalg.svd((X - mu) / sd, full_matrices=False)
    return mu, sd, y.mean(), V.T @ (s / (s * s + len(y) * alpha) * (U.T @ (y - y.mean())))


def model(col="o24", w=0, peers=0, alpha=1., hurdle=0., labels="strict", X0=None, start=41, full=False):
    """labels: strict = 청산일<=결정일(원 설계), same = 당일 시가 청산분까지(09:53에는 이미 앎), embargo = 하루 더 뺌."""
    sell = np.array([r[col] / r["open"] - 1 for r in top])
    adv = sell - keep
    X = (np.hstack([base, peer]) if peers else base) if X0 is None else X0
    pred = np.full(len(top), nan); par = {}
    for j in range(start, len(days)):
        ok = {"strict": EX <= TT[j], "same": EX <= days[j], "embargo": EX <= TT[j - 1]}[labels]
        if w:
            ok = ok & (J >= J[ok].max() - w + 1)
        ok = ok & np.isfinite(adv)
        mu, sd, m, b = fit(X[ok], adv[ok], alpha)
        pred[J == j] = m + (X[J == j] - mu) / sd @ b
        par[j] = (mu, sd, m, b)
    early = (pred > hurdle) & np.isfinite(adv)
    day = np.where(early, sell, keep).reshape(-1, 3).mean(1)
    day[:start] = nan
    return (pred, early, sell, day, par) if full else (pred, early, sell, day)


grid = list(product((20, 40, 0), (0, 1), (.1, 1), (0, .005)))
nm = lambda g: f"{g[0]}_{g[1]}_{g[2]}_{g[3]}"
H = {nm(g): model("o24", *g) for g in grid}
H2 = {nm(g): model("o25", *g) for g in grid}
saved = list(csv.DictReader(open(P("learn.csv"), encoding="utf-8")))
print("learn.csv 82일×24모형 최대 차이:", f"{max(abs(H[k][3][days.index(r[''])] - float(r[k])) for r in saved for k in H):.1e}")
tr = list(csv.DictReader(open(P("model_trades.csv"), encoding="utf-8")))
M = "0_0_1_0"
pred, early, sell, day = H[M]
par = model(full=True)[4]
z = [i for i in range(len(top)) if J[i] >= 41]
print("model_trades.csv 246건: 예측 최대 차이", f"{max(abs(pred[i] - float(t['forecast'])) for i, t in zip(z, tr)):.1e}", "| 매도판단 불일치", sum(str(bool(early[i])) != t["early"] for i, t in zip(z, tr)))
for d in ("2026-11-02", "2026-12-01", "2026-12-10"):
    j = days.index(d); ok = EX <= TT[j]
    print(f"  진입 {d}: 결정일 {TT[j]}, 학습 마지막 진입 {days[J[ok].max()]}(청산 {max(EX[ok].tolist())}), 표본 {int((ok & np.isfinite(sell - keep)).sum())}")
rs = np.random.default_rng(1); worst = 0
for j in range(86, 123):       # j일 이후 특징과 j-1 이후 라벨을 모두 망가뜨려도 예측이 같은가
    X = base.copy(); y = (sell - keep).copy()
    X[J > j] = rs.normal(size=X[J > j].shape) * 50; y[J >= j - 1] = rs.normal(size=int((J >= j - 1).sum())) * 50
    ok = EX <= TT[j]; mu, sd, m, b = fit(X[ok], y[ok], 1.)
    worst = max(worst, np.abs(m + (X[J == j] - mu) / sd @ b - pred[J == j]).max())
print("  j-1 이후 라벨·j 이후 특징 교란 뒤 11~12월 예측 변화:", worst)
Mod = {"모형": day, "모형 2분": H2[M][3], "24평균": np.mean([H[k][3] for k in H], 0), "24평균 2분": np.mean([H2[k][3] for k in H2], 0)}
W2 = {k: v for k, v in W.items() if k != "7월~"}
table(Mod, W2)
print("audit.csv와 최대 차이(%p):", f"{against(Mod, (('모형', 'Model'), ('모형 2분', 'ModelLag'), ('24평균', 'Learn'), ('24평균 2분', 'Lag2'))):.1e}")
nov3 = np.array([days[j][:7] == "2026-11" for j in J]); dec3 = np.array([days[j][:7] == "2026-12" for j in J])
print("조기 매도 수 11월", int(early[nov3].sum()), "/", int(nov3.sum()), " 12월", int(early[dec3].sum()), "/", int(dec3.sum()))

head("2b. 모형 선택")
pre = (E >= "2026-08-28") & np.array([book[d][0]["exit"] <= "2026-10-30" for d in days])       # 11/2 진입의 결정일 10/30
novs = (E >= "2026-11") & np.array([book[d][0]["exit"] <= "2026-11-30" for d in days])         # 12/1 진입의 결정일 11/30
print("선택 구간: 11월용", E[pre][0], E[pre][-1], int(pre.sum()), "| 12월용", E[novs][0], E[novs][-1], int(novs.sum()))
masks = (pre, novs, W["11월"], W["12월"], W["12월 -12/10"], W["최근5"], W["11월~"], W["11월~ -둘다"])
lab = ("8/28~10/29", "11/2~27", "11월", "12월", "12월-12/10", "최근5", "11월~", "11월~-둘다")
R = {k: [stat(H[k][3][m])[0] for m in masks] for k in H}
rks = [{k: i + 1 for i, k in enumerate(sorted(R, key=lambda k: -R[k][c]))} for c in range(len(masks))]
print(f"{'':<14}" + "".join(f"{x:>14}" for x in lab))
for k in sorted(R, key=lambda k: rks[1][k])[:6]:
    print(f"{k:<14}" + "".join(f"{R[k][c]:>10.2f}({rks[c][k]:>2})" for c in range(len(masks))))
arr = np.array(list(R.values()))
print("24개 중앙값   " + "".join(f"{v:>14.2f}" for v in np.median(arr, 0)))
print("24개 최소/최대 " + "".join(f"{a:>7.1f}/{b:<6.1f}" for a, b in zip(arr.min(0), arr.max(0))))
for n in S:
    v = [stat(S[n][m])[0] for m in masks]
    print(f"{n:<12}" + "".join(f"{x:>14.2f}" for x in v)); print("   이보다 높은 모형 수", dict(zip(lab, (arr > np.array(v)).sum(0).tolist())))
m19 = novs & (E != "2026-11-24")
o = sorted(H, key=lambda k: -stat(H[k][3][m19])[0])
print("11/24를 빼고 11월(11/2~27)로 고르면:", [(k, round(stat(H[k][3][m19])[0], 2), "12월", round(R[k][3], 2)) for k in o[:3]], "| 0_0_1_0은", o.index(M) + 1, "위")
for d in ("2026-11-24", "2026-12-10"):
    j = days.index(d); print(d, "판 종목 수별 모형 개수", dict(sorted(Counter(int(H[k][1][J == j].sum()) for k in H).items())), "24평균 %.2f 선택모형 %.2f" % (100 * Mod["24평균"][j], 100 * day[j]))
    mu, sd, m, b = par[j]
    for i in np.where(J == j)[0]:
        c = (base[i] - mu) / sd * b * 100
        print(f"    {top[i]['ticker']:<5} 예측 {100 * pred[i]:+.2f}%p = 평균 {100 * m:+.2f} + 장전 특징 {c[:9].sum():+.2f} + 개장 23분 특징 {c[9:].sum():+.2f} | 실제 조기매도 이득 {100 * (sell - keep)[i]:+.2f}%p")
bb = np.array([par[j][3] for j in range(86, 123)]).mean(0) * 100
print("11~12월 평균 표준화 계수(%p/1표준편차):", {f: round(v, 2) for f, v in zip(F, bb)})

head("2c. 규격·체결을 조금 바꾼 민감도 (취약성 확인용, 새 모형 선택 아님)")
var = {"원 설계": day, "라벨 j-1 포함": model(labels="same")[3], "라벨 하루 덜": model(labels="embargo")[3]}
for a in (.03, .3, .5, 2, 3, 10):
    var[f"벌점 {a}"] = model(alpha=a)[3]
for h in (-.002, .001, .002, .003, .005):
    var[f"문턱 {h:+.3f}"] = model(hurdle=h)[3]
for c, f in enumerate(F):
    var["빼기 " + f] = model(X0=np.delete(base, c, 1))[3]
keyw = ("11월", "12월", "12월 -12/10", "최근5", "11월~", "11월~ -둘다")
va = np.array([[stat(x[W[k]])[0] for k in keyw] for n, x in var.items() if n != "원 설계"])
print("변형", len(va), "개  최소", dict(zip(keyw, va.min(0).round(1).tolist())), " 중앙", dict(zip(keyw, np.median(va, 0).round(1).tolist())), " 최대", dict(zip(keyw, va.max(0).round(1).tolist())))
print("  T1 초과 수", {k: int((va[:, i] > stat(t1[W[k]])[0]).sum()) for i, k in enumerate(keyw)}, "| 공식 초과 수", {k: int((va[:, i] > stat(off[W[k]])[0]).sum()) for i, k in enumerate(keyw)})
v2 = {"장전 정보만": model(X0=base[:, :9])[3], "장전+0~5분(16분 지연 시세로 가능)": model(X0=base[:, :10])[3], "0~23분 수익만": model(X0=base[:, 9:])[3]}
for p in ("o25", "c25", "c30"):
    s2 = np.array([r[p] / r["open"] - 1 for r in top]); s2 = np.where(np.isfinite(s2), s2, keep)
    v2[f"같은 판단, 체결만 {p}"] = np.where(early, s2, keep).reshape(-1, 3).mean(1)
table(v2, {k: W[k] for k in keyw})

head("2d. 예측력과 무작위 매도 비교")
adv = sell - keep
for l, m in (("8/28~10/30", (J >= 41) & (J < 86)), ("11월", nov3), ("12월", dec3), ("11월~", nov3 | dec3)):
    p, a = pred[m], adv[m]
    print(f"{l:<11} n={len(p):>3} 순위상관 {np.corrcoef(p.argsort().argsort(), a.argsort().argsort())[0, 1]:+.2f} 방향적중 {((p > 0) == (a > 0)).mean():.0%} | 판 것의 이득 평균 {100 * a[p > 0].mean():+.2f}%p({(p > 0).sum()}건), 안 판 것 {100 * a[p <= 0].mean():+.2f}%p | 표본외 R2 {1 - ((a - p) ** 2).sum() / (a ** 2).sum():+.3f}")
rng = np.random.default_rng(56)
for l in ("11월~", "11월", "12월", "11월~ -둘다"):
    m = np.isin(J, np.where(W[l])[0])
    k3, s3, f3 = keep[m].reshape(-1, 3), sell[m].reshape(-1, 3), early[m].reshape(-1, 3)
    act = stat(np.where(f3, s3, k3).mean(1))[0]; B = 40000
    u = (rng.random((B, f3.size)).argsort(1) < f3.sum()).reshape(B, -1, 3)                       # 같은 수를 아무 종목·날에
    x = np.take_along_axis(np.broadcast_to(f3, (B,) + f3.shape), rng.random((B,) + f3.shape).argsort(2), 2)   # 날짜별 매도 수는 유지, 종목만 섞기
    z1, z2 = [(np.where(v, s3, k3).mean(2) + 1).prod(1) * 100 - 100 for v in (u, x)]
    pv = lambda z: (1 + (z >= act - 1e-9).sum()) / (B + 1)
    print(f"{l:<11} 실제 {act:+.2f} | 같은 횟수 무작위 중앙 {np.median(z1):+.2f} p={pv(z1):.3f} | 같은 날 안에서 종목만 섞기 중앙 {np.median(z2):+.2f} p={pv(z2):.3f} (단일 모형, 탐색 보정 전)")

head("3. 보고서 난수 결과 동일 시드 재현 (audit.py:36-55)")
rng = np.random.default_rng(20261226); perm = np.array(list(permutations(range(3))))
for l in ("11월~", "12월"):
    idx = np.where(W[l])[0]; n = len(idx)
    f3 = np.array([[r["next"] / r["open"] - 1 for r in book[days[i]][:3]] for i in idx]); c3 = np.array([[r["c25"] / r["open"] - 1 for r in book[days[i]][:3]] for i in idx])
    s3 = np.array([[share(r) for r in book[days[i]][:3]] for i in idx]); t3 = f3 + s3 * (c3 - f3)
    a = rng.integers(3, size=(50000, n)); p = perm[rng.integers(6, size=(50000, n))]
    h = (np.prod(1 + .75 * t3.mean(1) + .25 * t3[np.arange(n), a], 1) - 1) * 100; k = (np.prod(1 + (f3 + s3[np.arange(n)[:, None], p] * (c3 - f3)).mean(2), 1) - 1) * 100
    print(l, "1위 자리 무작위 중앙 %.2f p=%.3f | 급등 비율 섞기 중앙 %.2f p=%.3f" % (np.median(h), np.mean(h >= stat(half[idx])[0] - 1e-9), np.median(k), np.mean(k >= stat(t1[idx])[0] - 1e-9)))
