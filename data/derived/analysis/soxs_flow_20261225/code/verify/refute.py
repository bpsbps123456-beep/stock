"""초안 결론 반박. 거래·신호는 trades.csv, 가격은 engine 테이프, 포트폴리오·쉬기·무작위 계산은 새로 쓴다."""
import json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
import numpy as np, pandas as pd
import engine as E
import winrate as W
import switch as S

T0 = time.time()
ET, NEW, MIN = E.ET, E.NEW, E.MIN
DAYS, N = W.DAYS, len(W.DAYS)
R = {}
raw = pd.read_csv(OUT / "results/trades.csv", float_precision="round_trip")
raw = raw[raw.case == "lag1"].reset_index(drop=True)
loc = pd.to_datetime(raw.entry, utc=True).dt.tz_convert(ET)
sess = (loc + pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
raw["day"] = [next(d for d in DAYS if d >= x) for x in sess]
raw["hour"] = loc.dt.hour
s = raw[raw.world == "S"].copy()
START = np.array([(pd.Timestamp(d, tz=ET) - pd.Timedelta(hours=4)).value for d in DAYS])
ENDS = np.r_[START[1:], NEW]
tape = {"S": E.TAPES["SOXS"], "L": E.TAPES["SOXL"]}
MK = {w: np.array([float(m.mark(x)) for x in ENDS]) for w, m in tape.items()}
IX = {d: i for i, d in enumerate(DAYS)}
WIN = dict(jul=0, oct=IX["2026-10-01"], nov=IX["2026-11-02"], dec=IX["2026-12-01"], late=IX["2026-12-16"])

def legs(x):
    end = x.exit if x.exit else NEW
    k = int(np.searchsorted(ENDS, x.entry, "right")); last = x.paid; out = []
    while k < N - 1 and ENDS[k] < end:
        p = MK[x.world][k]; out.append((k, p / last)); last = p; k += 1
    out.append((k, x.sold / last)); return out

LEG = {i: legs(x) for i, x in zip(raw.index, raw.itertuples())}

def sim(side, a=0, drop=()):
    """side: 세션별 S/L/-(쉼). 지표마다 한 번에 한 건, 6분의 1씩 매일 재조정."""
    v = np.ones((6, N)); free = dict.fromkeys(E.RULES, 0); used = []
    for i, x in zip(ORD.index, ORD.itertuples()):
        k = IX[x.day]
        if k < a or side[k] != x.world or i in drop or x.plan < free[x.rule]:
            continue
        free[x.rule] = x.exit or 2**62; used.append(i)
        for d, r in LEG[i]:
            v[E.RULES.index(x.rule), d] *= r
    return v.mean(0) - 1, used

ORD = raw.sort_values(["plan", "world"], kind="stable")
cum = lambda r, a=0: float(np.prod(1 + r[a:]) - 1)
def dd(r):
    v = np.r_[1, np.cumprod(1 + r)]; return float((v / np.maximum.accumulate(v) - 1).min())
def four(side, drop=()):
    return {k: cum(sim(side, a, drop)[0], a) for k, a in WIN.items()}

NOW = np.array(["S"] * N)
base = {k: sim(NOW, a)[0] for k, a in WIN.items()}
R["base"] = {k: cum(base[k], a) for k, a in WIN.items()}

# 쉬기 건당 10건을 새로 계산
q = s[s.exit > 0].sort_values("exit", kind="stable")
qx, qr = q.exit.to_numpy(), q.ret.to_numpy()
cl = {pd.Timestamp(c, tz="UTC").tz_convert(ET).strftime("%Y-%m-%d"): c for c in E.CLOSES}
alld = sorted(cl)
asof = np.array([cl[alld[alld.index(d) - 1]] for d in DAYS])
cnt = np.searchsorted(qx, asof, "right")
avg10 = np.array([qr[k - 10:k].mean() if k >= 10 else np.nan for k in cnt])
rest = np.where(avg10 <= 0, "-", "S")
late = np.r_[rest[:1], rest[:-1]]
R["rest10"] = four(rest); R["rest10_lag1"] = four(late)
r_n, r_b = sim(rest, WIN["nov"])[0], base["nov"]
R["dd_nov"] = [dd(r_b[WIN["nov"]:]), dd(r_n[WIN["nov"]:])]

def runs(z):
    o = []; i = 0
    while i < N:
        j = i
        while j + 1 < N and z[j + 1] == z[i]: j += 1
        if z[i] == "-": o.append([DAYS[i], DAYS[j], j - i + 1])
        i = j + 1
    return o
R["rest_spells"] = runs(rest)
sp = []
for a, b, n in R["rest_spells"]:
    ia, ib = IX[a], IX[b]
    g = s[(s.day >= a) & (s.day <= b)]
    one = NOW.copy(); one[ia:ib + 1] = "-"
    sp.append([a, b, n, len(g), float((g.ret > 0).mean()) if len(g) else None, float(g.ret.sum()), cum(sim(one)[0]) - R["base"]["jul"],
               (cum(sim(one, WIN["nov"])[0], WIN["nov"]) - R["base"]["nov"]) if ia >= WIN["nov"] else None])
R["spell_effect"] = sp

# 쉰 거래의 성적
s["rested"] = s.day.map(lambda d: rest[IX[d]] == "-")
def desc(g): return [len(g), round(float((g.ret > 0).mean()), 4), round(float(g.ret.mean()), 5), round(float(g.ret.sum()), 4)] if len(g) else [0]
SP = [("jul_sep", "2026-07-01", "2026-09-30"), ("oct", "2026-10-01", "2026-10-31"), ("nov", "2026-11-01", "2026-11-30"),
      ("dec1", "2026-12-01", "2026-12-15"), ("dec2", "2026-12-16", "2026-12-24"), ("jul_nov", "2026-07-01", "2026-11-30"), ("dec", "2026-12-01", "2026-12-24"), ("all", "2026-07-01", "2026-12-24")]
for n, a, b in SP:
    g = s[(s.day >= a) & (s.day <= b)]
    R.setdefault("rested_vs_kept", {})[n] = dict(rested=desc(g[g.rested]), kept=desc(g[~g.rested]))
# 월별 합성(연속 경로)
con_b, con_r = sim(NOW)[0], sim(rest)[0]
mo = np.array([d[:7] for d in DAYS])
R["monthly_now_rest"] = {m: [cum(con_b[mo == m]), cum(con_r[mo == m])] for m in np.unique(mo)}

# 피한 거래 상위 손실 5개 빼기(두 쪽 모두에서 제거)
nv = s[(s.day >= "2026-11-01") & s.rested].sort_values("ret")
R["avoided_nov"] = desc(nv)
R["avoided_top5"] = nv.head(5)[["rule", "day", "entry_kst", "exit_kst", "ret"]].values.tolist()
for k in (1, 2, 3, 5):
    dr = set(nv.head(k).index)
    b, z = cum(sim(NOW, WIN["nov"], dr)[0], WIN["nov"]), cum(sim(rest, WIN["nov"], dr)[0], WIN["nov"])
    R.setdefault("drop_avoided_losers_nov", {})[k] = [b, z, z - b]
nj = s[s.rested].sort_values("ret")
for k in (1, 3, 5):
    dr = set(nj.head(k).index)
    b, z = cum(sim(NOW, 0, dr)[0]), cum(sim(rest, 0, dr)[0])
    R.setdefault("drop_avoided_losers_jul", {})[k] = [b, z, z - b]
gd = np.log1p(r_n[WIN["nov"]:]) - np.log1p(r_b[WIN["nov"]:])
o = np.argsort(-gd)
R["nov_diff_days"] = [[DAYS[WIN["nov"] + i], float(gd[i])] for i in o[:6]] + [[DAYS[WIN["nov"] + i], float(gd[i])] for i in o[-6:]]
R["nov_diff_nonzero_days"] = int((np.abs(gd) > 1e-9).sum())

# 하루 늦춤: 어느 세션이 달라지나
dif = [i for i in range(WIN["nov"], N) if rest[i] != late[i]]
R["lag_changed"] = [[DAYS[i], rest[i], late[i], *desc(s[s.day == DAYS[i]])] for i in dif]
hy = {}
for i in dif:
    z = rest.copy(); z[i] = late[i]; hy[DAYS[i]] = cum(sim(z, WIN["nov"])[0], WIN["nov"]) - R["rest10"]["nov"]
R["lag_each_session_effect"] = hy

# 무작위 쉬기의 뜻
rng = np.random.default_rng(7)
seg = [("-" if x == "-" else "S") for x in rest]
def shuffle():
    cut = np.r_[0, np.flatnonzero(np.array(seg[1:]) != np.array(seg[:-1])) + 1, N]
    kinds = {"-": [], "S": []}; order = []
    for i, j in zip(cut, cut[1:]): kinds[seg[i]].append(j - i); order.append(seg[i])
    p = {k: list(rng.permutation(v)) for k, v in kinds.items()}
    return np.roll(np.concatenate([[k] * p[k].pop() for k in order]), rng.integers(N))
rn = np.array([cum(sim(shuffle())[0]) for _ in range(400)])
R["random_rest_jul"] = dict(n=400, mean=float(rn.mean()), median=float(np.median(rn)), p95=float(np.quantile(rn, .95)), max=float(rn.max()),
                            p_rest=float((rn >= R["rest10"]["jul"]).mean()), share_beating_now=float((rn >= R["base"]["jul"]).mean()))
# 지금과의 차이: 5일 묶음 재표본
def boot(x, L=5, B=5000):
    n = len(x); st = rng.integers(0, n, (B, int(np.ceil(n / L))))
    m = x[(st[:, :, None] + np.arange(L)) % n].reshape(B, -1)[:, :n].sum(1)
    return [float(x.sum()), *map(float, np.quantile(m, [.05, .95])), float((m <= 0).mean())]
R["boot_rest_minus_now_log"] = dict(jul=boot(np.log1p(con_r) - np.log1p(con_b)), nov=boot(gd))

# C6: 같은 신호로 뒤집기 대 쉬기
px = W.closes(); bk = S.Book(W.load()); side, grp, _ = S.rules(bk, px)
R["rest10_same_as_draft"] = bool(np.array_equal(np.where(side["쉬기 건당 10건"] == -1, "-", "S"), rest))
R["draft_pathcheck"] = float(max(abs(bk.path(np.zeros(N), a)[0][a:] - base[k][a:]).max() for k, a in WIN.items()))
m = {}
for n, z in side.items():
    z = np.asarray(z)
    f = np.where(np.isin(z, (-1, 1)), 1, 0); h = np.where(f == 1, -1, 0)
    m[n] = [cum(bk.path(y, a)[0], a) for y in (f, h) for a in (0, WIN["nov"], WIN["dec"])]
c6 = pd.DataFrame(m, index=["flip_jul", "flip_nov", "flip_dec", "rest_jul", "rest_nov", "rest_dec"]).T
R["c6_matched"] = c6.round(4).to_dict("index")
R["c6_rest_better"] = {k: int((c6["rest_" + k] > c6["flip_" + k] + 1e-12).sum()) for k in ("jul", "nov", "dec")}
R["c6_n"] = len(c6)
# C7
g = pd.read_csv(OUT / "results/extra_rest.csv")
b = R["base"]; cols = {"7월 이후": "jul", "10월 이후": "oct", "11월 이후": "nov", "12월": "dec"}
R["c7_all"] = {v: int((g[k] > b[v]).sum()) for k, v in cols.items()}
R["c7_lag"] = {int(l): {v: int((h[k] > b[v]).sum()) for k, v in cols.items()} | {"n": len(h)} for l, h in g.groupby("lag")}
u = g.round(9).drop_duplicates(["lag", "rest", "7월 이후", "10월 이후", "11월 이후", "12월", "dd11"])
R["c7_unique"] = dict(n=len(u), **{v: int((u[k] > b[v]).sum()) for k, v in cols.items()})
R["sec"] = time.time() - T0
(OUT / "results/verify").mkdir(exist_ok=True)
if __name__ == "__main__": (OUT / "results/verify/refute.json").write_bytes((json.dumps(R, ensure_ascii=False, indent=1) + "\n").encode())
print(json.dumps(R, ensure_ascii=False))
