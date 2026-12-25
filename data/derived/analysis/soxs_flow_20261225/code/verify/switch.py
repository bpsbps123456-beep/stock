"""갈아타기 19개의 독립 재계산. engine·winrate·switch를 불러오지 않는다. 결과: results/verify/switch.json"""
import json
from pathlib import Path

import exchange_calendars as xc
import numpy as np
import pandas as pd
from numba import njit

R = Path(__file__).resolve().parents[2]
A = R.parent
ET, M = "America/New_York", 60 * 10**9
NEW = pd.Timestamp("2026-12-24 17:00", tz=ET).value
RULES = ["r1", "v3", "low", "gap", "day", "astra"]
WIN = {"7월 이후": "2026-07-01", "10월 이후": "2026-10-01", "11월 이후": "2026-11-01", "12월": "2026-12-01"}
out = {}


# 가격 테이프를 원본에서 바로 잇는다
def tape(sym):
    ps = [A / f"soxs_minute_run_20261211/cache/m1_{sym}.parquet"]
    if sym == "SOXS":
        ps.append(A / "soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet")
    x = [pd.read_parquet(p).assign(t=lambda q: q.start.dt.as_unit("ns").astype("int64")).rename(
        columns={"open": "o", "close": "c"})[["t", "o", "c"]] for p in ps]
    s = pd.read_csv(A / "astra_20261214/sip.csv")
    s = s[s.symbol == sym]
    x.append(pd.DataFrame(dict(t=pd.to_datetime(s.start, utc=True).dt.as_unit("ns").astype("int64"), o=s.open, c=s.close)))
    if sym == "SOXS":
        f = "before_open open_prices finish_prices carry_prices_12 carry_prices_14 carry_prices_17 carry_prices_20 carry_prices_2330 carry_prices_06".split()
        x += [pd.read_csv(A / f"astra_daily_20261214/{k}.csv")[["t", "o", "c"]] for k in f]
        x.append(pd.read_csv(A / "astra_vol_20261216/dec15_close.csv")[["t", "o", "c"]])
    else:
        z = pd.read_csv(A / "soxs_slot_20261216/tail.csv")
        x.append(z[z.symbol == sym][["t", "o", "c"]])
    z = pd.read_csv(R / "tail.csv")
    x.append(z[z.symbol == sym][["t", "o", "c"]])
    z = pd.concat(x).drop_duplicates("t", keep="first").sort_values("t")
    return z.t.to_numpy(np.int64), z.o.to_numpy(float), z.c.to_numpy(float)


T = {s: tape(s) for s in ("SOXS", "SOXL", "SOXX")}


def mark(sym, t):
    a, _, c = T[sym]
    return c[np.searchsorted(a + M, t, "right") - 1]


def auction(sym, t):
    a, o, c = T[sym]
    i = np.searchsorted(a, t)
    return o[i] if i < len(a) and a[i] == t else c[i - 1]


cal = xc.get_calendar("XNYS").schedule.loc["2025-01-02":"2026-12-24", ["open", "close"]]
cal_close = {str(k.date()): v.value for k, v in cal.close.items()}
DAYS = [k for k in cal_close if k >= "2026-07-01"]
N = len(DAYS)
# 벽시계로 정한 세션 시작: 거래일 바로 앞 달력 날짜의 20:00 ET
BEG = np.array([pd.Timestamp(f"{(pd.Timestamp(d) - pd.Timedelta(days=1)).date()} 20:00", tz=ET).value for d in DAYS])
END = np.r_[BEG[1:], NEW]
px = pd.read_csv(R / "results/closes.csv", index_col=0)
out["closes_max_diff"] = {s: float(max(abs(auction(s, cal_close[d]) / px[s][d] - 1) for d in px.index)) for s in T}
out["close_ns_ok"] = bool(all(cal_close[d] == v for d, v in px.close_ns.items()))
PREV = [px.index[px.index.get_loc(d) - 1] for d in DAYS]
ASOF = px.close_ns.loc[PREV].to_numpy()
out["판정이 세션 시작보다 늦은 세션"] = int((ASOF >= BEG).sum())
out["판정~세션 시작 최소 시간"] = float((BEG - ASOF).min() / 3.6e12)

d = pd.read_csv(R / "results/trades.csv")
d = d[d.case == "lag1"].copy()
d["s"] = np.searchsorted(BEG, d.entry, "right") - 1          # 이미 시작한 마지막 세션
# 보조 표시: 진입 시각의 뉴욕 달력으로 (20시 이후면 다음 날), 거래일이 아니면 다음 거래일
et = pd.DatetimeIndex(d.entry, tz="UTC").tz_convert(ET)
lab = [(x.normalize().tz_localize(None) + pd.Timedelta(days=int(x.hour >= 20))).strftime("%Y-%m-%d") for x in et]
d["s2"] = np.searchsorted(DAYS, lab)
out["세션 표시 두 방법 불일치"] = int((d.s != d.s2).sum())
out["불일치 예"] = d[d.s != d.s2][["world", "rule", "entry_kst", "s", "s2"]].to_dict("records")[:20]
wk = et.dayofweek * 1440 + et.hour * 60 + et.minute
weekend = (wk >= 4 * 1440 + 1200) & (wk < 6 * 1440 + 1200)
out["금 20시~일 20시 진입"] = int(weekend.sum())
hol = np.array([x not in cal_close for x in lab])
out["휴장일 세션 진입"] = d[hol][["world", "rule", "entry_kst"]].to_dict("records")
out["11/1~2 진입"] = d[(et >= "2026-10-30 16:00-04:00") & (et < "2026-11-03 00:00-05:00")][["world", "rule", "entry_kst", "exit_kst", "s"]].assign(
    s=lambda q: [DAYS[i] for i in q.s]).to_dict("records")
d["x"] = np.where(d.exit > 0, d.exit, 2**62)
d = d.sort_values(["plan", "world"], kind="stable").reset_index(drop=True)
out["plan과 entry의 세션이 다른 거래"] = int((np.searchsorted(BEG, d.plan, "right") - 1 != d.s).sum())
out["원장 안 겹침(plan<앞 exit)"] = int(sum((g.plan.to_numpy()[1:] < g.x.to_numpy()[:-1]).sum() for _, g in d.groupby(["world", "rule"])))
sym = d.world.map({"S": "SOXS", "L": "SOXL"})
out["ret 재계산 최대 차이"] = float((d.sold / d.paid - 1 - d.ret).abs().max())
out["미청산 sold=17시 가격"] = float(max([abs(mark(sym[i], NEW) / d.sold[i] - 1) for i in d.index[d.exit == 0]] or [0]))


def split(q, now=NEW):
    """거래×세션 수익 행렬. now 뒤는 모른다고 본다."""
    g = np.zeros((len(q), N))
    for n, r in enumerate(q.itertuples()):
        last, k = r.paid, r.s
        stop = min(r.x, now)
        while k < N and END[k] < stop:
            p = mark("SOXS" if r.world == "S" else "SOXL", END[k])
            g[n, k], last, k = p / last - 1, p, k + 1
        p = r.sold if r.x <= now else mark("SOXS" if r.world == "S" else "SOXL", now)
        g[n, min(k, N - 1)] = p / last - 1
    return g


SL, WD = d.rule.map(RULES.index).to_numpy(), (d.world == "L").to_numpy(int)


@njit(cache=False)
def book(sl, wd, ss, plan, ex, g, side, a):
    n, m = g.shape
    r = np.zeros(m)
    free = np.zeros((6, 2), np.int64)
    cnt = win = 0
    tot = 0.0
    took = np.zeros(n, np.bool_)
    for i in range(n):
        if ss[i] < a:
            continue
        z = side[sl[i], ss[i]]
        if not (z == wd[i] or z == 2):
            continue
        q = wd[i] if z == 2 else 0
        if plan[i] < free[sl[i], q]:
            continue
        free[sl[i], q] = ex[i]
        took[i] = True
        w = (0.5 if z == 2 else 1.0) / 6
        v = 1.0
        for k in range(ss[i], m):
            v *= 1 + g[i, k]
        cnt += 1
        win += v > 1
        tot += v - 1
    # 같은 세션에 같은 지표가 두 번 거래하면 그 안에서는 복리
    for s in range(6):
        for q in range(2):
            for k in range(a, m):
                v = 1.0
                for i in range(n):
                    if took[i] and sl[i] == s and ss[i] <= k and g[i, k] != 0 and (wd[i] == q or side[s, ss[i]] != 2) and (q == 0 or side[s, ss[i]] == 2):
                        v *= 1 + g[i, k]
                w = 0.5 if side[s, a] == 2 else 1.0
                r[k] += w * (v - 1) / 6
    return r, cnt, win, tot, took


def go(side, a=0, q=d, g=None):
    side = np.asarray(side, np.int64)
    side = np.tile(side, (6, 1)) if side.ndim == 1 else side
    return book(SL[q.index], WD[q.index], q.s.to_numpy(np.int64), q.plan.to_numpy(np.int64), q.x.to_numpy(np.int64), g, side, a)


G = split(d)
out["조각 곱 = 거래 수익 최대 차이"] = float(np.abs(np.prod(1 + G, 1) - 1 - d.ret).max())
cum = lambda r, a: float(np.prod(1 + r[a:]) - 1)  # noqa: E731


def mdd(r):
    v = np.cumprod(np.r_[1, 1 + r])
    return float(np.min(v / np.maximum.accumulate(v) - 1))


SOXX_T, SOXX_C = np.array([cal_close[k] for k in cal_close]), None
SOXX_C = np.array([auction("SOXX", t) for t in SOXX_T])


def decide(i, q, sL, sS, shift=2, tie="stable", strict=False, cutclose=None):
    """세션 i의 쪽. q는 그때까지 알려진 원장(청산 확정 거래만 쓴다)."""
    t = ASOF[i]
    k = np.searchsorted(SOXX_T, t, "right")
    c = SOXX_C[:k]
    s = {}
    for n in (5, 10, 20):
        s[f"SOXX SMA{n}"] = int(c[-1] >= c[-n:].mean())
    e = c[0]
    for v in c[1:]:
        e += (v - e) * 2 / 21
    s["SOXX EMA20"] = int(c[-1] >= e)
    h = q[(q.x < t) if strict else (q.x <= t)].sort_values(["x", "plan"], kind="stable")
    if tie == "reverse":
        h = q[q.x <= t].iloc[::-1].sort_values("x", kind="stable")
    S, L = h[h.world == "S"], h[h.world == "L"]

    def two(a, b, n):
        return 0 if len(a) < n or len(b) < n else int(b[-n:].mean() > a[-n:].mean())

    for n in (10, 20, 30):
        s[f"승률 {n}건"] = two((S.ret > 0).to_numpy(float), (L.ret > 0).to_numpy(float), n)
        s[f"건당 {n}건"] = two(S.ret.to_numpy(), L.ret.to_numpy(), n)
    for n in (5, 10, 20):
        hi = i - shift + 1                                     # 마지막으로 쓰는 세션은 i-shift
        s[f"기간 {n}일"] = 0 if hi - n < 0 else int(np.log1p(sL[hi - n:hi]).sum() > np.log1p(sS[hi - n:hi]).sum())
    for n in (5, 10):
        s[f"지표별 {n}건"] = [two(S.ret[S.rule == r].to_numpy(), L.ret[L.rule == r].to_numpy(), n) for r in RULES]
    for n in (10, 20):
        s[f"쉬기 건당 {n}건"] = -1 if len(S) >= n and S.ret.to_numpy()[-n:].mean() <= 0 else 0
        s[f"쉬기 SMA{n}"] = -s[f"SOXX SMA{n}"]
    return s


def sides(**k):
    sS, sL = go(np.zeros(N), 0, d, G)[0], go(np.ones(N), 0, d, G)[0]
    z = [decide(i, d, sL, sS, **k) for i in range(N)]
    return {r: np.array([x[r] for x in z]).T for r in z[0]}


side = sides()
base = {"SOXS판만(지금)": np.zeros(N), "SOXL판만": np.ones(N), "반반": np.full(N, 2)}
at = {k: next(i for i, x in enumerate(DAYS) if x >= v) for k, v in WIN.items()}
theirs = pd.read_csv(R / "results/switch.csv", index_col=0)
their_side = pd.read_csv(R / "results/switch_side.csv", index_col=0)
out["쪽이 다른 세션 수"] = {k: int((side[k] != their_side[k].to_numpy()).sum()) for k in their_side}


def lag(z):
    z = np.atleast_2d(z)
    return np.squeeze(np.c_[z[:, :1], z[:, :-1]])


def week(z):
    z, w = np.atleast_2d(z), pd.to_datetime(DAYS).to_period("W-SUN")
    f = [list(w).index(x) for x in w]
    return np.squeeze(z[:, f])


table, worst = {}, 0
diffs = []
for k, z in {**base, **side}.items():
    row = {}
    for w, a in at.items():
        r, n, h, tot, _ = go(z, a, d, G)
        row |= {w: cum(r, a), w + " 건수": n, w + " 승률": h / max(n, 1), w + " 건당": tot / max(n, 1), w + " 낙폭": mdd(r[a:])}
        row["늦춤 " + w] = cum(go(lag(z), a, d, G)[0], a)
        row["주1회 " + w] = cum(go(week(z), a, d, G)[0], a)
    zz = np.atleast_2d(z)
    row["바꾼 횟수"] = float((zz[:, 1:] != zz[:, :-1]).sum() / len(zz))
    row["SOXL 쪽 비율"] = float((zz == 1).mean())
    table[k] = row
    for c, v in row.items():
        e = abs(v - theirs.loc[k, c])
        if e > 2e-5:
            diffs.append([k, c, v, float(theirs.loc[k, c])])
out["비교한 칸"] = sum(len(r) for r in table.values())
out["2e-5 넘게 다른 칸"] = diffs
out["성적"] = table

# 앞날 자료 섞임
used = []
for i in range(N):
    h = d[d.x <= ASOF[i]]
    used.append(int(h.x.max() - ASOF[i]) if len(h) else 0)
out["판정에 쓴 청산 시각 - 판정 시각의 최대(ns)"] = max(used)
out["판정 시각과 똑같은 청산이 있는 세션"] = int(sum((d.x == t).any() for t in ASOF))
out["그런 청산의 규칙"] = d[d.x.isin(ASOF)].groupby(["rule", "why"]).size().rename(lambda x: str(x)).to_dict() if len(d) else {}
out["그런 청산의 규칙"] = {str(k): int(v) for k, v in out["그런 청산의 규칙"].items()}


def variant(**k):
    z = sides(**k)
    return {r: dict(쪽바뀜=int((np.atleast_2d(z[r]) != np.atleast_2d(side[r])).sum()),
                    **{w: round(cum(go(z[r], a, d, G)[0], a), 5) for w, a in at.items()}) for r in z
            if (np.atleast_2d(z[r]) != np.atleast_2d(side[r])).any()}


out["변형: 종가와 같은 시각의 청산 빼기"] = variant(strict=True)
out["변형: 같은 시각 청산의 순서 뒤집기"] = variant(tie="reverse")
out["변형: 기간 규칙 하루만 밀기(앞날 섞임)"] = variant(shift=1)

# 뒤 자료를 자르고 다시 판정
rng = np.random.default_rng(777)
full = {s: T[s] for s in T}
bad = []
pick = sorted(rng.choice(np.arange(1, N), 40, replace=False).tolist())
for i in pick:
    t = ASOF[i]
    for s in T:
        a, o, c = full[s]
        k = a <= t if s == "SOXX" else a + M <= t        # SOXX는 종가 경매 봉의 시가까지만
        T[s] = a[k], o[k], np.where(a[k] + M <= t, c[k], np.nan)
    q = d[d.entry <= t].copy()
    late = q.x > t
    q.loc[late, ["ret", "sold"]] = np.nan
    q.loc[late, "x"] = 2**62
    g = split(q, t)
    got = decide(i, q, go(np.ones(N), 0, q, g)[0], go(np.zeros(N), 0, q, g)[0])
    for r in got:
        w = side[r][..., i]
        if not np.array_equal(np.asarray(got[r]), w):
            bad.append([DAYS[i], r, str(got[r]), str(w)])
T.update(full)
out["자르기 시험"] = dict(시점=len(pick), 규칙=19, 비교=len(pick) * 19, 다름=bad, 날짜=[DAYS[i] for i in pick])

# 갈아탄 뒤 빠진 신호: 그 판의 원장은 자기 자리가 차 있으면 신호를 버린다. 갈아타기 계좌는 그 자리가 비어 있다
gone = {}
for k, z in side.items():
    zz = np.tile(z, (6, 1)) if z.ndim == 1 else z
    took = go(z, 0, d, G)[4]
    ghost = hours = 0
    for i in np.flatnonzero(~took):
        lo, hi = d.entry[i], min(d.x[i], NEW)
        # 안 산 거래가 자기 판의 쪽이 켜진 세션까지 이어진 시간
        span = [j for j in range(d.s[i] + 1, N) if BEG[j] < hi and zz[SL[i], j] == WD[i]]
        ghost += bool(span)
        hours += sum(min(hi, END[j]) - BEG[j] for j in span) / 3.6e12
    gone[k] = [int(ghost), round(hours, 1)]
out["안 산 거래가 켜진 세션을 막은 수·시간"] = gone
for w, a in at.items():
    out.setdefault("창 시작에 이미 들고 있던 거래 수", {})[w] = {x: int(((d.entry < BEG[a]) & (d.x > BEG[a]) & (d.world == x)).sum()) for x in "SL"}

# 합격 기준
ref, a7, a11 = table["SOXS판만(지금)"], at["7월 이후"], at["11월 이후"]
wk_ = np.array(pd.to_datetime(DAYS).to_period("W-SUN").astype(str))
b11 = go(base["SOXS판만(지금)"], a11, d, G)[0]
fam = theirs.group.to_dict()
gate = {}
gmat = G


@njit(cache=False)
def fast(sl, wd, ss, plan, ex, head, day, val, side, m):
    v = np.ones((6, m))
    free = np.zeros(6, np.int64)
    for i in range(len(sl)):
        if side[sl[i], ss[i]] != wd[i] or plan[i] < free[sl[i]]:
            continue
        free[sl[i]] = ex[i]
        for j in range(head[i], head[i + 1]):
            v[sl[i], day[j]] *= 1 + val[j]
    p = 1.0
    for k in range(m):
        p *= 1 + (v[:, k].sum() / 6 - 1)
    return p - 1


ii, kk = np.nonzero(G)
head = np.searchsorted(ii, np.arange(len(d) + 1))
args = (SL, WD, d.s.to_numpy(np.int64), d.plan.to_numpy(np.int64), d.x.to_numpy(np.int64), head, kk, G[ii, kk])
for k, z in side.items():
    zz = np.tile(z, (6, 1)).astype(np.int64) if z.ndim == 1 else z.astype(np.int64)
    assert abs(fast(*args, zz, N) - table[k]["7월 이후"]) < 1e-10
    one = z.ndim == 1
    sims = []
    for _ in range(2000):
        y = np.empty_like(zz)
        for s in range(1 if one else 6):
            b = np.flatnonzero(np.r_[True, zz[s, 1:] != zz[s, :-1]])
            ln, kd = np.diff(np.r_[b, N]), zz[s, b]
            ln = ln.copy()
            for u in np.unique(kd):
                ln[kd == u] = rng.permutation(ln[kd == u])
            y[s] = np.roll(np.repeat(kd, ln), rng.integers(N))
        if one:
            y[:] = y[0]
        sims.append(fast(*args, y, N))
    r = go(z, a11, d, G)[0]
    left = min(np.prod(1 + r[a11:][wk_[a11:] != w]) - np.prod(1 + b11[a11:][wk_[a11:] != w]) for w in set(wk_[a11:]))
    mate = [table[x]["11월 이후"] > ref["11월 이후"] for x in side if fam[x] == fam[k] and x != k]
    t = table[k]
    p = float(np.mean(np.array(sims) >= t["7월 이후"] - 1e-12))
    ok = [t["7월 이후"] > ref["7월 이후"], t["11월 이후"] > ref["11월 이후"], t["12월"] > ref["12월"], p <= .1, left > 0,
          t["늦춤 11월 이후"] > ref["11월 이후"], np.mean(mate) > .5]
    gate[k] = dict(p=p, 그쪽p=float(theirs.loc[k, "무작위 p"]), 한주=float(left), 그쪽한주=float(theirs.loc[k, "한 주 뺀 최소 차이"]),
                   통과=[int(x) for x in ok], 같음=[bool(x) == (str(theirs.loc[k, c]) == "True") for x, c in zip(ok, "①②③④⑤⑥⑦")])
out["합격 기준"] = gate
out["모두 통과"] = [k for k, v in gate.items() if all(v["통과"])]
out["②③④ 통과"] = [k for k, v in gate.items() if all(v["통과"][1:4])]

# 이동 선발. 마지막 학습 세션(20:00 평가)을 뺀 판도 본다
mo = np.array([x[:7] for x in DAYS])
ms = sorted(set(mo))
walk = {}
for how, pool in (("19개", list(side)), ("19개+지금", list(side) + ["SOXS판만(지금)"])):
    for cut in (0, 1):
        z, got = np.zeros((6, N), int), []
        for i in range(3, 6):
            tr = np.flatnonzero(np.isin(mo, ms[i - 2:i]))
            tr = tr[:len(tr) - cut]
            best = max(pool, key=lambda x: np.prod(1 + go({**base, **side}[x], 0, d, G)[0][tr]))
            z[:, mo == ms[i]] = np.atleast_2d({**base, **side}[best])[:, mo == ms[i]]
            got.append(best)
        walk[f"{how}, 마지막 세션 {'뺌' if cut else '포함'}"] = dict(고름=got, **{w: cum(go(z, at[w], d, G)[0], at[w]) for w in list(at)[1:]})
out["이동 선발"] = walk

# 12월 창 정의 차이: 새 진입만 / 앞에서 들고 온 것 포함
out["12월 이어 든 거래 포함"] = {k: cum(go(z, 0, d, G)[0], at["12월"]) for k, z in {**base, "쉬기 건당 10건": side["쉬기 건당 10건"]}.items()}
out["12월 반달"] = {}
for k in ("SOXS판만(지금)", "SOXL판만", "반반", "쉬기 건당 10건", "승률 20건", "승률 30건", "기간 5일"):
    z = {**base, **side}[k]
    r = go(z, at["12월"], d, G)[0]
    m = DAYS.index("2026-12-16")
    out["12월 반달"][k] = dict(전반=float(np.prod(1 + r[at["12월"]:m]) - 1), 후반=float(np.prod(1 + r[m:]) - 1))
(R / "results/verify/switch.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k != "성적"}, ensure_ascii=False, indent=0, default=str))
for k, v in table.items():
    print(k, *(round(v[c], 4) for c in ("7월 이후", "10월 이후", "11월 이후", "12월", "7월 이후 낙폭", "11월 이후 낙폭", "12월 낙폭", "12월 건수", "12월 승률")))
