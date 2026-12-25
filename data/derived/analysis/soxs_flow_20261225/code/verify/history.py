"""맡은 일 history: 승률 급락 묶음 뒤에 흐름이 SOXL로 바뀌었나. engine/winrate/switch를 불러오지 않고 원자료에서 다시 계산한다."""
import json
from pathlib import Path

import exchange_calendars as xc
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2]
A = OUT.parent
ET = "America/New_York"
MIN = 60 * 10**9
RULES = ["r1", "v3", "low", "gap", "day", "astra"]
ns = lambda s: pd.DatetimeIndex(pd.to_datetime(s, utc=True)).as_unit("ns").asi8  # noqa: E731
rng = np.random.default_rng(7)


def tape(sym):
    parts = []
    c = A / "soxs_minute_run_20261211/cache" / f"m1_{sym}.parquet"
    fs = [c] + ([A / "soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet"] if sym == "SOXS" else [])
    for f in fs:
        d = pd.read_parquet(f)
        parts.append(pd.DataFrame(dict(t=ns(d.start), o=d.open, c=d.close)))
    d = pd.read_csv(A / "astra_20261214/sip.csv").query("symbol==@sym")
    parts.append(pd.DataFrame(dict(t=ns(d.start), o=d.open, c=d.close)))
    if sym == "SOXS":
        for k in "before_open open_prices finish_prices carry_prices_12 carry_prices_14 carry_prices_17 carry_prices_20 carry_prices_2330 carry_prices_06".split():
            parts.append(pd.read_csv(A / f"astra_daily_20261214/{k}.csv")[["t", "o", "c"]])
        parts.append(pd.read_csv(A / "astra_vol_20261216/dec15_close.csv")[["t", "o", "c"]])
    else:
        parts.append(pd.read_csv(A / "soxs_slot_20261216/tail.csv").query("symbol==@sym")[["t", "o", "c"]])
    parts.append(pd.read_csv(OUT / "tail.csv").query("symbol==@sym")[["t", "o", "c"]])
    z = pd.concat(parts, ignore_index=True)
    z = z[z.o > 0].drop_duplicates("t").sort_values("t")
    return z.t.to_numpy(np.int64), z.o.to_numpy(float), z.c.to_numpy(float)


T = {s: tape(s) for s in ("SOXX", "SOXL", "SOXS")}
sch = xc.get_calendar("XNYS").schedule.loc["2026-05-01":"2026-12-24"]
ALL = [str(x.date()) for x in sch.index]
CNS = pd.DatetimeIndex(sch.close).as_unit("ns").asi8


def close_px(s, t):
    a, o, c = T[s]
    i = a.searchsorted(t)
    return o[i] if i < len(a) and a[i] == t else c[i - 1]


px = pd.DataFrame({s: [close_px(s, t) for t in CNS] for s in T}, index=ALL)
px["ns"] = CNS
DAYS = [d for d in ALL if d >= "2026-07-01"]
N = len(DAYS)
START = np.array([(pd.Timestamp(d, tz=ET) - pd.Timedelta(hours=4)).value for d in DAYS])
NEW = pd.Timestamp("2026-12-24 17:00", tz=ET).value
END = np.r_[START[1:], NEW]

tr = pd.read_csv(OUT / "results/trades.csv", float_precision="round_trip").query("case=='lag1'")
tr = tr.sort_values(["exit", "entry", "rule"], kind="stable").reset_index(drop=True)
tr["k"] = np.minimum(START.searchsorted(tr.entry, "right") - 1, N - 1)
# 주말·휴일 저녁 시작: START[k]는 직전 저녁이라 금 20시 이후 진입은 다음 거래일이어야 한다
e = pd.DatetimeIndex(tr.entry, tz="UTC").tz_convert(ET) + pd.Timedelta(hours=4)
tr["k"] = [min(np.searchsorted(DAYS, x), N - 1) for x in e.strftime("%Y-%m-%d")]
tr["ok"] = tr.ret > 0
S, L = tr[tr.world == "S"], tr[tr.world == "L"]
CD = px.ns.loc[DAYS].to_numpy()


def roll(q, n, col="ok"):
    ex, v = q.exit.to_numpy(), np.r_[0, q[col].astype(float).cumsum()]
    k = ex.searchsorted(CD, "right")
    return np.array([(v[i] - v[i - n]) / n if i >= n else np.nan for i in k])


def mark(s, t):
    a, _, c = T[s]
    return c[(a + MIN).searchsorted(t, "right") - 1]


def pieces(x):
    s = "SOXS" if x.world == "S" else "SOXL"
    k = int(END.searchsorted(x.entry, "right"))
    last, out = x.paid, []
    while k < N and END[k] < x.exit:
        p = mark(s, END[k]); out.append((k, p / last)); last = p; k += 1
    out.append((min(k, N - 1), x.sold / last))
    return out


PIECE = [pieces(x) for x in tr.itertuples()]
order = tr.sort_values(["plan", "world"], kind="stable").index


def book(side, lo=0):
    """side[k]: 0 SOXS판, 1 SOXL판, -1 쉼. 지표마다 1/6, 매일 맞춤. 새 진입에만 적용."""
    val, free = np.ones((6, N)), dict.fromkeys(RULES, 0)
    for i in order:
        x = tr.loc[i, ["world", "rule", "k", "plan", "exit"]]
        if x.k < lo or side[x.k] != (x.world == "L") or x.plan < free[x["rule"]]:
            continue
        free[x["rule"]] = x.exit
        for k, r in PIECE[i]:
            val[RULES.index(x["rule"]), k] *= r
    return val.mean(0) - 1


PS, PL = book(np.zeros(N)), book(np.ones(N))
cum = lambda r, a, b: float(np.prod(1 + r[a:b]) - 1)  # noqa: E731
C = px.loc[DAYS]
i0 = ALL.index(DAYS[0])
XX = px.SOXX.to_numpy()


def fwd(k, h):
    """k일 종가 뒤 h거래일. 판 성적은 다음 세션부터."""
    if k + h >= N:
        return None
    o = {s: C[s].iloc[k + h] / C[s].iloc[k] - 1 for s in T}
    o["S판"], o["L판"] = cum(PS, k + 1, k + 1 + h), cum(PL, k + 1, k + 1 + h)
    for w, q in (("S", S), ("L", L)):
        y = q[(q.k > k) & (q.k <= k + h)]
        o[w + "승률"], o[w + "건수"] = y.ok.mean(), len(y)
    return {a: round(float(b), 4) for a, b in o.items()}


def clusters(w, thr, gap=5):
    """기준 이하인 날들을 묶는다. 사이가 gap거래일을 넘으면 새 묶음."""
    hit = np.flatnonzero(w <= thr + 1e-9)
    out = []
    for k in hit:
        if out and k - out[-1][1] <= gap:
            out[-1][1] = k
        else:
            out.append([k, k])
    return out


R = {}
# 1. rolling.csv 재계산
old = pd.read_csv(OUT / "results/rolling.csv", index_col=0)
w20 = roll(S, 20)
R["rolling_check"] = dict(days=N, win20_max_diff=float(np.nanmax(np.abs(old.win20.to_numpy() - w20))),
                          win20_n_diff=int((np.nan_to_num(np.abs(old.win20.to_numpy() - w20)) > 1e-6).sum()),
                          ret20=float(np.nanmax(np.abs(old.ret20.to_numpy() - roll(S, 20, "ret")))),
                          px={s: float(np.max(np.abs(old[s] / C[s].to_numpy() - 1))) for s in T})
dif = {}
for h in (5, 10):
    for s in T:
        f = px[s].shift(-h).loc[DAYS] / C[s] - 1
        dif[f"{s}_f{h}"] = float(np.nanmax(np.abs(f.to_numpy() - old[f"{s}_f{h}"])))
    for w, q in (("S", S), ("L", L)):
        f = np.array([q[(q.k > k) & (q.k <= k + h)].ret.mean() if k + h < N else np.nan for k in range(N)])
        dif[f"{w}_ret_f{h}"] = float(np.nanmax(np.abs(f - old[f"{w}_ret_f{h}"])))
        g = np.array([q[(q.k > k) & (q.k <= k + h)].ok.mean() if k + h < N else np.nan for k in range(N)])
        dif[f"{w}_win_f{h}"] = float(np.nanmax(np.abs(g - old[f"{w}_win_f{h}"])))
R["rolling_fwd_diff"] = dif
sp = lambda a, b: slice(DAYS.index(a), DAYS.index(b) + 1)  # noqa: E731
R["composite"] = {n: [round(float(np.prod(1 + p[sp(a, "2026-12-24")]) - 1), 4) for p in (PS, PL)]
                  for n, a in (("7월", "2026-07-01"), ("11월", "2026-11-02"), ("12월", "2026-12-01"), ("12/16", "2026-12-16"))}


# 2. 묶음 표
def r5(k, h=5):
    return XX[i0 + k] / XX[i0 + k - h] - 1


def back(k, wn):
    """SOXS가 다시 유리해진 날(거래일 수): 여러 정의. 없으면 None."""
    end = min(k + 40, N)
    adv = np.cumsum(np.log1p(PS[k + 1:end]) - np.log1p(PL[k + 1:end]))
    sma = {n: px.SOXX.rolling(n).mean().loc[DAYS].to_numpy() for n in (10, 20)}
    c = C.SOXX.to_numpy()
    o = {}
    seg = c[k:end]
    j = int(np.argmax(seg[:26])); o["SOXX 정점(사후, 25일 안)"] = [j, DAYS[k + j], round(seg[j] / c[k] - 1, 4)]
    if len(adv):
        j = int(np.argmin(np.r_[0, adv][:26])); o["판 차이 바닥(사후, 25일 안)"] = [j, DAYS[k + j], round(float(np.r_[0, adv][j]), 4)]
    for n in (10, 20):
        above = False; o[f"SMA{n} 위였다가 아래로"] = None
        for q in range(k, end):
            above |= c[q] >= sma[n][q]
            if above and c[q] < sma[n][q]:
                o[f"SMA{n} 위였다가 아래로"] = [q - k, DAYS[q], round(c[q] / c[k] - 1, 4)]; break
    for lev in (.5, .6):
        q = next((q for q in range(k + 1, end) if wn[q] >= lev - 1e-9), None)
        o[f"승률 {int(lev*100)}% 회복"] = None if q is None else [q - k, DAYS[q], round(c[q] / c[k] - 1, 4)]
    q = next((q for q in range(k + 1, end) if c[q] < c[k]), None)
    o["SOXX가 신호일 종가 아래"] = None if q is None else [q - k, DAYS[q]]
    return o


main = []
for a, b in clusters(w20, .40):
    main.append(dict(first=DAYS[a], last=DAYS[b], days_low=int((w20[a:b + 1] <= .4 + 1e-9).sum()), low=float(np.nanmin(w20[a:b + 1])),
                     soxx5_before=round(r5(a), 4), soxx1=round(r5(a, 1), 4), age_at_1224=N - 1 - a,
                     fwd={h: fwd(a, h) for h in (5, 10, 15)}, to_1224=fwd(a, N - 1 - a), back=back(a, w20)))
R["main_clusters"] = main
R["same_age_9"] = {m["first"]: fwd(DAYS.index(m["first"]), 9) for m in main}

# 3. 기준·건수 바꾸기
grid = []
for n in (10, 20, 30):
    wn = roll(S, n)
    for thr in (.35, .4, .45, .5):
        cl = clusters(wn, thr)
        g = dict(n=n, thr=thr, clusters=len(cl), firsts=[DAYS[a] for a, _ in cl], low_days=int((wn <= thr + 1e-9).sum()))
        for h in (5, 10, 15):
            f = [x for a, _ in cl if (x := fwd(a, h))]
            if f:
                g[f"h{h}"] = dict(m=len(f), up=sum(x["SOXX"] > 0 for x in f), SOXX=round(np.mean([x["SOXX"] for x in f]), 4),
                                  SOXL=round(np.mean([x["SOXL"] for x in f]), 4), SOXS=round(np.mean([x["SOXS"] for x in f]), 4),
                                  S=round(np.mean([x["S판"] for x in f]), 4), L=round(np.mean([x["L판"] for x in f]), 4),
                                  Lwins=sum(x["L판"] > x["S판"] for x in f))
        # 그날그날 규칙: 이하면 다음 세션부터 SOXL판 / 쉼
        for nm, alt in (("뒤집기", 1), ("쉬기", -1)):
            sd = np.zeros(N); sd[1:] = np.where(np.nan_to_num(wn[:-1], nan=1) <= thr + 1e-9, alt, 0)
            p = book(sd)
            g[nm] = [round(float(np.prod(1 + p[DAYS.index(a):]) - 1), 4) for a in ("2026-07-01", "2026-11-02", "2026-12-01")]
        grid.append(g)
R["grid"] = grid
base_f = {}
for h in (5, 10, 15):
    f = pd.DataFrame([fwd(k, h) for k in range(N - h)])
    base_f[h] = {k: round(float(f[k].mean()), 4) for k in ("SOXX", "SOXL", "SOXS", "S판", "L판")} | dict(
        SOXX_up=round(float((f.SOXX > 0).mean()), 3), L이김=round(float((f["L판"] > f["S판"]).mean()), 3))
R["any_day"] = base_f

# 4. 우연: 같은 개수의 첫날을 무작위로(서로 15거래일 이상 떨어지게) 골랐을 때
K = [DAYS.index(m["first"]) for m in main]
sims = {}
for h in (5, 10):
    ks = [k for k in K if k + h < N]
    ff = pd.DataFrame([fwd(k, h) for k in range(N - h)])
    for nm, v in (("SOXX", ff.SOXX.to_numpy()), ("L-S", (ff["L판"] - ff["S판"]).to_numpy())):
        real, z = v[ks].mean(), []
        while len(z) < 5000:
            q = np.sort(rng.integers(4, N - h, len(ks)))
            if len(q) < 2 or np.diff(q).min() >= 15:
                z.append(v[q].mean())
        sims[f"{nm} {h}일"] = dict(m=len(ks), real=round(float(real), 4), any=round(float(np.mean(z)), 4), p=round(float((np.array(z) >= real).mean()), 4))
R["chance"] = sims

# 5. 승률이 가격보다 더 알려 준 것
info = {}
up5 = np.array([r5(k) for k in range(N)])
up10 = np.array([r5(k, 10) for k in range(N)])
for n in (10, 20, 30):
    wn = roll(S, n)
    for h in (5, 10):
        ff = pd.DataFrame([fwd(k, h) for k in range(N - h)])
        ok = np.isfinite(wn[:N - h])
        for nm, y in (("SOXX", ff.SOXX.to_numpy()), ("L-S", (ff["L판"] - ff["S판"]).to_numpy())):
            y, w, u, u2 = y[ok], wn[:N - h][ok], up5[:N - h][ok], up10[:N - h][ok]
            cor = lambda a, b: np.corrcoef(a, b)[0, 1]  # noqa: E731
            X = np.c_[np.ones(len(u)), u, u2]
            res = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]  # noqa: E731
            real, part = cor(w, y), cor(res(w), res(y))
            m = len(y)
            sh = range(h + n // 4, m - h - n // 4)
            c0 = np.array([cor(np.roll(w, s), y) for s in sh]); c1 = np.array([cor(res(np.roll(w, s)), res(y)) for s in sh])
            info[f"{n}건→{nm} {h}일"] = dict(corr=round(real, 3), p_shift=round(float((c0 <= real).mean()), 3), partial=round(part, 3),
                                          p_partial=round(float((c1 <= part).mean()), 3), corr_soxx5=round(cor(u, y), 3), win_vs_soxx5=round(cor(w, u), 3))
R["info"] = info
# 나눠 보기: SOXX 5일 상승 여부 x 승률 45% 이하
cell = {}
for h in (5, 10):
    ff = pd.DataFrame([fwd(k, h) for k in range(N - h)])
    lo, u = w20[:N - h] <= .45 + 1e-9, up5[:N - h] > .0
    val = np.isfinite(w20[:N - h])
    for a, x in (("승률<=45", lo), ("승률>45", ~lo)):
        for b, y in (("5일 오름", u), ("5일 내림", ~u)):
            q = ff[x & y & val]
            blocks = len(clusters(np.where(x & y & val, 0., 1.), .5, 5))
            cell[f"{h}일 {a} {b}"] = dict(days=len(q), blocks=blocks, SOXX=round(q.SOXX.mean(), 4), up=round((q.SOXX > 0).mean(), 3),
                                        S=round(q["S판"].mean(), 4), L=round(q["L판"].mean(), 4))
R["cells"] = cell
# 가격만의 신호: SOXX 5일 상승이 묶음 첫날들과 비슷한 크기(>=3,5,8%)인 첫날, 승률이 높을 때와 낮을 때
pe = []
for t in (.03, .05, .08):
    cl = clusters(np.where(up5 >= t, 0., 1.), .5)
    pe.append(dict(up=t, events=[dict(day=DAYS[a], win20=None if np.isnan(w20[a]) else round(w20[a], 2), r5=round(up5[a], 3),
                                      **{f"{q}{h}": (fwd(a, h) or {}).get(q) for h in (5, 10) for q in ("SOXX", "S판", "L판")}) for a, _ in cl]))
R["price_events"] = pe
# 승률이 SOXX 과거 움직임으로 설명되는 몫, 신호일까지 이미 오른 폭
R["win20_R2_past"] = {n: None for n in ()}
ok = np.isfinite(w20)
X = np.c_[np.ones(N), up5, up10, [r5(k, 20) for k in range(N)]][ok]
y = w20[ok]
R["win20_R2_past"] = round(float(1 - ((y - X @ np.linalg.lstsq(X, y, rcond=None)[0])**2).sum() / ((y - y.mean())**2).sum()), 3)
rise = []
for m in main:
    k = DAYS.index(m["first"]); seg = XX[i0 + k - 10:i0 + k + 1]
    j = int(np.argmin(seg)); rise.append(dict(first=m["first"], low_day=ALL[i0 + k - 10 + j], from_low=round(seg[-1] / seg[j] - 1, 4)))
R["already_up"] = rise
# 6. 거꾸로: 7월 이후 큰 SOXX 상승(5거래일 창 겹침 없는 +8% 이상)마다 승률 신호가 있었나
best, used = [], np.zeros(N, bool)
f10 = np.array([XX[i0 + k + 10] / XX[i0 + k] - 1 if k + 10 < N else np.nan for k in range(N)])
for k in np.argsort(-np.nan_to_num(f10, nan=-9)):
    if not f10[k] >= .06 or used[max(0, k - 10):k + 11].any():
        continue
    used[k] = True
    seg = w20[k:k + 11]
    best.append(dict(start=DAYS[k], soxx10=round(f10[k], 4), win20_start=None if np.isnan(w20[k]) else round(w20[k], 2), win20_min=round(float(np.nanmin(seg)), 2),
                     S=round(cum(PS, k + 1, k + 11), 4), L=round(cum(PL, k + 1, k + 11), 4)))
R["big_up_10d"] = best
json.dump(R, open(OUT / "results/verify/history.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(R, ensure_ascii=False, default=float))
