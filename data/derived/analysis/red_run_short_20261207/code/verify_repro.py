"""반박 검증(독립 재현·미래정보, 2026-12-07). engine/scan/combine/gates/atoms 를 import 하지 않고 원자료만으로
U0·U1·U2·U3·U4·P1 거래 목록을 다시 만든다. gates.evaluate 결과와의 거래 단위 비교는 verify_repro_compare.py 가 한다.

사용: py verify_repro.py  → ../results/verify_repro_trades.csv, ../results/verify_repro.json(요약)
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE, RES = ROOT / "cache", ROOT / "results"
ET = "America/New_York"
MIN = 60 * 10**9
HOUR = 60 * MIN
DAY = 24 * HOUR
CUT = pd.Timestamp("2026-12-04 20:00", tz=ET).value
EV_START = "2025-09-02"
WIN = {"aux2025": ("2025-09-02", "2025-12-31"), "y2026": ("2026-01-02", "2026-12-04"),
       "h1": ("2026-01-02", "2026-06-30"), "h2": ("2026-07-01", "2026-12-04"), "q4": ("2026-09-01", "2026-12-04")}
PAIRS = {"SOXL>SOXS": ("SOXL", "SOXS"), "QQQ>SQQQ": ("QQQ", "SQQQ")}
PH = ("overnight", "pre", "regular", "after")

CANDS = {
    "P1": dict(pair="QQQ>SQQQ", size=20, red="co", entry="break", exec="kst", k=2,
               filt=["mkt.vix_lt18", "htf.w_below_ema10"], exit="SL8TP8|C2"),
    "U1": dict(pair="SOXL>SOXS", size=40, red="co", entry="close", exec="free", k=4, filt=["ma.slope_flip_ema60_j6"], exit="C0"),
    "U2": dict(pair="SOXL>SOXS", size=40, red="co", entry="break", exec="free", k=4, filt=["ma.dead_20_60_j20"], exit="C0"),
    "U3": dict(pair="SOXL>SOXS", size=40, red="co", entry="break", exec="free", k=4, filt=["htf.d_last_green"], exit="K_NEXT"),
    "U4": dict(pair="SOXL>SOXS", size=40, red="co", entry="close", exec="free", k=4, filt=["ma.body_thru_ema60"], exit="C0"),
    "U0": dict(pair="SOXL>SOXS", size=40, red="co", entry="close", exec="free", k=3, filt=[], exit="C0"),
}

# ---------------------------------------------------------------- 달력(독립)
_cal = xcals.get_calendar("XNYS", start="2025-01-01", end="2027-03-31").schedule.loc["2025-01-01":"2027-03-30"]
SDAYS = _cal.index.values.astype("datetime64[D]")
OPEN = pd.DatetimeIndex(_cal["open"]).as_unit("ns").asi8
CLOSE = pd.DatetimeIndex(_cal["close"]).as_unit("ns").asi8
DAYIDX = {d: i for i, d in enumerate(SDAYS)}


def sidx(day):
    return DAYIDX[np.datetime64(day, "D")]


COSTS = json.loads((RES / "costs.json").read_text(encoding="utf-8"))

# ---------------------------------------------------------------- 원자료 5분봉
_RAW = pd.concat([pd.read_parquet(CACHE / "sip_5Min.parquet"), pd.read_parquet(CACHE / "boats_5Min.parquet")],
                 ignore_index=True)


def five(sym):
    d = _RAW[_RAW.symbol == sym].sort_values("start", kind="stable")
    t = pd.DatetimeIndex(d["start"]).as_unit("ns").asi8
    d = d[t < CUT]
    t = t[t < CUT]
    loc = pd.DatetimeIndex(t, tz="UTC").tz_convert(ET)
    wall = (loc.hour.to_numpy() * 60 + loc.minute.to_numpy()).astype(np.int64)
    key = (loc + pd.Timedelta(hours=4)).tz_localize(None).normalize().values.astype("datetime64[D]")
    sd = np.array([DAYIDX.get(k, -1) for k in key])
    own = sd >= 0                                    # 그 날짜가 거래일이 아니면 버림
    d, t, wall, sd = d[own], t[own], wall[own], sd[own]
    o, h, l, c = (d[x].to_numpy(float).copy() for x in ("open", "high", "low", "close"))
    f = np.flatnonzero(wall == 240)
    f = f[f > 0]
    o[f] = c[f - 1]
    h[f] = np.maximum(o[f], c[f])
    l[f] = np.minimum(o[f], c[f])
    ph = np.zeros(len(t), int)
    reg = (t >= OPEN[sd]) & (t < CLOSE[sd])
    ph[(wall >= 240) & (wall < 1200) & (t < OPEN[sd])] = 1
    ph[reg] = 2
    ph[(t >= CLOSE[sd]) & (wall >= 240) & (wall < 1200)] = 3
    mon = SDAYS[sd].astype("datetime64[M]").astype(str)
    hs = np.empty(len(t))
    if sym in COSTS["half_spread"]:
        for i in range(len(t)):
            p = PH[ph[i]]
            hs[i] = COSTS["monthly"].get(sym, {}).get(p, {}).get(mon[i], COSTS["half_spread"][sym][p])
    return dict(t=t, o=o, h=h, l=l, c=c, wall=wall, sd=sd, ph=ph, hs=hs)


# ---------------------------------------------------------------- 24h 시간봉
def bars24(b, size):
    m = (b["wall"] - 1200) % 1440
    binno = m // size
    gk = list(zip(b["sd"], binno))
    starts = [0] + [i for i in range(1, len(gk)) if gk[i] != gk[i - 1]]
    starts = np.array(starts)
    ends_ = np.r_[starts[1:], len(gk)]
    sess_end = np.array([pd.Timestamp(f"{SDAYS[s]} 20:00", tz=ET).value for s in range(len(SDAYS))])
    rows = []
    for a, z in zip(starts, ends_):
        st = int(b["t"][a]) - int(m[a] - binno[a] * size) * MIN
        rows.append((st, min(st + size * MIN, sess_end[b["sd"][a]]), b["o"][a], b["h"][a:z].max(), b["l"][a:z].min(),
                     b["c"][z - 1], b["sd"][a]))
    df = pd.DataFrame(rows, columns=["start", "end", "open", "high", "low", "close", "sd"])
    sub = np.repeat(np.arange(len(starts)), ends_ - starts)
    return df, sub


def ema(x, n):
    """TradingView ta.ema 재귀: e0 = x0, e_t = a x_t + (1−a) e_{t−1}, a = 2/(n+1)."""
    a = 2.0 / (n + 1)
    out = np.empty(len(x))
    e = x[0]
    for i, v in enumerate(x):
        e = v if i == 0 else a * v + (1 - a) * e
        out[i] = e
    return out


def runs(red):
    out, r = np.zeros(len(red), int), 0
    for i, x in enumerate(red):
        r = r + 1 if x else 0
        out[i] = r
    return out


def events(b5, size, entry, k):
    B, sub = bars24(b5, size)
    run = runs((B["close"] < B["open"]).to_numpy())
    ev = []
    if entry == "close":
        for i in np.flatnonzero(run == k):
            ev.append((int(B["end"][i]), i, i, float(B["close"][i]), int(B["sd"][i])))
    else:
        low = B["low"].to_numpy()
        done = set()
        for r in range(len(sub)):
            i = sub[r]
            if i == 0 or i in done or run[i - 1] != k - 1:
                continue
            if b5["c"][r] < low[i - 1]:
                done.add(i)
                ev.append((int(b5["t"][r] + 5 * MIN), i, i - 1, float(b5["c"][r]), int(B["sd"][i])))
    ev = pd.DataFrame(ev, columns=["t_sig", "i_bar", "i_feat", "px", "sd"])
    ev = ev[(ev.sd >= sidx(EV_START)) & (ev.t_sig < CUT)].reset_index(drop=True)
    return B, ev


# ---------------------------------------------------------------- 필터
def daily_bars(b5):
    r = np.flatnonzero(b5["ph"] == 2)
    sd = b5["sd"][r]
    st = np.flatnonzero(np.r_[True, sd[1:] != sd[:-1]])
    en = np.r_[st[1:], len(r)]
    D = pd.DataFrame({"sd": sd[st], "open": b5["o"][r][st], "close": b5["c"][r][en - 1]})
    D["known"] = CLOSE[D["sd"].to_numpy()]
    return D


def weekly_bars(D):
    dates = pd.to_datetime(SDAYS[D["sd"].to_numpy()])
    wk = dates.to_period("W-SUN")
    g = D.assign(wk=wk.astype(str)).groupby("wk", sort=False)
    W = pd.DataFrame({"open": g["open"].first(), "close": g["close"].last(), "known_day": g["known"].last()})
    # 주가 끝났다고 알 수 있는 때: 그 주 일요일 20:00 ET(다음 24h 세션 시작). 마지막 일봉 종가보다 빠를 수는 없다.
    sun = [pd.Period(w, "W-SUN").end_time.normalize() + pd.Timedelta(hours=20) for w in W.index]
    W["known"] = np.maximum(W["known_day"].to_numpy(), pd.DatetimeIndex(sun).tz_localize(ET).as_unit("ns").asi8)
    W["ema10"] = ema(W["close"].to_numpy(), 10)
    return W.reset_index(drop=True)


def asof(known, t):
    return np.searchsorted(known, t, side="right") - 1


def vix_known():
    v = pd.read_parquet(CACHE / "vix_daily.parquet")
    kn = np.array([pd.Timestamp(f"{pd.Timestamp(d).date()} 16:15", tz=ET).value for d in v.index])
    return kn, v["close"].to_numpy(float)


def filt_mask(name, B, ev, b5):
    i = ev["i_feat"].to_numpy()
    cl, op = B["close"].to_numpy(), B["open"].to_numpy()
    e60, e20 = ema(cl, 60), ema(cl, 20)

    def at(a, idx):
        return np.array([a[j] if j >= 0 else np.nan for j in idx])
    if name == "ma.body_thru_ema60":
        return (at(op, i) > at(e60, i)) & (at(cl, i) < at(e60, i))
    if name == "ma.slope_flip_ema60_j6":
        s3 = np.r_[np.full(3, np.nan), e60[3:] - e60[:-3]]
        now = at(s3, i) < 0
        prev = np.zeros(len(i), bool)
        for q in range(1, 7):
            prev |= at(s3, i - q) > 0
        return now & prev
    if name == "ma.dead_20_60_j20":
        d = e20 - e60
        hit = np.zeros(len(i), bool)
        for q in range(20):
            hit |= (at(d, i - q) < 0) & (at(d, i - q - 1) >= 0)
        return hit
    t = ev["t_sig"].to_numpy()
    if name == "htf.d_last_green":
        D = daily_bars(b5)
        j = asof(D["known"].to_numpy(), t)
        return (j >= 0) & (D["close"].to_numpy()[j] > D["open"].to_numpy()[j])
    if name == "htf.w_below_ema10":
        W = weekly_bars(daily_bars(b5))
        j = asof(W["known"].to_numpy(), t)
        return (j >= 0) & (W["close"].to_numpy()[j] < W["ema10"].to_numpy()[j])
    if name == "mkt.vix_lt18":
        kn, vc = vix_known()
        j = asof(kn, t)
        return (j >= 0) & (vc[np.maximum(j, 0)] < 18)
    raise ValueError(name)


# ---------------------------------------------------------------- 진입·청산·순차
def kst_ok(t):
    hr = (t % DAY) // HOUR
    return hr >= 23 or hr < 15


def trades(c):
    src, exe = PAIRS[c["pair"]]
    S, X = five(src), five(exe)
    B, ev = events(S, c["size"], c["entry"], c["k"])
    m = np.ones(len(ev), bool)
    for f in c["filt"]:
        m &= filt_mask(f, B, ev, S)
    ev = ev[m].reset_index(drop=True)
    tx, n = X["t"], len(X["t"])
    sl = tp = 0.0
    cap = c["exit"]
    if c["exit"].startswith("SL"):
        a, cap = c["exit"].split("|")
        sl, tp = int(a[2:a.index("TP")]) / 100, int(a[a.index("TP") + 2:]) / 100
    rows = []
    for e in ev.itertuples():
        j = int(np.searchsorted(tx, e.t_sig, side="left"))
        if j >= n:
            continue
        if X["wall"][j] == 240 and j + 1 < n:
            j += 1
        if tx[j] - e.t_sig > 15 * MIN:
            continue
        if c["exec"] == "kst" and not (kst_ok(e.t_sig) and kst_ok(tx[j])):
            continue
        tin, paid = tx[j], X["o"][j] * (1 + X["hs"][j])
        res = None
        if cap.startswith("C"):
            sdx = X["sd"][j] + (1 if tin >= CLOSE[X["sd"][j]] - 5 * MIN else 0) + int(cap[1:])
            T = CLOSE[sdx]
            jc = int(np.searchsorted(tx, T, side="left")) - 1
            if not (jc >= j and T <= CUT and tx[jc] >= T - 30 * MIN):
                continue
            px = X["o"][jc + 1] if jc + 1 < n and tx[jc + 1] == T else X["c"][jc]
            fin = (T, px * (1 - X["hs"][jc]) / paid - 1, "close")
            if sl or tp:
                stop, tgt = paid * (1 - sl), paid * (1 + tp)
                for q in range(j + 1, jc + 1):
                    if sl and X["l"][q] <= stop:
                        res = (tx[q] + 5 * MIN, min(X["o"][q], stop) * (1 - X["hs"][q]) / paid - 1, "stop")
                        break
                    if tp and X["h"][q] >= tgt * (1 + X["hs"][q]):
                        res = (tx[q] + 5 * MIN, max(X["o"][q], tgt) / paid - 1, "target")
                        break
            res = res or fin
        elif cap == "K_NEXT":
            T = (tin // DAY) * DAY + 23 * HOUR
            if T < tin + 4 * HOUR:
                T += DAY
            jm = int(np.searchsorted(tx, T, side="left"))
            if not (jm < n and jm > j and T <= CUT):
                continue
            if X["wall"][jm] == 240 and jm + 1 < n:
                jm += 1
            res = (tx[jm], X["o"][jm] * (1 - X["hs"][jm]) / paid - 1, "market")
        rows.append(dict(t_sig=e.t_sig, t_entry=tin, px_in=X["o"][j], paid=paid, t_exit=res[0], ret=res[1], how=res[2],
                         sd_entry=int(X["sd"][j])))
    T = pd.DataFrame(rows)
    T = T.sort_values("t_entry", kind="stable").reset_index(drop=True)
    take, free = [], -1
    for r in T.itertuples():
        ok = r.t_entry >= free
        take.append(ok)
        if ok:
            free = r.t_exit
    T["taken"] = take
    return T, len(ev)


def stats(r):
    r = np.asarray(r, float)
    if len(r) == 0:
        return {"n": 0}
    sd = r.std(ddof=1) if len(r) > 1 else np.nan
    return {"n": int(len(r)), "mean": float(r.mean()), "compound": float(np.prod(1 + r) - 1),
            "t": float(r.mean() / (sd / np.sqrt(len(r)))) if len(r) > 1 and sd > 0 else None, "win": float((r > 0).mean())}


def report(T):
    out = {}
    tk = T[T["taken"]]
    for w, (a, b) in WIN.items():
        m = (tk.sd_entry >= sidx(a)) & (tk.sd_entry <= sidx(b))
        out[w] = stats(tk.ret[m])
        me = (T.sd_entry >= sidx(a)) & (T.sd_entry <= sidx(b))
        out[w]["events"] = int(me.sum())
    y = tk[(tk.sd_entry >= sidx("2026-01-02")) & (tk.sd_entry <= sidx("2026-12-04"))]
    mon = SDAYS[y.sd_entry.to_numpy()].astype("datetime64[M]").astype(str)
    out["monthly"] = y.groupby(mon)["ret"].apply(lambda x: float(np.prod(1 + x) - 1)).to_dict()
    return out


if __name__ == "__main__":
    allT, summ = [], {}
    for cid, c in CANDS.items():
        T, nev = trades(c)
        summ[cid] = report(T)
        summ[cid]["filtered_events"] = nev
        allT.append(T.assign(cand=cid))
        print(cid, {w: (summ[cid][w]["n"], round(summ[cid][w].get("mean", np.nan), 5), round(summ[cid][w].get("compound", np.nan), 4))
                    for w in WIN}, flush=True)
    pd.concat(allT).to_csv(RES / "verify_repro_trades.csv", index=False, encoding="utf-8-sig")
    (RES / "verify_repro_indep.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
