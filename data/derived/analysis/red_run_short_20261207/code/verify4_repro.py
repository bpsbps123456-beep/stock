"""2025 하락장 확인 검증 4 — 독립 재현(2026-12-07, bear25/protocol.md).

engine 을 import 하지 않고 원자료(cache/sip·boats 5분봉 2025a + 2025-06 기본 파일, results/costs.json half_spread)로
U3_C0·U4_C0·J1 의 bear25·below25 순차 거래를 새로 만든 뒤, 엔진 결과(bear25.run_rule, 별도 프로세스)와 거래 단위로 맞춘다.
SOXS 보유 수익(+178.2%·−44.9%)은 yfinance 로 다시 받는다.
결과: ../bear25/verify4_repro.json, ../bear25/verify4_repro.csv
사용: py verify4_repro.py
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import subprocess
import sys
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / "cache"
OUT = ROOT / "bear25"
ET = "America/New_York"
MIN = 60_000_000_000
WIN = {"bear25": ("2025-01-23", "2025-04-08"), "below25": ("2025-01-02", "2025-06-02")}
EV_START = "2025-01-02"

# ------------------------------------------------------------ 원자료
_parts = []
for f in ("sip_5Min", "boats_5Min", "sip_5Min_2025a", "boats_5Min_2025a"):     # 뒤 파일이 겹치는 봉을 덮는다
    d = pd.read_parquet(CACHE / f"{f}.parquet")
    d = d[d.symbol.isin(["SOXL", "SOXS", "SOXX"]) & (d.start < pd.Timestamp("2025-07-01", tz="UTC"))]
    _parts.append(d)
RAW = pd.concat(_parts, ignore_index=True).drop_duplicates(["symbol", "start"], keep="last")

_cal = xcals.get_calendar("XNYS", start="2024-06-01", end="2025-12-31")
_sch = _cal.schedule
DAYS = _sch.index.values.astype("datetime64[D]")
OPEN = pd.DatetimeIndex(_sch["open"]).as_unit("ns").asi8
CLOSE = pd.DatetimeIndex(_sch["close"]).as_unit("ns").asi8
HS = json.load(open(ROOT / "results" / "costs.json", encoding="utf-8"))["half_spread"]


def sidx(day):
    return int(np.searchsorted(DAYS, np.datetime64(day, "D")))


def five(sym):
    d = RAW[RAW.symbol == sym].sort_values("start").reset_index(drop=True)
    t = pd.DatetimeIndex(d.start).as_unit("ns")
    loc = t.tz_convert(ET)
    key = (loc + pd.Timedelta(hours=4)).tz_localize(None).normalize().values.astype("datetime64[D]")
    sd = np.searchsorted(DAYS, key).astype(np.int64)
    keep = DAYS[np.minimum(sd, len(DAYS) - 1)] == key                 # 세션일이 아닌 날짜 → 버림
    d, t, loc, sd = d[keep].reset_index(drop=True), t[keep], loc[keep], sd[keep]
    wall = np.asarray(loc.hour * 60 + loc.minute).astype(np.int64)
    tn = t.asi8
    o, h, l, c = (d[x].to_numpy(float).copy() for x in ("open", "high", "low", "close"))
    for r in np.flatnonzero(wall == 240):                              # 04:00 ET 봉 정리
        if r > 0:
            o[r] = c[r - 1]
            h[r], l[r] = max(o[r], c[r]), min(o[r], c[r])
    ph = np.array(["overnight"] * len(tn), dtype=object)
    reg = (tn >= OPEN[sd]) & (tn < CLOSE[sd])
    ext = (wall >= 240) & (wall < 1200)
    ph[ext & (tn < OPEN[sd])] = "pre"
    ph[reg] = "regular"
    ph[ext & (tn >= CLOSE[sd])] = "after"
    return dict(t=tn, o=o, h=h, l=l, c=c, sd=sd, wall=wall, ph=ph)


def bars(b, size):
    """24시간 봉: 세션일마다 20:00 ET 기준 size 분."""
    m = (b["wall"] - 1200) % 1440
    lab = b["sd"] * 1000 + m // size
    new = np.r_[True, lab[1:] != lab[:-1]]
    g = np.cumsum(new) - 1
    df = pd.DataFrame({"g": g, "o": b["o"], "h": b["h"], "l": b["l"], "c": b["c"], "t": b["t"], "m": m, "sd": b["sd"]})
    agg = df.groupby("g").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"),
                              t0=("t", "first"), m0=("m", "first"), sd=("sd", "first"))
    start = agg.t0.to_numpy(np.int64) - (agg.m0.to_numpy(np.int64) % size) * np.int64(MIN)
    sess_end = np.array([pd.Timestamp(f"{DAYS[s]} 20:00", tz=ET).value for s in agg.sd])
    agg["end"] = np.minimum(start + size * MIN, sess_end)
    agg = agg.reset_index(drop=True)
    return agg, g


def runlen(red):
    out, r = np.zeros(len(red), int), 0
    for i, x in enumerate(red):
        r = r + 1 if x else 0
        out[i] = r
    return out


def kst(t):
    hr = (t % (24 * 60 * MIN)) // (60 * MIN)
    return (hr >= 23) | (hr < 15)


def fill(X, t_sig):
    j = int(np.searchsorted(X["t"], t_sig, side="left"))
    if j >= len(X["t"]):
        return None
    if X["wall"][j] == 240 and j + 1 < len(X["t"]):
        j += 1
    if X["t"][j] - t_sig > 15 * MIN:
        return None
    return j


def loc_exit(X, j, T):
    jc = int(np.searchsorted(X["t"], T, side="left")) - 1
    if jc < j or X["t"][jc] < T - 30 * MIN:
        return None
    px = X["o"][jc + 1] if jc + 1 < len(X["t"]) and X["t"][jc + 1] == T else X["c"][jc]
    return jc, px * (1 - HS["SOXS"][X["ph"][jc]]), px


def trade(X, j, n_sess, tp=None):
    epx = X["o"][j] * (1 + HS["SOXS"][X["ph"][j]])
    s = X["sd"][j] + int(X["t"][j] >= CLOSE[X["sd"][j]] - 5 * MIN)
    T = CLOSE[s + n_sess]
    le = loc_exit(X, j, T)
    if le is None:
        return None
    jc, fin, rawpx = le
    if tp:
        tgt = epx * (1 + tp)
        for r in range(j + 1, jc + 1):
            if X["h"][r] >= tgt * (1 + max(0.0002, HS["SOXS"][X["ph"][r]])):
                return dict(t_entry=int(X["t"][j]), epx=epx, t_exit=int(X["t"][r] + 5 * MIN), ret=max(X["o"][r], tgt) / epx - 1, how="TP",
                            ph=X["ph"][j], px_exit=max(X["o"][r], tgt), sd_exit=int(X["sd"][r]))
    return dict(t_entry=int(X["t"][j]), epx=epx, t_exit=int(T), ret=fin / epx - 1, how="LOC",
                ph=X["ph"][j], px_exit=rawpx, sd_exit=int(s + n_sess))


def seq(tr):
    out, free = [], -1
    for x in sorted(tr, key=lambda z: z["t_entry"]):
        if x["t_entry"] >= free:
            out.append(x)
            free = x["t_exit"]
    return out


def windows(trades):
    res = {}
    for w, (a, b) in WIN.items():
        sub = [x for x in trades if sidx(a) <= x["sd_entry"] <= sidx(b)]
        res[w] = seq(sub)
    return res


def u_rule(k):
    S, X = five("SOXL"), five("SOXS")
    B, _ = bars(S, 40)
    run = runlen((B.c < B.o).to_numpy())
    out = []
    for i in np.flatnonzero(run == k):
        if B.sd[i] < sidx(EV_START):
            continue
        t_sig = int(B.end[i])
        j = fill(X, t_sig)
        if j is None:
            continue
        x = trade(X, j, 0)
        if x:
            out.append({**x, "t_sig": t_sig, "sd_entry": int(X["sd"][j])})
    return out


def j1_rule():
    S, X = five("SOXX"), five("SOXS")
    B, g = bars(S, 30)
    run = runlen((B.c < B.o).to_numpy())
    ema = pd.Series(B.c.to_numpy()).ewm(span=60, adjust=False).mean().to_numpy()
    s3 = ema - np.r_[np.full(3, np.nan), ema[:-3]]
    out = []
    for i in range(7, len(B)):
        f = i - 1
        if run[f] != 1 or not (s3[f] < 0) or not any(s3[f - q] > 0 for q in range(1, 7)):
            continue
        if B.sd[i] < sidx(EV_START):
            continue
        rows = np.flatnonzero(g == i)
        hit = rows[S["c"][rows] < B.l[f]]
        if not len(hit):
            continue
        t_sig = int(S["t"][hit[0]] + 5 * MIN)
        j = fill(X, t_sig)
        if j is None or not (kst(t_sig) and kst(X["t"][j])):
            continue
        x = trade(X, j, 2, tp=0.08)
        if x:
            out.append({**x, "t_sig": t_sig, "sd_entry": int(X["sd"][j])})
    return out


ENGINE_DUMP = r"""
import os, sys, json
os.environ['NUMBA_NUM_THREADS']='1'
import bear25 as B, engine as E, numpy as np
B.era()
res = {}
for name in ('U3_C0','U4_C0','J1'):
    c = [r for r in B.frozen_rules() if r['name']==name][0]
    q = B.run_rule(c)
    res[name] = {w: [dict(t_entry=int(a), t_sig=int(b), epx=float(e), ret=float(r)) for a, b, e, r in
                     zip(q[w]['_trades'].t_entry, q[w]['_trades'].t_sig, q[w]['_trades'].epx, q[w]['_trades'].ret)]
                 for w in ('bear25','below25')}
json.dump(res, open(sys.argv[1], 'w'))
"""


def engine_trades():
    tmp = OUT / "_verify4_repro_engine.json"
    subprocess.run([sys.executable, "-c", ENGINE_DUMP, str(tmp)], cwd=HERE, check=True,
                   env={**os.environ, "NUMBA_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    d = json.load(open(tmp))
    tmp.unlink()
    return d


def hold():
    import yfinance as yf
    x = yf.download("SOXS", start="2024-12-01", end="2025-06-10", auto_adjust=False, progress=False)
    out = {}
    for col in ("Close", "Adj Close"):
        p = x[col]
        p = (p["SOXS"] if isinstance(p, pd.DataFrame) else p).dropna()
        p.index = pd.to_datetime(p.index).tz_localize(None)
        for w, (a, b) in WIN.items():
            s0, s1 = p[p.index < a], p[p.index <= b]
            out[f"{w}_{col}"] = dict(start=str(s0.index[-1].date()), p0=float(s0.iloc[-1]), end=str(s1.index[-1].date()),
                                     p1=float(s1.iloc[-1]), ret=float(s1.iloc[-1] / s0.iloc[-1] - 1))
    c = pd.read_parquet(CACHE / "daily_yf.parquet")
    if "SOXS" in c:
        p = c["SOXS"].dropna()
        p.index = pd.to_datetime(pd.Index(p.index).astype(str))
        for w, (a, b) in WIN.items():
            s0, s1 = p[p.index < a], p[p.index <= b]
            out[f"{w}_daily_yf_cache"] = dict(start=str(s0.index[-1].date()), end=str(s1.index[-1].date()),
                                              ret=float(s1.iloc[-1] / s0.iloc[-1] - 1))
    return out


def extras(mine):
    """반박용: 진입 시간대별 기여, 최고 거래 빼기, LOC 근사 가격 vs yfinance 공식 종가."""
    import yfinance as yf
    yc = yf.download("SOXS", start="2024-12-20", end="2025-06-10", auto_adjust=False, progress=False)["Close"]
    yc = (yc["SOXS"] if isinstance(yc, pd.DataFrame) else yc).dropna()
    yc.index = pd.to_datetime(yc.index).tz_localize(None).normalize()
    out = {}
    for name, ws in mine.items():
        for w, tr in ws.items():
            r = np.array([x["ret"] for x in tr])
            if not len(r):
                continue
            o = {}
            for ph in ("overnight", "pre", "regular", "after"):
                rr = np.array([x["ret"] for x in tr if x["ph"] == ph])
                o[f"ph_{ph}"] = dict(n=len(rr), cum=float(np.prod(1 + rr) - 1) if len(rr) else None)
            srt = np.sort(r)[::-1]
            o["cum_drop_best1"] = float(np.prod(1 + srt[1:]) - 1)
            o["cum_drop_best2"] = float(np.prod(1 + srt[2:]) - 1)
            o["cum_drop_best3"] = float(np.prod(1 + srt[3:]) - 1)
            o["best3"] = [dict(t=pd.Timestamp(x["t_entry"], tz="UTC").tz_convert(ET).strftime("%Y-%m-%d %H:%M"), ret=round(x["ret"], 4))
                          for x in sorted(tr, key=lambda z: -z["ret"])[:3]]
            dev = []
            for x in tr:
                if x["how"] != "LOC":
                    continue
                d = pd.Timestamp(str(DAYS[x["sd_exit"]]))
                if d in yc.index:
                    dev.append(x["px_exit"] / float(yc[d]) - 1)
            dev = np.array(dev)
            o["loc_vs_yf_close"] = dict(n=len(dev), median=float(np.median(dev)) if len(dev) else None,
                                        mean_abs=float(np.abs(dev).mean()) if len(dev) else None,
                                        max_abs=float(np.abs(dev).max()) if len(dev) else None)
            # 반 호가 2·3배(왕복)
            hs_e = [HS["SOXS"][x["ph"]] for x in tr]
            for m in (2, 3):
                o[f"cum_cost{m}x_approx"] = float(np.prod([(1 + x["ret"]) * (1 - (m - 1) * h) * (1 - (m - 1) * HS["SOXS"]["regular"])
                                                           for x, h in zip(tr, hs_e)]) - 1)
            out[f"{name}|{w}"] = o
    return out


def main():
    mine = {"U3_C0": windows(u_rule(3)), "U4_C0": windows(u_rule(4)), "J1": windows(j1_rule())}
    eng = engine_trades()
    rows, summ = [], {}
    for name in mine:
        for w in WIN:
            a = {x["t_entry"]: x for x in mine[name][w]}
            b = {x["t_entry"]: x for x in eng[name][w]}
            for t in sorted(set(a) | set(b)):
                x, y = a.get(t), b.get(t)
                rows.append(dict(rule=name, window=w, t_entry=pd.Timestamp(t, tz="UTC").tz_convert(ET).strftime("%Y-%m-%d %H:%M"),
                                 in_mine=x is not None, in_engine=y is not None,
                                 ret_mine=x["ret"] if x else np.nan, ret_engine=y["ret"] if y else np.nan,
                                 epx_mine=x["epx"] if x else np.nan, epx_engine=y["epx"] if y else np.nan,
                                 how_mine=x["how"] if x else "", exit_mine=pd.Timestamp(x["t_exit"], tz="UTC").tz_convert(ET).strftime("%Y-%m-%d %H:%M") if x else ""))
            ra = np.array([x["ret"] for x in mine[name][w]])
            rb = np.array([x["ret"] for x in eng[name][w]])
            both = sorted(set(a) & set(b))
            diff = [abs(a[t]["ret"] - b[t]["ret"]) for t in both]
            summ[f"{name}|{w}"] = dict(n_mine=len(ra), n_engine=len(rb), matched=len(both),
                                       only_mine=len(set(a) - set(b)), only_engine=len(set(b) - set(a)),
                                       max_abs_ret_diff=float(max(diff)) if diff else None,
                                       cum_mine=float(np.prod(1 + ra) - 1) if len(ra) else None,
                                       cum_engine=float(np.prod(1 + rb) - 1) if len(rb) else None,
                                       win_mine=float((ra > 0).mean()) if len(ra) else None)
            print(name, w, summ[f"{name}|{w}"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "verify4_repro.csv", index=False, encoding="utf-8-sig")
    ext = extras(mine)
    print(json.dumps(ext, indent=1, default=str))
    h = hold()
    print(json.dumps(h, indent=1))
    json.dump({"trades": summ, "extras": ext, "hold_SOXS": h}, open(OUT / "verify4_repro.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
