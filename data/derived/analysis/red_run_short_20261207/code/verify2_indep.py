"""반박 검증(2026-12-07, 관점: 독립 재현·미래정보) — engine 을 import 하지 않고 원자료만으로 R1·R0 거래 목록을 새로 만든다.

원자료: ../cache/sip_5Min.parquet, boats_5Min.parquet, daily_yf.parquet, ../results/costs.json
정의는 작업 지시(세션일·24h 40분봉·04:00 봉 보정·빨간 봉·전제·kst·진입·손절목표·C0/C1·순차)를 그대로 따른다.
결과: ../regime/verify2_indep_<후보>.csv (독립 거래표), 비교·미래정보 점검은 verify2_indep_compare.py
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / "cache"
ET = "America/New_York"
MIN = 60_000_000_000
HOUR = 60 * MIN
DAY = 24 * HOUR
CUTOFF = pd.Timestamp("2026-12-04 20:00", tz=ET).value
EV_START = pd.Timestamp("2025-09-02").date()

_cal = xcals.get_calendar("XNYS", start="2023-01-01", end="2027-03-31")
SCH = _cal.schedule.loc["2023-01-01":"2027-03-30"]
TDAYS = [d.date() for d in SCH.index]
TDAY_SET = set(TDAYS)
TDAY_POS = {d: i for i, d in enumerate(TDAYS)}
OPENS = pd.DatetimeIndex(SCH["open"]).as_unit("ns").asi8
CLOSES = pd.DatetimeIndex(SCH["close"]).as_unit("ns").asi8

COSTS = json.loads((ROOT / "results" / "costs.json").read_text(encoding="utf-8"))
PH = ("overnight", "pre", "regular", "after")

_RAW = {}


def raw():
    if not _RAW:
        s = pd.read_parquet(CACHE / "sip_5Min.parquet")
        b = pd.read_parquet(CACHE / "boats_5Min.parquet")
        _RAW["x"] = pd.concat([s, b], ignore_index=True)
    return _RAW["x"]


def five(sym, trunc=None):
    """5분봉 표: t(시작 ns), o h l c, sess(세션 위치), ph, hs(그 달·시간대 반 호가)."""
    d = raw()
    d = d[d.symbol == sym].sort_values("start").reset_index(drop=True)
    t = pd.DatetimeIndex(d["start"]).as_unit("ns").asi8
    keep = t < CUTOFF
    if trunc is not None:
        keep &= t < trunc
    d, t = d[keep].reset_index(drop=True), t[keep]
    loc = pd.DatetimeIndex(t, tz="UTC").tz_convert(ET)
    wall = loc.hour * 60 + loc.minute
    key = [x.date() for x in (loc + pd.Timedelta(hours=4))]
    own = np.array([k in TDAY_SET for k in key])          # 그 날짜가 거래일이 아니면 버림
    d, t, wall = d[own].reset_index(drop=True), t[own], np.asarray(wall)[own]
    key = [k for k, o_ in zip(key, own) if o_]
    sess = np.array([TDAY_POS[k] for k in key])
    o, h, l, c = (d[k].to_numpy(float).copy() for k in ("open", "high", "low", "close"))
    for i in np.flatnonzero(wall == 240):               # 04:00 봉: 시가 = 직전 봉 종가, 고저 = 시가·종가 범위
        if i > 0:
            o[i] = c[i - 1]
            h[i] = max(o[i], c[i])
            l[i] = min(o[i], c[i])
    op, cl = OPENS[sess], CLOSES[sess]
    ph = np.zeros(len(t), int)
    ph[(wall >= 240) & (wall < 1200) & (t < op)] = 1
    ph[(t >= op) & (t < cl)] = 2
    ph[(t >= cl) & (wall >= 240) & (wall < 1200)] = 3
    month = np.array([TDAYS[s].strftime("%Y-%m") for s in sess])
    hs = np.empty(len(t))
    if sym in COSTS["half_spread"]:
        for i in range(len(t)):
            p = PH[ph[i]]
            hs[i] = COSTS["monthly"].get(sym, {}).get(p, {}).get(month[i], COSTS["half_spread"][sym][p])
    else:
        hs[:] = np.nan
    return pd.DataFrame({"t": t, "o": o, "h": h, "l": l, "c": c, "wall": wall, "sess": sess, "ph": ph, "hs": hs})


def bars40(f):
    """24h 40분봉(20:00 ET 기준). 반환 DataFrame start end open close sess."""
    m = (f["wall"].to_numpy().astype(np.int64) - 1200) % 1440
    b = m // 40
    key = f["sess"].to_numpy().astype(np.int64) * 1000 + b
    g = f.assign(key=key, bin=b, m=m)
    agg = g.groupby("key", sort=True).agg(t0=("t", "first"), m0=("m", "first"), bin=("bin", "first"),
                                          open=("o", "first"), close=("c", "last"), sess=("sess", "first"))
    st = agg.t0.to_numpy().astype(np.int64) - (agg.m0.to_numpy().astype(np.int64) - agg.bin.to_numpy().astype(np.int64) * 40) * MIN
    sess_end = np.array([pd.Timestamp(f"{TDAYS[s]} 20:00", tz=ET).value for s in agg.sess.to_numpy()])
    end = np.minimum(st + 40 * MIN, sess_end)
    return pd.DataFrame({"start": st, "end": end, "open": agg.open.to_numpy(), "close": agg.close.to_numpy(),
                         "sess": agg.sess.to_numpy()}).sort_values("start").reset_index(drop=True)


def signals(src_f, k):
    b = bars40(src_f)
    red = (b.close < b.open).to_numpy()
    run = np.zeros(len(b), int)
    r = 0
    for i, x in enumerate(red):
        r = r + 1 if x else 0
        run[i] = r
    s = b[(run == k)].copy()
    s = s[(s.sess >= TDAY_POS[[d for d in TDAYS if d >= EV_START][0]]) & (s.end < CUTOFF)]
    return s.rename(columns={"end": "t_sig"})[["t_sig", "sess"]].reset_index(drop=True)


def soxx_daily(kind, n, trunc=None):
    c = pd.read_parquet(CACHE / "daily_yf.parquet")["SOXX"].dropna()
    dates = [pd.Timestamp(str(x)).date() for x in c.index]
    known = np.array([CLOSES[TDAY_POS[d]] if d in TDAY_POS else pd.Timestamp(f"{d} 16:00", tz=ET).value for d in dates])
    v = c.to_numpy(float)
    if trunc is not None:                                 # 미래정보 점검: 신호 시각에 알려지지 않은 일봉을 지우고 다시 계산
        keep = known <= trunc
        v, known, dates = v[keep], known[keep], [d for d, kk in zip(dates, keep) if kk]
    s = pd.Series(v)
    ma = s.ewm(span=n, adjust=False).mean().to_numpy() if kind == "ema" else s.rolling(n, min_periods=n).mean().to_numpy()
    return known, v, ma, dates


def regime_on(t_sig, kind, n, trunc=None):
    known, v, ma, _ = soxx_daily(kind, n, trunc)
    j = np.searchsorted(known, t_sig, side="right") - 1
    ok = (j >= 1)
    jj = np.clip(j, 1, len(v) - 1)
    return ok & ~np.isnan(ma[jj]) & ~np.isnan(ma[jj - 1]) & (v[jj] < ma[jj])


def kst(t):
    hr = (np.asarray(t) % DAY) // HOUR
    return (hr >= 23) | (hr < 15)


def simulate(sig, ex, execmode, sl, tp, cap):
    """사건마다 진입·청산. 반환 DataFrame t_sig t_entry epx ret t_exit how sess_entry."""
    t_ex = ex["t"].to_numpy()
    o, h, l, c, hs, wall, sess, ph = (ex[k].to_numpy() for k in ("o", "h", "l", "c", "hs", "wall", "sess", "ph"))
    rows = []
    for ts in sig.t_sig.to_numpy():
        j = int(np.searchsorted(t_ex, ts, side="left"))
        if j >= len(t_ex):
            continue
        if wall[j] == 240 and j + 1 < len(t_ex):
            j += 1
        if t_ex[j] - ts > 15 * MIN:
            continue
        if execmode == "kst" and not (kst(ts) and kst(t_ex[j])):
            continue
        epx = o[j] * (1 + hs[j])
        se = sess[j]
        base = se + (1 if t_ex[j] >= CLOSES[se] - 5 * MIN else 0)
        T = CLOSES[base + cap]
        jc = int(np.searchsorted(t_ex, T, side="left")) - 1
        if not (jc >= j and T <= CUTOFF and t_ex[jc] >= T - 30 * MIN):
            rows.append(dict(t_sig=ts, t_entry=t_ex[j], epx=epx, ret=np.nan, t_exit=-1, how="nofin", sess_entry=se))
            continue
        if jc + 1 < len(t_ex) and t_ex[jc + 1] == T:
            fpx = o[jc + 1]
        else:
            fpx = c[jc]
        fhs = hs[jc]
        stop = epx * (1 - sl) if sl > 0 else -1
        tgt = epx * (1 + tp) if tp > 0 else np.inf
        ret, tx, how = None, None, None
        for q in range(j + 1, jc + 1):
            if stop > 0 and l[q] <= stop:
                ret, tx, how = min(o[q], stop) * (1 - hs[q]) / epx - 1, t_ex[q] + 5 * MIN, "SL"
                break
            if tgt < np.inf and h[q] >= tgt * (1 + max(0.0002, hs[q])):
                ret, tx, how = max(o[q], tgt) / epx - 1, t_ex[q] + 5 * MIN, "TP"
                break
        if ret is None:
            ret, tx, how = fpx * (1 - fhs) / epx - 1, T, "CAP"
        rows.append(dict(t_sig=ts, t_entry=t_ex[j], epx=epx, ret=ret, t_exit=tx, how=how, sess_entry=se))
    return pd.DataFrame(rows)


def sequential(tr):
    tr = tr.sort_values("t_entry", kind="stable").reset_index(drop=True)
    take = np.zeros(len(tr), bool)
    free = -1
    for i, r in tr.iterrows():
        if np.isnan(r.ret) or r.t_exit < 0:
            continue
        if r.t_entry >= free:
            take[i] = True
            free = r.t_exit
    return tr[take].reset_index(drop=True)


WIN = {"aux2025": ("2025-09-02", "2025-12-31"), "y2026": ("2026-01-02", "2026-12-04"),
       "h1": ("2026-01-02", "2026-06-30"), "h2": ("2026-07-01", "2026-12-04"), "q4": ("2026-09-01", "2026-12-04")}


def report(seq):
    d = np.array([TDAYS[s] for s in seq.sess_entry])
    out = {}
    for w, (a, b) in WIN.items():
        m = (d >= pd.Timestamp(a).date()) & (d <= pd.Timestamp(b).date())
        r = seq.ret.to_numpy()[m]
        out[w] = {"n": int(m.sum()), "compound": float(np.prod(1 + r) - 1) if m.any() else None}
    return out


CANDS = {
    "R1": dict(src="SOXL", k=2, execmode="kst", kind="ema", n=20, sl=0.05, tp=0.05, cap=1),
    "R0": dict(src="SOXL", k=4, execmode="free", kind="sma", n=30, sl=0.0, tp=0.0, cap=0),
}


def run(name, trunc=None):
    c = CANDS[name]
    src = five(c["src"], trunc)
    ex = five("SOXS", trunc)
    sig = signals(src, c["k"])
    sig = sig[regime_on(sig.t_sig.to_numpy(), c["kind"], c["n"], trunc)].reset_index(drop=True)
    tr = simulate(sig, ex, c["execmode"], c["sl"], c["tp"], c["cap"])
    return sig, tr


if __name__ == "__main__":
    res = {}
    for name in CANDS:
        sig, tr = run(name)
        seq = sequential(tr)
        tr.to_csv(ROOT / "regime" / f"verify2_indep_{name}_all.csv", index=False)
        seq.to_csv(ROOT / "regime" / f"verify2_indep_{name}_seq.csv", index=False)
        res[name] = {"n_signals": len(sig), "n_filled": len(tr), "report": report(seq)}
        print(name, res[name], flush=True)
    json.dump(res, open(ROOT / "regime" / "verify2_indep_report.json", "w", encoding="utf-8"), indent=1, default=str)
