"""쉬었다 간다 v3·아스트라를 Pine 원문에서 다시 구현해 results/trades.csv와 한 건씩 견준다. 기존 모듈은 import하지 않는다.
사용: py -B trades_pattern.py  -> results/verify/trades_pattern.json
"""
import json
from bisect import bisect_left, bisect_right
from collections import deque
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2]
A = OUT.parent
MIN = 60_000_000_000
NY, KR = ZoneInfo("America/New_York"), ZoneInfo("Asia/Seoul")
INF = 2**63 - 1


def et(s):
    return pd.Timestamp(s, tz="America/New_York").value


JUL, DEC = et("2026-07-01"), et("2026-12-01")
NEW = et("2026-12-24 17:00")
PER = [("7-9", JUL, et("2026-10-01")), ("10", et("2026-10-01"), et("2026-11-01")), ("11", et("2026-11-01"), DEC),
       ("12/1-15", DEC, et("2026-12-15 20:00")), ("12/16-24", et("2026-12-15 20:00"), NEW), ("12", DEC, NEW), ("H2", JUL, NEW)]
FEED = et("2026-12-06 20:00")


def local(t, z):
    return datetime.fromtimestamp(t // 10**9, z)


def kst(t):
    return "" if t in (0, INF) else local(t, KR).strftime("%Y-%m-%d %H:%M")


def kr_ok(t):
    return local(t, KR).hour >= 8


# ---------- 자료 ----------
def tape(sym, fix=True):
    cols = ["t", "o", "h", "l", "c", "v", "boats"]
    ren = dict(open="o", high="h", low="l", close="c", volume="v")

    def norm(d):
        d = d.rename(columns=ren)
        d["t"] = pd.to_datetime(d.start, utc=True).dt.as_unit("ns").astype("int64")
        d["boats"] = (d.feed == "boats") if "feed" in d else False
        return d[cols]

    parts = [norm(pd.read_parquet(A / f"soxs_minute_run_20261211/cache/m1_{sym}.parquet"))]
    if sym == "SOXS":
        parts.append(norm(pd.read_parquet(A / "soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet")))
    s = pd.read_csv(A / "astra_20261214/sip.csv", float_precision="round_trip")
    parts.append(norm(s[s.symbol == sym].copy()))
    if sym == "SOXS":
        ad = A / "astra_daily_20261214"
        fs = [ad / (f + ".csv") for f in ("before_open", "open_prices", "finish_prices", "carry_prices_12", "carry_prices_14",
                                          "carry_prices_17", "carry_prices_20", "carry_prices_2330", "carry_prices_06")]
        parts += [pd.read_csv(f, float_precision="round_trip").assign(boats=False)[cols]
                  for f in fs + [A / "astra_vol_20261216/dec15_close.csv"]]
    else:
        x = pd.read_csv(A / "soxs_slot_20261216/tail.csv", float_precision="round_trip")
        parts.append(x[x.symbol == sym].assign(boats=False)[cols])
    x = pd.read_csv(OUT / "tail.csv", float_precision="round_trip")
    parts.append(x[x.symbol == sym].assign(boats=False)[cols])
    d = pd.concat(parts, ignore_index=True)
    dup = d[d.duplicated("t", keep=False)].groupby("t")[["o", "h", "l", "c"]].agg(np.ptp)
    gap = float(dup.to_numpy().max()) if len(dup) else 0.0
    d = d.drop_duplicates("t").sort_values("t").reset_index(drop=True)
    d = d[d.t >= et("2026-04-01")].reset_index(drop=True)
    e = pd.DatetimeIndex(d.t, tz="UTC").tz_convert("America/New_York")
    d["wall"] = (e.hour * 60 + e.minute).astype("int64")
    d["ok"] = True
    if fix:   # 12/6 전 04:00 ET 봉은 원천이 바뀌며 시가가 전날 값이라 앞 종가로 바꾼 연구 규약
        for i in np.flatnonzero((d.wall == 240) & ~d.boats & (d.t < FEED)):
            if i == 0:
                continue
            o, c = d.at[i, "o"], d.at[i, "c"]
            if d.at[i, "t"] - d.at[i - 1, "t"] <= 30 * MIN:
                o = d.at[i - 1, "c"]
            d.loc[i, ["o", "h", "l"]] = [o, max(o, c), min(o, c)]
            d.at[i, "ok"] = False
    return d, len(dup), gap


# ---------- 달력 (Pine v3의 휴장일·반일장) ----------
HOL = {20260703, 20260907, 20261126, 20261225, 20270101, 20270118}


def settles():
    r, d = [], date(2026, 6, 25)
    while d < date(2027, 1, 20):
        if d.weekday() < 5 and d.year * 10000 + d.month * 100 + d.day not in HOL:
            half = (d.month == 11 and d.weekday() == 4 and 23 <= d.day <= 29) or (d.month, d.day) in ((12, 24), (7, 3))
            r.append(int(datetime(d.year, d.month, d.day, 13 if half else 16, tzinfo=NY).timestamp()) * 10**9)
        d += timedelta(1)
    return r


SET = settles()


def deadline(t):
    return SET[bisect_right(SET, t) + 1]


# ---------- 15분봉 지표 (Pine 함수를 식 그대로) ----------
def ema(x, n):
    y, a, p = np.empty(len(x)), 2 / (n + 1), None
    for i, v in enumerate(x):
        p = v if p is None else a * v + (1 - a) * p
        y[i] = p
    return y


def rma(x, n):
    y, p, seed = np.full(len(x), np.nan), None, []
    for i, v in enumerate(x):
        if np.isnan(v):
            continue
        if p is None:
            seed.append(v)
            if len(seed) == n:
                p = sum(seed) / n
        else:
            p = (v + (n - 1) * p) / n
        if p is not None:
            y[i] = p
    return y


def bars(d, tf):
    end = d.t + (tf - d.wall % tf) * MIN
    g = d.groupby(end).agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), v=("v", "sum"))
    return g


def indicators(d):
    b = bars(d, 15)
    o, h, l, c, v = (b[k].to_numpy(float) for k in "ohlcv")
    end = b.index.to_numpy()
    n = len(c)
    pc = np.r_[np.nan, c[:-1]]
    tr0 = np.where(np.isnan(pc), h - l, np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc))))
    atr = rma(tr0, 14)
    f, m, s = ema(c, 20), ema(c, 50), ema(c, 200)
    macd = ema(c, 12) - ema(c, 26)
    hist = macd - ema(macd, 9)
    dc = np.r_[np.nan, np.diff(c)]
    up, dn = rma(np.where(np.isnan(dc), np.nan, np.maximum(dc, 0)), 14), rma(np.where(np.isnan(dc), np.nan, np.maximum(-dc, 0)), 14)
    with np.errstate(all="ignore"):
        rsi = np.where(dn == 0, 100, np.where(up == 0, 0, 100 - 100 / (1 + up / dn)))
        U, D = np.r_[np.nan, np.diff(h)], np.r_[np.nan, -np.diff(l)]
        trd = rma(np.where(np.isnan(pc), np.nan, tr0), 14)
        plus = 100 * rma(np.where(np.isnan(U), np.nan, np.where((U > D) & (U > 0), U, 0)), 14) / trd
        minus = 100 * rma(np.where(np.isnan(D), np.nan, np.where((D > U) & (D > 0), D, 0)), 14) / trd
        tot = plus + minus
        adx = 100 * rma(abs(plus - minus) / np.where(tot == 0, 1, tot), 14)
    va = pd.Series(v).rolling(20).mean().to_numpy()
    with np.errstate(all="ignore"):
        rv = v / va
    pct = np.full(n, np.nan)
    for i in range(113, n):
        pct[i] = (atr[i - 100:i] <= atr[i]).sum()
    H = bars(d, 240)
    he, hc, hm = H.index.to_numpy(), H.c.to_numpy(), ema(H.c.to_numpy(), 50)
    k = np.searchsorted(he, end - 15 * MIN, "right") - 1
    bias = np.where(k < 0, 0, np.sign(hc[k] - hm[k]))
    ratio, buf, rank = atr / c, {}, np.full(n, -1)
    for i in range(n):
        if np.isnan(ratio[i]):
            continue
        q = buf.setdefault(local(end[i], NY).strftime('%H:%M'), deque(maxlen=20))
        if len(q) == 20:
            rank[i] = sum(x <= ratio[i] for x in q)
        q.append(ratio[i])
    hp = np.r_[np.nan, hist[:-1]]
    s5 = np.r_[np.full(5, np.nan), s[:-5]]

    def score(g):
        t = 7 * (g * (f - m) > 0) + 7 * (g * (m - s) > 0) + 6 * (g * (c - f) > 0)
        ex = rsi >= 75 if g > 0 else rsi <= 25
        mo = np.where(g * (rsi - 50) > 0, np.where(ex, 4, 10), 0) + 5 * (g * hist > 0) + 5 * (g * (hist - hp) > 0)
        st = np.where(g * (plus - minus) > 0, np.where(adx >= 20, 20, 10), 0)
        vo = np.where(g * (c - o) > 0, np.where(rv >= 1.5, 20, np.where(rv >= 1, 12, 6)), 0)
        ht = np.where(g * bias == 1, 20, np.where(bias == 0, 10, 0))
        return t + mo + st + vo + ht

    L, S = score(1), score(-1)
    hv = pct >= 90
    tu = (c > s) & (s > s5) & (adx >= 20)
    td = (c < s) & (s < s5) & (adx >= 20)
    Lp, Sp = np.r_[100, L[:-1]], np.r_[100, S[:-1]]
    lc = (L >= 70) & (Lp < 70) & ~td & ~hv
    sc = (S >= 70) & (Sp < 70) & ~tu & ~hv
    return dict(end=end, h=h, l=l, c=c, atr=atr, L=L, S=S, Lp=Lp, buy=lc & ~sc, sell=sc & ~lc, rank=rank, pct=pct)


# ---------- 공통 ----------
class M:
    def __init__(self, d):
        self.t, self.o, self.h, self.l, self.c, self.ok = (d[k].to_numpy() for k in ("t", "o", "h", "l", "c", "ok"))
        self.T = self.t.tolist()

    def fill(self, t):
        """t부터 5분 안 첫 봉"""
        i = bisect_left(self.T, t)
        while i < len(self.T) and not self.ok[i]:
            i += 1
        return i if i < len(self.T) and self.T[i] < t + 5 * MIN else -1


# ---------- 쉬었다 간다 v3 ----------
class Bucket:
    def __init__(b, w):
        b.w, b.start, b.last, b.end, b.run, b.rise, b.q = w, None, None, None, 0, None, []

    def finish(b):
        if b.last is None or b.start - b.last > 30 * MIN:
            b.run, b.q = 0, []
        b.run = b.run + 1 if b.cl > b.op else 0
        b.rise = b.cl / b.q.pop(0) - 1 if len(b.q) == 5 else None
        b.q.append(b.cl)
        b.last, b.end, b.start = b.start, b.start + b.w, None

    def feed(b, t, o, c):
        k = t // b.w * b.w
        if b.start is not None and b.start != k:
            b.finish()
        if b.start is None:
            b.start, b.op = k, o
        b.cl = c
        if t + MIN >= k + b.w:
            b.finish()

    def fresh(b, t):
        return b.end is not None and b.end <= t and t - b.end <= 30 * MIN


def soxx60(x, t):
    e = x.E
    a, b = bisect_right(e, t - 60 * MIN) - 1, bisect_right(e, t) - 1
    if t - 60 * MIN - e[a] > 5 * MIN or t - e[b] > 5 * MIN:
        return None
    return x.c[b] / x.c[a] - 1


STEP = ((0, .08), (180, .06), (480, .04))


def v3_path(m, i0, first, paid, factor, until):
    """i0=첫 감시 봉. (끝, 가격, 이유, 손절폭)"""
    goal, stage, t0 = paid * 1.02, 0, m.T[first]
    for i in range(i0, len(m.T)):
        t = m.T[i]
        if t >= until:
            return until, (m.o[i] if t == until else m.c[i - 1]), "close", None, i
        if t >= NEW:
            break
        if kr_ok(t) and m.ok[i]:
            age = (t - t0) // MIN
            stage = max(stage, 2 if age >= 480 else 1 if age >= 180 else 0)
        w = STEP[stage][1] * factor
        line = paid * (1 - w)
        if m.l[i] <= line and not m.o[i] >= goal * 1.0002:
            return t + MIN, min(m.o[i], line), "stop", w, i
        if m.h[i] >= goal * 1.0002:
            return t + MIN, goal, "target", w, i
    return INF, np.nan, "open", None, None


def v3(m, x, ind, sign, begin=JUL):
    """Pine 상태기계. 반환: 차트 거래와 lag1 거래"""
    two, three = Bucket(2 * MIN), Bucket(3 * MIN)
    red = prev = 0
    free = begin
    chart, lag, lfree = [], [], begin
    ends = ind["end"]

    def factor(t):
        r = ind["rank"][bisect_right(ends, t) - 1]
        return (2 if r >= 10 else 1), int(r)

    for i in range(bisect_left(m.T, begin - 1440 * MIN), len(m.T)):
        t = m.T[i]
        if t >= NEW:
            break
        o, c = m.o[i], m.c[i]
        two.feed(t, o, c)
        three.feed(t, o, c)
        was = 0 if t - prev > 30 * MIN else red
        red = was + 1 if c < o else 0
        prev, e = t, t + MIN
        if not (was < 2 <= red and two.fresh(e) and three.fresh(e) and two.rise is not None and two.rise >= .005 and three.run >= 5):
            continue
        if e < free:
            continue
        j = m.fill(e)
        if j < 0 or not kr_ok(m.T[j]) or m.T[j] >= NEW:
            continue
        r60 = soxx60(x, m.T[j])
        if r60 is None or not sign * r60 < 0:
            continue
        k, rk = factor(m.T[j])
        due = deadline(m.T[j])
        end, sold, why, w, _ = v3_path(m, j, j, m.o[j], k, due)     # 차트는 진입 봉부터 감시
        chart.append(dict(plan=e, entry=m.T[j], exit=end, paid=m.o[j], sold=sold, why=why))
        free = end + (why == "close")
        # 알림 1분 뒤
        if not kr_ok(e):
            continue
        q = m.fill(e + MIN)
        if q < 0 or not kr_ok(m.T[q]) or m.T[q] >= end or e < lfree:
            continue
        kq, rq = factor(m.T[q])
        due = deadline(m.T[q])
        z, sold, why, w, zi = v3_path(m, q + 1, q, m.o[q], kq, due)
        lag.append(dict(plan=e, entry=m.T[q], exit=z, paid=m.o[q], sold=sold, why=why, due=due, rise5=two.rise, green3=three.run,
                        soxx60=r60, rank=rq, factor=kq, factor_chart=k, width=w,
                        first_minute_hit=bool(m.l[q] <= m.o[q] * (1 - .08 * kq) or m.h[q] >= m.o[q] * 1.02 * 1.0002)))
        lfree = z + (why == "close")
    return chart, lag


# ---------- 아스트라 ----------
def astra(m, a, begin=JUL, only_shown=False, log=None):
    end = a["end"]
    # 차트 상태(롱·숏 한 자리)로 실제 화면에 LONG 표시가 뜬 봉
    side, shown, stop, goal = 0, {}, None, None
    for i in range(len(end)):
        if side and ((a["l"][i] <= stop or a["h"][i] >= goal) if side > 0 else (a["h"][i] >= stop or a["l"][i] <= goal)):
            if log is not None:
                log.append((kst(int(end[i])), "stop" if (a["l"][i] <= stop if side > 0 else a["h"][i] >= stop) else "target", side))
            side = 0
        r, c = a["atr"][i], a["c"][i]
        if a["buy"][i] and side != 1:
            side, stop, goal = 1, c - (3 if a["rank"][i] >= 10 else 1.5) * r, c + 4.5 * r
            shown[int(end[i])] = 1
            if log is not None:
                log.append((kst(int(end[i])), "LONG", 1))
        elif a["sell"][i] and side != -1:
            side, stop, goal = -1, c + 1.5 * r, c - 4.5 * r
            shown[int(end[i])] = -1
            if log is not None:
                log.append((kst(int(end[i])), "SHORT", -1))
    sells = [int(t) for t in end[a["sell"]]]
    free, out = begin, []
    for i in np.flatnonzero(a["buy"]):
        t = int(end[i])
        if t < begin or t >= NEW or t < free or not kr_ok(t) or (only_shown and shown.get(t) != 1):
            continue
        j = m.fill(t + MIN)
        if j < 0 or not kr_ok(m.T[j]) or m.T[j] >= NEW:
            continue
        s = bisect_right(sells, t)
        opp = sells[s] if s < len(sells) else INF
        if m.T[j] >= opp:
            continue
        k = 3.0 if a["rank"][i] >= 10 else 1.5
        stop, goal, paid = a["c"][i] - k * a["atr"][i], a["c"][i] + 4.5 * a["atr"][i], m.o[j]
        if not stop < paid < goal:
            continue
        z, sold, why = INF, np.nan, "open"
        for q in range(j + 1, len(m.T)):
            u = m.T[q]
            if u >= NEW:
                break
            if u >= opp + MIN and kr_ok(u) and m.ok[q]:
                z, sold, why = u, m.o[q], "opposite"
                break
            if m.o[q] <= stop:
                z, sold, why = u + MIN, m.o[q], "stop"
            elif m.o[q] >= goal * 1.0002:
                z, sold, why = u + MIN, m.o[q], "target"
            elif m.l[q] <= stop:
                z, sold, why = u + MIN, stop, "stop"
            elif m.h[q] >= goal * 1.0002:
                z, sold, why = u + MIN, goal, "target"
            if why != "open":
                break
        out.append(dict(plan=t, entry=m.T[j], exit=z, paid=paid, sold=sold, why=why, score=int(a["L"][i]), prev=int(a["Lp"][i]),
                        short=int(a["S"][i]), atrpct=float(a["pct"][i]), rank=int(a["rank"][i]), k=k, stop=stop, goal=goal,
                        on_chart=shown.get(t) == 1, opp_on_chart=(shown.get(opp) == -1) if why == "opposite" else None,
                        first_minute_hit=bool(m.l[j] <= stop or m.h[j] >= goal * 1.0002)))
        free = z
    return out


# ---------- 대조 ----------
def compare(mine, ref, lo, hi=NEW):
    a = {r["entry"]: r for r in mine if lo <= r["entry"] < hi}
    b = {r.entry: r for r in ref.itertuples() if lo <= r.entry < hi}
    diff = []
    for t in sorted(a.keys() | b.keys()):
        p, q = a.get(t), b.get(t)
        if p is None or q is None:
            diff.append(dict(entry_kst=kst(t), only="mine" if q is None else "theirs"))
            continue
        x = 0 if p["exit"] == INF else p["exit"]
        bad = [k for k in ("plan", "why") if p[k] != getattr(q, k)] + ([] if x == q.exit else ["exit"])
        bad += [k for k in ("paid", "sold") if not (k == "sold" and x == 0) and abs(p[k] - getattr(q, k)) > 1e-6]
        if bad:
            diff.append(dict(entry_kst=kst(t), fields=bad, mine=[kst(p["exit"]), p["sold"], p["why"]], theirs=[kst(q.exit), q.sold, q.why]))
    rs = [r["sold"] / r["paid"] - 1 for r in a.values() if r["exit"] != INF]
    rt = [r.ret for r in b.values() if r.exit]
    return dict(mine=len(a), theirs=len(b), same=len(a.keys() & b.keys()) - sum("fields" in x for x in diff), diff=diff,
                mine_win=[sum(r > 0 for r in rs), len(rs)], theirs_win=[sum(r > 0 for r in rt), len(rt)],
                mine_cum=float(np.prod([1 + r for r in rs]) - 1), theirs_cum=float(np.prod([1 + r for r in rt]) - 1))


def main():
    ref = pd.read_csv(OUT / "results/trades.csv", float_precision="round_trip")
    res = {"data": {}, "compare": {}, "dec": {}}
    for fix in (True, False):
        raw = {}
        for s in ("SOXS", "SOXL", "SOXX"):
            d, nd, gap = tape(s, fix)
            raw[s] = d
            res["data"][s] = dict(rows=len(d), overlap=nd, overlap_gap=gap, last_kst=kst(int(d.t.iloc[-1])))
        x = M(raw["SOXX"])
        x.E = [t + MIN for t in x.T]
        for w, sym, sign in (("S", "SOXS", 1), ("L", "SOXL", -1)):
            m, ind = M(raw[sym]), indicators(raw[sym])
            chart, lag = v3(m, x, ind, sign)
            av = astra(m, ind)
            tag = w + ("" if fix else "_rawbars")
            for rule, case, got in (("v3", "chart", chart), ("v3", "lag1", lag), ("astra", "lag1", av)):
                r = ref[(ref.world == w) & (ref.rule == rule) & (ref.case == case)]
                for nm, lo in (("H2", JUL), ("Dec", DEC)):
                    res["compare"][f"{tag}/{rule}/{case}/{nm}"] = compare(got, r, lo)
            if fix:
                log = []
                vis = astra(m, ind, only_shown=True, log=log)
                res.setdefault("astra_chart_events_dec", {})[w] = [q for q in log if q[0] >= "2026-12-01"]
                tab = {}
                for nm, got in (("score_signal(trades.csv)", av), ("only_pine_LONG_label", vis)):
                    for pn, lo, hi in PER:
                        g = [q for q in got if lo <= q["entry"] < hi]
                        r = [q["sold"] / q["paid"] - 1 for q in g if q["exit"] != INF]
                        tab[f"{nm}/{pn}"] = dict(n=len(g), closed=len(r), wins=int(sum(z > 0 for z in r)), mean=float(np.mean(r)) if r else None,
                                                 cum=float(np.prod([1 + z for z in r]) - 1), hidden=sum(not q["on_chart"] for q in g),
                                                 hidden_wins=sum(not q["on_chart"] and q["sold"] > q["paid"] for q in g))
                res.setdefault("astra_visibility", {})[w] = tab
                for rule, got in (("v3", lag), ("astra", av)):
                    rows = []
                    for g in got:
                        if g["entry"] >= DEC:
                            g = dict(g, entry_kst=kst(g["entry"]), exit_kst=kst(g["exit"]))
                            if "due" in g:
                                g["due_kst"] = kst(g["due"])
                            rows.append({k: (v.item() if isinstance(v, np.generic) else v) for k, v in g.items()})
                    res["dec"][f"{w}/{rule}"] = rows
                    res["compare"][f"{w}/{rule}/lag1/H2"]["first_minute_hit"] = sum(g["first_minute_hit"] for g in got)
    (OUT / "results/verify/trades_pattern.json").write_bytes(
        (json.dumps(res, ensure_ascii=False, indent=1, default=str) + "\n").encode())
    print(res["data"])
    for w, tab in res["astra_visibility"].items():
        for k, v in tab.items():
            print(w, k, v)
        print(res["astra_chart_events_dec"][w])
    for k, v in res["compare"].items():
        print(k, {a: b for a, b in v.items() if a != "diff"})
        for q in v["diff"][:12]:
            print("    ", q)


if __name__ == "__main__":
    main()
