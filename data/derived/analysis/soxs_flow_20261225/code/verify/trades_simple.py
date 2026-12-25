"""R1·안죽었다·속지마·오늘도 간다의 lag1 거래를 분봉에서 따로 만들어 trades.csv와 견준다.
engine.py와 기존 연구 모듈은 import하지 않는다. 사용: py -B trades_simple.py
"""
import bisect
import json
from pathlib import Path

import exchange_calendars as xc
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2]
A = OUT.parent
ET = "America/New_York"
M = 60_000_000_000
ns = lambda s: pd.Timestamp(s, tz=ET).value
JUL, NOV, END = ns("2026-07-01"), ns("2026-10-31 20:00"), ns("2026-12-24 17:00")
SIP_NIGHT = ns("2026-12-06 20:00")      # 이날 밤부터 SIP에 야간 봉이 있다
NATIVE_END = ns("2026-12-07 20:00")     # 기존 연구가 5분봉 원본을 쓴 끝
kst = lambda t: pd.Timestamp(int(t), tz="UTC").tz_convert("Asia/Seoul").strftime("%m-%d %H:%M") if t else ""
kwin = lambda t: (int(t) // M + 540) % 1440 >= 480      # 한국 08:00~23:59

cal = xc.get_calendar("XNYS").schedule.loc["2025-01-02":"2026-12-31"]
OP = [int(x) for x in pd.DatetimeIndex(cal.open).as_unit("ns").asi8]
CL = [int(x) for x in pd.DatetimeIndex(cal.close).as_unit("ns").asi8]
FULL = [c - o == 390 * M for o, c in zip(OP, CL)]


def raw(sym):
    ps = [pd.read_parquet(A / f"soxs_minute_run_20261211/cache/m1_{sym}.parquet")]
    if sym == "SOXS":
        ps.append(pd.read_parquet(A / "soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet"))
    d = pd.concat(ps)
    a = pd.DataFrame(dict(t=pd.DatetimeIndex(d.start).as_unit("ns").asi8, o=d.open.values, h=d.high.values,
                          l=d.low.values, c=d.close.values, v=d.volume.values, feed=d.feed.values))
    rp = lambda f: pd.read_csv(f, float_precision="round_trip")
    s = rp(A / "astra_20261214/sip.csv").query("symbol==@sym")
    b = pd.DataFrame(dict(t=pd.to_datetime(s.start, utc=True).dt.as_unit("ns").astype("int64").values, o=s.open.values,
                          h=s.high.values, l=s.low.values, c=s.close.values, v=s.volume.values, feed="sip"))
    if sym == "SOXS":
        names = ("before_open open_prices finish_prices carry_prices_12 carry_prices_14 carry_prices_17 "
                 "carry_prices_20 carry_prices_2330 carry_prices_06").split()
        x = pd.concat([rp(A / f"astra_daily_20261214/{n}.csv") for n in names]
                      + [rp(A / "astra_vol_20261216/dec15_close.csv")])
    else:
        x = rp(A / "soxs_slot_20261216/tail.csv").query("symbol==@sym")
    y = rp(OUT / "tail.csv").query("symbol==@sym")
    y = y[y.t > x.t.max()]
    c = pd.concat([z[list("tohlcv")] for z in (x, y)]).assign(feed="sip")
    d = pd.concat([a, b, c], ignore_index=True).drop_duplicates("t", keep="last").sort_values("t", ignore_index=True)
    w = pd.DatetimeIndex(d.t, tz="UTC").tz_convert(ET)
    d["wall"] = w.hour * 60 + w.minute
    return d


class Tape:
    """분봉. 12/6 전의 SIP 04:00 봉은 야간 체결이 늦게 보고된 봉이라 시가를 고치고 진입에 쓰지 않는다."""

    def __init__(s, d):
        s.t = d.t.tolist()
        s.o, s.h, s.l, s.c, s.v = (d[k].astype(float).tolist() for k in "ohlcv")
        s.bad = set()
        for i in np.flatnonzero((d.wall == 240) & (d.feed == "sip") & (d.t < SIP_NIGHT)):
            if i == 0:
                continue
            if s.t[i] - s.t[i - 1] <= 30 * M:
                s.o[i] = s.c[i - 1]
            s.h[i], s.l[i] = max(s.o[i], s.c[i]), min(s.o[i], s.c[i])
            s.bad.add(int(i))

    def at(s, t):
        i = bisect.bisect_left(s.t, t)
        return i if i < len(s.t) and s.t[i] == t else None

    def closing(s, t):          # 정규장 종가: 마감 시각 봉의 시가, 없으면 직전 종가
        i = bisect.bisect_left(s.t, t)
        return s.o[i] if i < len(s.t) and s.t[i] == t else s.c[i - 1]

    def last(s, t):             # t까지 끝난 마지막 봉의 종가
        return s.c[bisect.bisect_right(s.t, t - M) - 1]

    def enter(s, t):            # t부터 5분 안의 첫 봉
        i = bisect.bisect_left(s.t, t)
        while i < len(s.t) and i in s.bad:
            i += 1
        return i if i < len(s.t) and s.t[i] < t + 5 * M else None


RULE = dict(r1=(.05, .05, 1.0002, False, 5), low=(.02, .10, 1.0, True, 1))


def closing_after(t, n):        # t 뒤 n번째(0부터) 정규장 마감
    return CL[bisect.bisect_right(CL, t) + n]


def regular(t):
    i = bisect.bisect_right(OP, t) - 1
    return OP[i] <= t < CL[i]


def ride(m, rule, i, watch_from):
    """i봉 시가에 사서 손절·목표·다음 거래일 종가. (청산, 가격, 사유); 미청산은 (0, nan, open)."""
    tp, sl, slip, rth, _ = RULE[rule]
    p, due = m.o[i], closing_after(m.t[i], 1)
    j = bisect.bisect_left(m.t, watch_from)
    while j < len(m.t) and m.t[j] < due:
        o, h, l, end, ok = m.o[j], m.h[j], m.l[j], m.t[j] + M, True
        if rth and not regular(m.t[j]):
            ok = m.t[j] in CLSET            # 종가 경매 봉은 시가 한 점만 본다
            h = l = o
            end = m.t[j]
        if ok:
            if l <= p * (1 - sl):
                return end, min(o, p * (1 - sl)), "stop"
            if h >= p * (1 + tp) * slip:
                return end, max(o, p * (1 + tp)), "target"
        j += 1
    return (due, m.closing(due), "close") if due < END else (0, np.nan, "open")


CLSET = set(CL)


def lagged(m, rule, chart):
    """화면 거래(진입, 청산) 목록 → 1분 뒤 첫 봉 시가 체결, 자기 자리가 비었을 때만."""
    out, free = [], JUL
    for plan, gone in chart:
        if not kwin(plan):
            continue
        i = m.enter(plan + M)
        if i is None or not kwin(m.t[i]) or (gone and m.t[i] >= gone):
            continue
        if plan < free:
            continue
        t = m.t[i]
        if rule in RULE:
            x, px, why = ride(m, rule, i, t + RULE[rule][4] * M)
        elif rule == "gap":
            x = OP[bisect.bisect_left(OP, t)] + 15 * M
            px, why = m.last(x), "time"
        else:
            x = closing_after(t, 0)
            px, why = m.closing(x), "close"
        out.append((plan, t, x, m.o[i], px, why))
        free = x if x else 2 ** 62
    return out


# ───────── 신호 ─────────
def low_chart(m):
    out, free = [], 0
    for k, (a, z) in enumerate(zip(OP, CL)):
        if a < JUL or a >= END or not FULL[k]:
            continue
        lo, lo_at = np.inf, None
        i = bisect.bisect_left(m.t, a)
        while m.t[i] < z:
            if m.l[i] < lo:
                lo, lo_at = m.l[i], m.t[i]
            if lo_at >= a + 120 * M:
                break                       # 저점이 120분 밖에서 새로 났으면 그날은 끝
            if m.c[i] >= 1.07 * lo and m.t[i] + M < z:
                j = i + 1
                t = m.t[j]
                if t >= free and t < z:
                    x, _, _ = ride(m, "low", j, t)      # 화면은 진입 봉부터 본다
                    out.append((t, x))
                    free = x if x else 2 ** 62
                break
            i += 1
    return out


def gap_chart(src):
    out = []
    for k, a in enumerate(OP):
        if a < JUL or a >= END:
            continue
        p, j, e = (src.at(t) for t in (CL[k - 1] - M, a - 31 * M, a - 30 * M))
        if None not in (p, j, e) and min(src.v[p], src.v[j], src.v[e]) > 0 and src.c[j] / src.c[p] - 1 >= .03 - 1e-12:
            out.append((a - 29 * M, a + 15 * M))
    return out


def day_chart(m, start="2026-06-15"):
    out, hist = [], []
    for k, (a, z) in enumerate(zip(OP, CL)):
        if a < ns(start) or a >= END or not FULL[k]:
            continue
        if a >= JUL and hist[-1] > sum(hist[-5:]) / 5:
            out.append((a, z))
        hist.append(m.closing(z))
    return out


def five(d, sym, native):
    """5분봉. native면 기존 연구처럼 12/7 20:00까지 5분봉 원본, 아니면 모두 1분봉에서 묶는다."""
    g = d.assign(t=d.t // (5 * M) * 5 * M).groupby("t").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"),
                                                             c=("c", "last")).reset_index()
    if native:
        R = A / "red_run_short_20261207/cache"
        q = pd.concat([pd.read_parquet(R / f"{f}_5Min{s}.parquet") for s in ("", "_live") for f in ("sip", "boats")])
        q = q[q.symbol == sym]
        n = pd.DataFrame(dict(t=pd.DatetimeIndex(q.start).as_unit("ns").asi8, o=q.open.values, h=q.high.values,
                              l=q.low.values, c=q.close.values)).drop_duplicates("t", keep="last")
        g = pd.concat([n[n.t < NATIVE_END], g[g.t >= NATIVE_END]]).sort_values("t", ignore_index=True)
    w = pd.DatetimeIndex(g.t, tz="UTC").tz_convert(ET)
    # 거래일(전날 20:00~)이 휴장이면 뺀다
    day = (w + pd.Timedelta(hours=4)).normalize().tz_localize(None)
    keep = day.isin(cal.index)
    g, w = g[keep].reset_index(drop=True), w[keep]
    g["wall"] = w.hour * 60 + w.minute
    return g


def fix4(g, on_until=2 ** 62):
    o, h, l, c, t, w = (g[k].tolist() for k in ("o", "h", "l", "c", "t", "wall"))
    for i in range(1, len(t)):
        if w[i] == 240 and t[i] < on_until:
            o[i] = c[i - 1] if t[i] - t[i - 1] <= 480 * M else c[i]
            h[i], l[i] = max(o[i], c[i]), min(o[i], c[i])
    return t, o, h, l, c, w


def premise(soxx_minutes, yahoo=True, auction=False, inverse=False):
    """SOXX 정규장 종가와 EMA20. (알 수 있는 시각, 종가, EMA)"""
    known, px = [], []
    if yahoo:
        y = pd.read_parquet(A / "red_run_short_20261207/cache/daily_yf.parquet")["SOXX"].dropna()
        ends = {d.date(): c for d, c in zip(cal.index, CL)}
        for d, p in y.items():
            d = pd.Timestamp(d).date()
            known.append(ends.get(d, ns(f"{d} 16:00")))
            px.append(float(p))
    t, c, op = (soxx_minutes[z].tolist() for z in "tco")
    for z in CL:
        if z < END and z > (known[-1] if known else 0) and z > t[0]:
            known.append(z)
            q = bisect.bisect_left(t, z)
            px.append(op[q] if auction and q < len(t) and t[q] == z else c[q - 1])
    if inverse:                 # 거울을 1/가격 그대로 EMA에 넣었을 때. 부호를 가격 쪽으로 되돌려 준다
        px = [-1 / p for p in px]
    e, k = [px[0]], 2 / 21
    for p in px[1:]:
        e.append(e[-1] + k * (p - e[-1]))
    return known, px, e


def r1_chart(src5, own5, prem, below, on_until=2 ** 62):
    t, o, _, _, c, w = fix4(src5, on_until)
    known, px, ema = prem
    sigs, run, i = [], 0, 0
    while i < len(t):
        a = t[i] - w[i] % 40 * M
        j = i
        while j < len(t) and t[j] - w[j] % 40 * M == a:
            j += 1
        run = run + 1 if c[j - 1] < o[i] else 0
        s = a + 40 * M
        if run == 2 and JUL <= s < END:
            q = bisect.bisect_right(known, s) - 1
            if (px[q] < ema[q]) == below:
                sigs.append(s)
        i = j
    t, o, h, l, c, w = fix4(own5, on_until)
    out, free = [], 0
    for s in sigs:
        j = bisect.bisect_left(t, s)
        if j < len(t) and w[j] == 240:
            j += 1
        if j >= len(t) or t[j] - s > 15 * M or not (kwin(s) and kwin(t[j])) or s < free:
            continue
        p, due, x = o[j], closing_after(t[j] + 5 * M - 1, 1), 0
        i = j + 1
        while i < len(t) and t[i] < due:
            if l[i] <= p * .95 or h[i] >= p * 1.05 * 1.0002:
                x = t[i] + 5 * M
                break
            i += 1
        if not x and due < END:
            x = due
        out.append((t[j], x))
        if not x:
            break
        free = x
    return out


# ───────── 대조 ─────────
def against(mine, theirs, m):
    a = {x[1]: x for x in mine}
    b = {int(r.entry): r for r in theirs.itertuples()}
    diffs = []
    for e in sorted(a.keys() | b.keys()):
        if e not in b or e not in a:
            diffs.append(dict(entry=kst(e), only="mine" if e in a else "theirs",
                              row=[str(z) for z in a[e]] if e in a else [str(b[e].paid), kst(b[e].exit), b[e].why]))
            continue
        p, t, x, paid, sold, why = a[e]
        r = b[e]
        sold = m.c[-1] if not x else sold
        if p != r.plan or x != r.exit or why != r.why or abs(paid / r.paid - 1) > 1e-9 or abs(sold / r.sold - 1) > 1e-9 \
                or abs(sold / paid - 1 - r.ret) > 1e-9:
            diffs.append(dict(entry=kst(e), mine=[kst(x), paid, sold, why], theirs=[kst(r.exit), r.paid, r.sold, r.why]))
    return dict(mine=len(a), theirs=len(b), same=len(a.keys() & b.keys()) - sum("only" not in d for d in diffs), diffs=diffs)


def stats(mine, m):
    r = [(m.c[-1] if not x else s) / p - 1 for _, _, x, p, s, _ in mine]
    done = [q for q, z in zip(r, mine) if z[2]]
    return dict(n=len(r), win=round(100 * float(np.mean([q > 0 for q in done])), 2) if done else None,
                cum=round(100 * float(np.prod([1 + q for q in r]) - 1), 3), mean=round(100 * float(np.mean(r)), 3) if r else None)


def main():
    R = {s: raw(s) for s in ("SOXS", "SOXL", "SOXX")}
    T = {s: Tape(d) for s, d in R.items()}
    F = {(s, n): five(R[s], s, n) for s in ("SOXS", "SOXL") for n in (True, False)}
    P = premise(R["SOXX"])
    P1 = premise(R["SOXX"], yahoo=False)
    P2 = premise(R["SOXX"], auction=True)
    P3 = premise(R["SOXX"], inverse=True)
    book = pd.read_csv(OUT / "results/trades.csv", float_precision="round_trip").query("case=='lag1'")
    res = {"compare": {}, "h2": {}, "stats_nov": {}, "stats_dec": {}, "alt": {}, "mirror": {}}
    for w, own, src in (("S", "SOXS", "SOXL"), ("L", "SOXL", "SOXS")):
        m, x = T[own], T[src]
        chart = dict(r1=r1_chart(F[src, True], F[own, True], P, w == "S"), low=low_chart(m), gap=gap_chart(x), day=day_chart(m))
        for r, ch in chart.items():
            mine = lagged(m, r, ch)
            th = book[(book.world == w) & (book.rule == r)]
            late = [q for q in mine if q[1] >= NOV]
            res["compare"][f"{w} {r}"] = against(late, th[th.entry >= NOV], m)
            res["h2"][f"{w} {r}"] = against(mine, th, m)
            res["stats_nov"][f"{w} {r}"] = stats(late, m)
            res["stats_dec"][f"{w} {r}"] = stats([q for q in mine if q[1] >= ns("2026-11-30 20:00")], m)
        th = book[(book.world == w) & (book.rule == "r1") & (book.entry >= NOV)]
        # 다른 읽기: 1분봉으로만 묶은 5분봉, 04:00 처리를 12/6에서 끊기, EMA를 분봉만으로
        for name, arg in dict(
                five_from_m1=(F[src, False], F[own, False], P, w == "S"),
                fix4_until_1206=(F[src, True], F[own, True], P, w == "S", SIP_NIGHT),
                ema_from_m1=(F[src, True], F[own, True], P1, w == "S"),
                ema_auction_close=(F[src, True], F[own, True], P2, w == "S"),
                ema_of_inverse=(F[src, True], F[own, True], P3, w == "S")).items():
            alt = [q for q in lagged(m, "r1", r1_chart(*arg)) if q[1] >= NOV]
            res["alt"][f"{w} r1 {name}"] = dict(against(alt, th, m), stats=stats(alt, m))
        # 진입 직후 보호가 빠진 구간(R1 5분, 안죽었다 1분)을 진입 봉부터 지켜보면
        keep = dict(RULE)
        for r, ch in (("r1", chart["r1"]), ("low", chart["low"])):
            RULE[r] = keep[r][:4] + (0,)
            alt = [q for q in lagged(m, r, ch) if q[1] >= NOV]
            t2 = book[(book.world == w) & (book.rule == r) & (book.entry >= NOV)]
            res["alt"][f"{w} {r} watch_from_entry"] = dict(against(alt, t2, m), stats=stats(alt, m))
        RULE.update(keep)
        # 거울을 빠뜨렸다면 나왔을 건수
        if w == "L":
            wrong = {
                "r1 SOXX 조건을 안 뒤집음": ("r1", r1_chart(F[src, True], F[own, True], P, True)),
                "r1 음봉을 SOXL에서 셈": ("r1", r1_chart(F[own, True], F[own, True], P, False)),
                "gap SOXL 갭을 씀": ("gap", gap_chart(m)),
                "day SOXS 5일 평균을 씀": ("day", day_chart(x)),
                "low SOXS 저점을 씀": ("low", low_chart(x))}
            for k, (r, ch) in wrong.items():
                q = [z for z in lagged(m, r, ch) if z[1] >= NOV]
                c = against(q, book[(book.world == w) & (book.rule == r) & (book.entry >= NOV)], m)
                res["mirror"][k] = {z: c[z] for z in ("mine", "theirs", "same")}
    k, p, e = P
    res["premise"] = [[pd.Timestamp(a, tz="UTC").strftime("%m-%d"), round(b, 4), round(c, 4), round(100 * (b / c - 1), 3)]
                      for a, b, c in zip(k, p, e) if a >= NOV]
    res["premise_flips"] = {n: [pd.Timestamp(a, tz="UTC").strftime("%m-%d") for a, b, c, b2, c2 in zip(k, p, e, q[1], q[2])
                                if a >= JUL and (b < c) != (b2 < c2)] for n, q in dict(auction=P2, inverse=P3).items()}
    f = F["SOXL", True]
    i = np.flatnonzero((f.wall == 240) & (f.t >= SIP_NIGHT))
    res["fix4_after_1206_soxl"] = [[kst(f.t[j]), float(f.o[j]), float(f.c[j - 1]), int((f.t[j] - f.t[j - 1]) // M)] for j in i]
    (OUT / "results/verify/trades_simple.json").write_bytes((json.dumps(res, ensure_ascii=False, indent=1) + "\n").encode())
    for a in ("compare", "h2", "alt"):
        for k, v in res[a].items():
            print(a, k, v["mine"], v["theirs"], v["same"], v["diffs"][:4])
    print(res["stats_nov"], res["stats_dec"], res["mirror"], sep="\n")
    print(res["premise_flips"], [(kst(a), b, c) for a, b, c in zip(*P2) if a >= ns("2026-12-15")])
    print(res["premise"], res["fix4_after_1206_soxl"], sep="\n")


if __name__ == "__main__":
    main()
