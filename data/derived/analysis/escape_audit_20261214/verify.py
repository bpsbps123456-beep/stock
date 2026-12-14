"""Independent recursions and end-to-end accounting checks, with Pine session-boundary diagnostics."""
from math import isclose
import numpy as np
import pandas as pd

from accounts import PERIODS, EPS
from signals import calendar
from sources import PINE, RAW, BARS, ET, START, END


def pine_contract():
    text = PINE.read_text(encoding="utf8")
    fields = ["lenA     = input.int(10,", "lenB     = input.int(20,", "bandPct  = input.float(0.0,",
              "warnLen  = input.int(100,", "warnLvl > wLine", "lowR <= warnLvl",
              "timeframe.in_seconds() < 300", "not use0 and doneTd(d1t)", "time >= closeOfTd(td)",
              "execBar  = regBar and (newDay or not regBar[1])", "if regBar\n    lowR  := low",
              "bool  live      = not isInverse", "bIn < bOut", "20261127"]
    for part in fields:
        assert part in text, part
    return len(fields)


def verify_daily(src, ref):
    # Compute today's state using the previous (published) threshold, independent of the EWM vectorization.
    state, m10, m20, one = 1, None, None, 1
    rec = []
    for d, c in zip(src.date, src.c):
        if m10 is None:
            m10, m20 = c, c
        red, green = min(m10, m20), max(m10, m20)
        old = state
        state = 0 if c < red else 1 if c > green else old
        if d >= pd.Timestamp(START):
            rec.append((old, state, red, green, one))
        one = int(c > m20) if c != m20 else one
        m10 += (c-m10) * 2/11
        m20 += (c-m20) * 2/21
    np.testing.assert_allclose(rec, ref[["pos","after","red","green","single"]].to_numpy(float),
                               atol=1e-8, rtol=1e-12)


def intraday_clock(raw, cal):
    # Independent streaming version of wPend / wDayEnd on a 5-minute chart.
    # If the last 5m of the previous session is absent, the first 5m may see a stale threshold.
    clock = raw.index.tz_convert(ET)
    ymd = clock.tz_localize(None).normalize()
    d = ymd.asi8
    ends = pd.Series(ymd).map(cal.close).to_numpy()
    minutes = np.asarray(clock.hour*60 + clock.minute)
    sel = (minutes >= 570) & (minutes < ends)
    times, end, m = d[sel], ends[sel], minutes[sel]
    c, lo = raw.Close.to_numpy()[sel], raw.Low.to_numpy()[sel]
    sessions = np.r_[0, np.flatnonzero(np.diff(times)) + 1, len(c)]
    ema, today, pending, done = np.nan, np.nan, None, False
    rows = []
    def push(last, value):
        return value if np.isnan(last) else last + (value-last)*2/101
    for a,b in zip(sessions[:-1], sessions[1:]):
        first_level = ema if done else today
        if pending is not None:
            ema = push(ema, pending)
        today, slot, pending, done = ema, 0, None, False
        for i in range(a, b):
            curr = (m[i] - 570)//40
            if curr != slot and pending is not None:
                ema = push(ema, pending)
            slot, pending = curr, c[i]
            done = m[i] + 5 >= end[i]
            if done or (m[i]+5-570) % 40 == 0:
                ema = push(ema, pending)
                pending = None
        rows.append((pd.Timestamp(int(times[a]), unit=ymd.unit),
                     today, first_level, lo[a], np.min(lo[a+1:b]) if b-a > 1 else np.inf))
    return pd.DataFrame(rows, columns=["date","line","at_open","low_first","low_rest"]).set_index("date")


def check_warnings(g, path, cal):
    raw = pd.read_parquet(path, columns=["Close", "Low"])
    check = intraday_clock(raw, cal).reindex(g.date)
    orange = check.line.to_numpy()
    np.testing.assert_allclose(orange, g.orange.to_numpy(), rtol=1e-12, atol=1e-8)
    red, held = g.red.to_numpy(), g.pos.eq(1).to_numpy()
    first, last = check.low_first.to_numpy(), check.low_rest.to_numpy()
    # Separate intended prior-session line from the literal first-bar variable.
    want = held & (orange > red) & (np.minimum(first, last) <= orange)
    np.testing.assert_array_equal(want, g.warn.to_numpy())
    opening = check.at_open.to_numpy()
    literal = held & (((opening > red) & (first <= opening)) | ((orange > red) & (last <= orange)))
    return literal, ~np.isclose(orange, opening, rtol=0, atol=1e-8, equal_nan=True)


def price_check(stock, ts, table, key="base", column="pos", fill="o"):
    rec = table.loc[stock]
    equity, peak, dd, lowdd = 1., 1., 0., 0.
    next_price = np.r_[ts[fill].to_numpy()[1:], ts.c.iloc[-1]]
    o, c, l, p = [ts[k].to_numpy() for k in (fill, "c", "l", column)]
    if fill != "o":
        o = np.where(np.diff(p, prepend=p[0]) != 0, o, ts.o.to_numpy())
        if not np.all(np.isfinite(o)):
            assert pd.isna(rec[key+"_ret"])
            return
        next_price = np.r_[o[1:], c[-1]]
    for i, active in enumerate(p):
        close = equity * c[i]/o[i] if active else equity
        trough = equity * l[i]/o[i] if active else equity
        lowdd = min(lowdd, trough/peak-1)
        dd = min(dd, close/peak-1)
        peak = max(peak, close)
        if active:
            equity *= next_price[i]/o[i]
    tests = dict(ret=equity-1, dd=dd)
    if fill == "o":
        tests["lowdd"] = lowdd
    for metric, result in tests.items():
        assert isclose(result, rec[key+"_"+metric], abs_tol=1e-9), (stock, key, metric, result, rec[key+"_"+metric])


def reconcile(z, per, cash, history):
    t = z.copy()
    t["always"] = 1
    cal = calendar()
    src = pd.read_parquet(RAW / "daily.parquet")
    table = {w: x.set_index("sym") for w, x in per.groupby("window")}
    issues = []
    for stock, day in t.groupby("sym"):
        verify_daily(src[src.sym == stock], day)
        literal, stale = check_warnings(day, BARS / (stock + ".parquet"), cal)
        delta = literal != day.warn.to_numpy()
        for i in np.flatnonzero(stale | delta):
            row = day.iloc[i]
            issues.append(dict(sym=stock, date=row.date, intended=row.warn, chart5=bool(literal[i]),
                               first_stale=bool(stale[i]), different=bool(delta[i])))
        for w in ("year", "h2", "q4", "nov", "since_rule"):
            x = day[day.date.between(*PERIODS[w])]
            for key, col, price in (("base","pos","o"), ("ema20","single","o"), ("hold","always","o"),
                                    ("pause","pause","o"), ("delay0935","pos","p575"), ("delay0955","pos","p595")):
                price_check(stock, x, table[w], key, col, price)
        # No closing-price signal on the currently held session can change the opening position.
        assert (day.after.to_numpy()[:-1] == day.pos.to_numpy()[1:]).all()
    j = cash.merge(per, on=["sym","window"], validate="one_to_one")
    assert len(j) == len(cash)
    np.testing.assert_allclose(j.base, j.base_ret, atol=EPS)
    np.testing.assert_allclose(j.hold, j.hold_ret, atol=EPS)
    k = history.groupby(["window","sym"]).sessions.sum()
    assert k.eq(cash.merge(per, on=["sym","window"]).set_index(["window","sym"]).n.reindex(k.index)).all()
    return pd.DataFrame(issues, columns=["sym","date","intended","chart5","first_stale","different"])
