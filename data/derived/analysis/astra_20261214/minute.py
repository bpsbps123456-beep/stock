"""Use the earlier one-minute mark, execution calendar, and compound-return convention."""

from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
A = HERE.parent
PREV = A / "soxs_execution_20261212"
sys.path.insert(0, str(PREV))
import sources as s
from sources import JUL, OCT, MIN, END, INF, MONTHS, WINDOWS, tradable, kst
from account import numbers, interval
from replay import Trade
from signals import features, signals, protection

FRAMES = [15, 1, 5, 60]
CAND = [f"{tf}m_{rule}" for tf in FRAMES for rule in ("70", "65", "75", "70up")]
OTHER = ["15m_ema", "15m_original", "15m_late", "1m_equal", "5m_equal", "60m_equal"]
CASES = ["lag1", "regular"]


def tape(sym):
    with TemporaryDirectory() as name:
        tmp = Path(name)
        shutil.copyfile(HERE / "sip.csv", tmp / "sip.csv")
        s.src.fetch(tmp)
        paths = [A / f"soxs_minute_run_20261211/cache/m1_{sym}.parquet"]
        if sym == "SOXS":
            paths.append(A / "soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet")
        for p in paths:
            dst = tmp / p.relative_to(s.ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dst)
        cal = pd.read_csv(HERE / "xnys.csv", index_col=0, parse_dates=["open", "close"])
        m = s.Tape(sym, tmp, cal)
        raw = s.read_minutes(sym, tmp)
        assert np.array_equal(m.t, raw.start.dt.as_unit("ns").astype("int64"))
        m.v = raw.volume.to_numpy()
    # Execute a pending opposite signal on the next available KST minute.
    m.available = np.flatnonzero(tradable(m.t) & m.ok)
    return m


def bars(m, tf):
    # Fixed wall-clock blocks in New York. DST changes on closed weekends.
    take = m.t >= s.stamp("04-01")
    x = pd.DataFrame({k: getattr(m, k)[take] for k in "ohlcv"}, index=m.t[take])
    wall = m.wall[take].astype("int64")

    def group(n):
        end = x.index.values + (n - wall % n) * MIN
        g = x.groupby(end, sort=True).agg(dict(o="first", h="max", l="min", c="last", v="sum"))
        return g

    high = group(240)
    prior = np.sign(high.c - high.c.ewm(span=50, adjust=False).mean())
    low = group(tf)
    low["bias"] = (
        prior.reindex(low.index - tf * MIN, method="ffill").fillna(0).to_numpy().astype(int)
    )
    return low


def prepare(m, z, key):
    buy, sell = signals(z, key if key in ("65", "75", "70up", "ema") else "70")
    long = z[buy & (z.index >= JUL) & (z.index < END)]
    short = z.index[sell].values
    events = []
    for t, price, atr in zip(long.index, long.close, long.atr):
        if not tradable(t):
            continue
        i = m.first_open(t + MIN)
        if i < 0 or not tradable(m.t[i]):
            continue
        x = short.searchsorted(t, side="right")
        opp = short[x] if x < len(short) else INF
        if m.t[i] >= opp:
            continue
        q = m.available.searchsorted(m.t.searchsorted(opp + MIN if opp < END else END))
        j = m.available[q] if q < len(m.available) else m.n
        anchor = price if key == "original" else m.o[i]
        stop, goal = anchor - 1.5 * atr, anchor + 4.5 * atr
        if stop < m.o[i] < goal:
            events.append((t, i, j, stop, goal))
    return events


def fill(m, events, name, regular):
    trades = []
    for t, i, j, stop, goal in events:
        if trades and t < trades[-1].exit:
            continue
        a = i + 1
        # Guard against missing minutes. No stop or target on the entry minute.
        if name == "15m_late":
            a = m.t.searchsorted(m.t[i] + 5 * MIN)
        sl = slice(a, j)
        high, low = m.h[sl], m.l[sl]
        if regular:
            high = np.where(m.rth[sl], high, np.where(m.auction[sl], m.o[sl], -np.inf))
            low = np.where(m.rth[sl], low, np.where(m.auction[sl], m.o[sl], np.inf))
        hits = np.flatnonzero((high >= goal * 1.0002) | (low <= stop))
        tie = False
        if len(hits):
            r = hits[0]
            k = a + r
            end = m.t[k] + (0 if regular and m.auction[k] else MIN)
            tie = bool(low[r] <= stop and high[r] >= goal * 1.0002)
            px, why = protection(m.o[k], high[r], low[r], stop, goal, 0.0002)
        elif j < m.n:
            end, px, why = m.t[j], m.o[j], "opposite"
        else:
            end, px, why = INF, np.nan, "open"
        trades.append(Trade(len(trades), name, t, m.t[i], end, m.o[i], px, why, tie))
    return trades


def choose(pool, m, start, end):
    # As of the boundary: open positions marked at the last known price.
    def prior(name):
        xs = interval(pool[name], start, end)
        return np.prod([1 + x.ret(m, end) for x in xs])

    return max(CAND, key=prior)


def references(m):
    ledger = pd.read_csv(PREV / "results/ledger.csv", float_precision="round_trip")
    scores = pd.read_csv(PREV / "results/execution.csv")
    result = {}
    for case in CASES:
        result[case] = {}
        for key in s.RULES:
            df = ledger[(ledger.scenario == case) & (ledger.rule == key)]
            xs = [
                Trade(r.id, key, r.plan, r.entry, r.exit, r.entry_px, r.exit_px, r.reason, r.tie)
                for r in df.itertuples()
            ]
            result[case][key] = xs
            for win in ("h2", "q3", "q4", "nov", "recent"):
                a, b = WINDOWS[win]
                row = numbers(interval(xs, a, b), m, a, b)
                src = scores[
                    (scores.scenario == case) & (scores.rule == key) & (scores.window == win)
                ].iloc[0]
                np.testing.assert_allclose(
                    [row["n"], row["cum"], row["mdd"]], [src.n, src.cum, src.mdd], atol=1e-8
                )
    return result


def common_exits(m, refs):
    """Diagnostic: replay only previously available entry alerts with identical 15m ATR exits."""
    z = features(bars(m, 15))
    _, sell = signals(z, "70")
    short = z.index[sell].values
    for key, xs in refs.items():
        events = []
        for x in xs:
            i = m.t.searchsorted(x.entry)
            assert m.t[i] == x.entry and abs(x.paid - m.o[i]) < 1e-6
            t = x.plan
            atr = z.atr.iloc[z.index.searchsorted(t, side="right") - 1]
            k = short.searchsorted(t, side="right")
            opp = short[k] if k < len(short) else INF
            if x.entry >= opp:
                continue
            q = m.available.searchsorted(m.t.searchsorted(opp + MIN if opp < END else END))
            j = m.available[q] if q < len(m.available) else m.n
            events.append((t, i, j, x.paid - 1.5 * atr, x.paid + 4.5 * atr))
        yield "atr_" + key, fill(m, events, "atr_" + key, False)


def simulation(m):
    pool = {case: {} for case in CASES}
    for tf in FRAMES:
        b = bars(m, tf)
        z = features(b)
        for name in CAND + OTHER:
            if not name.startswith(f"{tf}m_"):
                continue
            key = name.split("_")[1]
            data = features(b, 15 / tf) if key == "equal" else z
            e = prepare(m, data, key)
            for case in CASES:
                pool[case][name] = fill(m, e, name, case == "regular")
    return pool


def study():
    summary, ledger = [], []
    marks = {}
    days = pd.read_csv(A / "defense_h2_20261212/market.csv").day.iloc[-115:]
    ends = pd.DatetimeIndex(days + " 20:00", tz=s.ET).as_unit("ns").asi8
    assert ends[-1] == END and days.iloc[0] == "2026-07-01"
    for sym in ("SOXS", "SOXL"):
        m = tape(sym)
        pool = simulation(m)
        if sym == "SOXS":
            ref = references(m)
        for case, book in pool.items():
            best = choose(book, m, JUL, OCT)
            book["fixed"] = interval(book[best], OCT, END)
            picks = []
            moving = []
            for i in (3, 4, 5):
                a, b = MONTHS[i : i + 2]
                pick = choose(book, m, MONTHS[i - 2], a)
                picks.append(pick)
                for x in interval(book[pick], a, b):
                    if not moving or x.plan >= moving[-1].exit:
                        moving.append(x)
            book["rolling"] = moving
            if sym == "SOXS":
                if case == "lag1":
                    book.update(common_exits(m, ref[case]))
                book.update(ref[case])
            for name, trades in book.items():
                choices = {"fixed": best, "rolling": "/".join(picks)}.get(name, name)
                nav = np.ones(len(ends))
                for x in trades:
                    assert x.plan < x.entry < x.exit and tradable(x.entry)
                    lo, hi = ends.searchsorted([x.entry, x.exit])
                    if hi > lo:
                        nav[lo:hi] *= m.mark(ends[lo:hi]) / x.paid
                    nav[hi:] *= x.sold / x.paid
                    ledger.append(
                        (
                            sym,
                            case,
                            name,
                            x.rule,
                            kst(x.plan),
                            kst(x.entry),
                            kst(x.exit),
                            x.paid,
                            x.sold,
                            x.why,
                            x.ret(m),
                            x.tie,
                        )
                    )
                assert abs(nav[-1] - np.prod([1 + x.ret(m) for x in trades])) < 1e-8
                marks[sym + "_" + case + "_" + name] = nav / np.r_[1, nav[:-1]] - 1
                for win in ("h2", "q3", "q4", "nov", "recent", "m10", "m11", "m12"):
                    if name in ("rolling", "fixed") and win in ("h2", "q3"):
                        continue
                    a, b = WINDOWS[win]
                    stats = numbers(interval(trades, a, b), m, a, b)
                    summary.append(
                        dict(sym=sym, case=case, rule=name, window=win, choices=choices, **stats)
                    )
    return {
        "minute_daily": pd.DataFrame(marks, index=days).reset_index(),
        "minute_summary": pd.DataFrame(summary),
        "minute_trades": pd.DataFrame(
            ledger,
            columns="sym case model rule plan_kst entry_kst exit_kst paid sold reason ret tie".split(),
        ),
    }
