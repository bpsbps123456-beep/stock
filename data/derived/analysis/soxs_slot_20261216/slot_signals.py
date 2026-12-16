"""Reconstruct original chart signals through the latest two completed sessions."""

import importlib.util
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

from sealed import base, R1, MIN, END, LAST, full
from study_atr import JUL, INF, RULES


def archive():
    x = base.read(base.EXEC / "results/ledger.csv").query("scenario=='chart' and rule!='b50'")
    rows = [(r.rule, r.plan, r.exit) for r in x.itertuples()]
    v = base.read(base.OLD / "results/ledger.csv").query("window=='h2' and code=='T8a180'")
    for r in v.itertuples():
        rows.append(("v3", *(pd.Timestamp(t, tz="Asia/Seoul").value for t in (r.signal_kst, r.end_kst))))
    return sorted(rows, key=lambda x: x[1])


def load_r1(name):
    spec = importlib.util.spec_from_file_location("slot_" + name, R1 / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def red(tapes, variants=None):
    z = load_r1("market")
    with patch.dict(sys.modules, market=z):
        bt = load_r1("backtest")
    cfg = load_r1("config").BASELINE["r1"]
    frames = {}
    for sym, m in tapes.items():
        prior = z.read_minutes(sym)
        start = z.EXEC_END if sym == "SOXS" else z.SIGNAL_END
        i = m.t.searchsorted(start)
        # The original resampler sums trade counts, but its R1 inputs are OHLC only.
        tail = pd.DataFrame(
            dict(
                start=pd.to_datetime(m.t[i:], utc=True),
                open=m.o[i:],
                high=m.h[i:],
                low=m.l[i:],
                close=m.c[i:],
                volume=m.v[i:],
                trades=np.nan,
                feed="sip",
            )
        )
        tail.start = tail.start.dt.tz_convert(prior.start.dt.tz).dt.as_unit("ns")
        rows = pd.concat([prior, tail], ignore_index=True)
        rows.start = pd.to_datetime(rows.start, utc=True).dt.as_unit("ns")
        assert rows.start.is_monotonic_increasing and not rows.start.duplicated().any()
        frames[sym] = rows
    z.read_minutes = frames.__getitem__
    z.SIGNAL_END = z.EXEC_END = bt.SIGNAL_END = bt.EXEC_END = LAST

    def run():
        trades, pending = bt.simulate("r1", cfg, entries_after=JUL)
        if pending:
            trades.append(dict(pending, exit=INF, exit_px=np.nan, how="open"))
        return trades

    if variants:
        return variants(bt, run)
    return [("r1", t["entry"], t["exit"]) for t in run()]


def rest(m, x, simulate=None):
    sys.path.insert(0, str(base.PINE / "verify"))
    with patch.dict(sys.modules):
        # The chart mirror and the Astra engine have different modules named rules.
        for name in ("rules", "engine", "market", "config", "backtest"):
            sys.modules.pop(name, None)
        import soxs_rest_and_go_mirror as pine
    two, three = pine.Bucket(), pine.Bucket()
    prev = red_run = free = 0
    obs = []
    for i in range(m.t.searchsorted(JUL - 1440 * MIN), m.n):
        t = int(m.t[i])
        end = t + MIN
        vals = (m.o[i], m.h[i], m.l[i], m.c[i])
        two.feed(t, 2 * MIN, *vals)
        three.feed(t, 3 * MIN, *vals)
        red_run = 0 if m.c[i] >= m.o[i] else 1 + (red_run if t - prev <= pine.GAP else 0)
        prev = t
        if (
            red_run != 2
            or end < max(JUL, free)
            or not two.fresh(end)
            or not three.fresh(end)
            or two.rise5 is None
            or two.rise5 < 0.005
            or three.green_run < 5
        ):
            continue
        j = m.first_open(end)
        if j < 0 or not base.tradable(m.t[j]):
            continue
        at = int(m.t[j])
        cut = np.array([at - 60 * MIN, at])
        k = x.ends.searchsorted(cut, "right") - 1
        if (cut - x.ends[k] > 5 * MIN).any() or x.c[k[1]] >= x.c[k[0]]:
            continue
        until = int(m.closes[m.closes.searchsorted(at, "right") + 1])
        # Original chart can fill in the entry minute. Lagged trading starts protection later.
        if simulate is not None:
            trade = simulate(m, base.Signal(-1, "v3", end, j, until))
            obs.append(trade)
            free = trade.exit + int(trade.why == "close")
            continue
        if m.l[j] <= 0.92 * m.o[j] or m.h[j] >= m.o[j] * 1.02 * 1.0002:
            expires, close = at + MIN, False
        else:
            deal = base.simulate(m, base.Signal(-1, "v3", end, j, until), "base")
            expires, close = deal.exit, deal.why == "close"
        obs.append(("v3", end, expires))
        free = expires + int(close)
    return obs


def session_signals(m, soxl, simulate=None):
    days, gaps, lows = [], [], []
    prior = []
    start = m.opens.searchsorted(JUL) - 8
    free = 0
    for j in range(start, m.opens.searchsorted(LAST)):
        t, end = int(m.opens[j]), int(m.closes[j])
        if t >= JUL:
            # 08:59 SOXL minute vs last minute of the previous regular session.
            # The SOXS alert is displayed at the end of 09:00.
            judge = t - 30 * MIN
            ix = soxl.ends.searchsorted([m.closes[j - 1], judge, judge + MIN])
            if (
                np.array_equal(soxl.ends[ix], [m.closes[j - 1], judge, judge + MIN])
                and (soxl.v[ix] > 0).all()
                and soxl.c[ix[1]] / soxl.c[ix[0]] - 1 >= 0.03 - 1e-12
            ):
                gaps.append(("gap", judge + MIN, t + 15 * MIN))
            if end - t != 390 * MIN:
                continue
            if prior[-1] > np.mean(prior[-5:]):
                days.append(("day", t, end))
            a, b = m.t.searchsorted([t, end])
            valid = m.t[a:b] < t + 120 * MIN
            # Lowest price has to originate during the first 120 minutes.
            run = np.minimum.accumulate(m.l[a:b])
            trigger = np.flatnonzero(
                (m.c[a:b] >= 1.07 * run)
                & (run == np.minimum.accumulate(np.where(valid, m.l[a:b], np.inf)))
                & (m.ends[a:b] < end)
            )
            if len(trigger):
                i = int(a + trigger[0] + 1)
                ts = int(m.t[i])
                if ts >= free and ts < end:
                    until = int(m.closes[j + 1])
                    if simulate is not None:
                        trade = simulate(m, base.Signal(-1, "low", ts, i, until))
                        lows.append(trade)
                        free = trade.exit
                        prior.append(m.auction_px(end))
                        continue
                    p = m.o[i]
                    if m.l[i] <= p * 0.9 or m.h[i] >= p * 1.02:
                        free = ts + MIN
                    else:
                        free = base.simulate(m, base.Signal(-1, "low", ts, i, until), "base").exit
                    lows.append(("low", ts, free))
        if end - t == 390 * MIN:
            prior.append(m.auction_px(end))
    return {"day": days, "gap": gaps, "low": lows}


def expanded(m):
    x, soxl = full("SOXX"), full("SOXL")
    old = archive()
    streams = {
        "r1": red({"SOXX": x, "SOXL": soxl, "SOXS": m}),
        "v3": rest(m, x),
        **session_signals(m, soxl),
    }
    checks = {}
    more = []
    for r in RULES:
        orig = {p: e for k, p, e in old if k == r}
        got = {p: e for k, p, e in streams[r] if p < END}
        fresh = [row for row in streams[r] if row[1] >= END]
        diff = sorted(orig.keys() ^ got.keys())
        mismatch = [p for p in orig.keys() & got.keys() if orig[p] != got[p] and orig[p] < END]
        checks[r] = dict(
            archived=len(orig), new=len(fresh), old_signal_diff=len(diff), old_exit_diff=len(mismatch)
        )
        print(
            r,
            checks[r],
            "extra",
            [(base.kst(p), base.kst(e) if e < INF else "open") for k, p, e in fresh],
            "changed",
            [(base.kst(p), p in orig) for p in diff[:6]],
            flush=True,
        )
        assert not diff and not mismatch, (r, diff, mismatch)
        more.extend(fresh)
    return old + sorted(more, key=lambda row: row[1]), checks


if __name__ == "__main__":
    import sealed

    print(sealed.lock())
    m = full("SOXS")
    base.volatility(m)
    with patch.object(base, "END", LAST):
        expanded(m)
