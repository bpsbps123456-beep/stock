"""Package the offline Pine viewer and replay it against the frozen daily-volume study.

No API access. The Python unit fixtures and HTML check have no market-data dependency.
For the history checks see README.md. Large files and node_modules stay in %TEMP%.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from math import isfinite
import os
from pathlib import Path
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
PINE = HERE / "escape_reentry.pine"
PAGE = HERE / "reentry.html"
RUNNER = HERE / "replay_indicator.cjs"
WORK = Path(tempfile.gettempdir()) / "reentry_indicator_20261214"
RED, UNKNOWN, YELLOW, GREEN = -1, 0, 1, 2


def package(sync=False):
    text = PINE.read_text("utf-8")
    page = PAGE.read_text("utf-8")
    marker = '<textarea id="pine" readonly spellcheck="false" aria-label="Pine Script 원본">'
    assert page.count(marker) == 1 and page.count("</textarea>") == 1
    head, tail = page.split(marker)
    body, foot = tail.split("</textarea>")
    if sync:
        body = html.escape(text, quote=False)
        PAGE.write_text(head + marker + body + "</textarea>" + foot, encoding="utf-8", newline="\n")
    assert html.unescape(body) == text, "Copy page is stale. Run --sync."
    return len(text.splitlines())


def advance(state, close, fast, slow, volume, history, length=20, multiple=1.2):
    """A separate, sequential reference using only the previous volumes."""
    prior = history[-length:]
    known = (len(prior) == length
             and all(v is not None and isfinite(v) and v > 0 for v in [*prior, volume]))
    ratio = volume / (sum(prior) / length) if known else None
    reason = int(fast > slow) + 2 * int(known and volume >= multiple * (sum(prior) / length))
    if close < min(fast, slow):
        state = RED
    elif close > max(fast, slow):
        if reason:
            state = GREEN
        elif state != GREEN:
            state = YELLOW
    return state, ratio, reason


def candles(daily, cal):
    import pandas as pd

    def millis(k):
        local = pd.DatetimeIndex(daily.index + pd.to_timedelta(cal.loc[daily.index, k], unit="m"))
        return local.tz_localize("America/New_York").as_unit("ms").asi8.tolist()

    return [list(r) for r in zip(millis("open"), millis("close"), daily.o, daily.h,
                                daily.l, daily.c, daily.volume, strict=True)]


def replay(payload):
    """Run exactly the checked-in Pine with only diagnostic plots appended."""
    WORK.mkdir(parents=True, exist_ok=True)
    assert not WORK.resolve().is_relative_to(STUDY.parents[2])
    env = os.environ.copy()
    env["NODE_PATH"] = str(WORK / "node_modules")
    with tempfile.TemporaryDirectory(dir=WORK) as root:
        src, dest = Path(root) / "bars.json", Path(root) / "replay.json"
        src.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
        subprocess.run(["node", str(RUNNER), str(src), str(dest)], check=True, env=env)
        return json.loads(dest.read_text("utf-8"))


def trace(daily):
    """Close-time state machine independent of Pine barssince and the matrix engine."""
    import pandas as pd

    state, held_reason, event, fast, slow, history, rows = UNKNOWN, 0, None, None, None, [], []
    for day, row in daily.iterrows():
        c, vol = row.c, row.volume
        fast = c if fast is None else (2 * c + 9 * fast) / 11
        slow = c if slow is None else (2 * c + 19 * slow) / 21
        new, ratio, why = advance(state, c, fast, slow, vol, history)
        if state != new:
            event = day.value // 1_000_000
            held_reason = why
        rows.append((new, ratio, held_reason, event, min(fast, slow), max(fast, slow), row.o))
        state = new
        history.append(vol)
    z = pd.DataFrame(rows, index=daily.index, columns=["end", "ratio", "why", "signal", "red", "yellow", "o"])
    z["start"] = z.end.shift(fill_value=UNKNOWN)
    z["alert"] = z.end.where((z.end != z.start) & z.start.ne(UNKNOWN), 0)
    z["mark"] = z.alert.shift(fill_value=0)
    z["first"] = z.o.where(z.mark.ne(0))
    z[["red", "yellow"]] = z[["red", "yellow"]].shift()
    # PineTS 0.13.1 seeds its EMA with the first SMA. Keep the study's first-close
    # seed above for ALL decisions. Test both seeds for the lines in H2.
    def ts_ema(length):
        s = daily.c.astype(float)
        if len(s) < length:
            return s * float("nan")
        s.iloc[length - 1] = s.iloc[:length].mean()
        s.iloc[:length - 1] = float("nan")
        return s.ewm(span=length, adjust=False).mean().shift()

    axes = pd.concat([ts_ema(10), ts_ema(20)], axis=1)
    z["ts_red"], z["ts_yellow"] = axes.min(axis=1), axes.max(axis=1)
    return z


def verify_days(sym, actual, z):
    import numpy as np
    import pandas as pd

    keep = z.index.year == 2026
    for key in ["start", "end", "mark", "alert", "signal", "why", "ratio", "first", "red", "yellow"]:
        got = np.array(actual[key], dtype=float)
        want = z[key].to_numpy(dtype=float)
        if key in ("red", "yellow"):
            h2 = z.index >= "2026-07-01"
            np.testing.assert_allclose(got[h2], want[h2], rtol=0, atol=1e-8)
            want = z["ts_" + key].to_numpy(dtype=float)
        discrete = key in ("start", "end", "mark", "alert", "signal", "why")
        same = np.isclose(got, want, rtol=0, atol=0 if discrete else 1e-8, equal_nan=True)
        if not same[keep].all():
            i = np.flatnonzero(~same & keep)[0]
            raise AssertionError((sym, key, z.index[i], got[i], want[i]))
    if "tags" in actual:
        tags = {int(i): text for i, text, _ in actual["tags"]}
        expected = set(np.flatnonzero(keep & z.mark.ne(0).to_numpy()))
        assert expected == {i for i in tags if keep[i]}, (sym, "label dates")
        prev = None
        for i in sorted(expected):
            code = int(z.mark.iloc[i])
            prefix = {RED: "대피", YELLOW: "대피 해제", GREEN: "재매수 조건 충족"}[code]
            assert tags[i].startswith(prefix), (sym, z.index[i], tags[i])
            if code == RED and prev is not None:
                assert ("%" in tags[i]) == (prev == GREEN), (sym, z.index[i], "invalid P&L")
            prev = code
    return pd.Series(actual["start"], index=z.index)[keep]


def history(use_pine=False):
    import pandas as pd
    import numpy as np

    sys.path.insert(0, str(STUDY))
    from inputs import calendar, OUT, validate
    from additional import groups, check_inputs, SNAP
    from challenge import universe, market

    validate()
    check_inputs()
    cal = calendar()
    base, others = groups()
    good, _ = universe(pd.read_parquet(SNAP), cal, others)
    ref = market(good, cal, base)
    reference = pd.read_csv(OUT / "challenge.csv", dtype={"id": str})
    compare = reference.query("cohort == 'old_daily' and id == 'A'").set_index("window")
    bank = {k: g.set_index("date").sort_index() for k, g in good[good.sym.isin(base.index)].groupby("sym")}
    names = ["SOXL", "MU", "KORU"] + sorted(set(bank) - {"SOXL", "MU", "KORU"})
    records = {}
    totals = [0, 0]
    for i in range(0, len(names), 8):
        batch = names[i:i+8]
        payload = {k: dict(sym=k, frame="D", daily=candles(bank[k], cal)) for k in batch}
        result = replay(payload) if use_pine else {}
        for k in batch:
            z = trace(bank[k])
            start = (verify_days(k, result[k], z) if use_pine else z.start.loc["2026"])
            idx = ref.names.index(k)
            pd.testing.assert_index_equal(start.index, ref.dates, check_names=False)
            np.testing.assert_array_equal(start.gt(0), ref.pos[0, idx], err_msg=k)
            np.testing.assert_array_equal(start.eq(GREEN), ref.pos[5, idx], err_msg=k)
            records[k] = start
            totals[0] += int(z.loc["2026"].mark.ne(0).sum())
            totals[1] += int(z.loc["2026"].alert.ne(0).sum())
            if k in ("SOXL", "MU", "KORU"):
                sample = z.loc["2026-09-15":"2026-10-12"] if k == "SOXL" else z.loc["2026-12-08":]
                show = sample.mark.ne(0) | sample.alert.ne(0)
                print(k, sample.loc[show, ["start", "mark", "end", "alert", "why", "ratio"]].to_string(), flush=True)
        if use_pine:
            print("PineTS", len(records), "/", len(names), flush=True)
    sheet = pd.DataFrame(records)
    print("Daily open states", sheet.size, "tags / alerts", totals)
    for window, since in [("jul", "2026-07-01"), ("q4", "2026-10-01")]:
        cycles = ((sheet.shift() == RED) & (sheet > 0)).loc[since:]
        first = int((cycles & sheet.loc[since:].eq(GREEN)).sum().sum())
        transitions = ((sheet.shift() == YELLOW) & (sheet == GREEN)).loc[since:]
        later = int((transitions & cycles.cumsum().gt(0)).sum().sum())
        n = int(cycles.sum().sum())
        stats = [n, first+later, later, n-first-later]
        assert stats == compare.loc[window, ["opportunities", "entered", "delayed", "skipped"]].tolist(), stats
        print(window, "cycles / direct / later / no green", n, first, later, n-first-later)


def minute_candles(frame, size):
    t = frame.index.as_unit("ms").asi8
    return [list(r) for r in zip(t.tolist(), (t+size*60_000).tolist(),
                                frame.Open, frame.High, frame.Low, frame.Close, frame.Volume, strict=True)]


def extended_chart(b, size):
    # Anchor to 04:00 New York. 40-minute charts include 09:30 in their 09:20 bar.
    import pandas as pd
    idx = b.index.normalize() + pd.to_timedelta(((b.index.hour * 60 + b.index.minute - 240)
                                              // size) * size + 240, unit="m")
    return b.groupby(idx).agg({"Open": "first", "High": "max", "Low": "min",
                               "Close": "last", "Volume": "sum"})


def intraday():
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(STUDY))
    from inputs import BARS, calendar, regular, validate
    from additional import check_inputs, SNAP

    validate()
    check_inputs()
    cal = calendar()
    data = pd.read_parquet(SNAP)
    cases = [
        ("SOXL", "2026-09-15", "2026-10-12"),
        ("MU", "2026-12-04", "2026-12-11"),
        ("KORU", "2026-12-04", "2026-12-11"),
        ("IWM", "2026-11-23", "2026-12-02"),  # 11/27 shortened session
    ]
    for sym, start, end in cases:
        d = data[data.sym == sym].set_index("date").sort_index()
        z = trace(d)
        raw = pd.read_parquet(BARS / f"{sym}.parquet").sort_index().loc[start:end]
        b = regular(raw, cal)
        daily = candles(d, cal)
        five = minute_candles(b, 5)
        frames = {"5": b, "40": extended_chart(raw, 40)}
        payload = {
            "5": dict(sym=sym, frame="5", daily=daily, small=five),
            "40": dict(sym=sym, frame="40", daily=daily, small=minute_candles(raw, 5),
                       chart=minute_candles(frames["40"], 40)),
        }
        if sym == "MU":
            payload["inverse"] = dict(payload["5"], inverse=True)
        results = replay(payload)
        if "inverse" in results:
            inv = results["inverse"]
            assert not inv["tags"] and not any(inv["mark"] + inv["alert"] + inv["warning"])
            print("Inverse display suppressed")
        # Independent reconstruction of the previous regular 40m EMA, with 09:30 anchor.
        slots = (b.minute - 570) // 40
        bars = b.groupby(["date", slots]).Close.last()
        warning = bars.ewm(span=100, adjust=False).mean().groupby(level=0).last().shift()
        for key, times in frames.items():
            out = results[key]
            got = pd.DataFrame({k: v for k, v in out.items() if k != "tags"}, index=times.index)
            bar_date = times.index.tz_localize(None).normalize()
            mins = times.index.hour * 60 + times.index.minute
            length = int(key)
            checked = 0
            for day in bar_date.unique()[1:]:
                loc = bar_date == day
                daily_state = z.loc[day]
                stop = cal.loc[day, "close"]
                mi, g = mins[loc], got[loc]
                # Prices and color before the bar opens, signal at its close.
                np.testing.assert_array_equal(g.start, np.where(mi < stop, daily_state.start, daily_state.end))
                np.testing.assert_array_equal(g.end, np.where(mi + length < stop, daily_state.start, daily_state.end))
                at_close = (mi < stop) & (mi + length >= stop)
                at_open = (mi <= 570) & (mi + length > 570)
                assert at_open.sum() == at_close.sum() == 1
                np.testing.assert_array_equal(g.alert, np.where(at_close, daily_state.alert, 0))
                np.testing.assert_array_equal(g.mark, np.where(at_open, daily_state.mark, 0))
                cash = b[b.date.eq(day)]
                if daily_state.mark:
                    assert cash.minute.iloc[0] == 570
                    assert abs(g.loc[at_open, "first"].iloc[0] - cash.Open.iloc[0]) < 1e-8
                warn = warning.loc[day]
                np.testing.assert_allclose(g.loc[at_open, "warnLine"], warn, rtol=0, atol=1e-8)
                touches = cash.loc[cash.Low.le(warn), "minute"]
                expected = np.zeros(len(g), dtype=int)
                if daily_state.start > 0 and warn > daily_state.red and len(touches):
                    touch = touches.iloc[0]
                    expected[(mi <= touch) & (mi + length > touch)] = 1
                np.testing.assert_array_equal(g.warning, expected)
                checked += len(g)
            print(sym, key, "bars after first day", checked, "labels", int(got.mark.ne(0).sum()),
                  "alerts", int(got.alert.ne(0).sum()), "warnings", int(got.warning.sum()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for option in ("sync", "parse", "history", "pine", "intraday"):
        parser.add_argument("--" + option, action="store_true")
    args = parser.parse_args()
    source = PINE.read_text("utf-8")
    print("Synced Pine lines", package(args.sync), "sha256",
          hashlib.sha256(source.encode("utf-8")).hexdigest()[:12], flush=True)
    if args.parse:
        from pynescript.ast import parse
        parsed = parse(PINE.read_text("utf-8"), filename=PINE.name)
        print("Pine syntax parsed", len(parsed.body), flush=True)
    if args.history or args.pine:
        history(args.pine)
    if args.intraday:
        intraday()
    assert PINE.read_text("utf-8") == source, "Pine source changed while testing"
