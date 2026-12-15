"""Prior, unmodified SOXS alerts and timestamped SOXL state. No chart or account access."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
A = HERE.parent
ROOT = HERE.parents[3]
AD = A / "astra_daily_20261214"
AST = A / "astra_20261214"
EX = A / "soxs_execution_20261212"
B50 = A / "soxs_b50_july_20261214"
R1 = A / "r1_entry_20261215"
PINE = A / "raw_rescan_20261211/pine"
CACHE = Path(tempfile.gettempdir()) / "gbrc_r1_open_20261215"
LOCK = HERE / "inputs_manifest.json"
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "numba_soxs_lights"))
sys.path[:0] = [str(AD), str(ROOT)]
import current as v3  # noqa: E402
from market import prior, extend, ET, JUL, OCT as OCT, END, MIN, INF, Trade, tradable, kst  # noqa: E402
from rules import Engine, BASE  # noqa: E402
from gbrc import manifest  # noqa: E402
import replay  # noqa: E402
import exits  # noqa: E402

# The archived B50 module imports its own rules.py. Isolate that import from Astra.
with patch.dict(sys.modules), patch.object(sys, "path", sys.path.copy()):
    sys.modules.pop("rules")
    import soxs_rest_and_go_mirror as mirror

RULES = ("astra", "v3", "gap", "day", "low")
MON = pd.Timestamp("2026-12-14", tz=ET).value
CASE = MON + 960 * MIN
MODES = ("lag1", "lag5", "chart")
LEDGER = EX / "results/ledger.csv"


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def stamp(t):
    return pd.Timestamp(int(t), tz="UTC").tz_convert(ET).strftime("%Y-%m-%d %H:%M")


def save(rows, name):
    out = pd.DataFrame(rows).to_csv(index=False, float_format="%.13g", lineterminator="\n").encode()
    assert len(out) < 10_000_000
    (HERE / (name + ".csv")).write_bytes(out)


def verify():
    # The R1 lock validates the actual minute supplement and SOXL five-minute path.
    manifest.verify(R1 / "inputs_manifest.json", CACHE)
    files = [
        CACHE / "delta.csv",
        CACHE / "entry_soxl.csv",
        HERE / "BRIEF.md",
        R1 / "flow/events.csv",
        LEDGER,
        EX / "results/raw_signals.csv",
        B50 / "results/ledger.csv",
        AST / "sip.csv",
        AST / "xnys.csv",
        AST / "minute.py",
        AST / "signals.py",
        AST / "minute_summary.csv",
        AD / "before_open.csv",
        AD / "open_prices.csv",
        AD / "finish_prices.csv",
        AD / "current_ledger.csv",
        AD / "stress_ledger.csv",
        AD / "rules.py",
        AD / "current.py",
        AD / "market.py",
        EX / "sources.py",
        EX / "replay.py",
        EX / "account.py",
        A / "soxs_five_20261212/inputs.py",
        A / "soxs_b50_exits_20261214/exits.py",
        PINE / "verify/soxs_rest_and_go_mirror.py",
        PINE / "soxs_rest_and_go_v3.pine",
        PINE / "soxs_keeps_going.pine",
        PINE / "soxl_kimchi_gap.pine",
        A / "soxs_early_low_hold_20261211/soxs_low_rebound.pine",
        A / "soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet",
        *[
            A / f"soxs_minute_run_20261211/cache/m1_{sym}.parquet"
            for sym in ("SOXS", "SOXL", "SOXX")
        ],
    ]
    with tempfile.TemporaryDirectory(prefix="lights_lock_") as work:
        tmp = Path(work)
        copies = []
        for f in files:
            dest = tmp / (f.relative_to(ROOT) if f.is_relative_to(ROOT) else Path("temp") / f.name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if f.suffix == ".parquet":
                shutil.copyfile(f, dest)
            else:
                dest.write_bytes(f.read_bytes().replace(b"\r\n", b"\n"))
            copies.append(dest)
        old = manifest.ROOT
        try:
            manifest.ROOT = tmp
            if not LOCK.exists():
                manifest.write(
                    LOCK,
                    copies,
                    provider="Alpaca SIP/BOATS, XNYS, original SOXS signals and rule code. Text normalized to LF. temp = gbrc_r1_open_20261215.",
                )
            obj = manifest.verify(LOCK, tmp)
            assert manifest.build(copies)["combined_sha256"] == obj["combined_sha256"]
        finally:
            manifest.ROOT = old
    print("inputs", manifest.sha12(obj), flush=True)
    return manifest.sha12(obj)


def lights():
    # Same completed SOXL bars as R1. Missing overnight data never substitutes an opening gap.
    x = read(CACHE / "entry_soxl.csv")
    cal = pd.read_csv(AST / "xnys.csv", index_col=0).loc["2026-07-01":"2026-12-14"]
    rows = []
    for date, d in cal.iterrows():
        opening, close = pd.Timestamp(d.open).value, pd.Timestamp(d.close).value
        when = opening - 5 * MIN
        g = x[(x.session == date) & (x.t + 5 * MIN <= when)]
        assert g.t.is_monotonic_increasing and g.wall.is_unique
        z = g.set_index("wall")
        start = 1260 if date >= "2026-12-07" else 1200
        day = first = pre = np.nan
        if start in z.index and 235 in z.index and g.wall.iloc[0] == start:
            day = z.at[235, "c"] / z.at[start, "c"] - 1
            first = z.at[235, "c"] / z.at[start, "o"] - 1
        if 240 in z.index and 560 in z.index:
            assert z.at[560, "t"] + 5 * MIN == when
            pre = z.at[560, "c"] / z.at[240, "c"] - 1

        def label(movement):
            if pd.isna(pre):
                return "gray"
            if pre < 0:
                return "green"
            if pd.isna(movement):
                return "gray"
            return "red" if movement < 0 else "yellow"

        rows.append(
            dict(
                date=date,
                check=when,
                opening=opening,
                close=close,
                check_kst=kst(when),
                day=day,
                first=first,
                pre=pre,
                color=label(day),
                alternate=label(first),
            )
        )
    frame = pd.DataFrame(rows)
    assert len(frame) == 116 and frame.check.is_monotonic_increasing
    ref = read(R1 / "flow/events.csv").set_index("session")
    np.testing.assert_allclose(
        frame.set_index("date").loc[ref.index, ["day", "first", "pre"]],
        ref[["day", "open_day", "pre"]],
        atol=1e-10,
        equal_nan=True,
    )
    return frame


def tapes():
    # December 14 is an extra case and is never used to fit or select.
    tail = pd.concat(
        [read(AD / f"{k}.csv") for k in ("before_open", "open_prices", "finish_prices")],
        ignore_index=True,
    )
    assert len(tail) == 1380 and (np.diff(tail.t) == MIN).all()
    m = extend(prior.tape("SOXS"), tail)
    d = read(CACHE / "delta.csv")
    d.start = pd.to_datetime(d.start, utc=True).dt.as_unit("ns").astype("int64")
    aux = {}
    for sym in ("SOXS", "SOXL", "SOXX"):
        extra = d[(d.symbol == sym) & (d.start >= MON - 180 * MIN)].rename(
            columns=dict(start="t", open="o", high="h", low="l", close="c", volume="v")
        )
        assert extra.t.is_monotonic_increasing and not extra.t.duplicated().any()
        if sym == "SOXS":
            np.testing.assert_allclose(
                extra[list("tohlcv")], tail[tail.t < CASE][list("tohlcv")], atol=1e-9, rtol=0
            )
        else:
            aux[sym] = extend(prior.tape(sym), extra)
    return m, aux["SOXL"], aux["SOXX"]


def one_b50(m, x):
    """Rebuild v3 using the archived candle aggregator, then verify its 103 trades."""
    two, three = mirror.Bucket(), mirror.Bucket()
    prev = red = 0
    raw, booked = [], []
    free = JUL
    for i in range(m.t.searchsorted(JUL - 1440 * MIN), m.t.searchsorted(CASE)):
        t = int(m.t[i])
        end = t + MIN
        o, h, low, c = m.o[i], m.h[i], m.l[i], m.c[i]
        two.feed(t, 2 * MIN, o, h, low, c)
        three.feed(t, 3 * MIN, o, h, low, c)
        red = 0 if c >= o else 1 + (red if t - prev <= mirror.GAP else 0)
        prev = t
        if (
            red != 2
            or end < JUL
            or not two.fresh(end)
            or not three.fresh(end)
            or two.rise5 is None
            or two.rise5 < 0.005
            or three.green_run < 5
        ):
            continue
        j = m.first_open(end)
        if j < 0 or not tradable(m.t[j]) or m.t[j] >= CASE:
            continue
        u = int(m.t[j])
        raw.append((end, u))
        if end < free:
            continue
        earlier, now = (x.ends.searchsorted(k, "right") - 1 for k in (u - 60 * MIN, u))
        if (
            u - x.ends[now] > 5 * MIN
            or u - 60 * MIN - x.ends[earlier] > 5 * MIN
            or x.c[now] >= x.c[earlier]
        ):
            continue
        sig = SimpleNamespace(id=len(raw), signal=end)
        deal = exits.Position(m, None, sig, j, "main").resolve(v3.VERSION)
        booked.append((sig, deal))
        free = exits.ready(deal)
    old = read(EX / "results/raw_signals.csv").query("rule=='b50'")
    assert [a for a in raw if a[1] < END] == list(zip(old.signal, old.entry))
    visible = v3.visible(m)
    assert [(q.entry, q.exit) for _, q in booked if q.entry < END] == [
        (q.entry, q.exit) for _, q in visible
    ]
    return booked


def low_setup(m, op, cl):
    a, b = m.t.searchsorted([op, cl])
    lo = np.minimum.accumulate(m.l[a:b])
    i = np.flatnonzero((m.c[a:b] >= 1.07 * lo) & (m.t[a:b] < cl - MIN))
    if not i.size:
        return None
    k = i[0]
    if m.t[a + np.argmin(m.l[a : a + k + 1])] >= op + 120 * MIN:
        return None
    j = a + k + 1
    return None if j >= b else int(m.t[j])


def small_setups(m, soxl):
    """Rebuild the day, gap and regular-session rebound entry triggers."""
    opens, closes = m.opens, m.closes
    full = closes - opens == 390 * MIN
    px = np.array([m.auction_px(c) if c <= CASE else np.nan for c in closes])
    result = {"day": [], "gap": [], "low": []}
    for j in np.flatnonzero((opens >= JUL) & (opens < CASE)):
        op, cl = opens[j], closes[j]
        if full[j]:
            recent = px[:j][full[:j]][-5:]
            if recent[-1] > recent.mean() + 1e-10:
                result["day"].append((op, cl, m.o[m.t.searchsorted(op)], px[j], "close"))
            sig = low_setup(m, op, cl)
            if sig is not None:
                result["low"].append(sig)
        judge = op - 30 * MIN
        if soxl.mark(judge) / soxl.mark(closes[j - 1]) - 1 >= 0.03 - 1e-12:
            t = judge + MIN
            assert t in soxl.ends and t in m.ends
            result["gap"].append((t, op + 15 * MIN, m.mark(t), m.mark(op + 15 * MIN), "time"))
    return result


def simple_books(m, soxl):
    raw = small_setups(m, soxl)
    original = read(LEDGER)
    check = read(EX / "results/raw_signals.csv").query("rule=='low'")
    assert raw["low"][: len(check)] == list(check.entry) and len(
        [t for t in raw["low"] if t < END]
    ) == len(check)
    books = {mode: {} for mode in MODES}
    for name in ("gap", "day", "low"):
        ref = original[(original.rule == name) & (original.scenario == "chart")]
        if name == "low":
            chart = [
                Trade(r.id, name, r.plan, r.entry, r.exit, r.entry_px, r.exit_px, r.reason)
                for r in ref.itertuples()
            ]
            for t in raw["low"]:
                if t >= END:
                    chart.append(low_chart(m, t))
        else:
            chart = [
                Trade(i, name, t, t, out, paid, sold, why)
                for i, (t, out, paid, sold, why) in enumerate(raw[name])
            ]
        books["chart"][name] = chart
        for lag in (1, 5):
            xs = []
            for q in chart:
                if not tradable(q.plan) or (xs and q.plan < xs[-1].exit):
                    continue
                i = m.first_open(q.plan + lag * MIN)
                if i < 0 or not tradable(m.t[i]) or m.t[i] >= q.exit:
                    continue
                xs.append(replay.resolve(q, m, i, m.o[i]))
            books[f"lag{lag}"][name] = xs
    return books


def low_chart(m, t):
    i = m.t.searchsorted(t)
    paid = m.o[i]
    next_close = m.closes[m.closes.searchsorted(t, "right") + 1]
    for j in range(i, m.t.searchsorted(min(next_close, CASE))):
        if not m.rth[j]:
            continue
        stop, target = paid * 0.9, paid * 1.02
        if m.l[j] <= stop or m.h[j] >= target:
            loss = m.l[j] <= stop
            return Trade(
                -1,
                "low",
                t,
                t,
                m.ends[j],
                paid,
                min(stop, m.o[j]) if loss else max(target, m.o[j]),
                "stop" if loss else "target",
            )
    return Trade(-1, "low", t, t, INF, paid, np.nan, "open")


def astra_signal_price(m, engine):
    # Signal price and ATR taken at the 15m close. Monitor the bracket minute by minute
    # to avoid assigning prices from the open to the 09:25 check.
    z = engine.z
    opposite = z.index[z.sell].to_numpy()
    trades = []
    for row in z[z.buy & (z.index >= JUL) & (z.index < CASE)].itertuples():
        t = row.Index
        if trades and trades[-1].exit > t:
            continue
        k = opposite.searchsorted(t, "right")
        out = opposite[k] if k < len(opposite) and opposite[k] <= CASE else INF
        sold, reason = (z.at[out, "close"], "opposite") if out != INF else (np.nan, "open")
        stop, goal = row.close - 1.5 * row.atr, row.close + 4.5 * row.atr
        a, b = m.t.searchsorted([t, min(out, CASE)])
        hits = np.flatnonzero((m.l[a:b] <= stop) | (m.h[a:b] >= goal))
        if hits.size:
            j = a + hits[0]
            sold, reason = prior.protection(m.o[j], m.h[j], m.l[j], stop, goal)
            out = m.ends[j]
        trades.append(Trade(len(trades), "astra", t, t, out, row.close, sold, reason))
    return trades


def verify_ledger(xs, ref, key):
    old = [x for x in xs if x.entry < END]
    assert len(old) == len(ref), (key, len(old), len(ref))
    for attr in ("plan", "entry", "exit", "paid", "sold"):
        actual = np.array([getattr(x, attr) for x in old])
        expected = ref[attr].values
        if attr in ("plan", "entry", "exit"):
            np.testing.assert_array_equal(actual, expected, err_msg=key + ":" + attr)
        else:
            np.testing.assert_allclose(
                actual, expected, atol=1e-8, rtol=0, err_msg=key + ":" + attr
            )
    assert [x.why for x in old] == list(ref.reason), key
    return len(old)


def prepare():
    digest = verify()
    reg = lights()
    m, soxl, x = tapes()
    # Extend only the local process' deadline horizon for the supplementary day.
    replay.END = exits.END = CASE + MIN
    books = simple_books(m, soxl)
    signals = one_b50(m, x)
    engine = Engine(m, peers=False, end=CASE)
    books["chart"]["v3"] = [q for _, q in signals]
    books["chart"]["astra"] = astra_signal_price(m, engine)
    for lag in (1, 5):
        mode = f"lag{lag}"
        books[mode]["v3"] = v3.delayed(m, signals, mode)
        books[mode]["astra"] = engine.simulate(BASE, delay=lag)
    df = read(LEDGER).rename(columns={"entry_px": "paid", "exit_px": "sold"})
    checked = {}
    for mode, suite in books.items():
        assert set(suite) == set(RULES)
        for key in RULES:
            xs = suite[key]
            assert all(a.exit <= b.plan <= b.entry for a, b in zip(xs, xs[1:]))
            assert all(q.entry < q.exit and (mode == "chart" or tradable(q.entry)) for q in xs)
            if key in ("low", "day", "gap"):
                ref = df[(df.scenario == mode) & (df.rule == key)]
            elif key == "v3" and mode != "chart":
                ref = read(AD / "current_ledger.csv")
                ref = ref[ref.book == mode + "_v3"]
            elif key == "astra" and mode == "lag1":
                ref = read(AD / "stress_ledger.csv").query("book=='base_lag1'")
            else:
                continue
            checked[mode + "_" + key] = verify_ledger(xs, ref, mode + "_" + key)
    print("Verified", checked, flush=True)
    return digest, m, reg, books, checked


if __name__ == "__main__":
    result = prepare()
    print({k: len(v) for k, v in result[3]["lag1"].items()})
