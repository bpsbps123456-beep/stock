"""One position at a time. Compare open-window stops on the original R1 signal stream."""

from types import SimpleNamespace
import numpy as np
import pandas as pd
from prepare import CACHE, LOCK, HERE, START, END, CUT, manifest, m

GRID = [a + b for a in "SN" for b in "SCWF"]
BASE = "SS"
EXTRA = [BASE, "loss", "once", "friday", "both"]
MONTH = {i: m.ns(f"2026-{i:02}-01") for i in range(7, 13)}
NEW = m.ns("2026-12-06 20:00")
P = m.P5


def read(name):
    return pd.read_csv(CACHE / (name + ".csv"), float_precision="round_trip")


def load():
    print(manifest.sha12(manifest.verify(LOCK, CACHE)))
    df = read("bars")
    b = SimpleNamespace(**{c: df[c].to_numpy() for c in df})
    b.night = b.wall == np.where(b.t >= NEW, 1260, 1200)
    b.morning = (b.wall >= 570) & (b.wall < 600)
    b.friday = (pd.DatetimeIndex(m.DAYS[b.sd]).weekday == 4) & (b.t >= m.CLOSES[b.sd])
    b.signals = read("signals").signal.to_numpy()
    return b


def entries(b, start, end, delay):
    for sig in b.signals:
        if not start <= sig < end:
            continue
        j = b.t.searchsorted(sig + delay * P)
        if j < len(b.t) and b.wall[j] == 240:
            j += 1
        if j < len(b.t) and b.t[j] < end and b.t[j] - sig <= 3 * P and m.kst_open(b.t[j]):
            yield sig, j


def resolve(b, j, last, rule):
    price = b.o[j]
    goal = price * 1.05
    confirmed = False
    for k in range(j + 1, last):
        t, o = b.t[k], b.o[k]
        if t >= b.deadline[j]:
            return k, b.deadline[j], o if t == b.deadline[j] else b.c[k - 1], "LOC"
        if confirmed:
            return k, t, o, "confirm"
        if rule[1] == "F" and b.wall[k] == 565:
            return k, t, o, "flat"
        check = (rule[0] == "N" and b.night[k]) or (rule[1] == "C" and b.morning[k])
        wide = check or (rule[1] == "W" and b.morning[k])
        stop = price * (0.92 if wide else 0.95)
        if b.l[k] <= stop:
            return k, t + P, min(o, stop), "hard" if wide else "SL"
        if b.h[k] >= goal * 1.0002:
            return k, t + P, max(o, goal), "TP"
        confirmed = check and b.c[k] <= price * 0.95
    return last - 1, b.t[last - 1] + P, b.c[last - 1], "mark"


def run(b, start, end, policy, fee=0.0, delay=0):
    first, last = b.t.searchsorted([start, end])
    nav = np.ones(last - first + 1)
    cash = 1.0
    trades = []
    free = start
    cursor = 1
    last_session = -1
    stopped = False
    for sig, j in entries(b, start, end, delay):
        t = b.t[j]
        if t < free:
            continue
        rule = policy if isinstance(policy, str) else next(v for a, v in reversed(policy) if t >= a)
        if rule in ("friday", "both") and b.friday[j]:
            continue
        if b.sd[j] == last_session and (rule == "once" or (rule in ("loss", "both") and stopped)):
            continue
        if rule[1] == "F" and 565 <= b.wall[j] < 600:
            continue
        k, exit_at, sold, reason = resolve(b, j, last, BASE if rule in EXTRA else rule)
        last_session, stopped = b.sd[k], reason == "SL"
        free = exit_at
        paid = b.o[j] * (1 + fee)
        net = sold * (1 - fee if reason != "mark" else 1.0)
        left, right = j - first + 1, k - first + 1
        nav[cursor:left] = cash
        nav[left:right] = cash * b.c[j:k] / paid
        cash *= net / paid
        nav[right] = cash
        cursor = right + 1
        trades.append(
            dict(
                rule=rule,
                signal=sig,
                entry=t,
                exit=exit_at,
                entry_px=b.o[j],
                sold=sold,
                reason=reason,
                ret=net / paid - 1,
                low=b.l[j : k + int(exit_at > b.t[k])].min() / b.o[j] - 1,
            )
        )
    nav[cursor:] = cash
    assert np.all(nav > 0) and all(u["exit"] <= v["entry"] for u, v in zip(trades, trades[1:]))
    return (
        dict(
            n=len(trades),
            ret=cash - 1,
            mdd=(nav / np.maximum.accumulate(nav)).min() - 1,
            worst=min((v["ret"] for v in trades), default=0),
        ),
        pd.DataFrame(trades),
        nav,
    )


def check(b):
    ref = read("reference")
    raw = read("raw")
    pairs = list(entries(b, START, CUT, 0))
    np.testing.assert_array_equal(raw.entry, [b.t[j] for _, j in pairs])
    np.testing.assert_array_equal(raw.signal, [s for s, _ in pairs])
    last = b.t.searchsorted(CUT)
    changed = []
    for (_, j), r in zip(pairs, raw.itertuples()):
        k, t, px, why = resolve(b, j, last, BASE)
        if why == "mark":
            assert r.reason == "OPEN"
        else:
            if t != r.exit or abs(b.o[j] - r.entry_px) > 1e-8:
                changed.append((kst(r.entry), r.entry_px, b.o[j], r.visible))
            assert abs(px / b.o[j] - 1 - r.ret) < 1e-9
    # Dec 11 00:00 ET now exists in SIP. The original file began that bucket at 00:01.
    assert changed == [("2026-12-11 14:00", 56.87, 57.44, False)], changed
    _, tr, _ = run(b, START, CUT, BASE)
    np.testing.assert_array_equal(ref.entry, tr.entry)
    np.testing.assert_array_equal(ref.exit[:-1], tr.exit[:-1])
    np.testing.assert_allclose(ref.mark_ret, tr.ret, atol=1e-9)
    print("baseline", len(raw), len(tr))


def pick(b, start, end, grid=GRID):
    trial = {g: run(b, start, end, g)[0] for g in grid}
    eligible = [g for g in grid if trial[g]["mdd"] >= trial[BASE]["mdd"] - 1e-10]
    return max(eligible, key=lambda g: round(trial[g]["ret"], 10))


def kst(t):
    return pd.Timestamp(t, tz="UTC").tz_convert("Asia/Seoul").strftime("%Y-%m-%d %H:%M")


def save(df, name):
    df.to_csv(HERE / (name + ".csv"), index=False, lineterminator="\n", float_format="%.10g")


def main():
    b = load()
    check(b)
    fixed = pick(b, START, MONTH[10])
    rolling = [(MONTH[i], pick(b, MONTH[i - 2], MONTH[i])) for i in (10, 11, 12)]
    fixed2 = pick(b, START, MONTH[10], EXTRA)
    rolling2 = [(MONTH[i], pick(b, MONTH[i - 2], MONTH[i], EXTRA)) for i in (10, 11, 12)]
    print("fixed", fixed, "rolling", rolling, fixed2, rolling2)
    daily = {}
    summary = []
    ledgers = []
    for window, start, end in [
        ("Q3", START, MONTH[10]),
        ("Q4", MONTH[10], CUT),
        ("Dec", MONTH[12], CUT),
        ("through14", START, END),
    ]:
        options = {g: g for g in GRID + EXTRA[1:]}
        if window == "Q4":
            options.update(fixed=fixed, rolling=rolling, fixed2=fixed2, rolling2=rolling2)
        for label, policy in options.items():
            for test, fee, delay in [("base", 0, 0), ("fee", 0.001, 0), ("delay", 0, 1)]:
                if window != "Q4" and test != "base":
                    continue
                info, df, nav = run(b, start, end, policy, fee, delay)
                if window == "Q4" and test == "base":
                    sessions = b.sd[(b.t >= start) & (b.t < end)]
                    closes = nav[1:][np.r_[sessions[:-1] != sessions[1:], True]]
                    daily[label] = closes / np.r_[1.0, closes[:-1]]
                    assert abs(daily[label].prod() - 1 - info["ret"]) < 1e-10
                    info["worst_skip_pp"] = 100 * np.min(
                        closes[-1] / daily[label] - daily[BASE].prod() / daily[BASE]
                    )
                summary.append(dict(window=window, policy=label, test=test, **info))
                if test == "base" and window in ("Q4", "through14"):
                    ledgers.append(df.assign(window=window, policy=label))
    result = pd.DataFrame(summary)
    save(pd.DataFrame(daily).sub(1).assign(session=m.DAYS[np.unique(sessions)]), "daily")
    save(result, "summary")
    df = pd.concat(ledgers, ignore_index=True)
    for col in ["signal", "entry", "exit"]:
        df[col] = df[col].map(kst)
    save(df, "ledger")
    print(result.query("test=='base'").to_string(index=False))
    print(df.query("window=='through14' and exit>='2026-12-14'").to_string(index=False))


if __name__ == "__main__":
    main()
