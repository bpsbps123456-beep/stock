"""Freeze only missing SIP observations. Existing inventory prevents refetch."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import timedelta
import json

from common37 import (
    HERE,
    PREV,
    INPUTS,
    TEMP,
    BASE,
    CHOICE,
    FIRST,
    NOV,
    STRESS,
    TIMES,
    UNIQUE,
    WEIGHTS,
    Book,
    focus,
    extended_focus,
    carry_focus,
    rolling_focus,
    ROLL,
    verify_all,
    locked,
    FINAL,
    freeze_checked,
    EXTRA,
    manifest,
    pd,
    verify_inputs,
)
from quotes import Get
from desk.daily_settlement import window


def table(name, src=PREV):
    with (src / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def output(name, header, rows):
    with (HERE / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def quotevalid(q):
    return q["bs"] > 0 and 0 < q["bp"] <= q["ap"]


def bidask(feed, day, keys, j):
    now = window(day)[0] + timedelta(minutes=j - 15)
    alias = {k.replace("-", "."): k for k in keys}
    need = set(alias)
    seen = {}
    for end in (2, 10, 60, 120, 540):
        if not need:
            break
        for k, qq in feed.fetch(sorted(need), "quotes", now, now + timedelta(seconds=end)).items():
            for q in qq:
                lag = (pd.Timestamp(q["t"]).value - pd.Timestamp(now).value) / 1e9
                if 0 <= lag < 540 and quotevalid(q) and q["as"] > 0:
                    seen[alias[k]] = (q["bp"], q["ap"], round(lag, 6))
                    need.remove(k)
                    break
    if need:
        raise ValueError((day, j, need))
    return seen


def missing(m, feed):
    # Use the union of reference holdings before and after each switch.
    needed = defaultdict(set)
    for start in [t for t in m.days if t >= NOV]:
        for rule in [BASE] + [CHOICE[k] for k in UNIQUE]:
            old = ()
            for t in m.days[m.days.index(start) :]:
                current = m.select(t, rule, old)
                for k in set(old + current):
                    for j in TIMES:
                        if (t, k, j) not in m.quotes:
                            needed[t, j].add(k)
                old = current

    def collect(key):
        day, j = key
        return [(day, k, j, *q) for k, q in bidask(feed, day, needed[key], j).items()]

    if not needed:
        return
    with ThreadPoolExecutor(4) as pool:
        result = sorted(row for part in pool.map(collect, sorted(needed)) for row in part)
    output("supplement", "day ticker minute bid ask lag", result)
    print("secondary quotes", len(result), flush=True)


def inventory(m, feed, plans, since, *, work=TEMP, activation_rows=()):
    names = defaultdict(set)
    for plan in plans:
        f = m.single(plan, 1)
        for t, row in f.loc[since:].iterrows():
            names[t].update(row.names.split())
    activation = {}
    for r in activation_rows:
        if int(r["minute"]) == 15:
            activation[r["day"], r["ticker"], 15] = float(r["bid"]), float(r["lag"])
    for name in ("quotes", "late_quotes", "transition"):
        for r in table(name):
            if r["minute"] == "15":
                activation[r["day"], r["ticker"], 15] = float(r["bid"]), float(r["lag"])
    for r in table("review_fills"):
        at = r["day"], r["ticker"], int(r["minute"])
        values = float(r["active_bid"]), float(r["lag"])
        if at in activation:
            assert abs(activation[at][0] - values[0]) < 1e-8
        activation[at] = values

    def download(day):
        location = work / ("bars_" + day + ".json")
        keys = sorted(names[day])
        if location.exists():
            data, q = json.loads(location.read_text())
            if sorted(data) == keys:
                return day, data, q
        start, end = window(day)
        symbols = {k.replace("-", "."): k for k in keys}
        data = feed.fetch(sorted(symbols), "bars", start, end - timedelta(seconds=1))
        bars = {symbols[k]: [(v["t"], v["h"]) for v in data[k] if v["v"] > 0] for k in symbols}
        fresh = [k for k in keys if (day, k, 25) not in activation]
        q = bidask(feed, day, fresh, 25) if fresh else {}
        location.write_text(json.dumps([bars, q]))
        return day, bars, q

    bars = {}
    with ThreadPoolExecutor(4) as pool:
        for day, data, q in pool.map(download, sorted(names)):
            for k, (bid, _, lag) in q.items():
                activation[day, k, 25] = bid, lag
            for k, history in data.items():
                for j in (15, 25):
                    at = window(day)[0] + timedelta(minutes=j - 15)
                    series = [
                        (pd.Timestamp(t).isoformat(), h)
                        for t, h in history
                        if pd.Timestamp(t) >= at
                    ]
                    assert series == sorted(series)
                    high = getattr(m.minute[day][k], f"high{j}")
                    assert abs(max(h for _, h in series) - high) < 1e-8, (day, k, j)
                    assert (day, k, j) in activation
                    bars[day, k, j] = series
    print("minute series", len(bars), flush=True)
    return bars, activation


def known_quotes():
    known = {}
    for r in table("confirmed"):
        known[r["ticker"], r["cross"]] = float(r["bid"])
    for r in table("review_fills"):
        for prefix in ["first", "last"]:
            key = r["ticker"], r[prefix]
            val = float(r[prefix + "_bid"])
            if key in known:
                assert known[key] == val
            known[key] = val
    return known


def fill_rows(src=PREV, name="review_fills"):
    data = {}
    for r in table(name, src):
        key = r["day"], r["ticker"], int(r["minute"]), int(r["cents"])
        if key in data:
            raise ValueError(key)
        data[key] = (
            float(r["active_bid"]),
            float(r["lag"]),
            r["first"],
            float(r["first_bid"]),
            r["last"],
            float(r["last_bid"]),
            int(r["checked"]),
            int(r["qualifying"]),
        )
    return data


def evidence(m, feed, extended=False, carry=False, rolling=False):
    selection = (
        rolling_focus(m)
        if rolling
        else carry_focus()
        if carry
        else extended_focus()
        if extended
        else focus()
    )
    plans = list(dict.fromkeys(selection.values()))
    bars, activation = inventory(m, feed, plans, NOV if rolling else FIRST)
    known = known_quotes()
    old = fill_rows()
    if extended:
        old.update(fill_rows(HERE, "fills"))
    if carry:
        old.update(fill_rows(HERE, "extra_fills"))
    if rolling:
        old.update(fill_rows(HERE, "keep_fills"))
    trials = [
        (m, p, j, p.events[0][0] if rolling else FIRST)
        for p in plans for j in (TIMES if rolling else WEIGHTS)
    ]
    cache = TEMP / "extra_bid.json"
    more = confirm(feed, bars, activation, known, old, trials, cache, rolling)
    output(
        "rolling_fills"
        if rolling
        else "keep_fills"
        if carry
        else "extra_fills"
        if extended
        else "fills",
        "day ticker minute cents active_bid lag first first_bid last last_bid checked qualifying",
        [(*key, *r) for key, r in sorted(more.items())],
    )


def confirm(feed, bars, activation, known, old, trials, cache, rolling):
    """Collect bid evidence for a sequence of (account, plan, delay, effective date)."""
    more = {}
    if cache.exists():
        for k, t, v in json.loads(cache.read_text()):
            known[k, t] = v

    def obtain(pair):
        k, t = pair
        start = pd.Timestamp(t)
        end = start + timedelta(minutes=1)
        alias = k.replace("-", ".")
        q = feed.fetch([alias], "quotes", start, end).get(alias, [])
        return pair, max(
            (r["bp"] for r in q if quotevalid(r) and start <= pd.Timestamp(r["t"]) < end), default=0
        )

    def inspect(day, k, j, limit):
        index = day, k, j, round(100 * limit)
        if index in old:
            return old[index]
        if index in more:
            return more[index]
        events = [t for t, h in bars[day, k, j] if h + 1e-9 >= limit + 0.01]
        if not events:
            raise ValueError(index)
        for n, t in enumerate(events, 1):
            if (k, t) not in known:
                pending.add((k, t))
                if rolling and iteration > 1:
                    pending.update((k, u) for u in events[n : n + 3] if (k, u) not in known)
                unresolved.append(True)
                return None
            if known[k, t] >= limit:
                break
        more[index] = (
            *activation[day, k, j],
            events[0],
            known[k, events[0]],
            t,
            known[k, t],
            n,
            len(events),
        )
        return more[index]

    def accept(day, k, j, limit):
        if day < valid_since:
            return True
        observed = inspect(day, k, j, limit)
        return (
            observed is None
            or method == "usual"
            or observed[3 if method == "first" else 5] >= limit
        )

    def offer(day, k, j, limit):
        if day < valid_since:
            return limit
        observed = inspect(day, k, j, limit)
        return max(limit, observed[0]) if observed else limit

    tasks = [(method, *trial) for method in STRESS for trial in trials]
    for iteration in range(500):
        pending = set()
        retry = []
        for method, m, p, j, valid_since in tasks:
            unresolved = []
            m.single(p, j, proof=accept, fill_price=offer if method == "better" else None)
            if unresolved:
                retry.append((method, m, p, j, valid_since))
        tasks = retry
        print(iteration, "new", len(more), "pending", len(pending), flush=True)
        if not pending:
            break
        with ThreadPoolExecutor(4) as pool:
            for (k, t), value in pool.map(obtain, sorted(pending)):
                known[k, t] = value
        cache.write_text(json.dumps([[k, t, v] for (k, t), v in known.items()]))
    else:
        raise RuntimeError("SIP confirmation incomplete")
    return more


def seal():
    if INPUTS.exists():
        return verify_inputs()
    paths = [
        PREV / (p + "_manifest.json")
        for p in (
            "inputs",
            "quote",
            "completion",
            "transition",
            "exit",
            "proof",
            "review",
            "adoption",
        )
    ]
    for f in paths:
        manifest.verify(f)
    paths += [
        PREV / (p + ".csv")
        for p in (
            "choices33",
            "choices35",
            "forward33",
            "forward35",
            "quotes_daily33",
            "quotes_daily35",
            "review_fills",
            "desk_marks",
            "account",
            "confirmed",
            "saved",
        )
    ]
    paths += [
        PREV / (p + ".py") for p in ("study", "engine32", "depth", "exits", "bias", "adoption")
    ]
    paths += [HERE / p for p in ("BRIEF.md", "supplement.csv", "fills.csv")]
    data = manifest.write(
        INPUTS,
        paths,
        provider="Locked July-Dec USD prices, ranks, FX, prior choices, and SIP bid/ask & minute high checks",
    )
    INPUTS.write_bytes(INPUTS.read_bytes().replace(b"\r\n", b"\n"))
    return manifest.sha12(data)


if __name__ == "__main__":
    if not INPUTS.exists():
        TEMP.mkdir(parents=True, exist_ok=True)
        book = Book()
        data = Get()
        missing(book, data)
        evidence(book, data)
    print(seal())
    if not EXTRA.exists():
        TEMP.mkdir(parents=True, exist_ok=True)
        evidence(Book(), Get(), extended=True)
        manifest.write(
            EXTRA,
            [INPUTS, HERE / "extra_fills.csv", HERE / "EXTENSION.md"],
            provider="Additional SIP tests of the same 29 configurations, following initial results",
        )
        EXTRA.write_bytes(EXTRA.read_bytes().replace(b"\r\n", b"\n"))
    print(locked())
    if not FINAL.exists():
        TEMP.mkdir(parents=True, exist_ok=True)
        evidence(Book(), Get(), extended=True, carry=True)
        manifest.write(
            FINAL,
            [EXTRA, HERE / "keep_fills.csv", HERE / "CARRY.md"],
            provider="SIP verification with initial eligible holdings carried over",
        )
        FINAL.write_bytes(FINAL.read_bytes().replace(b"\r\n", b"\n"))
    print(freeze_checked())
    if not ROLL.exists():
        from carry37 import CarryBook

        TEMP.mkdir(parents=True, exist_ok=True)
        evidence(CarryBook(), Get(), extended=True, carry=True, rolling=True)
        manifest.write(
            ROLL,
            [FINAL, HERE / "rolling_fills.csv"],
            provider="Post hoc challenge of A-D, equal, and D+lock. November/December retained holdings, with SIP tests only from each switch day.",
        )
        ROLL.write_bytes(ROLL.read_bytes().replace(b"\r\n", b"\n"))
    print(verify_all())
