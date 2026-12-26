"""Check the published ranks from earlier SIP tables plus the 26 December changes.

Called by review_check.py after file verification. No downloading or trading.
Use the dated June universe and only bars strictly before the decision day.
"""

from collections import Counter, defaultdict
from math import sqrt
from statistics import median


def pick(screen, old):
    names = {k for k in old if k in screen and int(screen[k]["rank"]) <= 25}
    for k in sorted(screen, key=lambda k: int(screen[k]["rank"])):
        if len(names) == 5:
            break
        if sum(screen[h]["industry"] == screen[k]["industry"] for h in names) < 2 and all(
            screen[h]["cik"] != screen[k]["cik"] for h in names
        ):
            names.add(k)
    assert len(names) == 5
    return names


def check_signals(read, sessions, rank, saved):
    stocks = {r["symbol"]: r for r in read("stocks") if r["source"] == "sp500"}
    assert len(stocks) == 503
    retired = {
        r["ticker"]: r["from_date"] for key in ("prior_events", "terminals") for r in read(key)
    }
    actions = defaultdict(list)
    for r in read("actions"):
        actions[r["ticker"]].append(r)
    old = {key: {r["day"]: r for r in read(key)} for key in ("close", "volume")}
    data = defaultdict(dict)
    for day, record in old["close"].items():
        for k in [*stocks, "SOXX"]:
            if record[k]:
                c, v = float(record[k]), float(old["volume"][day][k])
                data[day][k] = (c, v, c, v)
    changes = defaultdict(dict)
    for r in read("review_bars"):
        day, k = r["day"], r["ticker"]
        obs = tuple(float(r[key]) for key in ("close", "volume", "split_close", "split_volume"))
        previous = data[day].get(k)
        if previous:
            assert previous[0] == obs[0]
            if previous[1] != obs[1]:
                assert obs[:2] == obs[2:]
                changes[day][k] = previous
        data[day][k] = obs
    assert {day: len(v) for day, v in changes.items()} == {"2026-12-09": 498, "2026-12-11": 323}
    days = sorted(data)
    assert list(sessions)[:-1] == [d for d in days if d >= min(sessions)]
    (split,) = [r for r in actions["SOXX"] if r["event"] == "split"]
    for day in list(sessions)[1:]:
        window = [t for t in days if t < day][-100:]
        assert len(window) == 100
        # Adjust earlier closes only once the split is known on the signal date.
        past = [
            data[t]["SOXX"][0] / (float(split["factor"]) if t < split["day"] <= window[-1] else 1)
            for t in window
        ]
        assert (past[-1] < sum(past) / 100) == (day in rank) == (sessions[day]["off"] == "True")

    def ranking(t, stale):
        window = [d for d in days if d < t][-64:]
        assert len(window) == 64
        signal = window[-1]
        eligible = {}
        for k in sorted(stocks):
            if retired.get(k, "9999") <= signal or k not in data[signal] or data[signal][k][0] < 10:
                continue
            history = [
                (changes.get(d, {}).get(k) if stale else None) or data[d].get(k) for d in window
            ]
            if None in history or median(c * v for c, v, _, _ in history[-20:]) < 50_000_000:
                continue
            prices = [q[2] for q in history[-21:]]
            volume = [q[3] for q in history]
            for event in actions[k]:
                boundary = event["day"]
                if event["event"] == "spinoff" and window[-21] < boundary <= signal:
                    prices = [
                        p / float(event["factor"]) if d < boundary else p
                        for d, p in zip(window[-21:], prices)
                    ]
            ret = [b / a - 1 for a, b in zip(prices, prices[1:])]
            mean = sum(ret) / 20
            sigma = sqrt(sum((x - mean) ** 2 for x in ret) / 19)
            if sigma < 0.006:
                continue
            eligible[k] = dict(
                close=history[-1][0],
                r1=ret[-1],
                volatility=sigma,
                rv=round(volume[-1] * 63 / sum(volume[:-1]), 11),
                pulse=round(sum(volume[-3:]) * 20 / sum(volume[-63:-3]), 11),
                cik=stocks[k]["cik"],
                industry=stocks[k]["sector"],
            )
        for field in ("rv", "pulse"):
            for i, k in enumerate(sorted(eligible, key=lambda k: -eligible[k][field]), 1):
                eligible[k][field + "_rank"] = i
        for row in eligible.values():
            row["score"] = round(1 / (7 + row["rv_rank"]) + 1 / (7 + row["pulse_rank"]), 12)
        top = sorted(eligible, key=lambda k: -eligible[k]["score"])[:40]
        return {k: dict(eligible[k], rank=i) for i, k in enumerate(top, 1)}

    stale_gap = Counter()
    changed_screens = {}
    held, carried, paper = set(), set(), set()
    common = []
    count = 0
    for t in list(sessions)[1:]:
        if t not in rank:
            held, carried = set(), set()
            continue
        current = ranking(t, False)
        assert current.keys() == rank[t].keys(), t
        for k, metrics in current.items():
            for key, v in metrics.items():
                stored = rank[t][k][key]
                if key in ("industry", "cik"):
                    assert v == stored, (t, k, key)
                else:
                    assert abs(v - float(stored)) < 1e-10, (t, k, key)
            count += 1
        stale = ranking(t, True) if t > min(changes) else current
        for a, b in zip(current, stale):
            if a != b:
                stale_gap[t] += 1
        if stale_gap[t]:
            changed_screens[t] = stale
        held, carried = pick(current, held), pick(stale, carried)
        assert held == carried, t
        if t in saved:
            paper = pick(stale, paper)
            assert paper == saved[t].keys()
            common.append(len(held & paper))
    assert stale_gap == {"2026-12-10": 2, "2026-12-14": 5, "2026-12-16": 3}
    assert count == 2840 and common == [2, 3, 3, 4, 3, 5, 5, 5, 5]
    print(
        "regime",
        len(sessions) - 1,
        "rank entries",
        count,
        "older volumes changed places",
        dict(stale_gap),
    )
    print("common five-stock names, carried vs 14 December start", common)
    return changed_screens
