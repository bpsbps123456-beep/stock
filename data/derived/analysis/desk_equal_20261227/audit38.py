"""Offline reconciliation in nominal dollars. No imports of strategy or backtest modules."""

import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "desk_dec_five_20261226"
sys.path.insert(0, str(PRIOR))
import audit37 as z  # noqa: E402

H2 = "2026-07-01"
NOV, DEC, LIVE, END = z.NOV, z.DEC, z.LIVE, z.END
MAIN = ("base", "five", "four")
SPAN = {
    "H2": (H2, END),
    "Q4": ("2026-10-01", END),
    "NovPlus": (NOV, END),
    "Nov": (NOV, "2026-11-30"),
    "Dec": (DEC, END),
    "early": (DEC, "2026-12-11"),
    "late": (LIVE, END),
}
check = z.check


def table(name):
    with (HERE / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def initialize():
    if not __debug__:
        raise RuntimeError("Run without -O")
    for source in ("inputs", "sensitivity"):
        m = json.loads((HERE / (source + "_manifest.json")).read_bytes())
        checks = []
        for r in m["files"]:
            p = z.ROOT / r["path"]
            assert z.ROOT in p.resolve().parents and not Path(r["path"]).is_absolute()
            blob = p.read_bytes()
            assert len(blob) == r["bytes"] and hashlib.sha256(blob).hexdigest() == r["sha256"], r
            if p.suffix == ".csv":
                assert len(blob.splitlines()) == r["rows"]
            checks.append(r["path"] + " " + r["sha256"])
        assert hashlib.sha256("\n".join(checks).encode()).hexdigest() == m["combined_sha256"]
        print(source, m["combined_sha256"][:12])
    z.validate_hashes()
    z.setup()
    z.old_screens.update(z.check_signals(z.rows, z.sessions, z.ranks, z.grouped("saved")))
    for r in table("switch_quotes"):
        key = (r["day"], r["ticker"], int(r["minute"]))
        b, a = float(r["bid"]), float(r["ask"])
        assert key not in z.quotes and 0 < b <= a and 0 <= float(r["lag"]) < 540
        z.quotes[key] = (b, a)
    for r in table("extra_fills"):
        key = r["day"], r["ticker"], int(r["minute"]), int(r["cents"])
        assert key not in z.exits
        assert 1 <= int(r["checked"]) <= int(r["qualifying"]) and r["first"] <= r["last"]
        if float(r["last_bid"]) < key[3] / 100:
            assert r["checked"] == r["qualifying"]
        if key[2] == 15:
            check(r["active_bid"], z.quotes[key[:3]][0])
        z.exits[key] = tuple(float(r[k]) for k in ("first_bid", "last_bid", "active_bid"))
    print("Verified quotes", len(z.quotes), "trigger evidence", len(z.exits))


def target(day, roster, rule):
    if rule.startswith(("base", "mix")):
        inv = z.allocation(day, roster, False)
        fraction = int(rule[3:]) / 100 if rule.startswith("mix") else 0
        return {k: (1 - fraction) * v + fraction * 0.2 for k, v in inv.items()}
    if rule.startswith("drop"):
        omit = sorted(roster, key=lambda k: int(z.ranks[day][k]["rank"]))[int(rule[4]) - 1]
        return {k: int(rule[-2:]) / 100 for k in roster if k != omit}
    return dict.fromkeys(roster, 0.2 if rule == "four_cash" else 1 / len(roster))


def advance(day, mode, j, state, rule, fill, track=False):
    # Track cost dollars separately from shares, including partial sales. No unit resets.
    cash, pos, prior, shadow = state
    screen = z.ranks.get(day, {})
    marks = z.paper[day] if mode == "paper" else z.prices[day]

    def price(k, buy=False):
        if not j or not screen:
            return float(marks[k]["open" if mode == "paper" else "o"])
        q = z.quotes[day, k, j]
        if isinstance(mode, tuple):
            alpha = mode[1] / 100
            return (q[int(buy)] * alpha + (1 - alpha) * sum(q) / 2) * float(marks[k]["factor"])
        return (sum(q) / 2 if mode == "mid" else q[int(buy)]) * float(marks[k]["factor"])

    weights = None
    ref = names = ()
    if screen:
        force = False
        if rule in ("extra_clock", "skip_same"):
            ref = z.roster(day, shadow, 5, 25)
            force = ref != shadow and rule == "extra_clock"
        if rule == "skip_same":
            names = prior
            if ref != shadow:
                names = tuple(sorted(sorted(ref, key=lambda k: int(screen[k]["rank"]))[:4]))
        else:
            n = 4 if rule.startswith("four") or rule == "extra_clock" else 5
            names = z.roster(day, prior, n, 25)
        if not ref:
            ref = names
        if names != prior or force:
            weights = target(day, names, rule)
    elif day in z.weights:
        weights = {k: float(r["weight"]) for k, r in z.weights[day].items()}
    portfolio = pos.copy()
    if weights is not None:
        value = cash + sum(q * price(k) for k, (q, _) in pos.items())
        for k, (q, basis) in pos.items():
            part = min(q, value * weights.get(k, 0) / price(k))
            if part < q:
                cash += (q - part) * price(k)
                if part:
                    portfolio[k] = (part, basis * part / q)
                else:
                    del portfolio[k]
        for k, w in weights.items():
            q, basis = portfolio.get(k, (0, 0))
            need = max(0, w * value - q * price(k))
            if need > 0:
                cash -= need
                portfolio[k] = (q + need / price(k, True), basis + need)
        check(cash, value * (1 - sum(weights.values())))
    if screen and not rule.endswith("_off"):
        mins = 25 if j == 15 else 15
        for k, (shares, basis) in list(portfolio.items()):
            factor = float(z.prices[day][k]["factor"])
            vol = min(0.12, max(0.01, float(screen[k]["volatility"])))
            ticks = math.ceil(100 * basis / shares / factor * (1 + vol) - 1e-8)
            if float(z.highs[day][k]["high" + str(mins)]) * 100 + 1e-7 < ticks + 1:
                continue
            sale = ticks / 100
            if track:
                EVIDENCE.add((day, k, mins, ticks))
            if fill != "usual":
                key = day, k, mins, ticks
                first, last, active = z.exits[key]
                if (first if fill == "first" else last) < sale:
                    continue
                if fill == "better":
                    sale = max(sale, active)
            cash += sale * shares * factor
            del portfolio[k]
    assert cash >= -1e-9
    nav = cash + sum(
        q * float(marks[k]["close" if mode == "paper" else "c"]) for k, (q, _) in portfolio.items()
    )
    return (cash, portfolio, names, ref), nav * (1 if mode == "paper" else z.fx[day])


EVIDENCE = set()


@lru_cache(None)
def history(mode, j):
    pos = {}
    for k, v in z.weights["2026-06-29"].items():
        q = float(v["weight"]) / float(z.seed["2026-06-29", k]["open"])
        pos[k] = q, q * float(z.seed["2026-06-30", k]["close"])
    item = (0, pos, (), ()), sum(c for _, c in pos.values()) * z.fx["2026-06-30"]
    h = []
    for day in z.dates:
        h.append(item)
        item = advance(day, mode, j, item[0], "base", "usual")
    return h


@lru_cache(None)
def series(mode, origin, start, rule, fill="usual", events=()):
    i = z.dates.index(start)
    change = dict(events)
    legs = {}
    for j in z.TIMES if mode not in ("paper", "open") else (0,):
        if origin == "cash":
            state = (1, {}, (), ())
            initial = 1 if mode == "paper" else z.fx[list(z.sessions)[i]]
        else:
            state, initial = history(mode[0] if isinstance(mode, tuple) else mode, j)[i]
            if origin == "reset":
                state = (*state[:2], (), ())
        nav = [initial]
        current = rule
        compare = rule in (*MAIN, *(f"drop{i}_25" for i in range(1, 6)), "extra_clock", "skip_same")
        track = mode == "paper" or (
            mode == "book" and origin == "keep" and start >= NOV and compare
        )
        for d in z.dates[i:]:
            current = change.get(d, current)
            state, amount = advance(d, mode, j, state, current, fill, track)
            nav.append(amount)
        legs[j] = nav
    pool = [sum(x) for x in zip(*legs.values())]
    return pool, legs


def gain(levels):
    return levels[-1] / levels[0] - 1


def draw(levels):
    return min(x / y - 1 for x, y in zip(levels, accumulate(levels, max)))


def clip(nav, start, begin, end):
    offset = z.dates.index(start)
    return nav[z.dates.index(begin) - offset : z.dates.index(end) - offset + 2]


def profiles():
    for n, r in enumerate(table("profiles"), 1):
        start = r["anchor"]
        a, b = SPAN[r["period"]]
        nav, legs = series(r["mode"], r["origin"], start, r["rule"])
        x = clip(nav, start, a, b)
        assert len(x) == int(r["days"]) + 1
        check(gain(x), r["gain"])
        check(draw(x), r["dd"])
        changes = [v / u - 1 for u, v in zip(x, x[1:])]
        check(min(changes), r["worst"])
        check(max(changes), r["best"])
        for j, leg in legs.items():
            check(gain(clip(leg, start, a, b)), r["m" + str(j)])
    assert n == 2040
    print("Reconciled profiles", n, flush=True)


def sensitivity():
    for n, r in enumerate(table("sensitivity"), 1):
        start = r["start"]
        nav, legs = series(r["mode"], "keep", start, r["rule"], r["fill"])
        steps = int(r["days"])
        assert z.dates[z.dates.index(start) + steps - 1] == r["end"]
        check(gain(nav[: steps + 1]), r["gain"])
        check(draw(nav[: steps + 1]), r["dd"])
        if len(legs) > 1:
            for j, x in legs.items():
                check(gain(x[: steps + 1]), r["m" + str(j)])
    assert n == 7200
    for r in table("sensitivity_daily"):
        nav, _ = series(r["mode"], "keep", r["start"], r["rule"], r["fill"])
        i = z.dates.index(r["day"]) - z.dates.index(r["start"])
        check(nav[i + 1] / nav[i] - 1, r["krw"])
    marks = [float(r["nav_krw"]) for r in z.rows("account")][-10:]
    original = series("paper", "cash", LIVE, "base")[0]
    assert len(original) == len(marks) == 10
    for u, r in enumerate(table("adoption"), 1):
        nav = series("paper", "cash", LIVE, r["rule"], r["fill"])[0]
        combined = [a * b / c for a, b, c in zip(nav, marks, original)]
        check(gain(combined), r["gain"])
        check(draw(combined), r["dd"])
    assert u == 40
    used = {(r["day"], r["ticker"], int(r["minute"]), int(r["cents"])) for r in table("evidence")}
    assert EVIDENCE == used, (
        len(EVIDENCE),
        len(used),
        list(used - EVIDENCE)[:3],
        list(EVIDENCE - used)[:3],
    )
    print("Reconciled execution cases", n, "paper", u, "trigger keys", len(used), flush=True)


def training():
    book = {d["day"]: d for d in table("walk_daily")}
    records = defaultdict(list)
    for i, r in enumerate(table("selections"), 1):
        mode, group, metric, freq, shift = [
            r[k] for k in ("mode", "group", "metric", "freq", "shift")
        ]
        date = r["date"]
        last = z.dates.index(date)
        assert z.dates[last - 1] == r["last"] and date >= "2026-09-01"
        count = int(freq[1:])
        if freq.startswith("d"):
            assert z.dates[last - count] == r["begin"]
            assert (last - z.dates.index("2026-09-01")) % 5 == int(shift)
        else:
            months = sorted({d[:7] for d in z.dates[:last]})
            assert months[-1] != date[:7]
            assert r["begin"] == next(d for d in z.dates if d[:7] == months[-count])
        scores = {}
        for k in MAIN if group == "all" else MAIN[1:]:
            nav = series(mode, "fixed", H2, k)[0]
            sub = nav[z.dates.index(r["begin"]) : last + 1]
            scores[k] = gain(sub) + (draw(sub) if metric == "score" else 0)
            check(scores[k], r[k])
        chosen = next(k for k in scores if scores[k] >= max(scores.values()) - 1e-12)
        assert chosen == r["chosen"]
        previous = records[mode, group, metric, freq, shift]
        assert not previous or previous[-1][0] < date
        assert int(r["change"]) == (chosen != (previous[-1][1] if previous else "base"))
        previous.append((date, chosen))
    assert len(records) == 136 and i == 2008
    for tags, events in records.items():
        nav = series(tags[0], "fixed", H2, "base", events=tuple(events))[0]
        key = "_".join(tags)
        for t, day in enumerate(z.dates):
            check(nav[t + 1] / nav[t] - 1, book[day][key])
    print("Verified past-only decisions", i, "schedules", len(records), flush=True)


def attribution():
    scopes = {
        "nov": ("keep", NOV, "Nov"),
        "novplus": ("keep", NOV, "NovPlus"),
        "dec": ("keep", DEC, "Dec"),
        "late": ("keep", LIVE, "late"),
        "dec_reset": ("reset", DEC, "Dec"),
        "dec_fixed": ("fixed", H2, "Dec"),
        "nov_fixed": ("fixed", H2, "Nov"),
    }
    paper = {r["rule"]: float(r["gain"]) for r in table("adoption") if r["fill"] == "usual"}

    # The adoption ledger has ten rows per fill. Recompute absent lower-exposure controls separately.
    def result(mode, scope, k):
        if scope == "paper":
            if k in paper:
                return paper[k]
            reference = series("paper", "cash", LIVE, "base")[0]
            nav = series("paper", "cash", LIVE, k)[0]
            return (1 + paper["base"]) * (1 + gain(nav)) / (1 + gain(reference)) - 1
        origin, anchor, window = scopes[scope]
        return gain(clip(series(mode, origin, anchor, k)[0], anchor, *SPAN[window]))

    for name in ("stocks", "dates", "roles"):
        splits = defaultdict(float)
        for r in table(name):
            mode, scope, pair = r["mode"], r["scope"], r["pair"]
            amount = float(r["amount"])
            if name != "roles":
                check(amount, float(r["left"]) - float(r["right"]))
                check(amount, sum(float(r[k]) for k in ("night", "hold", "exit", "spread")))
            splits[mode, scope, pair] += amount
        for (m, w, p), v in splits.items():
            x, y = p.split("-")
            check(v, result(m, w, x) - result(m, w, y))
        print(name, "reconciled", len(splits))


def postponed():
    marks = [float(r["nav_krw"]) for r in z.rows("account")][-10:]
    original = series("paper", "cash", LIVE, "base")[0]
    for count, r in enumerate(table("adopt_starts"), 1):
        mode = r["mode"]
        shifts = ((r["start"], r["rule"]),)
        nav = series(mode, "cash", LIVE, "base", events=shifts)[0]
        current = series(mode, "cash", LIVE, "base")[0]
        if mode == "paper":
            nav = [a * b / c for a, b, c in zip(nav, marks, original)]
            current = marks
        sub = clip(nav, LIVE, r["start"], r["end"])
        check(gain(sub), r["gain"])
        check(draw(sub), r["dd"])
        check(gain(nav), r["full"])
        check(gain(clip(current, LIVE, r["start"], r["end"])), r["base"])
    assert count == 210
    for axis in ("day", "ticker"):
        totals = defaultdict(float)
        for r in table("reset_" + axis):
            check(r["amount"], float(r["keep_gap"]) - float(r["reset_gap"]))
            check(r["amount"], float(r["left"]) - float(r["right"]))
            totals[r["mode"]] += float(r["amount"])
        for m, amt in totals.items():

            def delta(k):
                return gain(series(m, "keep", DEC, k)[0]) - gain(series(m, "reset", DEC, k)[0])

            check(amt, delta("four") - delta("five"))
    print("Verified delayed adoption", count, "and switching differences")


def additional_checks():
    totals = defaultdict(float)
    for r in table("quote_trades"):
        tag = r["origin"], r["anchor"], r["rule"]
        bid, ask = z.quotes[r["day"], r["ticker"], int(r["minute"])]
        assert 0 <= float(r["lag"]) < 60
        check(bid, r["bid"])
        check(ask, r["ask"])
        check((ask - bid) / (ask + bid) * float(r["gross"]), r["half"])
        for end in ("2026-11-30", END):
            if r["day"] <= end:
                totals[tag, end, r["side"]] += float(r["half"])
    for count, r in enumerate(table("spread"), 1):
        start = r["start"]
        account = r["origin"], start, r["rule"]
        nav = series((r["history"], int(r["cross"])), *account)[0]
        x = clip(nav, start, start, r["end"])
        check(gain(x), r["gain"])
        check(draw(x), r["dd"])
        if r["half"]:
            fx = z.fx[r["end"]] / z.fx[list(z.sessions)[z.dates.index(start)]]
            for side in ("buy", "sell"):
                check(totals[account, r["end"], side] * fx, r[side])
            check(float(r["buy"]) + float(r["sell"]), r["half"])
    assert count == 265
    for r in table("rank_mean"):
        a = [float(r[f"drop{j}_25"]) for j in range(1, 6)]
        check(sum(a[1:4]) / 3, r["middle"])
        check(sum(a) / 5, r["average"])
        check(sum(a) / 5 - float(r["five"]), r["gap"])
        check(sum(float(r[k]) for k in ("night", "hold", "exit", "spread")), r["gap"])
    checks = defaultdict(set)
    for r in table("adoption_proof"):
        key = (r["day"], r["ticker"], int(r["minute"]), round(100 * float(r["limit"])))
        first, last, active = z.exits[key]
        check(r["first_bid"], first)
        check(r["final_bid"], last)
        check(r["active_bid"], active)
        allowed = r["fill"] == "usual" or (first if r["fill"] == "first" else last) >= key[-1] / 100
        assert allowed == (r["sold"] == "True")
        if allowed:
            checks[r["rule"], r["fill"]].add(key)
    ok = checks["drop5_25", "usual"]
    assert len(ok) == 7 and ok == checks["drop5_25", "retry"]
    assert sum(z.exits[k][0] < k[-1] / 100 for k in ok) == 3
    print("Checked price scenarios", count, "and reviewer diagnostics")


def check_bridge():
    log = list(z.rows("account"))
    weights = {r["date"]: float(r["nav_krw"]) for r in log}
    prior = weights["2026-12-11"] / weights["2026-11-30"] - 1
    nav = weights[END] / weights["2026-11-30"] - 1
    expected = series("paper", "cash", LIVE, "base")[0]
    for i, r in enumerate(table("account_bridge"), 1):
        alt = series("paper", "cash", LIVE, r["rule"], r["fill"])[0]
        level = weights[END] * alt[-1] / expected[-1]
        check(prior, r["prior"])
        check(level / weights["2026-12-11"] - 1, r["late"])
        check(level / weights["2026-11-30"] - 1, r["dec"])
        check(level / weights["2026-11-30"] - 1 - nav, r["gap"])
        check(level / weights["2026-11-01"] - 1, r["full"])
    assert i == 40
    print("Checked 40 monthly paper bridges")


if __name__ == "__main__":
    initialize()
    profiles()
    sensitivity()
    training()
    attribution()
    postponed()
    additional_checks()
    check_bridge()
