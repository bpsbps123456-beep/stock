"""Read-only control. Reconstruct the published paths without importing the simulator."""

import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
from statistics import median

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "desk_recovery_20261226"
ROOT = HERE.parents[3]
sys.path[:0] = [str(PREV), str(ROOT)]
from review_check import rows, grouped, target_weights  # noqa: E402
from review_ranks import check_signals  # noqa: E402

NOV = "2026-11-02"
DEC = "2026-12-01"
LIVE = "2026-12-14"
END = "2026-12-24"
TIMES = (1, 5, 15)


def validate_hashes():
    seen = set()

    def verify(f):
        if f in seen:
            return
        seen.add(f)
        table = json.loads(f.read_bytes())
        computed = []
        for r in table["files"]:
            src = ROOT / r["path"]
            assert ROOT in src.resolve().parents and not Path(r["path"]).is_absolute()
            raw = src.read_bytes()
            assert len(raw) == r["bytes"] and hashlib.sha256(raw).hexdigest() == r["sha256"], r
            if r["rows"] is not None and src.suffix == ".csv":
                assert len(raw.splitlines()) == r["rows"]
            computed.append(r["path"] + " " + r["sha256"])
            if src.name.endswith("manifest.json"):
                verify(src)
        assert hashlib.sha256("\n".join(computed).encode()).hexdigest() == table["combined_sha256"]

    verify(HERE / "rolling_manifest.json")
    print("Verified nested input lists", len(seen))


def result(name):
    with (HERE / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(a, b, eps=3e-10):
    assert abs(float(a) - float(b)) < eps, (a, b)


def sum_path(a, b, c):
    return [u + v + w for u, v, w in zip(a, b, c)]


def setup():
    global sessions, dates, highs, ranks, prices, weights, seed, quotes, exits, paper, fx
    sessions = {r["day"]: r for r in rows("sessions")}
    dates = list(sessions)[1:]
    fx = {d: float(row["fx"]) for d, row in sessions.items()}
    assert len(dates) == 124 and len([t for t in dates if t >= DEC]) == 18
    highs, ranks, prices, weights, paper = map(
        grouped, ("highs", "ranks", "prices", "attack", "desk_marks")
    )
    seed = {(r["date"], r["symbol"]): r for r in rows("seed")}
    quotes = {}
    for case in ("quotes", "late_quotes", "transition", "supplement"):
        for r in result(case) if case == "supplement" else rows(case):
            key = (r["day"], r["ticker"], int(r["minute"]))
            bid, ask = map(float, (r["bid"], r["ask"]))
            assert key not in quotes and 0 < bid <= ask
            quotes[key] = (bid, ask)
    exits = {}
    for case in ("review_fills", "fills", "extra_fills", "keep_fills", "rolling_fills"):
        for r in rows(case) if case == "review_fills" else result(case):
            key = r["day"], r["ticker"], int(r["minute"]), int(r["cents"])
            assert key not in exits
            assert int(r["checked"]) <= int(r["qualifying"]) and r["first"] <= r["last"]
            if float(r["last_bid"]) < key[3] / 100:
                assert r["qualifying"] == r["checked"]
            if key[2] == 15:
                check(r["active_bid"], quotes[key[:3]][0])
            exits[key] = tuple(float(r[k]) for k in ("first_bid", "last_bid", "active_bid"))
    print("Quotations", len(quotes), "trigger evidence", len(exits))


# Use explicit rules rather than loading the selected simulation objects.
# count, eligibility rank, lock after exit, multiple on up/down, equal weights.
BASE = (5, 25, False, 1.0, 1.0, False)
A = (4, 25, False, 1.0, 1.0, True)
B = (4, 20, True, 1.0, 1.0, True)
C = (5, 25, False, 0.0, 1.0, False)
D = (5, 25, False, 0.0, 0.8, False)
EQUAL = (*BASE[:5], True)
DLOCK = (5, 25, True, 0.0, 0.8, False)
CODES = {
    "0": BASE,
    "A": A,
    "B": B,
    "C": C,
    "D": D,
    "E": D,
    "F": (5, 35, False, 1.0, 1.0, False),
    "equal": EQUAL,
    "lock": (5, 25, True, 1.0, 1.0, False),
    "Alock": (4, 25, True, 1.0, 1.0, True),
    "AC": (4, 25, False, 0.0, 1.0, True),
    "AD": (4, 25, False, 0.0, 0.8, True),
    "BC": (4, 20, True, 0.0, 1.0, True),
    "BD": (4, 20, True, 0.0, 0.8, True),
    "Dlock": DLOCK,
}
MOVES = {
    "B": (
        ("2026-09-01", (5, 10, True, 1.0, 1.0, False)),
        ("2026-10-01", (4, 35, False, 1.0, 1.0, True)),
        (NOV, (4, 35, False, 0.8, 0.8, True)),
    ),
    "E": (
        ("2026-09-01", (5, 25, False, "volatile", 1.2, False)),
        ("2026-10-01", (5, 25, False, 1.2, 1.0, False)),
        (NOV, (5, 25, False, "volatile", 0.8, False)),
    ),
}


def rule_map(code):
    if code == "live":
        return ()
    if code == "reset":
        return ((DEC, BASE),)
    if code == "moving_reset":
        return tuple((t, BASE) for t in ("2026-09-01", "2026-10-01", NOV, DEC))
    tag = next(a for a in ("raw", "match", "hold", "fixed", "keep", "switch") if code.startswith(a))
    k = code[len(tag) :]
    history = MOVES.get(k, ()) if tag in ("match", "raw", "hold") else ()
    if tag == "hold":
        return history
    return history + ((dates[0] if tag == "fixed" else DEC, BASE if tag == "match" else CODES[k]),)


old_screens = {}
old_comparisons = set()


@lru_cache(None)
def roster(day, prior, n, cut):
    current = pick_order(ranks[day], prior, n, cut)
    if day in old_screens:
        earlier = old_screens[day]
        assert pick_order(earlier, prior, n, cut) == current, (day, prior, n, cut)
        for k in current:
            for key in ("volatility", "r1"):
                check(earlier[k][key], ranks[day][k][key])
        old_comparisons.add((day, prior, n, cut))
    return current


def pick_order(g, prior, n, cut):
    ordered = sorted(g, key=lambda k: int(g[k]["rank"]))
    names = [k for k in ordered if k in prior and int(g[k]["rank"]) <= cut][:n]
    for k in ordered:
        if len(names) == n:
            break
        if any(g[k]["cik"] == g[v]["cik"] for v in names):
            continue
        if sum(g[k]["industry"] == g[v]["industry"] for v in names) >= 2:
            continue
        names.append(k)
    assert len(names) == n
    return tuple(sorted(names))


@lru_cache(None)
def allocation(day, names, even):
    if even:
        return {k: 1 / len(names) for k in names}
    return target_weights(ranks[day], names)


@lru_cache(maxsize=192)
def path(
    events, minute, kind="usual", keep=False, trigger=DEC, desk=False, cash_start="", late="quotes"
):
    event = dict(events)
    first = cash_start or dates[0]
    funds, positions = 1.0, {}
    if not cash_start:
        funds = 0
        for k, r in weights["2026-06-29"].items():
            positions[k] = (
                float(r["weight"]) / float(seed["2026-06-29", k]["open"]),
                float(seed["2026-06-30", k]["close"]),
            )
    days = list(sessions)
    yesterday = days[days.index(first) - 1]
    nav = [(funds + sum(q * c for q, c in positions.values())) * (1 if desk else fx[yesterday])]
    universe = ()
    sold = set()
    rule = BASE
    for day in dates[dates.index(first) :]:
        if day in event:
            rule = event[day]
            if not keep:
                universe = ()
                sold.clear()
        n, cut, locked, up, dn, even = rule
        g = ranks[day] if day in ranks else {}
        values = paper[day] if desk else prices[day]

        def exchange(k, side=0):
            if minute and g:
                if day >= LIVE and late in ("open", "open15"):
                    return float(values[k]["o"])
                quote = quotes[day, k, minute]
                price = sum(quote) / 2 if day >= LIVE and late == "midpoint" else quote[side]
                return price * float(values[k]["factor"])
            return float(values[k]["open" if desk else "o"])

        targets = None
        if g:
            current = roster(day, universe, n, cut)
            sold.intersection_update(current)
            if current != universe:
                targets = {
                    k: w
                    for k, w in allocation(day, current, even).items()
                    if not (locked and k in sold)
                }
            universe = current
        else:
            universe = ()
            sold.clear()
            if day in weights:
                targets = {k: float(r["weight"]) for k, r in weights[day].items()}
        if targets is not None:
            capital = funds + sum(q * exchange(k) for k, (q, _) in positions.items())
            funds = capital * (1 - sum(targets.values()))
            new = {}
            for k, w in targets.items():
                q, c = positions.get(k, (0.0, 0.0))
                add = capital * w - q * exchange(k)
                if add > 0:
                    m = q + add / exchange(k, 1)
                    new[k] = m, (q * c + add) / m
                else:
                    new[k] = capital * w / exchange(k), c
            sold.difference_update(new)
            positions = new
        if g:
            for k, (q, c) in list(positions.items()):
                vol = float(g[k]["volatility"])
                if up == "volatile":
                    mul = dn if vol >= 0.03 else (1 if dn == 1.2 else 0)
                else:
                    mul = up if float(g[k]["r1"]) > 0 else dn
                if not mul:
                    continue
                factor = float(prices[day][k]["factor"])
                limit = math.ceil(c / factor * 100 * (1 + min(0.12, max(0.01, vol * mul))) - 1e-8)
                clock = 25 if minute == 15 and not (day >= LIVE and late == "open15") else 15
                if float(highs[day][k]["high" + str(clock)]) * 100 + 1e-7 < limit + 1:
                    continue
                v = limit / 100
                if kind != "usual" and day >= trigger:
                    a, b, active = exits[day, k, clock, limit]
                    if (a if kind == "first" else b) < v:
                        continue
                    if kind == "better":
                        v = max(v, active)
                funds += v * q * factor
                del positions[k]
                sold.add(k)
        assert funds > -1e-9
        gross = funds + sum(
            q * float(values[k]["close" if desk else "c"]) for k, (q, _) in positions.items()
        )
        nav.append(gross * (1 if desk else fx[day]))
    return nav


def decode(code):
    controls = {
        "equal": EQUAL,
        "all08": (5, 25, False, 0.8, 0.8, False),
        "off": (5, 25, False, 0.0, 0.0, False),
        "down_off": (5, 25, False, 1.0, 0.0, False),
        "long": CODES["F"],
    }
    if code in controls:
        return controls[code]
    n, h, lock, mode = code.split("_")
    return (
        int(n),
        int(h),
        lock == "1",
        float(mode == "all"),
        0.8 if mode == "up08" else 1.0,
        n == "4",
    )


def full_paths():
    table = result("daily")
    assert [r[""] for r in table] == dates
    n = 0
    for name in table[0]:
        if not name:
            continue
        ev = rule_map(name)
        nav = sum_path(*(path(ev, j, keep=name.startswith("keep")) for j in TIMES))
        for row, a, b in zip(table, nav, nav[1:]):
            try:
                check(row[name], b / a - 1)
            except AssertionError as e:
                raise AssertionError((name, row[""], e)) from e
            n += 1
    print("Matched individual daily returns", n, flush=True)


def execution():
    table = result("stress")
    for r in table:
        name = r["plan"]
        start = ""
        retain = False
        if name.startswith("x"):
            retain = name.startswith("xkeep")
            start = LIVE if name.startswith("xnew") else ""
            key = name[5:] if retain else name[4:] if start else name[1:]
            ev = ((start or DEC, decode(key)),)
        elif name.startswith("fresh"):
            start = LIVE
            ev = ((start, CODES[name[5:]]),)
        else:
            retain = name.startswith("keep")
            ev = rule_map(name)
        n = dates.index(DEC) if not start else 0
        legs = [path(ev, j, r["method"], retain, cash_start=start) for j in (0, *TIMES)]
        nav = sum_path(*legs[1:])
        for k, v in zip(["open", "m1", "m5", "m15", "composite"], legs + [nav]):
            try:
                check(r[k], v[-1] / v[n] - 1)
            except AssertionError as ex:
                raise AssertionError((name, k, r["method"], ex)) from ex
        check(r["late"], nav[-1] / nav[-10] - 1)
    print("Matched execution scenarios", len(table), flush=True)


def paper_paths():
    account = {r["date"]: float(r["nav_krw"]) for r in rows("account")}
    orig = path(((LIVE, BASE),), 0, desk=True, cash_start=LIVE)
    results = result("paper_daily")
    assert len(results) == 9
    for col in results[0]:
        if col == "date":
            continue
        method, k = col.split("_", 1)
        leg = path(((LIVE, CODES[k]),), 0, method, desk=True, cash_start=LIVE)
        prev = dates[dates.index(LIVE) - 1]
        for i, row in enumerate(results):
            today = row["date"]
            check(
                row[col],
                account[today] / account[prev] * (leg[i + 1] / leg[i]) / (orig[i + 1] / orig[i])
                - 1,
            )
            prev = today
    print("Matched paper returns", (len(results[0]) - 1) * 9, flush=True)


def windows():
    table = result("rolling")
    previous = {}
    for r in table:
        d = r["start"]
        k = r["rule"]
        t = dates.index(d)
        end = dates.index(r["end"]) + 1

        def nav(rule):
            job = d, rule, r["method"]
            if job not in previous:
                previous[job] = sum_path(
                    *(path(((d, rule),), j, r["method"], True, d) for j in TIMES)
                )
            z = previous[job]
            return z[end] / z[t] - 1

        try:
            check(r["own"], nav(CODES[k]))
            check(r["base"], nav(BASE))
            check(r["gap"], nav(CODES[k]) - nav(BASE))
        except AssertionError as e:
            raise AssertionError((r, e)) from e
    print("Matched rolling comparisons", len(table), flush=True)
    for r in result("rolling_summary"):
        sub = [
            float(u["gap"])
            for u in table
            if u["rule"] == r["rule"]
            and u["method"] == r["method"]
            and u["horizon"] == r["horizon"]
            and r["month"] in ("all", "Nov" if u["start"] < DEC else "Dec")
        ]
        check(r["median"], median(sub))
        assert int(r["wins"]) == sum(v > 1e-11 for v in sub)


def check_split():
    def gain(nav):
        return nav[-1] / nav[0] - 1

    def score(nav):
        return gain(nav) + min(v / max(nav[: i + 1]) - 1 for i, v in enumerate(nav))

    out = result("split")
    assert len(out) == 29
    for row in out:
        rule = decode(row["rule"])
        for mode in ("new", "keep", "cash"):

            def simulate(day):
                return sum_path(
                    *(
                        path(
                            ((day, rule),),
                            j,
                            keep=mode == "keep",
                            cash_start=LIVE if mode == "cash" else "",
                        )
                        for j in TIMES
                    )
                )

            start = simulate(LIVE)
            check(row[mode], gain(start[-10:]))
            if mode == "cash":
                continue
            dec = simulate(DEC)
            check(row[mode + "_early_score"], score(dec[-19:-9]))
            check(row[mode + "_continued"], gain(dec[-10:]))
    print("Matched split-day returns and scores", len(out) * 7)


def check_bridge():
    paper_rets = result("paper_daily")
    table = defaultdict(list)
    for r in result("late_daily"):
        table[r["origin"], r["method"], r["rule"]].append(r)
    summary = result("late_bridge")
    assert len(table) == len(summary) == 78
    for row in summary:
        start, method, k = row["origin"], row["method"], row["rule"]
        detail = table[start, method, k]
        assert [r["day"] for r in detail] == dates[-9:]
        if start == "paper":
            col = "usual_" + ("D" if k == "E" else k)
            values = [float(r[col]) for r in paper_rets]
        elif method == "desk":
            nav = path(((LIVE, CODES[k]),), 0, desk=True, cash_start=LIVE)
            values = [
                b / a * fx[d] / fx[prev] - 1
                for a, b, prev, d in zip(nav, nav[1:], dates[-10:], dates[-9:])
            ]
        else:
            cash = start == "cash"
            label = {"0": "live", "equal": "fixedequal"}.get(k, "raw" + k)
            ev = ((LIVE, CODES[k]),) if cash else rule_map(label)
            nav = sum_path(
                *(path(ev, j, cash_start=LIVE if cash else "", late=method) for j in TIMES)
            )[-10:]
            values = [b / a - 1 for a, b in zip(nav, nav[1:])]
        ref = table[start, method, "0"]
        for actual, saved, base in zip(values, detail, ref):
            check(saved["candidate"], actual)
            check(saved["reference"], float(base["candidate"]))
            check(saved["log_gap"], math.log1p(actual) - math.log1p(float(base["candidate"])))
        check(row["candidate"], math.prod(1 + x for x in values) - 1)
        check(row["reference"], math.prod(1 + float(r["candidate"]) for r in ref) - 1)
        check(row["gap"], float(row["candidate"]) - float(row["reference"]))
        check(row["log_gap"], sum(float(r["log_gap"]) for r in detail))
    print("Matched late-session daily returns", 9 * len(table))


def paper_leave_one_out():
    rows = result("paper_daily")
    assert len(rows) == 9
    scores = defaultdict(list)
    for method in ("usual", "first", "retry", "better"):
        for i in range(9):
            for code in ("A", "B", "C", "D", "equal"):

                def growth(label):
                    return math.prod(
                        1 + float(row[method + "_" + label]) for j, row in enumerate(rows) if i != j
                    )

                gap = growth(code) - growth("0")
                scores[code].append(gap)
                if code == "A":
                    assert (gap < 0) == (rows[i]["date"] == "2026-12-17")
    assert len(scores["equal"]) == 36 and min(scores["equal"]) > 0
    print(
        "One-day omissions, 4 fills (out of 36 each)",
        {k: sum(x > 0 for x in v) for k, v in scores.items()},
    )
    print("Smallest remaining equal-weight gap", min(scores["equal"]))


def reconciliation():
    table = result("profiles")
    main = {r[""]: float(r["Dec"]) for r in table}
    contribution = defaultdict(float)
    z = fx[END] / fx["2026-11-30"] - 1
    for r in result("contribution"):
        check(r["amount"], float(r["night"]) + float(r["intraday"]))
        contribution[r["plan"]] += float(r["amount"])
    for k, v in main.items():
        check(v, contribution[k] + z)
    for row in result("robust"):
        check(row["edge"], main[row["plan"]] - main[row["ref"]])
        check(row["edge"], float(row["night"]) + float(row["intraday"]))
    assert abs(main["switchE"] - main["switchD"]) < 1e-10 and main["rawD"] != main["rawE"]
    assert sum(main["raw" + k] > main["match" + k] for k in "ABCDEF") == 5
    assert [k for k in "ABCDEF" if main["raw" + k] > main["live"]] == ["A", "B"]
    print("Reconciled return attribution", len(main), flush=True)


if __name__ == "__main__":
    validate_hashes()
    setup()
    old_screens.update(check_signals(rows, sessions, ranks, grouped("saved")))
    for d, g in old_screens.items():
        assert all(str(v["rank"]) == ranks[d][k]["rank"] for k, v in g.items() if v["rank"] < 30)
    full_paths()
    execution()
    paper_paths()
    reconciliation()
    check_split()
    check_bridge()
    paper_leave_one_out()
    windows()
    assert {(d, n, c) for d, _, n, c in old_comparisons} >= {
        (d, n, c) for d in old_screens for n in (4, 5) for c in (20, 25)
    }
    print("Unchanged rosters under earlier volumes", len(old_comparisons))
