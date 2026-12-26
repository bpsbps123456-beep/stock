"""Independent checks for the fixed 2026-12-26 report, never used by the desk.

The cumulative and weekly checks adapt Claude Opus 5.6's Decimal verifier.
Ranks are first reconstructed from dated price and volume extracts. The checks
import neither the simulation nor the order logic, and write no results.
"""

from collections import defaultdict
import csv
from datetime import date
from decimal import Decimal as D, localcontext
from itertools import product
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from gbrc import manifest  # noqa: E402
from review_ranks import check_signals, pick  # noqa: E402

BASE = "pair.5.25.1.base"
ALT = "pair.5.25.1.if_loss_1_1.2"
NOV, DEC, FIRST, END = "2026-11-02", "2026-12-01", "2026-12-14", "2026-12-24"
MODES = list(product(("usual", "bid", "plus10"), ("open", "quotes")))


def rows(name):
    previous = {"attack", "stocks", "prior_events", "terminals", "actions", "close", "volume"}
    folder = HERE.parent / "defense_h2_20261212" if name in previous else HERE
    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def by_day(name, key="id"):
    source = rows(name)
    days = [r[key] for r in source]
    assert days == sorted(set(days)) and days[-1] == END, name
    return dict(zip(days, source))


def grouped(name):
    result = defaultdict(dict)
    for r in rows(name):
        assert r["ticker"] not in result[r["day"]]
        result[r["day"]][r["ticker"]] = r
    return result


def target_weights(screen, names):
    # Solve sum(min(.25, scale / volatility)) == 1 by bisection.
    low, high = 0, 1
    for _ in range(60):
        mid = (low + high) / 2
        weights = {k: min(0.25, mid / float(screen[k]["volatility"])) for k in sorted(names)}
        if sum(weights.values()) < 1:
            low = mid
        else:
            high = mid
    assert abs(sum(weights.values()) - 1) < 1e-12
    return weights


def ledger_check(comp, adoption):
    sessions = by_day("sessions", "day")
    days = list(sessions)
    assert days[1:] == list(comp) and len(comp) == 124
    rank, px, highs, weekly, saved, marks = map(
        grouped, ["ranks", "prices", "highs", "attack", "saved", "desk_marks"]
    )
    seed = {(r["date"], r["symbol"]): r for r in rows("seed")}
    quote = {}
    for file in ("quotes", "late_quotes", "transition"):
        for r in rows(file):
            key = r["day"], r["ticker"], int(r["minute"])
            assert key not in quote and 0 < float(r["bid"]) <= float(r["ask"])
            quote[key] = r
    bids = {
        (r["day"], r["ticker"], int(r["minute"]), int(r["cents"])): float(r["bid"])
        for r in rows("confirmed")
    }
    assert len(bids) == 326 and sum(100 * b + 1e-8 < key[-1] for key, b in bids.items()) == 102
    assert len(saved) == 9 and sum(map(len, saved.values())) == 45
    check_signals(rows, sessions, rank, saved)
    fills = {
        (r["day"], r["ticker"], int(r["minute"]), int(r["cents"])): r for r in rows("review_fills")
    }
    used = set()
    for key, f in fills.items():
        if key in bids:
            assert float(f["first_bid"]) == bids[key]
        assert f["first"] <= f["last"] and 1 <= int(f["checked"]) <= int(f["qualifying"])
        if float(f["last_bid"]) < key[-1] / 100:
            assert f["checked"] == f["qualifying"]

    def path(
        rule,
        exit_test,
        minute,
        *,
        paper=False,
        exact_split=False,
        rebuild=(),
        delay=False,
        start=None,
    ):
        last = days[0]
        cash, lots, reference = 1.0, {}, set()
        weights = {}
        nav = [1.0]
        if start is not None:
            assert not paper
            nav[0] = float(sessions[days[days.index(start) - 1]]["fx"])
        if not paper and start is None:
            cash = 0.0
            for k, r in weekly["2026-06-29"].items():
                qty = float(r["weight"]) / float(seed["2026-06-29", k]["open"])
                lots[k] = qty, float(seed[last, k]["close"])
            nav = [sum(q * b for q, b in lots.values()) * float(sessions[last]["fx"])]
        for day in adoption if paper else comp:
            if start and day < start:
                continue
            book = marks if paper else px
            screen = rank.get(day, {})
            plan = (
                {k: float(v["weight"]) for k, v in weekly[day].items()} if day in weekly else None
            )

            def scale(k):
                f = float(px[day][k]["factor"])
                return 1 / round(1 / f) if exact_split else f

            def price(k, side="bid"):
                if screen and minute:
                    if delay:
                        return float(highs[day][k][f"px{minute}"]) * scale(k)
                    return float(quote[day, k, minute][side]) * scale(k)
                return float(book[day][k]["open" if paper else "o"])

            # Treat numerically equal prices as ties across arithmetic implementations.
            losing = {
                k
                for k, (_, cost) in lots.items()
                if k in screen and float(book[last][k]["close" if paper else "c"]) < cost - 1e-9
            }
            old, reference = reference, set()
            if screen:
                if day in rebuild:
                    old = set()
                reference = pick(screen, old)
                if reference != old:
                    plan = weights = target_weights(screen, reference)
                if paper:
                    assert reference == saved[day].keys()
                    for k, r in saved[day].items():
                        assert abs(float(r["volatility"]) - float(screen[k]["volatility"])) < 1e-10
                        assert abs(float(r["high"]) - float(highs[day][k]["high15"])) < 1e-10
                        assert abs(float(r["weight"]) - weights[k]) < 1e-10
            if plan is not None:
                total = cash + sum(q * price(k) for k, (q, _) in lots.items())
                new = {}
                for k, w in plan.items():
                    q, cost = lots.get(k, (0.0, 0.0))
                    delta = total * w - q * price(k)
                    if delta > 0:
                        qty = q + delta / price(k, "ask")
                        new[k] = qty, (q * cost + delta) / qty
                    else:
                        new[k] = total * w / price(k), cost
                cash, lots = total * (1 - sum(plan.values())), new
                assert cash > -1e-10
            if screen:
                clock = 25 if minute == 15 else 15
                for k, (q, cost) in list(lots.items()):
                    vol = float(screen[k]["volatility"]) * (
                        1.2 if rule == ALT and k not in losing else 1.0
                    )
                    cents = math.ceil(
                        100 * cost / scale(k) * (1 + min(0.12, max(0.01, vol))) - 1e-8
                    )
                    high = float(highs[day][k][f"high{clock}"])
                    if high + 1e-9 < (cents + (10 if exit_test == "plus10" else 1)) / 100:
                        continue
                    if (
                        exit_test == "bid"
                        and day >= NOV
                        and bids[day, k, clock, cents] < cents / 100
                    ):
                        continue
                    payment = cents / 100
                    if day >= NOV and exit_test in {"first", "retry", "active", "both"}:
                        key = day, k, clock, cents
                        used.add(key)
                        evidence = fills[key]
                        if exit_test == "first" and float(evidence["first_bid"]) < payment:
                            continue
                        if exit_test in ("retry", "both") and float(evidence["last_bid"]) < payment:
                            continue
                        if exit_test in ("active", "both"):
                            payment = max(payment, float(evidence["active_bid"]))
                    if exit_test == "skip_two" and (day, k) in {
                        ("2026-12-17", "HBAN"),
                        ("2026-12-21", "ARE"),
                    }:
                        continue
                    cash += q * payment * scale(k)
                    del lots[k]
            value = cash + sum(
                q * float(book[day][k]["close" if paper else "c"]) for k, (q, _) in lots.items()
            )
            nav.append(value if paper else value * float(sessions[day]["fx"]))
            last = day
        return nav

    # Only a sensitivity test: replace close-based adjustment ratios with
    # exact reciprocal split factors for the conversion of intraday prices.
    errors, split_diff = [], []
    for rule in (BASE, ALT):
        paper = path(rule, "usual", 0, paper=True)
        assert all(
            abs(paper[i + 1] / paper[i] - 1 - float(r[rule])) < 1e-11
            for i, r in enumerate(adoption.values())
        )
        for test, mode in MODES:
            key = f"{rule}/{test}/{mode}"
            times = [1, 5, 15] if mode == "quotes" else [0]
            nav = list(map(sum, zip(*(path(rule, test, j) for j in times))))
            errors.extend(
                abs(nav[i + 1] / nav[i] - 1 - float(r[key])) for i, r in enumerate(comp.values())
            )
            if mode == "quotes":
                exact = list(map(sum, zip(*(path(rule, test, j, exact_split=True) for j in times))))
                for start in (NOV, DEC):
                    i = list(comp).index(start)
                    split_diff.append(abs(nav[-1] / nav[i] - exact[-1] / exact[i]))
    assert len(errors) == 1488 and max(errors) < 1e-11 and max(split_diff) < 1e-8
    print(
        "daily returns", len(errors), "max abs error", max(errors), "split check", max(split_diff)
    )

    check_execution(path, adoption, fills)
    assert used == fills.keys()
    check_starts(path)


def check_execution(path, adoption, fills):
    tape = rows("review_prints")
    assert [int(r["at_or_above"]) for r in tape] == [21, 70, 266]
    for r in tape:
        stamp = r["minute_utc"]
        limit = float(r["limit"])
        condition = fills[stamp[:10], r["ticker"], 15, round(limit * 100)]
        assert stamp in (condition["first"], condition["last"])
        field = "first_bid" if stamp == condition["first"] else "last_bid"
        assert float(r["max_bid"]) == float(condition[field])
        assert float(r["high"]) >= limit + 0.01 - 1e-9 and int(r["at_or_above"]) <= int(r["trades"])
    assert float(tape[0]["max_bid_from_minute_to_close"]) < float(tape[0]["limit"])
    first_failed = sum(float(r["first_bid"]) < k[-1] / 100 for k, r in fills.items())
    still_failed = sum(float(r["last_bid"]) < k[-1] / 100 for k, r in fills.items())
    assert (len(fills), first_failed, still_failed) == (335, 105, 19)
    print(
        "exit conditions, no confirming bid initially, still unconfirmed",
        len(fills),
        first_failed,
        still_failed,
    )
    overlay = (
        math.prod(1 + float(r["nav_krw"]) for r in adoption.values())
        / path(BASE, "usual", 0, paper=True)[-1]
    )
    for test in ("usual", "skip_two", "first", "retry", "active", "both"):
        paper = [overlay * path(k, test, 0, paper=True)[-1] - 1 for k in (BASE, ALT)]
        assert (paper[1] > paper[0]) == (test == "first")
        print(test, "9-day paper", *(f"{v:+.6%}" for v in paper))
        if test == "skip_two":
            continue
        for times in ((0,), (1, 5, 15)):
            results = [list(map(sum, zip(*(path(k, test, m) for m in times)))) for k in (BASE, ALT)]
            for n in (38, 18):
                b, p = [x[-1] / x[-1 - n] - 1 for x in results]
                print(
                    test,
                    times,
                    n,
                    f"base {b:+.6%} candidate {p:+.6%} delta {(p - b) * 100:+.6f} pp",
                )


def check_starts(path):
    # Keep overnight returns. Rebuild both reference lists on every recorded change.
    winners = 0
    for gen in (33, 35):
        choices = defaultdict(list)
        for r in rows(f"choices{gen}"):
            choices[r["method"]].append((r["day"], r["rule"]))
        forward = {r["id"]: r for r in rows(f"forward{gen}")}
        for method, switches in choices.items():
            assert all(
                a != b for a, b in zip([BASE] + [r for _, r in switches], (r for _, r in switches))
            )
            days = [d for d, _ in switches]
            comparable = list(
                map(sum, zip(*(path(BASE, "usual", m, rebuild=days) for m in (1, 5, 15))))
            )
            for label, n in (("NovPlus", 38), ("Dec", 18)):
                if label == "NovPlus" and method not in ("JulyOct", "moving"):
                    continue
                if label == "Dec" and method == "JulyOct":
                    continue
                b = comparable[-1] / comparable[-1 - n] - 1
                y = float(forward[method][label])
                print(gen, method, label, f"same reset {b:+.6%} chosen {y:+.6%}")
                if label == "Dec":
                    winners += int(y > b)
                else:
                    assert y < b
    assert winners == 5
    # Original 32nd-generation screen uses delayed bar opens, not the later quote blend.
    results = {}
    for rule in (BASE, ALT):
        nav = path(rule, "usual", 0)
        daily = [z / y for y, z in zip(nav, nav[1:])]
        weeks = defaultdict(float)
        for day, r in zip(by_day("comparison_daily"), daily):
            if day >= NOV:
                weeks[date.fromisoformat(day).isocalendar()[:2]] += math.log(r)
        hwm = nav[-39]
        dd = 0
        for v in nav[-38:]:
            hwm = max(hwm, v)
            dd = min(dd, v / hwm - 1)
        scores = [
            nav[-1] / nav[0] - 1,
            nav[-1] / nav[-1 - sum(d >= "2026-10" for d in by_day("comparison_daily"))] - 1,
            nav[-1] / nav[-39] - 1,
            nav[-19] / nav[-39] - 1,
            nav[-1] / nav[-19] - 1,
        ]
        for minute in (5, 15):
            p = path(rule, "usual", minute, delay=True)
            scores.extend(p[-1] / p[-n - 1] - 1 for n in (38, 18))
        restarts = {}
        for row in rows("restarts"):
            d = row["day"]
            fresh = path(rule, "usual", 0, start=d)
            restarts[d] = fresh[-1] / fresh[0] - 1
            assert abs(restarts[d] - float(row["base" if rule == BASE else "candidate"])) < 1e-11
        scores.extend(restarts[d] for d in (NOV, DEC))
        results[rule] = (scores, dd, weeks)
    (b, bdd, bw), (p, pdd, pw) = results[BASE], results[ALT]
    gaps = [pw[t] - bw[t] for t in bw]
    gates = [y > x + 1e-10 for x, y in zip(b, p)] + [pdd >= bdd - 0.01, sum(gaps) > max(gaps)]
    assert [i for i, passed in enumerate(gates) if not passed] == [5, 6, 8, 10]
    print("gen32 gates", sum(gates), gates, "delay5/15 and cash starts", b[5:], p[5:])


def check_fx(comp, account):
    fx = {r["day"]: float(r["fx"]) for r in rows("sessions")}
    base_fx = fx["2026-10-30"]
    implied = {d: base_fx * float(a["nav_krw"]) / float(a["nav_usd"]) for d, a in account.items()}
    dates = [t for t in implied if t >= "2026-12-10"]
    for offset in (0, 1):
        gap = [abs(implied[d] - fx[dates[i + offset]]) for i, d in enumerate(dates[:-1])]
        print(
            "FX mean absolute difference on the same 10 dates, offset", offset, sum(gap) / len(gap)
        )
    px = grouped("prices")
    for prior, first in [("2026-10-30", NOV), ("2026-11-30", DEC), ("2026-12-11", FIRST)]:
        origin = prior if prior in account else "2026-11-01"
        ratio = implied[END] / implied[origin]
        print(
            first,
            "account KRW",
            float(account[END]["nav_krw"]) / float(account[origin]["nav_krw"]) - 1,
        )
        print(first, "same paper FX")
        for key in (BASE, ALT):
            ret = (
                float(1 + total(comp, key + "/usual/quotes", first)) * ratio * fx[prior] / fx[END]
                - 1
            )
            print(key, f"{ret:+.6%}")
        for key in ("SPY", "QQQ", "SOXX"):
            usd = float(px[END][key]["c"]) / float(px[prior][key]["c"]) - 1
            print(key, f"USD {usd:+.6%} KRW {(1 + usd) * ratio - 1:+.6%}")
    grid = {r["id"]: r for r in rows("grid")}
    print(
        "32nd-generation base ranks",
        *[
            1 + sum(float(r[p]) > float(grid[BASE][p]) for r in grid.values())
            for p in ("NovPlus", "Live")
        ],
    )


def total(table, col, start, end=END):
    return math.prod((1 + D(r[col]) for t, r in table.items() if start <= t <= end), start=D(1)) - 1


def weekly(table, base, alt):
    weeks = defaultdict(D)
    for day, r in table.items():
        if day >= NOV:
            week = date.fromisoformat(day).isocalendar()[:2]
            weeks[week] += (1 + D(r[alt])).ln() - (1 + D(r[base])).ln()
    assert len(weeks) == 8
    return list(weeks.values())


def sign_test(series, candidate):
    threshold = sum(candidate) - D("1e-12")
    return sum(
        any(sum(s * x for s, x in zip(signs, w)) >= threshold for w in series)
        for signs in product((-1, 1), repeat=len(candidate))
    )


def check_training(daily):
    """Re-score each recorded decision with dates strictly before the change."""
    chosen = rows("choices35")
    assert len(chosen) == 7 and all(r["rule"] != ALT for r in chosen)
    for row in chosen:
        t, method = row["day"], row["method"]
        start = {
            "JulyOct": "2026-07",
            "JulyNov": "2026-07",
            "November": "2026-11",
            "moving": f"2026-{int(t[5:7]) - 2:02d}",
        }[method]
        train = [r for day, r in daily.items() if start <= day < t]
        assert train and train[-1]["id"][:7] < t[:7]

        def score(k):
            peak = wealth = 1.0
            draw = 0.0
            for r in train:
                wealth *= 1 + float(r[k])
                peak = max(peak, wealth)
                draw = min(draw, wealth / peak - 1)
            return wealth - 1 + draw

        values = {k: score(k) for k in train[0] if k != "id"}
        assert abs(values[row["rule"]] - max(values.values())) < 1e-10
        rank = 1 + sum(s > values[ALT] + 1e-10 for s in values.values())
        print(method, t, len(train), "sessions, candidate rank", rank, "/154", row["rule"])


def check_tables(comp, adoption):
    proof = {r["id"]: r for r in rows("proof")}
    for test, mode in MODES:
        base, alt = [f"{k}/{test}/{mode}" for k in (BASE, ALT)]
        gaps = weekly(comp, base, alt)
        print(
            f"{test}/{mode}",
            sum(x > 0 for x in gaps),
            "/8 weeks, unadjusted",
            sign_test([gaps], gaps),
            "/256",
        )
        for name, start in (
            ("H2", "2026-07-01"),
            ("Q4", "2026-10-01"),
            ("NovPlus", NOV),
            ("Dec", DEC),
            ("Live", FIRST),
        ):
            b, p = total(comp, base, start), total(comp, alt, start)
            assert max(abs(D(proof[k][name]) - v) for k, v in ((base, b), (alt, p))) < D("1e-11")
            if name in ("NovPlus", "Dec"):
                print(f"  {name} base {b:+.6%}, candidate {p:+.6%}, delta {(p - b) * 100:+.6f} pp")

    grid = {r["id"]: r for r in rows("grid35")}
    daily = by_day("quotes_daily35")
    assert list(daily) == list(comp) and len(grid) == 154 and set(grid) == set(daily[NOV]) - {"id"}
    assert all(r[k] == comp[d][k + "/usual/quotes"] for d, r in daily.items() for k in (BASE, ALT))
    check_training(daily)
    gaps = {k: weekly(daily, BASE, k) for k in grid}
    observed = gaps[ALT]
    single = sign_test([observed], observed)
    adjusted = sign_test(gaps.values(), observed)
    assert (single, adjusted) == (10, 254) and D(grid[ALT]["p_max"]) == D(adjusted) / 256
    drop = (sum(observed) - max(observed)).exp() - 1
    assert abs(drop - D(grid[ALT]["dropweek"])) < D("1e-11")
    print(
        f"35: {len(grid)} variants, sign counts {single}/256 -> {adjusted}/256, best week excluded {drop:+.6%}"
    )
    periods = "H2 Q4 NovPlus Nov Dec".split()
    checks = periods + ["open" + k for k in periods] + ["cash11-02", "cash12-01"]
    accepted = []
    for r in rows("gates35"):
        key = r["id"]
        scores = {k: D(grid[key][k]) > D(grid[BASE][k]) + D("1e-10") for k in checks}
        scores["draw"] = D(grid[key]["ddNovPlus"]) >= D(grid[BASE]["ddNovPlus"]) - D("0.01")
        scores["week"] = (sum(gaps[key]) - max(gaps[key])) > D("1e-10")
        assert all(str(v) == r[k] for k, v in scores.items()) and sum(scores.values()) == int(
            grid[key]["passed"]
        )
        if all(scores.values()):
            accepted.append(key)
    assert accepted == [ALT]
    account = by_day("account", "date")
    check_fx(comp, account)
    prior = "2026-12-11"
    for t, r in adoption.items():
        for field in ("nav_krw", "nav_usd"):
            assert abs(D(account[t][field]) / D(account[prior][field]) - 1 - D(r[field])) < D(
                "1e-11"
            )
        pair = (1 + D(r["nav_krw"])) * (1 + D(r[ALT])) / (1 + D(r[BASE])) - 1
        assert abs(pair - D(r["paired_krw"])) < D("1e-11")
        prior = t
    nav, alt = [total(adoption, k, FIRST) for k in ("nav_krw", "paired_krw")]
    print(f"paper {nav:+.6%}, hypothetical {alt:+.6%}, delta {(alt - nav) * 100:+.6f} pp")
    # Compound the retained daily differences without changing later inventory.
    gaps = {}
    for day in adoption:
        kept = {t: r for t, r in adoption.items() if t != day}
        gaps[day] = total(kept, "paired_krw", FIRST) - total(kept, "nav_krw", FIRST)
    assert [day for day, gap in gaps.items() if gap > 0] == [FIRST, "2026-12-15"]
    print(
        f"omit one return: {min(gaps.values()):+.6%} .. {max(gaps.values()):+.6%}, without first {gaps[FIRST]:+.6%}"
    )


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    for name in [
        "review",
        "inputs",
        "quote",
        "completion",
        "transition",
        "proof",
        "adoption",
        "exit",
    ]:
        manifest.verify(HERE / (name + "_manifest.json"))
    comp, adoption = by_day("comparison_daily"), by_day("adoption")
    assert [sum(d >= start for d in comp) for start in (NOV, DEC, FIRST)] == [38, 18, 9]
    assert list(adoption) == [d for d in comp if d >= FIRST]
    ledger_check(comp, adoption)
    with localcontext() as context:
        context.prec = 50
        check_tables(comp, adoption)


if __name__ == "__main__":
    main()
