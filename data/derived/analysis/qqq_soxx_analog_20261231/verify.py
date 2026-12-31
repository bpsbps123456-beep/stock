"""Slow independent replay from a growing list of closes and same-date comparisons."""
import csv
from collections import defaultdict
from itertools import pairwise
from math import isclose
from statistics import correlation, mean

from capture import D, PRE, ALL, BACK, LIVE, BEFORE, RESULT, manifest


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sign(x):
    return int(x > 0) - int(x < 0)


def differences(seq):
    return [b - a for a, b in pairwise(seq)]


def replay(book, past, change=False, end=False):
    """Only finished history is available. No 2026 outcome is supplied."""
    k = len(past)
    candidates = {year: len(days) - (251 - k) if end else k
                  for year, days in book.items() if len(days) > k or end}
    n = min(k, min(candidates.values()))
    now = past[-n:]
    rows = []
    for year, i in candidates.items():
        days = book[year]
        old = [r for _, r in days[i - n:i]]
        coeff = (correlation(differences(now), differences(old))
                 if change else correlation(now, old))
        rows.append((year, *days[i], coeff))
    return sorted(rows, key=lambda item: (-item[3], item[0]))


def votes(rows):
    return sign(sum(sign(r[2]) for r in rows))


def same(actual, expected):
    assert isclose(float(actual), expected, abs_tol=1e-9), (actual, expected)


def verify_series(prices, fund, ledger, details):
    book = defaultdict(list)
    past, results = [], []
    secondary = fund.endswith("_check")
    pending = prices[1:] + [{"date": "2026-12-31"}]
    for prior, today in zip(prices, pending, strict=True):
        t = today["date"]
        if t >= "2026-06-01":
            top = replay(book, past)
            main = votes(top[:3])
            if t in ledger:
                line = ledger[t]
                assert line["through"] == prior["date"] < t
                if secondary:
                    assert main == int(line["check"]) == int(line["main"])
                else:
                    assert line["years"].split() == [r[0] for r in top[:3]]
                    assert main == int(line["main"])
                    assert votes(top) == int(line["all_years"])
                    assert votes(top[:1]) == int(line["nearest"])
                    assert votes(replay(book, past, change=True)[:3]) == int(line["change"])
                    assert votes(replay(book, past, end=True)[:3]) == int(line["end"])
                    same(line["top_corr"], top[0][3])
                    same(line["third_corr"], top[2][3])
                    same(line["mean3"], mean(row[2] for row in top[:3]))
                    for suffix, sub in [("3", top[:3]), ("_all", top)]:
                        assert int(line["up"+suffix]) == sum(r[2] > 0 for r in sub)
                        assert int(line["down"+suffix]) == sum(r[2] < 0 for r in sub)
                    previous = next(d[:7] for d, _, _ in reversed(results) if d[:7] < t[:7])
                    for tag, history in [("prior20", results[-20:]),
                                         ("prior_month", [x for x in results if x[0][:7] == previous])]:
                        valid = [(a, b) for _, a, b in history if a and b]
                        hit = sum(a == b for a, b in valid)
                        base = sum(b == 1 for _, b in valid)
                        assert int(line[tag]) == (main if hit > base else 1)
                        if tag == "prior20":
                            assert [len(valid), hit, base] == [
                                int(line[key]) for key in ("prev20_n", "prev20_hits", "prev20_up")]
                    if t in details:
                        for i, (row, item) in enumerate(zip(top, details[t], strict=True), 1):
                            y, date, outcome, corr = row
                            assert (y, date) == (item["year"], item["analog_day"])
                            assert item["through"] == prior["date"]
                            assert int(item["rank"]) == i and int(item["selected"]) == int(i <= 3)
                            assert int(item["forecast"]) == main
                            same(item["correlation"], corr)
                            same(item["next_pct"], outcome)
        if fund not in today:
            assert t == "2026-12-31" and len(past) == 250
            assert ledger[t]["actual"] == ledger[t]["return_pct"] == ""
            break
        value = (float(today[fund]) - float(prior[fund])) * 100 / float(prior[fund])
        if t in ledger:
            assert float(ledger[t]["actual"]) == sign(value)
            if not secondary:
                same(ledger[t]["return_pct"], value)
        if t >= "2026-06-01":
            results.append((t, main, sign(value)))
        if t.startswith("2026-"):
            past.append(value)
        else:
            book[t[:4]].append((t, value))
    assert len(book) == 10 and sorted(y for y in book if len(book[y]) == 250) == ["2023", "2025"]


def compare(lines, label):
    valid = [(int(r["main"]), (-1 if label == "down" else int(r[label])), int(float(r["actual"])))
             for r in lines if int(r["main"]) and float(r["actual"])]
    pairs = [(a, b, c) for a, b, c in valid if b]
    split = [(a, b, c) for a, b, c in pairs if a != b]
    return dict(method=label, common=len(pairs), main_hits=sum(a == c for a, b, c in pairs),
                other_hits=sum(b == c for a, b, c in pairs), disagree=len(split),
                main_only=sum(a == c for a, b, c in split), other_only=sum(b == c for a, b, c in split),
                other_abstain=len(valid)-len(pairs), main_hits_abstain=sum(a == c and not b for a,b,c in valid))


def main():
    stamps = []
    for path in (PRE, D/"backcast_manifest.json", ALL, D/"forecast_manifest.json"):
        m = manifest.verify(path)
        assert manifest.build([D / f["path"].split("/")[-1] for f in m["files"]])["combined_sha256"] == m["combined_sha256"]
        stamps.append(m["created_at"])
        print(path.name, manifest.sha12(m), stamps[-1])
    assert stamps == sorted(stamps)
    prices = read(BEFORE) + read(RESULT)
    assert [r["date"] for r in prices[-2:]] == ["2026-12-29", "2026-12-30"]
    assert len(prices) == len({p["date"] for p in prices}) == 2765
    assert all(a["date"] < b["date"] for a, b in pairwise(prices))
    daily = read(D/"daily.csv")
    scores = read(D/"scores.csv")
    assert len(daily) == 256
    table = []
    for fund in ("QQQ", "SOXX"):
        ledger = {row["date"]: row for row in daily if row["fund"] == fund}
        assert len(ledger) == 128
        assert list(ledger) == [p["date"] for p in prices if p["date"] >= "2026-07-01"] + ["2026-12-31"]
        details = {date: [r for r in read(path) if r["fund"] == fund and r["target"] == date]
                   for date, path in [("2026-12-30", BACK), ("2026-12-31", LIVE)]}
        for suffix in ("", "_check"):
            verify_series(prices, fund + suffix, ledger, details)
        past = list(ledger.values())[:-1]
        periods = {"Jul+": past, "Q4": past[-63:], "Nov+": past[-41:], "Dec": past[-21:],
                   "Jul-Oct": past[:86], "last20": past[-20:]}
        for month in range(7, 13):
            tag = f"2026-{month:02}"
            periods[tag] = [x for x in past if x["date"][:7] == tag]
        for tag, lines in periods.items():
            group = [s for s in scores if s["fund"] == fund and s["window"] == tag]
            assert len(group) == 9
            for s in group:
                default = s["method"] == "main"
                row = compare(lines, s["method"])
                assert int(s["n"]) == row["common"]
                assert int(s["correct"]) == row["other_hits"]
                same(s["accuracy"], 100*row["other_hits"]/row["common"])
                if not default and s["method"] != "check":
                    table.append(dict(fund=fund, window=tag, **row))
            table.append(dict(fund=fund, window=tag, **compare(lines, "down")))
    with (D/"comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print("OK: two feeds, 254 realized directions and two pending, all 216 score rows, paired comparisons.")


if __name__ == "__main__":
    main()
