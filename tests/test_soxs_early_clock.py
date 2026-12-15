"""Recompute the SOXS 09:15 vs 09:25 comparison from small, frozen tables."""

import csv
from datetime import datetime, timedelta, timezone
from math import prod
from pathlib import Path
import unittest
from zoneinfo import ZoneInfo


HERE = Path(__file__).resolve().parents[1] / "data/derived/analysis/soxs_lights_20261215/earlier"


def rows(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class EarlyClock(unittest.TestCase):
    def test_same_day_and_prices(self):
        days = {r["date"]: r for r in rows("days.csv")}
        original = {r["date"]: r for r in rows("../lights.csv")}
        self.assertEqual((len(days), len(original)), (239, 116))
        for date, d in days.items():
            opening = datetime.fromtimestamp(int(d["opening"]) // 10**9, timezone.utc)
            self.assertEqual(opening.astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M"),
                             date + " 09:30")
            kst = opening.astimezone(timezone(timedelta(hours=9)))
            for minute, key in [(15, "early_kst"), (25, "current_kst")]:
                self.assertEqual((kst - timedelta(minutes=30 - minute)).strftime("%Y-%m-%d %H:%M"), d[key])
                mark = float(d[f"px{minute}"])
                baseline = float(d["base"])
                label = "green" if mark < baseline else "gray" if not d["day"] else (
                    "red" if float(d["day"]) < 0 else "yellow")
                self.assertEqual(label, d[f"color{minute}"])
                self.assertAlmostEqual(mark / baseline - 1, float(d[f"pre{minute}"]), places=10)
            if date in original:
                self.assertEqual(d["color25"], original[date]["color"])
        self.assertEqual(sum(d["color15"] == d["color25"] for d in days.values()), 231)
        red = lambda minute: {date for date, r in days.items() if r[f"color{minute}"] == "red"}
        self.assertEqual(len(red(15)), 45)
        self.assertEqual(red(15) - red(25), set())
        self.assertEqual(red(25) - red(15), {"2026-02-13", "2026-04-23", "2026-11-13"})

    def test_keep_later_positions_eligible(self):
        dates = {r["date"]: r for r in rows("days.csv")}
        data = rows("events.csv")
        self.assertEqual(sum(bool(r["kind_25"]) for r in data), 222)
        for rec in rows("counts.csv"):
            side = "15" if rec["mode"] == "both15" else "25"
            color = "25" if rec["mode"] == "current25" else "15"
            sample = [r for r in data if r["window"] == rec["window"]
                      and r["rule"] + "_" + r["kind_" + side] == rec["panel"]]
            red = [r for r in sample if dates[r["date"]]["color" + color] == "red"]
            warned = sum(r["problem_" + side] == "True" for r in red)
            self.assertEqual((len(sample), len(red), warned), tuple(int(rec[k]) for k in ("n", "red", "warned")))
        r1 = [r for r in data if r["rule"] == "r1" and r["window"] == "Q4"]
        stops = {r["date"] for r in r1 if r["stop30_25"] == "True"}
        self.assertEqual(stops, {"2026-11-09", "2026-12-09", "2026-12-10"})
        self.assertTrue(all(dates[d]["color15"] == dates[d]["color25"] == "red" for d in stops))
        early_missing = {r["date"] for r in r1 if not r["kind_15"] and r["date"] in stops}
        self.assertEqual(early_missing, {"2026-11-09"})

    def test_gap_overlay_and_quote_sensitivity(self):
        led = rows("../ledger.csv")
        q = {r["date"]: r for r in rows("../quote_trades.csv") if r["rule"] == "gap"}
        deals = rows("gap.csv")
        self.assertEqual(len(q), len(deals))
        for rec in rows("gap_returns.csv"):
            w, minute = rec["window"], rec["minute"]
            g = [r for r in deals if r["window"] == w]
            baseline = prod(1 + float(r["raw_ret"]) for r in led if r["window"] == w and
                            r["rule"] == "gap" and r["policy"] == "base" and r["test"] == "main")
            ratio = prod(float(r["open" + minute]) / float(r["exit"]) for r in g if r["red"] == "True")
            quote = prod(float(r["bid" + minute if r["red"] == "True" else "bid45"]) /
                         float(q[r["date"]]["buy"]) for r in g)
            self.assertAlmostEqual(baseline * ratio - 1, float(rec["cum"]), places=9)
            self.assertAlmostEqual(quote - 1, float(rec["quote_cum"]), places=9)
