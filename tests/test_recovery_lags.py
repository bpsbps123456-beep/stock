"""Audit the published cases independently of the news matcher and price replay."""

import csv
from datetime import datetime, timedelta
from pathlib import Path
import unittest


STUDY = Path(__file__).resolve().parents[1] / "data/derived/analysis/recovery_lags_20261204"


def rows(name):
    with (STUDY / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class RecoveryTimingTests(unittest.TestCase):
    def test_each_article_was_available_on_its_declared_clock(self):
        events = {(e["news_filter"], e["id"]): e for e in rows("events.csv")}
        for r in rows("news_signals.csv"):
            decision = datetime.fromisoformat(r["decision"])
            self.assertLessEqual(datetime.fromisoformat(r["signal"]), decision)
            for event_id in filter(None, (r["ids"] + "|" + r["other_ids"]).split("|")):
                e = events[(r["news_filter"], event_id)]
                lag = decision - datetime.fromisoformat(e["public_at"])
                self.assertGreaterEqual(lag, timedelta(0))
                if r["clock"] == "immediate":
                    self.assertLessEqual(lag, timedelta(hours=2))
                else:
                    self.assertEqual(e["first_session"], r["date"])
                    if r["clock"] == "delayed":
                        self.assertGreaterEqual(lag, timedelta(hours=2))
                if r["clock"] != "next" or r["sample"] == "timed_only":
                    self.assertEqual(e["precise"], "True")

    def test_pairs_share_state_and_have_disjoint_observations(self):
        signals = {(r["news_filter"], r["clock"], r["leg"], r["sample"], r["date"]): r
                   for r in rows("news_signals.csv")}
        intervals, articles = {}, {}
        for p in rows("news_pairs.csv"):
            spec = tuple(p[i] for i in ("news_filter", "clock", "leg", "sample"))
            group = (p["period"], *spec)
            used = intervals.setdefault(group, [])
            ids = articles.setdefault(group, set())
            c, t = [signals[(*spec, p[k])] for k in ("control_day", "treated_day")]
            self.assertLess(c["terminal"], t["date"])
            self.assertEqual((c["treated"], t["treated"]), ("False", "True"))
            self.assertEqual((c["up"], c["above"]), (t["up"], t["above"]))
            for obs in (c, t):
                a, b = obs["date"], obs["terminal"]
                self.assertTrue(all(b < left or a > right for left, right in used))
                used.append((a, b))
                news = set((obs["ids"] + "|" + obs["other_ids"]).split("|")) - {""}
                self.assertFalse(ids & news)
                ids.update(news)

    def test_walk_forward_only_uses_prior_closed_sessions(self):
        for r in rows("walk_forward.csv"):
            self.assertLess(r["last"], r["month"] + "-01")
            if r["train_min_delta"]:
                self.assertEqual(r["qualified"] == "True", float(r["train_min_delta"]) > 0)
        for r in rows("price_signals.csv"):
            if r["valid"] == "False":
                self.assertEqual((r["strong"], r["weak"]), ("False", "False"))
            if r["weak"] == "True":
                self.assertEqual(r["eligible"], "True")
