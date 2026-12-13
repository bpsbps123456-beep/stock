"""Validate frozen B50 stops, forward accounting and the optional SOXX screen without local feeds."""
from collections import defaultdict
import csv
from datetime import datetime, timedelta
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import unittest


STUDY = Path(__file__).resolve().parents[1] / "data/derived/analysis/soxs_b50_stop_20261214"
OUT = STUDY / "results"
VARIANTS = (OUT, OUT / "soxx")


def rows(path, name):
    with (path / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class B50Stops(unittest.TestCase):
    def test_frozen_manifests_and_scenario_coverage(self):
        for directory, expected, listing in ((OUT, 246, "inputs_manifest"), (OUT / "soxx", 123, "soxx_manifest")):
            ref = json.loads((STUDY / (listing + ".json")).read_text(encoding="utf8"))
            raw = "\n".join(f"{e['path']} {e['sha256']}" for e in ref["files"])
            self.assertEqual(hashlib.sha256(raw.encode()).hexdigest(), ref["combined_sha256"])
            diagnostic = json.loads((directory / "bias.json").read_text(encoding="utf8"))
            self.assertEqual(diagnostic["all"]["cscv"]["configs"], expected)
            day = rows(directory, "daily")
            self.assertEqual((len(day), len(day[0])-1), (115, expected))
            self.assertEqual((day[0]["session"], day[-1]["session"]), ("2026-07-01", "2026-12-11"))
            for r in rows(directory, "grid"):
                if r["window"] == "h2":
                    col = r["mode"] + "_" + r["pct"]
                    wealth = math.prod(1 + float(item[col]) for item in day)
                    self.assertAlmostEqual(wealth - 1, float(r["cum"]), places=8)
        merged = json.loads((OUT / "combined.json").read_text(encoding="utf8"))
        self.assertEqual(merged["cscv"]["configs"], 369)

    def test_recompute_from_chart_ledger(self):
        for root in VARIANTS:
            book = defaultdict(list)
            for x in rows(root, "ledger"):
                book[x["pct"]].append(x)
            self.assertEqual(sorted(map(float, book)), [n/2 for n in range(41)])
            for r in rows(root, "grid"):
                if r["mode"] != "chart" or r["window"] != "h2":
                    continue
                with self.subTest(root=root.name, stop=r["pct"]):
                    trades = book[r["pct"]]
                    self.assertEqual(len(trades), int(r["n"]))
                    self.assertTrue(all(int(a["exit"]) <= int(b["plan"]) for a, b in zip(trades, trades[1:])))
                    self.assertEqual(sum(t["reason"] == "stop" for t in trades), int(r["stops"]))
                    self.assertEqual(sum(t["reason"] == "open" for t in trades), int(r["pending"]))
                    returns = []
                    for t in trades:
                        self.assertLess(int(t["entry"]), int(t["exit"]))
                        self.assertTrue(8 <= int(t["start_kst"][11:13]) < 24)
                        if t["reason"] == "open":
                            self.assertEqual(t["id"], "477")
                            ending = 48.24  # Last 12/11 19:59 ET close, pinned in the previous study too.
                        else:
                            ending = float(t["exit_px"])
                        ret = ending / float(t["entry_px"]) - 1
                        self.assertAlmostEqual(ret, float(t["ret"]), places=8)
                        if t["reason"] == "stop":
                            self.assertLessEqual(ret, -float(r["pct"])/100 + 1e-8)
                        returns.append(ret)
                    self.assertAlmostEqual(min(returns), float(r["worst"]), places=8)
                    self.assertAlmostEqual(math.prod(1+x for x in returns)-1, float(r["cum"]), places=8)

    def test_training_precedes_use_and_rolling_positions_do_not_overlap(self):
        for root in VARIANTS:
            train = rows(root, "training")
            groups = defaultdict(list)
            for t in train:
                self.assertLess(t["from_kst"], t["until_kst"])
                self.assertLess(t["until_kst"], t["use_until_kst"])
                groups[t["window"], t["until_kst"]].append(t)
            self.assertEqual(len(groups), 5)
            recorded = defaultdict(list)
            for (window, cutoff), group in sorted(groups.items()):
                self.assertEqual(len(group), 41)
                base = next(t for t in group if t["pct"] == "0")
                valid = [t for t in group if t != base and int(t["n"])-int(t["pending"]) >= 5
                         and float(t["cum"]) > 0 and float(t["cum"]) >= float(base["cum"]) / 2]
                best = max(valid, key=lambda t: (float(t["mdd"]), float(t["worst"]), float(t["cum"]),
                                                -float(t["pct"])), default=base)
                self.assertEqual([t for t in group if t["pick_half"] == "True"], [best])
                recorded[window].append(best["pct"])
            book = rows(root, "forward_ledger")
            for r in rows(root, "forward"):
                if r["method"] != "half":
                    continue
                self.assertEqual(r["selection"], "|".join(recorded[r["window"]]))
                for side, col in (("none", "base_cum"), ("pick", "cum")):
                    trades = [t for t in book if (t["window"], t["mode"], t["policy"]) ==
                              (r["window"], r["mode"], side)]
                    self.assertTrue(all(int(a["exit"]) <= int(b["entry"]) for a, b in zip(trades, trades[1:])))
                    got = math.prod(1+float(t["ret"]) for t in trades) - 1
                    self.assertAlmostEqual(got, float(r[col]), places=8)

    def test_no_soxx_lookahead_and_no_unchecked_change_in_signal_pool(self):
        times = rows(OUT / "soxx", "soxx")
        self.assertEqual(len(times), 162)
        kept = set()
        for x in times:
            t, a, b = (datetime.fromisoformat(x[k]) for k in ("entry_kst", "then_kst", "now_kst"))
            ages = [t - timedelta(hours=1) - a, t - b]
            self.assertGreaterEqual(min(ages), timedelta(0))
            valid = max(ages) <= timedelta(minutes=5)
            self.assertEqual(valid, x["valid"] == "True")
            keep = valid and float(x["last"]) < float(x["old"])
            self.assertEqual(keep, x["eligible"] == "True")
            if keep:
                kept.add(x["id"])
        self.assertEqual(len(kept), 127)
        self.assertNotIn("477", kept)
        self.assertTrue(all(x["id"] in kept for x in rows(OUT / "soxx", "ledger")))
        mirror = [t for t in rows(OUT, "mirror") if t["input"] == "corrected"]
        self.assertEqual(len(mirror), 41)
        for t in mirror:
            self.assertEqual(t["ref_cum"], t["mirror_cum"])
            for key in ("different_entries", "different_prices", "different_exits"):
                self.assertEqual(t[key], "0")

    def test_offline_view_contains_exact_results(self):
        spec = importlib.util.spec_from_file_location("b50_page_check", STUDY / "compare.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        page = module.PAGE.read_text(encoding="utf8")
        actual = page.split(module.TAG, 1)[1].split("</script>", 1)[0]
        self.assertEqual(module.payload(OUT), actual)


if __name__ == "__main__":
    unittest.main()
