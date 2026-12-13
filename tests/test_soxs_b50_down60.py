"""SOXX 60분 하락 고정 손절. 원본 분봉·호가 캐시가 없어도 연구 산출물을 교차검사한다."""
import csv
from collections import defaultdict
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
import unittest


STUDY = Path(__file__).resolve().parents[1] / "data/derived/analysis/soxs_b50_down60_20261214"
OUT = STUDY / "results"
WIDTHS = [0.] + [i/10 for i in range(5, 201)]


def rows(name):
    with (OUT / f"{name}.csv").open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


class TestB50Down60(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chart = {(r["window"], float(r["pct"])): r for r in rows("chart")}

    def test_frozen_inputs_and_closed_books(self):
        checks = json.loads((OUT / "checks.json").read_text(encoding="utf8"))
        for fn in ("inputs_manifest", "ticks_manifest"):
            meta = json.loads((STUDY / f"{fn}.json").read_text(encoding="utf8"))
            for e in meta["files"]:
                self.assertNotIn(":", e["path"])
                self.assertFalse(Path(e["path"]).is_absolute())
            body = "\n".join(f"{e['path']} {e['sha256']}" for e in meta["files"])
            self.assertEqual(meta["combined_sha256"], sha256(body.encode()).hexdigest())
            if fn == "inputs_manifest":
                self.assertEqual(meta["combined_sha256"][:12], checks["inputs"])
        self.assertEqual(checks["events"], checks["eligible"]+checks["stale"]+checks["not_down"])
        self.assertEqual(checks["eligible"], 127)
        h2 = [self.chart["h2", p] for p in WIDTHS]
        self.assertTrue(all(int(s["pending"]) == 0 for s in h2))
        self.assertEqual(sum(int(s["n"]) for s in h2), checks["all_chart_closed"])
        self.assertEqual(sum(int(s["n"]) for s in h2 if s["standard"] == "True"), checks["standard_closed"])

    def test_wealth_decomposition_and_daily_paths(self):
        self.assertEqual(len(self.chart), len(WIDTHS)*7)
        book = defaultdict(list)
        for x in rows("paths"):
            book[x["window"], float(x["pct"])].append(x)
        self.assertEqual(len(book), len(WIDTHS)*5)
        for (name, p), path in book.items():
            s, base = self.chart[name, p], self.chart[name, 0]
            dates = [t["session"] for t in path]
            self.assertEqual(dates, sorted(set(dates)))
            self.assertEqual(int(s["days"]), len(path))
            self.assertAlmostEqual(min(float(x["low_dd"]) for x in path), float(s["mdd"]), places=9)
            self.assertAlmostEqual(float(path[-1]["cum"]), float(s["cum"]), places=9)
            self.assertEqual(int(s["deep_days"]), sum(float(x["low_dd"]) <= -.1+1e-10 for x in path))
            self.assertLessEqual(float(s["mdd"]), float(s["closed_mdd"])+1e-10)
            self.assertEqual(int(s["n"]), int(base["n"]) + int(s["new"]) - int(s["missed"]))
            relative = (1+float(s["common_effect"]))*(1+float(s["added_ret"]))/(1+float(s["missed_ret"]))
            self.assertAlmostEqual(relative, (1+float(s["cum"]))/(1+float(base["cum"])), places=9)
            for key, cost in (("cost10", .001), ("cost25", .0025)):
                expected = (1+float(s["cum"]))*((1-cost)/(1+cost))**int(s["n"])-1
                self.assertAlmostEqual(expected, float(s[key]), places=9)

    def test_forward_selection_and_ex_post_winner_are_distinct(self):
        train = defaultdict(list)
        for r in rows("train"):
            self.assertLess(r["start_kst"], r["until_kst"])
            self.assertLess(r["until_kst"], r["use_until_kst"])
            train[r["window"], r["until_kst"]].append(r)
        self.assertEqual(len(train), 5)
        for s in rows("validation"):
            choices = []
            for (win, _), series in sorted(train.items()):
                if win != s["window"]:
                    continue
                self.assertEqual([float(r["pct"]) for r in series], WIDTHS)
                eligible = [r for r in series[1:] if int(r["n"]) - int(r["pending"]) >= 5
                            and float(r["cum"]) > 0 and float(r["cum"]) >= .5*float(series[0]["cum"])
                            and (s["family"] == "fine" or float(r["pct"])*2 % 1 == 0)]
                top = max(eligible, key=lambda r: (float(r["mdd"]), float(r["worst"]), float(r["cum"]),
                                                   -float(r["pct"])), default=series[0])
                self.assertEqual([r for r in series if r[s["family"]] == "True"], [top])
                choices.append(top["pct"])
            self.assertEqual(s["pct"], "|".join(choices))
            self.assertEqual(s["passed"], "False")
        base = self.chart["q4", 0]
        passing = []
        for p in WIDTHS[1:]:
            x = self.chart["q4", p]
            if (float(x["cum"]) >= float(base["cum"])/2 and float(x["mdd"]) > float(base["mdd"])
                    and float(x["worst"]) > float(base["worst"])):
                passing.append(p)
        self.assertEqual(passing, [8.1])
        self.assertEqual(int(self.chart["q3", 8.1]["stops"]), 0)

    def test_touch_check_and_common_omissions(self):
        probes = rows("touches")
        self.assertEqual(len(probes), 20)
        self.assertEqual(len({x["bar_kst"] for x in probes}), 15)
        for x in probes:
            self.assertGreater(int(x["prints_le"]), 0)
            self.assertLessEqual(float(x["min_print"]), float(x["line"]))
            self.assertLessEqual(float(x["bar_low"]), float(x["line"]))
        rare = [x for x in probes if x["pct"] == "8" and x["bids_le"] == "0"]
        self.assertEqual([(x["id"], x["prints_le"], x["shares_le"]) for x in rare], [("403", "1", "200")])
        omitted = defaultdict(dict)
        for x in rows("omit_trade"):
            p = float(x["pct"])
            s = self.chart["q4", p]
            restored = (1+float(x["cum"]))*(1+float(x["removed_ret"]))-1
            self.assertAlmostEqual(restored, float(s["cum"]), places=9)
            omitted[x["id"]][p] = float(x["cum"])
        self.assertEqual(len(omitted), 60)
        self.assertEqual([idx for idx, x in omitted.items() if x[8] > x[8.1]], ["403"])

    def test_full_grid_daily_reconciles_and_stress_is_separate(self):
        d = rows("daily")
        self.assertEqual((len(d), len(d[0])-1), (115, 407))
        ledger = {(r["mode"], float(r["pct"])):r for r in rows("execution") if r["window"] == "h2"}
        ledger.update({("chart", p): self.chart["h2", p] for p in WIDTHS})
        stress = rows("stress")
        for r in stress:
            if r["window"] == "h2" and r["mode"] != "chart":
                ledger[r["mode"], 8.1] = r
        self.assertEqual(len(ledger), 407)
        for (mode, p), r in ledger.items():
            value = math.prod(1+float(day[f"{mode}_{p:g}"]) for day in d) - 1
            self.assertAlmostEqual(value, float(r["cum"]), places=8)
        table = {int(r["worse_cents"]):r["passed"] for r in stress if r["mode"]=="chart" and r["window"]=="q4"}
        self.assertEqual(table, {0:"True", 1:"True", 2:"False"})

    def test_report_view_matches_all_985_account_records(self):
        spec = importlib.util.spec_from_file_location("b50_down60_view", STUDY / "view.py")
        view = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(view)
        html = view.PAGE.read_text(encoding="utf8")
        self.assertEqual(html.split(view.TAG, 1)[1].split("</script>", 1)[0], view.data(OUT))


if __name__ == "__main__":
    unittest.main()
