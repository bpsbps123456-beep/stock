"""Independent checks on the July comparison. No account access or private tape required."""

from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import subprocess
import sys
import unittest


HERE = Path(__file__).resolve().parents[1] / "data/derived/analysis/soxs_b50_july_20261214"
OUT = HERE / "results"


def rows(name):
    with (OUT / (name + ".csv")).open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def summary(name):
    return json.loads((OUT / (name + ".json")).read_text("utf8"))


class JulyTest(unittest.TestCase):
    def test_frozen_cohort_and_manifests(self):
        for name, record, key in (
            ("inputs", "checks", "inputs"),
            ("market", "crosscheck", "quote_inputs"),
            ("entry", "entry", "entry_inputs"),
            ("cent", "cent", "cent_inputs"),
        ):
            doc = json.loads((HERE / (name + "_manifest.json")).read_text("utf8"))
            paths = [r["path"] for r in doc["files"]]
            self.assertEqual(len(paths), len(set(paths)))
            self.assertTrue(
                all(
                    not Path(p).is_absolute() and ":" not in p and ".." not in Path(p).parts
                    for p in paths
                )
            )
            data = "\n".join(f"{r['path']} {r['sha256']}" for r in doc["files"])
            digest = sha256(data.encode()).hexdigest()
            self.assertEqual(doc["combined_sha256"], digest)
            self.assertEqual(summary(record)[key], digest[:12])
        grid = list(rows("rules"))
        self.assertEqual(len(set(q["code"] for q in grid)), 993)
        self.assertEqual(
            Counter(q["family"] for q in grid),
            dict(fixed=197, time=40, turn=18, turn8=18, both=720),
        )
        self.assertEqual(summary("audit")["candidate_exits"], 127 * 993)
        self.assertEqual(summary("audit")["trades"], summary("checks")["executions"])
        self.assertEqual(summary("cent")["all_diagnostics"]["cscv"]["configs"], 3236)

    def test_boundaries_no_peeking_and_ties(self):
        # Use an isolated import path for sibling studies which have short module names.
        code = """
from types import SimpleNamespace as S
import numpy as np
from cohort import SPEC
from july import MONTHS,choose,portions,profile
from protection import leave_one
from entry import reprice
from cent import price,adjusted_width
from exits import JUL,MIN,phases
eq=lambda x,y:abs(x-y)<1e-12
# A sale exactly at the third boundary is counted in the second month.
months=list(MONTHS)
nav=np.array([1.,.90,1.1,1.1,1.1,1.1,1.1])
results=portions(nav,months,[S(entry=months[0]+MIN,exit=months[2])])
assert results[0]["carry_out"]==results[1]["carry_in"]==results[1]["exits"]==1
assert results[1]["entries"]==results[2]["carry_in"]==0 and eq(results[1]["cum"],1.1/.9-1)
assert profile(nav,np.arange(7))["deep_days"]==1
r=dict(cum=.5,mdd=-.1,worst=-.05,n=5,pending=0,actions=0)
data={"F0":dict(r,cum=1.),"F7p8":r,"F8":r,"F8p1":dict(r,pending=1,mdd=-.03)}
assert choose(data,"fine")==("F7p8",2,2)
assert choose(data,"standard")==("F8",1,1)
assert choose(data,"fine",3)==("F0",0,0)
data["F8"]=dict(r,actions=3,cum=.4999)
assert choose(data,"fine",3)==("F0",0,0)
pool=[S(id=i,plan=JUL+a,exit=JUL+b,why=why) for i,(a,b,why) in
      enumerate([(0,8,"close"),(1,3,"target"),(3,5,"stop"),(8,10,"turn")])]
assert [a.id for a in leave_one(pool,-1)]==[0]
assert [a.id for a in leave_one(pool,0)]==[1,2,3]
m=S(t=JUL+MIN*np.array([0,1,180,181,480,481]),h=np.array([1000,100,104,100,100,100]))
p=S(start=JUL,i=0,j=1,m=m,sl=slice(1,None))
p=reprice(p,JUL+1,100.,np.array([1000,100,101,100,100,100]))
assert not p.tp.any() and p.elapsed.tolist()==[0,179,180,479,480]
assert phases(p.elapsed,np.ones(5,bool),SPEC['T8a180'].stop).tolist()==[0,0,1,1,2]
assert price(44.11,-8,"near")==40.58 and price(44.11,-8.1,"near")==40.54
assert price(44.11,-8,"up")==40.59 and price(1.25,2,"near")==1.28
assert 40.58<=44.11*(1-adjusted_width(44.11,8,"near")/100)<40.580000001
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", code], cwd=HERE, capture_output=True, text=True, timeout=70
        )
        self.assertEqual(0, result.returncode, result.stderr)

    def test_continuous_months_daily_returns_and_gates(self):
        data = {r["code"]: r for r in rows("accounts") if r["window"] == "h2"}
        self.assertEqual(len(data), 993)
        months = defaultdict(list)
        for r in rows("monthly"):
            months[r["code"]].append(r)
        daily = list(rows("daily"))
        self.assertEqual(len(daily), 115)
        self.assertEqual(daily[-1]["session"], "2026-12-11")
        ref = data["F0"]
        for code, r in data.items():
            s = months[code]
            self.assertEqual([int(q["month"]) for q in s], list(range(7, 13)))
            self.assertEqual(s[0]["carry_in"], "0")
            self.assertEqual(s[-1]["carry_out"], "0")
            self.assertTrue(all(a["carry_out"] == b["carry_in"] for a, b in zip(s, s[1:])))
            self.assertEqual(sum(int(x["exits"]) for x in s), int(r["n"]))
            self.assertAlmostEqual(prod(1 + float(x["cum"]) for x in s) - 1, float(r["cum"]), 9)
            self.assertAlmostEqual(prod(1 + float(x[code]) for x in daily) - 1, float(r["cum"]), 9)
            passed = float(r["cum"]) >= float(ref["cum"]) / 2 and all(
                float(r[k]) > float(ref[k]) + 1e-10 for k in ("mdd", "worst")
            )
            self.assertEqual(passed, r["pass_base"] == "True")
        self.assertEqual(months["F8"][4]["carry_out"], "1")
        self.assertEqual(
            {k for k, v in data.items() if v["pass_base"] == "True"}, {"F8", "F8p1", "R200x15_F8"}
        )
        self.assertEqual(data["R200x15_F8"]["turns"], "0")
        self.assertTrue(all(d["R200x15_F8"] == d["F8"] for d in daily))

    def test_ledger_and_peak_to_trough_path(self):
        trades = defaultdict(list)
        for r in rows("ledger"):
            if r["role"] != "missed" and r["ret"]:
                trades[r["code"]].append(float(r["ret"]))
        low = defaultdict(list)
        for r in rows("day_path"):
            low[r["code"]].append(float(r["deepest"]))
        self.assertEqual(len(low), 22)
        for r in rows("accounts"):
            k = r["code"]
            if r["window"] != "h2" or k not in low:
                continue
            self.assertEqual(len(low[k]), 115)
            self.assertEqual(len(trades[k]), int(r["n"]))
            self.assertAlmostEqual(prod(1 + x for x in trades[k]) - 1, float(r["cum"]), 9)
            self.assertAlmostEqual(min(low[k]), float(r["mdd"]), 9)
            self.assertEqual(sum(v <= -0.1 + 1e-10 for v in low[k]), int(r["deep_days"]))

    def test_rebuilt_plans_and_excluded_signals(self):
        picks = defaultdict(list)
        for r in rows("choices"):
            key = (r["window"], r["family"], r["minimum"])
            picks[key].append(r["code"])
            if key == ("q4", "fine", "0"):
                self.assertEqual((r["tied"], r["actions"]), ("123", "0"))
        for r in rows("forward"):
            self.assertEqual("/".join(picks[r["window"], r["family"], r["minimum"]]), r["code"])
        self.assertEqual(picks["roll", "combined", "0"], ["R0x5_T6b30", "R25x5", "F8", "F8"])
        removed = {(r["code"], r["id"]): float(r["cum"]) for r in rows("leave_signal")}
        self.assertEqual(len(removed), 127 * 22)
        self.assertEqual(
            [i for (k, i), v in removed.items() if k == "F8p1" and v < removed["F8", i]], ["403"]
        )
        self.assertTrue(all(v < removed["F8", i] for (k, i), v in removed.items() if k == "T8a180"))

    def test_actual_quotes_and_cent_comparison(self):
        quotes = list(rows("entry_quotes"))
        self.assertEqual(len(quotes), 127)
        self.assertTrue(
            all(
                0 < float(r["bid"]) <= float(r["ask"]) and 0 <= float(r["seconds"]) < 60
                for r in quotes
            )
        )
        bars = {q["bar_kst"]: q for q in rows("entry_bars")}
        self.assertEqual(float(bars["2026-10-30 00:33"]["min_bid"]), 40.58)
        self.assertGreater(float(bars["2026-11-24 18:06"]["min_bid"]), 53.20)
        prior = {
            (r["code"], r["window"]): r
            for r in rows("entry_sensitivity")
            if r["entry"] == "ask" and r["trigger"] == "bid_both"
        }
        probes = {(r["code"], r["target"], r["stop"]): r for r in rows("cent_probe")}
        review = list(rows("cent"))
        self.assertEqual(len(review), 7 * 16 * 2)
        for r in review:
            if r["target"] == r["stop"] == "raw":
                old = prior[r["code"], r["window"]]
                self.assertEqual(
                    [r[k] for k in ("n", "cum", "mdd", "worst")],
                    [old[k] for k in ("n", "cum", "mdd", "worst")],
                )
        by = {(r["code"], r["target"], r["stop"]): r for r in review if r["window"] == "h2"}
        for (name, t, s), r in by.items():
            if name != "F8":
                continue
            compare = by["F8p1", t, s]
            self.assertLess(float(r["cum"]), float(compare["cum"]))
            self.assertGreater(float(r["without_cum"]), float(compare["without_cum"]))
            self.assertEqual(probes[name, t, s]["reason"], "stop")
            self.assertEqual(probes["F8p1", t, s]["reason"], "target")

    def test_html_is_in_sync(self):
        result = subprocess.run(
            [sys.executable, "-B", "view.py"], cwd=HERE, capture_output=True, timeout=60
        )
        self.assertEqual(result.returncode, 0, result.stderr)
