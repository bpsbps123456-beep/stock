"""B50 exit checks, runnable from the tracked tables with no user account or network access."""

from collections import Counter, defaultdict
import csv
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest


HERE = Path(__file__).resolve().parents[1] / "data/derived/analysis/soxs_b50_exits_20261214"
OUT = HERE / "results"


def records(filename):
    with (OUT / (filename + ".csv")).open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def read(name):
    return json.loads((OUT / (name + ".json")).read_text(encoding="utf8"))


class ExitClockTest(unittest.TestCase):
    def run_case(self, source):
        # The archived studies import sibling modules. Isolate those paths from the other test suites.
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                """
from types import SimpleNamespace as Stub
import numpy as np
from exits import (JUL, MIN, RULE, Reversals, Position, completed_returns, consecutive,
                   phases, asof_returns, ready, tradable)
def tape(minutes):
    t = JUL + MIN*np.array(minutes)
    n = len(minutes)
    o = np.full(n, 100.)
    return Stub(t=t, n=n, ends=t+MIN, ok=np.ones(n,bool), rth=np.ones(n,bool),
                closes=JUL+MIN*np.array([1250,2690,4130]), o=o, l=o.copy(), h=o.copy(), c=o.copy(),
                auction_px=lambda at: 98.)
def feed():
    x = Stub(ends=JUL+MIN*np.arange(-60,12), c=np.full(72,100.))
    x.c[60], x.c[61:]=99.,101.
    return x
def position(m, x=None, mode="main"):
    return Position(m, Reversals(m, feed() if x is None else x), Stub(id=7, signal=JUL),0,mode)
"""
                + source,
            ],
            cwd=HERE,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_no_lookahead_and_stale_minutes(self):
        self.run_case("""
x=feed()
m=tape(range(12))
a=position(m,x).resolve(RULE['R25x5'])
assert a.why=='turn' and a.exit==JUL+5*MIN and a.decided==a.exit and ready(a)>a.exit
x.c[66:]=5.
assert position(m,x).resolve(RULE['R25x5'])==a
x.c[63]=99.
assert position(m,x).resolve(RULE['R25x5']).why=='close'
x=feed()
x.ends=np.delete(x.ends,63)
x.c=np.delete(x.c,63)
assert position(m,x).resolve(RULE['R25x5']).exit==JUL+8*MIN
x=Stub(ends=JUL+MIN*np.array([-66,0,1]), c=np.array([100.,101.,102.]))
assert np.isnan(completed_returns(x)[1])
x.ends[0]+=MIN
assert abs(completed_returns(x)[1]-.01)<1e-12
assert np.isnan(asof_returns(x,np.array([JUL+7*MIN]))[0])
assert list(consecutive(MIN*np.array([1,2,4,5,6]),np.array([1,1,1,0,1],bool)))==[1,2,1,0,1]
""")

    def test_taper_freeze_gap_and_turn_order(self):
        self.run_case("""
s=RULE['T8a60'].stop
assert list(phases(np.array([0,59,60,61,240,500]), np.array([1,1,0,1,0,1],bool),s))==[0,0,0,1,1,2]
assert not tradable(JUL+660*MIN) and tradable(JUL+1140*MIN)
m=tape([0,59,60,240])
m.l[1]=93.
m.o[2]=m.l[2]=93.
q=position(m).resolve(RULE['T8a60'])
assert (q.why,q.level,q.width,q.sold,q.exit)==('stop',1,6.,93.,JUL+61*MIN)
m=tape([0,1,2])
m.l[1]=90.
m.h[1]=105.
assert position(m).resolve(RULE['F8']).why=='stop'
assert position(m).resolve(RULE['R0x1_F8']).why=='turn'
m.o[1]=91.
assert position(m).resolve(RULE['R0x1_F8']).sold==91.
m.o[1]=103.
assert position(m).resolve(RULE['R0x1_F8']).sold==102.
m=tape([0,1,2,3])
assert position(m,mode='turn1').resolve(RULE['R0x1']).exit==JUL+2*MIN
m.h[0]=102.01
assert position(m).resolve(RULE['F0']).why=='close'
m.h[0]=102.03
assert position(m).resolve(RULE['R0x1']).why=='target'
m=tape([0,1300,2690])
m.h[-1]=120.
q=position(m).resolve(RULE['F0'])
assert q.why=='close' and q.sold==98. and ready(q)>q.exit
""")


class ExitStudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = {(r["window"], r["code"]): r for r in records("grid")}

    def test_manifests_and_scalar_oracle(self):
        for name, ref in (
            ("inputs", read("oracle")["inputs"]),
            ("market", read("market")["market"]),
            ("cross", read("quote_check")["quotes"]),
        ):
            meta = json.loads((HERE / (name + "_manifest.json")).read_text(encoding="utf8"))
            s = "\n".join(f"{e['path']} {e['sha256']}" for e in meta["files"])
            self.assertEqual(meta["combined_sha256"], sha256(s.encode()).hexdigest())
            self.assertEqual(meta["combined_sha256"][:12], ref)
            for e in meta["files"]:
                self.assertNotIn(":", e["path"])
                self.assertNotIn("..", Path(e["path"]).parts)
                self.assertFalse(Path(e["path"]).is_absolute())
        counts = read("oracle")
        self.assertEqual(counts["raw_exits"], 127 * 802)
        self.assertEqual(
            sum(int(s["n"]) for (w, k), s in self.grid.items() if w == "h2"), counts["booked"]
        )
        self.assertEqual(counts["booked"], read("checks")["closed_h2"])
        self.assertEqual(counts["compared_equity_paths"], 802)

    def test_forward_selection_before_application(self):
        train = defaultdict(list)
        for r in records("training"):
            self.assertLess(r["from_kst"], r["until_kst"])
            self.assertLess(r["until_kst"], r["apply_until_kst"])
            train[r["window"], r["until_kst"]].append(r)
        self.assertEqual([len(x) for x in train.values()], [802] * 5)
        selections = defaultdict(list)
        for choice in records("choices"):
            pool = train[choice["window"], choice["until_kst"]]
            threshold = float(next(r["cum"] for r in pool if r["code"] == "F0")) * 0.5
            keep = [
                r
                for r in pool
                if r["family"] != "fixed"
                and choice["family"] in (r["family"], "all")
                and int(r["n"]) - int(r["pending"]) >= 5
                and float(r["cum"]) > 0
                and float(r["cum"]) >= threshold
                and int(r["actions"]) >= int(choice["minimum"])
            ]

            def order(x):
                return tuple(round(float(x[k]), 12) for k in ("mdd", "worst", "cum"))

            best = max(keep, key=order)["code"] if keep else "F0"
            self.assertEqual(len(keep), int(choice["eligible"]))
            self.assertEqual(best, choice["code"])
            selections[choice["window"], choice["family"], choice["minimum"]].append(best)
        for row in records("validation"):
            self.assertEqual(
                row["code"], "|".join(selections[row["window"], row["family"], row["minimum"]])
            )
            self.assertEqual(row["pass_base"], "False")

    def test_grid_and_daily_equity(self):
        counts = Counter(r["family"] for r in records("rules"))
        self.assertEqual(counts, {"fixed": 6, "turn": 18, "time": 40, "turn8": 18, "both": 720})
        self.assertEqual(len(self.grid), 802 * 12)
        full = list(records("daily"))
        self.assertEqual(len(full), 115)
        for name in full[0]:
            if name == "session":
                continue
            self.assertAlmostEqual(
                math.prod(1 + float(r[name]) for r in full) - 1,
                float(self.grid["h2", name]["cum"]),
                places=9,
            )
        for (w, _code), s in self.grid.items():
            if w == "q4" and s["family"] != "fixed":
                self.assertEqual(s["pass_base"], "False")
            if w == "h2":
                self.assertEqual(int(s["out_kst_turns"]), 0)
            self.assertLessEqual(float(s["mdd"]), float(s["closed_mdd"]) + 1e-9)

    def test_path_effect_and_replacements(self):
        paths = defaultdict(list)
        ledger = defaultdict(list)
        for r in records("paths"):
            paths[r["window"], r["code"]].append(r)
        for r in records("ledger"):
            if r["role"] != "missed":
                ledger[r["window"], r["code"]].append(r)
        for r in records("impact"):
            key = r["window"], r["code"]
            v = paths[key]
            book = ledger[key]
            self.assertEqual(len(book), int(r["n"]))
            self.assertEqual(
                sum(
                    x["reason"] in ("turn", "stop") and x["original_reason"] == "target"
                    for x in book
                ),
                int(r["same_back_tp"]),
            )
            self.assertAlmostEqual(min(float(s["low_dd"]) for s in v), float(r["mdd"]), places=9)
            self.assertAlmostEqual(float(v[-1]["cum"]), float(r["cum"]), places=9)
            self.assertEqual(
                int(r["deep_days"]), sum(float(s["low_dd"]) <= -0.1 + 1e-10 for s in v)
            )
            base = 1 + float(self.grid[r["window"], "F0"]["cum"])
            ratio = (
                (1 + float(r["common_effect"]))
                * (1 + float(r["added_ret"]))
                / (1 + float(r["missed_ret"]))
            )
            self.assertAlmostEqual(ratio * base - 1, float(r["cum"]), places=9)
            self.assertAlmostEqual(
                math.prod(1 + float(x["ret"]) for x in book) - 1, float(r["cum"]), places=9
            )

    def test_market_evidence_and_replay(self):
        ev = list(records("evidence"))
        meta = read("market")
        self.assertEqual(len(set(e["bar_kst"] for e in ev)), meta["minutes"])
        stops = [e for e in ev if e["why"] == "stop"]
        self.assertEqual(len(stops), meta["stop_events"])
        self.assertTrue(all(int(float(e["hits"])) > 0 for e in stops))
        self.assertEqual(sum(float(e["bid_hits"]) == 0 for e in stops), meta["without_bid_touch"])
        self.assertTrue(all(int(r["missing"]) == 0 for r in records("bid_check")))
        rows = list(records("quote_grid"))
        self.assertEqual(len(rows), 3 * 802)
        for r in rows:
            if r["mode"] == "main":
                for k in ("n", "cum", "mdd", "worst", "stops", "turns"):
                    self.assertEqual(r[k], self.grid["q4", r["code"]][k])
        passed = [
            r
            for r in rows
            if r["mode"] == "bid_both" and r["pass_base"] == "True" and r["family"] != "fixed"
        ]
        self.assertEqual(len(passed), 2)
        self.assertTrue(all(int(r["turns"]) == 0 and r["family"] == "turn8" for r in passed))

    def test_offline_page_values(self):
        spec = importlib.util.spec_from_file_location("soxs_exit_view", HERE / "view.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertGreater(module.check(), 0)
