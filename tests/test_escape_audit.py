"""Synthetic data only. The audit's local market cache is not a test-suite dependency."""
import importlib
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parents[1] / "data/derived/analysis/escape_audit_20261214"


def modules():
    before = list(sys.path)
    names = ["accounts", "signals", "evidence", "sources", "fetch_alpaca", "verify", "pause_check"]
    original = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    try:
        sys.path.insert(0, str(FOLDER))
        return [importlib.import_module(n) for n in ("accounts", "signals", "evidence", "verify", "pause_check")]
    finally:
        sys.path[:] = before
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(original)


acc, sig, events, checks, breaks = modules()


class EscapeAuditTests(unittest.TestCase):
    def test_equal_does_not_switch_and_future_does_not_change_the_past(self):
        price = pd.Series([10., 10., 8., 8.5, 12.])
        states, low, high = sig.after(price)
        self.assertEqual(states.tolist(), [1,1,0,0,1])
        self.assertEqual(sig.after(pd.concat([price,pd.Series([.1])],ignore_index=True))[0][:5].tolist(),
                         states.tolist())
        self.assertEqual(sig.after(pd.Series([10.,8.,9.]),3,3)[0].tolist(), [1,0,0])
        self.assertLess(low.iloc[2], high.iloc[2])

    def test_gap_belongs_to_previous_session_and_switch_cost_is_charged_once(self):
        pos = np.array([1., 0., 1.])
        o = np.array([100.,80.,50.])
        c = np.array([120.,60.,55.])
        low = np.array([95.,40.,45.])
        r = acc.curve(pos,o,c,low)
        self.assertAlmostEqual(r["ret"], -.12)
        self.assertAlmostEqual(r["dd"], 80/120 - 1)
        self.assertAlmostEqual(r["lowdd"], 72/120 - 1)
        taxed = acc.curve(pos,o,c,low,.01)
        self.assertAlmostEqual(taxed["ret"], .88*.99**2-1)
        self.assertEqual(taxed["switches"], 2)

    def test_early_close_no_after_hours_or_same_day_input(self):
        # Short session. 12:50 starts the sixth 40-minute bin, 13:00 is excluded.
        cal = pd.DataFrame({"close":[780,960]}, index=pd.to_datetime(["2026-11-27","2026-11-30"]))
        clock = pd.to_datetime(["2026-11-27 "+s for s in ("09:25","09:30","10:05","10:10","12:45","12:50","12:55","13:00")]
                               + ["2026-11-30 09:30","2026-11-30 09:35"]).tz_localize("America/New_York")
        prices = [999,1,10,20,30,35,40,999,19,17]
        raw = pd.DataFrame({"Open":prices,"Close":prices,"Low":prices},index=clock)
        x = pd.DataFrame({"red":[5.,3.],"pos":[1,1],"l":[1.,17.]},index=cal.index)
        x.index.name = "date"
        result = sig.cash_intraday(x, sig.regular(raw,cal))
        level = 10.
        for value in (20.,30.,40.):
            level += (value-level)*2/101
        self.assertAlmostEqual(result.orange.iloc[1],level)
        self.assertTrue(np.isnan(result.orange.iloc[0]))
        self.assertFalse(result.warn.iloc[1])
        self.assertAlmostEqual(checks.intraday_clock(raw,cal).at_open.iloc[1],level)

    def test_first_bar_can_have_a_stale_warning_after_a_missing_print(self):
        cal = pd.DataFrame({"close":[960,960,960]}, index=pd.bdate_range("2026-07-06",periods=3))
        clock = pd.to_datetime(["2026-07-06 15:55","2026-07-07 15:50",
                                "2026-07-08 09:30","2026-07-08 15:55"]).tz_localize("America/New_York")
        raw = pd.DataFrame({"Close":[100.,10.,11.,11.],"Low":[90.,9.,10.,10.]},index=clock)
        data = checks.intraday_clock(raw,cal)
        self.assertAlmostEqual(data.at_open.iloc[2],100)
        self.assertAlmostEqual(data.line.iloc[2],100-90*2/101)

    def test_window_censoring_and_same_day_split(self):
        a = pd.DataFrame({"after":[0,0,1,1,1,1,0], "pos":[1,0,0,1,1,1,1],
                          "o":[10.]*7,"c":[10.]*7,"l":[9.]*7})
        result = sig.future(a)
        self.assertEqual(result.out0to4.iloc[0],1)
        self.assertEqual(result.out1to5.iloc[0],0)
        self.assertEqual(result.out1to5.iloc[1],1)
        self.assertTrue(result.out1to5.iloc[2:].isna().all())
        self.assertEqual(result.low5.notna().sum(),2)

    def test_prior_warning_must_belong_to_current_hold_and_account_for_dst(self):
        dates = pd.to_datetime(["2026-10-28","2026-10-29","2026-10-30","2026-11-02"])
        a = pd.DataFrame({"sym":"X","date":dates,"pos":[1,1,0,1],"warn":[True,False,False,True],
                          "hit_orange":[600,np.nan,np.nan,600],"out":[False,True,False,True],
                          "o":10.,"c":10.,"red":9.,"low5":np.nan,"zone":1})
        result = events.add_events(a)
        self.assertTrue(result.earlier5.iloc[1])
        self.assertFalse(result.earlier5.iloc[3])
        self.assertEqual(result.in_hours.tolist(), [True,False,False,False])
        self.assertEqual(result.warn_kst.iloc[-1]-result.warn_kst.iloc[0],60)

    def test_missing_price_is_never_filled_with_daily_open_on_a_switch(self):
        z = pd.DataFrame({"date":pd.bdate_range("2026-07-01",periods=3), "sym":"X","group":"g",
                          "pos":[1,0,0],"single":[1,0,0],"pause":[1,0,0],
                          "o":100.,"c":100.,"l":90.,"first5":100.,"p575":[100.,np.nan,100.],
                          "p595":[100.,99.,np.nan]})
        r = acc.frame(z,"h2",z.date.min(),z.date.max()).iloc[0]
        self.assertTrue(np.isnan(r.delay0935_ret))
        self.assertAlmostEqual(r.delay0955_ret,-.01)

    def test_candidate_selection_does_not_see_the_test_month(self):
        d = pd.bdate_range("2026-07-01","2026-12-11")
        z = pd.DataFrame({"date":d, "sym":"X","group":"g","pos":1,"single":0,
                          "o":100.,"c":100.,"l":90.})
        choices, _ = acc.forward(z)
        self.assertTrue(choices.selected.eq("ema20").all())
        z.loc[z.date.dt.month==10,"c"] = 105.
        z.loc[z.date.dt.month==10,"o"] = 105.
        z.loc[z.date.eq("2026-10-01"),"o"] = 100.
        choices, _ = acc.forward(z)
        self.assertEqual(choices.selected.iloc[0],"ema20")
        self.assertEqual(choices.selected.iloc[1],"base")

    def test_one_day_break_control_preserves_the_number_of_days(self):
        dates = pd.bdate_range("2026-06-30","2026-12-11")
        z = pd.DataFrame({"date":dates,"sym":"X","pos":1,"enabled":True,"out":False,
                          "pause":1,"o":100.,"c":100.,"l":100.})
        z.loc[z.date.eq("2026-07-01"),"pause"] = 0
        z.loc[z.date.gt("2026-07-01"),["o","c","l"]] = 80.
        result = breaks.compare_breaks(z).set_index("window")
        self.assertEqual(result.at["h2","days"],1)
        self.assertAlmostEqual(result.at["h2","over_control_ret"],.20)
        self.assertAlmostEqual(result.at["h2","over_control_dd"],.20)
        self.assertTrue(np.isnan(result.at["q4","over_control_ret"]))
