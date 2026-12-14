"""Synthetic fixtures only. No keys, market bars, OneDrive cache or web access required."""
import importlib
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd


def modules():
    before=list(sys.path)
    study=Path(__file__).resolve().parents[1]/"data/derived/analysis/reentry_20261214"
    modules_to_test=["inputs","rules","trials","challenge","diagnostics","study","recheck"]
    names=modules_to_test+["signals","sources","fetch_alpaca","accounts","additional","train","timing"]
    original={n:sys.modules.pop(n) for n in names if n in sys.modules}
    try:
        sys.path.insert(0,str(study))
        return [importlib.import_module(n) for n in modules_to_test]
    finally:
        sys.path[:]=before
        for n in names:
            sys.modules.pop(n,None)
        sys.modules.update(original)


inputs,rules,trials,challenge,diagnostics,study,checks=modules()


def fixture():
    # Oct 29 and 30, then November. A one-session false break, one long holding, one open.
    dates=pd.bdate_range("2026-10-28",periods=13)
    symbols=["QQQ","SOXX"]
    c=np.array([101,90,103,98,105,106,108,107,92,93,106,107,109.])
    p=np.array([0,1,0,1,1,1,1,1,1,0,0,1,1])
    base=dict(c=c,pos=p,o=[100,102,91,104,100,110,106,109,105,91,94,101,102],
              l=np.minimum(95.,c-1),h=np.maximum(109.,c+2),red=95,green=100,up20=1,
              a10=99,a20=100,top5=108,strength5=.1,volume=10,vol20=10,atr=3,
              last_hour=101,orange=98,opening_bars=3,p570=104,p575=105,p580=104,
              p585=102,p590=100,p595=99,last15=103,low15=100,post45=97)
    v={k:np.broadcast_to(np.asarray(a,float),(2,len(dates))).copy() for k,a in base.items()}
    v["first_prev"]=rules.lag(v["pos"])
    v["volume"][:,5]=12
    v["l"][:,3]=44
    v["post45"][:,3]=99
    v["p585"][:,3]=103
    v["opening_bars"][:,1]=2
    pos,ok=rules.decide(v,symbols)
    return rules.Market(symbols,np.array(["a","b"]),dates,v,pos,ok)


def full(m,**kw):
    return m.window(m.dates[1],m.dates[-1],**kw)


class ReentryAuditTests(unittest.TestCase):
    def test_cash_after_a_one_day_reversal_and_difference_between_wait_and_confirm(self):
        m=fixture()
        self.assertFalse(m.pos[1,0,1])
        self.assertFalse(m.pos[1,0,2])
        self.assertTrue(m.pos[1,0,4])       # inside the band on day 3
        self.assertTrue(m.pos[2,0,5])
        self.assertFalse(m.pos[3,0,5])
        self.assertTrue(m.pos[3,0,6])
        self.assertTrue(m.pos[3,0,8])       # red close is known at the end of this day
        self.assertFalse(m.pos[:,0,9].any())

    def test_0945_excludes_first_quarter_hour_price_and_missing_bars(self):
        m=fixture()
        self.assertFalse(m.allowed[25:,0,1].any())
        self.assertTrue(m.allowed[26,0,3])
        self.assertFalse(m.allowed[27,0,3])  # equality is not above
        self.assertFalse(m.allowed[28,0,3])
        w=full(m)
        ep=trials.outcomes(w)
        self.assertFalse(ep["accepted"][26,0])
        self.assertEqual(ep["entry_px"][26,1],103)
        self.assertAlmostEqual(ep["ret"][26,1],91/103-1)
        self.assertAlmostEqual(ep["dd5"][0,1],44/104-1)
        self.assertAlmostEqual(ep["dd5"][26,1],95/103-1)
        self.assertFalse(ep["ok5"][:,2].any())
        self.assertTrue(np.isnan(ep["r5"][:,2]).all())
        self.assertAlmostEqual(ep["ret"][0,2],109/101-1)

    def test_0945_permission_does_not_use_fill_price_or_rest_of_session(self):
        m=fixture()
        for key in ["p585","post45","c","h","l","volume"]:
            m.v[key][:,3]=1.
        _,new=rules.decide(m.v,m.names)
        np.testing.assert_array_equal(new[:,:,:4],m.allowed[:,:,:4])
        m.v["p585"][:,3]=np.nan
        _,new=rules.decide(m.v,m.names)
        self.assertFalse(new[25:,0,3].any())

    def test_volume_uses_twenty_prior_sessions_and_exact_barrier(self):
        r=pd.DataFrame(dict(c=[100.]*22,h=[101.]*22,l=[99.]*22,volume=[10.]*20+[12.,88.]))
        f=inputs.features(r)
        self.assertEqual(f.vol20.iloc[20],10.)
        self.assertEqual(f.vol20.iloc[21],10.1)
        self.assertTrue(np.isnan(f.vol20.iloc[19]))
        m=fixture()
        self.assertTrue(m.allowed[9,0,6])
        self.assertFalse(m.allowed[9,0,5])
        self.assertFalse(m.allowed[9,0,7])
        self.assertTrue(m.pos[9,0,7])

    def test_extra_filters_may_retest_but_cannot_buy_between_the_two_lines(self):
        m=fixture()
        v=m.v
        above=v["c"]>v["green"]
        vol=v["volume"]>=v["vol20"]*1.2
        fast=v["a10"]>v["a20"]
        fast[:,3]=True   # no close above green on day 3
        ok=challenge.candidate(v["pos"].astype(bool),above,fast,vol)
        pos=rules.positions(ok,v["pos"].astype(bool))
        self.assertFalse(pos[5:,0,4].any())
        self.assertTrue(pos[5:,0,6].all())
        self.assertFalse(pos[5:,0,9].any())
        self.assertFalse(pos[5,0,12])
        self.assertTrue(pos[6,0,12])
        fast[:,2]=True
        fast[:,0]=True
        ok=challenge.candidate(v["pos"].astype(bool),above,fast,vol)
        self.assertTrue(ok[5:,0,1].all())
        self.assertTrue(ok[5:,0,3].all())

    def test_window_carry_is_identical_until_next_exit(self):
        m=fixture()
        w=m.window(m.dates[4],m.dates[-1])
        self.assertTrue(w.pos[:,:,0:5].all())
        self.assertFalse(w.fresh[:,:5].any())
        self.assertFalse(w.late[:,:,0].any())
        self.assertFalse(w.pos[:,:,5].any())
        self.assertFalse(m.window(m.dates[4],m.dates[-1],inherited=True).pos[9,0,0])
        self.assertEqual(trials.outcomes(w)["t"].tolist(),[7,7])

    def test_monthly_selection_is_locked_to_episode_not_fill_month(self):
        m=fixture()
        ids={10:dict(daily=1,opening=26),11:dict(daily=2,opening=27)}
        m.dates=pd.bdate_range("2026-10-27",periods=len(m.dates))
        w=full(m,rolling=ids)
        self.assertEqual(w.dates[2],pd.Timestamp("2026-10-30"))
        self.assertEqual(w.dates[3],pd.Timestamp("2026-11-02"))
        self.assertEqual(w.locks[0][0,3],1)
        self.assertTrue(w.pos[30,0,3])
        self.assertFalse(w.pos[2,0,3])
        self.assertTrue(w.late[31,0,2])
        self.assertEqual(w.locks[1][0,11],27)
        self.assertFalse(w.pos[30,0,11])

    def test_exit_gap_and_switch_cost_and_independent_path(self):
        w=full(fixture())
        pf=trials.portfolio(w)
        self.assertAlmostEqual(pf["ret"][0,0],(91/102)*(91/104)*(109/101)-1)
        self.assertEqual(checks.account_loop(w,pf),60)
        fees=trials.portfolio(w,fee=.0025)
        self.assertAlmostEqual(fees["ret"][0,0],(1+pf["ret"][0,0])*(1-.0025)**4-1)
        self.assertAlmostEqual(w.fills(5)[26,0,2],100)
        self.assertAlmostEqual(w.fills(10)[26,0,2],99)
        self.assertAlmostEqual(w.fills(10)[26,0,8],104)
        self.assertAlmostEqual(w.fills(10)[26,0,3],100)

    def test_paired_account_reconciliation_and_open_mark(self):
        w=full(fixture())
        pf,ep,tab=trials.run(w,"x")
        stats=diagnostics.attribution("x",w,ep,pf)
        self.assertEqual(stats[0]["sum_log"],0)
        journal=diagnostics.ledger(w,ep,[0,1,26])
        self.assertEqual(len(journal),18)
        self.assertTrue(journal[journal.id.eq(0)].mark.sum()==2)
        self.assertEqual(tab.loc[0,"opportunities"],6)
        self.assertEqual(tab.loc[0,"count5"],4)
        self.assertEqual(tab.loc[1,"entered"],4)
        self.assertEqual(tab.loc[1,"delayed"],4)
        self.assertTrue(np.isfinite(tab.loc[1,"match5"]))

    def test_eligibility_ties_and_strict_positive_forward_gate(self):
        sample=pd.DataFrame([[0,True,0.,0.,1.],[1,True,.1,.4,.7],[2,True,.1,.4,.7],
                             [3,False,.2,.8,.9],[26,True,0.,.2,.8]],
                            columns="id eligible floor total winners_kept".split())
        self.assertEqual(trials.pick(sample),{"daily":1,"opening":26})
        items=pd.DataFrame([dict(id=k,window="q4",coverage=True,dr=.3,dm=0 if k==26 else .1,
                                 rate5=.5 if k==0 else .4) for k in (0,1,26,30,31)])
        got=study.labels(items,{10:{"daily":1,"opening":26}})
        self.assertEqual(got.passed.tolist(),[True,False])
        items=pd.DataFrame([dict(window=n,cohort="new",id=k,coverage=True,dr=0 if n=="nov" and k=="A" else .2,
                            dm=.1,rate5=.5 if k=="0" else .4) for n in ("nov","q4") for k in ("0","A","B")])
        flags=challenge.verify_hypotheses(items)
        self.assertEqual(flags.both_windows.tolist(),[False,False,True,True])
