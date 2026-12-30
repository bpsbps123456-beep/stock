"""Compare the offline study to untouched Claude code and the desk parity file."""
import json
import subprocess
import sys
import pandas as pd
import numpy as np

from study import D, WINDOWS, compound, daily, intervals, load, manifest, save, stats, walk


def approx(x,y):
    np.testing.assert_allclose(x,y,atol=0.00000051,rtol=0)


def verify_claude(d):
    result = json.loads(subprocess.check_output([sys.executable, str(D/"claude_check.py")]))
    checks = result["checks"]
    for k in ("incomplete_input_dates", "bench_input_date_differences", "paper_ticker_field_mismatch",
              "exit_not_next_entry", "tickers_without_sector"):
        assert not checks[k]
    assert len(checks["overlap"]) == 3
    assert all(v["ok"] and v["dates_equal"] for v in checks["overlap"].values())
    assert set(result["audit"])==set(d.e)
    for row in d.itertuples():
        sector, r3, same = result["audit"][row.e]
        assert sector==row.sector
        approx(r3,row.k3)
        if row.n:
            approx(same,row.same)
        else:
            assert same is None
    for window,start in WINDOWS.items():
        if window=="locked":
            continue
        x = result["windows"][start+"..2026-12-29"]
        u = d[d.e>=start]
        ev, other, two = u[u.n>0], u[u.n==0], u[u.n==2]
        for key,frame,col in (("event_equal3",ev,"k3"), ("no_event_equal3",other,"k3"),
                              ("event_matched_group",ev,"same")):
            s = stats(frame,col)
            for metric,value in x[key].items():
                if metric in ("best","worst"):
                    assert value[0] == s[metric+"_date"]
                    approx(value[1],s[metric])
                else:
                    approx(value,s[metric])
        assert x["exactly_two_days"]==len(two)
        assert x["both_positive"]==(two.positives==2).sum()
        assert x["pair_beats_isolated"]==(two.gap>0).sum()
        assert x["triples"]==(ev.n==3).sum()
        assert x["cybersecurity_entry_dates"]==ev.loc[ev.sector=="사이버보안","e"].tolist()
        approx(x["event_minus_none_mean_pp"],ev.k3.mean()-other.k3.mean())
        approx(x["pair_minus_isolated_mean_pp"],two.gap.mean())
        approx(x["matched_minus_equal3_mean_pp"],ev.extra.mean())
    print("Claude verification passed. 126 daily comparisons and four windows.")


def verify_walk(d):
    w, monthly = walk(d)
    # Cross-check using row offsets. The immediately preceding entry has not exited yet.
    for i,row in w.iterrows():
        u = d.iloc[max(0,i-21):max(i-1,0)]
        assert row.length==len(u)
        assert not len(u) or u.exit.iat[-1]==d.t.iat[i]
        assert row.choose==bool(i>=21 and u.extra.mean()>0)
    assert (monthly.last_exit<=monthly.decision).all()
    for _,x in d.groupby(d.e.str[:7]):
        full = (1+compound(x[x.n>0].k3)/100)*(1+compound(x[x.n==0].k3)/100)
        approx(full,1+compound(x.k3)/100)


def audit_feeds(d):
    # Compact desk replay output from audit.py. Verify hashes before recomputing.
    f = D/"replay_manifest.json"
    if not f.exists():
        manifest.write(f,[D/"parity.csv",D/"feed_changes.csv",D/"audit_manifest.json"],
                       provider="audit.py / desk rank_signals / Alpaca SIP")
    m = manifest.verify(f)
    changes = pd.read_csv(D/"feed_changes.csv",dtype={"ranks":str}, keep_default_na=False,
                          na_values={"same":[""],"other":[""],"extra":[""],"gap":[""],"same_24":[""]})
    p = pd.read_csv(D/"parity.csv")
    assert p.e.tolist()==d.loc[~d.locked,"e"].tolist()
    assert p.history.tolist()==d.loc[~d.locked,"names"].tolist()
    assert list(p[~p.equal].desk)==list(changes.names) and list(p[~p.equal].e)==list(changes.e)
    b = d.copy().set_index("e")
    alt = changes.set_index("e")
    b.loc[alt.index,alt.columns] = alt
    b = b.reset_index()
    assert (d.n.gt(0) == b.n.gt(0)).all() and d.sector.equals(b.sector)
    assert b.loc[b.e>="2026-10-01","k3"].equals(d.loc[d.e>="2026-10-01","k3"])
    rows=[]
    bands=[]
    for name,x in [("research",d),("desk",b)]:
        w, monthly = walk(x)
        bands.extend(dict(feed=name,**r) for r in intervals(x) if r["metric"]!="event-none_netEW")
        same=x[x.n>0]
        mixed=x[x.n==0]
        cyber=x[x.sector=="사이버보안"]
        rows.append(dict(feed=name,events=len(same),pairs=int((x.n==2).sum()),triples=int((x.n==3).sum()),
                         mean_event=same.k3.mean(),mean_mixed=mixed.k3.mean(),mean_group=same.same.mean(),
                         same_minus_3=same.extra.mean(),pair_minus_other=x.gap.mean(),
                         cyber_avg=cyber.same.mean(),prior_nov=monthly.delta.iat[0],
                         choose_same_nov=monthly.choose.iat[0],nov_compound=monthly.result.iat[0],
                         k3_jul=compound(x.k3), rolling_jul=compound(w["rolling"]),
                         k3_nov=compound(x.loc[x.e>="2026-11-01","k3"]),
                         rolling_nov=compound(w.loc[w.e>="2026-11-01","rolling"])))
    r=pd.DataFrame(rows)
    save("feeds",r)
    save("feed_intervals",pd.DataFrame(bands))
    print(manifest.sha12(m),r.round(5).to_string(index=False))


def check_example(d):
    # Descriptive only. Do not assign a next-open price to the day that prompted the question.
    opening=pd.read_csv(D/"opening.csv")
    case=opening[opening.e=="2026-12-30"].set_index("ticker").loc[["OKTA","AKAM"]]
    early=100*(case.o24/case.open-1)
    assert early.round(2).tolist()==[5.25,2.97] and round(early.mean(),2)==4.11
    above=d.loc[(d.n>0)&(d.same_24>early.mean())]
    assert above.e.tolist()==["2026-12-10"]
    assert above.matched.iat[0]=="MU SNDK"
    assert (round(above.same_24.iat[0],2),round(above.same.iat[0],2))==(4.49,-2.41)
    assert "2026-12-30" not in set(d.e)
    print("Illustration checked. One higher early gain in", d.n.gt(0).sum(), "event days.")


if __name__=="__main__":
    records=load()
    d=daily(records)
    verify_claude(d)
    verify_walk(d)
    audit_feeds(d)
    check_example(d)
    print("All checks passed.")
