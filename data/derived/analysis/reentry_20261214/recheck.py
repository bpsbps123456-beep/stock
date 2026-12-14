"""Independent chronological tests on the archived bars. No access to prices beyond a decision."""
import numpy as np
import pandas as pd

from inputs import load, write, OUT, STUDY, calendar, BARS, regular
from rules import Market, PERIODS
from trials import run, EPS
from additional import check_inputs, SNAP, groups
import challenge


def rule_loop(m, begin=0):
    """Independently resolve all 30 permissions and first hits, without maximum accumulation."""
    seen = 0
    for i,sym in enumerate(m.names):
        v={k:a[i] for k,a in m.v.items()}
        yes = np.zeros(30,dtype=bool)
        runlen = 0
        for j in range(len(m.dates)):
            if not v["pos"][j]:
                yes[:] = False
                runlen = 0
            else:
                runlen += 1
                d=j-1
                allow = [True, runlen>=2, runlen>=3]+[False]*27
                if d>=0 and v["c"][d]>max(v["a10"][d],v["a20"][d]):
                    c=v["c"][d]
                    two = d>=1 and v["c"][d-1]>v["green"][d-1]
                    two_hi = two and d>=2 and v["c"][d-2]>v["green"][d-2]
                    bull=v["a10"][d]>v["a20"][d]
                    slope=v["a20"][d]>v["a20"][d-5] if d>=5 else bool(v["up20"][d])
                    q,s=m.names.index("QQQ"),m.names.index("SOXX")
                    q_ok=m.v["c"][q,d]>m.v["a20"][q,d]
                    s_ok=m.v["c"][s,d]>m.v["a20"][s,d]
                    extension=c-v["green"][d]
                    top = v["h"][d]-v["l"][d]
                    hh = c>v["h"][d-1] if d else False
                    advice = v["orange"][d]<=v["red"][d] or v["l"][d]>v["orange"][d]
                    allow[3:25]=[
                        two,two_hi,two and c>v["c"][d-1],hh,c>v["top5"][d],
                        top>0 and c-v["l"][d]>=.7*top,v["volume"][d]>=v["vol20"][d]*1.2,
                        extension>=v["atr"][d]*.25,extension<=v["atr"][d],
                        runlen>1 and v["l"][d]<=v["green"][d],slope,bull,v["strength5"][d]>m.v["strength5"][q,d],
                        q_ok,s_ok,slope or two,q_ok or two,two and top>0 and c-v["l"][d]>=.5*top,
                        hh or two,extension<=v["atr"][d] or two,c>v["last_hour"][d],advice]
                    if v["opening_bars"][j]==3 and np.isfinite(v["p585"][j]):
                        up=v["last15"][j]>v["p570"][j]
                        over=v["last15"][j]>max(v["a10"][d],v["a20"][d])
                        allow[25:]=[True,over,v["low15"][j]>v["green"][j],up,up and over]
                yes |= np.asarray(allow)
                if j>=begin:
                    assert (m.allowed[:,i,j]==allow).all(), (sym,m.dates[j],np.flatnonzero(m.allowed[:,i,j]!=allow))
            if j>=begin:
                assert (m.pos[:,i,j]==yes).all(),(sym,m.dates[j])
                seen += len(yes)
    return seen


def market_recheck(m):
    """Opening price and last hour checked on the actual SIP rows of the five comparison names."""
    cal=calendar()
    for name in ["SOXL","KORU","MU","SOXX","SPY"]:
        i=m.names.index(name)
        b=regular(pd.read_parquet(BARS/f"{name}.parquet"),cal)
        by={d:g for d,g in b.groupby("date")}
        for j,d in enumerate(m.dates):
            if d.month<7:
                continue
            day=by[d]
            early=day[day.minute.isin([570,575,580])]
            if len(early)==3:
                assert early.Open.iloc[0]==m.v["p570"][i,j]
                assert early.Close.iloc[-1]==m.v["last15"][i,j]
                assert early.Low.min()==m.v["low15"][i,j]
            assert day.loc[day.minute.eq(585),"Open"].iloc[0] == m.v["p585"][i,j]
            assert day.loc[day.minute.ge(585),"Low"].min()==m.v["post45"][i,j]
            assert day.Volume.sum()==m.v["volume"][i,j]
            price=day.loc[day.minute.eq(cal.loc[d,"close"]-60),"Open"]
            if len(price):
                assert price.iloc[0]==m.v["last_hour"][i,j]


def account_loop(w,pf):
    # Capital at the next open is updated directly, independently of close-to-open gap multiplication.
    p=w.pos
    size=p.shape[:2]
    start,peak=np.ones(size),np.ones(size)
    dd,worst=np.zeros(size),np.zeros(size)
    for t in range(p.shape[-1]):
        o=w.v["o"][:,t]
        c=w.v["c"][:,t]
        l=w.v["l"][:,t]
        if w.late[...,t].any():
            o=np.where(w.late[...,t],w.v["p585"][:,t],o)
            l=np.where(w.late[...,t],w.v["post45"][:,t],l)
        active=p[...,t]
        hold=np.where(active,start*c/o,start)
        lowest=np.where(active,start*l/o,start)
        dd=np.minimum(dd,hold/peak-1)
        worst=np.minimum(worst,lowest/peak-1)
        peak=np.maximum(peak,hold)
        if t+1<len(w.dates):
            start=np.where(active,start*w.v["o"][:,t+1]/o,start)
    for actual,k in [(hold-1,"ret"),(dd,"dd"),(worst,"lowdd")]:
        np.testing.assert_allclose(actual,pf[k],atol=1e-10)
    return int(np.prod(size))


def independent_daily(days,m,cal):
    """Start with raw daily closes. Update both exponential averages after each observation.
    The volume history omits the current day and the approval date precedes the fill.
    """
    def field(k):
        return days[days.sym.isin(m.names)].pivot(index="date",columns="sym",values=k).reindex(
            index=cal.index, columns=m.names).to_numpy()
    closes,volumes=field("c"),field("volume")
    a=np.full(len(m.names),np.nan)
    b=a.copy()
    live=np.ones((3,len(m.names)),dtype=bool)
    last_above=np.zeros(len(m.names),dtype=bool)
    count=0
    for j,date in enumerate(cal.index):
        if date>=pd.Timestamp("2026-07-01"):
            actual=m.pos[[0,5,6],:,m.dates.get_loc(date)]
            np.testing.assert_array_equal(actual,live,err_msg=str(date))
            count+=actual.size
        c=closes[j]
        available=np.isfinite(c)
        a=np.where(~available,a,np.where(np.isnan(a),c,a+(c-a)*2/11))
        b=np.where(~available,b,np.where(np.isnan(b),c,b+(c-b)*2/21))
        red=(c<a) & (c<b)
        green=(c>a) & (c>b)
        live[:,red]=False
        volume=(volumes[j]*20>=volumes[j-20:j].sum(axis=0)*1.2) if j>=20 else False
        ready=green & ((a>b) | volume)
        live[0] |= green
        live[1] |= ready
        live[2] |= ready | (green & last_above)
        last_above=green
    return count


def compare_to_signal_dates(m):
    rows=[]
    old=pd.read_csv(STUDY/"results/next_week.csv")
    for key,oldname in [("jul","h2"),("q4","q4"),("nov","nov"),("release","since_rule")]:
        w=m.window(*PERIODS[key])
        s,t=np.nonzero(w.fresh)
        ok=t+4<len(w.dates)
        down=np.where(ok,w.v["c"][s,np.minimum(t+4,len(w.dates)-1)]/w.v["o"][s,t]-1 < -EPS,False)
        row=old[(old.window==oldname)&(old.group=="all")&(old.signal=="back")].iloc[0]
        assert row.n==int((ok & (t>0)).sum())
        assert row.negative==int((down & (t>0)).sum())
        rows.append(dict(window=key,signal_count=row.n,signal_down=row.negative,first_open_n=(t==0).sum(),
                         first_open_down=down[t==0].sum(),execution_count=ok.sum(),execution_down=down.sum()))
    write(pd.DataFrame(rows),"date_check")


def main():
    frame=load()
    m=Market.make(frame)
    total=rule_loop(m,m.dates.searchsorted(pd.Timestamp("2026-07-01")))
    market_recheck(m)
    compare_to_signal_dates(m)
    chosen=pd.read_csv(OUT/"choices.csv")
    by_month={int(k):dict(zip(a.group,a.id)) for k,a in chosen.groupby("month")}
    samples=0
    for k,dates in PERIODS.items():
        w=m.window(*dates,rolling=by_month if k=="q4" else None)
        pf,ep,_=run(w,k)
        samples+=account_loop(w,pf)
        assert (ep["enter"][0]==ep["t"]).all()
        if w.locks:
            for f,group in enumerate(("daily","opening")):
                for s,t,stop in zip(ep["s"],ep["t"],ep["end"]):
                    chosen_id=by_month[w.dates[t].month][group]
                    assert np.all(w.locks[f][s,t:stop]==chosen_id)
                    np.testing.assert_array_equal(w.pos[30+f,s,t:stop],w.pos[chosen_id,s,t:stop])
    check_inputs()
    names,new=groups()
    cal=calendar()
    days,panel=challenge.universe(pd.read_parquet(SNAP),cal,new)
    more=challenge.market(days,cal,new.loc[panel.reason.eq("ok")])
    prior=challenge.original(frame)
    n2=0
    old_daily=challenge.market(days,cal,names)
    extra=sum(independent_daily(days,x,cal) for x in [old_daily,more])
    for m2 in [prior,old_daily,more]:
        for span in challenge.TESTS:
            w=m2.window(*PERIODS[span])
            pf,e,_=run(w,span)
            n2+=account_loop(w,pf)
    print("날짜·종목·규칙",total,"별도 일봉 판정",extra,"계좌",samples,"추가 대조 계좌",n2)


if __name__=="__main__":
    main()
