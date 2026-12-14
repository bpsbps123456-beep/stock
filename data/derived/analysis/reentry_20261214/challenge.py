"""Separate, post-hoc confirmation on untouched symbols. No optimization on the new list."""
import numpy as np
import pandas as pd
from inputs import calendar, load, write
from additional import groups, check_inputs, SNAP
from rules import Market, PERIODS, lag, positions, LABELS
from trials import run, summary, portfolio, EPS
from diagnostics import attribution, symbol_table, ledger, exposures
from timing import signal_only, split_entries, leave_one_week

IDS = ["0","1","3","9","14","A","B"]
TEXT = [LABELS[int(k)] for k in IDS[:5]]+["정배열 또는 거래량","정배열 또는 거래량 또는 2일"]
TESTS = ["q3","jul","q4","nov","release"]


def universe(data, cal, membership):
    assert not data.duplicated(["date","sym"]).any()
    assert data.date.isin(cal.index).all()
    valid = (data.volume.gt(0) & data.l.gt(0)
             & data.l.le(data[["o","c"]].min(axis=1)) & data.h.ge(data[["o","c"]].max(axis=1))
             & data[["o","h","l","c","volume"]].notna().all(axis=1))
    good = data[valid]
    panel = membership.rename("sector").to_frame()
    panel["warmup"] = good.loc[good.date.dt.year.eq(2025)].groupby("sym").size()
    panel["current"] = good.loc[good.date.dt.year.eq(2026)].groupby("sym").size()
    panel = panel.fillna(0)
    panel["reason"] = np.select([panel.warmup.lt(130),panel.current.ne(238)],["warmup","2026_incomplete"],default="ok")
    return good,panel


def candidate(p,above,fast,vol,prior=None):
    first = p & ~(lag(p) if prior is None else prior)
    strong = fast | vol
    twice = above & lag(above)
    permissions=[p,p & ~first]
    for cond in [twice,vol,fast,strong,strong|twice]:
        permissions.append(p & lag(above & cond))
    return np.stack(permissions)


def market(data,cal,membership):
    use = data.loc[data.sym.isin(membership.index)]
    def wide(x):
        return use.pivot(index="date",columns="sym",values=x).reindex(index=cal.index,columns=membership.index)
    c,volume=wide("c"),wide("volume")
    ea=c.ewm(span=10,adjust=False,ignore_na=True).mean()
    eb=c.ewm(span=20,adjust=False,ignore_na=True).mean()
    # Post-close comparison is algebraically identical to testing the unpadded prior-day bands.
    above = ((c>ea)&(c>eb)).to_numpy().T
    below = ((c<ea)&(c<eb)).to_numpy().T
    state = pd.DataFrame(np.where(above,1.,np.where(below,0.,np.nan))).ffill(axis=1).fillna(1).to_numpy(bool)
    p = lag(state,fill=True)
    pulse=(volume>=1.2*volume.rolling(20).mean().shift()).to_numpy().T
    ok = candidate(p,above,(ea>eb).to_numpy().T,pulse)
    pos = positions(ok,p)
    keep = (cal.index.year == 2026)
    raw = {"first_prev":lag(p,fill=True)[:,keep],"pos":p[:,keep],"c":c.to_numpy().T[:,keep]}
    raw.update({x:wide(x).to_numpy().T[:,keep] for x in ("o","l")})
    return Market(membership.index.to_list(),membership.to_numpy(),cal.index[keep],raw,pos[:,:,keep],ok[:,:,keep])


def original(frame):
    base=Market.make(frame)
    v = base.v
    ok = candidate(v["pos"].astype(bool),v["c"]>v["green"],v["a10"]>v["a20"],
                   v["volume"]>=1.2*v["vol20"],v["first_prev"].astype(bool))
    pos = positions(ok,v["pos"].astype(bool))
    np.testing.assert_array_equal(pos[:5],base.pos[[0,1,3,9,14]])
    return Market(base.names,base.groups,base.dates,v,pos,ok)


def label(tab,cohort):
    q=tab.copy()
    q["cohort"] = cohort
    if "rule" in q:
        q["rule"] = q.id.map(dict(enumerate(TEXT)))
    q["id"] = q.id.map(dict(enumerate(IDS)))
    return q


def test(panel, cohort, tables):
    for win in TESTS:
        w=panel.window(*PERIODS[win])
        pf,ep,tab=run(w,win)
        tables["challenge"].append(label(tab,cohort))
        tables["challenge_effects"].append(label(split_entries(win,w,ep),cohort))
        immediate,balanced=signal_only(win,w,ep)
        tables["initial_green"].append(immediate.assign(cohort=cohort))
        tables["initial_matched"].append(balanced.assign(cohort=cohort))
        tables["week_check"].append(leave_one_week(win,w,ep).assign(cohort=cohort))
        tables["challenge_attribution"].append(label(pd.DataFrame(attribution(win,w,ep,pf)),cohort))
        if win in ("q4","nov","jul"):
            shifts=pd.DataFrame(exposures(win,w,ids=[5,6]))
            tables["challenge_rotations"].append(label(shifts,cohort))
            cuts = []
            for fee in (.001,.0025):
                perf=portfolio(w,fee=fee)
                for k in range(len(perf["ret"])):
                    cuts.append(dict(window=win,id=k,fee=fee,
                             dr=np.median(perf["ret"][k]-perf["ret"][0]),dm=np.median(perf["dd"][k]-perf["dd"][0])))
            tables["challenge_cost"].append(label(pd.DataFrame(cuts),cohort))
        if cohort=="new" and win in ("q4","nov","jul"):
            groups=[]
            for g in sorted(set(panel.groups)):
                pick=panel.groups==g
                if not pick.any():
                    continue
                t=summary(w,pf,ep,win,subset=pick,rules=[0,5,6])
                if len(t):
                    groups.append(t.assign(sector=g))
            tables["challenge_sectors"].append(label(pd.concat(groups),cohort))
        if cohort=="new" and win not in ("q4","nov"):
            continue
        by_stock=symbol_table(w,pf,win)
        if cohort=="new":
            by_stock=by_stock.loc[by_stock.id.isin([0,5,6])]
        tables["challenge_symbols"].append(label(by_stock,cohort))
        if cohort=="old_regular" and win in ("jul","q4"):
            tables["challenge_ledger"].append(label(ledger(w,ep,[5,6]).drop(columns="applied").assign(window=win),cohort))


def main():
    frame=load()
    check_inputs()
    base,others=groups()
    days=pd.read_parquet(SNAP)
    old=days.loc[days.sym.isin(base.index) & days.date.dt.year.eq(2026)]
    overlap=old.merge(frame,on=["sym","date"],validate="one_to_one",suffixes=("","_old"))
    assert len(overlap)==161*238
    for col in "ohlc":
        np.testing.assert_array_equal(overlap[col],overlap[col+"_old"])
    cal=calendar()
    good,panel=universe(days,cal,others)
    print("신규 종목",panel.reason.value_counts().to_dict(),flush=True)
    write(panel.rename_axis("sym").reset_index(),"universe")
    old_regular = original(frame)
    old_daily = market(good,cal,base)
    assert old_regular.names==old_daily.names
    np.testing.assert_array_equal(old_regular.pos[[0,1,2,4],:,-115:],old_daily.pos[[0,1,2,4],:,-115:])
    fresh=market(good,cal,others.loc[panel.reason.eq("ok")])
    tables={k:[] for k in ["challenge","challenge_effects","challenge_attribution","challenge_cost","challenge_sectors",
                            "challenge_rotations","week_check",
                            "challenge_symbols","challenge_ledger","initial_green","initial_matched"]}
    for m,k in ((old_regular,"old_regular"),(old_daily,"old_daily"),(fresh,"new")):
        test(m,k,tables)
    frames = {name:pd.concat(blocks,ignore_index=True) for name,blocks in tables.items()}
    for name,data in frames.items():
        write(data,name)
    tab=frames["challenge"]
    x=tab.loc[tab.id.isin(["0","A","B"]) & tab.window.isin(["q4","nov","jul"])]
    cols="cohort window id opportunities entered accepted day_share winners_kept ret dd dr dm rate5 match5".split()
    print(x[cols].round(4).to_string(index=False))
    gate=verify_hypotheses(tab)
    write(gate,"challenge_status")
    print(gate.to_string(index=False))


def verify_hypotheses(tab):
    x=tab.loc[tab.cohort.eq("new")].set_index(["window","id"])
    rows=[]
    for k in ("A","B"):
        for win in ("nov","q4"):
            r=x.loc[(win,k)]
            base=x.loc[(win,"0")]
            checks=dict(coverage=bool(r.coverage),returns=r.dr>EPS,drawdown=r.dm>EPS,
                        less_down=r.rate5<base.rate5-EPS)
            rows.append(dict(id=k,window=win,**checks,passed=all(checks.values())))
    result=pd.DataFrame(rows)
    result["both_windows"]=result.groupby("id").passed.transform("all")
    return result


if __name__=="__main__":
    main()
