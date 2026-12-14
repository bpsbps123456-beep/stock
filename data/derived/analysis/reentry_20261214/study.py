"""Run the locked original comparison and its forward checks."""
import json
import numpy as np
import pandas as pd

from inputs import STUDY, OUT, load, write, validate
from train import INITIAL
from rules import Market, PERIODS, TRAIN, LABELS
from trials import EPS, run, pick, summary
from diagnostics import attribution, exposures, ledger, symbol_table, sensitivity

FOCUS = ["SOXL","KORU","MU","SOXX","SPY"]
MATCH = dict(q3="q3",q4="q4",jul="h2",nov="nov",release="since_rule")


def forward(m):
    record=json.loads(INITIAL.read_text(encoding="utf8"))
    assert record["end"]==TRAIN[10][1]
    chosen, training = {}, []
    for k, (a,b) in TRAIN.items():
        window=m.window(a,b)
        _,_,table=run(window,"q3" if k==10 else f"train{k}")
        chosen[k]=pick(table)
        if k==10:
            assert record["chosen"]==chosen[k]
            prev=pd.read_csv(OUT/"selection.csv")
            pd.testing.assert_frame_equal(prev,table,check_dtype=False,check_exact=False,atol=1e-10,rtol=1e-10)
        training.append(table.assign(apply_month=k))
    return chosen, pd.concat(training,ignore_index=True)


def reconcile_baseline(per,universe):
    old=pd.read_csv(STUDY/"results/per_symbol.csv")
    base=per[per.id.eq(0)&per.window.isin(MATCH)].copy()
    base.window=base.window.map(MATCH)
    check=base.merge(old,on=["sym","window"],validate="one_to_one")
    assert len(check)==len(universe)*len(MATCH)
    for f in ("ret","dd","lowdd","days"):
        np.testing.assert_allclose(check[f],check["base_"+f],atol=1e-10,rtol=1e-10)
    print("원본 종목·기간 재현",len(check),flush=True)


def labels(table,ids):
    q4=table[table.window.eq("q4")].set_index("id")
    stats=[]
    for key,roll in (("daily",30),("opening",31)):
        k=ids[10][key]
        x,y=q4.loc[k],q4.loc[roll]
        checks=dict(coverage=bool(x.coverage),returns=x.dr>EPS,drawdown=x.dm>EPS,
                    less_down=x.rate5 < q4.loc[0].rate5-EPS,
                    rolling_returns=y.dr>=-EPS,rolling_drawdown=y.dm>=-EPS)
        stats.append(dict(family=key,id=k,**checks,passed=all(checks.values())))
    return pd.DataFrame(stats)


def main():
    m=Market.make(load())
    ids,trains=forward(m)
    print("월별 선택",ids,flush=True)
    aggregate,stocks,groups,ledgers,attrib,ctrl,sens=[],[],[],{},[],[],[]
    for name,span in PERIODS.items():
        roll=ids if name=="q4" else None
        w=m.window(*span,rolling=roll)
        pf,ep,tab=run(w,name)
        aggregate.append(tab)
        stocks.append(symbol_table(w,pf,name))
        attrib.extend(attribution(name,w,ep,pf))
        if name in MATCH:
            masks={"focus3":np.isin(m.names,FOCUS[:3]),"equities":np.char.startswith(w.groups.astype(str),"1배 개별주"),
                   "etf":w.groups=="1배 ETF","leveraged":np.isin(w.groups,["2배 롱","3배 롱"])}
            masks.update({f:np.array(m.names)==f for f in FOCUS})
            for group,subset in masks.items():
                g=summary(w,pf,ep,name,subset=subset)
                if len(g):
                    groups.append(g.assign(group=group))
            sens.extend(sensitivity(name,w,pf,m.window(*span,inherited=True)))
            ctrl.extend(exposures(name,w))
        if name in ("jul","q4"):
            ledgers[name]=ledger(w,ep,range(len(w.pos)))
    full=pd.concat(aggregate,ignore_index=True)
    per=pd.concat(stocks,ignore_index=True)
    reconcile_baseline(per,m.names)
    status=labels(full,ids)
    print(status.to_string(index=False))
    print("기회", {k:len(g[g.id==0]) for k,g in ledgers.items()})
    validate()
    for name,df in dict(overview=full,symbols=per,groups=pd.concat(groups,ignore_index=True),
               training=trains,status=status,attribution=pd.DataFrame(attrib),rotations=pd.DataFrame(ctrl),
               sensitivity=pd.DataFrame(sens),ledger_q4=ledgers["q4"],ledger_jul=ledgers["jul"]).items():
        write(df,name)
    choices=pd.DataFrame([dict(month=k,group=group,id=i,rule=LABELS[i],
             start=TRAIN[k][0],end=TRAIN[k][1]) for k,p in ids.items() for group,i in p.items()])
    write(choices,"choices")


if __name__=="__main__":
    main()
