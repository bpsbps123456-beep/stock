"""Build a single offline comparison from paired ledgers. Embed indexed series only."""
import json

import numpy as np
import pandas as pd

from inputs import HERE, OUT, load
from rules import LABELS, PERIODS, Market
from accounts import path

WINDOWS = ["jul","q4","nov","release"]
RULES = [str(i) for i in range(30)]+["A","B"]
NAMES = LABELS[:30]+["정배열 또는 거래량", "정배열·거래량 또는 이틀 확인"]
DESCRIPTIONS = [
    "종가가 EMA10과 EMA20을 모두 넘으면 다음 정규장 시가에 복귀합니다.",
    "원래 복귀할 날 하루를 쉬고, 대피 신호가 없으면 다음 정규장 시가에 복귀합니다.",
    "첫 이틀을 쉬고, 대피 신호가 없으면 다음 정규장 시가에 복귀합니다.",
    "두 선 위에서 이틀 연속 마감", "두 선 위에서 사흘 연속 마감",
    "이틀 연속 두 선 위에서 마감하고 종가도 전날보다 상승",
    "종가가 전일 고가 돌파", "종가가 직전 5일 최고가 돌파", "당일 가격 범위의 상단 30%에서 마감",
    "거래량이 직전 20거래일 평균의 1.2배 이상", "돌파 폭이 직전 14일 평균 진폭의 ¼ 이상",
    "돌파 폭이 직전 14일 평균 진폭 이내", "첫 돌파가 지난 뒤 장중 저가가 초록선까지 내려왔다가 종가에 회복",
    "EMA20이 5거래일 전보다 높음", "EMA10이 EMA20보다 높음", "5일 수익률이 QQQ보다 높음",
    "QQQ 종가가 QQQ의 EMA20 위", "SOXX 종가가 SOXX의 EMA20 위",
    "EMA20이 5일 전보다 높거나 이틀 연속 두 선 위에서 마감", "QQQ가 EMA20 위거나 이틀 연속 두 선 위에서 마감",
    "이틀 연속 두 선 위에서 마감하고 당일 가격 범위 상단 절반에서 마감", "전일 고가 돌파 또는 이틀 연속 두 선 위에서 마감",
    "돌파 폭이 직전 14일 평균 진폭 이내거나 이틀 연속 두 선 위에서 마감",
    "정규장 종가가 마감 1시간 전의 시가보다 높음", "주황선이 빨간선 이하거나 저가가 주황선보다 높음",
    "추가 가격 조건 없이 15분 대기", "첫 15분 종가가 전날 확정한 초록선 위",
    "첫 15분 저가가 전날 확정한 초록선 위", "첫 15분 종가가 시가보다 높음",
    "첫 15분 종가가 시가와 전날 확정한 초록선보다 높음",
    "EMA10이 EMA20보다 높거나 거래량이 직전 20거래일 평균의 1.2배 이상",
    "A를 충족하거나 이틀 연속 두 선 위에서 마감",
]


def combine(a,b):
    x=pd.read_csv(OUT/(a+".csv"),dtype={"id":str})
    y=pd.read_csv(OUT/(b+".csv"),dtype={"id":str})
    y=y[(y.cohort=="old_regular") & y.id.isin(["A","B"])]
    return pd.concat([x[x.id.isin(RULES)],y],ignore_index=True)


def pct(x):
    return round(float(x)*100,8) if np.isfinite(x) else None


def data():
    assert len(RULES)==len(DESCRIPTIONS)==len(NAMES)
    frame=load()
    m=Market.make(frame)
    ledger=combine("ledger_jul","challenge_ledger")
    ledger=ledger[ledger.window.fillna("jul").eq("jul")]
    symbols=combine("symbols","challenge_symbols")
    totals=combine("overview","challenge")
    dates=m.window(*PERIODS["jul"]).dates
    labels=dates.strftime("%m/%d").tolist()
    day={str(k.date()):i for i,k in enumerate(dates)}
    result=dict(dates=labels, stocks=m.names, names=NAMES, rules=RULES, details=DESCRIPTIONS,
                events={s:[] for s in m.names}, views={})
    # Include only summaries, unitless returns and the *preceding* signal date for the volume badge.
    features=frame.sort_values(["sym","date"])
    for name,z in features.groupby("sym"):
        sy=z.reset_index(drop=True)
        for j in np.flatnonzero((sy.pos.eq(1)&sy.first_prev.eq(0)&(sy.date>=dates[0])).to_numpy()):
            row=sy.iloc[j-1]
            assert row.c>row.green
            result["events"][name].append(dict(start=day[sy.date.iat[j].strftime("%Y-%m-%d")],
                signal=row.date.strftime("%m/%d"),vol=round(float(row.volume/row.vol20),4),
                trend=bool(row.a10>row.a20),big=bool(row.volume>=1.2*row.vol20),fills=[]))
    assert len(ledger)==1109*len(RULES)
    for k in RULES:
        events=ledger[ledger.id==k].sort_values(["sym","original"])
        for sym,g in events.groupby("sym"):
            seq=result["events"][sym]
            assert len(seq)==len(g)
            for event,row in zip(seq,g.itertuples()):
                assert event["start"]==day[row.original]
                if k=="0":
                    event.update(end=day[row.exit],mark=bool(row.mark))
                assert event["end"]==day[row.exit] and event["mark"]==bool(row.mark)
                if k=="A":
                    assert (row.original==row.entry)==(event["big"] or event["trend"])
                fill=day.get(row.entry,-1)
                event["fills"].append([fill,pct(row.ret),pct(row.ret5)])
    for view in WINDOWS:
        start=day[PERIODS[view][0]]
        info=dict(begin=start,accounts={},summary=[],series={})
        w=m.window(*PERIODS[view])
        series=path(w.pos[0],w.v["o"],w.v["c"],w.v["l"])[0]
        for name,curve in zip(m.names,series):
            info["series"][name]=(curve*100).round(8).tolist()
        tab=totals[totals.window==view].set_index("id").loc[RULES]
        for row in tab.itertuples():
            info["summary"].append([pct(row.ret),pct(row.dd),pct(row.dr),pct(row.dm),
                      int(row.entered),int(row.count5),int(row.negative5),pct(row.match5)])
        for sym,g in symbols[symbols.window==view].groupby("sym"):
            block=g.set_index("id").loc[RULES]
            assert len(block)==len(RULES)
            info["accounts"][sym]=[[pct(row.ret),pct(row.dd)] for row in block.itertuples()]
        assert sorted(info["accounts"])==sorted(m.names)
        result["views"][view]=info
    return result


def main():
    content=(HERE/"compare.html.in").read_text(encoding="utf8")
    payload=json.dumps(data(),ensure_ascii=False,separators=(",",":"),allow_nan=False)
    assert "</" not in payload and content.count("/* DATA */")==1
    target=HERE/"compare.html"
    target.write_text(content.replace("/* DATA */",payload),encoding="utf8",newline="\n")
    assert target.stat().st_size<10_000_000
    print("비교 페이지",target.stat().st_size,"bytes")


if __name__=="__main__":
    main()
