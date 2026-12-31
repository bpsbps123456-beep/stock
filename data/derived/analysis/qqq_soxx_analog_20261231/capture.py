"""Two stages. First freeze through US Dec 29. Settlement requires a saved backcast."""
from pathlib import Path
import sys
import argparse

import pandas as pd
import numpy as np

D = Path(__file__).resolve().parent
ROOT = D.parents[3]
sys.path.insert(0,str(ROOT))
from desk import semi_accel as sa
from gbrc import manifest

FUNDS=("QQQ","SOXX")
CAL=sa.config.market_calendar()
BEFORE=D/"through_1229.csv"
RESULT=D/"settlement_1230.csv"
PRE=D/"before_manifest.json"
ALL=D/"inputs_manifest.json"
BACK=D/"backcast_1230.csv"
LIVE=D/"forecast_1231.csv"


def freeze(path,files,provider):
    if path.exists():
        return manifest.verify(path)
    m=manifest.write(path,files,provider=provider)
    # Keep new manifest files portable across Windows and Unix.
    path.write_bytes(path.read_bytes().replace(b"\r\n",b"\n"))
    return manifest.verify(path)


def prices(start, end):
    import yfinance as yf
    lo=pd.Timestamp(start,tz=sa.NY)
    hi=pd.Timestamp(end,tz=sa.NY)+pd.Timedelta(days=1)
    days=CAL.sessions_in_range(start,end).strftime("%Y-%m-%d").tolist()
    cutoff=min(hi-pd.Timedelta(minutes=1),pd.Timestamp.now(tz=sa.NY)-sa.DATA_DELAY)
    assert cutoff>=CAL.session_close(days[-1])+pd.Timedelta(hours=4)
    sip=sa._fetch_window(list(FUNDS),lo,cutoff,sa._headers(),"1Day","split")
    out=pd.DataFrame(index=days)
    for symbol in FUNDS:
        raw=sip[symbol]
        assert all(x["v"]>0 for x in raw)
        y=yf.Ticker(symbol).history(start=start,end=hi.strftime("%Y-%m-%d"),auto_adjust=False,
                                     actions=True,repair=False,interval="1d")
        y.index=y.index.strftime("%Y-%m-%d")
        assert y.index.tolist()==days, (symbol,sorted(set(y.index)^set(days)))
        px=pd.Series([x["c"] for x in raw], index=[pd.Timestamp(x["t"]).tz_convert(sa.NY).date().isoformat() for x in raw])
        if start=="2015-12-31":
            assert list(px.index)==days[1:]
            px.loc[start]=float(y.loc[start,"Close"])
        assert px.index.is_unique and set(px.index)==set(days)
        out[symbol]=px
        out[symbol+"_check"]=y.Close
        out[symbol+"_split"]=y["Stock Splits"]
    assert np.isfinite(out.to_numpy()).all() and (out[list(FUNDS)]>0).all().all()
    out.index.name="date"
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("stage", choices=("history","settle"))
    action=ap.parse_args().stage
    if action=="history":
        if not BEFORE.exists():
            prices("2015-12-31","2026-12-29").to_csv(BEFORE,mode="x",lineterminator="\n")
        m=freeze(PRE,[BEFORE,D/"BRIEF.md"],"Alpaca SIP daily split, Yahoo Close check + 2015-12-31 base")
    else:
        manifest.verify(PRE)
        locked=manifest.verify(D/"backcast_manifest.json")
        assert BACK.is_file() and len(pd.read_csv(BACK))==20
        if not RESULT.exists():
            prices("2026-12-30","2026-12-30").to_csv(RESULT,mode="x",lineterminator="\n")
        m=freeze(ALL,[D/"BRIEF.md", BEFORE, RESULT, BACK, D/"backcast_manifest.json"],
                 "Prior snapshot + separately retrieved US 2026-12-30 Alpaca SIP split and Yahoo Close")
        assert locked["created_at"]<=m["created_at"]
    print(manifest.sha12(m),[(e["path"].split("/")[-1],e["rows"]) for e in m["files"]])


if __name__=="__main__":
    main()
