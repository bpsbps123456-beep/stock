"""엔진 자체 검증: 트레이딩뷰가 준 정규장 60분봉(get_ohlcv)을 로컬 엔진에 그대로 넣어 트레이딩뷰 서버 계산(tv_runs.json)과 맞춘다.

데이터 차이(트레이딩뷰 분봉 ≠ Alpaca SIP)를 빼고 계산 규칙만 비교한다. 트레이딩뷰 배치 스크립트와 같게
5월 1일 전 봉에서는 돌파를 찾지 않고(calcFrom), 12월 7일 16:00 ET부터 얼린다(calcTo).
입력: cache/tv_bars/<TICKER>_rth_1h.json ({t,o,h,l,c} 열, t는 UTC 초)
사용: py code/check_engine_tvbars.py AMD CIEN AVGO
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402

STUDY = HERE.parent
START = pd.Timestamp("2026-07-01", tz=E.ET)
CALC_FROM = pd.Timestamp("2026-05-01", tz=E.ET)
CUT = pd.Timestamp("2026-12-07 16:00", tz=E.ET)


def tv_bars(sym):
    j = json.loads((STUDY / "cache" / "tv_bars" / f"{sym}_rth_1h.json").read_text(encoding="utf-8"))
    j = j.get("bars", j)
    idx = pd.DatetimeIndex(pd.to_datetime(j["t"], unit="s", utc=True)).tz_convert(E.ET)
    bars = pd.DataFrame({"open": j["o"], "high": j["h"], "low": j["l"], "close": j["c"]}, index=idx).sort_index()
    bars = bars[bars.index < CUT]
    table = E.session_table(str(bars.index[0].date()), str(bars.index[-1].date()))
    close = pd.Series(pd.DatetimeIndex(table.loc[bars.index.date, "close"]).tz_convert(E.ET), index=bars.index)
    nominal = pd.Series(bars.index + pd.Timedelta(hours=1), index=bars.index)
    close_time = nominal.where(nominal <= close, close)
    bars["close_time"] = close_time
    bars["is_last"] = (close_time == close).to_numpy()
    bars["tday"] = [d.toordinal() for d in bars.index.date]
    bars["kst_open_hour"] = bars.index.tz_convert(E.SEOUL).hour
    bars["kst_close_hour"] = pd.DatetimeIndex(bars["close_time"]).tz_convert(E.SEOUL).hour
    return bars


def main(syms):
    tv = json.loads((STUDY / "results" / "tv_runs.json").read_text(encoding="utf-8"))["rows"]
    tv = {k.split(":", 1)[1]: v for k, v in tv.items()}
    out = {}
    for sym in syms:
        bars = tv_bars(sym)
        pivot, stop, _ = E.find_signals(bars, strict=False)
        early = bars.index < CALC_FROM
        pivot[early], stop[early] = np.nan, np.nan
        trades, gaps, nsig = E.simulate(bars, pivot, stop, manual=False, tp_r=1.0, start=START, sym=sym)
        closed = [t for t in trades if t["closed"]]
        mine = dict(N=len(closed), W=int(sum(t["ret"] > 0 for t in closed)), S=float(sum(t["ret"] for t in closed)), G=nsig)
        theirs = dict(N=tv[sym]["rN"], W=tv[sym]["rW"], S=tv[sym]["rS"], G=tv[sym]["rG"])
        same = mine["N"] == theirs["N"] and mine["W"] == theirs["W"] and abs(mine["S"] - theirs["S"]) < 1e-9 and mine["G"] == theirs["G"]
        out[sym] = dict(engine_on_tv_bars=mine, tv_server=theirs, identical=same, bars=len(bars),
                        first_bar=str(bars.index[0]))
        print(sym, "identical" if same else "DIFF", mine, theirs)
    path = STUDY / "results" / "engine_check_tvbars.json"
    prev = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    prev.update(out)
    path.write_text(json.dumps(prev, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
