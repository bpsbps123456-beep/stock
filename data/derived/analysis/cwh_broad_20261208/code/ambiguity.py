"""같은 60분봉 안에서 손절선과 익절선을 모두 건드린 청산(지표는 손절 우선)을 1분봉으로 다시 가린다.

입력: results/trades_main.csv 중 ambiguous=True. 각 거래의 청산 봉 1시간을 Alpaca SIP 1분봉으로 받아
처음 닿은 쪽으로 청산을 바꾼다. 같은 1분봉 안에서 둘 다 닿으면 손절 우선을 그대로 둔다.
결과: results/ambiguity.csv, 표준 출력에 본 변형별 평균 변화.
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "alpaca_sip"))
import requests  # noqa: E402
from fetch_alpaca import ET, URL, Pace, keys  # noqa: E402

OUT = HERE.parent / "results"


def minute_bars(sym, start, end, head, pace):
    params = {"symbols": sym, "timeframe": "1Min", "start": start.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
              "end": end.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "limit": 10000,
              "adjustment": "split", "feed": "sip", "sort": "asc"}
    pace.wait()
    r = requests.get(URL, headers=head, params=params, timeout=60)
    r.raise_for_status()
    rows = (r.json().get("bars") or {}).get(sym, [])
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    d.index = pd.to_datetime(d.pop("t"), utc=True).dt.tz_convert(ET)
    return d.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close"})


def main():
    t = pd.read_csv(OUT / "trades_main.csv", parse_dates=["entry_time", "exit_time"])
    amb = t[t["ambiguous"] & t["closed"]].copy()
    head, pace = keys(), Pace()
    first = []
    for _, row in amb.iterrows():
        bar_start = pd.Timestamp(row["exit_time"]).tz_convert(ET)
        m = minute_bars(row["sym"], bar_start, bar_start + pd.Timedelta(hours=1), head, pace)
        verdict = "no_data"
        for _, b in m.iterrows():
            hit_stop, hit_target = b["Low"] <= row["stop"], b["High"] >= row["target"]
            if hit_stop and hit_target:
                verdict = "both_same_minute"
                break
            if hit_stop:
                verdict = "stop_first"
                break
            if hit_target:
                verdict = "target_first"
                break
        first.append(verdict)
    amb["minute_verdict"] = first
    amb["ret_resolved"] = amb.apply(lambda r: r["target"] / r["entry"] - 1 if r["minute_verdict"] == "target_first" else r["ret"], axis=1)
    amb.to_csv(OUT / "ambiguity.csv", index=False)
    t = t.merge(amb[["variant", "sym", "entry_time", "ret_resolved", "minute_verdict"]], how="left",
                on=["variant", "sym", "entry_time"])
    t["ret_resolved"] = t["ret_resolved"].fillna(t["ret"])
    closed = t[t["closed"]]
    print(amb["minute_verdict"].value_counts().to_dict())
    for v, d in closed.groupby("variant"):
        print(v, "n", len(d), "ambiguous", int(d["ambiguous"].sum()), "mean stop-first", round(d["ret"].mean(), 5),
              "mean 1-min resolved", round(d["ret_resolved"].mean(), 5))


if __name__ == "__main__":
    main()
