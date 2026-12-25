"""12/15 04:00 ET ~ 12/24 20:00 ET 1분봉(SOXS·SOXL·SOXX, SIP, 분할 반영). 12/15는 기존 고정 자료와의 대조용."""
from pathlib import Path
import sys

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "tail.csv"
sys.path.insert(0, str(HERE.parents[1] / "alpaca_sip"))
from fetch_alpaca import ET, URL, keys  # noqa: E402


def main():
    if OUT.exists():
        sys.exit("tail.csv가 이미 있다")
    head, frames = keys(), []
    for sym in ("SOXS", "SOXL", "SOXX"):
        q = dict(symbols=sym, timeframe="1Min", feed="sip", adjustment="split", limit=10000, sort="asc",
                 start=pd.Timestamp("2026-12-15 04:00", tz=ET).isoformat(),
                 end=pd.Timestamp("2026-12-24 19:59", tz=ET).isoformat())
        rows, token = [], None
        while True:
            r = requests.get(URL, params=dict(q, **({"page_token": token} if token else {})), headers=head, timeout=60)
            r.raise_for_status()
            j = r.json()
            rows += j["bars"].get(sym, [])
            token = j.get("next_page_token")
            if not token:
                break
        d = pd.DataFrame(rows)[list("tohlcvn")]
        d.t = pd.to_datetime(d.t, utc=True).dt.as_unit("ns").astype("int64")
        assert d.t.is_monotonic_increasing and d.t.is_unique
        assert (d.l.gt(0) & d.l.le(d[["o", "c"]].min(axis=1)) & d.h.ge(d[["o", "c"]].max(axis=1))).all()
        frames.append(d.assign(symbol=sym))
        et = pd.DatetimeIndex(d.t, tz="UTC").tz_convert(ET)
        print(sym, len(d), et[0], et[-1])
        print(pd.Series((et + pd.Timedelta(hours=3)).strftime("%m-%d")).value_counts().sort_index().to_dict())
    OUT.write_bytes(pd.concat(frames).to_csv(index=False, lineterminator="\n").encode())


main()
