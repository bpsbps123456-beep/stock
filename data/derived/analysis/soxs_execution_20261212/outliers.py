"""처음 제시된 매도·매수호가 차이가 매수호가의 1%보다 컸던 두 청산 시점의 사후 확인."""

import json
import numpy as np
import pandas as pd

from sources import RESULTS, scratch, protect, kst
from quotes import History, iso
from outputs import write

SEC = 1_000_000_000


def series(api, t, feed, kind):
    p = api.folder / f"reopen_{kind}_{t}.json"
    if not p.exists():
        data, token = [], {}
        for _ in range(50):
            page = api.fetch(kind, start=iso(t), end=iso(t + 60 * SEC), feed=feed, limit=10000, **token)
            for row in (page.get(kind) or {}).get("SOXS", []):
                at = pd.Timestamp(row["t"]).value
                if t <= at < t + 60 * SEC:
                    if kind == "trades":
                        data.append([at, row["p"], row["s"]])
                    else:
                        data.append([at, row["bp"], row["ap"], row["bs"], row["as"]])
            if not page.get("next_page_token"):
                break
            token = {"page_token": page["next_page_token"]}
        else:
            raise ValueError("추가 페이지 남음")
        p.write_text(json.dumps(data), encoding="utf-8")
    return json.loads(p.read_text(encoding="utf-8"))


def inspect(temp, dest):
    api = History(temp)
    df = pd.read_csv(api.folder / "sell.csv")
    df = df[df.ask > df.bid * 1.01]
    summary, files = [], []
    for x in df.itertuples():
        t = x.at
        q = series(api, t, x.feed, "quotes")
        tr = series(api, t, x.feed, "trades")
        for name in ("quotes", "trades"):
            files.append(api.folder / f"reopen_{name}_{t}.json")
        v = [z for z in q if 0 < z[1] <= z[2] and z[3] > 0 and z[4] > 0]
        assert v[0][:3] == [t, x.bid, x.ask]
        narrow = next((z for z in v if z[2] <= z[1] * 1.01), None)
        for seconds in (0, 1, 5, 30, 59):
            obs = [z for z in q if z[0] <= t + seconds * SEC][-1]
            ok = 0 < obs[1] <= obs[2] and obs[3] > 0 and obs[4] > 0
            summary.append(
                dict(
                    requested_kst=kst(x.requested),
                    first_kst=kst(t),
                    delay_s=(t - x.requested) / SEC,
                    invalid_before=x.skipped,
                    observed_s=seconds,
                    bid=obs[1] if ok else np.nan,
                    ask=obs[2] if ok else np.nan,
                    spread=obs[2] / obs[1] - 1 if ok else np.nan,
                    within_one_pct_s=(narrow[0] - t) / SEC if narrow else np.nan,
                    print_n_60s=len(tr),
                    trade_min_60s=min((p[1] for p in tr), default=np.nan),
                    trade_max_60s=max((p[1] for p in tr), default=np.nan),
                )
            )
    protect(temp, files, "outliers_manifest.json", "Alpaca 첫 상대 호가 차이 1% 초과 건의 직후 60초 호가·체결")
    write(dest, "wide_quotes", summary)
    return pd.DataFrame(summary)


if __name__ == "__main__":
    print(inspect(scratch(), RESULTS).to_string(index=False))
