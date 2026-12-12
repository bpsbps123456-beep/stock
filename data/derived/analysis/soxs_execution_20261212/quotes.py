"""SOXS 분봉 시가와 첫 유효 매도호가 대조. 원시 호가는 임시 폴더에만 둔다."""

from concurrent.futures import ThreadPoolExecutor
from threading import Lock, local
import json
import time

import numpy as np
import pandas as pd
import requests

from sources import MIN, JUL, END, Tape, arrivals, inputs, protect, scratch, src
from fetch_alpaca import Pace


def iso(t):
    return pd.Timestamp(int(t), tz="UTC").isoformat()


def scale_at(path, times):
    """분할 경계를 넘은 거래도 확인하려는 시점의 원가격 단위를 적용한다."""
    data = pd.read_csv(path, index_col=0)
    dates = pd.to_datetime(data.index, utc=True).as_unit("ns").asi8
    ids = dates.searchsorted(times, "right") - 1
    assert (ids >= 0).all() and (np.diff(dates) > 0).all()
    return data.mult.to_numpy()[ids]


class History:
    def __init__(self, folder):
        self.key = src.keys()
        self.folder = folder / "quotes"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.pace = Pace(2.5)
        self.local = local()
        self.lock = Lock()
        self.n = 0

    def fetch(self, endpoint, **kw):
        if not hasattr(self.local, "client"):
            self.local.client = requests.Session()
        for k in range(6):
            with self.lock:
                self.n += 1
                if self.n > 2000:
                    raise RuntimeError("회당 2천 요청 초과")
            self.pace.wait()
            try:
                r = self.local.client.get(
                    src.URL.rsplit("/", 1)[0] + "/" + endpoint,
                    headers=self.key,
                    params=dict(symbols="SOXS", sort="asc", **kw),
                    timeout=40,
                )
                if r.status_code != 429 and r.status_code < 500:
                    r.raise_for_status()
                    return r.json()
            except (requests.Timeout, requests.ConnectionError):
                pass
            time.sleep(2**k)
        raise RuntimeError(f"자료 수집 실패 {endpoint} {kw['start']}")

    def factors(self):
        path = self.folder / "factors.csv"
        if not path.exists():
            px = {}
            for adj in ("raw", "split"):
                page = self.fetch(
                    "bars",
                    timeframe="1Day",
                    start=iso(JUL - 2 * 24 * 60 * MIN),
                    end=iso(END),
                    limit=1000,
                    feed="sip",
                    adjustment=adj,
                )
                assert not page.get("next_page_token")
                px[adj] = {b["t"]: b["c"] for b in page["bars"]["SOXS"]}
            assert px["raw"].keys() == px["split"].keys()
            a = pd.DataFrame(px).sort_index()
            a["mult"] = (a.split / a.raw).round(5)
            a.to_csv(path, lineterminator="\n")
        return path, pd.read_csv(path, index_col=0).mult.unique()

    def first(self, job):
        t, feed = job
        path = self.folder / f"{t}_{feed}.json"
        if not path.exists():
            q = None
            token = {}
            for _ in range(5):
                page = self.fetch("quotes", start=iso(t), end=iso(t + MIN), limit=100, feed=feed, **token)
                for row in (page.get("quotes") or {}).get("SOXS", []):
                    at = pd.Timestamp(row["t"]).value
                    if t <= at < t + MIN and 0 < row["bp"] <= row["ap"] and row["as"] > 0 and row["bs"] > 0:
                        q = [at, row["bp"], row["ap"]]
                        break
                if q or not page.get("next_page_token"):
                    break
                token = {"page_token": page["next_page_token"]}
            else:
                raise ValueError("한 분 첫 500건 모두 무효이며 다음 페이지 존재")
            path.write_text(json.dumps(q), encoding="utf-8")
        q = json.loads(path.read_text(encoding="utf-8"))
        return [t, feed, *(q if q else [0, None, None])]


def collect(temp, d, m):
    api = History(temp)
    split, factors = api.factors()
    jobs = set()
    for delay in (0, 1, 5):
        for i in arrivals(d, m, delay).values():
            if isinstance(i, int):
                jobs.add((int(m.t[i]), m.feed[i]))
    print("호가 대조할 분", len(jobs), flush=True)
    items = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(api.first, sorted(jobs)):
            items.append(row)
            if len(items) % 100 == 0:
                print("분", len(items), "요청", api.n, flush=True)
    q = pd.DataFrame(items, columns=["t", "feed", "at", "bid", "ask"]).set_index("t")
    path = api.folder / "first.csv"
    q.to_csv(path, lineterminator="\n")
    protect(
        temp,
        [path, split],
        "quotes_manifest.json",
        "Alpaca SOXS SIP·BOATS 첫 양방향 유효 호가와 raw/split 일봉",
    )
    assert q.index.is_unique
    q = pd.read_csv(path, index_col="t", float_precision="round_trip")
    q["ref"] = m.o[m.t.searchsorted(q.index)]
    q["seconds"] = (q["at"] - q.index).where(q["at"] > 0) / 1e9
    # 분할 전후 경계에 야간 세션이 걸려 호가 기준일이 다를 수 있다.
    # 같은 분의 분할 수정 시가와 가장 가까운 일봉 배수를 찾고, 배수 오인 수준의 차이는 중단한다.
    ratio = np.abs(np.log(q.ask.to_numpy()[:, None] * factors[None, :] / q.ref.to_numpy()[:, None]))
    q["factor"] = factors[ratio.argmin(axis=1)]
    np.testing.assert_array_equal(q.factor, scale_at(split, q.index))
    q["price"] = q.ask * q.factor
    assert (q.price.dropna() / q.ref.loc[q.ask.notna()] - 1).abs().max() < 0.20
    assert q.seconds.dropna().between(0, 60, inclusive="left").all()
    q["bp"] = (q.price / q.ref - 1) * 10000
    q["spread_bp"] = (q.ask / q.bid - 1) * 10000
    print("호가 확인", int(q.price.notna().sum()), "/", len(q), flush=True)
    return q


if __name__ == "__main__":
    folder = scratch()
    ledger, reference, sched = inputs(folder)
    collect(folder, ledger, Tape("SOXS", folder, sched))
