"""Read-only US SIP input builder for BRIEF.md. Raw quote ticks live in the local temp directory."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
import sys
import json
from pathlib import Path
from tempfile import gettempdir
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "desk_vol_daily_20261214"
ROOT = HERE.parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(PREV))
import study30 as s  # noqa: E402

LOCK = HERE / "inputs_manifest.json"
TEMP = Path(gettempdir()) / "gbrc_desk_open10_20261214_ticks"
NS = 1_000_000_000
END = NS * 600
SESSION = s.src.h.config.market_calendar


def prepare():
    assert s.seal() == "abfdbf488087"
    e = s.Environment()
    p = e.p
    active, prior = defaultdict(set), defaultdict(set)
    for scenario in ("defense", *range(p.nov, p.t)):
        last = set()
        for i, targets in sorted(e.plan("pair5", scenario).items()):
            held = set(targets)
            if i >= p.july and p.off[i]:
                active[i].update(held)
                prior[i].update(last - set(p.terminal.get(i, {})))
            last = held
    tape = s.src.read("sessions").set_index(["day", "symbol"])
    rows = []
    for i in sorted(active):
        day = p.days[i]
        for j in sorted(active[i] | prior[i]):
            tk = str(p.tickers[j])
            sym = str(p.symbol_at(j, i)).replace("-", ".")
            can_buy = j in active[i]
            scale = p.scale[i, j]
            assert np.isfinite(scale) and scale > 0
            raw = p.op[i, j] / scale
            assert np.isfinite(raw) and raw > 0, (day, tk)
            first, opening = -1, 0.0
            prev = risk = 0.0
            if can_buy:
                bar = tape.loc[day, tk]
                first, opening = int(bar["first"]), float(bar.bar_open)
                prev, risk = p.cl[i - 1, j] / scale, e.select.x.risk[i - 1, j]
                assert first in (0, 1) and min(risk, prev, opening) > 0
            rows.append(
                dict(
                    day=day,
                    i=i,
                    j=j,
                    ticker=tk,
                    sym=sym,
                    buy=int(can_buy),
                    first=first,
                    opening=opening,
                    auction=raw,
                    scale=scale,
                    prior=prev,
                    risk=risk,
                )
            )
    a = pd.DataFrame(rows).sort_values(["day", "sym"])
    assert not a.duplicated(["day", "sym"]).any()
    print("Sessions, quotes, candidate days", len(active), len(rows), int(a.buy.sum()), flush=True)
    return a


def nano(t, start):
    return int(pd.Timestamp(t).value - start.value)


def qualifies(trade, regular):
    """First eligible minute OHLC print. Additionally exclude T for regular hours."""
    good = set(" @ADEFKLOXY56")
    if trade.get("z") == "C":
        good.add("B")
    if not regular:
        good.add("T")
    return trade["s"] > 0 and trade["p"] > 0 and set(trade.get("c") or []) <= good


def trades(api, frame, start):
    """Read forward, no reference to the already published bar when selecting prices."""
    names = set(frame[frame.buy == 1].sym)
    out = {}
    for a, b in ((0, 2), (2, 12), (12, 60), (60, 120), (120, 240)):
        if not names:
            break
        inp = api.fetch(
            sorted(names), "trades", start + pd.Timedelta(seconds=a), start + pd.Timedelta(seconds=b)
        )
        for name in sorted(names):
            for t in inp.get(name, []):
                ns = nano(t["t"], start)
                if ns < 0 or not qualifies(t, False):
                    continue
                price = float(t["p"])
                cond = "/".join(t.get("c") or [])
                info = out.setdefault(name, [ns, cond, price])
                if qualifies(t, True):
                    info.extend([ns, cond, price])
                    names.remove(name)
                    break
    assert not names, names
    return out


def opening(api, day, frame):
    dst = TEMP / (day + ".json")
    if not dst.is_file():
        data = trades(api, frame, SESSION().session_open(day))
        dst.write_text(json.dumps(data, sort_keys=True), encoding="utf8")
    return json.loads(dst.read_bytes())


def quote_batch(api, names, start, end):
    """Use the existing throttled client, splitting hot symbols before its page limit."""
    try:
        return api.fetch(names, "quotes", start, end)
    except RuntimeError as exc:
        if "Incomplete pagination" not in str(exc):
            raise
        if len(names) > 1:
            m = len(names) // 2
            return quote_batch(api, names[:m], start, end) | quote_batch(api, names[m:], start, end)
        assert (end - start).total_seconds() > 1, names
        m = start + (end - start) / 2
        left = quote_batch(api, names, start, m - pd.Timedelta(nanoseconds=1))
        right = quote_batch(api, names, m, end)
        n = names[0]
        return {n: left.get(n, []) + right.get(n, [])}


def shrink(qq, start):
    if not qq:
        return np.empty((0, 3), dtype=np.int64)
    t = pd.to_datetime([q["t"] for q in qq], format="ISO8601", utc=True).as_unit("ns").asi8 - start.value
    valid = np.array([0 < q["bp"] <= q["ap"] and min(q["bs"], q["as"]) > 0 for q in qq])
    levels = np.rint(np.array([[q["bp"], q["ap"]] for q in qq]) * 1e4).astype(np.int64)
    assert np.all(np.diff(t) >= 0) and t.min() >= 0
    levels[~valid] = 0
    return np.column_stack([t, levels])


def collect(api, item):
    day, sub = item
    dest = TEMP / (day + ".npz")
    names = sub.sym.tolist()
    opening(api, day, sub)
    if dest.exists():
        with np.load(dest) as data:
            assert all(key in data.files for key in names + ["_bars"])
            return sum(len(data[k]) for k in names)
    start = SESSION().session_open(day)
    assert start.tz_convert("America/New_York").strftime("%H:%M:%S") == "09:30:00"
    assert 8 <= (start + pd.Timedelta(minutes=15)).tz_convert("Asia/Seoul").hour < 24
    buyers = sub[sub.buy == 1].sym.tolist()
    output = {}
    bars = api.fetch(buyers, "bars", start, start + pd.Timedelta(seconds=659))
    assert set(bars) == set(buyers)
    output["_bars"] = json.dumps(
        {
            k: [[nano(v["t"], start) // (NS * 60), v["o"], v["h"], v["l"], v["c"]] for v in z]
            for k, z in bars.items()
        }
    )
    for row in sub.itertuples():
        if row.buy:
            b = bars[row.sym][0]
            assert abs(b["o"] - row.opening) < 1e-6 and nano(b["t"], start) == row.first * 60 * NS
    jobs = [(buyers, 660), (sorted(set(names) - set(buyers)), 240)]
    for group, seconds in jobs:
        for k in range(0, len(group), 4):
            sym = group[k : k + 4]
            result = quote_batch(api, sym, start, start + pd.Timedelta(seconds=seconds))
            for name in sym:
                output[name] = shrink(result.get(name), start)
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **output)
    tmp.replace(dest)
    return sum(len(output[k]) for k in names)


def capture():
    if LOCK.exists():
        print("Already sealed", s.src.manifest.sha12(s.src.manifest.verify(LOCK)))
        return
    TEMP.mkdir(parents=True, exist_ok=True)
    tasks = TEMP / "watch.csv"
    if not tasks.exists():
        frame = prepare()
        frame.to_csv(tasks, index=False, lineterminator="\n")
    frame = pd.read_csv(tasks, float_precision="round_trip")
    api = s.src.Get()
    start = time.monotonic()
    n = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        todo = {pool.submit(collect, api, item): item[0] for item in frame.groupby("day", sort=False)}
        for k, future in enumerate(as_completed(todo), 1):
            try:
                n += future.result()
            except Exception:
                print("failed", todo[future], flush=True)
                for f in todo:
                    f.cancel()
                raise
            if k < 4 or k % 5 == 0 or k == len(todo):
                print(
                    k,
                    "/",
                    len(todo),
                    "sessions",
                    n,
                    "quotes",
                    api.count,
                    "http calls",
                    round(time.monotonic() - start, 1),
                    "sec",
                    flush=True,
                )


if __name__ == "__main__":
    capture()
