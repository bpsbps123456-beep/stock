"""Manual forward ledger for the selection study. No orders, scheduling or backfills."""

from __future__ import annotations
from copy import copy
from datetime import datetime, timezone
import json
import sys

import numpy as np
import pandas as pd

from selection import HERE, PREV, Features, cap_budget, manifest, seal, setup, volumes
from blend import FOLLOW, Blended, Blend, lock
from engine import run, stats
from scores import Liquid
import paper

DEST = HERE / "forward"
CANDIDATES = {
    "rv7": volumes(7),
    "rv14": volumes(14),
    "pair6": Blend(method="pair", n=6, style="risk"),
    "pair5": Blend(method="pair", n=5, style="risk"),
}


def market(p):
    """The extended daily data only cover large caps. Retain the same large rankings."""
    if p.t == len(p.market):
        return p
    q = copy(p)
    for column in ("cl", "op", "raw", "dollars", "vol"):
        arr = getattr(p, column).copy()
        arr[:, np.flatnonzero(~p.large)] = np.nan
        setattr(q, column, arr)
    q.maturity = q.op.copy()
    for i, terminal in q.terminal.items():
        for j, price in terminal.items():
            q.maturity[i:, j] = price
    q.scores = Liquid(q).volume_scores()
    assert np.isfinite(q.cl[-1, q.id["SPY"]])
    return q


def fetch(p, signal, now):
    # The existing collector includes additional symbols via the two fixed reference sets.
    # Expand only its download list, leaving the actual controls in p untouched.
    source = copy(p)
    source.baskets = p.baskets.copy()
    source.baskets["20s", 12] = [*p.baskets["20s", 12], p.id["SPY"]]
    rows = paper.collect(source, signal, now)
    assert "SPY" in set(rows.symbol)
    return rows


def inputs(p):
    x = Features(market(p))
    b = Blended(x)
    return x, b


def screen(p, x, b, i):
    z = pd.DataFrame(index=p.roster.index)
    z["risk"] = x.risk[i]
    for tag, ids in (
        ("day", x.ordered["large", "rv"][i]),
        ("pair", b.orders["pair", i]),
        ("three", x.ordered["large", "pulse"][i]),
    ):
        ranks = np.full(p.n, np.nan)
        ranks[ids] = np.arange(1, len(ids) + 1)
        z[tag] = ranks
    z.index.name = "symbol"
    return z.loc[p.large]


def choose(p, x, b, i, previous=None):
    result = {}
    for k, spec in CANDIDATES.items():
        held = [p.id[v] for v in previous["symbols"][k]] if previous else ()
        names = (b if isinstance(spec, Blend) else x).fill(i, spec, held)
        assert len(set(names)) == spec.n
        result[k] = sorted(p.tickers[list(names)].tolist())
    return result


def settled(p, x, records):
    blocks = []
    for record in records:
        if record["session"] > p.days[-1]:
            continue
        if not blocks or blocks[-1][-1]["session"] != record["signal"]:
            blocks.append([])
        blocks[-1].append(record)
    if not blocks:
        return None

    def score(group):
        lo = p.days.get_loc(group[0]["session"])
        hi = p.days.get_loc(group[-1]["session"]) + 1
        assert hi - lo == len(group)
        plans = {k: {} for k in CANDIDATES}
        for k, spec in CANDIDATES.items():
            old = None
            for day in group:
                ids = tuple(p.id[t] for t in day["symbols"][k])
                if ids != old:
                    i = p.days.get_loc(day["session"])
                    pos = {j: 1 / len(ids) for j in ids}
                    if isinstance(spec, Blend):
                        pos = cap_budget(ids, 1 / x.risk[i - 1, list(ids)], 0.25)
                    plans[k][i] = pos
                    old = ids
        for m in (11, 12):
            plans["fixed" + str(m)] = {lo: {j: 1 / 7 for j in p.baskets["20s", m]}}
        plans["USMV"] = {lo: {p.id["USMV"]: 1.0}}
        plans["cash"] = {lo: {}}
        results = {}
        for k, plan in plans.items():
            path = run(p, plan)
            y, dd = stats(path.krw[lo:hi])
            results[k] = dict(
                krw=y,
                dd=dd,
                turn=float(path.turn[lo:hi].sum()),
                usd=stats(path.usd[lo:hi])[0],
                fee10=stats(path.net(0.001)[lo:hi])[0],
                fee25=stats(path.net(0.0025)[lo:hi])[0],
            )
        return dict(begin=p.days[lo], end=p.days[hi - 1], count=hi - lo, results=results)

    first = score(blocks[0][:20])
    checkpoint = None
    if first["count"] == 20:
        r = first["results"]
        a, b = r["pair6"], r["rv7"]
        checkpoint = (
            a["krw"] > max(b["krw"], r["fixed12"]["krw"])
            and a["dd"] >= b["dd"]
            and a["turn"] < b["turn"]
        )
    return dict(blocks=len(blocks), first=first, pass_first20=checkpoint, last=score(blocks[-1]))


def capture_time(data):
    now = datetime.fromisoformat(data["created_utc"])
    assert now.tzinfo is not None and paper.signal_window(now) == (data["signal"], data["session"])
    assert data["research_only"] is True


def validate(root=DEST):
    lock()
    p = setup()
    history = []
    for folder in sorted(root.glob("????-??-??")):
        if not folder.is_dir():
            continue
        m = folder / "inputs_manifest.json"
        verified = manifest.sha12(manifest.verify(m))
        row = json.loads((folder / "observation.json").read_bytes())
        assert row["session"] == folder.name and row["input"] == verified
        capture_time(row)
        if history:
            assert row["session"] > history[-1]["session"]
        if (folder / "bars.csv").exists():
            paper.extend(p, pd.read_csv(folder / "bars.csv", float_precision="round_trip"))
        assert p.days[-1] == row["signal"]
        history.append(row)
    if history:
        x, b = inputs(p)
        prev = None
        for row in history:
            if prev and prev["session"] != row["signal"]:
                prev = None
            i = p.days.get_loc(row["signal"])
            assert row["continued"] == bool(prev)
            assert row["symbols"] == choose(p, x, b, i, prev)
            saved = pd.read_csv(root / row["session"] / "features.csv", index_col=0)
            pd.testing.assert_frame_equal(
                saved, screen(p, x, b, i), check_dtype=False, rtol=1e-8, atol=1e-10
            )
            prev = row
        scored = settled(p, x, history)
        assert scored == history[-1]["through_signal"]
    return p, history


def record(root=DEST):
    now = datetime.now(timezone.utc)
    signal, session = paper.signal_window(now)
    p, history = validate(root)
    if history and history[-1]["session"] == session:
        return history[-1]
    rows = None
    if p.days[-1] != signal:
        rows = fetch(p, signal, now)
        paper.extend(p, rows)
    x, b = inputs(p)
    assert signal == p.days[-1]
    prev = history[-1] if history and history[-1]["session"] == signal else None
    data = dict(
        session=session,
        signal=signal,
        continued=bool(prev),
        research_only=True,
        symbols=choose(p, x, b, p.t - 1, prev),
        through_signal=settled(p, x, history),
    )
    if session == "2026-12-14":
        ref = json.loads((PREV / "paper" / session / "observation.json").read_bytes())
        assert ref["symbols"] == data["symbols"]["rv7"]
    data["created_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    capture_time(data)
    dest = root / session
    dest.mkdir(parents=True, exist_ok=False)
    screen(p, x, b, p.t - 1).to_csv(
        dest / "features.csv", float_format="%.15g", lineterminator="\n"
    )
    names = [
        FOLLOW,
        HERE / "FORWARD.md",
        HERE / "blend.py",
        HERE / "forward.py",
        PREV / "paper.py",
        dest / "features.csv",
    ]
    if rows is not None:
        rows.to_csv(dest / "bars.csv", index=False, lineterminator="\n")
        names.append(dest / "bars.csv")
    if history:
        prior = root / history[-1]["session"]
        names.extend([prior / "observation.json", prior / "inputs_manifest.json"])
    data["input"] = seal(
        dest / "inputs_manifest.json",
        names,
        "Prospective research, no orders. Prior completed US session.",
    )
    (dest / "observation.json").write_bytes(
        (json.dumps(data, indent=1, allow_nan=False) + "\n").encode()
    )
    return data


def main():
    if "--record" in sys.argv:
        record()
    _, records = validate()
    if records:
        latest = records[-1]
        print(
            "연구 관찰", latest["session"], "직전 종가", latest["signal"], "입력", latest["input"]
        )
        print("모의 계좌", len(latest["symbols"]), "결과", latest["through_signal"] or "미확정")
    else:
        print("잠근 관찰 없음")


if __name__ == "__main__":
    main()
