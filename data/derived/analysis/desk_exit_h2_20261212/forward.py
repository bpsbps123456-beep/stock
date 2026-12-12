"""Read-only comparison of paper selections. No trading, portfolio edits or scheduling."""

from __future__ import annotations
from collections import defaultdict
from datetime import datetime, timezone
import json
import sys
import numpy as np
import pandas as pd

from market import HERE, MINUTES, Market, manifest
from collect import Get, config
from observations import LATER
from starts import LOCK as FINAL
from package import write_lock
from paper import read_history, signal_window, extend, RECORDS
from exits import paths
from remainder import rules
from robustness import RULES, quote_paths
from run_study import result
from engine import run

DEST = HERE / "forward"
CONTRACT = DEST / "protocol.json"
LOCK = DEST / "inputs_manifest.json"
FIRST, LAST = "2026-12-14", "2026-12-31"
RULESETS = {"daily": ["hold", "L3", "T3x1"], "fixed_december": ["hold", "L1", "L3", "L3m"]}
STUDY = {**RULES, **{r.label: r for r in rules()}}


def create():
    if LOCK.exists():
        return
    now = datetime.now(timezone.utc)
    if signal_window(now) != ("2026-12-11", FIRST):
        raise ValueError("연구 등록 시각을 지났습니다. 소급하지 않습니다.")
    first = read_history()[0]
    assert first["session"] == FIRST
    contract = dict(
        created_utc=now.isoformat(timespec="seconds"),
        first=FIRST,
        last=LAST,
        source=first["input"],
        research_only=True,
        fee=0,
        groups=RULESETS,
        primary={"daily": "T3x1", "fixed_december": "L3"},
        quote_start=list(MINUTES),
        quote_activation=list(LATER.values()),
        criteria="higher return and no worse max drawdown on both open and quote",
        missing="stop at the first gap, never backfill",
        currency="KRW",
    )
    DEST.mkdir(exist_ok=True)
    with CONTRACT.open("xb") as f:
        f.write((json.dumps(contract, indent=2) + "\n").encode())
    write_lock(
        LOCK,
        [
            FINAL,
            CONTRACT,
            RECORDS / FIRST / "observation.json",
            RECORDS / FIRST / "inputs_manifest.json",
            HERE / "exits.py",
            HERE / "forward.py",
        ],
        "Pre-open exit-only observation against the existing Dec 14 paper book.",
    )


def check_protocol():
    data = json.loads(CONTRACT.read_text(encoding="utf8"))
    digest = manifest.sha12(manifest.verify(LOCK))
    assert data["research_only"] and data["fee"] == 0
    assert data["groups"] == RULESETS and (data["first"], data["last"]) == (FIRST, LAST)
    assert signal_window(pd.Timestamp(data["created_utc"]).to_pydatetime()) == ("2026-12-11", FIRST)
    assert data["quote_start"] == list(MINUTES) and data["quote_activation"] == list(LATER.values())
    assert read_history()[0]["input"] == data["source"]
    return digest


def sessions():
    return list(config.market_calendar().sessions_in_range(FIRST, LAST).strftime("%Y-%m-%d"))


def validated():
    check_protocol()
    days = sessions()
    valid = []
    for d in days:
        folder = DEST / d
        if not folder.is_dir():
            break
        manifest.verify(folder / "inputs_manifest.json")
        obs = json.loads((folder / "tape.json").read_text(encoding="utf8"))
        mark = pd.Timestamp(obs["recorded_utc"]).to_pydatetime()
        assert obs["session"] == d and signal_window(mark)[0] == d
        valid.append(d)
    if any((DEST / a).exists() for a in days[len(valid) :]):
        raise ValueError("연속 사전 기록 중간이 누락됐습니다.")
    return valid


def quote_data(day, names):
    api = Get()
    cal = config.market_calendar()
    t0, t1 = cal.session_open(day), cal.session_close(day)
    mapping = {s.replace("-", "."): s for s in names}
    bars = api.fetch(sorted(mapping), "bars", t0, t1 - pd.Timedelta(seconds=1))
    tape = {t: {} for t in names}
    for k, sym in mapping.items():
        data = np.array(
            [
                [int((pd.Timestamp(b["t"]) - t0).total_seconds() // 60), b["o"], b["h"]]
                for b in bars.get(k, [])
            ]
        )
        if not len(data):
            raise ValueError(f"{sym} 정규장 분봉 확인이 필요합니다.")
        tape[sym]["first"] = int(data[0, 0])
        for m in (*MINUTES, *LATER.values()):
            a = data[data[:, 0] >= m]
            if not len(a):
                raise ValueError(f"{sym} 유효 시간에 분봉이 없습니다.")
            tape[sym][str(m)] = [a[0, 1], max(a[:, 2])]
    for m in MINUTES:
        left = set(mapping)
        at = t0 + pd.Timedelta(minutes=m)
        for low, high in ((0, 2), (2, 10), (10, 30), (30, 60), (60, 120), (120, 240)):
            if not left:
                break
            q = api.fetch(
                sorted(left), "quotes", at + pd.Timedelta(seconds=low), at + pd.Timedelta(seconds=high)
            )
            for k, rows in q.items():
                for z in rows:
                    age = (pd.Timestamp(z["t"]) - at).total_seconds()
                    if 0 <= age < 240 and min(z["bs"], z["as"]) > 0 and 0 < z["bp"] <= z["ap"]:
                        tape[mapping[k]]["q" + str(m)] = [z["bp"], z["ap"], age]
                        left.remove(k)
                        break
    return tape


def capture():
    valid = validated()
    now = datetime.now(timezone.utc)
    day, nxt = signal_window(now)
    if day in valid or day < FIRST or len(valid) == len(sessions()):
        return
    if day != sessions()[len(valid)]:
        raise ValueError("첫 미기록일이 지났습니다. 뒤늦게 채우지 않습니다.")
    hist = {r["session"]: r for r in read_history()}
    if day not in hist or nxt not in hist or hist[nxt]["signal"] != day:
        raise ValueError("같은 회차의 기존 일일 관찰 기록과 다음 사전 기록이 필요합니다.")
    p = Market(daily_only=True)
    names = set(hist[day]["symbols"]) | set(p.tickers[p.baskets["20s", 12]])
    if valid:
        names.update(hist[valid[-1]]["symbols"])
    tape = quote_data(day, sorted(names))
    at = datetime.now(timezone.utc)
    if signal_window(at) != (day, nxt):
        raise ValueError("확정한 뒤에만 기록합니다. 개장 이후 소급하지 않습니다.")
    files = [
        LOCK,
        RECORDS / day / "observation.json",
        RECORDS / nxt / "bars.csv",
        RECORDS / nxt / "inputs_manifest.json",
        RECORDS / nxt / "observation.json",
    ]
    if valid:
        files.append(DEST / valid[-1] / "inputs_manifest.json")
    assert all(f.exists() for f in files)
    obs = dict(recorded_utc=at.isoformat(timespec="seconds"), session=day, next_session=nxt, market=tape)
    folder = DEST / day
    folder.mkdir(exist_ok=False)
    payload = folder / "tape.json"
    payload.write_bytes((json.dumps(obs, indent=1, allow_nan=False) + "\n").encode())
    write_lock(
        folder / "inputs_manifest.json",
        files + [payload],
        "Manual record of a previously timestamped selection only.",
    )


def score(p, days, hist, tapes):
    p.off = np.r_[p.off, np.zeros(p.t - len(p.off), dtype=bool)]
    p.scale = p.cl / p.raw
    p.intra = {
        m: {k: np.full(p.cl.shape, np.nan) for k in ("px", "high")} for m in (*MINUTES, *LATER.values())
    }
    p.first_trade = np.full(p.cl.shape, np.nan)
    p.quotes = {m: defaultdict(dict) for m in MINUTES}
    plans = {
        "daily": {},
        "fixed_december": {p.days.get_loc(days[0]): {j: 1 / 7 for j in p.baskets["20s", 12]}},
    }
    held = set()
    for day in days:
        i = p.days.get_loc(day)
        wanted = set(hist[day]["symbols"])
        if wanted != held:
            plans["daily"][i] = {p.id[k]: 1 / 7 for k in sorted(wanted)}
        held = wanted
        for sym, rec in tapes[day].items():
            j = p.id[sym]
            p.first_trade[i, j] = rec["first"]
            for m in p.intra:
                p.intra[m]["px"][i, j], p.intra[m]["high"][i, j] = rec[str(m)]
            for m in MINUTES:
                if "q" + str(m) in rec:
                    b, a, age = rec["q" + str(m)]
                    assert 0 <= age < 240 and 0 < b <= a
                    p.quotes[m][i][j] = b * p.scale[i, j], a * p.scale[i, j]
    scores = []
    lo = p.days.get_loc(days[0])
    for name, plan in plans.items():
        for key in RULESETS[name]:
            r = STUDY[key]
            for method, xs in (
                ("open", paths(p, plan, r, detail=True)),
                ("quote", quote_paths(p, plan, r, True)),
            ):
                assert all(x.missing.sum() == 0 for x in xs)
                if key == "hold" and method == "open":
                    assert np.max(np.abs(xs[0].krw - run(p, plan).krw)) < 1e-10
                g = result(xs, lo, p.t)
                scores.append(
                    dict(
                        model=name,
                        rule=key,
                        method=method,
                        krw=g["ret"],
                        dd=g["dd"],
                        usd=g["usd"],
                        low=g["low"],
                        events=np.mean([len(x.fills) for x in xs]),
                        missed=max(len(x.events) for x in xs),
                    )
                )
    return pd.DataFrame(scores)


def main():
    if "--register" in sys.argv:
        create()
    if "--capture" in sys.argv:
        capture()
    days = validated()
    print(
        check_protocol(),
        "사전 기록",
        FIRST,
        "부터",
        LAST,
        "까지",
        len(days),
        "/",
        len(sessions()),
        "거래일 평가",
    )
    if not days:
        print("평가 전 · 수익률 없음 · 실전 주문과 무관")
        return
    hist = {r["session"]: r for r in read_history()}
    p = Market(daily_only=True)
    tapes = {}
    for day in days:
        doc = json.loads((DEST / day / "tape.json").read_text(encoding="utf8"))
        nxt = doc["next_session"]
        assert hist[nxt]["signal"] == day
        extend(p, pd.read_csv(RECORDS / nxt / "bars.csv"))
        assert p.days[-1] == day
        tapes[day] = doc["market"]
    results = score(p, days, hist, tapes)
    print(results.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
