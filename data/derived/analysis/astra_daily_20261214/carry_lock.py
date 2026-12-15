"""A single frozen judgment about the still-open reference trade, prior to the next print."""

from __future__ import annotations

import json
import sys

import pandas as pd
import requests
from market import HERE, MIN, kst, read, seal, write_json
from blind import LOCAL, DIGEST, MODEL
from warning import facts, SCHEMA
from holdout import get_tape, LAST, CUT, FULL
from rules import Engine, BASE
from gbrc import manifest

START = LAST + 60 * MIN
TIMES = [START + n * MIN for n in (60, 180, 360, 540, 750, 1140)]
LABELS = ["12", "14", "17", "20", "2330", "06"]
FROZEN = HERE / "carry_manifest.json"
PREDICTION = HERE / "carry_prediction.json"
SOURCES = [
    FULL,
    HERE / "CARRY.md",
    HERE / "extra_ledger.csv",
    HERE / "extra_pairs.csv",
    HERE / "extra_day.csv",
    PREDICTION,
    HERE / "carry_lock.py",
]

QUESTION = """Review one simulated position, after the last available bar. Only past observations are included. A prior drawdown did not hit the original protective stop. The long position remains open. No date or ticker is given. Decide once whether the expected outcome for this one position favors EXIT at the next available open, KEEP the existing 1.5 ATR stop or WIDEN to 3 ATR. The existing target is 4.5 ATR above cost. A later opposite signal closes all held branches, subject to access hours. The prior adverse move is known; do not pretend to act earlier. No new entries.
L and S: closed 15-minute directional scores. H: previous completed 4-hour trend sign. R: RSI. D: ADX. Mins: holding minutes. Pnl and worst: current profit and worst move in units of original ATR. Hour and Qtr: percentage moves over the last hour and 15 minutes. Tail: lower wick percentage of last five minutes. GapLow: previous support distance in units of ATR. Lift: amount above last five-minute low in ATR. Last5: last five minute changes in hundredths of ATR, most recent last. Give exactly one action."""


def state(m):
    assert m.ends[-1] == LAST
    e = Engine(m, peers=False, end=LAST)
    book = e.simulate(BASE, lo=CUT)
    assert len(book) == 1 and book[0].why == "open"
    x = book[0]
    v = next(row for row in e.candidates(BASE) if row.t == x.plan)
    note = read("extra_pairs.csv").iloc[0]
    assert note.entry == x.entry and note.paid == x.paid and note.tight_why == "stop"
    return x, v, facts(m, e.z, v.i, LAST, v.risk)


def one_model_call(packet):
    # Only the numeric facts and question go to the pre-existing local model.
    with requests.Session() as session:
        session.trust_env = False
        listing = session.get(LOCAL + "tags", timeout=20).json()
        assert any(p["digest"] == DIGEST for p in listing["models"])
        body = dict(
            model=MODEL,
            prompt=QUESTION + "\n" + json.dumps(packet, separators=(",", ":")),
            stream=False,
            format=SCHEMA,
            options=dict(temperature=0, num_ctx=2048, num_predict=60),
            keep_alive="3m",
        )
        r = session.post(LOCAL + "generate", json=body, timeout=160)
        r.raise_for_status()
        out = r.json()
    assert out["done"] and out["model"] == MODEL and out["prompt_eval_count"] < 2000
    choice = json.loads(out["response"])["action"]
    assert choice in ("EXIT", "KEEP", "WIDEN")
    return dict(
        action=choice, model=MODEL, digest=DIGEST, created=out["created_at"], question=QUESTION
    )


def register_carry():
    manifest.verify(FULL)
    if not FROZEN.is_file():
        assert LAST < pd.Timestamp.now(tz="UTC").value < START
        assert not list(HERE.glob("carry_prices_*.csv"))
        if not PREDICTION.is_file():
            x, v, packet = state(get_tape(True))
            local = one_model_call(packet)
            write_json(
                dict(
                    cut=int(LAST),
                    first=int(START),
                    end=int(TIMES[-1]),
                    entry=int(x.entry),
                    paid=x.paid,
                    atr=v.risk,
                    packet=packet,
                    chat=dict(action="KEEP", original_vs_exit="higher", cost_before_stop=True),
                    gemma=local,
                ),
                PREDICTION.name,
            )
        seal(
            FROZEN,
            SOURCES,
            "One post-session simulated position, final 12/14 20:00 ET minute only. No later prices known.",
        )
    doc = manifest.verify(FROZEN)
    assert pd.Timestamp(doc["created_at"]).value < START
    p = json.loads(PREDICTION.read_bytes())
    assert p["first"] == START and p["end"] == TIMES[-1]
    assert pd.Timestamp(p["gemma"]["created"]).value < START
    return p


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("No new parameters")
    register_carry()
    print("Sealed at", manifest.verify(FROZEN)["created_at"], "before", kst(START), "KST")
