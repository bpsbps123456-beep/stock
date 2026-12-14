"""Blind cutoffs. No target, OHLC from the following minute, ticker, absolute price or date in model inputs."""

from pathlib import Path
from tempfile import gettempdir
import hashlib
import json
import time
import requests
import numpy as np
import pandas as pd
from market import (
    HERE,
    MIN,
    JUL,
    END,
    MONDAY,
    PARTS,
    LOCK,
    chart,
    dates,
    extend,
    prior,
    read,
    save,
    seal,
    lock_inputs,
    tradable,
    et,
    kst,
)

MODEL = "gemma3:4b"
DIGEST = "68ceab7e468a31c988b44d5a4984a0e21f58c4f7158c6ce29c1804babac38df7"
LOCAL = "http://127.0.0.1:11434/api/"
CACHE = Path(gettempdir()) / "gbrc_astra_daily_dec14" / "answers"
SNAP = HERE / "snapshot_manifest.json"
CALLS = HERE / "gemma_manifest.json"
LEVELS = [20, 30, 40, 45, 50, 55, 60, 70, 80]
SCHEMA = {
    "type": "object",
    "properties": {
        "up": {"type": "integer", "enum": LEVELS},
        "factor": {
            "type": "string",
            "enum": ["trend", "breakout", "reversal", "ceiling", "weakness", "noise"],
        },
    },
    "required": ["up", "factor"],
    "additionalProperties": False,
}
INSTRUCTIONS = """Forecast the instrument in this anonymous snapshot. No outside data. Latest completed 15-minute candle is last. Treat as a volatile ETF. All signed distances are level/current minus 1 in percent. Prior regular-session high and confirmed pivot can act as resistance only when ABOVE price. Consider higher-timeframe direction, recent momentum, candle rejections, and exhaustion near a level. Do not assume continuation simply from a high score. Scores are bullish and bearish respectively (0 to 100). Body is signed, close location and top wick are percentages of range. Positive returns mean this same instrument rose, not the index. HTF is sign of close minus EMA50 on the previous fully closed four-hour candle.
Estimate the probability in percent that the instrument price will be HIGHER at the horizon than at the delayed entry. Use up=50 if uncertain, at least 55 to take upside exposure and at most 45 to exit. Select one factor. Return only the requested fields."""
HORIZON = {
    "daily": "Forecast from 5 minutes after this midnight snapshot until 09:30 local exchange time, 565 minutes later.",
    "signal": "A potential long trigger just fired. Forecast the next 4 hours, starting 1 minute after this snapshot.",
}


def sid(kind, t):
    return hashlib.sha256(f"astro-{kind}-{int(t)}".encode()).hexdigest()[:10]


def desc(row, cs):
    def gap(val):
        return round((val / row.close - 1) * 100, 2) if np.isfinite(val) else None

    return dict(
        scores=[int(row.long), int(row.short)],
        htf=int(row.bias),
        atr_pct=round(100 * row.atr / row.close, 2),
        vol_percentile=int(row["rank"]),
        rsi=round(row.rsi),
        adx=round(row.adx),
        ema20=gap(row.fast),
        ema50=gap(row.mid),
        ema200=gap(row.slow),
        previous_close=gap(row.pdc),
        previous_high=gap(row.pdh),
        previous_low=gap(row.pdl),
        confirmed_pivot_high=gap(row.piv),
        prior20_high=gap(row.ceiling20),
        last_hour_pct=round(row.r1h * 100, 2),
        last_four_hours_pct=round(row.r4h * 100, 2),
        recent5_return_body_location_upperwick_relvolume=[
            [
                round(x.r15 * 100, 2),
                round(x.body * 100),
                round(x.loc * 100),
                round(x.wick * 100),
                round(x.rv, 2),
            ]
            for x in cs.itertuples()
        ],
    )


def row_at(m, z, kind, t):
    k = z.index.searchsorted(t, "right") - 1
    assert z.index[k] <= t
    last = m.ends[m.ends.searchsorted(t, "right") - 1]
    ready = t - last <= 5 * MIN and z.index[k] == t
    payload = desc(z.iloc[k], z.iloc[k - 4 : k + 1]) if ready else {}
    return dict(
        id=sid(kind, t),
        kind=kind,
        cutoff=t,
        et=et(t),
        kst=kst(t),
        last_bar_end=z.index[k],
        last_trade_min_end=last,
        ready=ready,
        packet=json.dumps(payload, separators=(",", ":"), allow_nan=False),
    )


def snapshots():
    lock_inputs()
    if not SNAP.exists():
        m = extend(prior.tape("SOXS"), read("before_open.csv"))
        z = chart(m)
        rows = [row_at(m, z, "daily", t) for t in [*dates(), MONDAY]]
        for t in z.index[z.buy & (z.index >= JUL) & (z.index < END)]:
            if tradable(t):
                rows.append(row_at(m, z, "signal", t))
        data = pd.DataFrame(rows).sort_values("id")
        assert data.id.is_unique
        save(data, "packets.csv")
        meta = dict(
            model=MODEL,
            digest=DIGEST,
            schema=SCHEMA,
            instructions=INSTRUCTIONS,
            horizon=HORIZON,
            temperature=0,
        )
        (HERE / "prompt.json").write_bytes((json.dumps(meta, indent=2) + "\n").encode())
    seal(
        SNAP,
        [LOCK, HERE / "packets.csv", HERE / "prompt.json"],
        "Anonymous, time-truncated daily and signal snapshots before grading",
    )
    meta = json.loads((HERE / "prompt.json").read_bytes())
    assert meta == dict(
        model=MODEL,
        digest=DIGEST,
        schema=SCHEMA,
        instructions=INSTRUCTIONS,
        horizon=HORIZON,
        temperature=0,
    )
    return pd.read_csv(HERE / "packets.csv", dtype={"id": str})


def mask():
    df = snapshots()
    print(df.groupby(["kind", "ready"]).size())
    out = []
    for i, row in enumerate(df[(df.kind == "daily") & df.ready].itertuples(), 1):
        d = json.loads(row.packet)
        candles = d["recent5_return_body_location_upperwick_relvolume"]
        out.append(
            [
                i,
                row.id,
                *d["scores"],
                d["htf"],
                d["rsi"],
                d["adx"],
                d["atr_pct"],
                d["vol_percentile"],
                d["last_four_hours_pct"],
                d["last_hour_pct"],
                d["previous_close"],
                d["ema20"],
                d["previous_high"],
                d["confirmed_pivot_high"],
                candles[-1][2],
                candles[-1][3],
                candles[-1][4],
                "/".join(str(round(x[0], 2)) for x in candles),
            ]
        )
    masked = pd.DataFrame(
        out,
        columns="n id L S htf rsi adx atr rank r4 r1 pdclose ema20 ph swing loc wick rv last5".split(),
    )
    save(masked, "masked.csv")


def ask(session, row):
    question = INSTRUCTIONS + "\n" + HORIZON[row.kind] + "\n" + row.packet
    request = dict(
        model=MODEL,
        prompt=question,
        format=SCHEMA,
        stream=False,
        options=dict(temperature=0, num_ctx=2048, num_predict=80),
        keep_alive="3m",
    )
    code = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    file = CACHE / (code + ".json")
    if not file.exists():
        r = session.post(LOCAL + "generate", json=request, timeout=180)
        r.raise_for_status()
        data = r.json()
        assert data["done"] and data["model"] == MODEL
        file.write_text(
            json.dumps(
                {
                    "response": data["response"],
                    "created_at": data["created_at"],
                    "input_tokens": data["prompt_eval_count"],
                }
            )
        )
    d = json.loads(file.read_text())
    choice = json.loads(d["response"])
    assert choice["up"] in LEVELS and choice["factor"] in SCHEMA["properties"]["factor"]["enum"]
    assert d["input_tokens"] < 2000
    return dict(
        id=row.id, **choice, created=d["created_at"], prompt_tokens=d["input_tokens"], sha256=code
    )


def gemma():
    df = snapshots()
    if not CALLS.exists():
        session = requests.Session()
        session.trust_env = False
        tags = session.get(LOCAL + "tags", timeout=10).json()["models"]
        assert any(x["model"] == MODEL and x["digest"] == DIGEST for x in tags)
        CACHE.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        for kind in ("daily", "signal"):
            chosen = []
            for i, x in enumerate(df[(df.kind == kind) & df.ready].itertuples(), 1):
                chosen.append(ask(session, x))
                if i % 25 == 0 or i == 1:
                    print(kind, i, round(time.monotonic() - start, 1), flush=True)
            save(chosen, "gemma_" + kind + ".csv")
            print(kind, len(chosen), "done", flush=True)
    seal(
        CALLS,
        [SNAP, HERE / "gemma_daily.csv", HERE / "gemma_signal.csv"],
        "Gemma 3 4B local, isolated calls with no conversation history, no outcome label.",
    )


if __name__ == "__main__":
    import sys

    if "gemma" in sys.argv:
        gemma()
    else:
        mask()
