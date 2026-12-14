"""First observable half-stop drawdown per KST date. Independent of later success or failure."""

import json
import hashlib
import sys
import requests
import numpy as np
import pandas as pd
from market import HERE, MIN, DAY, END, LOCK, save, write_json, seal, prior, tradable, lock_inputs
from rules import Engine, BASE
from blind import MODEL, DIGEST, LOCAL, CACHE, sid

EVENT = HERE / "warning_manifest.json"
ANS = HERE / "warning_gemma_manifest.json"
CHAT = HERE / "warning_chat_manifest.json"
MESSAGE = """Judge this anonymous long position at its first sign of danger. The original protective exit sits 1.5 entry ATR below cost. The still-active target is 4.5 ATR above cost. The held position has just declined at least 0.75 ATR but is still above its original stop. Only earlier information is visible. Decide if the current decline looks persistent (EXIT earlier), ordinary (KEEP initial protection), or like a temporary shakeout followed by a likely recovery (WIDEN to 3 ATR). Consider trend, pace and a possible failed support test. No knowledge of the name or future.
L and S are last fully closed 15m scores /100. H is prior closed 4h trend sign, R is RSI and D is ADX. Mins is minutes held. Pnl and worst are signed multiples of entry ATR. GapLow is the nearest distance to a previous support below price (last regular low or preceding 20-candle low) in entry ATR. Hour and Qtr are the past 60 and 15 minutes' percentage changes. Tail is the lower wick percent of the last five-minute range. Lift is distance up from the five-minute low in entry ATR. Last5 are five consecutive 1-minute moves in hundredths of an ATR, most recent last. The last five minutes may have sparse prints. The cost of widening can be substantial if a loss continues. Give a single decision."""
SCHEMA = {
    "type": "object",
    "properties": {"action": {"type": "string", "enum": ["EXIT", "KEEP", "WIDEN"]}},
    "required": ["action"],
    "additionalProperties": False,
}


def facts(m, z, i, cut, atr):
    j = m.ends.searchsorted(cut, "right")
    assert m.ends[j - 1] == cut
    k = z.index.searchsorted(cut, "right") - 1
    assert z.index[k] <= cut
    x = z.iloc[k]
    px = m.c[j - 1]
    f = m.t.searchsorted(cut - 5 * MIN)
    h = m.h[f:j].max()
    low = m.l[f:j].min()
    body = min(px, m.o[f])
    tail = (body - low) / (h - low) * 100 if h > low else 0.0
    gap = [(px - v) / atr for v in [x.pdl, z.l.iloc[k - 19 : k + 1].min()] if v < px]

    def drift(n):
        when = cut - n * MIN
        return (
            round((px / m.mark(when) - 1) * 100, 2)
            if when - m.ends[m.ends.searchsorted(when, "right") - 1] <= 5 * MIN
            else None
        )

    return dict(
        L=int(x.long),
        S=int(x.short),
        H=int(x.bias),
        R=round(x.rsi),
        D=round(x.adx),
        Mins=int((cut - m.t[i]) / MIN),
        Pnl=round((px - m.o[i]) / atr, 2),
        worst=round((m.l[i:j].min() - m.o[i]) / atr, 2),
        GapLow=round(min(gap), 2) if gap else None,
        Hour=drift(60),
        Qtr=drift(15),
        Tail=round(tail),
        Lift=round((px - low) / atr, 2),
        Last5=[round(y / atr * 100) for y in np.diff(m.mark(cut - np.arange(5, -1, -1) * MIN))],
    )


def observations(e):
    m = e.m
    data = []
    seen = set()
    alerts = {v.t: v for v in e.candidates(BASE)}
    for x in e.simulate(BASE):
        v = alerts[x.plan]
        start = v.i + 1
        stop = m.ends.searchsorted(min(x.exit, END))
        ix = np.flatnonzero(
            (m.c[start:stop] <= x.paid - 0.75 * v.risk) & tradable(m.ends[start:stop])
        )
        if not len(ix):
            continue
        t = m.ends[start + ix[0]]
        day = (t + 540 * MIN) // DAY
        if day in seen:
            continue
        seen.add(day)
        assert x.entry < t < x.exit and x.paid - 1.5 * v.risk < m.mark(t)
        packet = facts(m, e.z, v.i, t, v.risk)
        data.append(
            dict(
                id=sid("warning", t),
                plan=x.plan,
                cutoff=t,
                packet=json.dumps(packet, separators=(",", ":"), allow_nan=False),
            )
        )
    return pd.DataFrame(data).sort_values("id").reset_index(drop=True)


def snapshot():
    lock_inputs()
    if not EVENT.exists():
        data = observations(Engine(prior.tape("SOXS")))
        encoded = []
        for n, x in enumerate(data.itertuples()):
            cfg = json.loads(x.packet)
            cfg["Last5"] = "/".join(str(v) for v in cfg["Last5"])
            encoded.append(dict(n=n + 1, **cfg))
        save(data, "warning_inputs.csv")
        save(encoded, "warning_masked.csv")
        write_json(
            dict(prompt=MESSAGE, schema=SCHEMA, digest=DIGEST, model=MODEL, temperature=0),
            "warning_prompt.json",
        )
    seal(
        EVENT,
        [
            LOCK,
            HERE / "REVIEW.md",
            HERE / "warning_inputs.csv",
            HERE / "warning_masked.csv",
            HERE / "warning_prompt.json",
        ],
        "First eligible 0.75 ATR adverse close per KST date. A second observation of the same trade is never counted.",
    )
    return pd.read_csv(HERE / "warning_inputs.csv", dtype={"id": str})


def model(data):
    if not ANS.exists():
        ctx = requests.Session()
        ctx.trust_env = False
        assert any(
            o["digest"] == DIGEST for o in ctx.get(LOCAL + "tags", timeout=20).json()["models"]
        )
        out = []
        CACHE.mkdir(parents=True, exist_ok=True)
        for i, x in enumerate(data.itertuples()):
            body = dict(
                model=MODEL,
                prompt=MESSAGE + "\n" + x.packet,
                stream=False,
                format=SCHEMA,
                options=dict(temperature=0, num_ctx=2048, num_predict=60),
                keep_alive="3m",
            )
            digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
            path = CACHE / (digest + ".json")
            if not path.exists():
                r = ctx.post(LOCAL + "generate", json=body, timeout=180)
                r.raise_for_status()
                ret = r.json()
                assert ret["done"] and ret["prompt_eval_count"] < 2000 and ret["model"] == MODEL
                path.write_text(json.dumps(dict(output=ret["response"], created=ret["created_at"])))
            item = json.loads(path.read_text())
            action = json.loads(item["output"])["action"]
            assert action in ("EXIT", "KEEP", "WIDEN")
            out.append(dict(id=x.id, action=action, created=item["created"], sha256=digest))
            if i % 20 == 0:
                print(i + 1, flush=True)
        save(out, "warning_gemma.csv")
    seal(
        ANS,
        [EVENT, HERE / "warning_gemma.csv"],
        "One independent local risk decision per anonymized warning.",
    )


def chat(data, code):
    if not CHAT.exists():
        choices = "".join(code.split())
        assert len(choices) == len(data)
        save(
            [
                dict(n=n + 1, id=x.id, action=dict(E="EXIT", W="WIDEN", K="KEEP")[choices[n]])
                for n, x in enumerate(data.itertuples())
            ],
            "warning_chat.csv",
        )
    seal(
        CHAT,
        [EVENT, HERE / "warning_chat.csv"],
        "Separate conversation-model judgments of shuffled warning_masked.csv before joining labels.",
    )


if __name__ == "__main__":
    d = snapshot()
    if "model" in sys.argv:
        model(d)
    elif "chat" in sys.argv:
        chat(d, sys.argv[-1])
    else:
        print(len(d), "masked")
