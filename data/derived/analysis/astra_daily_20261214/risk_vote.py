"""A separate daily, direct risk question. Written after observing the one-sided directional calls.
Does not replace any of the sealed forecasts or use earlier calls as context."""

import hashlib
import json
from pathlib import Path
from tempfile import gettempdir
import requests
import pandas as pd
from blind import MODEL, DIGEST, LOCAL, SNAP, snapshots
from market import HERE, save, seal, write_json

CACHE = Path(gettempdir()) / "gbrc_astra_daily_dec14" / "risk_answers"
RISK = HERE / "risk_manifest.json"
QUESTION = """Assess stop risk over the next 24 hours using ONLY this anonymous snapshot at exchange midnight. Closed 15-minute bars. If a NEW long entry occurs, will the normal protective distance be too tight, appropriate or too wide? The target stays fixed at +4.5 times 15-minute ATR; a bearish score crossing also closes the trade. The normal stop is -1.5 ATR. Repeated wicks rejected near support can imply that price will first dip below that stop and then recover. Persistent downtrends can turn a dip into a much larger loss. Balance both and use ordinary risk when uncertain.
Choose exactly one action: WIDEN to -3 ATR if a temporary whipsaw is relatively more likely, KEEP at -1.5 ATR if ambiguous, TIGHTEN to -0.75 ATR if a persistent adverse move is relatively more likely. This is not a direction prediction. Do not assume a trade will take place. Scores are bullish then bearish. Signed distances are (level/price - 1) as percentages. HTF is the previous four-hour trend (+1 rising, -1 falling). Candle tuples are percent return, signed body, location, upper wick (these three as percentages of full range) and relative volume, oldest first. Return a single action and the most important factor."""
SCHEMA = {
    "type": "object",
    "properties": {
        "factor": {
            "type": "string",
            "enum": ["chop", "trend", "rejection", "exhaustion", "unclear"],
        },
        "action": {"type": "string", "enum": ["TIGHTEN", "KEEP", "WIDEN"]},
    },
    "required": ["factor", "action"],
    "additionalProperties": False,
}


def risk():
    snap = snapshots()
    if not RISK.exists():
        meta = dict(model=MODEL, digest=DIGEST, question=QUESTION, format=SCHEMA, temperature=0)
        write_json(meta, "risk_prompt.json")
        session = requests.Session()
        session.trust_env = False
        tags = session.get(LOCAL + "tags", timeout=10).json()["models"]
        assert any(x["model"] == MODEL and x["digest"] == DIGEST for x in tags)
        CACHE.mkdir(parents=True, exist_ok=True)
        out = []
        for x in snap[(snap.kind == "daily") & snap.ready].itertuples():
            request = dict(
                model=MODEL,
                prompt=QUESTION + "\n" + x.packet,
                stream=False,
                format=SCHEMA,
                options=dict(temperature=0, num_ctx=2048, num_predict=80),
                keep_alive="3m",
            )
            code = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
            f = CACHE / (code + ".json")
            if not f.exists():
                r = session.post(LOCAL + "generate", json=request, timeout=180)
                r.raise_for_status()
                resp = r.json()
                assert resp["done"] and resp["model"] == MODEL and resp["prompt_eval_count"] < 2000
                f.write_text(
                    json.dumps(dict(response=resp["response"], created=resp["created_at"]))
                )
            z = json.loads(f.read_text())
            item = json.loads(z["response"])
            mult = {"WIDEN": 3.0, "KEEP": 1.5, "TIGHTEN": 0.75}[item["action"]]
            out.append(dict(id=x.id, **item, sl=mult, created=z["created"], sha256=code))
            if len(out) % 30 == 0:
                print(len(out), flush=True)
        save(out, "risk_calls.csv")
    seal(
        RISK,
        [SNAP, HERE / "risk_prompt.json", HERE / "risk_calls.csv"],
        "Additional hypothesis after directional experiment. One separate daily Gemma 3 4B action, dates hidden, no previous calls or outcome fields.",
    )
    c = pd.read_csv(HERE / "risk_calls.csv", dtype={"id": str})
    d = (
        snap[(snap.kind == "daily") & snap.ready]
        .merge(c, on="id", validate="one_to_one")
        .sort_values("cutoff")
    )
    assert len(d) == 114
    return d


if __name__ == "__main__":
    risk()
