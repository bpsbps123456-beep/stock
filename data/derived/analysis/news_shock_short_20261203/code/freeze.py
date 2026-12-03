"""Merge collector output + verifier corrections into events_frozen.json (no prices are read here).

Input: ../events/collected.json = the collection workflow's return value
       {"clusters": [...], "events": [...], "verify": {"corrections": [...], "duplicates": [...], ...}}
Output: ../events_frozen.json with the SHA-256 of the canonical event list.
Run: py code/freeze.py
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
THEMES = {"SEMIS", "MEMORY", "AI_BIGTECH", "SOFTWARE", "AI_INFRA", "CRYPTO", "QUANTUM", "AI_POWER", "BROAD_MARKET", "EV_TSLA", "OTHER"}
WINDOW = ("2026-01-01", "2026-12-03")


def main() -> None:
    src = json.loads((ROOT / "events" / "collected.json").read_text(encoding="utf-8"))
    events = {e["id"]: dict(e) for e in src["events"]}
    verify = src.get("verify") or {}
    log = {"corrections": [], "dropped": [], "flags": []}

    for c in verify.get("corrections", []):
        e = events.get(c["id"])
        if e is None:
            continue
        if c["field"] == "drop":
            log["dropped"].append({"id": c["id"], "reason": c["evidence"]})
            events.pop(c["id"])
            continue
        log["corrections"].append(c)
        e[c["field"]] = c["new_value"]
        e.setdefault("verifier_note", []).append(f"{c['field']}: {c['old_value']} -> {c['new_value']} ({c['evidence']})")

    for g in verify.get("duplicates", []):
        if g["keep"] not in events:
            continue
        for d in g["drop"]:
            if d in events and d != g["keep"]:
                events.pop(d)
                log["dropped"].append({"id": d, "reason": f"duplicate of {g['keep']}: {g['reason']}"})

    out = []
    for e in events.values():
        problems = []
        if e["theme"] not in THEMES:
            problems.append(f"theme {e['theme']}")
        if e["theme"] == "OTHER" and not (e.get("other_proxy") or "").strip():
            problems.append("OTHER without proxy")
        if not (WINDOW[0] <= e["et_date"] <= WINDOW[1]):
            problems.append(f"outside window {e['et_date']}")
        if e["time_precision"] != "date_only":
            t = pd.Timestamp(e["first_public_utc"])
            t = t.tz_localize("UTC") if t.tzinfo is None else t
            et = t.tz_convert("America/New_York").date().isoformat()
            if et != e["et_date"]:
                log["flags"].append({"id": e["id"], "flag": f"et_date {e['et_date']} != utc->ET {et}; using UTC time"})
                e["et_date"] = et
        if problems:
            log["dropped"].append({"id": e["id"], "reason": "; ".join(problems)})
            continue
        out.append(e)

    out.sort(key=lambda e: (e["et_date"], e["id"]))
    canon = json.dumps(out, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    sha = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    frozen = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256_events": sha,
        "n_events": len(out),
        "n_negative": sum(e["direction"] == "negative" for e in out),
        "n_positive": sum(e["direction"] == "positive" for e in out),
        "clusters": src.get("clusters"),
        "freeze_log": log,
        "events": out,
    }
    (ROOT / "events_frozen.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"frozen {len(out)} events (neg {frozen['n_negative']}, pos {frozen['n_positive']}), "
          f"corrections {len(log['corrections'])}, dropped {len(log['dropped'])}, flags {len(log['flags'])}\nsha256 {sha}")


if __name__ == "__main__":
    main()
