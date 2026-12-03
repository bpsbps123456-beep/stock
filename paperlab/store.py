"""수집 원본(inbox)과 논문별 단계(state)를 읽고 쓴다.

단계: new -> prefilter_drop | candidate -> triage_drop | triage_keep -> spec -> verdict
"""

from __future__ import annotations

import json
import os
from datetime import date, timedelta

from . import config, triage


def _write_json(path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(temp, path)


def load_state() -> dict:
    if config.STATE.exists():
        return json.loads(config.STATE.read_text(encoding="utf-8"))
    return {"last_fetch": None, "papers": {}}


def save_state(state: dict) -> None:
    _write_json(config.STATE, state)


def load_inbox() -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not config.INBOX.exists():
        return out
    for path in sorted(config.INBOX.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out.setdefault(row["id"], row)
    return out


def since_date(state: dict, today: date) -> date:
    """지난 수집일 하루 전부터 다시 받는다(늦게 올라온 글). 처음이면 FIRST_FETCH_DAYS일 전."""
    if state.get("last_fetch"):
        return date.fromisoformat(state["last_fetch"]) - timedelta(days=1)
    return today - timedelta(days=config.FIRST_FETCH_DAYS)


def add_records(state: dict, records: list[dict], today: date) -> list[dict]:
    """처음 보는 논문만 inbox에 붙이고 단어 선별 결과를 state에 적는다. 새 기록을 돌려준다."""
    known = state["papers"]
    fresh = [r for r in records if r["id"] not in known]
    seen: set[str] = set()
    fresh = [r for r in fresh if not (r["id"] in seen or seen.add(r["id"]))]
    if fresh:
        config.INBOX.mkdir(parents=True, exist_ok=True)
        with (config.INBOX / f"{today.isoformat()}.jsonl").open("a", encoding="utf-8") as handle:
            for record in fresh:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    for record in fresh:
        result = triage.score(record)
        known[record["id"]] = {
            "stage": "candidate" if result["pass"] else "prefilter_drop",
            "score": result["score"], "source": record["source"], "published": record["published"],
            "fetched": today.isoformat(),
        }
    return fresh


def apply_decisions(state: dict) -> int:
    """판정 파일을 state에 반영한다. 이미 설계도·판정 단계로 간 논문은 건드리지 않는다."""
    changed = 0
    for paper_id, row in triage.load_decisions().items():
        entry = state["papers"].get(paper_id)
        if entry is None or entry["stage"] in ("spec", "verdict"):
            continue
        stage = "triage_keep" if row["keep"] else "triage_drop"
        if entry["stage"] != stage or entry.get("reason") != row.get("reason"):
            entry.update(stage=stage, reason=row.get("reason", ""), rule_hint=row.get("rule_hint", ""),
                         data=row.get("data", ""), market=row.get("market", ""), priority=row.get("priority"))
            changed += 1
    return changed
