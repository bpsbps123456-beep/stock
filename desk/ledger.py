"""덧붙이기만 하는 원장과 고정 대조군(2026-12-09 사용자 "나머지 4~8번도 진행해요", 지난 S&P 500 프로젝트 교훈 5·6번).

왜 덧붙이기만: 가정 계좌(`sim_account`)와 30·40·175 채점(`finviz_score`)은 부를 때마다 새로 받은 가격으로 다시 계산하고
저장하지 않았다. Yahoo 수정 주가는 다시 받으면 바뀐다(지난 프로젝트 측정: 26,328개 중 18,177개). 그래서 정산된 날·닫힌 달을
한 줄씩 적고, 이미 적은 날짜는 절대 고치지 않는다. 다시 계산한 값이 다르면 원장은 그대로 두고 차이 건수만 센다.

왜 고정 대조군: 11/21에 주간 순위를 120일 수익률에서 60일 잔차로 바꿨지만, 옛 규칙의 채점이 없어 바꾼 것이 나았는지
영영 잴 수 없었다. 옛 규칙(desk/rule_log.py 첫 기록의 weekly_rule)을 현행과 같은 자료로 매일 계산해 나란히 적는다.
등록일(2026-12-09) 전 날짜는 '재구성'으로 표시하고, 비교는 등록 뒤 실제로 잠긴 날만 센다.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from . import config

REGISTERED = "2026-12-09"
SIM_LEDGER = config.record_dir(config.CACHE / "sim_account_nav.jsonl")
SCORE_LEDGER = config.record_dir(config.CACHE / "finviz_score_ledger.jsonl")
CONTROL_LEDGER = config.record_dir(config.CACHE / "control_ledger.jsonl")
# 2026-11-21 전 실전 주간 규칙(120일 수익률, 반도체 50%). desk/rule_log.py RECORDS[0]과 같아야 한다(테스트).
CONTROL_RULE = {"lookback": 120, "n": 7, "buffer": 5, "stock_cap": 0.25, "sector_cap": 0.60, "semis_cap": 0.50}
_META = ("recorded_at", "reconstructed")   # 다시 계산해도 바뀌는 칸은 같음 비교에서 뺀다


def read(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append(path: Path, rows: list[dict], key: str) -> dict:
    """새 key 줄만 덧붙인다. 이미 있는 key는 고치지 않고, 값이 다르면 drift로 센다."""
    path = Path(path)
    old = {r[key]: r for r in read(path)}
    stamp = datetime.now(config.KST).isoformat(timespec="seconds")
    new, drift = [], 0
    for row in rows:
        k = row[key]
        if k in old:
            a = {f: v for f, v in old[k].items() if f not in _META}
            b = {f: v for f, v in row.items() if f not in _META}
            drift += a != b
            continue
        new.append({**row, "recorded_at": stamp})
        old[k] = row
    if new:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            for row in new:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"added": len(new), "drift": drift}


def _r(x):
    return None if x is None else round(float(x), 6)


def record_sim(sim: dict | None, path: Path = SIM_LEDGER) -> dict:
    """11/1~ 가정 계좌의 정산된 날(종가 평가)을 한 줄씩."""
    if not sim:
        return {"added": 0, "drift": 0}
    h = sim["history"]
    etf = h.get("etf_krw") or [None] * len(h["dates"])
    rows = [{"date": d, "nav_krw": _r(k), "nav_usd": _r(u), "etf_krw": _r(e), "reconstructed": d < REGISTERED}
            for d, u, k, e in zip(h["dates"], h["usd"], h["krw"], etf)]
    return append(path, rows, "date")


def record_score(result: dict, path: Path = SCORE_LEDGER) -> dict:
    """30·40·175 채점의 닫힌 달만 한 줄씩."""
    rows = [{"month": m["month"], "forward": m["forward"], "late": m.get("late", False), "end": m.get("end"),
             "current": _r(m["returns"]["current"]), "sma30_40_175": _r(m["returns"]["sma30_40_175"])}
            for m in result.get("months", []) if m.get("status") == "닫힘" and m.get("returns")]
    return append(path, rows, "month")


@contextmanager
def rule(values: dict):
    """config.RULE을 잠시 바꾼다(데스크 잠금 안에서만 부른다). 오류가 나도 되돌린다."""
    saved = dict(config.RULE)
    config.RULE.clear()
    config.RULE.update(values)
    try:
        yield
    finally:
        config.RULE.clear()
        config.RULE.update(saved)


def control_rows(book, live_path) -> list[dict]:
    from . import strategies as S
    with rule(CONTROL_RULE):
        ctrl = S.run_model(book)
    live, base = S.model_index(book, live_path), S.model_index(book, ctrl)
    pos = {d: i for i, d in enumerate(ctrl.days)}
    return [{"date": d, "live": _r(live[i]), "control": _r(base[pos[d]]), "reconstructed": d < REGISTERED}
            for i, d in enumerate(live_path.days) if d in pos]


def record_control(book, live_path, path: Path = CONTROL_LEDGER) -> dict:
    return append(path, control_rows(book, live_path), "date")


def control_summary(path: Path = CONTROL_LEDGER) -> dict:
    """등록 뒤 실제로 잠긴 날만으로 현행 대 옛 규칙. 첫 잠긴 날의 전날 값을 기준으로 잰다."""
    rows = read(path)
    live = [r for r in rows if not r["reconstructed"]]
    if not live:
        return {"sessions": 0}
    first = rows.index(live[0])
    base = rows[first - 1] if first > 0 else live[0]
    end = live[-1]
    return {"sessions": len(live) - (base is live[0]), "since": base["date"], "through": end["date"],
            "live": end["live"] / base["live"] - 1, "control": end["control"] / base["control"] - 1}


def summary_line(path: Path = CONTROL_LEDGER) -> str:
    s = control_summary(path)
    if s["sessions"] < 1:
        return f"고정 대조군(11/21 전 120일 규칙): {REGISTERED} 등록, 잠긴 세션이 쌓이는 중"
    return (f"고정 대조군(11/21 전 120일 규칙): {s['since']}→{s['through']} {s['sessions']}세션, "
            f"현행 {s['live']:+.1%} 대 옛 규칙 {s['control']:+.1%} (등록 뒤 실제로 잠긴 날만)")
