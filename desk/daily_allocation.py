"""§3.3. Apply the dated investment rule to an immutable five-name reference list.

daily_defense keeps the original ranking, eligibility clock and legacy weights. Only
this module turns that signal into an operating sheet or a paper settlement input.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
import json
from time import monotonic

from . import config, daily_defense as signal
from .common import write_once


@dataclass(frozen=True)
class Allocation:
    effective: str = "2026-12-28"
    exclude: int = 5
    weight: float = 0.25


RULE = Allocation()
ORDER_RULE_NAME = (
    f"SOXX 100일선 · 주간 TIME 7 / 방어 {signal.RULE.n}종목 추적 · "
    f"상위 {signal.RULE.n - 1}종목 각 {RULE.weight:.0%} · 변동성 {signal.RULE.multiplier:g}배"
)


def strategy_name(session):
    if session >= RULE.effective:
        return ORDER_RULE_NAME
    return signal.ORDER_RULE_NAME if session >= signal.RULE.effective else config.ORDER_RULE_NAME


def allocation(names):
    """Positions within the five selected companies, never ranks in the full screen."""
    ranks = [r["rank"] for r in names]
    if (len(names) != signal.RULE.n or len({r["ticker"] for r in names}) != len(names)
            or any(type(i) is not int or i < 1 for i in ranks) or len(set(ranks)) != len(ranks)
            or RULE.exclude != len(names) or RULE.weight * (len(names) - 1) != 1):
        raise signal.Unavailable("결합 5종목의 순위와 배분 기준을 확인하세요.")
    ordered = sorted(names, key=lambda r: r["rank"])
    return [{"ticker": r["ticker"], "rank": r["rank"], "weight": 0.0 if i == RULE.exclude else RULE.weight}
            for i, r in enumerate(ordered, 1)]


def _rotation(row, now):
    """Lock one allocation per roster change. Never infer it from a subsequent day's order."""
    day = row["effective_date"]
    if (day > row["session"] or row["changed"] is not (day == row["session"])
            or row["restart"] and not row["changed"]):
        raise ValueError
    first = row if row["changed"] else signal.load(day)
    if (not first or not first["changed"] or first["effective_date"] != day
            or {r["ticker"] for r in first["names"]} != {r["ticker"] for r in row["names"]}):
        raise ValueError
    expected = dict(session=day, signal=first["sha256"], rule=asdict(RULE),
                    tracked=allocation(first["names"]))
    path = signal.folder() / "allocations" / (day + ".json")
    real = config.real_record(path)
    cal = config.market_calendar()
    observed = datetime.fromisoformat(first["observed_at"])
    if (not cal.session_close(first["signal_date"]) <= observed < cal.session_close(day)
            or first["late"] is not (observed >= cal.session_open(day))):
        raise ValueError
    if not path.exists() and not real.exists():
        if now is None or not row["changed"] or now >= cal.session_close(day):
            raise signal.Unavailable(f"{day} 교체일 배분 기록이 없어 소급 배분하지 않습니다.")
        stamp = max(now, observed)
        if stamp >= cal.session_close(day):
            raise ValueError
        record = dict(expected, allocated_at=stamp.isoformat(timespec="seconds"),
                      late=first["late"] or stamp >= cal.session_open(day))
        record["sha256"] = signal.signature(record)
        write_once(path, record)
    saved = json.loads((path if path.exists() else real).read_bytes())
    stamp = datetime.fromisoformat(saved["allocated_at"])
    if (saved["sha256"] != signal.signature(saved)
            or any(saved[k] != v for k, v in expected.items())
            or not observed <= stamp < cal.session_close(day)
            or saved["late"] is not (first["late"] or stamp >= cal.session_open(day))):
        raise ValueError
    return saved


def load(session, *, now=None):
    """Read-only in the simulator. Only the current sheet may seal a fresh rotation."""
    row = signal.load(session)
    if not row or session < RULE.effective:
        return row
    try:
        if row["effective_date"] < RULE.effective:
            # Until the first change, the existing list keeps its original allocation.
            prior = signal.load(row["effective_date"])
            if (row["changed"] or row["restart"] or not prior or not prior["changed"]
                    or {t["ticker"]: t["weight"] for t in prior["names"]}
                    != {t["ticker"]: t["weight"] for t in row["names"]}):
                raise ValueError
            return row
        saved = _rotation(row, now)
        today = {r["ticker"]: r for r in row["names"]}
        funded = [dict(today[t["ticker"]], weight=t["weight"]) for t in saved["tracked"] if t["weight"]]
        projected = dict(row, names=funded, allocation=saved, reference_sha256=row["sha256"],
                         late=row["late"] or saved["late"])
        # Bind minute-bar settlement to today's signal AND the original allocation.
        projected["sha256"] = signal.signature(projected)
        return projected
    except signal.Unavailable:
        raise
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        raise signal.Unavailable(f"{session} 방어 배분 검증 실패. 교체일의 고정 명단과 배분을 확인하세요.") from exc


def route(reference, session, now):
    start = monotonic()
    result = signal.route(reference, session, now)
    if session < RULE.effective or result.get("mode") != "daily":
        return result
    try:
        row = load(session, now=now + timedelta(seconds=monotonic() - start))
        if not row or result["daily"]["sha256"] != row.get("reference_sha256", row["sha256"]):
            raise signal.Unavailable("고정 명단과 배분의 기준일을 확인하세요.")
        if "allocation" not in row:
            return result
        saved = row["allocation"]
        watch = next(t for t in saved["tracked"] if t["weight"] == 0)
        # A previously owned fifth name may need a sale. Keep its price off the buy and exit lists.
        raw = next(t for t in result["new_targets"] if t["ticker"] == watch["ticker"])
        result["new_targets"] = row["names"]
        result["daily"].update(allocation=saved, watch=dict(watch, close=raw["close"]),
                               reference_sha256=row["reference_sha256"],
                               sha256=row["sha256"], late=row["late"])
        result["reason"] = ("5종목 명단 교체 · 상위 4종목 각 25%" if row["changed"]
                            else "5종목 명단 유지 · 남은 보유분의 익절가만 갱신")
        return result
    except signal.Unavailable as exc:
        reason = str(exc)
    except Exception:
        reason = "방어 배분 저장 상태를 확인하세요."
    result.pop("daily", None)
    return dict(result, mode="blocked", order_due=False, new_targets=[], effective_date=None,
                new_cash_target=None, reason=reason)
