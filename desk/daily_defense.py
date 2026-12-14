"""§3.3 One daily defensive list, independent of any portfolio's actual exit fills."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_CEILING
import hashlib
import json
from math import isclose, isfinite
from statistics import fmean, median, stdev
from datetime import timedelta
from time import monotonic

from . import config, defensive_screener
from .common import write_once


@dataclass(frozen=True)
class DailyRule:
    effective: str = "2026-12-14"
    screen: str = "pair"
    days: int = 1
    fast: int = 1
    base: int = 63
    slow: int = 3
    slow_base: int = 60
    rank_offset: int = 7
    n: int = 5
    retain: int = 25
    sector_limit: int = 2
    stock_cap: float = 0.25
    min_price: float = 10
    min_dollars: int = 50_000_000
    min_vol: float = 0.006
    window: int = 20
    multiplier: float = 1.0
    floor: float = 0.01
    ceiling: float = 0.12
    exit: str = "day_full"


RULE = DailyRule()
SOURCE = "sp500_20260630_sip"
ORDER_RULE_NAME = f"SOXX 100일선 · 주간 TIME 7 / 매일 결합 {RULE.n} · 변동성 {RULE.multiplier:g}배"
UNIVERSE = config.ROOT / "data/derived/analysis/defense_h2_20261212"
MIN_COVERAGE = 0.98
VERSION = "pair5-v1-20261214"


class Unavailable(ValueError):
    """No partial or substitute order draft is allowed when a signal is unavailable."""


def positive(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and isfinite(x) and x > 0


def profit_rate(volatility, *, multiple=None):
    if not positive(volatility):
        raise Unavailable("직전 20거래일 변동성을 확인할 수 없습니다.")
    factor = RULE.multiplier if multiple is None else multiple
    if not positive(factor):
        raise Unavailable("익절 배수를 확인할 수 없습니다.")
    return min(RULE.ceiling, max(RULE.floor, volatility * factor))


def limit_price(basis, volatility, *, multiple=None):
    """USD cents, round upward only after applying the unrounded daily target."""
    if not positive(basis):
        raise Unavailable("달러 평균 매입단가를 확인할 수 없습니다.")
    price = Decimal(str(basis)) * (1 + Decimal(str(profit_rate(volatility, multiple=multiple))))
    # Match the study's 1e-8 cent tolerance for roundoff in weighted-average fills.
    return float((price - Decimal("1e-10")).quantize(Decimal("0.01"), rounding=ROUND_CEILING))


def _table(name):
    with (UNIVERSE / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def members(signal):
    """Frozen June membership. Only retire securities as of known final sessions."""
    ended = {
        row["ticker"]
        for f in ("prior_events", "terminals")
        for row in _table(f)
        if row["from_date"] <= signal
    }
    records = [r for r in _table("stocks") if r["source"] == "sp500"]
    if len(records) != 503 or len({r["cik"] for r in records}) != 500:
        raise Unavailable("미국 대형주 기준 명단을 확인하세요.")
    return {r["symbol"]: r for r in records if r["symbol"] not in ended}


def inputs(signal, now):
    """Get dated raw dollar volume and split-adjusted price/volume histories on identical sessions."""
    cal = config.market_calendar()
    if now < cal.session_close(signal) + timedelta(minutes=20):
        raise Unavailable("정규장 마감 후 20분이 지나면 미국 대형주 일봉을 다시 확인합니다.")
    days = (
        cal.sessions_in_range(cal.session_offset(signal, -RULE.base), signal)
        .strftime("%Y-%m-%d")
        .tolist()
    )
    roster = members(signal)
    aliases = {r["raw"] for r in roster.values() if days[0] < r["rename_date"] <= signal}
    names = sorted(set(roster) | aliases)
    raw, adjusted = [
        defensive_screener.fetch_sip_bars(
            names,
            days[0],
            signal,
            now - timedelta(minutes=16),
            adjustment=tag,
            batch_size=100,
            workers=3,
        )
        for tag in ("raw", "split")
    ]
    # Known spin-offs break the dollar series but do not change shares traded.
    spins = [
        x for x in _table("actions") if x["event"] == "spinoff" and days[0] < x["day"] <= signal
    ]
    panel = {}
    for tk, row in roster.items():
        history = []
        for day in days:
            alias = row["raw"] if day < row["rename_date"] else tk
            a = raw.get(alias, {}).get(day)
            b = adjusted.get(alias, {}).get(day)
            if not a or not b or not all(positive(v) for v in (*a, *b)):
                break
            close = b[1]
            for action in spins:
                if action["ticker"] == tk and day < action["day"]:
                    close /= float(action["factor"])
            history.append((close, b[2], a[1] * a[2], a[1]))
        if len(history) == len(days):
            panel[tk] = history
    return roster, panel


def metrics(history):
    """Each row contains adjusted close and volume, raw dollar volume and raw close."""
    r = RULE
    if len(history) != r.base + r.fast:
        return None
    c, v, money, raw = zip(*history)
    if not all(positive(x) for seq in (c, v, money, raw) for x in seq):
        return None
    if raw[-1] < r.min_price or median(money[-r.window :]) < r.min_dollars:
        return None
    risk = stdev([new / old - 1 for old, new in zip(c[-r.window - 1 : -1], c[-r.window :])])
    if risk < r.min_vol:
        return None

    def ratio(n, base):
        return round(fmean(v[-n:]) / fmean(v[-n - base : -n]), 11)

    return dict(
        volatility=risk,
        rate=profit_rate(risk),
        close=raw[-1],
        rv=ratio(r.fast, r.base),
        pulse=ratio(r.slow, r.slow_base),
    )


def rank_panel(roster, panel):
    ranked = {}
    for symbol in sorted(panel):
        stats = metrics(panel[symbol])
        if stats:
            ranked[symbol] = dict(ticker=symbol, industry=roster[symbol]["sector"], **stats)
    for field in ("rv", "pulse"):
        for i, key in enumerate(sorted(ranked, key=lambda x: -ranked[x][field]), 1):
            ranked[key][field + "_rank"] = i
    for x in ranked.values():
        x["score"] = round(
            sum(1 / (RULE.rank_offset + x[t]) for t in ("rv_rank", "pulse_rank")), 12
        )
    ordered = sorted(ranked.values(), key=lambda x: -x["score"])
    for i, row in enumerate(ordered, 1):
        row["rank"] = i
    return {row["ticker"]: row for row in ordered}


def allocate(chosen):
    """Inverse daily risk with iterative capping. A name is never silently dropped."""
    weight = {row["ticker"]: 1 / row["volatility"] for row in chosen}
    result = {}
    while weight:
        ratio = (1 - sum(result.values())) / sum(weight.values())
        high = [tk for tk, w in weight.items() if w * ratio > RULE.stock_cap]
        if not high:
            result.update({tk: w * ratio for tk, w in weight.items()})
            break
        for tk in high:
            result[tk] = RULE.stock_cap
            del weight[tk]
    if not isclose(sum(result.values()), 1, abs_tol=1e-10):
        raise Unavailable("다섯 종목의 목표 비중을 확인할 수 없습니다.")
    return result


def select(roster, ranked, previous=()):
    kept = [tk for tk in previous if tk in ranked and ranked[tk]["rank"] <= RULE.retain]
    issuers = {roster[tk]["cik"] for tk in kept}
    counts = Counter(roster[tk]["sector"] for tk in kept)
    for key in ranked:
        if len(kept) == RULE.n:
            break
        firm, sector = roster[key]["cik"], roster[key]["sector"]
        if firm in issuers or counts[sector] >= RULE.sector_limit:
            continue
        issuers.add(firm)
        counts[sector] += 1
        kept.append(key)
    if len(kept) != RULE.n:
        raise Unavailable("서로 다른 기업 5개를 모두 확인할 수 없어 명단 교체를 보류합니다.")
    return sorted(kept)


def propose(roster, panel, previous=None):
    omitted = sorted(set(roster) - panel.keys())
    was = {r["ticker"]: r for r in (previous or {}).get("names", [])}
    if len(panel) < MIN_COVERAGE * len(roster) or set(omitted) & was.keys():
        raise Unavailable(
            f"미국 대형주 일봉 확인 대기 ({len(panel)}/{len(roster)}개). 직전 명단과 거래량을 다시 확인합니다."
        )
    ranked = rank_panel(roster, panel)
    names = select(roster, ranked, was)
    changed = set(names) != was.keys()
    # An exited stock remains in the reference list. No daily purchase to refill its slot.
    weights = (
        allocate([ranked[tk] for tk in names])
        if changed
        else {tk: r["weight"] for tk, r in was.items()}
    )
    return dict(
        names=[
            dict(ranked[tk], weight=weights[tk])
            for tk in sorted(names, key=lambda x: ranked[x]["rank"])
        ],
        changed=changed,
        universe=len(roster),
        available=len(panel),
        eligible=len(ranked),
        omitted=omitted,
    )


def folder():
    return config.record_dir(config.ROOT / "data/normalized/desk_daily")


def signature(record):
    packed = json.dumps(
        {k: v for k, v in record.items() if k != "sha256"},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    )
    return hashlib.sha256(packed.encode()).hexdigest()


def load(session):
    if session < RULE.effective:
        return None
    path = folder() / (session + ".json")
    if not path.exists():
        path = config.real_record(path)
    if not path.exists():
        return None
    try:
        row = json.loads(path.read_bytes())
        prev = config.market_calendar().previous_session(session).date().isoformat()
        names = row["names"]
        if (
            row["sha256"] != signature(row)
            or row["session"] != session
            or row["version"] != VERSION
            or row["signal_date"] != prev
            or row["rule"] != asdict(RULE)
            or row["source"] != SOURCE
            or len(names) != RULE.n
            or len({r["ticker"] for r in names}) != RULE.n
            or not isclose(sum(r["weight"] for r in names), 1, abs_tol=1e-10)
            or any(
                not (
                    0 < r["weight"] <= RULE.stock_cap + 1e-10
                    and positive(r["close"])
                    and r["rate"] == profit_rate(r["volatility"])
                )
                for r in names
            )
        ):
            raise ValueError
        return row
    except (TypeError, ValueError, KeyError, OSError, AttributeError) as exc:
        raise Unavailable(f"{session} 방어 명단 검증 실패. 저장한 원본을 확인하세요.") from exc


def capture(session, signal, now, switched):
    """No journal data. Keep only the first valid dated model target for this session."""
    cal = config.market_calendar()
    if session < RULE.effective or cal.previous_session(session).date().isoformat() != signal:
        raise Unavailable("미국 거래일과 직전 종가 기준일이 일치하지 않습니다.")
    saved = load(session)
    if saved:
        return saved
    if now >= cal.session_close(session):
        raise Unavailable("지난 거래일의 명단을 사후에 만들지 않습니다.")
    previous = None if switched else load(signal)
    start = monotonic()
    roster, panel = inputs(signal, now)
    result = propose(roster, panel, previous)
    if result["changed"]:
        asof = session
    else:
        asof = previous["effective_date"]
    now += timedelta(seconds=monotonic() - start)
    if now >= cal.session_close(session):
        raise Unavailable("수집 중 정규장이 끝나 명단을 고정하지 않았습니다.")
    record = dict(
        version=VERSION,
        source=SOURCE,
        rule=asdict(RULE),
        session=session,
        signal_date=signal,
        effective_date=asof,
        observed_at=now.isoformat(timespec="seconds"),
        late=now >= cal.session_open(session),
        restart=not previous,
        **result,
    )
    record["sha256"] = signature(record)
    write_once(folder() / (session + ".json"), record)
    return load(session)


def order_session(now):
    """Keep today's sheet visible throughout the regular session, including early closes."""
    cal = config.market_calendar()
    day = now.astimezone(config.NY).date().isoformat()
    if day >= RULE.effective and cal.is_session(day) and now < cal.session_close(day):
        return day, cal.session_open(day).to_pydatetime().astimezone(config.KST)
    return config.next_us_session(now)


def tracked_through(completed):
    """Only the historical five-name lists are needed in the desk price book."""
    names = set()
    if completed < RULE.effective:
        return names
    root = folder()
    days = {p.stem for base in {root, config.real_record(root)} for p in base.glob("????-??-??.json")
            if RULE.effective <= p.stem <= completed}
    for day in sorted(days):
        try:
            rec = load(day)
            if rec:
                names.update(r["ticker"] for r in rec["names"])
        except Unavailable:
            continue  # the simulator reports damaged observations and pauses before settlement
    return names


def route(reference, session, now):
    """Route the operating sheet after the original two shadow signals were recorded."""
    if session < RULE.effective:
        return reference
    close, mean = reference.get("close"), reference.get("sma100")
    if not positive(close) or not positive(mean) or close >= mean:
        return reference
    result = dict(reference, mode="blocked", order_due=False, new_targets=[], new_cash_target=None,
                  source=SOURCE, effective_date=None, basket_symbols=[], basket_month=None)
    result.pop("basket_signal_date", None)
    try:
        row = capture(session, reference["signal_date"], now, reference["switched"])
    except Unavailable as exc:
        result["reason"] = str(exc)
        return result
    except Exception:
        result["reason"] = "미국 대형주 가격·거래량 확인 대기 · 데이터 연결과 저장 상태를 확인하세요."
        return result
    if row["restart"]:
        reason = "100일선 아래 · 매일 결합 5종목 시작"
    elif row["changed"]:
        reason = "결합 순위 변동 · 명단 교체 후 익절가 갱신"
    else:
        reason = "명단 유지 · 남은 보유분의 익절가만 갱신"
    result.update(mode="daily", order_due=row["changed"], effective_date=row["effective_date"],
                  new_targets=row["names"], new_cash_target=0.0, reason=reason,
                  daily={k: row[k] for k in ("rule", "eligible", "available", "universe", "omitted",
                                             "observed_at", "late", "changed", "restart", "sha256")})
    return result


def exit_rows(names, positions, closed=()):
    """Average cost only, never an inferred fill. A previous-close example stays separate."""
    held = {p["ticker"]: p for p in positions}
    rows = []
    for r in names:
        tk = r["ticker"]
        basis = held.get(tk, {}).get("avg_cost")
        vol = r["volatility"]
        rows.append(dict(ticker=tk, rank=r["rank"], volatility=vol, rate=r["rate"],
                         basis=basis if positive(basis) else None,
                         limit=limit_price(basis, vol) if positive(basis) else None,
                         closed=tk in closed and tk not in held, close=r["close"],
                         example=limit_price(r["close"], vol)))
    return rows
