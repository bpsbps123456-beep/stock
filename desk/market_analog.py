"""§20.2.5. 연초 일간 등락률의 유사 연도 세 표. ETF별로 개장 전에만 기록한다."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import timedelta
from functools import lru_cache
from statistics import correlation

import pandas as pd

from gbrc import manifest
from . import common, config, semi_accel as sa

FUNDS = ("QQQ", "SOXX")
START = "2026-12-31"
RULE = "daily-ordinal-10y-top3-v1"
MIN_PAST = 3  # 기존 분석에서 연초 관측치가 3개 이상이어야 상관을 계산한다.
FOLDER = config.record_dir(config.CACHE / "experiments" / "accel_market")
ARCHIVE = config.ROOT / "data" / "derived" / "analysis" / "qqq_soxx_analog_20261231"


def _digest(data):
    body = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf8")).hexdigest()


def _sign(x):
    return int(x > 0) - int(x < 0)


@lru_cache(maxsize=64)
def year_days(year):
    cal = config.market_calendar()
    return tuple(cal.sessions_in_range(f"{year}-01-01", f"{year}-12-31").strftime("%Y-%m-%d"))


def day_info(entry):
    cal = config.market_calendar()
    days = year_days(int(entry[:4]))
    return dict(entry=entry, decision=cal.previous_session(entry).date().isoformat(),
                exit=cal.next_session(entry).date().isoformat(),
                past=days.index(entry), first=days[MIN_PAST],
                open=sa._kst(cal.session_open(entry)), close=sa._kst(cal.session_close(entry)))


def _calendar(entry):
    year = int(entry[:4])
    i = year_days(year).index(entry)
    return [(y, year_days(y)) for y in range(year-10, year) if len(year_days(y)) > i]


def _votes(ranked):
    above = sum(x["ret"] > 0 for x in ranked)
    below = sum(x["ret"] < 0 for x in ranked)
    return dict(side=_sign(above - below), up=above, down=below, flat=len(ranked)-above-below)


def _ballot(symbol, info, ranked, stamp, source, price_sha):
    return dict(rule=RULE, fund=symbol, entry=info["entry"], decision=info["decision"],
                past=info["past"], locked_at=sa._kst(stamp), source=source, price_sha=price_sha,
                ranked=ranked, **_votes(ranked[:3]), whole=_votes(ranked))


def rank(entry, prices):
    """직전 종가까지만 비교한다. 해당 연도에 없는 다음 날을 이듬해에서 빌리지 않는다."""
    info = day_info(entry)
    i = info["past"]
    if i < MIN_PAST:
        raise ValueError("연초 거래일 부족")
    cal = config.market_calendar()
    if not prices or max(prices) != info["decision"]:
        raise ValueError("전일 종가 기준일 불일치")

    def returns(dates):
        start = cal.previous_session(dates[0]).date().isoformat()
        values = [prices[d] for d in (start, *dates)]
        if any(not math.isfinite(x) or x <= 0 for x in values):
            raise ValueError("종가 이상")
        return [b / a - 1. for a, b in zip(values, values[1:])]

    x = returns(year_days(int(entry[:4]))[:i])
    ranked = []
    for y, days in _calendar(entry):
        past = returns(days[:i+1])
        ranked.append(dict(year=y, day=days[i], corr=correlation(x, past[:-1]), ret=past[-1]))
    if len(ranked) < 3:
        raise ValueError("대응 거래일이 있는 해가 3개 미만")
    return sorted(ranked, key=lambda r: (-r["corr"], r["year"]))


def _validate(v, symbol, info, now):
    t = sa._ts(v["locked_at"])
    cal = config.market_calendar()
    valid = (cal.session_close(info["decision"]) + sa.MEMBERS_AFTER <= t < cal.session_open(info["entry"])
             and t <= now and info["past"] >= MIN_PAST)
    expected = {y: days[info["past"]] for y, days in _calendar(info["entry"])}
    ranked = v["ranked"]
    valid = (valid and len(ranked) == len(expected) >= 3
             and {r["year"]: r["day"] for r in ranked} == expected
             and all(abs(r["corr"]) <= 1.00000001 and math.isfinite(r["ret"]) and r["ret"] > -1
                     for r in ranked)
             and ranked == sorted(ranked, key=lambda r: (-r["corr"], r["year"])))
    if not valid or _ballot(symbol, info, ranked, t, v["source"], v["price_sha"]) != v:
        raise ValueError("거래일·순위·개장 전 잠금 불일치")
    return v


def _first(symbol, info):
    """첫날의 유일한 원본은 개장 전에 따로 저장된 연구 파일. 새 잠금으로 쓰지 않는다."""
    path = ARCHIVE / "forecast_manifest.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "62ea6eabc1e8deb2bdd170f0e5d9dbe0225102a5032e873166a76b09e71d01a3":
        raise ValueError("12/31 잠금 목록 지문 불일치")
    m = manifest.verify(path)
    if manifest.sha12(m) != "dd7bdfb59048" or m["created_at"] != "2026-12-31T02:22:50+00:00":
        raise ValueError("12/31 예상 원본 불일치")
    with (ARCHIVE / "forecast_1231.csv").open(encoding="utf8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["fund"] == symbol]
    ranked = [dict(year=int(r["year"]), day=r["analog_day"], corr=float(r["correlation"]),
                   ret=float(r["next_pct"])/100) for r in rows]
    out = _ballot(symbol, info, ranked, m["created_at"], "forecast_1231", m["combined_sha256"])
    for i, r in enumerate(rows, 1):
        if (r["target"] != START or r["through"] != info["decision"] or i != int(r["rank"])
                or int(r["selected"]) != int(i <= 3) or int(r["forecast"]) != out["side"]):
            raise ValueError("12/31 원본 표 불일치")
    return out


def prices_for(symbol, start, end, now):
    """동일 SIP 일봉만 쓴다. 일부가 비면 해당 구간을 한 번만 더 요청한다."""
    cal = config.market_calendar()
    expected = tuple(cal.sessions_in_range(start, end).strftime("%Y-%m-%d"))
    if not expected or now < cal.session_close(end) + sa.MEMBERS_AFTER:
        raise ValueError("종가 확정 대기")
    headers = sa._headers()

    def fetch(first, last):
        lo = pd.Timestamp(first, tz=sa.NY)
        hi = min(pd.Timestamp(last, tz=sa.NY) + timedelta(hours=23, minutes=59), now - sa.DATA_DELAY)
        return sa._fetch_window([symbol], lo, hi, headers, "1Day", "split", quick=True).get(symbol, [])

    values = {}
    for _ in range(2):
        gaps = [d for d in expected if d not in values]
        if not gaps:
            break
        batch = {}
        for row in fetch(gaps[0], gaps[-1]):
            d = pd.Timestamp(row["t"]).tz_convert(sa.NY).date().isoformat()
            px = float(row["c"])
            if d in batch or not gaps[0] <= d <= gaps[-1] or (d in values and values[d] != px):
                raise ValueError("거래일 중복 또는 일봉 불일치")
            if math.isfinite(px) and px > 0 and row["v"] > 0:
                batch[d] = px
        values.update(batch)
    if sorted(values) != list(expected):
        raise ValueError("분할 반영 일봉 누락 또는 달력 불일치")
    return values


def _sealed(path, value=None):
    """이미 저장된 첫 파일이 우선이다. 손상된 파일은 재생성하지 않는다."""
    if value is not None:
        common.write_once(path, dict(data=value, sha256=_digest(value)))
    raw = json.loads(path.read_text(encoding="utf8"))
    if raw["sha256"] != _digest(raw["data"]):
        raise ValueError("기록 지문 불일치")
    return raw["data"]


def predict(symbol, info, now=None):
    """신호·보류 사유. 지연 요청이 개장을 넘겼으면 잠그지 않는다."""
    clock = sa._ts(now)
    e = info["entry"]
    if e < START:
        return None, "관찰 시작 전"
    if info["past"] < MIN_PAST:
        return None, f"연초 {info['past']}/{MIN_PAST}일 · {info['first']}부터 계산"
    if e == START:
        frozen = _first(symbol, info)
        if clock < sa._ts(frozen["locked_at"]):
            return None, "최초 기록 대기"
        return _validate(frozen, symbol, info, clock), ""
    p = FOLDER / "signals" / e / f"{symbol}.json"
    cal = config.market_calendar()
    if not p.exists():
        if clock < cal.session_close(info["decision"]) + sa.MEMBERS_AFTER:
            return None, "전일 일봉 확정 대기"
        if clock >= cal.session_open(e):
            return None, "개장 전 기록 없음"
        start = cal.previous_session(year_days(int(e[:4])-10)[0]).date().isoformat()
        price = prices_for(symbol, start, info["decision"], clock)
        ranking = rank(e, price)
        fingerprint = _digest(price)
        lock = sa._ts(now)
        if lock >= cal.session_open(e):
            return None, "개장 전 기록 없음"
        saved = _sealed(p, _ballot(symbol, info, ranking, lock, "alpaca_sip_split", fingerprint))
    else:
        saved = _sealed(p)
    return _validate(saved, symbol, info, sa._ts(now)), ""


def settle(signal, now=None):
    """종가 확정 후 전일과 당일 종가를 같은 분할 배율로 조회한다."""
    clock = sa._ts(now)
    symbol, entry = signal["fund"], signal["entry"]
    ready = config.market_calendar().session_close(entry) + sa.MEMBERS_AFTER
    if clock < ready:
        return None
    path = FOLDER / "outcomes" / entry / f"{symbol}.json"
    if not path.exists():
        bars = prices_for(symbol, signal["decision"], entry, clock)
        r = bars[entry] / bars[signal["decision"]] - 1
        saved = _sealed(path, dict(signal_sha=_digest(signal), ret=r, recorded_at=sa._kst(sa._ts(now))))
    else:
        saved = _sealed(path)
    if (saved["signal_sha"] != _digest(signal) or not ready <= sa._ts(saved["recorded_at"]) <= sa._ts(now)
            or not math.isfinite(saved["ret"]) or saved["ret"] <= -1):
        raise ValueError("예측과 ETF 채점 기록 불일치")
    return saved["ret"]
