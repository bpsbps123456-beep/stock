"""재현: py -B data/derived/analysis/raw_rescan_20261211/pine/verify/soxs_keeps_going_mirror.py."""
from __future__ import annotations

import json
import math
import sys
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from importlib.metadata import version
from itertools import groupby
from pathlib import Path
from zoneinfo import ZoneInfo

import exchange_calendars as xc
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "verify"))
import three_rules as ledger  # noqa: E402

ET = ZoneInfo("America/New_York")
KST = ZoneInfo("Asia/Seoul")
START = date(2026, 7, 1)
END = date(2026, 12, 10)
LENGTH = 5
STEP = timedelta(minutes=1)
TOL = 1e-9
PINE = HERE.parent / "soxs_keeps_going.pine"


def at(day, hour, minute=0):
    return datetime.combine(day, time(hour, minute), ET)


def ns(when):
    return pd.Timestamp(when).value


def is_half(day):
    return (day.month, day.day) in {(7, 3), (12, 24)} or (
        day.month == 11 and day.weekday() == 4 and 23 <= day.day <= 29
    )


def good_friday(year):
    a = year % 19
    b, c = divmod(year, 100)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - b // 4 - g + 15) % 30
    l = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day_zero = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day_zero + 1) - timedelta(days=2)


def is_closed(day):
    m, d, w = day.month, day.day, day.weekday()
    mon, fri = w == 0, w == 4
    return (
        w >= 5
        or (m == 1 and (d == 1 or (d == 2 and mon)))
        or (m in (1, 2) and mon and 15 <= d <= 21)
        or (m in (3, 4) and day == good_friday(day.year))
        or (m == 5 and mon and d >= 25)
        or (day.year >= 2022 and m == 6 and (d == 19 or (d == 18 and fri) or (d == 20 and mon)))
        or (m == 7 and (d == 4 or (d == 3 and fri) or (d == 5 and mon)))
        or (m == 9 and mon and d <= 7)
        or (m == 11 and w == 3 and 22 <= d <= 28)
        or (m == 12 and (d == 25 or (d == 24 and fri) or (d == 26 and mon)))
        or day == date(2025, 1, 9)
    )


def next_open(day):
    for delta in range(1, 8):
        following = day + timedelta(days=delta)
        if not is_closed(following):
            return at(following, 9, 30)
    raise AssertionError(f"다음 정규장을 찾지 못했습니다: {day}")


@dataclass(frozen=True)
class Snapshot:
    prev: float | None = None
    average: float | None = None
    tail: float | None = None


@dataclass(frozen=True)
class DailyBar:
    ended: datetime
    open_price: float
    close_price: float
    snapshot: Snapshot


@dataclass(frozen=True)
class Bar:
    start: datetime
    end: datetime
    open: float
    close: float


@dataclass(frozen=True)
class Trade:
    entry_ns: int
    exit_ns: int
    entry_px: float
    ret: float
    kind: int = 0


def full_day_snapshot(closes):
    count, length = len(closes), closes.maxlen
    total = sum(closes)
    average = total / length if count == length else None
    tail_length = length - 1
    tail = ((total - closes[0] if count == length else total) / tail_length
            if tail_length > 0 and count >= tail_length else None)
    return Snapshot(closes[-1] if count else None, average, tail)


def load_inputs(schedule):
    inputs = ledger.manifest.verify(ledger.DAY.MANIFEST)
    raw = pd.concat([
        pd.read_parquet(ledger.DAY.REPO / item["path"], columns=["start", "open", "close", "feed"])
        for item in inputs["files"]
    ], ignore_index=True)
    sip = raw.loc[raw.feed.eq("sip")].drop_duplicates("start").set_index("start").sort_index()

    # request.security()의 정규장 일봉 피드 모형. 연구의 300봉 조건과 별도로 만든다.
    days, incomplete, auction_missing = {}, [], []
    closes = deque(maxlen=LENGTH)
    for day, session in schedule.loc["2025-01-01":str(END)].iterrows():
        start, close = session["open"], session["close"]
        left, right = sip.index.searchsorted([start, close])
        has_auction = right < len(sip) and sip.index[right] == close
        half = close - start != pd.Timedelta(minutes=390)
        if not half and (right - left < 300 or sip.index[left] != start):
            incomplete.append({"date": str(day.date()), "regular_bars": int(right - left),
                               "first_et": sip.index[left].tz_convert(ET).isoformat() if right > left else None})
        if left == right:
            continue
        if not has_auction and not half:
            auction_missing.append(str(day.date()))
        day_close = float(sip.iloc[right].open if has_auction else sip.iloc[right - 1].close)
        if not is_half(day.date()):
            closes.append(day_close)
        days[day.date()] = DailyBar(close.to_pydatetime().astimezone(ET), float(sip.iloc[left].open),
                                    day_close, full_day_snapshot(closes))

    window = sip.loc[at(START, 0):at(END + timedelta(days=1), 0)]
    stream = []
    for ts, p_open, p_close, _ in window.itertuples():
        t = ts.to_pydatetime().astimezone(ET)
        stream.append(Bar(t, t + STEP, float(p_open), float(p_close)))
    return inputs, days, stream, incomplete, auction_missing


class Mirror:
    def __init__(self, days, regular_only=False, daily=False):
        self.days = days
        self.closing_times = [bar.ended for bar in days.values()]
        self.daily_bars = list(days.values())
        self.regular_only = regular_only
        self.daily = daily
        self.daily_index = {day: i for i, day in enumerate(days)}
        self.market_open = self.market_end = self.last_regular_at = None
        self.last_regular_close = self.entry_price = None
        self.market_snapshot = Snapshot()
        self.plan_open = None
        self.plan = Snapshot()
        self.trades, self.previews, self.signals, self.approx = [], [], {}, []
        self.wins = 0
        self.sum_return = 0.0
        self.equity = self.peak = 1.0
        self.drawdown = 0.0

    @staticmethod
    def signal(s):
        return s.prev is not None and s.average is not None and s.prev > s.average

    def before(self, opened):
        # 일봉의 [1]은 피드가 보고한 마감 시각과 관계없이 직전 행을 읽는다.
        i = self.daily_index[opened.date()] if self.daily else bisect_left(self.closing_times, opened)
        return self.daily_bars[i - 1].snapshot if i > 0 else Snapshot()

    def on_bar(self, bar, confirmed_at):
        t = bar.start
        day = t.date()
        ending = self.market_end is not None and t >= self.market_end
        last_only_regular = self.regular_only and self.market_end is not None and t < self.market_end == bar.end
        settled = ending or last_only_regular
        auction = settled and t == self.market_end
        exit_price = bar.open if auction else bar.close if last_only_regular else self.last_regular_close
        if settled and self.entry_price is not None and exit_price is not None:
            ret = exit_price / self.entry_price - 1
            self.trades.append(Trade(ns(self.market_open), ns(self.market_end), self.entry_price, ret))
            self.wins += ret > 0
            self.sum_return += ret
            self.equity *= 1 + ret
            self.peak = max(self.peak, self.equity)
            self.drawdown = min(self.drawdown, self.equity / self.peak - 1)
            if not auction:
                self.approx.append(self.market_end.date().isoformat())
            self.entry_price = None

        # lookahead_off는 정규장 종료가 확인된 후 그날 일봉을 노출한다.
        official = self.days.get(day)
        official_ready = (not self.daily and official is not None and official.ended == self.market_end
                          and bar.end >= official.ended)
        if settled or official_ready:
            opened = next_open(self.market_end.date())
            if opened != self.plan_open:
                self.plan_open = opened
                if official_ready:
                    self.plan = official.snapshot
                elif is_half(self.market_open.date()):
                    self.plan = self.market_snapshot
                else:
                    tail = self.market_snapshot.tail
                    average = ((tail * (LENGTH - 1) + exit_price) / LENGTH
                               if tail is not None and exit_price is not None else None)
                    self.plan = Snapshot(exit_price, average)
                if not is_half(opened.date()) and self.signal(self.plan):
                    self.previews.append({"date": opened.date().isoformat(), "confirmed_et": confirmed_at.isoformat(),
                                          "open_kst": opened.astimezone(KST).isoformat(),
                                          "close_kst": at(opened.date(), 16).astimezone(KST).isoformat()})
        if settled:
            self.market_end = None

        opened, ended = at(day, 9, 30), at(day, 13 if is_half(day) else 16)
        if opened <= t < ended and not is_closed(day):
            if opened != self.market_open:
                self.market_open, self.market_end = opened, ended
                self.market_snapshot = self.before(opened)
                self.signals[day.isoformat()] = self.market_snapshot
                if day >= START and not is_half(day) and self.signal(self.market_snapshot):
                    if t == opened and self.entry_price is None:
                        self.entry_price = bar.open
            self.last_regular_at, self.last_regular_close = t, bar.close

    def totals(self):
        return {"trades": len(self.trades), "cum": self.equity - 1, "mdd": self.drawdown}


def select_session(bar, mode):
    if mode == "24h":
        return True
    t = bar.start
    if mode == "extended":
        return 4 <= t.hour < 20
    day = t.date()
    return not is_closed(day) and at(day, 9, 30) <= t < at(day, 13 if is_half(day) else 16)


def host_end(bar, minutes, mode):
    if minutes == 1:
        return bar.end
    t, day = bar.start, bar.start.date()
    if mode == "regular":
        anchor = at(day, 9, 30)
        cap = at(day, 13 if is_half(day) else 16)
    elif mode == "extended" or 4 <= t.hour < 20:
        anchor, cap = at(day, 4), at(day, 20)
    else:
        overnight = day if t.hour >= 21 else day - timedelta(days=1)
        anchor, cap = at(overnight, 21), at(overnight + timedelta(days=1), 4)
    number = (t - anchor) // (minutes * STEP) + 1
    return min(cap, anchor + number * minutes * STEP)


def replay_minute(days, stream, mode, minutes=1):
    mirror = Mirror(days, regular_only=mode == "regular")
    bars = (bar for bar in stream if select_session(bar, mode))
    for confirmed_at, group in groupby(bars, key=lambda bar: host_end(bar, minutes, mode)):
        for bar in group:
            mirror.on_bar(bar, confirmed_at)
    return mirror


def replay_daily(days, reported_close_shift=timedelta(0)):
    feed = {day: replace(bar, ended=bar.ended + reported_close_shift) for day, bar in days.items()}
    mirror = Mirror(feed, daily=True)
    for day, bar in feed.items():
        if START <= day <= END:
            # 확정 일봉 자체의 OHLC로 모형 거래를 내고, 거래 시각은 ET 정규장 규칙을 쓴다.
            opened, ended = at(day, 9, 30), at(day, 13 if is_half(day) else 16)
            mirror.on_bar(Bar(opened, opened, bar.open_price, bar.close_price), bar.ended)
            mirror.on_bar(Bar(ended, ended, bar.close_price, bar.close_price), bar.ended)
    return mirror


def research_totals(reference):
    equity = (1 + reference.ret).cumprod().to_numpy()
    return {"trades": len(reference), "cum": float(equity[-1] - 1), "mdd": ledger.mdd(equity)}


def compare(mirror, reference, mode):
    actual = {pd.Timestamp(trade.entry_ns, tz=ET).date(): trade for trade in mirror.trades}
    expected = {pd.Timestamp(trade.entry_ns, tz=ET).date(): trade for trade in reference.itertuples()}
    exact = 0
    differences = []
    for day in sorted(actual.keys() | expected.keys()):
        ours, theirs = actual.get(day), expected.get(day)
        if ours is not None and theirs is not None and (
            (ours.entry_ns, ours.exit_ns, ours.kind) == (theirs.entry_ns, theirs.exit_ns, theirs.kind)
            and math.isclose(ours.entry_px, theirs.entry_px, rel_tol=0, abs_tol=TOL)
            and math.isclose(ours.ret, theirs.ret, rel_tol=0, abs_tol=TOL)
        ):
            exact += 1
            continue
        reason = ("정규장 전용 차트는 16:00 경매 봉을 볼 수 없어 마지막 정규장 봉 종가로 청산"
                  if mode == "regular" and str(day) in mirror.approx else "원인 확인 필요")
        differences.append({"date": str(day), "mirror_ret": ours.ret if ours else None,
                            "research_ret": theirs.ret if theirs else None, "reason": reason})
    return {"mirror": mirror.totals(), "research": research_totals(reference), "exact_matches": exact,
            "differences": differences, "auction_fallback_trades": mirror.approx,
            "preview_count": len(mirror.previews)}


def check_calendar(schedule):
    all_days = pd.date_range("2025-01-01", "2027-12-31")
    expected = schedule.loc[all_days[0]:all_days[-1]]
    holidays = [str(d.date()) for d in all_days if is_closed(d.date()) != (d not in expected.index)]
    halves = [str(d.date()) for d, s in expected.iterrows()
              if is_half(d.date()) != (s["close"] - s["open"] != pd.Timedelta(minutes=390))]
    if holidays or halves:
        raise AssertionError(f"XNYS 달력 차이: {holidays=}, {halves=}")
    return [str(d.date()) for d, s in expected.iterrows() if s["close"] - s["open"] != pd.Timedelta(minutes=390)]


def main():
    schedule = xc.get_calendar("XNYS", start="2025-01-01", end="2027-12-31").schedule
    half_days = check_calendar(schedule)
    inputs, days, stream, incomplete, missing = load_inputs(schedule)
    reference = ledger.pick(ledger.ledger_sma5(), "main")
    modes = {
        "24h_1m": replay_minute(days, stream, "24h"),
        "extended_1m": replay_minute(days, stream, "extended"),
        "extended_5m": replay_minute(days, stream, "extended", 5),
        "extended_60m": replay_minute(days, stream, "extended", 60),
        "regular_1m": replay_minute(days, stream, "regular"),
        "daily": replay_daily(days),
    }
    shifted_close = replay_daily(days, reported_close_shift=timedelta(hours=8))
    assert shifted_close.trades == modes["daily"].trades
    assert [row["date"] for row in shifted_close.previews] == [row["date"] for row in modes["daily"].previews]
    shifted_daily = compare(shifted_close, reference, "daily")
    comparisons = {mode: compare(mirror, reference, mode.split("_")[0]) for mode, mirror in modes.items()}
    for mode, rows in comparisons.items():
        base, sim = rows["research"], rows["mirror"]
        if mode == "regular_1m":
            assert sim["trades"] == base["trades"]
            assert all(row["reason"] != "원인 확인 필요" for row in rows["differences"])
        else:
            assert rows["exact_matches"] == base["trades"] == sim["trades"], (mode, rows["differences"])
            assert all(math.isclose(base[k], sim[k], abs_tol=TOL) for k in ("cum", "mdd")), mode

    original_days, _, _ = ledger.DAY.load_sessions(inputs)
    check_day = "2026-11-30"
    closes = original_days.loc[:"2026-11-25", "close"].tail(LENGTH)
    check = modes["24h_1m"].signals[check_day]
    assert math.isclose(check.prev, closes.iloc[-1], abs_tol=TOL)
    assert math.isclose(check.average, closes.mean(), abs_tol=TOL)
    for mirror in modes.values():
        assert mirror.signals[check_day] == check
        assert all(pd.Timestamp(trade.entry_ns, tz=ET).date() != date(2026, 11, 27) for trade in mirror.trades)
    after_half = []
    for day in original_days.loc[check_day:"2026-12-04"].index:
        sample = original_days.loc[original_days.index < day, "close"].tail(LENGTH)
        actual = modes["daily"].signals[str(day.date())]
        assert math.isclose(actual.prev, sample.iloc[-1], abs_tol=TOL)
        assert math.isclose(actual.average, sample.mean(), abs_tol=TOL)
        assert math.isclose(actual.tail, sample.iloc[1:].mean(), abs_tol=TOL)
        assert all(mirror.signals[str(day.date())] == actual for mirror in modes.values())
        after_half.append({"date": str(day.date()), "prev": actual.prev, "avg": actual.average, "tail": actual.tail})

    # DST 전환은 미국 금요일에서 월요일까지 같은 KST 시각을 재사용하지 않아야 한다.
    summer, winter = next_open(date(2026, 10, 29)), next_open(date(2026, 10, 30))
    assert (summer.astimezone(KST).strftime("%H:%M"), winter.astimezone(KST).strftime("%H:%M")) == ("22:30", "23:30")
    for mode, mirror in modes.items():
        dates = [row["date"] for row in mirror.previews]
        assert len(dates) == len(set(dates)) and "2026-11-27" not in dates, mode

    from pynescript.ast import parse

    parse(PINE.read_text(encoding="utf-8"))
    result = {
        "window_et": [str(START), str(END)], "length": LENGTH, "threshold_pct": 0, "one_way_cost_pct": 0,
        "inputs_sha12": ledger.manifest.sha12(inputs), "trade_comparison_tolerance": TOL,
        "comparisons": comparisons,
        "syntax": {"tool": f"pynescript {version('pynescript')}", "passed": True, "tradingview_runtime": "미확인"},
        "data_gaps": {"incomplete_regular_days": incomplete, "missing_auction_full_days": missing},
        "half_day_check": {"calendar_matches_xnys_2025_to_2027": half_days, "date": check_day,
                           "lookback_dates": closes.index.strftime("%Y-%m-%d").tolist(),
                           "mirror_prev": check.prev, "research_prev": float(closes.iloc[-1]),
                           "mirror_avg": check.average, "research_avg": float(closes.mean()),
                           "buy": modes["24h_1m"].signal(check), "following_five_sessions": after_half},
        "daily_reported_close_check": {"shift_hours": 8, "same_preview_dates": True, **shifted_daily},
        "chart_notes": {
            "24h_1m": "연구와 동일하게 SIP 우선 중복 첫 행을 사용하고 BOATS는 제외했다. 야간 계열에서도 신호는 정규장 자료만 쓴다.",
            "extended": "1·5·60분 대조는 같은 원시 1분봉을 사용한다. 상위 봉은 확정 때만 내부 봉을 처리하므로 알림 시각이 늦다.",
            "regular_1m": "경매 봉 없이 마지막 정규장 1분봉 종가로 청산한다. 차이는 위 표에 날짜별로 기록했다.",
            "daily": "확정 일봉의 자체 시가·종가 및 직전 일봉 스냅샷을 쓴다. 피드 마감 시각을 8시간 옮겨도 거래와 예고 대상 날짜가 같다. 공식 OHLC 대용으로 쓴 연구 가격은 실제 트레이딩뷰와 다를 수 있다.",
            "feed": "트레이딩뷰 일봉 요청은 원시 1분봉으로 모형화했다. 실제 제공 시각과 거래소별 OHLC는 트레이딩뷰에서 확인한다.",
        },
        "dst_check_kst": [summer.astimezone(KST).isoformat(), winter.astimezone(KST).isoformat()],
    }
    target = HERE / (PINE.stem + "_mirror.json")
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for mode, rows in comparisons.items():
        print(mode, rows["mirror"], f"matched={rows['exact_matches']}")
    print(f"Pine v6 syntax OK, {target.name}")


if __name__ == "__main__":
    main()
