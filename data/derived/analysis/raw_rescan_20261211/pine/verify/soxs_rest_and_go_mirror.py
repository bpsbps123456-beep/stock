"""Replay the Pine state machine one minute at a time and compare it to the B50 ledger.

Run with py -B from the repository root. Outputs only this indicator's mirror JSON.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import cache
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from zoneinfo import ZoneInfo

# Keep the imported research engine's Numba cache outside the shared OneDrive.
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "gbrc_pine_c_numba"))

import exchange_calendars as xc
import numpy as np
import pandas as pd
from pynescript.ast import parse

HERE = Path(__file__).resolve().parent
PINE = HERE.parent / "soxs_rest_and_go.pine"
OUT = Path(__file__).with_suffix(".json")
sys.path.insert(0, str(HERE.parents[1] / "verify"))
import three_rules as ledger

ET = ZoneInfo("America/New_York")
KST = ZoneInfo("Asia/Seoul")
MINUTE = ledger.MIN
GAP = 30 * MINUTE
FILL = 5 * MINUTE
TOUCH = 1.0002


@dataclass
class Bucket:
    start: int | None = None
    first_open: float = 0.0
    max_high: float = 0.0
    min_low: float = 0.0
    last_close: float = 0.0
    last_start: int | None = None
    last_end: int | None = None
    green_run: int = 0
    rise5: float | None = None
    closes: deque = field(default_factory=deque)

    def finish(self, width):
        if self.last_start is None or self.start - self.last_start > GAP:
            self.green_run = 0
            self.closes.clear()
        self.green_run = self.green_run + 1 if self.last_close - self.first_open > 0 else 0
        self.rise5 = self.last_close / self.closes.popleft() - 1.0 if len(self.closes) == 5 else None
        self.closes.append(self.last_close)
        self.last_start, self.last_end = self.start, self.start + width
        self.start = None

    def feed(self, ts, width, o, h, low, c):
        next_start = ts // width * width
        if self.start is not None and self.start != next_start:
            self.finish(width)
        if self.start is None:
            self.start, self.first_open, self.max_high, self.min_low = next_start, o, h, low
        else:
            self.max_high, self.min_low = max(self.max_high, h), min(self.min_low, low)
        self.last_close = c
        if ts + MINUTE >= next_start + width:
            self.finish(width)

    def fresh(self, ts):
        return self.last_end is not None and self.last_end <= ts and ts - self.last_end <= GAP


@dataclass(frozen=True)
class Trade:
    entry_ns: int
    exit_ns: int
    entry_px: float
    ret: float
    kind: int


def local(ts, zone):
    return datetime.fromtimestamp(ts // 1_000_000_000, tz=zone)


def half_day(day):
    return (day.month == 11 and day.weekday() == 4 and 23 <= day.day <= 29
            or (day.month, day.day) in {(12, 24), (7, 3)})


def close_days(source):
    declaration = source.split("holidays = array.from(", 1)[1].split(")", 1)[0]
    return frozenset(map(int, re.findall(r"\b\d{8}\b", declaration)))


@cache
def daily_close(day, holidays):
    if not 2025 <= day.year <= 2027 or day.weekday() >= 5 or int(day.strftime("%Y%m%d")) in holidays:
        return None
    close = datetime(day.year, day.month, day.day, 13 if half_day(day) else 16, tzinfo=ET)
    return int(close.timestamp()) * 1_000_000_000


def deadline_for(ts, count, holidays):
    date = local(ts, ET).date()
    for offset in range(14):
        close = daily_close(date + timedelta(days=offset), holidays)
        if close is not None and close > ts:
            count -= 1
            if count == 0:
                return close
    return None


def allowed(ts):
    return 8 <= local(ts, KST).hour < 24


def minute_frame(corrected):
    sim = ledger.SIM
    base = pd.read_parquet(sim.SOXS).sort_values("start").reset_index(drop=True)
    delta = pd.read_parquet(sim.DELTA).sort_values("start").reset_index(drop=True)
    assert base.start.is_unique and delta.start.is_unique and base.start.iloc[-1] < delta.start.iloc[0]
    frame = pd.concat([base, delta], ignore_index=True)
    frame["ns"] = frame.start.dt.as_unit("ns").astype("int64")
    frame["enter"] = True
    if corrected:
        # Engine load_1m adjusts the original cache only. It can skip exactly one 04:00 bar.
        engine = sim.E.load_1m("SOXS")
        assert np.array_equal(frame.ns.iloc[:len(base)], engine["ns"])
        frame.loc[:len(base) - 1, ["open", "high", "low", "close", "enter"]] = pd.DataFrame({
            "open": engine["o"], "high": engine["h"], "low": engine["l"],
            "close": engine["c"], "enter": engine["enter"],
        })
    return frame


def replay(frame, holidays, deadline_count=2, cost=0.0, stop=0.0):
    two, three = Bucket(), Bucket()
    red_run = 0
    ready_at = 0
    previous_time = previous_close = None
    pending_at = None
    entry_time = entry_px = target_px = deadline_at = None
    start_at = max(int(frame.ns.iloc[0]), ledger.stamp("2026-07-01"))
    trades = []
    events = Counter()
    columns = ["ns", "open", "high", "low", "close", "enter"]
    for time, o, h, low, c, can_enter in frame[columns].itertuples(index=False, name=None):
        t = time + MINUTE
        exit_px = exit_at = None
        target_hit = stop_hit = False

        # 1. Deadline settlement. Use the first bar after a gap to find the previous close.
        if entry_px is not None and time >= deadline_at:
            exit_px = o if time == deadline_at else previous_close
            exit_at = deadline_at
            events["auction_open" if time == deadline_at else "auction_previous_close"] += 1

        # 2. First actual entry bar. For the corrected replay, skip the engine's one blocked bar.
        if pending_at is not None:
            if time >= pending_at + FILL or can_enter:
                next_deadline = (deadline_for(time, deadline_count, holidays)
                                 if time < pending_at + FILL and allowed(time) else None)
                if next_deadline is not None:
                    entry_time, entry_px = time, o
                    target_px, deadline_at = entry_px * 1.02, next_deadline
                else:
                    events["expired" if time >= pending_at + FILL else "entry_rejected"] += 1
                pending_at = None
            elif previous_time is not None and previous_time >= pending_at:
                pending_at = None

        # 3. When both levels trade in one bar, the stop has priority.
        if entry_px is not None and time < deadline_at:
            if stop and low <= entry_px * (1 - stop):
                exit_px, exit_at, stop_hit = min(o, entry_px * (1 - stop)), t, True
            elif h - target_px * TOUCH >= 0:
                exit_px, exit_at, target_hit = target_px, t, True
        if exit_px is not None:
            r = exit_px * (1 - cost) / (entry_px * (1 + cost)) - 1.0
            trades.append(Trade(entry_time, exit_at, entry_px, r, 2 if stop_hit else int(target_hit)))
            ready_at = exit_at + (0 if target_hit or stop_hit else 1)
            entry_px = None

        # 4. Signal from the same current and completed bucket state as Pine.
        two.feed(time, 2 * MINUTE, o, h, low, c)
        three.feed(time, 3 * MINUTE, o, h, low, c)
        rise5 = two.rise5 if two.fresh(t) else None
        green_run = three.green_run if three.fresh(t) else 0
        prev_red = 0 if previous_time is None or time - previous_time > GAP else red_run
        red_run = prev_red + 1 if c - o < 0 else 0
        raw_signal = prev_red < 2 <= red_run and rise5 is not None and rise5 - 0.005 >= 0 and green_run >= 5
        if raw_signal and t >= start_at:
            latest_entry = t + FILL - MINUTE
            possible = (allowed(t) or allowed(latest_entry)) and deadline_for(t, deadline_count, holidays) is not None
            if entry_px is not None or t < ready_at or not possible:
                events["skipped_at_trigger"] += 1
            else:
                pending_at = t
        previous_time, previous_close = time, c
    return trades, dict(events)


def summary(trades):
    equity = peak = 1.0
    mdd = 0.0
    for t in trades:
        equity *= 1.0 + t.ret
        peak = max(peak, equity)
        mdd = min(mdd, equity / peak - 1.0)
    return dict(trades=len(trades), cumulative=equity - 1.0, max_drawdown=mdd,
                target_exits=sum(t.kind == 1 for t in trades), deadline_exits=sum(t.kind == 0 for t in trades))


def time_checks(trades):
    by_hour = Counter(local(t.entry_ns, KST).hour for t in trades)
    # Research counts the starting time of the minute that touched the target.
    night_targets = [t.exit_ns - MINUTE for t in trades if t.kind == 1 and local(t.exit_ns - MINUTE, KST).hour < 8]
    return {
        "entry_hours_kst": {f"{hour:02d}:00": by_hour[hour] for hour in range(8, 24)},
        "target_hits_kst_00_08": len(night_targets),
        "target_hit_bars_kst_00_08": [local(ts, KST).isoformat() for ts in night_targets],
        "entry_sessions_et": dict(Counter(ledger.session(t.entry_ns) for t in trades)),
    }


def trade_json(trade):
    if trade is None:
        return None
    return {
        "entry_et": local(trade.entry_ns, ET).isoformat(), "entry_kst": local(trade.entry_ns, KST).isoformat(),
        "exit_et": local(trade.exit_ns, ET).isoformat(), "exit_kst": local(trade.exit_ns, KST).isoformat(),
        "entry_price": trade.entry_px, "return": trade.ret, "exit_reason": ("기한", "목표", "손절")[trade.kind],
    }


def compare(reference, mirror, reason):
    ref = {t.entry_ns: t for t in reference}
    got = {t.entry_ns: t for t in mirror}
    assert len(ref) == len(reference) and len(got) == len(mirror)
    matched = 0
    differences = []
    for key in sorted(ref.keys() | got.keys()):
        a, b = ref.get(key), got.get(key)
        if (a is not None and b is not None and a.exit_ns == b.exit_ns and a.kind == b.kind
                and abs(a.entry_px - b.entry_px) <= 1e-9 and abs(a.ret - b.ret) <= 1e-9):
            matched += 1
        else:
            differences.append({
                "entry_date_et": local(key, ET).date().isoformat(),
                "research": trade_json(a), "mirror": trade_json(b), "reason": reason,
            })
    return {
        "matched_trades": matched, "changed_dates_et": sorted({d["entry_date_et"] for d in differences}),
        "differences": differences,
    }


def explain_target_timing(comparison, corrected_frame, raw_frame):
    corrected_high = corrected_frame.set_index("ns")["high"]
    raw_high = raw_frame.set_index("ns")["high"]
    for diff in comparison["differences"]:
        a, b = diff["research"], diff["mirror"]
        if a is None or b is None or a["exit_reason"] != "목표" or b["exit_reason"] != "목표":
            continue
        raw_hit = pd.Timestamp(b["exit_et"]).value - MINUTE
        target = b["entry_price"] * 1.02
        touch = target * TOUCH
        before, after = raw_high[raw_hit], corrected_high[raw_hit]
        if not before >= touch > after:
            continue
        diff["reason"] = "보정 전 04:00 SIP 봉 고가는 목표 체결 문턱을 넘었고, 보정 후 고가는 미달해 다음 봉에서 체결된다."
        diff["price_check"] = {
            "bar_start_et": local(raw_hit, ET).isoformat(), "raw_high": before, "corrected_high": after,
            "target": target, "touch_threshold": touch,
        }


def check_calendar(holidays):
    starting = ledger.stamp("2026-11-25 16:00")
    assert deadline_for(starting, 1, holidays) == ledger.stamp("2026-11-27 13:00")
    assert deadline_for(starting, 2, holidays) == ledger.stamp("2026-11-30 16:00")
    schedule = xc.get_calendar("XNYS", start="2025-01-01", end="2027-12-31").schedule
    all_days = pd.date_range("2025-01-01", "2027-12-31")
    mirror = [c for day in all_days if (c := daily_close(day.date(), holidays)) is not None]
    assert mirror == schedule.close.dt.as_unit("ns").astype("int64").tolist()
    return [
        date.date().isoformat()
        for date in schedule.index[(schedule.close - schedule.open).dt.total_seconds() == 3.5 * 3600]
    ]


def check_bucket():
    bucket = Bucket()
    width = 2 * MINUTE
    bucket.feed(0, width, 100, 103, 98, 101)
    assert not bucket.fresh(MINUTE)
    bucket.feed(2 * MINUTE, width, 101, 104, 100, 102)
    assert bucket.last_end == 2 * MINUTE and bucket.green_run == 1
    bucket.feed(3 * MINUTE, width, 102, 105, 101, 103)
    assert bucket.last_end == 4 * MINUTE and bucket.green_run == 2
    assert bucket.fresh(34 * MINUTE) and not bucket.fresh(35 * MINUTE)
    bucket.feed(34 * MINUTE, width, 110, 110, 110, 110)
    bucket.feed(35 * MINUTE, width, 110, 112, 109, 111)
    assert bucket.green_run == 1 and bucket.rise5 is None and list(bucket.closes) == [111]


def check_replay(holidays):
    base = ledger.stamp("2026-11-25 09:30")
    deadline = ledger.stamp("2026-11-27 13:00")
    green = [(base + i * MINUTE, 100 + i, 101 + i, 100 + i, 101 + i, True) for i in range(15)]
    red = [(base + i * MINUTE, 116, 116, 115, 115, True) for i in (15, 16)]
    tail = [(base + 17 * MINUTE, 115, 116, 114, 115, True),
            (deadline - MINUTE, 112, 113, 110, 111, True)]
    columns = ["ns", "open", "high", "low", "close", "enter"]

    # A high above the target at the scheduled close cannot trigger a target exit.
    exact, _ = replay(pd.DataFrame(green + red + tail + [(deadline, 112, 130, 111, 129, True)],
                                   columns=columns), holidays)
    gap, events = replay(pd.DataFrame(green + red + tail + [(deadline + 3 * MINUTE, 112, 130, 111, 129, True)],
                                      columns=columns), holidays)
    assert exact == [Trade(base + 17 * MINUTE, deadline, 115, 112 / 115 - 1, 0)]
    assert gap == [Trade(base + 17 * MINUTE, deadline, 115, 111 / 115 - 1, 0)]
    assert events["auction_previous_close"] == 1

    both = [(base + 17 * MINUTE, 115, 119, 100, 115, True)]
    gap_down = [tail[0], (base + 18 * MINUTE, 102, 105, 99, 104, True)]
    for bars, price in ((both, 115 * .95), (gap_down, 102)):
        result, _ = replay(pd.DataFrame(green + red + bars, columns=columns), holidays, stop=.05)
        assert result == [Trade(base + 17 * MINUTE, bars[-1][0] + MINUTE, 115, price / 115 - 1, 2)]

    last_eligible = base + 21 * MINUTE
    for start, should_enter in ((last_eligible, True), (last_eligible + MINUTE, False)):
        target_on_entry = [(start, 115, 119, 115, 116, True)]
        result, _ = replay(pd.DataFrame(green + red + target_on_entry, columns=columns), holidays)
        if should_enter:
            assert result == [Trade(start, start + MINUTE, 115, 115 * 1.02 / 115 - 1, 1)]
        else:
            assert result == []


def main():
    source = PINE.read_text(encoding="utf-8")
    holidays = close_days(source)
    half_days = check_calendar(holidays)
    check_bucket()
    check_replay(holidays)
    ref_frame = ledger.pick(ledger.ledger_b50(ledger.SIM.Research()), "main")
    reference = [Trade(*row) for row in ref_frame.itertuples(index=False, name=None)]
    corrected_frame = minute_frame(corrected=True)
    corrected, corrected_events = replay(corrected_frame, holidays)
    raw_frame = minute_frame(corrected=False)
    raw, raw_events = replay(raw_frame, holidays)
    matched_corrected = compare(reference, corrected, "SIP 보정 적용 후에도 연구 원장과 다름")
    matched_raw = compare(reference, raw, "TV 방식에는 04:00 SIP 첫 봉의 보정·진입 제한이 없어 바뀐 거래")
    explain_target_timing(matched_raw, corrected_frame, raw_frame)
    expected_count, expected_cumulative = ledger.EXPECT["b50"]
    assert len(reference) == expected_count and abs(summary(reference)["cumulative"] - expected_cumulative) <= 1e-9
    assert len(corrected) == len(reference) == matched_corrected["matched_trades"], matched_corrected
    assert abs(summary(corrected)["cumulative"] - expected_cumulative) <= 1e-9

    # Same raw feed filtered to match available session choices. Non-1m exits before the replay.
    local_time = raw_frame.start.dt.tz_convert(ET)
    hm = local_time.dt.hour * 60 + local_time.dt.minute
    regular_end = np.where(local_time.dt.date.map(half_day), 780, 960)
    regular, regular_events = replay(raw_frame[(hm >= 570) & (hm < regular_end)], holidays)
    extended, _ = replay(raw_frame[(hm >= 240) & (hm < 1200)], holidays)

    parse(source)
    out = {
        "window": {"start_et": "2026-07-01 00:00", "last_date_et": "2026-12-10", "one_way_cost_pct": 0},
        "research_ledger": summary(reference),
        "mirror_sip_corrected": summary(corrected) | matched_corrected | {"events": corrected_events},
        "mirror_raw_pine_way": summary(raw) | matched_raw | {"events": raw_events},
        "time_checks": {"research": time_checks(reference), "corrected": time_checks(corrected), "raw": time_checks(raw)},
        "syntax": {"pynescript_ast_parse": "passed", "tradingview_editor_compile": "별도 확인"},
        "chart_settings": {
            "23시간": "연구 SIP·BOATS 1분봉을 시간 순으로 모두 공급. TV 차트의 별도 데이터는 대조하지 않음.",
            "연장_04_20": summary(extended) | {"note": "야간 봉을 빼고 재생. TV 참고 행에 야간 봉 미확인."},
            "정규장만": summary(regular) | {"events": regular_events, "note": "정규장 1분봉만 재생. 기한 청산이 생기면 경매 봉 대신 직전 종가 사용."},
            "다른_분봉": "Pine의 timeframe.isminutes 및 multiplier == 1 조건이 맞지 않아 신호·진입·청산 없음.",
            "반일장": {"dates_et": half_days, "close_et": "13:00", "check": "2025~2027 XNYS 전 거래일 종가 시각 일치"},
            "시간대": "거래일·종가 판정은 ET, 진입 허용 및 표·알림은 KST. 차트 시간대 설정에 독립.",
        },
        "synthetic_checks": ["빈 분 묶음·30분 경계", "반일장 경매 봉 및 직전 종가 대체", "5분 미만 체결·진입 봉 목표"],
        "known_differences": [
            "TV 봉 자체의 OHLC·거래 유무·장 연장 범위는 연구 자료와 다를 수 있다.",
            "예고는 신호 시각이 한국 진입 시간 안일 때만 보낸다. 다음 실제 봉의 시각이 범위 밖이면 진입하지 않는다.",
            "경매 봉이 없는 경우 직전 종가로 표시하되 다음 봉이 확정돼야 경매 청산을 장부에 올린다.",
            "과거 데이터가 이르면 집계 시작에서 빈 자리로 시작하고, 입력일보다 차트가 늦으면 첫 봉부터 계산한다.",
        ],
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("research_ledger", "mirror_sip_corrected", "mirror_raw_pine_way")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
