"""Replay the Pine state bar by bar, compare the research ledger, and parse the Pine.

Run: py -B data/derived/analysis/raw_rescan_20261211/pine/verify/soxl_kimchi_gap_mirror.py
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
PINE = HERE.parent / "soxl_kimchi_gap.pine"
sys.path.insert(0, str(HERE.parents[1] / "verify"))
from three_rules import GAP, ledger_gap3, pick  # noqa: E402

ET = "America/New_York"
KST = "Asia/Seoul"
MINUTE = pd.Timedelta(minutes=1)
START = pd.Timestamp(GAP.MAIN_START, tz=ET)
OHLC = ["open", "close", "volume"]


def minute(stamp):
    return stamp.hour * 60 + stamp.minute


def is_half(day):
    return (day.month == 11 and day.weekday() == 4 and 23 <= day.day <= 29
            or (day.month, day.day) in ((7, 3), (12, 24)))


def read_bars(path):
    data = pd.read_parquet(path).rename(columns=str.lower)
    if "start" not in data:
        data.index = data.index.tz_convert(ET)
        if data.index.has_duplicates:
            raise ValueError(f"중복 분봉 {GAP.rel(path)}")
        return data[OHLC].sort_index()
    data = data.set_index("start")
    data.index = data.index.tz_convert(ET)
    minute_et = data.index.hour * 60 + data.index.minute
    # Replay(False) only uses SIP during 04:00–19:59. For the chart's overnight
    # bars, retain both venues and let SIP win when they share a timestamp.
    daytime = (240 <= minute_et) & (minute_et < 1200)
    data = data.loc[data.feed.eq("sip") | (data.feed.eq("boats") & ~daytime)]
    if data.reset_index().duplicated(["start", "feed"]).any():
        raise ValueError(f"같은 피드 안의 중복 분봉 {GAP.rel(path)}")
    data = data.sort_values("feed").sort_index(kind="stable")
    return data.loc[~data.index.duplicated(keep="last"), OHLC]


def load_bars(symbol, delta):
    shared = read_bars(GAP.SHARED / f"m1_{symbol}.parquet")
    original = read_bars(GAP.original_path(False, symbol))
    extra = read_bars(delta)
    extension_start = (pd.Timestamp(GAP.QUOTE_END) + pd.Timedelta(days=1)).date().isoformat()
    daytime = shared.between_time("04:00", "19:59")
    overnight = shared.between_time("20:00", "03:59")
    # Keep precisely the same feed and date precedence as Replay(False).
    base = pd.concat([original.between_time("04:00", "19:59").loc[:GAP.QUOTE_END],
                      daytime.loc[extension_start:], overnight]).sort_index()
    # SOXS' final delta also contains overnight SIP bars. Prefer the delta on overlap.
    extra = extra.loc[:GAP.END]
    result = pd.concat([base.loc[~base.index.isin(extra.index)], extra]).sort_index()
    if result.index.has_duplicates:
        raise ValueError(f"이어 붙인 분봉 중복 {symbol}")
    return result.loc[GAP.PREVIOUS:GAP.END]


def traded(close, volume):
    return volume > 0 and close > 0 and math.isfinite(close)


@dataclass
class Source:
    time: pd.Timestamp | None = None
    date: object = None
    final_close: float | None = None
    base_date: object = None
    base_close: float | None = None
    judge_date: object = None
    judge_close: float | None = None
    entry_date: object = None
    latest_close: float | None = None

    def update(self, stamp, close, volume, decision_min, entry_min):
        self.time = stamp
        day, hm = stamp.date(), minute(stamp)
        if 240 <= hm < 1200:
            if self.date != day:
                self.base_date, self.base_close = self.date, self.final_close
                self.date, self.final_close = day, None
                self.judge_date = self.judge_close = self.entry_date = self.latest_close = None
            if traded(close, volume):
                self.latest_close = close
                if hm == (779 if is_half(day) else 959):
                    self.final_close = close
                if hm == decision_min:
                    self.judge_date, self.judge_close = day, close
                if hm == entry_min:
                    self.entry_date = day


@dataclass
class Run:
    chart_date: object = None
    prior_chart_date: object = None
    handled_date: object = None
    blocked_date: object = None
    entry_price: float | None = None
    entry_time: pd.Timestamp | None = None
    planned_exit_bar: pd.Timestamp | None = None
    wins: int = 0
    sum_r: float = 0.0
    equity: float = 1.0
    peak: float = 1.0
    mdd: float = 0.0
    trades: list = field(default_factory=list)
    days: dict = field(default_factory=dict)

    def summary(self):
        return {"trades": len(self.trades), "cum": self.equity - 1, "mdd": self.mdd}


def mirror(soxs, soxl, *, session="23시간", interval=1, gap_pct=3.0,
           decision_min=539, exit_min=584, fee_pct=0.0, count_from=START):
    """For every SOXS close, advance the extended SOXL expression through that minute."""
    state = Run()
    if interval != 1 or session == "정규장":
        return state
    if session == "연장":
        soxs = soxs.between_time("04:00", "19:59")
    effective_start = max(count_from, soxs.index[0])
    remote = iter(soxl.between_time("04:00", "19:59").itertuples(name=None))
    source, pending = Source(), next(remote, None)
    entry_min = decision_min + 1
    fee = fee_pct / 100
    for stamp, open_, close, volume in soxs.itertuples(name=None):
        while pending is not None and pending[0] <= stamp:
            source.update(pending[0], pending[2], pending[3], decision_min, entry_min)
            pending = next(remote, None)
        day, hm = stamp.date(), minute(stamp)
        daytime = 240 <= hm < 1200
        if daytime and state.chart_date != day:
            state.prior_chart_date, state.chart_date = state.chart_date, day
        expected_base_date = state.prior_chart_date if state.chart_date == day else state.chart_date
        base_ok = (source.date == day and source.base_close is not None
                   and (expected_base_date is None or source.base_date == expected_base_date))
        gap = (source.judge_close / source.base_close - 1
               if base_ok and source.judge_date == day else None)
        qualified = gap is not None and gap > 0 and gap >= gap_pct / 100 - 1e-12

        if state.entry_price is not None and stamp >= state.planned_exit_bar:
            scheduled = stamp == state.planned_exit_bar
            if (scheduled and traded(close, volume)) or (not scheduled and traded(open_, volume)):
                exit_px = close if scheduled else open_
                exit_time = stamp + MINUTE if scheduled else stamp
                ret = exit_px * (1 - fee) / (state.entry_price * (1 + fee)) - 1
                state.trades.append(dict(entry_ns=state.entry_time.value, exit_ns=exit_time.value,
                                         entry_px=state.entry_price, exit_px=exit_px, ret=ret,
                                         reason="시간 청산" if scheduled else "다음 봉 시가"))
                state.wins += ret > 0
                state.sum_r += ret
                state.equity *= 1 + ret
                state.peak = max(state.peak, state.equity)
                state.mdd = min(state.mdd, state.equity / state.peak - 1)
                state.entry_price = state.planned_exit_bar = state.entry_time = None

        if hm == decision_min and stamp >= effective_start and qualified and source.time == stamp:
            event = state.days.setdefault(day.isoformat(), {})
            if state.entry_price is not None:
                state.blocked_date = day
                event["skipped"] = "보유 중"
            else:
                event["preview"] = (stamp + MINUTE).isoformat()

        if daytime and hm >= entry_min and state.handled_date != day:
            state.handled_date = day
            event = state.days.setdefault(day.isoformat(), {})
            event.update(base_date=source.base_date.isoformat() if base_ok else None,
                         base_close=source.base_close if base_ok else None,
                         decision_close=source.judge_close if source.judge_date == day else None,
                         gap=gap, qualified=qualified)
            intended_entry_bar = stamp - (hm - entry_min) * MINUTE
            if state.blocked_date != day and qualified and intended_entry_bar >= effective_start:
                if (hm != entry_min or not traded(close, volume) or source.entry_date != day
                        or source.time != stamp or state.entry_price is not None):
                    event["skipped"] = "보유 중" if state.entry_price is not None else "진입 분봉 누락"
                else:
                    state.entry_price = close
                    state.entry_time = stamp + MINUTE
                    state.planned_exit_bar = stamp + (exit_min - entry_min) * MINUTE
    return state


def at(day, hm):
    return pd.Timestamp(f"{day} {hm}", tz=ET)


def date_at(ns):
    return pd.Timestamp(ns, tz=ET).date().isoformat()


def has_bar(bars, stamp):
    return stamp in bars.index and traded(bars.at[stamp, "close"], bars.at[stamp, "volume"])


def compare(run, research, soxs, soxl):
    expected = {date_at(row["entry_ns"]): row for row in research.to_dict("records")}
    actual = {date_at(row["entry_ns"]): row for row in run.trades}
    matches, differences, future_filter = [], [], []
    for day in sorted(expected.keys() | actual.keys()):
        ref, got = expected.get(day), actual.get(day)
        missing = [symbol for symbol, frame in (("SOXS", soxs), ("SOXL", soxl))
                   if not has_bar(frame, at(day, "09:44"))]
        if got is not None and missing:
            future_filter.append({"date": day, "missing_symbols": missing})
        if ref is not None and got is not None and (
                ref["entry_ns"] == got["entry_ns"] and ref["exit_ns"] == got["exit_ns"]
                and abs(ref["entry_px"] - got["entry_px"]) <= 1e-9
                and abs(ref["ret"] - got["ret"]) <= 1e-9):
            matches.append({"date": day, **got, "return_error": abs(ref["ret"] - got["ret"])})
        else:
            reason = ("연구의 SOXS·SOXL 09:44 봉 필터는 진입 때 알 수 없는 조건"
                      if got is not None and ref is None and missing else "미해결")
            differences.append(dict(date=day, reason=reason, missing_0944=missing,
                                    research=ref, mirror=got, day_state=run.days.get(day)))
    return matches, differences, future_filter


def near_threshold(run, soxl):
    # Use the cache's unadjusted-as-quoted Yahoo daily close for the alternative
    # regular-session close. Also show the auction-minute proxy as an independent check.
    path = GAP.ORIG / "cache/soxl_1d_yf_ohlc_20100101_20261029.csv"
    daily = pd.read_csv(path, index_col="Date")["Close"]
    rows = []
    for day, event in run.days.items():
        gap = event["gap"]
        if not GAP.MAIN_START <= day <= GAP.END or gap is None or abs(gap - .03) > .003:
            continue
        previous = event["base_date"]
        if previous not in daily:
            raise ValueError(f"문턱 근처 공식 일봉 기준가를 확인할 수 없음: {previous}")
        official = float(daily.loc[previous])
        official_gap = event["decision_close"] / official - 1
        close_clock = "13:00" if is_half(pd.Timestamp(previous).date()) else "16:00"
        auction_bar = at(previous, close_clock)
        auction_open = float(soxl.at[auction_bar, "open"]) if has_bar(soxl, auction_bar) else None
        official_qualified = official_gap >= .03 - 1e-12
        rows.append(dict(date=day, **event, daily_close=official, daily_gap=official_gap,
                         daily_qualified=official_qualified, changed=event["qualified"] != official_qualified,
                         auction_minute_open_proxy=auction_open))
    return {"threshold_band_pp": 0.3, "daily_close_source": GAP.rel(path), "rows": rows}


def check_missing_bars(soxs, soxl, research_run):
    day = "2026-11-30"
    reduce = slice("2026-11-25", "2026-12-01")
    host, source = soxs.loc[reduce], soxl.loc[reduce]
    result = {}
    for hm in ("08:59", "09:00", "09:44"):
        stamp = at(day, hm)
        assert has_bar(host, stamp) and has_bar(source, stamp)
        for own, other, symbol in ((host, source, "SOXS"), (source, host, "SOXL")):
            removed = own.drop(stamp)
            run = mirror(removed, other) if symbol == "SOXS" else mirror(other, removed)
            event = run.days[day]
            trade = next((t for t in run.trades if date_at(t["entry_ns"]) == day), None)
            probe = {"preview": "preview" in event, "skipped": event.get("skipped"), "trade": trade}
            result[f"{symbol} {hm}"] = probe
            if hm == "09:00" or (hm == "08:59" and symbol == "SOXL"):
                assert trade is None
            else:
                expected = next(t for t in research_run.trades if date_at(t["entry_ns"]) == day)
                if hm == "09:44" and symbol == "SOXS":
                    fallback = at(day, "09:45")
                    assert trade["exit_ns"] == fallback.value and trade["exit_px"] == host.at[fallback, "open"]
                    assert trade["reason"] == "다음 봉 시가"
                else:
                    assert trade == expected
            if hm == "08:59":
                assert not probe["preview"]
    missing_final = mirror(host, source.drop(at("2026-11-27", "12:59")))
    missing_day = mirror(host, source.drop(source.loc["2026-11-27"].index))
    for key, run in (("SOXL 반일장 12:59", missing_final), ("SOXL 반일장 전체", missing_day)):
        assert run.days[day]["base_close"] is None
        result[key] = {"2026-11-30": run.days[day]}
    empty_entry = source.copy()
    empty_entry.at[at(day, "09:00"), "volume"] = 0
    zero = mirror(host, empty_entry)
    assert zero.days[day]["skipped"] == "진입 분봉 누락"
    result["SOXL 09:00 거래량 0"] = {"2026-11-30": zero.days[day]}
    return result


def main():
    soxs = load_bars("SOXS", GAP.DELTA_SOXS)
    soxl = load_bars("SOXL", GAP.DELTA_SOXL)
    research = pick(ledger_gap3(), "main")
    run = mirror(soxs, soxl)
    matched, different, future_filter = compare(run, research, soxs, soxl)
    eq = (1 + research.ret).cumprod()
    research_summary = {"trades": len(research), "cum": float(eq.iloc[-1] - 1),
                        "mdd": GAP.drawdown(eq.to_numpy())}
    half = run.days["2026-11-30"]
    assert half["base_date"] == "2026-11-27" and half["base_close"] == soxl.at[at("2026-11-27", "12:59"), "close"]
    assert any(date_at(trade["entry_ns"]) == "2026-11-27" for trade in run.trades)
    extended = mirror(soxs, soxl, session="연장")
    assert extended.trades == run.trades
    disabled = {"정규장": mirror(soxs, soxl, session="정규장"), "5분봉": mirror(soxs, soxl, interval=5)}
    assert all(not state.trades and not state.days for state in disabled.values())
    near = near_threshold(run, soxl)
    missing = check_missing_bars(soxs, soxl, run)
    kst = {day: [at(day, hm).tz_convert(KST).strftime("%H:%M") for hm in ("09:00", "09:01", "09:45")]
           for day in ("2026-09-04", "2026-11-30")}
    assert list(kst.values()) == [["22:00", "22:01", "22:45"], ["23:00", "23:01", "23:45"]]

    from pynescript.ast import parse

    parse(PINE.read_text(encoding="utf-8"))
    summary = {
        "window": [GAP.MAIN_START, GAP.END], "fee_per_side_pct": 0,
        "inputs": "04:00–19:59 ET는 Replay(False)와 같은 SIP 이어붙이기. SOXS 차트에 가용 야간 봉 추가(SIP 우선).",
        "mirror": run.summary(), "research": research_summary,
        "matched_trades": len(matched), "matched_ledger": matched,
        "max_abs_return_diff": max((row["return_error"] for row in matched), default=None),
        "differences": different, "trades_excluded_by_future_0944_filter": future_filter,
        "near_threshold": near,
        "half_day": {"date": "2026-11-27", "last_regular_bar_et": "12:59", "traded": True,
                     "next_date": "2026-11-30", "next_date_state": half},
        "synthetic_missing_bar_checks": missing,
        "kst_times_preview_buy_sell": kst,
        "chart_checks": {"23시간": run.summary(), "연장": extended.summary(),
                         "정규장": {**disabled["정규장"].summary(), "warning": "연장 시간 또는 23시간으로 바꾸세요"},
                         "5분봉": {**disabled["5분봉"].summary(), "warning": "1분봉에서 쓰세요"}},
        "syntax": {"parser": "pynescript.ast.parse", "version": version("pynescript"), "status": "passed",
                   "tradingview_compiler": "미실행"},
        "live_difference": "Pine은 SOXS 봉 마감에서 SOXL의 같은 분을 읽는다. 서로 다른 실시간 피드의 지연·정정은 미러 범위 밖이다.",
    }
    HERE.joinpath("soxl_kimchi_gap_mirror.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("mirror", "research", "matched_trades", "differences", "syntax")},
                     ensure_ascii=False, indent=2))
    if any(row["reason"] == "미해결" for row in different):
        raise SystemExit("연구 원장과 미해결 차이가 있습니다.")
    if not different:
        assert run.summary()["trades"] == research_summary["trades"]
        assert math.isclose(run.summary()["cum"], research_summary["cum"], rel_tol=0, abs_tol=1e-9)
        assert math.isclose(run.summary()["mdd"], research_summary["mdd"], rel_tol=0, abs_tol=1e-9)


if __name__ == "__main__":
    main()
