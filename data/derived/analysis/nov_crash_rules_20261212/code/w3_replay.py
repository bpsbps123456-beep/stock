"""갭·RSI 기본 규칙 원장을 다시 만들고 사전 등록 구간별로 집계한다."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

STUDY = Path(__file__).resolve().parents[1]
CANDS = STUDY.parent / "raw_rescan_20261211" / "cands"
RESULTS = STUDY / "results"
ROOT = STUDY.parents[3]
sys.path[:0] = [str(ROOT), str(CANDS / "p2_gap_code"), str(CANDS / "p2_rsi_code")]

import retest as gap
import rescan as rsi
import signals
from gbrc import manifest

ET, KST = signals.ET, signals.KST
CRASH = pd.Timestamp("2026-10-29 16:00")
RECENT = pd.Timestamp("2026-11-20 16:00")
MAIN = pd.Timestamp("2026-07-01")
END = pd.Timestamp("2026-12-10 20:00")
REBOUND_END = pd.Timestamp("2026-12-09 20:00")
COSTS = (0.001, 0.0025)
NAMES = {
    "soxl-pre-gap3-soxs-0945": "프리장에 속지마 SOXS 가자",
    "soxl-pre-gap3-soxs-0959": "SOXL 프리장 +3% 뒤 SOXS 09:59 청산",
    "soxl-pre-gap5-soxs-0959": "SOXL 프리장 +5% 뒤 SOXS 09:59 청산",
    "sox-premarket-gap-sign-fade": "SOXL 프리장 갭의 반대 ETF 매수",
    "soxs-premarket-gap-fade": "SOXL 프리장 +5% 뒤 SOXS 09:59 청산(호가 연구)",
    "soxl-day-rsi80-rebound": "SOXL 주간거래 RSI80 돌파 뒤 눌림 매수",
    "sox-rsi70-fade-1m": "정규장 1분 RSI70 돌파 뒤 반대 ETF 매수",
    "sox-rsi70-fade-5m": "정규장 5분 RSI70 돌파 뒤 반대 ETF 매수",
    "soxl-soxs-rsi70-fade": "SOXL·SOXS 정규장 1분 RSI70 돌파 뒤 반대 ETF 매수",
}
LEDGER_COLUMNS = (
    "entry_et", "entry_kst", "exit_et", "exit_kst", "entry_px",
    "exit_px", "ret", "entry_session", "exit_reason",
)
DUPLICATES = (
    ("soxl-pre-gap5-soxs-0959", "soxs-premarket-gap-fade"),
    ("sox-rsi70-fade-1m", "soxl-soxs-rsi70-fade"),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_inputs():
    # The existing manifests already pin both SOXL/SOXS 12/10 deltas.
    for key in ("soxl-pre-gap3-soxs-0945", "sox-premarket-gap-sign-fade",
                "soxl-day-rsi80-rebound", "sox-rsi70-fade-1m", "sox-rsi70-fade-5m"):
        manifest.verify(CANDS / key / "inputs_manifest.json")
    return sorted({p.relative_to(ROOT).as_posix() for p in (
        *signals.BAR_FILES.values(), gap.DELTA_SOXL, gap.DELTA_SOXS,
        *(gap.original_path(side, symbol) for side in (False, True) for symbol in gap.SYMBOLS),
        *(CANDS / key / "results/result.json" for key in NAMES),
    )})


def gap_ledgers():
    replays = {two_sided: gap.Replay(two_sided) for two_sided in (False, True)}
    for key, candidate in gap.CANDIDATES.items():
        config = candidate.setting
        frame, _ = replays[config.two_sided].trades(config)
        trades = [
            signals.Trade(
                pd.Timestamp(f"{day.date()} {config.decide}"),
                pd.Timestamp(f"{day.date()} {config.entry}"),
                pd.Timestamp(f"{day.date()} {config.exit}"),
                row.symbol, row.entry, row.exit, "time",
            )
            for day, row in frame.iterrows()
        ]
        notes = ["08:59 ET 봉 종가로 판단하고 09:00 ET 봉 종가(09:01)에 진입한다."]
        if config.two_sided:
            notes.append(
                "단계 2와 같은 원 캐시에서 7/15 SOXS 판단 직전 가격이 비어 있어 기존 엔진은 "
                "그날을 건너뛴다. 113건 +59.91%를 재현했다. a1 감사는 유효한 09:00·09:44 "
                "체결봉을 사용해 같은 날 SOXS 41.11→43.35 거래를 포함했고 114건 +68.63%였다. "
                "7/15는 C·R 구간 밖이다."
            )
        yield key, trades, END, notes


def regular_delta(path, calendar):
    frame = pd.read_parquet(path)
    if "start" in frame:
        frame = frame.set_index("start")
    frame.index = frame.index.tz_convert(ET).tz_localize(None)
    session = END.normalize()
    start = calendar.session_open(session).tz_convert(ET).tz_localize(None)
    close = calendar.session_close(session).tz_convert(ET).tz_localize(None)
    frame = frame.rename(columns=str.lower)[signals.OHLC]
    day = frame.loc[(frame.index >= start) & (frame.index < close)]
    if not day.index.equals(pd.date_range(start, close, freq="min", inclusive="left")):
        raise ValueError(f"12/10 정규장 분봉 불완전: {path.relative_to(ROOT)}")
    return day


def rsi_ledgers():
    days = signals.schedule()
    bars = {ticker: signals.load_minutes(ticker) for ticker in signals.TICKERS}
    config = rsi.REBOUND_BASE
    regime = signals.rebound_regime(bars["SOXL"], days, config["rsi"])
    trades, _ = signals.rebound_trades(bars["SOXL"], days, config, regime)
    yield "soxl-day-rsi80-rebound", trades, REBOUND_END, [
        "12/10 SOXL 캐시는 04:00 ET에 시작한다. 직전 20:00~04:00 ET RSI80 "
        "판단용 SOXL 분봉이 기존 캐시에 없어 12/9 20:00 ET까지 평가했다."
    ]

    calendar = signals.xcals.get_calendar("XNYS")
    deltas = {"SOXL": gap.DELTA_SOXL, "SOXS": gap.DELTA_SOXS}
    quotes = {
        symbol: pd.concat((signals.regular_minutes(bars[symbol], days), regular_delta(path, calendar)))
        for symbol, path in deltas.items()
    }
    config = rsi.FADE_BASE
    runs = {}
    for key, step in rsi.CANDIDATES.items():
        if step == 0:
            continue
        if step not in runs:
            values = {symbol: signals.fade_rsi(frame, step) for symbol, frame in quotes.items()}
            crossings = signals.fade_signals(values, config)
            runs[step], _ = signals.fade_trades(quotes, crossings, config, step)
        extension = [trade for trade in runs[step] if trade.entry > REBOUND_END]
        notes = [
            f"12/9까지 원 재시험 기준을 대조한 뒤, 두 ETF의 기존 12/10 정규장 증분을 "
            f"같은 설정으로 이어 평가했다. 12/10 신규 청산 {len(extension)}건 "
            f"{gap.cum([trade.ret for trade in extension]):+.2%}."
        ]
        yield key, runs[step], END, notes


def entry_session(timestamp):
    minute = timestamp.hour * 60 + timestamp.minute
    if minute < 240 or minute >= 1200:
        return "주간거래"
    if minute < 570:
        return "프리장"
    return "정규장" if minute < 960 else "애프터"


def kst_in_range(timestamp):
    return timestamp.hour >= 8 or timestamp == timestamp.normalize()


def window_metrics(trades):
    returns = np.array([trade.ret for trade in trades])
    stats = rsi.basic(returns)
    return {
        "n": stats["trades"], "cum": stats["cum"], "win": stats["win"], "mean": stats["mean"],
        "worst": float(returns.min()) if len(returns) else None,
        "best": float(returns.max()) if len(returns) else None,
        "cum_ex_best": gap.cum(np.delete(returns, returns.argmax())) if len(returns) else 0.0,
        "mdd": stats["mdd"],
        "kst_entries": sum(kst_in_range(trade.entry.tz_localize(ET).tz_convert(KST)) for trade in trades),
    }


def baseline_check(source, trades):
    expected = source["baseline_rule_metrics"]
    scope = source["window"]
    original = rsi.subset(trades, scope["start"], rsi.next_date(scope["end"]))
    got_cum = gap.cum([trade.ret for trade in original])
    return {
        "expected_n": expected["trades"], "expected_cum": expected["cum"],
        "got_n": len(original), "got_cum": got_cum,
        "match": len(original) == expected["trades"] and abs(got_cum - expected["cum"]) <= 1e-9,
    }


def quote_times(timestamp):
    et = timestamp.tz_localize(ET)
    return et.isoformat(), et.tz_convert(KST).isoformat()


def ledger_row(trade):
    entry_et, entry_kst = quote_times(trade.entry)
    exit_et, exit_kst = quote_times(trade.exit)
    return dict(zip(LEDGER_COLUMNS, (
        entry_et, entry_kst, exit_et, exit_kst, trade.entry_price, trade.exit_price,
        trade.ret, entry_session(trade.entry), trade.reason,
    )))


def result_for(key, trades, end, notes):
    source = read_json(CANDS / key / "results/result.json")
    baseline = baseline_check(source, trades)
    if not baseline["match"]:
        notes.append(f"원 재시험 거래 수 차이 {baseline['got_n'] - baseline['expected_n']:+d}, "
                     f"누적 차이 {baseline['got_cum'] - baseline['expected_cum']:+.12f}.")
    trades = [trade for trade in trades if MAIN <= trade.entry <= end]
    for idx, trade in enumerate(trades):
        # These intraday rules finish by 11:00 ET and the last session covers RTH.
        if not trade.entry < trade.exit <= end or (idx and trades[idx - 1].exit > trade.entry):
            raise ValueError(f"거래 원장 시간 조건 불일치: {key}, {trade}")
    combined = [trade for trade in trades if trade.entry >= CRASH]
    windows = {
        "crash": window_metrics([trade for trade in combined if trade.entry < RECENT]),
        "recent": window_metrics([trade for trade in combined if trade.entry >= RECENT]),
        "crash_recent": window_metrics(combined),
    }
    returns = np.array([trade.ret for trade in combined])
    windows["crash_recent"]["costs"] = {
        str(cost): gap.cum((1 + returns) * (1 - cost) / (1 + cost) - 1) for cost in COSTS
    }
    if key in rsi.CANDIDATES:
        kst = rsi.kst(combined)
        notes.append(f"C+R 중 한국 주문 시간 밖 수동 진입 {kst['entry_outside']}건, "
                     f"시간 청산 {kst['time_exit_outside']}건, 지정가 체결 "
                     f"{kst['resting_target_after_midnight']}건.")
    for pair in DUPLICATES:
        if key in pair:
            other = next(candidate for candidate in pair if candidate != key)
            notes.append(f"{other}와 기본 설정·거래 원장이 동일하다.")
    base = source["baseline_rule_metrics"]
    return {
        "id": key, "name_kr": NAMES[key],
        "family": "p2_gap" if key in gap.CANDIDATES else "p2_rsi",
        "worker": "w3", "data_end": quote_times(end)[0],
        "baseline_check": baseline, "windows": windows, "open_at_end": [],
        "reference": {"nov_calendar": source["monthly"]["2026-11"], "main": base,
                      "q4": base["q4"], "h1": base.get("h1", base.get("first_half"))},
        "implementable_kst": source["implementable_kst"],
        "notes": notes,
    }, combined


def summary_row(result):
    windows = result["windows"]
    eligible = result["baseline_check"]["match"] and all(
        windows[key]["n"] >= 3 and windows[key]["cum"] > 0 for key in ("crash", "recent")
    )
    total = windows["crash_recent"]
    return {
        "id": result["id"], "name_kr": result["name_kr"], "data_end": result["data_end"],
        "baseline_check": result["baseline_check"], "eligible": eligible,
        **{key: {"n": window["n"], "cum": window["cum"]} for key, window in windows.items()},
        "cum_ex_best": total["cum_ex_best"], "cost_0_0025": total["costs"]["0.0025"],
        "kst_entries": total["kst_entries"],
    }


def main():
    inputs = verify_inputs()
    ledgers = {key: (trades, end, notes) for key, trades, end, notes in (*gap_ledgers(), *rsi_ledgers())}
    for left, right in DUPLICATES:
        if ledgers[left][0] != ledgers[right][0]:
            raise ValueError(f"동일 기본 규칙의 거래 불일치: {left}, {right}")
    ledger_dir = RESULTS / "ledgers"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in NAMES:
        result, combined = result_for(key, *ledgers[key])
        gap.write_json(RESULTS / f"{key}.json", result)
        with (ledger_dir / f"{key}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=LEDGER_COLUMNS)
            writer.writeheader()
            writer.writerows(ledger_row(trade) for trade in combined)
        rows.append(summary_row(result))
    winner = max((row for row in rows if row["eligible"]),
                 key=lambda row: row["crash_recent"]["cum"], default=None)
    gap.write_json(RESULTS / "w3_summary.json", {
        "worker": "w3", "data_end": quote_times(END)[0], "rules": rows, "winner": winner,
        "duplicates": DUPLICATES, "inputs": inputs,
    })


if __name__ == "__main__":
    main()
