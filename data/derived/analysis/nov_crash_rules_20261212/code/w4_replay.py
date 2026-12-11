"""기본 EMA 규칙 5개의 재시험 원장 대조와 폭락·최근 구간 집계."""
from __future__ import annotations

import csv
from pathlib import Path
import runpy
import sys

import numpy as np
import pandas as pd


sys.dont_write_bytecode = True
FOLDER = Path(__file__).resolve().parents[1]
RESULTS = FOLDER / "results"
CANDS = FOLDER.parent / "raw_rescan_20261211" / "cands"
RETEST = runpy.run_path(str(CANDS / "soxl-rth40-ema100-touch/code/retest.py"))
ET = RETEST["original"].ET
KST = RETEST["KST"]
START_CRASH = pd.Timestamp("2026-10-29 16:00", tz=ET)
START_RECENT = pd.Timestamp("2026-11-20 16:00", tz=ET)
DATA_END = pd.Timestamp("2026-12-10 20:00", tz=ET)
LAST_DAY = str(DATA_END.date())
DELTAS = {
    "SOXL": (CANDS / "soxs-premarket-gap-fade/cache/SOXL.parquet",
             CANDS / "soxs-premarket-gap-fade/inputs_manifest.json"),
    "SOXX": (CANDS / "ema60-equity-3pct-deviation/cache/tail/SOXX.parquet",
             CANDS / "ema60-rth-second-support/inputs_manifest.json"),
}
NAMES = {
    "soxl-ema10-20-close": "SOXL 매수 · 정규장 일봉 EMA10·20 종가 확인",
    "soxl-ema3-15-touch": "SOXL 매수 · 정규장 일봉 EMA3·15 하단 닿음",
    "soxl-ext5-ema200-band2": "SOXL 매수 · 연장 포함 5분 EMA200 ±2%",
    "soxl-rth40-ema100-touch": "SOXL 매수 · 정규장 40분 EMA100 닿음",
    "soxx-rth40-ema100-touch": "SOXX 매수 · 정규장 40분 EMA100 닿음",
}
EXIT_REASONS = {
    "close_daily": "일봉 종가가 EMA10·20 하단 미만으로 확정된 뒤 다음 정규장 시가",
    "touch_daily": "전일 확정 일봉 EMA3·15 하단 손절",
    "close_ext": "5분 종가가 EMA200 하단 밴드 미만으로 확정된 뒤 다음 1분 시가",
    "touch40": "전일 마지막 정규장 40분봉 EMA100 손절",
    "broad40": "전일 마지막 정규장 40분봉 EMA100 손절",
}
CSV_COLUMNS = ("entry_et", "entry_kst", "exit_et", "exit_kst", "entry_px", "exit_px",
               "ret", "entry_session", "exit_reason")


def load_data():
    """기존 12/9 기준 자료와 12/10 추가 자료의 행 수와 SHA-256을 대조한다."""
    shared = RETEST["SHARED"]
    primary = {symbol: shared / "cache" / f"m1_{symbol}.parquet" for symbol in DELTAS}
    manifest = RETEST["manifest"]
    actual = manifest.build([*primary.values(), *(path for path, _ in DELTAS.values())])
    checked = {row["path"]: row for row in actual["files"]}
    listed = RETEST["read_json"](shared / "inputs_manifest.json")["files"]
    for _, source in DELTAS.values():
        listed.extend(RETEST["read_json"](source)["files"])
    for row in listed:
        path = row["path"]
        if path in checked and checked[path] != row:
            raise manifest.ManifestMismatch(f"자료 목록과 다릅니다 {path}")
    if checked.keys() - {row["path"] for row in listed}:
        raise manifest.ManifestMismatch("기존 목록에 없는 입력이 있습니다.")

    data = {}
    schedule = RETEST["xc"].get_calendar("XNYS").schedule.loc[LAST_DAY]
    for symbol, (path, _) in DELTAS.items():
        base, coverage = RETEST["load_main"](primary[symbol])
        tail = pd.read_parquet(path, columns=RETEST["COLS"])
        tail.index = tail.index.tz_convert(ET).as_unit("ns")
        tail = tail.loc[LAST_DAY].sort_index().copy()
        tail["mod"] = tail.index.hour * 60 + tail.index.minute
        tail = tail[tail["mod"].between(240, 1199)].copy()
        tail["reg"] = (tail.index >= schedule.open) & (tail.index < schedule.close)
        tail["date"] = tail.index.tz_localize(None).normalize()
        if (tail.empty or tail.index[-1] + pd.Timedelta(minutes=1) != DATA_END
                or tail.index[0] <= base.index[-1] or not tail.index.is_unique):
            raise ValueError(f"{symbol} 12/10 SIP 분봉의 날짜, 종료 시각 또는 중복을 확인하세요.")
        reg_count = int(tail["reg"].sum())
        expected_count = int((schedule.close - schedule.open) / pd.Timedelta(minutes=1))
        missing_minutes = coverage["regular_minutes_missing_jul_onward"] + expected_count - reg_count
        data[symbol] = (base, pd.concat([base, tail[base.columns]]), missing_minutes)
    return data, {"files": actual["files"], "sha12": manifest.sha12(actual)}


def session(stamp):
    minute = stamp.hour * 60 + stamp.minute
    if 240 <= minute < 570:
        return "프리장"
    if 570 <= minute < 960:
        return "정규장"
    if 960 <= minute < 1200:
        return "애프터"
    return "주간거래"


def ledger_row(trade, exit_reason):
    entry, exit_ = (pd.Timestamp(trade[key]).tz_convert(ET) for key in ("entry_et", "exit_et"))
    return {
        "entry_et": entry.isoformat(), "entry_kst": entry.tz_convert(KST).isoformat(),
        "exit_et": exit_.isoformat(), "exit_kst": exit_.tz_convert(KST).isoformat(),
        "entry_px": trade["entry_price"], "exit_px": trade["exit_price"], "ret": trade["ret"],
        "entry_session": session(entry), "exit_reason": exit_reason,
    }


def stats(trades, costs=False):
    returns = np.array([row["ret"] for row in trades], dtype=float)
    n = len(returns)
    growth = RETEST["growth"]
    metrics = {
        "n": n, "cum": growth(returns), "win": float((returns > 0).mean()) if n else None,
        "mean": float(returns.mean()) if n else None, "worst": float(returns.min()) if n else None,
        "best": float(returns.max()) if n else None,
        "cum_ex_best": growth(np.delete(returns, returns.argmax())) if n else 0.0,
        "mdd": RETEST["drawdown"](np.cumprod(1 + returns)),
        "kst_entries": sum(pd.Timestamp(row["entry_kst"]).hour >= 8 for row in trades),
    }
    if costs:
        metrics["costs"] = {str(c): growth((1 + returns) * (1 - c) / (1 + c) - 1)
                            for c in (0.001, 0.0025)}
    return metrics


def open_record(record, data):
    if record is None:
        return []
    entry = pd.Timestamp(record["entry_et"]).tz_convert(ET)
    entry_px = record["entry_price"]
    last_px = float(data["Close"].iloc[-1])
    return [{"entry_et": entry.isoformat(), "entry_kst": entry.tz_convert(KST).isoformat(),
             "entry_px": entry_px, "last_px": last_px, "mtm": last_px / entry_px - 1}]


def evaluate(candidate, base, full, missing_minutes):
    saved = RETEST["read_json"](CANDS / candidate.id / "results/result.json")
    config = saved["baseline_config"]
    assert config == candidate.baseline and saved["window"]["end"] == RETEST["END"]
    replay = RETEST["Replay"](candidate, RETEST["activate"](candidate, base))
    old = replay.score(config, RETEST["JUL"], RETEST["END"], detail=True)
    expected = saved["jul_to_end"]
    difference = old["cum"] - expected["cum"]
    matched = old["trades"] == expected["trades"] and abs(difference) <= 1e-9
    check = {"expected_n": expected["trades"], "expected_cum": expected["cum"],
             "got_n": old["trades"], "got_cum": old["cum"], "match": matched}

    replay = RETEST["Replay"](candidate, RETEST["activate"](candidate, full))
    extended = replay.score(config, RETEST["JUL"], LAST_DAY, detail=True)
    assert extended["ledger"][:old["trades"]] == old["ledger"], candidate.id
    crash, recent = [], []
    for trade in extended["ledger"]:
        entry = pd.Timestamp(trade["entry_et"]).tz_convert(ET)
        if START_CRASH <= entry < DATA_END:
            segment = crash if entry < START_RECENT else recent
            segment.append(ledger_row(trade, EXIT_REASONS[candidate.family]))
    combined = crash + recent
    windows = {"crash": stats(crash), "recent": stats(recent), "crash_recent": stats(combined, costs=True)}
    notes = [
        f"거래 대상은 {candidate.symbol}이다. {candidate.rule}",
        f"재현 관문은 기존 기준인 7/1~12/9 ET의 한 자리 완료 거래와 대조했다. "
        f"구간 성적은 같은 분할조정 SIP 방식으로 수집된 12/10 자료를 이어 계산했다. "
        f"7/1~12/10 완료 거래는 {extended['trades']}회, 누적 {extended['cum']:+.6%}다.",
        "기존 달력 11월과 분기는 청산일 ET 기준이며, 이번 폭락·최근 구간은 진입 시각 ET 기준이다.",
    ]
    added = extended["ledger"][old["trades"]:]
    if added:
        carried = sum(pd.Timestamp(trade["entry_et"]).date() < DATA_END.date() for trade in added)
        notes.append(f"12/10 청산에 12/9까지 진입한 {carried}건과 12/10 신규 진입한 {len(added) - carried}건이 포함된다.")
    if missing_minutes:
        notes.append(f"7/1~12/10 정규장에 미관측 1분 칸 {missing_minutes}개가 있으며 SIP 관측 봉으로 계산했다.")
    if extended["same_minute_round_trips"]:
        notes.append("SOXX 재시험 방식은 진입·손절이 같은 1분에 발생하는 모형 거래를 포함한다. "
                     "손절가는 당일 개장 시가와 손절선 중 낮은 값이다.")
    if not matched:
        notes.append(f"기존 결과와 거래 수 {old['trades'] - expected['trades']:+d}건, 누적 {difference:+.12f} 차이.")
    result = {
        "id": candidate.id, "name_kr": NAMES[candidate.id], "family": "p2_soxl_ema", "worker": "w4",
        "data_end": DATA_END.isoformat(), "baseline_check": check, "windows": windows,
        "open_at_end": open_record(extended["open_at_end"], full),
        "reference": {"nov_calendar": saved["monthly"]["2026-11"], "main": expected,
                      "q4": saved["baseline_rule_metrics"]["periods"]["q4"], "h1": saved["h1_auxiliary"]},
        "implementable_kst": saved["implementable_kst"], "notes": notes,
    }
    return result, combined


def main():
    data, inputs = load_data()
    rows = []
    ledger_dir = RESULTS / "ledgers"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    for candidate in RETEST["CANDIDATES"]:
        result, ledger = evaluate(candidate, *data[candidate.symbol])
        RETEST["write_json"](RESULTS / f"{candidate.id}.json", result)
        with (ledger_dir / f"{candidate.id}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(ledger)
        check, windows = result["baseline_check"], result["windows"]
        eligible = check["match"] and all(windows[key]["n"] >= 3 and windows[key]["cum"] > 0
                                          for key in ("crash", "recent"))
        rows.append({"id": candidate.id, "name_kr": result["name_kr"], "baseline_check": check,
                     "windows": windows, "eligible": eligible})
    ranked = [row for row in rows if row["eligible"]]
    top = max(ranked, key=lambda row: row["windows"]["crash_recent"]["cum"], default=None)
    RETEST["write_json"](RESULTS / "w4_summary.json", {
        "worker": "w4", "family": "p2_soxl_ema", "data_end": DATA_END.isoformat(),
        "price_inputs": inputs, "candidates": rows, "winner": top["id"] if top else None,
    })


if __name__ == "__main__":
    main()
