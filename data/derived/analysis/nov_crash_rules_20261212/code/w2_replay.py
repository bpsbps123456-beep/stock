"""SOXS 8개 기본 규칙 원장을 재현한다. py -B <이 파일>."""

import json
import math
from pathlib import Path
from runpy import run_path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
CANDS = HERE.parent / "raw_rescan_20261211" / "cands"
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE.parents[3]))
sys.path.insert(0, str(CANDS / "p2_soxs_red_code"))

import market
from backtest import simulate
from config import BASELINE, IDS
from gbrc import manifest

ET, KST = "America/New_York", "Asia/Seoul"
START = market.ns("2026-10-29 16:00")
BOUNDARY = market.ns("2026-11-20 16:00")
END = market.ns("2026-12-10 20:00")
NAMES = {
    "soxs-r1-red-run": "R1 SOXS",
    "soxs-u4-red-run": "SOXL 40분 네 번째 음봉 확정",
    "soxs-j1-ema-flip": "SOXX 30분 저가 이탈·EMA60 기울기 반전",
    "soxs-ema-deadcross-four": "SOXL 40분 저가 이탈·이평 데드크로스",
    "soxs-ema60flip-four-red": "SOXL 40분 네 번째 음봉·EMA60 기울기 반전",
    "soxs-prev-sma5-open": "SOXS 오늘도 간다",
    "soxs-prev3-intraday-up": "SOXS 직전 3일 장중 수익률 합 양수",
    "soxs-premarket-negative-gap": "SOXS 프리장 음의 갭",
}
CSV_COLUMNS = [
    "entry_et", "entry_kst", "exit_et", "exit_kst", "entry_px", "exit_px",
    "ret", "entry_session", "exit_reason",
]


def timestamp(ns, tz):
    return pd.Timestamp(ns, tz="UTC").tz_convert(tz)


def entry_session(entry):
    minute = entry.hour * 60 + entry.minute
    if 240 <= minute < 570:
        return "프리장"
    if 570 <= minute < 960:
        return "정규장"
    if 960 <= minute < 1200:
        return "애프터"
    return "주간거래"


def ledger_rows(trades):
    previous_exit = -1
    for trade in trades:
        entry, exit_ = trade["entry"], trade["exit"]
        if not previous_exit <= entry < exit_ <= END:
            raise ValueError(f"거래 시각 순서 오류: {trade}")
        previous_exit = exit_
        entry_et = timestamp(entry, ET)
        yield {
            "entry_et": entry_et.isoformat(),
            "entry_kst": timestamp(entry, KST).isoformat(),
            "exit_et": timestamp(exit_, ET).isoformat(),
            "exit_kst": timestamp(exit_, KST).isoformat(),
            "entry_px": trade["entry_px"],
            "exit_px": trade["exit_px"],
            "ret": trade["ret"],
            "entry_session": entry_session(entry_et),
            "exit_reason": trade["how"],
        }


def daily_ledgers():
    entry = CANDS / "soxs-prev-sma5-open"
    day = run_path(str(entry / "code" / "rescan.py"))
    path = entry / "inputs_manifest.json"
    inputs = manifest.verify(path)
    sessions, _, _ = day["load_sessions"](inputs)
    for rule_id, rule in day["RULES"].items():
        cfg = {"lookback": rule["window"], "threshold": 0.0, "exit_et": "close"}
        frame = day["trades_for"](sessions, rule["kind"], cfg)
        frame = day["interval"](frame, day["START"], day["END"]).rename(columns={"return": "ret"})
        trades = [
            {
                "entry": row.entry_ts.value,
                "exit": row.exit_ts.value,
                "entry_px": float(row.entry_price),
                "exit_px": float(row.exit_price),
                "ret": float(row.ret),
                "how": "LOC" if sessions.at[row.Index, "has_auction"] else "LOC_prev",
            }
            for row in frame.itertuples()
        ]
        yield rule_id, "p2_soxs_day", trades, None, path, inputs


def intraday_ledgers():
    for candidate, rule_id in IDS.items():
        path = CANDS / rule_id / "inputs_manifest.json"
        inputs = manifest.verify(path)
        trades, pending = simulate(candidate, BASELINE[candidate], start_session=market.day_index("2026-07-01"))
        yield rule_id, "p2_soxs_red", trades, pending, path, inputs


def cumulative(returns):
    return float(np.prod(1 + returns) - 1)


def stats(trades):
    ret = np.array([row["ret"] for row in trades], dtype=float)
    equity = np.r_[1.0, np.cumprod(1 + ret)]
    return {
        "n": len(trades),
        "cum": float(equity[-1] - 1),
        "win": float((ret > 0).mean()) if ret.size else None,
        "mean": float(ret.mean()) if ret.size else None,
        "worst": float(ret.min()) if ret.size else None,
        "best": float(ret.max()) if ret.size else None,
        "cum_ex_best": cumulative(np.delete(ret, ret.argmax())) if ret.size else 0.0,
        "mdd": float((equity / np.maximum.accumulate(equity) - 1).min()),
        "kst_entries": sum(market.kst_open(row["entry"]) for row in trades),
    }


def valuation(pending):
    if pending is None:
        return []
    raw = market.read_minutes("SOXS")
    last = float(raw.loc[raw.start < pd.Timestamp(END, tz="UTC"), "close"].iloc[-1])
    entry, paid = pending["entry"], pending["entry_px"]
    return [{
        "entry_et": timestamp(entry, ET).isoformat(),
        "entry_kst": timestamp(entry, KST).isoformat(),
        "entry_px": paid,
        "last_px": last,
        "mtm": last / paid - 1,
    }]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def process(rule_id, family, trades, pending):
    source = json.loads((CANDS / rule_id / "results/result.json").read_text(encoding="utf-8"))
    base = source["baseline_rule_metrics"]
    got_cum = cumulative(np.array([row["ret"] for row in trades], dtype=float))
    match = len(trades) == base["trades"] and math.isclose(got_cum, base["cum"], abs_tol=1e-9, rel_tol=0)
    baseline = {
        "expected_n": base["trades"], "expected_cum": base["cum"],
        "got_n": len(trades), "got_cum": got_cum, "match": match,
    }

    combined = [row for row in trades if START <= row["entry"] < END]
    windows = {
        "crash": stats([row for row in combined if row["entry"] < BOUNDARY]),
        "recent": stats([row for row in combined if row["entry"] >= BOUNDARY]),
        "crash_recent": stats(combined),
    }
    ret = np.array([row["ret"] for row in combined], dtype=float)
    windows["crash_recent"]["costs"] = {
        str(c): cumulative((1 + ret) * (1 - c) / (1 + c) - 1) for c in (0.001, 0.0025)
    }
    intraday = family == "p2_soxs_red"
    if intraday:
        q4, h1 = base["oct_dec"], base["jan_jun"]
        notes = [
            "신호 자료는 12/9 20:00 ET 직전까지다. 12/10 SOXS 자료는 기존 진입의 청산에만 쓴다.",
            "참고 달력 11월 수치는 기존 재시험에서 미국 진입 세션일로 집계했다.",
            "목표·손절 청산 시각은 체결을 확인한 5분봉의 끝이다.",
        ]
        if rule_id in (IDS["j1"], IDS["dead"]):
            notes.append("이평·연속 음봉·직전 저가는 완성된 상위봉까지 계산한다. 다음 상위봉 안에서 확정된 5분봉 종가가 직전 저가를 처음 밑돌면 신호를 낸다.")
    else:
        q4, h1 = base["q4"], base["h1_support"]
        notes = [
            "완전 정규장만 진입한다. 종가 청산은 마감 시각 SIP 1분봉 시가를 대용값으로 썼고, 없으면 마지막 정규장 봉 종가를 썼다.",
        ]
        if rule_id == "soxs-premarket-negative-gap":
            notes.append("전일 종가 비교에는 반일장 종가도 들어간다. 시가 직전 신호 확정과 시가 체결 사이에 주문 지연을 적용하지 않았다.")
    if not match:
        notes.append(f"기본 원장 불일치. 거래 수 차이 {len(trades) - base['trades']:+d}건, 누적 차이 {got_cum - base['cum']:+.12g}.")
    main = {key: base[key] for key in ("trades", "cum", "mdd", "win", "mean")}
    result = {
        "id": rule_id, "name_kr": NAMES[rule_id], "family": family, "worker": "w2",
        "data_end": timestamp(END, ET).isoformat(),
        "baseline_check": baseline,
        "windows": windows, "open_at_end": valuation(pending),
        "reference": {"nov_calendar": source["monthly"]["2026-11"], "main": main, "q4": q4, "h1": h1},
        "implementable_kst": source["implementable_kst"],
        "notes": notes,
    }
    write_json(RESULTS / f"{rule_id}.json", result)
    pd.DataFrame(ledger_rows(combined), columns=CSV_COLUMNS).to_csv(
        RESULTS / "ledgers" / f"{rule_id}.csv", index=False, lineterminator="\n", encoding="utf-8"
    )
    crash, recent = windows["crash"], windows["recent"]
    return {
        "id": rule_id,
        "name_kr": NAMES[rule_id],
        "family": family,
        "baseline_check": baseline,
        "eligible": match and all(part["n"] >= 3 and part["cum"] > 0 for part in (crash, recent)),
        "windows": windows,
        "open_at_end_n": len(result["open_at_end"]),
    }


def main():
    (RESULTS / "ledgers").mkdir(parents=True, exist_ok=True)
    rows, input_checks = [], {}
    for ledgers in (intraday_ledgers, daily_ledgers):
        for rule_id, family, trades, pending, manifest_path, inputs in ledgers():
            rows.append(process(rule_id, family, trades, pending))
            input_checks[manifest_path.relative_to(manifest.ROOT).as_posix()] = manifest.sha12(inputs)
    ranked = sorted((row for row in rows if row["eligible"]),
                    key=lambda row: row["windows"]["crash_recent"]["cum"], reverse=True)
    summary = {
        "worker": "w2", "rules": rows, "winner": ranked[0]["id"] if ranked else None,
        "input_manifests": input_checks,
    }
    write_json(RESULTS / "w2_summary.json", summary)


if __name__ == "__main__":
    main()
