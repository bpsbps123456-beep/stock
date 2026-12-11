"""후보별 결과와 계열 요약을 다시 만든다. 저장소 캐시는 읽기만 한다."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from backtest import metrics, simulate, timestamp
from config import BASELINE, IDS, RULES, configs
from market import DAYS, ROOT, SIGNAL_END, SOURCE, day_index, inputs, kst_open, ns

sys.path.insert(0, str(ROOT))
from gbrc import manifest  # noqa: E402

OUT = Path(__file__).resolve().parents[1]
H2 = day_index("2026-07-01")
OCT = day_index("2026-10-01")
JAN = day_index("2026-01-01")
TRAIN_END = ns("2026-09-30 00:00")
MONTHS = pd.period_range("2026-07", "2026-12", freq="M")
CSV_NAMES = {"flip": "E60flip4_C0", "dead": "Dead4b_C0"}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def benchmark(candidate, config):
    actual, _ = simulate(candidate, config, extended=False, replay=True)
    if candidate == "r1":
        raw = json.loads((SOURCE / "results" / "verify5_reimpl.json").read_text(encoding="utf-8"))
        ref = pd.DataFrame(raw["worlds"]["24h"]["trades"])
    elif candidate in ("u4", "j1"):
        ref = pd.read_csv(SOURCE / "h2" / "verify3_repro_trades.csv")
        ref = ref[ref["take"] & (ref.cand == candidate.upper())]
    else:
        ref = pd.read_csv(SOURCE / "results" / f"report_trades_{CSV_NAMES[candidate]}.csv")
    expected = {(int(row.t_sig), int(row.t_entry), int(row.t_exit)): float(row.ret) for row in ref.itertuples()}
    found = {(tr["signal"], tr["entry"], tr["exit"]): tr["ret"] for tr in actual}
    if expected.keys() != found.keys() or any(not math.isclose(expected[k], found[k], abs_tol=1e-11) for k in expected):
        only_old = sorted(expected.keys() - found.keys())
        only_new = sorted(found.keys() - expected.keys())
        changed = [k for k in found.keys() & expected.keys() if abs(found[k] - expected[k]) > 1e-11]
        raise RuntimeError(f"{candidate} 원본 거래 불일치: 원본만 {only_old[:8]}, 재시험만 {only_new[:8]}, 수익 차이 {changed[:8]}")
    old_zero, _ = simulate(candidate, config, extended=False, start_session=H2)
    return {
        "exact_matched_trades_all_source_dates": len(expected),
        "original_window": "12/7 ET 20:00까지" if candidate == "r1" else "12/4 ET 20:00까지",
        "original_cost": "0%" if candidate == "r1" else "시간대·월별 반 호가",
        "original_2026": metrics([tr for tr in actual if tr["session"] >= JAN]),
        "original_h2": metrics([tr for tr in actual if tr["session"] >= H2]),
        "original_oct_dec": metrics([tr for tr in actual if tr["session"] >= OCT]),
        "same_data_period_cost0_strict_sequence_h2": metrics(old_zero),
    }


def select(rows, key):
    eligible = [row for row in rows if row["metrics"][key] is not None]
    if not eligible:
        return []
    best = max(row["metrics"][key] for row in eligible)
    return [row for row in eligible if math.isclose(row["metrics"][key], best, rel_tol=1e-12, abs_tol=1e-12)]


def summarize(rows):
    if not rows:
        return None
    keys = ("trades", "cum", "mdd", "win", "mean", "std", "worst", "cum_ex_top3", "vol_score")
    average, worst = {}, {}
    for key in keys:
        v = [row["metrics"][key] for row in rows if row["metrics"][key] is not None]
        average[key] = float(np.mean(v)) if v else None
        worst[key] = min(v) if v else None
    return {"tie_count": len(rows), "settings": rows, "mean": average, "worst": worst}


def assess(rows, key, candidate, start, end=None, entries_after=None):
    chosen = select(rows, key)
    results = []
    for row in chosen:
        trades, pending = simulate(candidate, row["config"], start_session=start, end_session=end,
                                   entries_after=entries_after)
        results.append({"config": row["config"], "train_metrics": row["metrics"], "metrics": metrics(trades),
                        "unclosed_at_data_end": pending})
    return summarize(results)


def forward(candidate, series):
    selection = [{"config": cfg, "metrics": metrics([tr for tr in tape if tr["exit"] < TRAIN_END])}
                 for cfg, tape in series]
    oos_start = ns("2026-09-30 20:00")
    out = {"train": "7/1 세션부터 9/30 00:00 ET 직전 청산까지",
           "test": "10/1~12/9 세션 신규 진입. 12/10에는 청산만",
           "raw": assess(selection, "cum", candidate, OCT, entries_after=oos_start),
           "vol_adjusted": assess(selection, "vol_score", candidate, OCT, entries_after=oos_start),
           "monthly_2m": {}}
    for test in MONTHS[2:]:
        left = day_index(str((test - 2).start_time.date()))
        right = day_index(str(test.start_time.date()))
        next_m = day_index(str((test + 1).start_time.date()))
        prev_date = pd.Timestamp(DAYS[right]) - pd.Timedelta(days=1)
        test_start = ns(f"{prev_date.date()} 20:00")
        train = [{"config": cfg, "metrics": metrics([tr for tr in tape
                                                     if left <= tr["session"] < right and tr["exit"] < test_start])}
                 for cfg, tape in series]
        out["monthly_2m"][str(test)] = {
            "raw": assess(train, "cum", candidate, right, next_m, test_start),
            "vol_adjusted": assess(train, "vol_score", candidate, right, next_m, test_start),
        }
    return out


def execution_detail(candidate, trades):
    by_exit = Counter(tr["how"] for tr in trades)
    outside_exits = Counter(tr["how"] for tr in trades if not kst_open(tr["fill_bar_start"]))
    detail = {
        "entries_outside_kst": sum(not kst_open(tr["entry"]) for tr in trades),
        "exits_by_type": dict(by_exit),
        "exits_outside_kst_by_type": dict(outside_exits),
        "limits": "정규 종가 청산(LOC)과 야간·시간외 예약 주문의 실제 지원 및 체결 확인 필요."
    }
    if candidate in ("flip", "dead"):
        detail["limits"] += " 원형의 주문창 밖 진입은 사용자가 직접 실행할 수 없어 격자는 주문창 진입으로 제한했다."
    return detail


def run(candidate):
    folder = OUT / IDS[candidate]
    manifest_path = folder / "inputs_manifest.json"
    m = (manifest.verify(manifest_path) if manifest_path.exists()
         else manifest.write(manifest_path, inputs(candidate), provider="기존 Alpaca SIP·BOATS, R1 SOXX Yahoo 일봉, 원 거래 대조표"))
    config = BASELINE[candidate]
    original = benchmark(candidate, config)
    trades, pending = simulate(candidate, config, start_session=H2)
    h1, _ = simulate(candidate, config, start_session=JAN, end_session=H2)
    raw = metrics(trades, candidate)
    raw.update({
        "config": config,
        "jul_sep": metrics([tr for tr in trades if tr["session"] < OCT], candidate),
        "oct_dec": metrics([tr for tr in trades if tr["session"] >= OCT], candidate),
        "jan_jun": metrics(h1),
        "cost_sensitivity": {},
        "original_reproduction": original,
        "unclosed_at_data_end": pending,
    })
    for cost in (0.001, 0.0025):
        sensitive, open_temp = simulate(candidate, config, half_cost=cost, start_session=H2)
        raw["cost_sensitivity"][str(cost)] = {"h2": metrics(sensitive),
                                             "oct_dec": metrics([tr for tr in sensitive if tr["session"] >= OCT]),
                                             "unclosed_at_data_end": open_temp}
    if not config["kst"]:
        kst, kst_pending = simulate(candidate, {**config, "kst": True}, start_session=H2)
        raw["kst_matched_c0"] = {
            "h2": metrics(kst, candidate), "jul_sep": metrics([tr for tr in kst if tr["session"] < OCT]),
            "oct_dec": metrics([tr for tr in kst if tr["session"] >= OCT]), "unclosed_at_data_end": kst_pending,
        }
    series = [(cfg, simulate(candidate, cfg, start_session=H2)[0]) for cfg in configs(candidate)]
    all_grid = [{"config": cfg, "metrics": metrics(tape, candidate)} for cfg, tape in series]
    max_point = summarize(select(all_grid, "cum"))
    vol = summarize(select(all_grid, "vol_score"))
    fw = forward(candidate, series)
    out_mean = fw["raw"]["mean"]["cum"] if fw["raw"] else None
    out_worst = fw["raw"]["worst"]["cum"] if fw["raw"] else None
    promising = (raw["trades"] >= 15 and all(v is not None and v > 0
                 for v in (raw["cum"], raw["jul_sep"]["cum"], raw["oct_dec"]["cum"], out_mean, out_worst)))
    result = {
        "id": IDS[candidate], "source_folder": SOURCE.relative_to(ROOT).as_posix(),
        "rule": RULES[candidate],
        "window": {"start_session": "2026-07-01", "signal_end_et": timestamp(SIGNAL_END),
                   "soxs_exit_data_end_et": "2026-12-10T20:00:00-05:00", "period_key": "미국 세션 진입일"},
        "baseline_rule_metrics": raw, "max_point": max_point, "vol_adjusted_best": vol, "forward": fw,
        "monthly": {str(month): metrics([tr for tr in trades
                                        if str(DAYS[tr["session"]].astype("datetime64[M]")) == str(month)])
                    for month in MONTHS},
        "configs_tested": len(all_grid), "overfit_line": None,
        "data_inputs": {"manifest": manifest_path.relative_to(ROOT).as_posix(), "sha12": manifest.sha12(m)},
        "implementable_kst": execution_detail(candidate, trades),
        "tradingview_ready": candidate == "r1",
        "notes": [
            "0% 본표는 7/1 세션부터 빈 자리로 시작해 청산 시각까지 들어온 신호를 건너뛴다. 같은 시각의 청산·신호는 청산 먼저 처리한다.",
            "원자료까지는 5분봉 그대로, 이후 Alpaca 1분봉은 5분으로 묶었다. SOXS만 12/10까지 있어 그날은 이전 진입의 청산만 계산했다.",
            "정규 종가는 마감 시각 5분봉 시가를 대용값으로 사용한다. 목표는 원형대로 2bp 관통 후 체결, 손절과 같은 봉이면 손절 우선.",
            "달별과 분기별 표는 진입 세션으로 귀속한다. 전방은 청산 완료 날짜로 훈련을 제한하고 확인 시작 때 빈 자리에서 계산했다.",
            "탐색 설정이 100개 이하여서 PBO·DSR을 계산하지 않았다. 이미 탐색된 2026 자료를 다시 쓴 결과다.",
            "변동성 점수 1위는 15건 이상과 거래 단위 낙폭 <0이 필요하다. 무손실 설정은 별도 기록한다.",
            "동률이면 순위별로 설정 전부를 유지한다. 전방 수익의 평균과 최악이 모두 양수여야 promising으로 표기한다.",
            "구간 끝 미청산 거래는 수익 집계에서 제외하고 따로 기록한다. 예약 주문의 한국 시간대는 체결을 판정한 5분봉 시작 기준이다.",
        ],
        "no_losing_trade_configs": [row for row in all_grid if row["metrics"]["mdd"] == 0.0],
        "grid": all_grid, "promising": promising, "baseline_trades": trades,
    }
    if candidate == "r1":
        result["notes"].append("12/7 이후 새 일봉에도 마지막 정규 1분봉 종가를 넣고 정규장 종료 시각부터만 썼다. 기존 Yahoo 종가와 EMA 예열은 보존했다.")
    else:
        result["notes"].append("기존 Pine은 관찰용 신호만 제공한다. 이 후보의 체결 회계까지 맞춘 전용 Pine은 검증되지 않았다.")
    if candidate in ("flip", "dead"):
        result["notes"].append("원 보고서의 q4 집계는 9월부터다. 여기서 최근 분기는 10월부터 별도로 표시한다.")
    save(folder / "results" / "result.json", result)
    write_card(folder, result)
    return {"id": IDS[candidate], "trades": raw["trades"], "cum": raw["cum"], "mdd": raw["mdd"],
            "jul_sep_cum": raw["jul_sep"]["cum"], "oct_dec_cum": raw["oct_dec"]["cum"],
            "forward_oct_dec_cum": out_mean, "forward_oct_dec_worst": out_worst,
            "promising": promising, "original_entry_kst": config["kst"],
            "kst_matched_c0_trades": raw.get("kst_matched_c0", {}).get("h2", {}).get("trades"),
            "kst_matched_c0_cum": raw.get("kst_matched_c0", {}).get("h2", {}).get("cum")}


def pct(value):
    return "—" if value is None else f"{value:+.2%}"


def fmt_cells(row):
    return f"{row['trades']:g} | {pct(row['cum'])} | {pct(row['mdd'])} | {pct(row['win'])} | {pct(row['mean'])} | {pct(row['std'])}"


def config_text(cfg):
    exit_name = "23:55 KST" if cfg["cap"] == "K2355" else cfg["cap"]
    params = f"{cfg['size']}분·{cfg['count']}번째"
    if cfg["window"]:
        params += f"·창 {cfg['window']}"
    if cfg["target"]:
        params += f"·목표 {cfg['target']:.0%}"
    if cfg["stop"]:
        params += f"·손절 {cfg['stop']:.0%}"
    return f"{params}·{exit_name}"


def write_card(folder, result):
    raw = result["baseline_rule_metrics"]
    ref = raw["original_reproduction"]
    card = folder / "card.md"
    prereg = card.read_text(encoding="utf-8").split("\n\n## 결과", 1)[0].rstrip()
    rows = [("본 구간 원형", raw), ("7~9월", raw["jul_sep"]), ("10~12월", raw["oct_dec"]),
            ("1~6월 보조", raw["jan_jun"])]
    if "kst_matched_c0" in raw:
        rows += [("한국 주문창 적용 C0", raw["kst_matched_c0"]["h2"])]
    ranks = [("누적 최대", result["max_point"]), ("변동성 조정 1위", result["vol_adjusted_best"]),
             ("앞→뒤 누적 1위", result["forward"]["raw"]), ("앞→뒤 변동성 1위", result["forward"]["vol_adjusted"])]
    for name, pick in ranks:
        if pick:
            rows.append((name + (" 동률 평균" if pick["tie_count"] > 1 else ""), pick["mean"]))
            if pick["tie_count"] > 1:
                rows.append((name + " 동률 최악", pick["worst"]))
    for month, row in result["monthly"].items():
        rows.append((month, row))
    display = "\n".join(f"| {name} | {fmt_cells(row)} |" for name, row in rows)
    r1 = result["id"] == IDS["r1"]
    orig_n, orig_cum = ref["original_h2"]["trades"], ref["original_h2"]["cum"]
    orig_all = ref["original_2026"]
    same = ref["same_data_period_cost0_strict_sequence_h2"]
    detail = result["implementable_kst"]
    winner_texts = []
    for label, pick in ranks:
        if pick:
            settings = " / ".join(config_text(x["config"]) for x in pick["settings"])
            winner_texts.append(f"{label} {settings}")
    if not result["forward"]["vol_adjusted"]:
        winner_texts.append("앞→뒤 변동성 순위는 훈련 15건 기준을 충족한 후보 없음")
    rolling = ", ".join(f"{month[5:]}월 {pct(obj['raw']['mean']['cum']) if obj['raw'] else '—'}"
                        for month, obj in result["forward"]["monthly_2m"].items())
    sensitivity = raw["cost_sensitivity"]
    worst = raw["worst_trade"]
    vol_risk = ""
    if result["id"] == IDS["j1"]:
        value = min(x["metrics"]["mdd_regular_open_mark"] for x in result["vol_adjusted_best"]["settings"])
        vol_risk = f" 변동성 조정 1위의 정규장 시가 평가 낙폭은 {pct(value)}."
    title = (f"# {result['id']} · promising {'충족' if result['promising'] else '미충족'}\n\n"
             f"원형 {raw['trades']}건, 7~12월 {pct(raw['cum'])}, 10~12월 {pct(raw['oct_dec']['cum'])}. "
             f"입력 해시 `{result['data_inputs']['sha12']}`.\n\n")
    prereg = "사전 등록 격자" + prereg.split("사전 등록 격자", 1)[1]
    text = f"""

## 결과

| 구간·설정 | 거래 | 누적 | 최대 낙폭 | 승률 | 평균 | 표준편차 |
|---|---:|---:|---:|---:|---:|---:|
{display}

- 원본 대조표와 신호·진입·청산·거래수익이 {ref['exact_matched_trades_all_source_dates']}건 일치했다. 원 연구 2026 전체 {orig_all['trades']}건 {pct(orig_all['cum'])}, 하반기 {orig_n}건 {pct(orig_cum)}였다. 원 자료 끝까지 0%·청산 뒤 신호 회계로는 {same['trades']}건 {pct(same['cum'])}. 본표는 12/9 ET 20:00까지 신호를 받고 12/10 SOXS 봉으로 청산을 확인했다.
- {' / '.join(winner_texts)}. 거래 단위 낙폭 0인 설정 {len(result['no_losing_trade_configs'])}개. 직전 2개월 누적 1위의 이동 전방 {rolling}.
- 최악 거래 {pct(raw['worst'])} ({timestamp(worst['entry'])[:16].replace('T', ' ')} ET 진입), 최고 수익 3건 제외 {pct(raw['cum_ex_top3'])}, 보유 중 정규장 시가를 넣은 낙폭 {pct(raw['mdd_regular_open_mark'])}. 편도 0.1%·0.25% 민감도는 각각 {pct(sensitivity['0.001']['h2']['cum'])}·{pct(sensitivity['0.0025']['h2']['cum'])}.{vol_risk}
- 원형의 한국 주문창 밖 진입 {detail['entries_outside_kst']}건, 주문창 밖 청산 {sum(detail['exits_outside_kst_by_type'].values())}건. {detail['limits']} {'R1 Pine은 기존 관찰용 지표가 있다.' if r1 else '기존 Pine의 관찰 신호와 정확한 체결을 맞춘 전용 지표는 검증되지 않았다.'}
"""
    card.write_text(title + prereg + text, encoding="utf-8")


def main(default=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", nargs="?", default=default, choices=IDS)
    args = parser.parse_args()
    candidates = (args.candidate,) if args.candidate else tuple(IDS)
    summary = [run(candidate) for candidate in candidates]
    if not args.candidate:
        save(OUT / "p2_soxs_red_summary.json", {"family": "p2_soxs_red", "candidates": summary})
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
