"""RSI 후보 4개 재시험. 전체 실행은 저장소 루트에서 py -B <이 파일>."""

from __future__ import annotations

import csv
import json
import sys
from itertools import product

import numpy as np
import pandas as pd

from signals import (
    BAR_FILES, CANDS, END, ET, FADE_SOURCE, KST, REBOUND_SOURCE, ROOT,
    SHARED, TICKERS, fade_rsi, fade_signals, fade_trades, load_minutes,
    original_fade_audit, original_rebound_audit, rebound_regime, rebound_trades,
    regular_minutes, schedule,
)

sys.path.insert(0, str(ROOT))
from gbrc import manifest  # noqa: E402

CANDIDATES = {
    "soxl-day-rsi80-rebound": 0,
    "sox-rsi70-fade-1m": 1,
    "sox-rsi70-fade-5m": 5,
    "soxl-soxs-rsi70-fade": 1,
}
MAIN_START, Q4_START = "2026-07-01", "2026-10-01"
FORWARD_CUTOFF = "2026-09-30"
MONTHS = [str(month) for month in pd.period_range(MAIN_START, END, freq="M")]
REBOUND_GRID = dict(rsi=(78, 80, 82), dip=(0.02, 0.03, 0.05), exit_kst=("23:50", "23:55", "23:58"))
FADE_GRID = dict(rsi=(68, 70, 72), window_minutes=(30, 45, 60), hold_minutes=(20, 25, 30))
REBOUND_BASE = dict(rsi=80, dip=0.03, exit_kst="23:55")
FADE_BASE = dict(rsi=70, window_minutes=60, hold_minutes=30)


def configs(grid):
    return [dict(zip(grid, values)) for values in product(*grid.values())]


def subset(trades, start, end):
    """Both the entry and the final exit must fall in [start, end)."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    return [trade for trade in trades if trade.entry >= start and trade.exit < end]


def basic(returns):
    values = np.asarray(returns, dtype=float)
    equity = np.r_[1.0, np.cumprod(1 + values)]
    return {
        "trades": len(values),
        "cum": float(equity[-1] - 1),
        "mdd": float(np.min(equity / np.maximum.accumulate(equity) - 1)),
        "win": float((values > 0).mean()) if len(values) else None,
        "mean": float(values.mean()) if len(values) else None,
        "std": float(values.std(ddof=1)) if len(values) > 1 else None,
    }


def metrics(trades):
    returns = [trade.ret for trade in trades]
    trimmed = sorted(returns, reverse=True)[3:]
    worst = min(trades, key=lambda trade: trade.ret, default=None)
    return {
        **basic(returns),
        "worst_trade": worst.record() if worst else None,
        "cum_wo_top3": basic(trimmed)["cum"],
        "top3": sorted(returns, reverse=True)[:3],
        "cost_sensitivity": {
            str(cost): basic([(1 + ret) * (1 - cost) / (1 + cost) - 1 for ret in returns])
            for cost in (0.001, 0.0025)
        },
    }


def simple(trades):
    return basic([trade.ret for trade in trades])


def ratio(stats):
    if stats["trades"] >= 15 and stats["mdd"] < 0:
        return stats["cum"] / abs(stats["mdd"])
    return None


def pick(rows, objective):
    scores = [(i, stats["cum"] if objective == "max" else ratio(stats))
              for i, stats in enumerate(rows) if stats["trades"]]
    scores = [(i, value) for i, value in scores if value is not None]
    if not scores:
        return []
    highest = max(value for _, value in scores)
    return [i for i, value in scores if abs(value - highest) <= 1e-12]


def selected(members):
    if not members:
        return None
    cums = [row["metrics"]["cum"] for row in members]
    return {
        **members[0],
        "tie_count": len(members),
        "tie_mean_cum": sum(cums) / len(cums),
        "tie_worst_cum": min(cums),
        "members": members,
    }


def no_losses(rows, grid):
    return [{"config": config, "metrics": stats}
            for config, stats in zip(grid, rows) if stats["trades"] and stats["mdd"] == 0]


def in_out(grid, runs, start, cut, test_start, test_end):
    train = [simple(subset(run, start, cut)) for run in runs]
    return {
        "train_start": start, "train_exit_before": cut,
        "test_start": test_start, "test_end_exclusive": test_end,
        **{
            objective: selected([
                {"config": grid[i], "train_metrics": train[i], "train_ratio": ratio(train[i]),
                 "metrics": metrics(subset(runs[i], test_start, test_end))}
                for i in pick(train, objective)
            ])
            for objective in ("max", "vol")
        },
        "no_loss_settings": no_losses(train, grid),
    }


def rolling_forward(grid, runs):
    rows = {}
    for month in MONTHS:
        period = pd.Period(month)
        start = (period - 2).start_time.date().isoformat()
        cut = period.start_time.date().isoformat()
        end = (period + 1).start_time.date().isoformat()
        end = min(end, next_date(END))
        rows[month] = in_out(grid, runs, start, cut, cut, end)
    return rows


def next_date(date):
    return (pd.Timestamp(date) + pd.Timedelta(days=1)).date().isoformat()


def kst(trades):
    def inside(timestamp):
        local = timestamp.tz_localize(ET).tz_convert(KST)
        # 자정은 마지막 허용 시각이다.
        return 8 <= local.hour or (local.hour, local.minute, local.second) == (0, 0, 0)

    return {
        "trades": len(trades),
        "entry_outside": sum(not inside(trade.entry) for trade in trades),
        "time_exit_outside": sum(trade.reason == "time" and not inside(trade.exit) for trade in trades),
        "resting_target_after_midnight": sum(trade.reason == "target" and not inside(trade.exit) for trade in trades),
    }


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def write_ledger(path, trades):
    with path.open("w", encoding="utf-8", newline="") as output:
        headers = ("signal_et", "entry_et", "exit_et", "symbol", "entry_price", "exit_price", "exit_reason", "ret")
        writer = csv.DictWriter(output, fieldnames=headers)
        writer.writeheader()
        writer.writerows(trade.record() for trade in trades)


def inputs(folder, step):
    if step:
        orig = [FADE_SOURCE / "cache" / f"{step}m" / f"{ticker}.parquet" for ticker in TICKERS]
        orig.append(FADE_SOURCE / "results" / ("events_a.csv" if step == 1 else "aux5m_events.csv"))
        paths = [*BAR_FILES.values(), *orig]
        provider = "Alpaca SIP 1분 (5분 규칙은 집계), 원시험 대조 Yahoo"
    else:
        orig = [REBOUND_SOURCE / "cache" / f"{feed}_1Min.parquet" for feed in ("sip", "boats")]
        orig.append(REBOUND_SOURCE / "results" / "trades_1분봉_데이장.csv")
        paths = [BAR_FILES["SOXL"], *orig]
        provider = "Alpaca SIP+BOATS 1분 분할조정, 원시험 대조는 12/2 빈티지"
    path = folder / "inputs_manifest.json"
    if path.exists():
        m = manifest.verify(path)
        expected = {item.relative_to(ROOT).as_posix() for item in paths}
        assert {item["path"] for item in m["files"]} == expected
        return m
    return manifest.write(path, paths, provider=provider)


def fade_audit(step, baseline, same_symbol):
    original = original_fade_audit(step)
    periods = [("2026-09-30", "2026-10-28")]
    if step == 5:
        periods.insert(0, ("2026-08-31", "2026-09-29"))
    return {
        f"{start}~{end}": {
            "yahoo_original_per_symbol_one_cent": basic(original.loc[start:end, "pnl"] / 100),
            "alpaca_per_symbol_no_cost": simple(subset(same_symbol, start, next_date(end))),
            "alpaca_one_position_no_cost": simple(subset(baseline, start, next_date(end))),
        }
        for start, end in periods
    }


def rebound_audit(baseline):
    original = original_rebound_audit()
    return {
        f"{start}~{end}": {
            "original_source_raw": basic(original.loc[start:end]),
            "recent_source_raw": simple(subset(baseline, start, next_date(end))),
            "original_alone_days": sorted(set(original.loc[start:end].index.strftime("%Y-%m-%d"))
                                          - {str(t.entry.date()) for t in subset(baseline, start, next_date(end))}),
            "recent_alone_days": sorted({str(t.entry.date()) for t in subset(baseline, start, next_date(end))}
                                        - set(original.loc[start:end].index.strftime("%Y-%m-%d"))),
        }
        for start, end in ((MAIN_START, "2026-12-02"), (Q4_START, "2026-12-02"), ("2026-01-02", "2026-12-02"))
    }


def evaluate(step, bars, days):
    if step:
        grid, base_config = configs(FADE_GRID), FADE_BASE
        regular = {ticker: regular_minutes(bars[ticker], days) for ticker in TICKERS}
        rsi = {ticker: fade_rsi(regular[ticker], step) for ticker in TICKERS}
        signals = {
            (level, window): fade_signals(rsi, dict(rsi=level, window_minutes=window))
            for level, window in product(FADE_GRID["rsi"], FADE_GRID["window_minutes"])
        }
        results = [fade_trades(regular, signals[cfg["rsi"], cfg["window_minutes"]], cfg, step) for cfg in grid]
        reference, _ = fade_trades(regular, signals[70, 60], base_config, step, reference_overlap=True)
        audit = fade_audit(step, results[grid.index(base_config)][0], reference)
    else:
        grid, base_config = configs(REBOUND_GRID), REBOUND_BASE
        regimes = {level: rebound_regime(bars["SOXL"], days, level) for level in REBOUND_GRID["rsi"]}
        results = [rebound_trades(bars["SOXL"], days, cfg, regimes[cfg["rsi"]]) for cfg in grid]
        audit = rebound_audit(results[grid.index(base_config)][0])
    return grid, base_config, results, audit


def result_for(candidate, step, evaluation, input_manifest):
    grid, base_config, results, audit = evaluation
    end = next_date(END)
    runs = [trades for trades, _ in results]
    base_index = grid.index(base_config)
    baseline = runs[base_index]
    main = [subset(trades, MAIN_START, end) for trades in runs]
    base = main[base_index]
    stats = [simple(trades) for trades in main]
    peaks = {
        objective: selected([{"config": grid[i], "metrics": metrics(main[i]), "ratio": ratio(stats[i]),
                              "q4": simple(subset(main[i], Q4_START, end)), "kst": kst(main[i])}
                             for i in pick(stats, objective)])
        for objective in ("max", "vol")
    }
    forward = in_out(grid, runs, MAIN_START, FORWARD_CUTOFF, Q4_START, end)
    monthly = {
        month: simple(subset(base, month + "-01", (pd.Period(month) + 1).start_time))
        for month in MONTHS
    }
    baseline_metrics = {
        **metrics(base), "config": base_config,
        "q3": simple(subset(base, MAIN_START, Q4_START)),
        "q4": simple(subset(base, Q4_START, end)),
        "first_half": simple(subset(baseline, "2026-01-02", MAIN_START)),
        "skip_counts_2026_all": results[base_index][1],
    }
    forward_max = forward["max"]
    promising = bool(baseline_metrics["trades"] >= 15
                     and baseline_metrics["cum"] > 0
                     and baseline_metrics["q3"]["cum"] > 0
                     and baseline_metrics["q4"]["cum"] > 0
                     and forward_max and forward_max["tie_worst_cum"] > 0)
    if step:
        source = FADE_SOURCE
        trigger = "신호 봉 시작 +2분 시가" if step == 1 else "다음 5분봉 시가"
        time_exit = "30번째 1분봉" if step == 1 else "6번째 5분봉"
        rule = (f"정규장 {step}분 Wilder RSI14, 전봉 ≤70 < 현봉. 개장 후 첫 60분의 신호 봉에 "
                f"반대 ETF를 {trigger}로 매수, +1% 지정가 또는 진입부터 {time_exit} 종가 청산.")
        notes = [
            "야후 원 캐시·원 비용·종목별 겹침으로 원장 전체를 건별 대조했다. 본시험은 Alpaca SIP, 비용 0%, 전 종목 한 자리.",
            "진입은 신호 마감 때 보유가 끝난 경우만 허용했다. 동시 양방향 신호는 양쪽 모두 건너뛰었다.",
            "신호 마감·진입 시가·목표에 닿은 첫 1분 고가만 사용한다. 목표 체결 인지 시각은 그 1분봉 마감, 시간 청산은 마지막 봉 마감이다.",
            "정규장 RSI는 거래일을 이어 계산했다. 캘린더 조기 폐장 이후는 제외했다. 5분 RSI 종가는 SIP 1분봉을 집계했다.",
        ]
        if step == 1:
            other = "soxl-soxs-rsi70-fade" if candidate == "sox-rsi70-fade-1m" else "sox-rsi70-fade-1m"
            notes.append(f"{other}와 동일 원장·규칙인 중복 발굴이다. 같은 거래를 독립 근거로 합산하지 않는다.")
        kst_note = ("여름 11:00 ET, 겨울 10:00 ET가 한국 자정. 겨울 원래 30분 시간 청산은 자정 이후다. "
                    "일부 늦은 진입도 자정 이후이며, 먼저 걸어 둔 목표 지정가만 수면 중 체결 가능하다.")
    else:
        source = REBOUND_SOURCE
        rule = ("24시간 1분 Wilder RSI14의 80 상향 돌파가 20:00~04:00 ET에 직전 20거래일 중앙값 초과. "
                "04:00 ET~한국 23:45의 첫 누적 최고 종가 대비 3% 급락 종가 이후 2분 미만에 SOXL 시가 매수, 23:55 이후 2분 미만에 시가 청산.")
        notes = [
            "원 캐시·코드로 원장의 SOXL 다리 63건을 건별 재현했다. 새 SIP·BOATS에서 반복 후 12/9까지 확장했다.",
            "원 보고서는 두 ETF 동시 체결 자료가 있는 날만 셌다. 본시험은 SOXL 단일 다리라 SOXL 시가만 확인한다.",
            "12/6 밤 이후 신규 캐시는 SIP 야간 체결을 사용한다. 한국 마감은 뉴욕·서울 실제 시간대로 변환했다.",
        ]
        kst_note = "04:00 ET부터 진입 가능한 창 전체와 23:55 이후 첫 1분 시가 청산이 한국 08~24시에 들어온다."
    notes += [
        "SOXL은 12/9까지다. 12/10 SOXS 단독 자료는 두 ETF가 필요한 규칙의 평가에 쓰지 않았다.",
        "분봉 거래가 매일 끝나므로 일별 마지막 청산 후 평가값은 마지막 거래 NAV와 같다. 최대 낙폭은 초기 현금 포함 거래 청산 시점 기준이다.",
        "비용 민감도는 같은 체결가에서 편도 비용을 적용했다. 이익순 상위 3거래를 빼고 복리를 재계산했다.",
        "7~9월 표는 9/30 포함. 고정 전방의 선택은 지시대로 9/30 00:00 ET 전에 끝난 거래까지 썼다.",
        "격자 전구간 1위는 사후 탐색값이다. 동일 성과(차이 1e-12 이하)는 전체를 공개하며, 전방 판정에는 동률 최악 누적을 적용했다.",
    ]
    return {
        "id": candidate,
        "source_folder": source.relative_to(ROOT).as_posix(),
        "rule": rule,
        "window": {"start": MAIN_START, "end": END, "cost_per_side": 0, "positions": 1},
        "baseline_rule_metrics": baseline_metrics,
        "max_point": peaks["max"],
        "vol_adjusted_best": peaks["vol"],
        "forward": {"q3_to_q4": forward, "rolling_two_months": rolling_forward(grid, runs)},
        "monthly": monthly,
        "configs_tested": len(grid),
        "grid": [{"config": cfg, "metrics": s, "ratio": ratio(s)} for cfg, s in zip(grid, stats)],
        "no_loss_settings": no_losses(stats, grid),
        "overfit_line": "27개 설정 사후 탐색 1회. 100개 초과 진단 기준 미해당.",
        "data_inputs": {"manifest": "inputs_manifest.json", "sha12": manifest.sha12(input_manifest),
                        "files": [item["path"] for item in input_manifest["files"]]},
        "implementable_kst": {"all_baseline_fills_within_order_time": not (
            kst(base)["entry_outside"] or kst(base)["time_exit_outside"]), "description": kst_note, **kst(base)},
        "tradingview_ready": True,
        "tradingview_description": ("정규장에 고정한 양 ETF 봉의 RSI 표시·알림 구현 가능. 겨울 자정 이후 시간 청산은 위와 같이 제한."
                                    if step else "24시간 SOXL 분봉 공급을 켜면 표시·알림 구현 가능. 야간 원천이 달라 신호 수는 달라질 수 있다."),
        "original_audit": audit,
        "notes": notes,
        "promising": promising,
    }, base


def pct(value):
    if value is None:
        return "—"
    if 0 < abs(value) < 0.00005:
        return f"{value:+.4%}"
    return f"{value:+.2%}"


def performance(m):
    return f"{m['trades']}건 {pct(m['cum'])}"


def describe(cfg):
    if "dip" in cfg:
        return f"RSI {cfg['rsi']} / 급락 {cfg['dip']:.0%} / 한국 {cfg['exit_kst']}"
    return f"RSI {cfg['rsi']} / 창 {cfg['window_minutes']}분 / 보유 {cfg['hold_minutes']}분"


def picked_line(label, picked):
    if picked is None:
        return f"| {label} | 순위를 낼 거래 부족 | — | — | — | — | — |"
    note = describe(picked["config"])
    if picked.get("ratio") is not None and label == "변동성 조정 1위":
        note += f", 누적/낙폭 {picked['ratio']:.2f}배"
    if picked["tie_count"] > 1:
        note += (f", 동률 {picked['tie_count']}개 누적 평균 {pct(picked['tie_mean_cum'])}, "
                 f"최악 {pct(picked['tie_worst_cum'])}")
    return table_line(label, picked["metrics"], note)


def table_line(label, m, note=""):
    return (f"| {label} | {note or '—'} | {m['trades']} | {pct(m['cum'])} | {pct(m['mdd'])} | "
            f"{pct(m['mean'])} | {pct(m['cum_wo_top3']) if 'cum_wo_top3' in m else '—'} |")


def audit_note(result):
    checks = result["original_audit"]
    if "2026-07-01~2026-12-02" in checks:
        row = checks["2026-07-01~2026-12-02"]
        original, new = row["original_source_raw"], row["recent_source_raw"]
        tail = checks["2026-10-01~2026-12-02"]
        return (f"원 보고의 전체 63건은 왕복 0.10% 적용 전 건별로 재현했다. 7/1~12/2 무비용 "
                f"{performance(original)} → 같은 기간 새 캐시 {performance(new)}, 10/1~12/2 "
                f"{performance(tail['original_source_raw'])} → {performance(tail['recent_source_raw'])}. "
                f"본표는 12/9까지 연장했고 SOXL 체결만 확인했다.")
    parts = []
    for period, row in checks.items():
        orig = row["yahoo_original_per_symbol_one_cent"]
        sip = row["alpaca_per_symbol_no_cost"]
        one = row["alpaca_one_position_no_cost"]
        parts.append(f"{period} 원장 {orig['trades']}건 평균 {pct(orig['mean'])} → SIP·무비용 "
                     f"{sip['trades']}건 {pct(sip['mean'])} → 한 자리 {one['trades']}건 {pct(one['mean'])}")
    return ". ".join(parts) + ". 원 데이터·원 비용 재현은 원장 건별 일치했다."


def card(folder, result):
    path = folder / "card.md"
    # 계산 전에 적은 첫 줄을 반복 실행 때도 보존한다.
    grid_line = next(line for line in path.read_text(encoding="utf-8").splitlines()
                     if line.startswith("**사전 격자"))
    base = result["baseline_rule_metrics"]
    forward = result["forward"]["q3_to_q4"]
    outcome = "유망 기준 충족" if result["promising"] else "유망 기준 미충족"
    checks = kst_summary(result)
    raw_roll = ", ".join(
        f"{month[5:]}월 {pct(row['max']['tie_worst_cum']) if row['max'] else '—'}"
        for month, row in result["forward"]["rolling_two_months"].items()
    )
    vol_roll = ", ".join(
        f"{month[5:]}월 {pct(row['vol']['tie_worst_cum']) if row['vol'] else '—'}"
        for month, row in result["forward"]["rolling_two_months"].items()
    )
    lines = [
        f"**결론 · {outcome}.** 원 규칙 {performance(base)}, 최대 낙폭 {pct(base['mdd'])}, 10~12월 {pct(base['q4']['cum'])}.",
        "",
        grid_line,
        "",
        f"입력 자료 해시 `{result['data_inputs']['sha12']}` · 본구간 2026-07-01~{END} · 비용 0% · 한 자리",
        "",
        result["rule"],
        "",
        "| 구간·설정 | 세부 | 거래 | 복리 누적 | 최대 낙폭 | 거래당 평균 | 상위 3건 제외 누적 |",
        "|---|---|---:|---:|---:|---:|---:|",
        table_line("원 규칙 전체", base, describe(base["config"])),
        table_line("원 규칙 7~9월", base["q3"]),
        table_line("원 규칙 10~12월", base["q4"]),
        table_line("1~6월 보조", base["first_half"]),
        picked_line("원래 수익 최대", result["max_point"]),
        picked_line("변동성 조정 1위", result["vol_adjusted_best"]),
        picked_line("7~9월 원수익 1위 → 10~12월", forward["max"]),
        picked_line("7~9월 변동성 조정 1위 → 10~12월", forward["vol"]),
        *(table_line(month, m) for month, m in result["monthly"].items()),
        "",
    ]
    worst = base["worst_trade"]
    hit_note = f"최악 {pct(worst['ret'])} ({worst['entry_et'][:10]} {worst['symbol']})" if worst else "체결 없음"
    lines += [
        f"- 원시험 대조. {audit_note(result)}",
        f"- 원 규칙 승률 {base['win']:.2%}, 거래당 표준편차 {base['std']:.2%}, {hit_note}. "
        f"같은 체결에 편도 0.1%·0.25%를 적용한 누적은 "
        f"{pct(base['cost_sensitivity']['0.001']['cum'])}·{pct(base['cost_sensitivity']['0.0025']['cum'])}.",
        f"- 매달 직전 두 달 선발. 원수익 기준 {raw_roll}. 변동성 조정 기준 {vol_roll}. "
        f"본구간 한 번도 안 진 설정 {len(result['no_loss_settings'])}개. 전체 구간 1위는 27개 사후 탐색값이다.",
        f"- {checks} {result['tradingview_description']}",
    ]
    duplicates = [note for note in result["notes"] if "중복 발굴" in note]
    if duplicates:
        lines.append(f"- {duplicates[0]}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def kst_summary(result):
    hours = result["implementable_kst"]
    return (f"{hours['description']} 본구간 진입 시간 밖 {hours['entry_outside']}건, "
            f"시간 청산 시간 밖 {hours['time_exit_outside']}건, 시간 밖 지정가 체결 {hours['resting_target_after_midnight']}건.")


def summary_row(result, path):
    m = result["baseline_rule_metrics"]
    forward = result["forward"]["q3_to_q4"]
    return {
        "id": result["id"], "trades": m["trades"], "cum": m["cum"], "mdd": m["mdd"],
        "q3": m["q3"]["cum"], "q4": m["q4"]["cum"],
        "forward_q4": forward["max"]["tie_worst_cum"] if forward["max"] else None,
        "forward_vol_q4": forward["vol"]["tie_worst_cum"] if forward["vol"] else None,
        "promising": result["promising"], "result": path.relative_to(ROOT).as_posix(),
    }


def main(candidate=None):
    manifest.verify(SHARED / "inputs_manifest.json")
    selected_ids = [candidate] if candidate else CANDIDATES
    # 기존 목록 검증은 결과 계산 전에 끝낸다.
    manifests = {key: inputs(CANDS / key, CANDIDATES[key]) for key in selected_ids}
    days = schedule()
    symbols = TICKERS if any(CANDIDATES[key] for key in selected_ids) else ("SOXL",)
    bars = {ticker: load_minutes(ticker) for ticker in symbols}
    evaluations = {}
    summary = []
    for key in selected_ids:
        step = CANDIDATES[key]
        if step not in evaluations:
            evaluations[step] = evaluate(step, bars, days)
        result, baseline = result_for(key, step, evaluations[step], manifests[key])
        folder = CANDS / key
        output = folder / "results"
        output.mkdir(exist_ok=True)
        path = output / "result.json"
        dump(path, result)
        write_ledger(output / "baseline_trades.csv", baseline)
        card(folder, result)
        row = summary_row(result, path)
        summary.append(row)
        print(json.dumps(row, ensure_ascii=False))
    if candidate is None:
        dump(CANDS / "p2_rsi_summary.json",
             {"family": "p2_rsi", "end": END, "candidates": summary,
              "duplicates": [["sox-rsi70-fade-1m", "soxl-soxs-rsi70-fade"]]})


if __name__ == "__main__":
    main()
