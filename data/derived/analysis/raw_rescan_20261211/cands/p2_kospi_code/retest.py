"""Reproduce and retest the three KOSPI cash-flow rules on KODEX 226490."""

from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
from fetch_delta import DELTA, LAST, ROOT, SOURCE, load_study
from gbrc import manifest

CANDS = Path(__file__).resolve().parents[1]
DAILY = SOURCE / "results/daily.csv"
ORIGINAL = SOURCE / "results/position_summary.csv"
SOURCE_DATES = ("2025-01-02", "2026-12-03")
YEAR_START = "2026-01-01"
H2_START = "2026-07-01"
Q4_START = "2026-10-01"
MIN_TRADES = 15
COSTS = (0.001, 0.0025)
RULES = {
    "kospi-foreign-switch": (
        "all_foreign",
        "완료된 코스피 외국인 당일 순매수가 양수면 다음 226490 시가 매수·보유, "
        "음수면 다음 시가 전량 청산. 0은 유지. 한 자리, 세전 분배금 배당락일 시가 재투자.",
    ),
    "kospi-dual-flow-switch": (
        "all_dual",
        "완료된 코스피 외국인·기관 수급이 둘 다 양수면 다음 226490 시가 매수·보유, "
        "둘 다 음수면 다음 시가 전량 청산. 혼조·0은 유지. 한 자리, 세전 분배금 배당락일 시가 재투자.",
    ),
    "kospi-dd8-foreign-switch": (
        "drawdown_8_foreign",
        "당일 코스피 종가가 당일 포함 20거래일 최고 종가 대비 8% 이상 하락하고 외국인 순매수면 "
        "다음 226490 시가 신규 매수. 외국인 순매도 다음 시가 전량 청산. 한 자리, 세전 분배금 배당락일 시가 재투자.",
    ),
}
THRESHOLDS = (0, 100_000_000_000, 250_000_000_000)


def settings(rule):
    if rule == "drawdown_8_foreign":
        configs = [dict(flow_days=flow, peak_days=peak, drawdown=dd)
                   for flow, peak, dd in product((1, 3, 5), (15, 20, 25), (0.05, 0.08, 0.12))]
        original = dict(flow_days=1, peak_days=20, drawdown=0.08)
    else:
        configs = [dict(flow_days=flow, enter_krw=entry, exit_krw=exit_)
                   for flow, entry, exit_ in product((1, 3, 5), THRESHOLDS, THRESHOLDS)]
        original = dict(flow_days=1, enter_krw=0, exit_krw=0)
    return original, configs


def open_signals(data, rule, config):
    """Shift complete information to its first executable session."""
    f = data.foreign_krw.rolling(config["flow_days"]).sum()
    buy = f.gt(config.get("enter_krw", 0))
    sell = f.lt(-config.get("exit_krw", 0))
    if rule == "all_dual":
        i = data.institution_krw.rolling(config["flow_days"]).sum()
        buy &= i.gt(config["enter_krw"])
        sell &= i.lt(-config["exit_krw"])
    if rule == "drawdown_8_foreign":
        peak = data.close.rolling(config["peak_days"]).max()
        buy &= (data.close / peak - 1).le(-config["drawdown"] + 1e-12)
    return pd.DataFrame({"buy": buy, "sell": sell}).shift(1, fill_value=False)


def positions(flags):
    target = pd.Series(np.nan, index=flags.index).mask(flags.buy, 1).mask(flags.sell, 0)
    return target.ffill().eq(1)


def ledger(data, held, fee=0.0):
    """Mark the window from its first open, then apply all held gaps and sessions."""
    before = held.shift(1, fill_value=False)
    entered = held & ~before
    exited = ~held & before
    prior_close = data.etf_close.shift(1)
    open_factor = ((data.etf_open + data.etf_distribution) / prior_close).where(before, 1.0)
    open_factor *= np.where(entered | exited, 1 - fee, 1.0)
    day_factor = (data.etf_close / data.etf_open).where(held, 1.0)
    close_nav = (open_factor * day_factor).cumprod()
    prior_nav = close_nav.shift(1, fill_value=1.0)
    marks = pd.DataFrame({"prior": prior_nav, "open": prior_nav * open_factor, "close": close_nav})
    trades = []
    exits = iter(exited.index[exited])
    for entry in entered.index[entered]:
        sale = next(exits, None)
        end = sale if sale is not None else held.index[-1]
        proceeds = marks.at[end, "open" if sale is not None else "close"]
        trades.append({"entry": entry.date().isoformat(), "exit_or_mark": end.date().isoformat(),
                       "closed": sale is not None, "return": float(proceeds / marks.at[entry, "prior"] - 1)})
    return marks, trades


def drawdown(nav):
    values = np.r_[1.0, np.asarray(nav, dtype=float)]
    return float((values / np.maximum.accumulate(values) - 1).min())


def compound(returns):
    return math.prod(1 + value for value in returns) - 1


def trade_metrics(trades):
    returns = np.array([row["return"] for row in trades])
    wealth = np.cumprod(1 + returns)
    top = sorted(trades, key=lambda row: row["return"], reverse=True)[:3]
    removed = {row["entry"] for row in top}
    return {
        "trades": len(returns),
        "closed_trades": sum(row["closed"] for row in trades),
        "cum": float(wealth[-1] - 1) if len(returns) else 0.0,
        "mdd": drawdown(wealth),
        "win": float((returns > 0).mean()) if len(returns) else None,
        "mean": float(returns.mean()) if len(returns) else None,
        "std": float(returns.std(ddof=1)) if len(returns) > 1 else None,
        "worst_trade": min(trades, key=lambda row: row["return"], default=None),
        "cum_without_top_3": compound(row["return"] for row in trades if row["entry"] not in removed),
        "removed_top_trades": top,
    }


def simulate(data, held, start, end, fee=0.0):
    return ledger(data.loc[start:end], held.loc[start:end], fee)


def evaluate(marks, trades):
    stats = trade_metrics(trades)
    stats["mdd_close"] = drawdown(marks.close)
    stats["mdd_open_close"] = drawdown(marks[["open", "close"]].to_numpy().ravel())
    if not math.isclose(stats["cum"], marks.close.iat[-1] - 1, abs_tol=1e-12):
        raise ValueError("복리 거래 원장과 일별 평가액 불일치")
    return stats


def period_return(marks, start, end):
    section = marks.loc[start:end]
    return float(section.close.iat[-1] / section.prior.iat[0] - 1)


def winners(rows, score):
    if not rows:
        return []
    best = max(row[score] for row in rows)
    return [row for row in rows if math.isclose(row[score], best, rel_tol=1e-12, abs_tol=1e-12)]


def package(rows):
    if not rows:
        return None
    metrics = ("cum", "mdd", "trades")
    return {
        "ties": len(rows), "rows": rows,
        "mean": {key: sum(row[key] for row in rows) / len(rows) for key in metrics},
        "worst": {key: min(row[key] for row in rows) for key in metrics},
    }


def grid_row(config, stats):
    return {"config": config, **{key: stats[key] for key in ("trades", "cum", "mdd", "mdd_close", "mdd_open_close")}}


def adjusted(rows):
    return [{**row, "return_over_abs_mdd": row["cum"] / abs(row["mdd"])}
            for row in rows if row["trades"] >= MIN_TRADES and row["mdd"] < -1e-12]


def forward_window(data, all_flags, train_start, exit_before, test_start, test_end, include_adjusted):
    train = []
    train_end = (pd.Timestamp(exit_before) - pd.Timedelta(days=1)).date().isoformat()
    for config, flags in all_flags:
        held = positions(flags.loc[train_start:train_end])
        _, trades = simulate(data, held, train_start, train_end)
        completed = [row for row in trades if row["closed"] and row["exit_or_mark"] < exit_before]
        stats = trade_metrics(completed)
        if stats["trades"]:
            train.append({"config": config, **{key: stats[key] for key in ("trades", "cum", "mdd")}})

    def apply(selected):
        tested = []
        for row in selected:
            config = row["config"]
            flags = next(flags for setting, flags in all_flags if setting == config)
            held = positions(flags.loc[test_start:test_end])
            stats = evaluate(*simulate(data, held, test_start, test_end))
            tested.append({**grid_row(config, stats), "train": row})
        return package(tested)

    result = {
        "train_start": train_start, "train_exit_before": exit_before,
        "test_start": test_start, "test_end": test_end,
        "raw_winner": apply(winners(train, "cum")),
    }
    if include_adjusted:
        result["vol_adjusted_winner"] = apply(winners(adjusted(train), "return_over_abs_mdd"))
        result["max_completed_train_trades"] = max((row["trades"] for row in train), default=0)
    return result


def compare_original(old, rule, baseline, previous):
    table = previous.loc[previous.instrument.eq("226490") & previous.rule.eq(rule)].set_index("period")
    held = positions(open_signals(old, rule, baseline))
    result = {}
    for period, start, end in (
        ("2026", YEAR_START, SOURCE_DATES[1]), ("2026_h1", YEAR_START, "2026-06-30"),
        ("2026_h2", H2_START, SOURCE_DATES[1]), ("recent_63", old.index[-63], SOURCE_DATES[1]),
    ):
        stats = evaluate(*simulate(old, held, start, end))
        row = table.loc[period]
        expected = {"trades": int(row.entries), "cum": row.return_pct / 100,
                    "mdd_close": row.close_drawdown_pct / 100}
        matched = all(math.isclose(stats[key], value, abs_tol=5.1e-9) for key, value in expected.items())
        if not matched:
            raise ValueError(f"{rule} {period}: 원 연구 수치 불일치 {expected}")
        result[period] = {"source_csv": expected, "retest": {key: stats[key] for key in expected}}
    return result


def saved_inputs(folder):
    path = folder / "inputs_manifest.json"
    inputs = (DAILY, ORIGINAL, DELTA)
    if path.is_file():
        return manifest.verify(path)
    provider = "Npay KRX 코스피 지수·투자자 수급, Yahoo 226490 실가격·분배금, 12/04 연구 보관 CSV 대조"
    return manifest.write(path, inputs, provider=provider)


def write_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_candidate(candidate):
    folder = CANDS / candidate
    evidence = saved_inputs(folder)
    old, delta, previous = (
        pd.read_csv(DAILY, index_col="date", parse_dates=["date"]),
        pd.read_csv(DELTA, index_col="date", parse_dates=["date"]),
        pd.read_csv(ORIGINAL, dtype={"instrument": str}),
    )
    study = load_study()
    study.check_daily(old)
    data = pd.concat([old, delta], verify_integrity=True)
    study.END = LAST
    study.check_daily(data)
    rule, description = RULES[candidate]
    baseline, configs = settings(rule)
    original = compare_original(old, rule, baseline, previous)
    all_flags = [(config, open_signals(data, rule, config)) for config in configs]
    held = positions(open_signals(data, rule, baseline))
    h2_stats = evaluate(*simulate(data, held, H2_START, LAST))
    start = H2_START if h2_stats["trades"] >= MIN_TRADES else YEAR_START
    marks, trades = simulate(data, held, start, LAST)
    stats = evaluate(marks, trades)
    stats["q3"] = {"cum": period_return(marks, H2_START, "2026-09-30")}
    stats["q4"] = {"cum": period_return(marks, Q4_START, LAST)}
    stats["h1_aux"] = {key: value for key, value in evaluate(
        *simulate(data, held, YEAR_START, "2026-06-30")).items() if key in ("trades", "cum", "mdd_close")}
    stats["h2"] = {key: h2_stats[key] for key in ("trades", "cum", "mdd", "mdd_close", "mdd_open_close")}
    stats["cost_sensitivity"] = {str(fee): evaluate(*simulate(data, held, start, LAST, fee))["cum"]
                                 for fee in COSTS}
    monthly = {month.strftime("%Y-%m"): period_return(marks, month, month + pd.offsets.MonthEnd())
               for month in pd.date_range(start, LAST, freq="MS")}
    grid = []
    for config, flags in all_flags:
        modeled = evaluate(*simulate(data, positions(flags), start, LAST))
        grid.append(grid_row(config, modeled))
    zero_drawdown = [row for row in grid if abs(row["mdd"]) <= 1e-12]
    maximum = package(winners(grid, "cum"))
    volatility = package(winners(adjusted(grid), "return_over_abs_mdd"))

    forward = forward_window(data, all_flags, H2_START, "2026-09-30", Q4_START, LAST, True)
    forward["rolling_months"] = {}
    for month in pd.date_range(H2_START, LAST, freq="MS"):
        # Each test is a distinct single-seat account initialized flat for its month.
        forward["rolling_months"][month.strftime("%Y-%m")] = forward_window(
            data, all_flags, (month - pd.DateOffset(months=2)).date().isoformat(),
            month.date().isoformat(), month.date().isoformat(),
            min(month + pd.offsets.MonthEnd(), pd.Timestamp(LAST)).date().isoformat(), False,
        )
    forward_choice = forward["raw_winner"]
    forward_mean = forward_choice["mean"]["cum"] if forward_choice else None
    forward_worst = forward_choice["worst"]["cum"] if forward_choice else None
    promising = (stats["cum"] > 0 and stats["q3"]["cum"] > 0 and stats["q4"]["cum"] > 0
                 and forward_worst is not None and forward_worst > 0 and stats["trades"] >= MIN_TRADES)
    result = {
        "id": candidate, "source_folder": SOURCE.relative_to(ROOT).as_posix(), "rule": description,
        "window": {"start": start, "end": LAST, "timezone": "Asia/Seoul"},
        "baseline_rule_metrics": stats, "max_point": maximum, "vol_adjusted_best": volatility,
        "zero_drawdown": {"label": "한 번도 안 진 설정(거래 단위)", "rows": zero_drawdown},
        "forward": forward, "monthly": monthly, "configs_tested": len(grid), "overfit_line": None,
        "grid_results": grid, "baseline_trade_log": trades,
        "data_inputs": {"manifest": "inputs_manifest.json", "sha12": manifest.sha12(evidence),
                        "files": evidence["files"]},
        "implementable_kst": "T일 확정 수급 20:10 이후 확인, 다음 거래일 한국 정규장 시가(통상 09:00) 주문은 08~24시 안. "
        "실제 시가 체결과 비용은 증권사 주문·체결 조건에 따른다. 국내 ETF는 야간 데스크 운용 범위 밖이다.",
        "tradingview_ready": False, "promising": promising, "original_reproduction": original,
        "notes": [
            "원 연구와 동일한 T→T+1 이동. 분배금은 직전 종가부터 보유한 자리에 배당락일 시가로 재투자한다. "
            "평가 시작일 시가에서 보유 상태를 평가 이월하고 첫 시가 갭은 제외한다. 마지막 미청산은 종가 평가로 거래 수에 포함한다.",
            "분기·달별은 계속 보유 중인 거래의 경계 갭을 다음 기간에 포함하는 일별 평가액 증가율이다. "
            "본 구간·상반기·원 보고서 대조의 수익은 각 시작일 시가부터 잰다.",
            "낙폭 순위는 거래 종료 평가액 기준이다. 일별 종가와 시가·종가 교차 평가 최대 낙폭은 따로 표기한다. "
            "큰 거래 제거는 가장 수익률이 높은 거래 세 건을 제외한 나머지 복리다. 표준편차는 표본 기준이다.",
            "앞→뒤 원래 수익 1위는 학습 시가 진입부터 9/30 전 신호 청산까지 완료된 거래로 고른다. "
            "시험은 현금에서 시작해 전 거래일 확정 신호부터 적용한다. 이동 전방 시험은 매월 독립 시험이며 비용 본값 0%다. "
            "동률은 전부 평가하고 판정에는 10~12월 최악 수익률을 쓴다.",
            "원 연구의 연간·상반기·하반기·최근 63일 수익과 종가 낙폭을 재현했다. 신규 Npay/Yahoo 5거래일은 원본에 덧붙였다. "
            "비용 민감도는 실제 모델의 매수·매도와 기간 첫 시가 장부 진입에 적용하며 최종 미청산에는 매도 비용을 떼지 않는다.",
            "TradingView 단독 준비 미완료. 시점별 외국인·기관 일별 확정 수급 입력은 외부 자료가 필요하다.",
        ],
    }
    if start == YEAR_START:
        result["notes"].append(f"7월 이후 원 규칙 {h2_stats['trades']}건으로 15건 미만이어서 2026년 전체를 본 구간으로 썼다.")
    write_json(folder / "results/result.json", result)
    return {
        "id": candidate, "window": result["window"], "trades": stats["trades"],
        "cum": stats["cum"], "mdd": stats["mdd"], "mdd_close": stats["mdd_close"],
        "mdd_open_close": stats["mdd_open_close"], "q3": stats["q3"]["cum"], "q4": stats["q4"]["cum"],
        "forward_q4": forward_mean, "forward_q4_worst": forward_worst,
        "max_cum": maximum["mean"]["cum"], "max_configs": [row["config"] for row in maximum["rows"]],
        "vol_adjusted_best": volatility, "promising": promising,
    }


def main(candidate=None):
    if candidate:
        run_candidate(candidate)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=RULES)
    args = parser.parse_args()
    if args.candidate:
        run_candidate(args.candidate)
        return
    summary = {"family": "p2_kospi", "window": {"start": H2_START, "end": LAST, "timezone": "Asia/Seoul"},
               "candidates": [run_candidate(candidate) for candidate in RULES]}
    write_json(CANDS / "p2_kospi_summary.json", summary)


if __name__ == "__main__":
    main()
