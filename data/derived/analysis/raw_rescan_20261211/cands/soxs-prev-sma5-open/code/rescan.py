"""SOXS 시가 전 세 규칙 재시험. py -B <이 파일> [후보 ID]."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import exchange_calendars as xc
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CANDS = HERE.parents[1]
REPO = CANDS.parents[4]
sys.path.insert(0, str(REPO))
from gbrc import manifest

ANALYSIS = CANDS.parents[1]
SOURCE = ANALYSIS / "soxs_breakout_accel_20261211"
MANIFEST = HERE.parent / "inputs_manifest.json"
START, ORIGINAL_END, END = "2026-07-01", "2026-12-09", "2026-12-10"
Q3_END, Q4_START = "2026-09-30", "2026-10-01"
EXITS = ("09:55", "15:00", "close")
COSTS = (0.001, 0.0025)
TOL = 1e-12

RULES = {
    "soxs-prev-sma5-open": {
        "kind": "sma", "source_key": "sma5_above", "window": 5,
        "windows": (3, 5, 7), "thresholds": (-0.005, 0.0, 0.005),
        "rule": "전 종가가 전일을 포함한 직전 5개 완전 정규장 종가 단순평균 위이면 당일 시가 매수, 당일 종가 매도.",
        "original_reason": "주 단위 부호 뒤집기 p 0.82로, 상승이 이어진 날에 몰렸다.",
    },
    "soxs-prev3-intraday-up": {
        "kind": "sum", "source_key": "prev3_up", "window": 3,
        "windows": (2, 3, 4), "thresholds": (-0.01, 0.0, 0.01),
        "rule": "직전 3개 완전 정규장 시가→종가 단순수익률 합이 양수이면 당일 시가 매수, 당일 종가 매도.",
        "original_reason": "20개 규칙 보정 뒤 p 0.50이었다.",
    },
    "soxs-premarket-negative-gap": {
        "kind": "gap", "source_key": "gap_dn0", "window": None,
        "windows": (None,), "thresholds": (0.0, -0.005, -0.01, -0.02, -0.03),
        "rule": "시가 직전 프리장 마지막 1분 종가가 전 정규장 종가 아래이면 당일 시가 매수, 당일 종가 매도.",
        "original_reason": "7~9월 1위를 10~12월에 적용한 +6.9%가 매일 보유 +51.8%보다 낮았다.",
    },
}

KST = {
    "entry": "정규장 시가 22:30 또는 23:30 KST. 08:00~24:00 내 주문 가능, 시가 가격 체결은 가정.",
    "close": "정규장 종가 다음날 05:00 또는 06:00 KST. 시간 외 수동 청산 불가, LOC 사용 가능 여부 미확인.",
    "09:55": "22:55 또는 23:55 KST. 주문 가능 시간 내 수동 청산 가능, 분봉 시가 체결은 가정.",
    "15:00": "다음날 04:00 또는 05:00 KST. 해당 시각에 수동 청산 불가, 예약 청산 지원 미확인.",
}


def relative(path):
    return path.relative_to(REPO).as_posix()


def load_sessions(inputs):
    """원 자료 적재의 가격·유효 세션 정의만 독립 재현한다."""
    cols = ["start", "open", "close", "feed"]
    raw = pd.concat(
        [pd.read_parquet(REPO / item["path"], columns=cols) for item in inputs["files"]],
        ignore_index=True,
    )
    bars = raw.loc[raw["feed"].eq("sip")].drop_duplicates("start").set_index("start").sort_index()
    schedule = xc.get_calendar("XNYS").schedule.loc["2025-01-01":END]
    rows, paths = [], {}
    prior_close = np.nan
    excluded = []
    for day, session in schedule.iterrows():
        start, close = session["open"], session["close"]
        left, right = bars.index.searchsorted([start, close])
        last_close = prior_close
        if right <= left:
            prior_close = np.nan
            excluded.append((day.date().isoformat(), "no_regular_bars"))
            continue
        session_bars = bars.iloc[left:right]
        has_auction = right < len(bars) and bars.index[right] == close
        prior_close = float(bars.iloc[right]["open"] if has_auction else session_bars["close"].iloc[-1])
        full = close - start == pd.Timedelta(minutes=390)
        if not full or len(session_bars) < 300 or session_bars.index[0] != start:
            reason = "half_day" if not full else "incomplete_regular_bars"
            excluded.append((day.date().isoformat(), reason))
            continue

        pre_ts = bars.index[left - 1] if left and bars.index[left - 1] >= start - pd.Timedelta(minutes=330) else None
        pre_price = float(bars.iloc[left - 1]["close"]) if pre_ts is not None else np.nan
        row = {
            "date": day, "open": float(session_bars.iloc[0]["open"]), "close": prior_close,
            "prev_close": last_close, "pre_price": pre_price, "pre_ts": pre_ts,
            "has_auction": has_auction, "close_ts": close, "open_ts": start,
        }
        for exit_name, minutes in (("09:55", 25), ("15:00", 330)):
            target = start + pd.Timedelta(minutes=minutes)
            loc = session_bars.index.searchsorted(target)
            row[exit_name] = float(session_bars.iloc[loc]["open"]) if loc < len(session_bars) else np.nan
            row[f"{exit_name}_ts"] = session_bars.index[loc] if loc < len(session_bars) else pd.NaT
        rows.append(row)
        paths[day] = session_bars["close"]
    days = pd.DataFrame(rows).set_index("date")
    days["intraday_return"] = days["close"] / days["open"] - 1
    return days, paths, excluded


def signal(days, kind, window, threshold):
    if kind == "sma":
        prev_close = days["close"].shift(1)
        average = prev_close.rolling(window).mean()
        return prev_close.gt(average * (1 + threshold))
    if kind == "sum":
        return days["intraday_return"].shift(1).rolling(window).sum().gt(threshold)
    return (days["pre_price"] / days["prev_close"] - 1).lt(threshold)


def trades_for(days, kind, config):
    selected = signal(days, kind, config["lookback"], config["threshold"])
    exit_name = config["exit_et"]
    trades = days.loc[selected, ["open", "open_ts", exit_name, f"{exit_name}_ts"]].copy()
    trades.columns = ["entry_price", "entry_ts", "exit_price", "exit_ts"]
    if trades.isna().any().any():
        raise ValueError("신호가 난 날에 진입가 또는 청산가가 없습니다.")
    if not (trades["entry_ts"] < trades["exit_ts"]).all() or not (
        trades["exit_ts"].shift(1).dropna() < trades["entry_ts"].iloc[1:]
    ).all():
        raise ValueError("거래 시각 순서가 맞지 않습니다.")
    trades["return"] = trades["exit_price"] / trades["entry_price"] - 1
    return trades


def cum(values):
    return float(np.prod(1 + np.asarray(values, dtype=float)) - 1)


def drawdown(equity):
    equity = np.r_[1.0, equity]
    return float(np.min(equity / np.maximum.accumulate(equity) - 1))


def metrics(trades, minute_closes=None):
    returns = trades["return"].to_numpy()
    n = len(returns)
    result = {"trades": n, "cum": cum(returns), "mdd": drawdown(np.cumprod(1 + returns))}
    if minute_closes is None:
        return result
    marks = []
    capital = 1.0
    for date, trade in trades.iterrows():
        intraday = minute_closes[date]
        marks.extend(capital * intraday.loc[intraday.index < trade["exit_ts"]].to_numpy() / trade["entry_price"])
        capital *= 1 + trade["return"]
        marks.append(capital)
    winners = np.flatnonzero(returns > 0)
    top = winners[np.argsort(-returns[winners], kind="stable")[:3]]
    worst = int(returns.argmin()) if n else None
    result.update({
        "mdd_minute_close_marks": drawdown(marks),
        "win": float(np.mean(returns > 0)) if n else None,
        "mean": float(np.mean(returns)) if n else None,
        "std": float(np.std(returns, ddof=1)) if n > 1 else None,
        "worst_trade": {"date": trades.index[worst].date().isoformat(),
                        "return": float(returns[worst])} if n else None,
        "cum_without_top_3": cum(np.delete(returns, top)),
        "removed_top_trades": [{"date": trades.index[i].date().isoformat(),
                                "return": float(returns[i])} for i in top],
        "cost_sensitivity": {
            str(cost): cum((1 + returns) * (1 - cost) / (1 + cost) - 1) for cost in COSTS
        },
    })
    return result


def compact(scored):
    """동률은 전부 보존하며 최소 누적과 가장 깊은 낙폭을 별도 집계한다."""
    rows = [entry["metrics"] for entry in scored]
    return {
        "ties": len(rows),
        "mean": {key: float(np.mean([row[key] for row in rows])) for key in ("trades", "cum", "mdd")},
        "worst": {key: min(row[key] for row in rows) for key in ("trades", "cum", "mdd")},
    } if rows else None


def choose(scored, objective):
    eligible = scored if objective == "cum" else [
        row for row in scored if row["metrics"]["trades"] >= 15 and row["metrics"]["mdd"] < 0
    ]
    if not eligible:
        return []
    def score(row):
        m = row["metrics"]
        return m["cum"] if objective == "cum" else m["cum"] / abs(m["mdd"])
    best = max(map(score, eligible))
    return [
        dict(row, score=score(row)) for row in eligible
        if math.isclose(score(row), best, rel_tol=0, abs_tol=TOL)
    ]


def interval(trades, start, end, strict=False):
    upper = trades.index < end if strict else trades.index <= end
    return trades.loc[(trades.index >= start) & upper]


def score_grid(grid, start, end, strict=False):
    out = []
    for config, trades in grid:
        sample = interval(trades, start, end, strict)
        if len(sample):
            out.append({"config": config, "metrics": metrics(sample)})
    return out


def expand(picks, lookup, paths, start=START, end=END):
    return [
        dict(row, metrics=metrics(interval(lookup[tuple(row["config"].values())], start, end), paths))
        for row in picks
    ]


def forward(grid, lookup, train_start, train_end, test_start, test_end, objective):
    training = score_grid(grid, train_start, train_end, strict=True)
    picks = choose(training, objective)
    evaluated = [{
        **row,
        "test": metrics(interval(lookup[tuple(row["config"].values())], test_start, test_end)),
    } for row in picks]
    return {
        "objective": objective,
        "train_start": train_start, "train_end_exclusive": train_end,
        "test_start": test_start, "test_end": test_end,
        "picks": evaluated, "training": compact(picks),
        "test": compact([{"metrics": row["test"]} for row in evaluated]),
    }


def moving_forward(grid, lookup):
    months = []
    for month in pd.period_range("2026-09", "2026-12", freq="M"):
        train_start = str((month - 2).start_time.date())
        test_start = str(month.start_time.date())
        test_end = min(str(month.end_time.date()), END)
        outcome = forward(grid, lookup, train_start, test_start, test_start, test_end, "cum")
        months.append(dict(outcome, month=str(month)))
    out = {"months": months}
    for label, subset in (("sep_to_dec", months), ("q4", months[1:])):
        out[label] = {key: cum([row["test"][key]["cum"] for row in subset]) for key in ("mean", "worst")}
    return out


def reproduce(baseline, rule, published, days):
    segments = {
        "H2": (START, ORIGINAL_END), "A": (START, Q3_END), "Q4": (Q4_START, ORIGINAL_END),
    }
    output = {"source_key": rule["source_key"], "matched": True, "segments": {}}
    for key, (start, end) in segments.items():
        sample = metrics(interval(baseline, start, end))
        expected = {"trades": published[f"{key}_n"], "cum": published[f"{key}_sel_ret"]}
        if sample["trades"] != expected["trades"] or not math.isclose(
            sample["cum"], expected["cum"], rel_tol=0, abs_tol=TOL
        ):
            raise AssertionError(f"원 숫자 재현 실패 ({rule['source_key']} {key}): {sample} != {expected}")
        output["segments"][key] = {"reproduced": sample, "published": expected}
    added = interval(baseline, END, END)
    end_day = days.loc[END]
    output["added_session"] = {
        "date": END, "open_to_close_return": float(end_day["intraday_return"]),
        "selected_by_original_rule": bool(len(added)), **metrics(added),
    }
    return output


def diagnostics(days, excluded):
    sample = days.loc[START:END]
    non_0929 = sample.index[sample["pre_ts"] != sample["open_ts"] - pd.Timedelta(minutes=1)]
    return {
        "eligible_sessions": len(sample),
        "excluded_sessions": [{"date": day, "reason": reason}
                              for day, reason in excluded if START <= day <= END],
        "missing_exact_0929_et": [d.date().isoformat() for d in non_0929],
        "close_auction_proxy_fallback": [d.date().isoformat() for d in sample.index[~sample["has_auction"]]],
        "early_exit_price_delays": {
            name: [d.date().isoformat() for d in sample.index[
                sample[f"{name}_ts"] != sample["open_ts"] + pd.Timedelta(minutes=minutes)
            ]] for name, minutes in (("09:55", 25), ("15:00", 330))
        },
    }


def evaluate(candidate, days, paths, excluded, inputs, published):
    rule = RULES[candidate]
    grid = []
    for lookback, threshold, exit_et in itertools.product(rule["windows"], rule["thresholds"], EXITS):
        config = {"lookback": lookback, "threshold": threshold, "exit_et": exit_et}
        grid.append((config, trades_for(days, rule["kind"], config)))
    lookup = {tuple(config.values()): trades for config, trades in grid}
    baseline = lookup[(rule["window"], 0.0, "close")]
    baseline_metrics = metrics(interval(baseline, START, END), paths)
    baseline_metrics["q3"] = metrics(interval(baseline, START, Q3_END), paths)
    baseline_metrics["q4"] = metrics(interval(baseline, Q4_START, END), paths)
    baseline_metrics["h1_support"] = metrics(interval(baseline, "2026-01-01", "2026-06-30"))
    scored = score_grid(grid, START, END)
    maximum = expand(choose(scored, "cum"), lookup, paths)
    best_vol = expand(choose(scored, "cum_abs_mdd"), lookup, paths)
    no_losses = expand([
        row for row in scored if row["metrics"]["mdd"] == 0
    ], lookup, paths)
    fwd = forward(grid, lookup, START, Q3_END, Q4_START, END, "cum")
    fwd["volatility_adjusted"] = forward(grid, lookup, START, Q3_END, Q4_START, END, "cum_abs_mdd")
    fwd["moving_two_month"] = moving_forward(grid, lookup)
    promising = bool(
        baseline_metrics["trades"] >= 15 and baseline_metrics["cum"] > 0
        and baseline_metrics["q3"]["cum"] > 0 and baseline_metrics["q4"]["cum"] > 0
        and fwd["test"] and fwd["test"]["worst"]["cum"] > 0
    )
    monthly = {}
    for month in pd.period_range(START, END, freq="M"):
        start, end = str(month.start_time.date()), min(str(month.end_time.date()), END)
        monthly[str(month)] = metrics(interval(baseline, start, end))
    return {
        "id": candidate, "source_folder": relative(SOURCE), "rule": rule["rule"],
        "window": {"start": START, "end": END, "timezone": "America/New_York"},
        "baseline_rule_metrics": baseline_metrics,
        "max_point": {"picks": maximum, "summary": compact(maximum)},
        "vol_adjusted_best": {
            "picks": best_vol, "summary": compact(best_vol), "min_trades": 15,
            "zero_mdd_no_losing_trades": no_losses,
        },
        "forward": fwd, "monthly": monthly, "configs_tested": len(grid),
        "overfit_line": None,
        "data_inputs": {"manifest": relative(MANIFEST), "combined_sha12": manifest.sha12(inputs),
                        "files": inputs["files"], "session_diagnostics": diagnostics(days, excluded)},
        "implementable_kst": KST,
        "tradingview_ready": True,
        "notes": [
            rule["original_reason"],
            "SIP 정규장 완전 세션과 원 자료의 시가·종가 경매 근사값을 사용했다. 프리장 갭의 전 정규장 종가는 반일장도 포함한다.",
            "09:29 봉이 비면 원 계산과 같이 04:00 이후 마지막 SIP 프리장 봉을 사용한다. 당일 09:30 시가와 동일 시각에 신호를 확정하는 갭은 주문 지연을 반영하지 않았다.",
            "반일장은 거래와 이평·직전 정규장 수익률 합 창에서 제외한다. 전 종가 비교·수익률 합은 시가 이전에 확정된다.",
            "한 번에 한 자리로 복리 계산했다. 분봉 종가 평가 낙폭은 진입 이후부터 청산 전까지의 분봉 종가를 반영한다.",
            "변동성 조정 점수는 기간 누적 수익률 ÷ 거래 단위 최대 낙폭의 절댓값이다. 전체 69개 설정의 최대점은 사후이며 7~9월 사전 선택과 구분한다.",
            "전방이 동률이면 모든 선택을 평가하고 promising의 전방 조건은 최악값에 적용한다. 월별 누적 동률 최악은 가능한 설정 경로의 최저 누적이다.",
            "TradingView 신호 구현이 가능하다. 프리장 규칙에는 확장 세션 분봉이 필요하고 실제 시가·종가 체결은 별도다.",
        ],
        "source_reproduction": reproduce(baseline, rule, published[rule["source_key"]], days),
        "grid": scored, "promising": promising,
    }


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def pct(value):
    return f"{value:+.2%}"


def pick_names(rows):
    names = []
    for row in rows:
        config = row["config"]
        prefix = f"{config['lookback']}일, " if config["lookback"] else ""
        exit_name = "종가" if config["exit_et"] == "close" else f"{config['exit_et']} ET"
        names.append(f"{prefix}{pct(config['threshold'])}, {exit_name}")
    return " / ".join(names)


def table_cells(m):
    return f"{m['trades']:g} | {pct(m['cum'])} | {pct(m['mdd'])}"


def update_card(path, result):
    m = result["baseline_rule_metrics"]
    max_pick, vol_pick = result["max_point"], result["vol_adjusted_best"]
    fwd = result["forward"]
    fwd_test = fwd["test"]["mean"]
    original = result["source_reproduction"]["segments"]["H2"]["published"]
    added = result["source_reproduction"]["added_session"]
    monthlies = ", ".join(f"{month[5:]}월 {pct(row['cum'])}" for month, row in result["monthly"].items())
    moving = fwd["moving_two_month"]["q4"]
    swings = m["cost_sensitivity"]
    verdict = "재시험 조건 충족" if result["promising"] else "재시험 조건 미충족"
    lines = [
        f"**{verdict}.** 원 규칙 {m['trades']}건 {pct(m['cum'])}, 최대 낙폭 {pct(m['mdd'])}, "
        f"10~12월 {pct(m['q4']['cum'])}, 앞→뒤 10~12월 {pct(fwd_test['cum'])}.",
        "",
        "| 구간·설정 | 거래 | 한 자리 누적 | 최대 낙폭 |",
        "|---|---:|---:|---:|",
        f"| 원 규칙 2026-07-01~12-10 | {table_cells(m)} |",
        f"| 원 규칙 7~9월 | {table_cells(m['q3'])} |",
        f"| 원 규칙 10~12월 | {table_cells(m['q4'])} |",
    ]
    for title, selection in (("누적 최대", max_pick), ("낙폭비 1위", vol_pick)):
        if selection["picks"]:
            lines.append(f"| {title} ({pick_names(selection['picks'])}) | {table_cells(selection['summary']['mean'])} |")
        if selection["picks"] and selection["summary"]["ties"] > 1:
            lines.append(f"| {title} 동률 최악 | {table_cells(selection['summary']['worst'])} |")
    lines.append(f"| 7~9월 선택 → 10~12월 ({pick_names(fwd['picks'])}) | {table_cells(fwd_test)} |")
    if fwd["test"]["ties"] > 1:
        lines.append(f"| 앞→뒤 동률 최악 | {table_cells(fwd['test']['worst'])} |")
    worst = m["worst_trade"]
    vol_text = f"{vol_pick['picks'][0]['score']:.2f}" if vol_pick["picks"] else "해당 없음"
    lines += [
        "",
        f"- 입력 해시 {result['data_inputs']['combined_sha12']}. 12/9까지 {original['trades']}건 {pct(original['cum'])}로 원 계산과 "
        f"일치했다. 12/10 추가분 {added['trades']}건 {pct(added['cum'])}. 1~6월 보조 {m['h1_support']['trades']}건 "
        f"{pct(m['h1_support']['cum'])}. 원 연구 보류 사유는 {RULES[result['id']]['original_reason']}",
        f"- 승률 {m['win']:.2%}, 거래당 평균 {pct(m['mean'])}, 표준편차 {m['std']:.2%}, 분봉 종가 평가 낙폭 "
        f"{pct(m['mdd_minute_close_marks'])}. 최악 거래 {worst['date']} {pct(worst['return'])}, "
        f"최고 수익 3건 제외 {pct(m['cum_without_top_3'])}. 편도 0.1%·0.25% 적용 시 각각 "
        f"{pct(swings['0.001'])}·{pct(swings['0.0025'])}.",
        f"- 월별 {monthlies}. 매달 직전 두 달 누적 1위를 적용한 10~12월은 평균 {pct(moving['mean'])}, "
        f"동률 중 최악 {pct(moving['worst'])}. 본 구간의 낙폭비 1위 점수는 {vol_text}이며 한 번도 안 진 설정 "
        f"{len(vol_pick['zero_mdd_no_losing_trades'])}개.",
        "- 시가 주문은 22:30·23:30 KST, 09:55 ET 청산은 22:55·23:55 KST. "
        "종가 청산은 다음날 05:00·06:00 KST로 LOC 사용을 가정했다. 15:00 ET 청산도 자는 시간대다.",
    ]
    if RULES[result["id"]]["kind"] == "gap":
        lines.append("- 프리장 신호는 09:29 ET 봉 확정과 09:30 시가가 맞닿아 있어 실제 체결은 주문 지연의 영향을 받는다.")
    draft = path.read_text(encoding="utf-8")
    header = draft[draft.index("# SOXS "):].split("<!-- RESULTS -->", 1)[0]
    card = lines[0] + "\n\n" + header + "<!-- RESULTS -->\n" + "\n".join(lines[1:]) + "\n"
    path.write_text(card, encoding="utf-8")


def summarize(results):
    items = []
    for result in results:
        baseline = result["baseline_rule_metrics"]
        fwd = result["forward"]["test"]
        items.append({
            "id": result["id"], "trades": baseline["trades"], "cum": baseline["cum"],
            "mdd": baseline["mdd"], "q3": baseline["q3"]["cum"], "q4": baseline["q4"]["cum"],
            "forward_q4": fwd["mean"]["cum"], "forward_q4_worst": fwd["worst"]["cum"],
            "max_cum": result["max_point"]["summary"]["mean"]["cum"],
            "max_configs": [row["config"] for row in result["max_point"]["picks"]],
            "vol_adjusted_best": result["vol_adjusted_best"]["summary"],
            "vol_adjusted_configs": [row["config"] for row in result["vol_adjusted_best"]["picks"]],
            "promising": result["promising"],
        })
    return {"family": "p2_soxs_day", "window": results[0]["window"], "candidates": items}


def main(default_candidate=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", nargs="?", choices=RULES, default=default_candidate)
    opts = parser.parse_args()
    inputs = manifest.verify(MANIFEST)
    days, paths, excluded = load_sessions(inputs)
    original = json.loads((SOURCE / "results/main.json").read_text(encoding="utf-8"))
    published = {row["rule"]: row for row in original["part2"]["rules"]}
    results = []
    for candidate in (opts.candidate,) if opts.candidate else RULES:
        result = evaluate(candidate, days, paths, excluded, inputs, published)
        out = CANDS / candidate
        dump(out / "results/result.json", result)
        update_card(out / "card.md", result)
        results.append(result)
    if not opts.candidate:
        dump(CANDS / "p2_soxs_day_summary.json", summarize(results))


if __name__ == "__main__":
    main()

